from __future__ import annotations

# ruff: noqa: E402, I001

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.govern.checkpoint import RunCheckpointRecord, create_run_checkpoint
from recipe.govern.checkpoint.ray_actor import (
    create_or_get_checkpoint_actor,
    shutdown_checkpoint_actor,
)
from recipe.common.core import FailurePolicy
from recipe.executor import (
    ActorPoolProfile,
    OomCircuitBreakerError,
    OomFlowController,
    RayDataExecutionProfile,
)
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.stages import Stage, StageRole
from recipe.govern.stages.operators import OperatorProperties


def _oom_actor_case(
    marker_path: Path,
    *,
    episode_uid: str,
) -> tuple[Stage[object, object], object, type[object]]:
    @dataclass(frozen=True, slots=True)
    class OomActorTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(frozen=True, slots=True)
    class OomActorResult:
        task_id: str
        episode_uids: tuple[str, ...]
        actor_id: str
        worker_id: str

    class OomOnceActorStage(Stage[OomActorTask, OomActorResult]):
        def __init__(self) -> None:
            super().__init__(
                name="synthetic-oom-actor",
                role=StageRole.PROCESSOR,
                batch_size=4,
            )
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )
            self.actor_id = "uninitialized"
            self.worker_id = "uninitialized"

        def setup(self) -> None:
            context = ray.get_runtime_context()
            self.actor_id = str(context.get_actor_id())
            self.worker_id = str(context.get_worker_id())

        def process(self, task: OomActorTask) -> OomActorResult:
            identity = json.dumps(
                {"actor_id": self.actor_id, "worker_id": self.worker_id},
                sort_keys=True,
            ).encode()
            try:
                marker = os.open(marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                return OomActorResult(
                    task_id=task.task_id,
                    episode_uids=task.episode_uids,
                    actor_id=self.actor_id,
                    worker_id=self.worker_id,
                )
            os.write(marker, identity)
            os.close(marker)
            raise MemoryError("synthetic actor out of memory")

    return (
        OomOnceActorStage(),
        OomActorTask("task-1", (episode_uid,)),
        OomActorResult,
    )


@pytest.fixture(scope="module", autouse=True)
def local_ray_cluster() -> Iterator[None]:
    ray_temp_dir = tempfile.mkdtemp(prefix="rfc-oom-ray-", dir="/tmp")
    ray.init(
        address="local",
        num_cpus=4,
        include_dashboard=False,
        _temp_dir=ray_temp_dir,
    )
    try:
        yield
    finally:
        ray.shutdown()
        shutil.rmtree(ray_temp_dir, ignore_errors=True)


def _structured_events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for record in caplog.records:
        try:
            payload = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        if payload.get("event") == name:
            events.append(payload)
    return events


@pytest.mark.parametrize("deferred", [False, True])
def test_raw_ray_oom_keeps_upstream_group_and_recovers_before_nonreplayable_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    from ray.data._internal.execution.interfaces.physical_operator import DataOpTask

    from recipe.common.core.fusion import ExecutionGroup
    from recipe.executor.ray_data.run_resources import (
        close_run_resource_scope,
        create_run_resource_scope,
    )

    class Pass(Stage[object, object]):
        def __init__(self, name, *, sink=False):
            super().__init__(name=name, role=StageRole.SINK if sink else StageRole.PROCESSOR)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=not sink,
                has_side_effects=sink,
                allows_retry=not sink,
            )

        def process(self, value):
            return value

    first, second, writer = Pass("first"), Pass("second"), Pass("writer", sink=True)
    fused = ExecutionGroup(index=0, segment_index=0, stage_indexes=(0, 1), stages=(first, second))
    sink = ExecutionGroup(index=1, segment_index=0, stage_indexes=(2,), stages=(writer,))
    original = DataOpTask.on_data_ready
    injected = False

    def receive(task, *args, **kwargs):
        nonlocal injected
        if not injected and fused.name in task._operator_name:
            injected = True
            error = ray.exceptions.OutOfMemoryError("injected node memory monitor worker loss")
            if not deferred:
                raise error
            from ray.data._internal.execution.interfaces.physical_operator import TaskGeneratorState

            task._task_error = error
            task._state = TaskGeneratorState.DRAINED
            args[1].in_data_ready_done(task)
            return 0
        return original(task, *args, **kwargs)

    monkeypatch.setattr(DataOpTask, "on_data_ready", receive)
    scope = create_run_resource_scope("raw-oom-recovery")
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=2),
        oom_flow_path=tmp_path / "oom-flow.json",
        driver_scratch_root=tmp_path / "scratch",
        resource_scope=scope,
    )
    try:
        result = executor._execute_stages(
            stages=(first, second, writer),
            groups=(fused, sink),
            initial_tasks=(1, 2),
            run_id="raw-oom-recovery",
            checkpoint_enabled=False,
            failure_policy=FailurePolicy(max_attempts=1),
        )
        assert ray.get(scope.broker.snapshot.remote())["grant_count"] == 0
    finally:
        close_run_resource_scope(scope)
    assert injected and sorted(result.outputs) == [1, 2] and not result.failures
    states = executor.oom_flow_controller.snapshot()["runs"]["raw-oom-recovery"]["stages"]
    assert states[fused.name]["generation"] == 1
    assert states[fused.name]["parallelism_cap"] == 1
    assert states[writer.name]["generation"] == 0
    assert not states[writer.name]["breaker_open"]


def test_real_ray_actor_oom_rebuilds_generation_and_replays_checkpoint_task(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_id = "real-ray-synthetic-oom"
    episode_uid = "episode-synthetic-oom"
    checkpoint_path = tmp_path / "checkpoint"
    marker_path = tmp_path / "first-actor.json"
    ledger_path = tmp_path / "oom-flow.json"
    create_run_checkpoint(
        checkpoint_path,
        record=RunCheckpointRecord(
            run_id=run_id,
            plan_fingerprint=hashlib.sha256(b"synthetic-oom-plan").hexdigest(),
            source_fingerprint=hashlib.sha256(episode_uid.encode()).hexdigest(),
        ),
    )
    checkpoint_actor = create_or_get_checkpoint_actor(
        checkpoint_path, run_id=run_id, result_protocol="result-shard/v1"
    )
    stage, initial_task, result_type = _oom_actor_case(
        marker_path,
        episode_uid=episode_uid,
    )
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            normal_max_tasks_in_flight_per_actor=2,
            actor_pool=ActorPoolProfile(
                min_workers=1,
                initial_workers=1,
                max_workers=4,
            ),
        ),
        oom_flow_path=ledger_path,
    )

    try:
        with caplog.at_level(logging.INFO):
            result = executor._execute_stages(
                stages=(stage,),
                groups=None,
                failure_policy=FailurePolicy(max_attempts=1),
                initial_tasks=(initial_task,),
                run_id=run_id,
                checkpoint_enabled=True,
            )

        assert result.failures == ()
        assert result.skipped == ()
        assert len(result.outputs) == 1
        output = result.outputs[0]
        assert isinstance(output, result_type)
        first_identity = json.loads(marker_path.read_text())
        assert output.actor_id != first_identity["actor_id"]

        commits = ray.get(checkpoint_actor.lookup_result_tasks.remote([initial_task.task_id]))
        # Stage execution alone cannot commit Writer results.
        assert commits == [None]

        flows = _structured_events(caplog, "physical_flow_resolved")
        assert len(flows) == 2
        assert (
            flows[0]["flow_generation"],
            flows[0]["parallelism_cap"],
            flows[0]["batch_size"],
            flows[0]["recovering"],
            flows[0]["max_tasks_in_flight_per_actor"],
        ) == (0, 4, 4, False, 2)
        assert (
            flows[1]["flow_generation"],
            flows[1]["parallelism_cap"],
            flows[1]["batch_size"],
            flows[1]["recovering"],
            flows[1]["max_tasks_in_flight_per_actor"],
        ) == (1, 2, 4, True, 1)
        assert flows[0]["execution_condition_digest"] != flows[1]["execution_condition_digest"]

        oom_events = _structured_events(caplog, "oom_pressure_opened")
        assert len(oom_events) == 1
        assert oom_events[0]["worker_id"] == first_identity["worker_id"]

        controller = executor.oom_flow_controller
        assert controller is not None
        snapshot = controller.snapshot()
        state = snapshot["runs"][run_id]["stages"][stage.name]  # type: ignore[index]
        assert state["generation"] == 1
        assert state["parallelism_cap"] == 2
        assert state["active_pressure"] is False
        assert state["recovering"] is False
    finally:
        shutdown_checkpoint_actor(run_id=run_id)


def test_real_ray_floor_task_rotates_worker_before_opening_breaker(
    tmp_path: Path,
) -> None:
    @dataclass(frozen=True, slots=True)
    class FloorTask:
        task_id: str
        episode_uids: tuple[str, ...]

    observation_root = tmp_path / "floor-workers"

    class AlwaysOomTaskStage(Stage[FloorTask, object]):
        def __init__(self) -> None:
            super().__init__(name="floor-task-oom", role=StageRole.PROCESSOR, batch_size=8)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )

        def process(self, task: FloorTask) -> object:
            worker_id = str(ray.get_runtime_context().get_worker_id())
            observation_root.mkdir(parents=True, exist_ok=True)
            (observation_root / worker_id).write_text(task.task_id)
            raise MemoryError("persistent floor OOM")

    run_id = "real-ray-floor-rotation"
    ledger_path = tmp_path / "oom-flow.json"
    controller = OomFlowController(ledger_path)
    for generation in range(6):
        controller.record_oom(
            run_id=run_id,
            stage_name="floor-task-oom",
            flow_generation=generation,
            baseline_parallelism=8,
            baseline_batch_size=8,
            episode_uids=("episode-floor",),
            worker_id=f"warmup-{generation}",
            execution_condition_digest=f"warmup-{generation}",
            idempotent=True,
        )

    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=ledger_path,
    )

    with pytest.raises(OomCircuitBreakerError, match="two workers"):
        executor._execute_stages(
            stages=(AlwaysOomTaskStage(),),
            groups=None,
            failure_policy=FailurePolicy(max_attempts=1),
            initial_tasks=(FloorTask("task-floor", ("episode-floor",)),),
            run_id=run_id,
            checkpoint_enabled=False,
        )

    state = controller.resolve_stage(
        run_id=run_id,
        stage_name="floor-task-oom",
        baseline_parallelism=8,
        baseline_batch_size=8,
    )
    assert state.breaker_open
    assert state.breaker_reason == "floor_oom_confirmed"
    assert len(tuple(observation_root.iterdir())) == 2
