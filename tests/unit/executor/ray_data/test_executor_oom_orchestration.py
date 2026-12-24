# ruff: noqa: E402, I001
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

ray = pytest.importorskip("ray")
from ray.data import DataContext

pytestmark = pytest.mark.ray

from recipe.common.core import EpisodeRef, EpisodeRefTask, FailurePolicy, SourceRef
from recipe.common.core.errors import WorkerExecutionError
from recipe.executor import (
    OomCircuitBreakerError,
    EffectiveStageFlow,
    OomExecutionError,
    RayDataExecutionProfile,
)
from recipe.executor.oom import OomEvidence
from recipe.executor.flow_control import StageFlowOverride
from recipe.executor.ray_data import executor as executor_module
from recipe.executor.ray_data.executor import ExecutionResult, RayDataExecutor
from recipe.executor.ray_data.oom_generation import OomGenerationSnapshot
from recipe.common.core.fusion import ExecutionGroup
from recipe.govern.stages import Stage, StageResources, StageRole
from recipe.govern.stages.operators import OperatorProperties


class OomProbeStage(Stage[object, object]):
    def __init__(self, name: str = "decode", *, idempotent: bool = True) -> None:
        super().__init__(
            name=name,
            role=StageRole.PROCESSOR,
            batch_size=8,
        )
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=idempotent,
            has_side_effects=False,
            allows_retry=idempotent,
        )

    def process(self, task: object) -> object:
        return task


class PassthroughDataset:
    def __init__(self, tasks: tuple[object, ...]) -> None:
        self.tasks = tasks
        self.context = DataContext()


@pytest.mark.parametrize("actor_stage", [False, True])
@pytest.mark.parametrize("upscale_threshold", [0.8, 1.75])
@pytest.mark.parametrize("in_flight", [1, 2])
def test_actor_growth_caps_only_unreachable_thresholds(
    monkeypatch: pytest.MonkeyPatch, actor_stage: bool, upscale_threshold: float, in_flight: int
) -> None:
    stage = OomProbeStage()
    if actor_stage:
        monkeypatch.setattr(OomProbeStage, "setup", lambda self: None)
    _patch_ray_orchestration(monkeypatch, task_snapshots=[])
    dataset = PassthroughDataset((object(),))
    scaling = dataset.context.autoscaling_config
    scaling.actor_pool_util_upscaling_threshold = upscale_threshold
    reservation = dataset.context.op_resource_reservation_ratio
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(normal_max_tasks_in_flight_per_actor=in_flight)
    )
    monkeypatch.setattr(executor, "_collect", lambda *args, **kwargs: ExecutionResult((), (), ()))
    executor._execute_stages(
        stages=(stage,),
        groups=(_group(stage),),
        failure_policy=FailurePolicy(),
        initial_tasks=(),
        input_dataset=dataset,
        run_id="full-slots",
        checkpoint_enabled=False,
    )
    expected = min(upscale_threshold, in_flight) if actor_stage else upscale_threshold
    assert dataset.context.autoscaling_config.actor_pool_util_upscaling_threshold == expected
    assert scaling.actor_pool_util_upscaling_threshold == upscale_threshold
    assert dataset.context.op_resource_reservation_ratio == reservation


def test_cpu_admission_uses_persisted_oom_batch_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = OomProbeStage()
    stage.resources = StageResources(cpus=1, max_task_memory_gb=1e-6)
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={stage.name: StageFlowOverride(cpus=2)}
        ),
        oom_flow_path=tmp_path / "oom.json",
    )
    controller = executor.oom_flow_controller
    assert controller is not None
    controller.resolve_stage(
        run_id="run", stage_name=stage.name, baseline_parallelism=1, baseline_batch_size=1
    )
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"Alive": True, "Resources": {"CPU": 4, "memory": 2048}}]
    )
    flows = executor._resolve_group_flows(
        (_group(stage),),
        run_id="run",
        cluster_resources={"CPU": 4, "memory": 2048},
        context=SimpleNamespace(),
    )
    assert flows[0].batch_size == 1
    assert dict(flows[0].resource_requests)["memory"] == 1073


def test_source_window_receives_effective_batches_before_building_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = OomProbeStage()
    _patch_ray_orchestration(monkeypatch, task_snapshots=[])
    executor = RayDataExecutor(oom_flow_path=tmp_path / "oom.json")
    executor.oom_flow_controller.resolve_stage(
        run_id="run", stage_name=stage.name, baseline_parallelism=1, baseline_batch_size=2
    )
    batches = []

    def receive(values):
        assert not RecordingAdapter.applied_flows
        batches.append(values)

    monkeypatch.setattr(executor, "_collect", lambda *args, **kwargs: ExecutionResult((), (), ()))
    executor._execute_stages(
        stages=(stage,),
        groups=(_group(stage),),
        failure_policy=FailurePolicy(),
        initial_tasks=(object(),),
        run_id="run",
        checkpoint_enabled=False,
        source_batch_consumer=receive,
    )
    assert batches == [((stage.name, 2),)]
    assert RecordingAdapter.applied_flows[0].batch_size == 2


class RecordingAdapter:
    applied_flows: list[EffectiveStageFlow] = []

    def __init__(self, stage: object, **kwargs: object) -> None:
        self.stage = stage
        self.effective_flow = cast(EffectiveStageFlow | None, kwargs.get("effective_flow"))

    def resource_kwargs(self) -> dict[str, float]:
        return {"num_cpus": 1.0}

    def apply(self, dataset: PassthroughDataset) -> PassthroughDataset:
        assert self.effective_flow is not None
        assert dataset.context.execution_no_progress_timeout_s == 86400
        self.applied_flows.append(self.effective_flow)
        return dataset


def _episode_ref(index: int) -> EpisodeRef:
    return EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21",
            dataset_uri="file:///dataset",
            episode_key=str(index),
            source_order=index,
        )
    )


def _group(stage: OomProbeStage) -> ExecutionGroup:
    return ExecutionGroup(
        index=0,
        segment_index=0,
        stage_indexes=(0,),
        stages=(stage,),
    )


def _patch_ray_orchestration(
    monkeypatch: pytest.MonkeyPatch,
    *,
    task_snapshots: list[tuple[object, ...]],
) -> None:
    context = SimpleNamespace(
        enable_fallback_to_arrow_object_ext_type=False,
        op_resource_reservation_enabled=True,
        op_resource_reservation_ratio=0.5,
        downstream_capacity_backpressure_ratio=0.8,
    )
    RecordingAdapter.applied_flows = []
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray,
        "cluster_resources",
        lambda: {"CPU": 8.0, "object_store_memory": float(2**30)},
    )
    monkeypatch.setattr(DataContext, "get_current", lambda: context)
    monkeypatch.setattr(executor_module, "install_scheduler_diagnostics", lambda mode: None)
    monkeypatch.setattr(executor_module, "capture_public_diagnostics", lambda **kwargs: None)
    monkeypatch.setattr(executor_module, "RayDataStageAdapter", RecordingAdapter)
    monkeypatch.setattr(executor_module, "create_oom_generation_coordinator", object)
    monkeypatch.setattr(
        executor_module,
        "close_oom_generation_coordinator",
        lambda coordinator: None,
    )
    monkeypatch.setattr(
        executor_module,
        "drain_oom_generation",
        lambda coordinator, **kwargs: OomGenerationSnapshot(
            (cast(OomEvidence, kwargs["fallback"]),),
            timed_out=False,
        ),
    )
    monkeypatch.setattr(
        executor_module,
        "discard_oom_generation",
        lambda coordinator, **kwargs: None,
    )

    def tasks_to_dataset(tasks: tuple[object, ...]) -> PassthroughDataset:
        task_snapshots.append(tasks)
        return PassthroughDataset(tasks)

    monkeypatch.setattr(RayDataExecutor, "_tasks_to_dataset", staticmethod(tasks_to_dataset))


def _event_names(caplog: pytest.LogCaptureFixture) -> list[str]:
    events: list[str] = []
    for record in caplog.records:
        try:
            payload = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        event = payload.get("event")
        if isinstance(event, str):
            events.append(event)
    return events


def _events(
    caplog: pytest.LogCaptureFixture,
    event_name: str,
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for record in caplog.records:
        try:
            payload = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("event") == event_name:
            events.append(payload)
    return events


def test_execute_stages_recovers_one_oom_generation_and_filters_durable_episodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stage = OomProbeStage()
    committed_ref = _episode_ref(0)
    pending_ref = _episode_ref(1)
    initial_task = EpisodeRefTask.from_refs((committed_ref, pending_ref))
    task_snapshots: list[tuple[object, ...]] = []
    _patch_ray_orchestration(monkeypatch, task_snapshots=task_snapshots)
    monkeypatch.setattr(executor_module, "get_checkpoint_actor_handle", lambda **kwargs: object())

    def lookup_result_tasks(*, run_id: str, task_ids: tuple[str, ...]) -> tuple[object | None, ...]:
        assert run_id == "run-oom"
        assert task_ids == (initial_task.task_id,)
        return (None,)

    monkeypatch.setattr(executor_module, "lookup_result_tasks", lookup_result_tasks)

    collect_calls = 0

    def collect(
        dataset: PassthroughDataset,
        **kwargs: object,
    ) -> ExecutionResult:
        nonlocal collect_calls
        collect_calls += 1
        if collect_calls == 1:
            raise OomExecutionError(
                "synthetic worker OOM",
                stage_name=stage.name,
                episode_uids=(pending_ref.episode_uid,),
                worker_id="worker-a",
            )
        assert len(dataset.tasks) == 1
        replay_task = dataset.tasks[0]
        assert isinstance(replay_task, EpisodeRefTask)
        replayed_uids = tuple(ref.episode_uid for ref in replay_task.episode_refs)
        return ExecutionResult(outputs=replayed_uids, failures=(), skipped=())

    ledger_path = tmp_path / "oom-flow.json"
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=ledger_path,
    )
    monkeypatch.setattr(executor, "_collect", collect)

    with caplog.at_level(logging.INFO, logger=executor_module.__name__):
        result = executor._execute_stages(
            stages=(stage,),
            groups=(_group(stage),),
            failure_policy=FailurePolicy(max_attempts=1),
            initial_tasks=(initial_task,),
            run_id="run-oom",
            checkpoint_enabled=True,
        )

    assert result.outputs == (committed_ref.episode_uid, pending_ref.episode_uid)
    assert collect_calls == 2
    assert task_snapshots == [
        (initial_task,),
        (initial_task,),
    ]

    first_flow, recovered_flow = RecordingAdapter.applied_flows
    assert (
        first_flow.flow_generation,
        first_flow.parallelism_cap,
        first_flow.batch_size,
        first_flow.recovering,
    ) == (0, 8, 8, False)
    assert (
        recovered_flow.flow_generation,
        recovered_flow.parallelism_cap,
        recovered_flow.batch_size,
        recovered_flow.recovering,
    ) == (1, 4, 8, True)
    assert recovered_flow.execution_condition_digest != first_flow.execution_condition_digest

    controller = executor.oom_flow_controller
    assert controller is not None
    snapshot = controller.snapshot()
    state = snapshot["runs"]["run-oom"]["stages"][stage.name]  # type: ignore[index]
    assert state["generation"] == 1
    assert state["parallelism_cap"] == 4
    assert state["active_pressure"] is False
    assert state["recovering"] is False
    assert state["admission_open"] is True

    events = _event_names(caplog)
    assert events == [
        "stage_resources_resolved",
        "oom_pressure_opened",
        "stage_admission_changed",
        "flow_generation_closed",
        "flow_policy_degraded",
        "stage_admission_changed",
        "stage_resources_resolved",
    ]


@pytest.mark.parametrize("writer_oom", [False, True])
def test_physical_group_oom_degrades_its_own_flow_and_preserves_writer_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer_oom: bool
) -> None:
    first, second = OomProbeStage("validate"), OomProbeStage("quality")
    writer = OomProbeStage("writer", idempotent=False)
    fused = ExecutionGroup(index=0, segment_index=0, stage_indexes=(0, 1), stages=(first, second))
    sink = ExecutionGroup(index=1, segment_index=0, stage_indexes=(2,), stages=(writer,))
    _patch_ray_orchestration(monkeypatch, task_snapshots=[])
    calls = 0

    def collect(dataset, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OomExecutionError(
                "worker killed on memory pressure",
                stage_name=writer.name if writer_oom else fused.name,
                worker_id="failed-worker",
            )
        return ExecutionResult(outputs=dataset.tasks, failures=(), skipped=())

    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=tmp_path / "oom-flow.json",
    )
    monkeypatch.setattr(executor, "_collect", collect)
    task = object()
    args = dict(
        stages=(first, second, writer),
        groups=(fused, sink),
        failure_policy=FailurePolicy(max_attempts=1),
        initial_tasks=(task,),
        run_id="group-oom",
        checkpoint_enabled=False,
    )
    if writer_oom:
        with pytest.raises(OomCircuitBreakerError, match="not replay-safe"):
            executor._execute_stages(**args)
        assert calls == 1
    else:
        result = executor._execute_stages(**args)
        assert result.outputs == (task,)
        assert calls == 2
        assert [f.parallelism_cap for f in RecordingAdapter.applied_flows] == [8, 8, 4, 8]
        state = executor.oom_flow_controller.snapshot()["runs"]["group-oom"]["stages"]
        assert state[fused.name]["generation"] == 1
        assert state[writer.name]["generation"] == 0
        assert not state[writer.name]["breaker_open"]


def test_execute_stages_opens_breaker_without_replaying_non_idempotent_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = OomProbeStage(idempotent=False)
    task_snapshots: list[tuple[object, ...]] = []
    _patch_ray_orchestration(monkeypatch, task_snapshots=task_snapshots)
    collect_calls = 0

    def collect(dataset: PassthroughDataset, **kwargs: object) -> ExecutionResult:
        nonlocal collect_calls
        collect_calls += 1
        raise OomExecutionError(
            "non-idempotent worker OOM",
            stage_name=stage.name,
            episode_uids=("episode-1",),
            worker_id="worker-a",
        )

    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=tmp_path / "oom-flow.json",
    )
    monkeypatch.setattr(executor, "_collect", collect)

    with pytest.raises(OomCircuitBreakerError, match="circuit breaker is open"):
        executor._execute_stages(
            stages=(stage,),
            groups=(_group(stage),),
            failure_policy=FailurePolicy(max_attempts=1),
            initial_tasks=("episode-1",),
            run_id="run-non-idempotent",
            checkpoint_enabled=False,
        )

    assert collect_calls == 1
    assert task_snapshots == [("episode-1",)]
    assert len(RecordingAdapter.applied_flows) == 1
    controller = executor.oom_flow_controller
    assert controller is not None
    snapshot = controller.snapshot()
    state = snapshot["runs"]["run-non-idempotent"]["stages"][stage.name]  # type: ignore[index]
    assert state["generation"] == 0
    assert state["breaker_open"] is True
    assert state["admission_open"] is False


def test_execute_stages_drains_concurrent_generation_evidence_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stage = OomProbeStage()
    task_snapshots: list[tuple[object, ...]] = []
    _patch_ray_orchestration(monkeypatch, task_snapshots=task_snapshots)
    drain_calls: list[tuple[str, int]] = []

    def drain(coordinator: object, **kwargs: object) -> OomGenerationSnapshot:
        drain_calls.append((cast(str, kwargs["stage_name"]), cast(int, kwargs["flow_generation"])))
        return OomGenerationSnapshot(
            (
                OomEvidence(stage.name, ("episode-1",), "worker-a", "first"),
                OomEvidence(stage.name, ("episode-2",), "worker-b", "second"),
            ),
            timed_out=True,
        )

    monkeypatch.setattr(executor_module, "drain_oom_generation", drain)
    collect_calls = 0

    def collect(dataset: PassthroughDataset, **kwargs: object) -> ExecutionResult:
        nonlocal collect_calls
        collect_calls += 1
        if collect_calls == 1:
            raise OomExecutionError(
                "first visible OOM",
                stage_name=stage.name,
                episode_uids=("episode-1",),
                worker_id="worker-a",
            )
        return ExecutionResult(outputs=dataset.tasks, failures=(), skipped=())

    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=tmp_path / "oom-flow.json",
    )
    monkeypatch.setattr(executor, "_collect", collect)

    with caplog.at_level(logging.INFO, logger=executor_module.__name__):
        result = executor._execute_stages(
            stages=(stage,),
            groups=(_group(stage),),
            failure_policy=FailurePolicy(max_attempts=1),
            initial_tasks=("episode-1", "episode-2"),
            run_id="run-concurrent-oom",
            checkpoint_enabled=False,
        )

    assert result.outputs == ("episode-1", "episode-2")
    assert drain_calls == [(stage.name, 0)]
    assert [flow.parallelism_cap for flow in RecordingAdapter.applied_flows] == [8, 4]
    pressure = _events(caplog, "oom_pressure_opened")
    assert len(pressure) == 1
    assert pressure[0]["episode_uids"] == ["episode-1", "episode-2"]
    assert pressure[0]["worker_ids"] == ["worker-a", "worker-b"]
    assert len(_events(caplog, "flow_generation_closed")) == 1
    assert len(_events(caplog, "oom_generation_drain_timed_out")) == 1


def test_fused_group_oom_reuses_physical_stage_ledger_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left = OomProbeStage("decode")
    right = OomProbeStage("sample")
    group = ExecutionGroup(
        index=0,
        segment_index=0,
        stage_indexes=(0, 1),
        stages=(left, right),
    )
    task_snapshots: list[tuple[object, ...]] = []
    _patch_ray_orchestration(monkeypatch, task_snapshots=task_snapshots)
    calls = 0

    def collect(dataset: PassthroughDataset, **kwargs: object) -> ExecutionResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OomExecutionError(
                "fused worker OOM",
                stage_name=left.name,
                episode_uids=("episode-1",),
                worker_id="worker-a",
            )
        return ExecutionResult(outputs=dataset.tasks, failures=(), skipped=())

    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=tmp_path / "oom-flow.json",
    )
    monkeypatch.setattr(executor, "_collect", collect)

    executor._execute_stages(
        stages=(left, right),
        groups=(group,),
        failure_policy=FailurePolicy(max_attempts=1),
        initial_tasks=("episode-1",),
        run_id="run-fused",
        checkpoint_enabled=False,
    )

    assert calls == 2
    first, recovered = RecordingAdapter.applied_flows
    assert first.stage_name == group.name
    assert (first.flow_generation, first.parallelism_cap) == (0, 8)
    assert (recovered.flow_generation, recovered.parallelism_cap) == (1, 4)
    controller = executor.oom_flow_controller
    assert controller is not None
    stages = controller.snapshot()["runs"]["run-fused"]["stages"]  # type: ignore[index]
    assert set(stages) == {group.name}


def test_non_oom_worker_replay_filters_checkpoint_committed_episodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = OomProbeStage()
    committed_ref = _episode_ref(0)
    pending_ref = _episode_ref(1)
    initial_task = EpisodeRefTask.from_refs((committed_ref, pending_ref))
    task_snapshots: list[tuple[object, ...]] = []
    _patch_ray_orchestration(monkeypatch, task_snapshots=task_snapshots)
    monkeypatch.setattr(executor_module, "get_checkpoint_actor_handle", lambda **kwargs: object())
    monkeypatch.setattr(
        executor_module,
        "lookup_result_tasks",
        lambda **kwargs: (None,),
    )
    calls = 0

    def collect(dataset: PassthroughDataset, **kwargs: object) -> ExecutionResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise WorkerExecutionError("worker exited")
        return ExecutionResult(outputs=dataset.tasks, failures=(), skipped=())

    executor = RayDataExecutor(oom_flow_path=tmp_path / "oom-flow.json")
    monkeypatch.setattr(executor, "_collect", collect)

    executor._execute_stages(
        stages=(stage,),
        groups=(_group(stage),),
        failure_policy=FailurePolicy(max_attempts=2),
        initial_tasks=(initial_task,),
        run_id="run-worker-loss",
        checkpoint_enabled=True,
    )

    assert calls == 2
    assert task_snapshots == [
        (initial_task,),
        (initial_task,),
    ]


def test_non_oom_worker_failure_does_not_replay_non_idempotent_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = OomProbeStage(idempotent=False)
    task_snapshots: list[tuple[object, ...]] = []
    _patch_ray_orchestration(monkeypatch, task_snapshots=task_snapshots)
    calls = 0

    def collect(dataset: PassthroughDataset, **kwargs: object) -> ExecutionResult:
        nonlocal calls
        calls += 1
        raise WorkerExecutionError("worker exited")

    executor = RayDataExecutor(oom_flow_path=tmp_path / "oom-flow.json")
    monkeypatch.setattr(executor, "_collect", collect)

    with pytest.raises(WorkerExecutionError, match="worker exited"):
        executor._execute_stages(
            stages=(stage,),
            groups=(_group(stage),),
            failure_policy=FailurePolicy(max_attempts=3),
            initial_tasks=("episode-1",),
            run_id="run-worker-loss",
            checkpoint_enabled=False,
        )

    assert calls == 1


def test_input_dataset_context_drives_flow_and_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_ray_orchestration(monkeypatch, task_snapshots=[])
    default = DataContext.get_current()
    dataset = PassthroughDataset((object(),))
    dataset.context.op_resource_reservation_ratio = 0.23
    dataset.context.downstream_capacity_backpressure_ratio = 0.61
    dataset.context.enable_fallback_to_arrow_object_ext_type = False
    captured = []
    monkeypatch.setattr(
        executor_module,
        "capture_public_diagnostics",
        lambda **kwargs: captured.append(kwargs["context"]),
    )
    executor = RayDataExecutor()
    monkeypatch.setattr(executor, "_collect", lambda *args, **kwargs: ExecutionResult((), (), ()))
    stage = OomProbeStage()
    executor._execute_stages(
        stages=(stage,),
        groups=(_group(stage),),
        failure_policy=FailurePolicy(),
        initial_tasks=(),
        input_dataset=dataset,
        run_id="run",
        checkpoint_enabled=False,
    )
    assert captured == [dataset.context]
    flow = RecordingAdapter.applied_flows[0]
    assert flow.op_resource_reservation_ratio == 0.23
    assert flow.downstream_capacity_backpressure_ratio == 0.61
    assert dataset.context.enable_fallback_to_arrow_object_ext_type is True
    assert default.enable_fallback_to_arrow_object_ext_type is False


@pytest.mark.parametrize("oom", [False, True])
def test_run_scope_retry_fences_old_graph_and_keeps_adaptive_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oom: bool
) -> None:
    from concurrent.futures import Future

    from recipe.executor.ray_data.run_resources import RunResourceBroker, RunResourceScope
    from tests.unit.executor.ray_data.test_resource_admission import NODE, Remote

    _patch_ray_orchestration(monkeypatch, task_snapshots=[])
    monkeypatch.setattr(
        ray, "get", lambda value, **kwargs: value.result() if isinstance(value, Future) else value
    )
    core = RunResourceBroker({NODE: {"CPU": 8}})
    scope = RunResourceScope(Remote(core), "stage1", "stage1")
    executor = RayDataExecutor(
        resource_scope=scope,
        ray_data_profile=RayDataExecutionProfile(task_pool_max_workers=8),
        oom_flow_path=tmp_path / "oom.json",
    )
    stage = OomProbeStage()
    calls = 0

    def collect(dataset, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            if oom:
                raise OomExecutionError(
                    "recoverable OOM",
                    stage_name=stage.name,
                    episode_uids=("episode-1",),
                    worker_id="worker-a",
                )
            raise WorkerExecutionError("recoverable worker loss")
        return ExecutionResult(("episode-1",), (), ())

    monkeypatch.setattr(executor, "_collect", collect)

    def run():
        return executor._execute_stages(
            stages=(stage,),
            groups=(_group(stage),),
            failure_policy=FailurePolicy(),
            initial_tasks=(),
            input_dataset=PassthroughDataset(("episode-1",)),
            run_id="retry",
            checkpoint_enabled=False,
        )

    with pytest.raises(OomExecutionError if oom else WorkerExecutionError):
        run()
    assert run().succeeded
    assert executor.resource_scope.generation == "1"
    assert core.request(scope.for_group(stage.name).as_dict(), "late-old-task", "task") is None
    assert [flow.flow_generation for flow in RecordingAdapter.applied_flows] == [0, int(oom)]
    assert [flow.parallelism_cap for flow in RecordingAdapter.applied_flows] == [8, 4 if oom else 8]
    assert core.snapshot()["grant_count"] == 0
