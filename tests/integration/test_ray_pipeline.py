from __future__ import annotations

# ruff: noqa: E402, I001

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from ray.data import Dataset

from recipe.govern.checkpoint import RunCheckpointRecord, create_run_checkpoint
from recipe.common.core import (
    FailedTask,
    FailureAction,
    FailureCategory,
    FailurePolicy,
    SkippedTask,
    WorkerExecutionError,
)
from recipe.executor.ray_data import RayDataExecutor, RayDataStageAdapter
from recipe.govern.pipeline import ExecutionPlan, Pipeline
from recipe.common.core.fusion import ExecutionGroup, build_physical_plan
from recipe.govern.stages import Stage, StageRole
from recipe.govern.stages.operators import OperatorProperties


def _worker_loss_case(
    marker_path: Path,
    *,
    source_id: str,
    max_attempts: int,
) -> tuple[object, object, ExecutionPlan]:
    @dataclass(frozen=True, slots=True)
    class WorkerLossTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(frozen=True, slots=True)
    class WorkerLossResult:
        task_id: str
        episode_uids: tuple[str, ...]

    class WorkerLossSourceStage(Stage[WorkerLossTask, WorkerLossTask]):
        def __init__(self) -> None:
            super().__init__(name="worker-loss-source", role=StageRole.SOURCE)

        def process(self, task: WorkerLossTask) -> WorkerLossTask:
            return task

    class KillWorkerOnceSinkStage(Stage[WorkerLossTask, WorkerLossResult]):
        def __init__(self) -> None:
            super().__init__(name="kill-worker-once", role=StageRole.SINK)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )

        def process(self, task: WorkerLossTask) -> WorkerLossResult:
            try:
                marker = os.open(marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                pass
            else:
                os.close(marker)
                os._exit(86)
            return WorkerLossResult(task_id=task.task_id, episode_uids=task.episode_uids)

    task = WorkerLossTask(task_id="worker-loss-task", episode_uids=(source_id,))
    expected = WorkerLossResult(task_id=task.task_id, episode_uids=task.episode_uids)
    pipeline = Pipeline.from_stages(
        (WorkerLossSourceStage(), KillWorkerOnceSinkStage()),
        name="worker-loss",
    )
    plan = cast(
        ExecutionPlan,
        SimpleNamespace(
            pipeline=pipeline,
            failure_policy=FailurePolicy(max_attempts=max_attempts),
            is_multi_pass=False,
            physical_plan=build_physical_plan(
                pipeline.stages,
                ((0, (0, 1)),),
                enabled=True,
            ),
        ),
    )
    return task, expected, plan


@pytest.fixture(scope="module", autouse=True)
def local_ray_cluster() -> Iterator[None]:
    ray_temp_dir = tempfile.mkdtemp(prefix="rfc-ray-", dir="/tmp")
    ray.init(
        num_cpus=4,
        include_dashboard=False,
        _temp_dir=ray_temp_dir,
    )
    try:
        yield
    finally:
        ray.shutdown()
        shutil.rmtree(ray_temp_dir, ignore_errors=True)


@pytest.mark.ray
def test_ray_data_actor_pool_size_preserves_task_then_actor_results() -> None:
    class AddOneStage(Stage[int, int]):
        def __init__(self) -> None:
            super().__init__(name="add-one", role=StageRole.PROCESSOR, batch_size=2)

        def process(self, task: int) -> int:
            return task + 1

    class StatefulDoubleStage(Stage[int, int]):
        def __init__(self) -> None:
            super().__init__(name="double", role=StageRole.PROCESSOR, batch_size=2)
            self.multiplier: int | None = None

        def setup(self) -> None:
            self.multiplier = 2

        def process(self, task: int) -> int:
            if self.multiplier is None:
                raise RuntimeError("setup was not called")
            return task * self.multiplier

    def run_pipeline(actor_pool_size: int) -> list[int]:
        dataset: Dataset = ray.data.from_items(
            [{"item": value} for value in range(1, 5)],
            override_num_blocks=2,
        )
        policy = FailurePolicy(max_attempts=1)
        dataset = RayDataStageAdapter(AddOneStage(), failure_policy=policy).apply(dataset)
        dataset = RayDataStageAdapter(
            StatefulDoubleStage(),
            failure_policy=policy,
            actor_pool_size=actor_pool_size,
        ).apply(dataset)
        return sorted(row["item"] for row in dataset.take_all())

    assert run_pipeline(actor_pool_size=1) == run_pipeline(actor_pool_size=2) == [4, 6, 8, 10]


@pytest.mark.ray
def test_ray_executor_can_stop_at_a_stage_boundary() -> None:
    class AddStage(Stage[int, int]):
        def __init__(self, name: str, value: int, role: StageRole) -> None:
            super().__init__(name=name, role=role)
            self.value = value

        def process(self, task: int) -> int:
            return task + self.value

    pipeline = Pipeline.from_stages(
        (
            AddStage("one", 1, StageRole.SOURCE),
            AddStage("ten", 10, StageRole.PROCESSOR),
            AddStage("hundred", 100, StageRole.SINK),
        ),
        name="bounded",
    )
    plan = cast(
        ExecutionPlan,
        SimpleNamespace(
            pipeline=pipeline,
            failure_policy=FailurePolicy(max_attempts=1),
            is_multi_pass=False,
            physical_plan=build_physical_plan(
                pipeline.stages,
                ((0, (0, 1, 2)),),
                enabled=True,
            ),
        ),
    )

    result = RayDataExecutor().execute(
        plan,
        initial_tasks=(0,),
        end_stage_index=2,
    )

    assert result.outputs == (11,)


@pytest.mark.ray
def test_ray_data_task_path_preserves_failure_and_skip_sentinels() -> None:
    failed = FailedTask(
        task_id="failed",
        stage_name="previous",
        episode_uids=(),
        category=FailureCategory.UNKNOWN,
        action=FailureAction.TERMINATE,
        error_type="RuntimeError",
        message="failed",
        attempts=1,
    )
    skipped = SkippedTask(
        task_id="skipped",
        stage_name="previous",
        episode_uids=(),
        reason="skipped",
    )

    class EmitSentinelStage(Stage[str, object]):
        def __init__(self) -> None:
            super().__init__(name="emit-sentinel", role=StageRole.PROCESSOR, batch_size=3)

        def process(self, task: str) -> object:
            if task == "failed":
                return failed
            if task == "skipped":
                return skipped
            return task

    class ProcessNormalStage(Stage[object, str]):
        def __init__(self) -> None:
            super().__init__(name="process-normal", role=StageRole.PROCESSOR, batch_size=3)

        def process(self, task: object) -> str:
            return f"processed:{task}"

    dataset: Dataset = ray.data.from_items(
        [{"item": "failed"}, {"item": "ok"}, {"item": "skipped"}],
        override_num_blocks=1,
    )
    policy = FailurePolicy(max_attempts=1)
    dataset = RayDataStageAdapter(EmitSentinelStage(), failure_policy=policy).apply(dataset)
    dataset = RayDataStageAdapter(ProcessNormalStage(), failure_policy=policy).apply(dataset)

    items = [row["item"] for row in dataset.take_all()]
    assert [item for item in items if isinstance(item, str)] == ["processed:ok"]
    assert [item for item in items if isinstance(item, FailedTask)] == [failed]
    assert [item for item in items if isinstance(item, SkippedTask)] == [skipped]


@pytest.mark.ray
def test_ray_worker_loss_retries_and_checkpoint_replay_is_idempotent(tmp_path: Path) -> None:
    from recipe.govern.checkpoint.ray_actor import (
        create_or_get_checkpoint_actor,
        shutdown_checkpoint_actor,
    )

    run_id = "worker-loss-retry"
    source_id = "episode-worker-loss"
    marker_path = tmp_path / "worker-killed"
    task, expected, plan = _worker_loss_case(
        marker_path,
        source_id=source_id,
        max_attempts=2,
    )
    checkpoint_path = tmp_path / "checkpoint"
    create_run_checkpoint(
        checkpoint_path,
        record=RunCheckpointRecord(
            run_id=run_id,
            plan_fingerprint=hashlib.sha256(b"worker-loss-plan").hexdigest(),
            source_fingerprint=hashlib.sha256(source_id.encode("utf-8")).hexdigest(),
        ),
    )
    actor = create_or_get_checkpoint_actor(
        checkpoint_path, run_id=run_id, result_protocol="result-shard/v1"
    )

    try:
        first = RayDataExecutor().execute(
            plan,
            initial_tasks=(task,),
            run_id=run_id,
            checkpoint_enabled=True,
        )
        assert first.failures == ()
        assert first.outputs == (expected,)
        assert marker_path.exists()
        commits = ray.get(actor.lookup_result_tasks.remote([task.task_id]))
        assert commits == [None]

        replay = RayDataExecutor().execute(
            plan,
            initial_tasks=(task,),
            run_id=run_id,
            checkpoint_enabled=True,
        )
        assert replay.failures == ()
        assert replay.outputs == first.outputs
        commits = ray.get(actor.lookup_result_tasks.remote([task.task_id]))
        assert commits == [None]
    finally:
        shutdown_checkpoint_actor(run_id=run_id)


@pytest.mark.ray
def test_exhausted_ray_worker_loss_is_normalized(tmp_path: Path) -> None:
    task, _, plan = _worker_loss_case(
        tmp_path / "worker-killed-without-retry",
        source_id="episode-worker-loss-exhausted",
        max_attempts=1,
    )

    with pytest.raises(WorkerExecutionError) as error_info:
        RayDataExecutor().execute(plan, initial_tasks=(task,), run_id="worker-loss-exhausted")

    assert error_info.value.backend_error_type == "WorkerCrashedError"
    assert error_info.value.run_id == "worker-loss-exhausted"
    assert error_info.value.stage_names == ("worker-loss-source", "kill-worker-once")
    assert error_info.value.max_attempts == 1


@pytest.mark.ray
@pytest.mark.parametrize("actor_stage", [False, True])
def test_logical_stage_metrics_are_exact_for_fused_task_and_actor_groups(
    actor_stage: bool,
) -> None:
    @dataclass(frozen=True, slots=True)
    class MetricTask:
        task_id: str
        episode_uids: tuple[str, ...]

    class MetricStage(Stage[MetricTask, MetricTask]):
        def __init__(self, name: str, role: StageRole) -> None:
            super().__init__(name=name, role=role, batch_size=2)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )

        def process(self, task: MetricTask) -> MetricTask:
            return task

    class MetricActorStage(MetricStage):
        def setup(self) -> None:
            pass

    stage_type = MetricActorStage if actor_stage else MetricStage
    stages = (
        stage_type("logical-a", StageRole.SOURCE),
        stage_type("logical-b", StageRole.SINK),
    )
    pipeline = Pipeline.from_stages(stages, name="metrics-fusion")
    group = ExecutionGroup(0, 0, (0, 1), stages)
    plan = cast(
        ExecutionPlan,
        SimpleNamespace(
            pipeline=pipeline,
            failure_policy=FailurePolicy(max_attempts=1),
            is_multi_pass=False,
            physical_plan=SimpleNamespace(groups=(group,)),
        ),
    )
    tasks = (
        MetricTask("task-a", ("episode-a",)),
        MetricTask("task-b", ("episode-b",)),
    )

    fused = RayDataExecutor(collect_stage_metrics=True).execute(
        plan,
        initial_tasks=tasks,
        run_id=f"metrics-{'actor' if actor_stage else 'task'}",
    )
    unfused_stages = (
        stage_type("logical-a", StageRole.SOURCE),
        stage_type("logical-b", StageRole.SINK),
    )
    unfused_pipeline = Pipeline.from_stages(unfused_stages, name="metrics-unfused")
    unfused_plan = cast(
        ExecutionPlan,
        SimpleNamespace(
            pipeline=unfused_pipeline,
            failure_policy=FailurePolicy(max_attempts=1),
            is_multi_pass=False,
            physical_plan=SimpleNamespace(
                groups=(
                    ExecutionGroup(0, 0, (0,), (unfused_stages[0],)),
                    ExecutionGroup(1, 0, (1,), (unfused_stages[1],)),
                )
            ),
        ),
    )
    unfused = RayDataExecutor(collect_stage_metrics=True).execute(
        unfused_plan,
        initial_tasks=tasks,
        run_id=f"metrics-unfused-{'actor' if actor_stage else 'task'}",
    )

    assert fused.outputs == tasks
    assert unfused.outputs == fused.outputs
    assert fused.stage_metrics is not None
    assert unfused.stage_metrics is not None
    summaries = {item.logical_stage_name: item for item in fused.stage_metrics.stages}
    unfused_summaries = {item.logical_stage_name: item for item in unfused.stage_metrics.stages}
    assert set(summaries) == {"logical-a", "logical-b"}
    for summary in summaries.values():
        assert summary.input_count == summary.output_count == summary.processed_count == 2
        assert summary.batch_count >= 1
        assert summary.attempt_count == 2
        assert summary.attempt_service_duration_count == 2
        assert summary.active_wall_time_seconds is not None
        assert summary.physical_group_names == ("fusion[logical-a+logical-b]",)
        assert summary.complete is True
        unfused_summary = unfused_summaries[summary.logical_stage_name]
        assert (
            unfused_summary.input_count,
            unfused_summary.output_count,
            unfused_summary.processed_count,
            unfused_summary.attempt_count,
        ) == (
            summary.input_count,
            summary.output_count,
            summary.processed_count,
            summary.attempt_count,
        )
