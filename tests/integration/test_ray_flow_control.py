from __future__ import annotations

# ruff: noqa: E402, I001

import os
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core import FailurePolicy
from recipe.executor import (
    ActorPoolMode,
    ActorPoolProfile,
    RayDataExecutionProfile,
    StageFlowOverride,
)
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.stages import Stage, StageRole
from recipe.govern.stages.operators import OperatorProperties


@pytest.fixture(scope="module", autouse=True)
def local_ray_cluster() -> Iterator[None]:
    ray_temp_dir = tempfile.mkdtemp(prefix="rfc-flow-ray-", dir="/tmp")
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


def _create_tracker():
    @ray.remote(num_cpus=0)
    class FlowTracker:
        def __init__(self) -> None:
            self.active: dict[str, int] = {}
            self.max_active: dict[str, int] = {}
            self.identities: dict[str, set[str]] = {}
            self.task_ids: dict[str, list[str]] = {}

        def enter(self, category: str, identity: str, task_id: str) -> None:
            active = self.active.get(category, 0) + 1
            self.active[category] = active
            self.max_active[category] = max(self.max_active.get(category, 0), active)
            self.identities.setdefault(category, set()).add(identity)
            self.task_ids.setdefault(category, []).append(task_id)

        def exit(self, category: str) -> None:
            self.active[category] -= 1

        def observe(self, category: str, identity: str) -> None:
            self.identities.setdefault(category, set()).add(identity)

        def snapshot(self) -> dict[str, object]:
            return {
                "active": dict(self.active),
                "max_active": dict(self.max_active),
                "identities": {
                    category: sorted(values) for category, values in self.identities.items()
                },
                "task_ids": {category: list(values) for category, values in self.task_ids.items()},
            }

    return FlowTracker.remote()


def _task_stage_case(tracker: object, *, stage_name: str, delay: float):
    @dataclass(frozen=True, slots=True)
    class FlowTask:
        task_id: str

    @dataclass(frozen=True, slots=True)
    class FlowResult:
        task_id: str
        worker_id: str
        pid: int

    class TaskFlowStage(Stage[FlowTask, FlowResult]):
        def __init__(self) -> None:
            super().__init__(name=stage_name, role=StageRole.PROCESSOR, batch_size=1)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )

        def process(self, task: FlowTask) -> FlowResult:
            worker_id = str(ray.get_runtime_context().get_worker_id())
            ray.get(tracker.enter.remote(stage_name, worker_id, task.task_id))
            try:
                time.sleep(delay)
            finally:
                ray.get(tracker.exit.remote(stage_name))
            return FlowResult(task.task_id, worker_id, os.getpid())

    return TaskFlowStage(), tuple(FlowTask(f"task-{index}") for index in range(8)), FlowResult


def _actor_stage_case(tracker: object, *, stage_name: str):
    @dataclass(frozen=True, slots=True)
    class ActorTask:
        task_id: str

    @dataclass(frozen=True, slots=True)
    class ActorResult:
        task_id: str
        actor_id: str
        worker_id: str

    class ActorFlowStage(Stage[ActorTask, ActorResult]):
        def __init__(self) -> None:
            super().__init__(name=stage_name, role=StageRole.PROCESSOR, batch_size=1)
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
            ray.get(tracker.observe.remote(f"{stage_name}:setup", self.actor_id))

        def process(self, task: ActorTask) -> ActorResult:
            ray.get(tracker.enter.remote(stage_name, self.actor_id, task.task_id))
            try:
                time.sleep(0.2)
            finally:
                ray.get(tracker.exit.remote(stage_name))
            return ActorResult(task.task_id, self.actor_id, self.worker_id)

    return (
        ActorFlowStage(),
        tuple(ActorTask(f"task-{index}") for index in range(12)),
        ActorResult,
    )


def _execute(
    stage: Stage[object, object],
    tasks: tuple[object, ...],
    *,
    profile: RayDataExecutionProfile,
):
    return RayDataExecutor(
        ray_data_profile=profile,
        enable_auto_fusion=False,
    )._execute_stages(
        stages=(stage,),
        groups=None,
        failure_policy=FailurePolicy(max_attempts=1),
        initial_tasks=tasks,
        run_id=None,
        checkpoint_enabled=False,
    )


def test_real_task_pool_never_exceeds_configured_parallelism_cap() -> None:
    tracker = _create_tracker()
    stage, tasks, result_type = _task_stage_case(
        tracker,
        stage_name="task-cap",
        delay=0.2,
    )

    result = _execute(
        stage,
        tasks,
        profile=RayDataExecutionProfile(task_pool_max_workers=2),
    )
    snapshot = ray.get(tracker.snapshot.remote())

    assert result.failures == ()
    assert result.skipped == ()
    assert all(isinstance(output, result_type) for output in result.outputs)
    assert {output.task_id for output in result.outputs} == {task.task_id for task in tasks}
    assert 1 <= snapshot["max_active"]["task-cap"] <= 2
    assert snapshot["active"]["task-cap"] == 0
    assert 1 <= len(snapshot["identities"]["task-cap"]) <= 2


def test_real_actor_pools_honor_fixed_and_bounded_worker_limits() -> None:
    fixed_tracker = _create_tracker()
    fixed_stage, fixed_tasks, fixed_result_type = _actor_stage_case(
        fixed_tracker,
        stage_name="actor-fixed",
    )
    fixed = _execute(
        fixed_stage,
        fixed_tasks[:8],
        profile=RayDataExecutionProfile(
            actor_pool=ActorPoolProfile.fixed(2),
            normal_max_tasks_in_flight_per_actor=2,
        ),
    )
    fixed_snapshot = ray.get(fixed_tracker.snapshot.remote())

    assert all(isinstance(output, fixed_result_type) for output in fixed.outputs)
    assert len(fixed_snapshot["identities"]["actor-fixed:setup"]) == 2
    assert len({output.actor_id for output in fixed.outputs}) == 2
    assert fixed_snapshot["max_active"]["actor-fixed"] == 2

    bounded_tracker = _create_tracker()
    bounded_stage, bounded_tasks, bounded_result_type = _actor_stage_case(
        bounded_tracker,
        stage_name="actor-bounded",
    )
    bounded = _execute(
        bounded_stage,
        bounded_tasks,
        profile=RayDataExecutionProfile(
            actor_pool=ActorPoolProfile(
                mode=ActorPoolMode.BOUNDED_AUTO,
                min_workers=2,
                initial_workers=2,
                max_workers=3,
            ),
            normal_max_tasks_in_flight_per_actor=2,
        ),
    )
    bounded_snapshot = ray.get(bounded_tracker.snapshot.remote())
    setup_actor_ids = bounded_snapshot["identities"]["actor-bounded:setup"]

    assert all(isinstance(output, bounded_result_type) for output in bounded.outputs)
    assert 2 <= len(setup_actor_ids) <= 3
    assert 2 <= len({output.actor_id for output in bounded.outputs}) <= 3
    assert 2 <= bounded_snapshot["max_active"]["actor-bounded"] <= 3


def test_actor_pool_grows_when_only_one_batch_per_actor_is_allowed() -> None:
    tracker = _create_tracker()
    stage, tasks, result_type = _actor_stage_case(tracker, stage_name="actor-no-prefetch")
    result = _execute(
        stage,
        tasks,
        profile=RayDataExecutionProfile(
            actor_pool=ActorPoolProfile(max_workers=3),
        ),
    )
    snapshot = ray.get(tracker.snapshot.remote())
    assert result.failures == ()
    assert all(isinstance(output, result_type) for output in result.outputs)
    assert {output.task_id for output in result.outputs} == {task.task_id for task in tasks}
    assert 2 <= snapshot["max_active"]["actor-no-prefetch"] <= 3
    assert snapshot["active"]["actor-no-prefetch"] == 0


def test_real_task_max_calls_recycles_workers_without_losing_results() -> None:
    tracker = _create_tracker()
    stage, tasks, result_type = _task_stage_case(
        tracker,
        stage_name="task-recycle",
        delay=0.01,
    )
    tasks = tasks[:6]

    result = _execute(
        stage,
        tasks,
        profile=RayDataExecutionProfile(
            stage_overrides={
                "task-recycle": StageFlowOverride(
                    task_pool_max_workers=1,
                    task_max_calls=2,
                )
            }
        ),
    )

    assert all(isinstance(output, result_type) for output in result.outputs)
    assert Counter(output.task_id for output in result.outputs) == Counter(
        task.task_id for task in tasks
    )
    calls_by_worker = Counter(output.worker_id for output in result.outputs)
    assert len(calls_by_worker) >= 3
    assert max(calls_by_worker.values()) <= 2
    assert result.failures == ()
    assert result.skipped == ()
