from __future__ import annotations

from threading import Barrier, current_thread

import pytest

pytest.importorskip("ray")

from recipe.common.core import DatasetManifest, DatasetTask
from recipe.common.core.stage import Stage, StageRole
from recipe.common.observability import (
    CorrelationContext,
    bind_log_context,
    current_correlation_context,
)
from recipe.executor.ray_data import RayDataExecutor


def _tasks(count: int) -> tuple[DatasetTask, ...]:
    return tuple(
        DatasetTask(
            DatasetManifest(
                "lerobot_v21",
                f"file:///dataset-{index}",
                f"file:///dataset-{index}/meta/episodes.jsonl",
            )
        )
        for index in range(count)
    )


def test_dataset_plan_tasks_run_concurrently_and_keep_results() -> None:
    barrier = Barrier(2)

    class SafeStage(Stage[DatasetTask, DatasetTask]):
        dataset_plan_parallel_safe = True

        def __init__(self) -> None:
            super().__init__(name="safe", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            if task.manifest.dataset_uri.endswith(("-0", "-1")):
                barrier.wait(timeout=3)
            context = current_correlation_context()
            return task.with_operator_result(
                "thread",
                {"name": current_thread().name, "run": None if context is None else context.run_id},
            )

    tasks = _tasks(9)
    stage = SafeStage()
    with bind_log_context(CorrelationContext("plan-run")):
        result = tuple(RayDataExecutor().process_dataset_plan_tasks(tasks, (stage,), stage.process))

    assert {task.dataset_id for task in result} == {task.dataset_id for task in tasks}
    assert all(task.operator_results["thread"]["name"] != current_thread().name for task in result)
    assert all(task.operator_results["thread"]["run"] == "plan-run" for task in result)


def test_dataset_plan_tasks_keep_unsafe_stage_serial() -> None:
    class UnsafeStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="unsafe", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            return task.with_operator_result("thread", {"name": current_thread().name})

    stage = UnsafeStage()
    result = tuple(RayDataExecutor().process_dataset_plan_tasks(_tasks(2), (stage,), stage.process))

    assert [task.operator_results["thread"]["name"] for task in result] == [
        current_thread().name,
        current_thread().name,
    ]
