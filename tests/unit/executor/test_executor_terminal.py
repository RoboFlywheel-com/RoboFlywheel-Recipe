# ruff: noqa: E402, I001
from __future__ import annotations

from tests.collection_fixtures import load_test_collection

from collections.abc import Iterator

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core import ContractError, FailureAction, FailureCategory
from recipe.common.core.tasks import FailedTask, SkippedTask
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor


class _Rows:
    def __init__(self, *items: object) -> None:
        self._items = items

    def iter_rows(self) -> Iterator[dict[str, object]]:
        for item in self._items:
            yield {"item": item}


def _failure() -> FailedTask:
    return FailedTask(
        task_id="failed-task",
        stage_name="stage",
        episode_uids=("episode-b",),
        category=FailureCategory.UNKNOWN,
        action=FailureAction.TERMINATE,
        error_type="RuntimeError",
        message="failed",
        attempts=1,
    )


def _skip() -> SkippedTask:
    return SkippedTask(
        task_id="skipped-task",
        stage_name="stage",
        episode_uids=("episode-c",),
        reason="filtered",
    )


def test_collect_can_stream_all_terminal_events_without_retaining_rows() -> None:
    failure = _failure()
    skipped = _skip()
    observed: list[object] = []

    result = RayDataExecutor._collect(
        _Rows("output-a", failure, skipped, "output-d"),  # type: ignore[arg-type]
        run_id="run-1",
        stage_names=("stage",),
        max_attempts=1,
        terminal_event_consumer=observed.append,
        materialize_terminal=False,
    )

    assert observed == ["output-a", failure, skipped, "output-d"]
    assert result == ExecutionResult(
        outputs=(),
        failures=(),
        skipped=(),
        output_count=2,
        failure_count=1,
        skipped_count=1,
    )
    assert not result.succeeded


def test_collect_preserves_success_only_consumer_compatibility() -> None:
    observed: list[object] = []

    result = RayDataExecutor._collect(
        _Rows("a", "b"),  # type: ignore[arg-type]
        run_id=None,
        stage_names=("stage",),
        max_attempts=1,
        terminal_consumer=observed.append,
    )

    assert observed == ["a", "b"]
    assert result.outputs == ()
    assert result.output_count == 2
    assert result.succeeded


def test_collect_requires_event_consumer_when_rows_are_not_materialized() -> None:
    with pytest.raises(ContractError, match="requires terminal_event_consumer"):
        RayDataExecutor._collect(
            _Rows("a"),  # type: ignore[arg-type]
            run_id=None,
            stage_names=("stage",),
            max_attempts=1,
            materialize_terminal=False,
        )


def test_execution_result_counts_cannot_be_smaller_than_retained_rows() -> None:
    with pytest.raises(ValueError, match="failure_count"):
        ExecutionResult(
            outputs=(),
            failures=(_failure(),),
            skipped=(),
            failure_count=0,
        )


def test_checkpoint_oom_recovery_replays_whole_uncommitted_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.executor.ray_data import executor as executor_module
    from recipe.govern.stages.readers import LeRobotReader

    plan = LeRobotReader(
        [str(load_test_collection() / "lerobot_sample_dataset")], max_episodes_per_task=100
    ).build_task_plans()[0]
    task = plan.tasks[0]
    first_uid, second_uid = (ref.episode_uid for ref in task.episode_refs)

    def lookup(**kwargs: object) -> tuple[object | None, ...]:
        assert kwargs == {
            "run_id": "run-1",
            "task_ids": (task.task_id,),
        }
        return (None,)

    monkeypatch.setattr(executor_module, "lookup_result_tasks", lookup)

    pending = executor_module._filter_checkpoint_committed_tasks((task,), run_id="run-1")

    assert len(pending) == 1
    assert [ref.episode_uid for ref in pending[0].episode_refs] == [first_uid, second_uid]


def test_checkpoint_oom_recovery_drops_fully_committed_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.executor.ray_data import executor as executor_module
    from recipe.govern.stages.readers import LeRobotReader

    task = (
        LeRobotReader(
            [str(load_test_collection() / "lerobot_sample_dataset")], max_episodes_per_task=100
        )
        .build_task_plans()[0]
        .tasks[0]
    )
    monkeypatch.setattr(
        executor_module,
        "lookup_result_tasks",
        lambda **kwargs: tuple(object() for _ in kwargs["task_ids"]),
    )

    assert executor_module._filter_checkpoint_committed_tasks((task,), run_id="run-1") == ()


def test_checkpoint_oom_recovery_rejects_partial_unknown_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import dataclass

    from recipe.executor.ray_data import executor as executor_module

    @dataclass(frozen=True)
    class UnknownTask:
        episode_uids: tuple[str, ...]

    monkeypatch.setattr(
        executor_module,
        "lookup_result_tasks",
        lambda **kwargs: (None,),
    )

    with pytest.raises(ContractError, match="complete Task identities"):
        executor_module._filter_checkpoint_committed_tasks(
            (UnknownTask(("episode-a", "episode-b")),),
            run_id="run-1",
        )


def test_collect_reports_missing_stage_identity_for_empty_chain() -> None:
    class OomRows:
        def iter_rows(self) -> Iterator[dict[str, object]]:
            raise MemoryError("out of memory")
            yield  # pragma: no cover

    with pytest.raises(ContractError, match="empty execution chain"):
        RayDataExecutor._collect(
            OomRows(),  # type: ignore[arg-type]
            run_id="run-1",
            stage_names=(),
            max_attempts=1,
        )


def test_fused_group_rejects_different_ray_stage_overrides() -> None:
    from types import SimpleNamespace

    from recipe.common.core import ConfigurationError
    from recipe.executor import RayDataExecutionProfile, StageFlowOverride
    from recipe.common.core.fusion import ExecutionGroup

    first = SimpleNamespace(name="first")
    second = SimpleNamespace(name="second")
    group = ExecutionGroup(
        index=0,
        segment_index=0,
        stage_indexes=(0, 1),
        stages=(first, second),  # type: ignore[arg-type]
    )
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={"second": StageFlowOverride(task_pool_max_workers=2)}
        )
    )

    with pytest.raises(ConfigurationError, match="fused Stages must resolve identical"):
        executor._validate_fused_group_overrides(group)


def test_fused_group_accepts_identical_ray_stage_overrides() -> None:
    from types import SimpleNamespace

    from recipe.executor import RayDataExecutionProfile, StageFlowOverride
    from recipe.common.core.fusion import ExecutionGroup

    first = SimpleNamespace(name="first")
    second = SimpleNamespace(name="second")
    group = ExecutionGroup(
        index=0,
        segment_index=0,
        stage_indexes=(0, 1),
        stages=(first, second),  # type: ignore[arg-type]
    )
    override = StageFlowOverride(task_pool_max_workers=2, task_max_calls=10)
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={"first": override, "second": override}
        )
    )

    executor._validate_fused_group_overrides(group)
