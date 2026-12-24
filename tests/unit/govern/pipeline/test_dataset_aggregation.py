from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recipe.common.core import (
    AggregateEpisodeRecord,
    ContractError,
    DatasetAggregateTask,
    DatasetManifest,
    EpisodeRef,
    SourceRef,
)
from recipe.common.core.errors import (
    EpisodeDataError,
    ExecutionError,
    FailureAction,
    FailureCategory,
    FailurePolicy,
)
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask
from recipe.executor.base import StageAdapter
from recipe.govern.pipeline.aggregation import (
    aggregate_plan_inputs,
    execute_aggregates,
    run_dataset_aggregates,
)
from recipe.govern.pipeline.dataset_publication_index import DatasetPublicationIndex
from recipe.govern.stages.aggregates import DatasetAggregateStage
from recipe.govern.stages.writers import GovernanceSidecarWriter


class _RecordingAggregate(DatasetAggregateStage):
    def __init__(
        self,
        name: str,
        calls: list[tuple[str, str]],
        events: list[str] | None = None,
    ) -> None:
        super().__init__(name=name)
        self._calls = calls
        self._events = events

    def setup_on_node(self) -> None:
        if self._events is not None:
            self._events.append(f"{self.name}:setup_on_node")

    def setup(self) -> None:
        if self._events is not None:
            self._events.append(f"{self.name}:setup")

    def aggregate(self, task: DatasetAggregateTask) -> Mapping[str, Any]:
        self._calls.append((task.manifest.dataset_uri.rsplit("/", maxsplit=1)[-1], self.name))
        if self._events is not None:
            self._events.append(f"{self.name}:process:{task.manifest.dataset_uri}")
        return {"episodes": [record.episode_uid for record in task.episodes]}


def _record(dataset: str, uid: str, order: int) -> AggregateEpisodeRecord:
    return AggregateEpisodeRecord.from_dict(
        {
            "activity": "active",
            "episode_uid": uid,
            "fps": 30.0,
            "frame_count": 1,
            "operator_results": {},
            "source_ref": {
                "data_path": None,
                "dataset_uri": f"file:///{dataset}",
                "episode_key": uid,
                "format_name": "lerobot_v21",
                "source_order": order,
            },
            "source_to_episode_fields": {},
            "task_description": "task",
            "terminal_outcome": "passed",
        }
    )


def _two_dataset_plans() -> tuple[DatasetTaskPlan, ...]:
    plans = []
    for dataset in ("dataset-b", "dataset-a"):
        records = (_record(dataset, f"{dataset}-0", 0), _record(dataset, f"{dataset}-1", 1))
        refs = tuple(
            EpisodeRef(
                record.episode_uid,
                SourceRef(
                    "lerobot_v21",
                    record.source_ref.dataset_uri,
                    record.source_ref.episode_key,
                    record.source_ref.source_order,
                ),
                frame_count=record.frame_count,
            )
            for record in records
        )
        manifest = DatasetManifest(
            "lerobot_v21",
            f"file:///{dataset}",
            f"file:///{dataset}/meta/episodes.jsonl",
            expected_episode_count=len(refs),
        )
        plans.append(
            DatasetTaskPlan(
                manifest,
                (EpisodeRefTask(refs),),
                {"reader": {"dataset": dataset}},
            )
        )
    return tuple(plans)


@dataclass(frozen=True, slots=True)
class _TerminalResult:
    aggregate_episodes: tuple[AggregateEpisodeRecord, ...]


def _writer_result(*records: AggregateEpisodeRecord) -> _TerminalResult:
    return _TerminalResult(records)


def _complete_writer_results() -> tuple[_TerminalResult, ...]:
    return tuple(
        _writer_result(*(_record(dataset, f"{dataset}-{order}", order) for order in range(2)))
        for dataset in ("dataset-a", "dataset-b")
    )


def test_dataset_aggregates_run_once_per_dataset_in_recipe_order() -> None:
    calls: list[tuple[str, str]] = []
    events: list[str] = []
    stages = (
        _RecordingAggregate("first", calls, events),
        _RecordingAggregate("second", calls, events),
    )

    merged = run_dataset_aggregates(
        stages=stages,
        plans=_two_dataset_plans(),
        results=_complete_writer_results(),
    )

    assert calls == [
        ("dataset-a", "first"),
        ("dataset-a", "second"),
        ("dataset-b", "first"),
        ("dataset-b", "second"),
    ]
    assert set(merged) == {"file:///dataset-a", "file:///dataset-b"}
    assert merged["file:///dataset-a"] == {
        "reader": {"dataset": "dataset-a"},
        "first": {"episodes": ["dataset-a-0", "dataset-a-1"]},
        "second": {"episodes": ["dataset-a-0", "dataset-a-1"]},
    }
    assert events == [
        "first:setup_on_node",
        "first:setup",
        "second:setup_on_node",
        "second:setup",
        "first:process:file:///dataset-a",
        "second:process:file:///dataset-a",
        "first:process:file:///dataset-b",
        "second:process:file:///dataset-b",
    ]


@pytest.mark.parametrize(
    "records",
    [
        _complete_writer_results()[:-1],
        (*_complete_writer_results(), _complete_writer_results()[0]),
        (
            _writer_result(_record("dataset-a", "unknown", 2)),
            _complete_writer_results()[1],
        ),
        (
            _writer_result(
                replace(
                    _record("dataset-a", "dataset-a-0", 0),
                    source_ref=SourceRef("lerobot_v21", "file:///dataset-b", "dataset-a-0", 0),
                )
            ),
            _writer_result(_record("dataset-a", "dataset-a-1", 1)),
            _complete_writer_results()[1],
        ),
    ],
    ids=("missing", "duplicate", "unknown", "cross-dataset"),
)
def test_dataset_aggregates_reject_invalid_terminal_coverage_before_running(
    records: tuple[_TerminalResult, ...],
) -> None:
    calls: list[tuple[str, str]] = []

    with pytest.raises(ContractError):
        run_dataset_aggregates(
            stages=(_RecordingAggregate("aggregate", calls),),
            plans=_two_dataset_plans(),
            results=records,
        )

    assert calls == []


def test_governance_writer_merge_requires_exact_prepared_results_and_copies_values() -> None:
    plans = _two_dataset_plans()
    writer = GovernanceSidecarWriter()
    merged = {
        plan.manifest.dataset_uri: {"aggregate": {"members": [plan.manifest.dataset_uri]}}
        for plan in plans
    }

    with pytest.raises(ContractError, match="prepare"):
        writer.merge_dataset_operator_results(merged)

    writer.prepare(plans, run_id="aggregate-merge", governance_plan_fingerprint="a" * 64)
    with pytest.raises(ContractError, match="differ"):
        writer.merge_dataset_operator_results({})

    writer.merge_dataset_operator_results(merged)
    merged[plans[0].manifest.dataset_uri]["aggregate"]["members"].append("mutated")
    assert writer._dataset_operator_results[plans[0].manifest.dataset_uri] == {
        "reader": {"dataset": "dataset-b"},
        "aggregate": {"members": [plans[0].manifest.dataset_uri]},
    }

    with pytest.raises(ContractError, match="changed"):
        writer.merge_dataset_operator_results(
            {plan.manifest.dataset_uri: {"aggregate": {"members": ["changed"]}} for plan in plans}
        )

    writer._finalized = True
    with pytest.raises(ContractError, match="finalize"):
        writer.merge_dataset_operator_results(merged)


@pytest.mark.parametrize("skip", [False, True])
def test_dataset_aggregate_terminal_preserves_failure_identity(skip: bool) -> None:
    plan = _two_dataset_plans()[0]
    manifest = plan.manifest

    class BrokenAggregate(DatasetAggregateStage):
        properties = SimpleNamespace(allows_task_skip=True)

        def aggregate(self, task):
            raise EpisodeDataError("missing trajectory input")

    stage = BrokenAggregate(name="diagnostic")

    def execute(
        pipeline, *, tasks, task_identity, task_coverage, terminal_event_consumer, **kwargs
    ):
        (task,) = tasks
        adapter = StageAdapter(
            pipeline.stages[1], failure_policy=kwargs["failure_policy"], run_id=kwargs["run_id"]
        )
        result = adapter.process_batch((task,))
        (terminal,) = result.skipped if skip else result.failures
        assert terminal.task_id == manifest.dataset_id
        assert task_identity(terminal) == task_identity(task)
        assert task_coverage(terminal) == task_coverage(task)
        terminal_event_consumer(terminal)

    with pytest.raises(
        ContractError if skip else ExecutionError, match="missing trajectory input"
    ) as exc:
        execute_aggregates(
            aggregate_plan_inputs((plan,), lambda uri: (_complete_writer_results()[1],)),
            stages=(stage,),
            executor=SimpleNamespace(execute_task_stream=execute),
            run_id="aggregate-diagnostics",
            failure_policy=FailurePolicy(
                allow_skip=skip,
                exhausted_action=FailureAction.SKIP if skip else FailureAction.TERMINATE,
            ),
        )
    assert manifest.dataset_id in str(exc.value)
    assert stage.name in str(exc.value)
    assert "aggregate-diagnostics" in str(exc.value)
    if isinstance(exc.value, ExecutionError):
        assert exc.value.category is FailureCategory.EPISODE_DATA


def test_dataset_result_index_is_created_only_for_filtered_reads(tmp_path: Path) -> None:
    with (
        closing(DatasetPublicationIndex(tmp_path)) as index,
        closing(sqlite3.connect(index.path)) as db,
    ):
        query = "SELECT name FROM sqlite_master WHERE type='index' AND name='result_dataset'"
        assert tuple(index.iter_results()) == ()
        assert db.execute(query).fetchone() is None
        assert tuple(index.iter_results("file:///dataset-a")) == ()
        assert db.execute(query).fetchone() == ("result_dataset",)
