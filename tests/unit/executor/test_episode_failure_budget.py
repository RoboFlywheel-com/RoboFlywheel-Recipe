"""Task x logical Stage budgets use complete Episode facts, never helper ratios."""

from __future__ import annotations

import json
import pickle

import pytest

from recipe.common.core import (
    ConfigurationError,
    ContractError,
    Episode,
    EpisodeDataError,
    EpisodeExecutionError,
    EpisodeRef,
    EpisodeTask,
    ExecutionContext,
    FailureCategory,
    FailurePolicy,
    GovernanceOutcome,
    PermanentEpisodeDataError,
    SourceRef,
    TaskStageFailureBudgetError,
)
from recipe.common.core.conditional import StageCondition, StageExecutionRule
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.executor.base import StageAdapter


def make_task(count: int) -> EpisodeTask:
    return EpisodeTask.from_episodes(
        Episode(
            EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot_v21",
                    dataset_uri="file:///fixture",
                    episode_key=str(i),
                    source_order=i,
                ),
                frame_count=1,
            )
        )
        for i in range(count)
    )


class BudgetOperator(Operator):
    def __init__(self, *, failures=(), filters=(), mode="typed", name="budget"):
        super().__init__(
            name=name,
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.failures = set(failures)
        self.filters = set(filters)
        self.mode = mode
        self.visited = []

    def process_episode(self, episode):
        index = int(episode.source_ref.episode_key)
        self.visited.append(index)
        if index in self.filters:
            episode.mark_filtered(self.name, "filtered")
        elif index in self.failures:
            if self.mode == "typed":
                raise EpisodeExecutionError(
                    "temporary exhausted request",
                    context=ExecutionContext(
                        stage_name=self.name,
                        episode_uid=episode.episode_uid,
                    ),
                )
            if self.mode == "data":
                raise EpisodeDataError("invalid data")
            if self.mode == "explicit":
                episode.mark_failed(self.name, "explicit failure")
            elif self.mode == "unknown":
                raise RuntimeError("unknown error")
            elif self.mode == "contract":
                raise ContractError("bad contract")
            elif self.mode == "identity":
                raise EpisodeExecutionError(
                    "wrong uid",
                    context=ExecutionContext(
                        stage_name=self.name,
                        episode_uid="wrong",
                    ),
                )
            elif self.mode == "mutation":
                episode.record_passed(self.name)
                raise EpisodeExecutionError(
                    "mutated",
                    context=ExecutionContext(
                        stage_name=self.name,
                        episode_uid=episode.episode_uid,
                    ),
                )


def adapt(operator, task, ratio=0.05, **kwargs):
    return StageAdapter(
        operator,
        failure_policy=FailurePolicy(
            max_attempts=3,
            initial_backoff_seconds=0,
            max_failed_episode_ratio=ratio,
        ),
        run_id="budget-run",
        **kwargs,
    ).process_batch((task,))


@pytest.mark.parametrize(
    "count,failed,allowed",
    [
        (100, 0, True),
        (100, 1, True),
        (100, 5, True),
        (100, 6, False),
        (20, 1, True),
        (7, 1, False),
    ],
)
@pytest.mark.parametrize("mode", ["typed", "data", "explicit"])
def test_complete_stage_strict_decimal_budget(count, failed, allowed, mode, caplog):
    caplog.set_level("INFO")
    task = make_task(count)
    operator = BudgetOperator(failures=range(failed), mode=mode)
    result = adapt(operator, task)
    assert len(operator.visited) == count
    assert bool(result.outputs) is allowed
    assert bool(result.failures) is not allowed
    summary = next(
        json.loads(r.message.split(" ", 1)[1])
        for r in caplog.records
        if r.message.startswith("task_stage_failure_budget ")
    )
    assert summary["eligible"] == count
    assert summary["failed"] == failed
    assert summary["budget_exceeded"] is not allowed
    if allowed:
        output = result.outputs[0]
        assert len(output.episodes) == count
        assert (
            sum(e.terminal_outcome is GovernanceOutcome.FAILED for e in output.episodes) == failed
        )
        assert result.metrics.failed_count == failed
        downstream = adapt(BudgetOperator(name="downstream"), output)
        assert len(downstream.outputs) == 1
        for episode in downstream.outputs[0].episodes[:failed]:
            assert episode.terminal_outcome is GovernanceOutcome.FAILED
            assert episode.governance[-1].outcome is GovernanceOutcome.SKIPPED
    else:
        failure = result.failures[0]
        assert failure.episode_uids == tuple(e.episode_uid for e in task.episodes)
        assert failure.category is FailureCategory.EPISODE_DATA
        assert failure.attempts == 1  # Budget errors do not invent network retryability.
        assert failure.error_type == "TaskStageFailureBudgetError"
        assert '"eligible": ' + str(count) in failure.message


@pytest.mark.parametrize("ratio,allowed", [(0, False), (1, True)])
def test_zero_and_one_are_explicit_policies(ratio, allowed):
    result = adapt(BudgetOperator(failures=(0,)), make_task(1), ratio)
    assert bool(result.outputs) is allowed


def test_permanent_input_failure_is_recorded_separately_from_budget(caplog):
    class MixedFailureOperator(BudgetOperator):
        def process_episode(self, episode):
            if episode.source_ref.episode_key == "0":
                raise PermanentEpisodeDataError("unreadable source video")
            return super().process_episode(episode)

    caplog.set_level("INFO")
    operator = MixedFailureOperator(failures=(1,))
    result = adapt(operator, make_task(20))
    (task,) = result.outputs
    assert not result.failures
    assert [episode.terminal_outcome for episode in task.episodes[:2]] == [
        GovernanceOutcome.FAILED,
        GovernanceOutcome.FAILED,
    ]
    summary = next(
        json.loads(record.message.split(" ", 1)[1])
        for record in caplog.records
        if record.message.startswith("task_stage_failure_budget ")
    )
    assert (summary["eligible"], summary["failed"], summary["budgeted_failed"]) == (20, 2, 1)
    assert summary["permanent_input_failed"] == 1
    assert summary["ratio"] == 0.05
    assert json.loads(task.episodes[0].governance[-1].message)["category"] == "episode_data"


@pytest.mark.parametrize(
    "mode,category",
    [
        ("unknown", FailureCategory.UNKNOWN),
        ("contract", FailureCategory.CONTRACT),
        ("identity", FailureCategory.CONTRACT),
        ("mutation", FailureCategory.CONTRACT),
    ],
)
def test_non_attributable_or_contract_errors_are_fatal(mode, category):
    result = adapt(BudgetOperator(failures=(0,), mode=mode), make_task(100), ratio=1)
    assert result.failures[0].category is category
    assert result.failures[0].attempts == 1


def test_disabled_policy_preserves_existing_data_tolerance_and_typed_propagation():
    assert adapt(BudgetOperator(failures=(0,), mode="data"), make_task(1), None).outputs
    operator = BudgetOperator(failures=(0,))
    result = adapt(operator, make_task(1), None)
    assert result.failures and result.failures[0].attempts == 3
    assert not operator.tolerates_episode_execution_errors


def test_upstream_inactive_condition_skips_and_filters_are_not_failures(caplog):
    caplog.set_level("INFO")
    task = make_task(100)
    for index, episode in enumerate(task.episodes):
        episode.record_attribute("choose", int(index < 20), stage_name="choice")
        episode.record_passed("choice")
    for episode in task.episodes[80:]:
        episode.mark_failed("previous", "old failure")
    operator = BudgetOperator(failures=(0,), filters=range(1, 10))
    operator.execution_rule = StageExecutionRule(
        when=StageCondition(
            "choice",
            "attribute",
            "choose",
            1,
            1,
        ),
        on_false="skip_stage",
    )
    result = adapt(operator, task)
    assert len(result.outputs) == 1
    assert operator.visited == list(range(20))
    summary = next(
        json.loads(r.message.split(" ", 1)[1])
        for r in caplog.records
        if r.message.startswith("task_stage_failure_budget ")
    )
    assert (summary["eligible"], summary["failed"], summary["filtered"], summary["skipped"]) == (
        20,
        1,
        9,
        80,
    )


def test_all_condition_skipped_is_a_complete_zero_denominator(caplog):
    caplog.set_level("INFO")
    task = make_task(7)
    for episode in task.episodes:
        episode.record_attribute("choose", 0, stage_name="choice")
        episode.record_passed("choice")
    operator = BudgetOperator(failures=range(7))
    operator.execution_rule = StageExecutionRule(
        when=StageCondition(
            "choice",
            "attribute",
            "choose",
            1,
            1,
        )
    )
    assert adapt(operator, task).outputs
    assert not operator.visited
    summary = next(
        json.loads(r.message.split(" ", 1)[1])
        for r in caplog.records
        if r.message.startswith("task_stage_failure_budget ")
    )
    assert summary["eligible"] == 0 and summary["skipped"] == 7


def test_condition_budget_error_and_summary_identify_the_original_task(caplog):
    caplog.set_level("INFO")
    task = make_task(100)
    for index, episode in enumerate(task.episodes):
        episode.record_attribute("choose", int(index < 20), stage_name="choice")
        episode.record_passed("choice")
    operator = BudgetOperator(failures=(0, 1))
    operator.execution_rule = StageExecutionRule(
        when=StageCondition("choice", "attribute", "choose", 1, 1)
    )
    (failure,) = adapt(operator, task).failures
    (summary,) = [
        json.loads(record.message.split(" ", 1)[1])
        for record in caplog.records
        if record.message.startswith("task_stage_failure_budget ")
    ]
    assert summary["eligible"] == 20 and summary["failed"] == 2
    assert summary["condition_skipped"] == 80
    assert summary["task_id"] == failure.task_id == task.task_id
    assert f"task_id={task.task_id}" in failure.message


def test_checkpoint_roundtrip_does_not_revive_failed_members():
    task = adapt(BudgetOperator(failures=(0,)), make_task(20)).outputs[0]
    restored = pickle.loads(pickle.dumps(task))
    operator = BudgetOperator(name="next")
    result = adapt(operator, restored)
    assert operator.visited == list(range(1, 20))
    assert result.outputs[0].episodes[0].terminal_outcome is GovernanceOutcome.FAILED


def test_request_retries_that_finally_succeed_do_not_count_failures():
    operator = BudgetOperator()
    attempts = []

    def request(episode):
        for index in range(3):
            attempts.append(index)
            if index == 2:
                return

    operator.process_episode = request
    result = adapt(operator, make_task(1))
    assert result.outputs and result.metrics.failed_count == 0
    assert attempts == [0, 1, 2]


def test_custom_task_process_must_supply_complete_episode_facts():
    operator = BudgetOperator()
    operator.process = lambda task: task
    result = adapt(operator, make_task(100))
    assert result.failures[0].category is FailureCategory.CONTRACT


def test_failed_task_never_calls_completion_reporter():
    commits = []
    result = adapt(
        BudgetOperator(failures=range(6)), make_task(100), completion_reporter=commits.append
    )
    assert result.failures and not commits


@pytest.mark.parametrize("value", [True, False, -0.01, 1.01, float("inf"), float("nan"), "0.05"])
def test_invalid_failure_policy_is_rejected(value):
    with pytest.raises(ConfigurationError):
        FailurePolicy.from_dict({"max_failed_episode_ratio": value})


def test_old_policy_serialization_and_new_policy_identity():
    expected = {
        "allow_skip": False,
        "backoff_multiplier": 2.0,
        "exhausted_action": "terminate",
        "initial_backoff_seconds": 1.0,
        "jitter_ratio": 0.2,
        "max_attempts": 3,
        "max_backoff_seconds": 30.0,
    }
    assert FailurePolicy().to_dict() == expected
    assert FailurePolicy.from_dict({"max_failed_episode_ratio": None}).to_dict() == expected
    assert FailurePolicy(max_failed_episode_ratio=0.05).to_dict() != expected


def test_portable_exceptions_preserve_typed_and_structured_state():
    context = ExecutionContext(stage_name="budget", task_id="task", episode_uid="ep")
    typed = EpisodeExecutionError("failed", context=context)
    restored = pickle.loads(pickle.dumps(typed))
    assert isinstance(restored, EpisodeExecutionError) and restored.context == context
    budget = TaskStageFailureBudgetError(
        context=context, eligible_count=100, failed_episode_uids=("a", "b"), threshold=0.05
    )
    restored = pickle.loads(pickle.dumps(budget))
    assert isinstance(restored, TaskStageFailureBudgetError)
    assert restored.failed_episode_uids == ("a", "b") and restored.eligible_count == 100
    assert str(restored) == str(budget)


def test_each_logical_stage_has_an_independent_budget():
    first = adapt(BudgetOperator(failures=range(5), name="first"), make_task(100))
    second = adapt(BudgetOperator(failures=range(5, 9), name="second"), first.outputs[0])
    assert second.outputs and not second.failures
    assert (
        sum(e.terminal_outcome is GovernanceOutcome.FAILED for e in second.outputs[0].episodes) == 9
    )
