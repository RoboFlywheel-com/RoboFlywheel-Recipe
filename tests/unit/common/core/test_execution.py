from collections.abc import Callable
from typing import cast

import pytest

from recipe.common.core import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    EpisodeDataError,
    ExecutionContext,
    ExecutionError,
    FailedTask,
    FailureAction,
    FailureCategory,
    FailurePolicy,
    TransientIOError,
    WorkerExecutionError,
    classify_failure,
)


def test_failure_policy_defaults_retry_only_safe_transient_failures() -> None:
    policy = FailurePolicy()

    assert (
        policy.action_for(
            category=FailureCategory.TRANSIENT_IO,
            attempt=1,
            idempotent=True,
            allows_retry=True,
        )
        is FailureAction.RETRY
    )
    assert (
        policy.action_for(
            category=FailureCategory.WORKER,
            attempt=2,
            idempotent=True,
            allows_retry=True,
        )
        is FailureAction.RETRY
    )
    assert (
        policy.action_for(
            category=FailureCategory.WORKER,
            attempt=3,
            idempotent=True,
            allows_retry=True,
        )
        is FailureAction.TERMINATE
    )
    assert (
        policy.action_for(
            category=FailureCategory.TRANSIENT_IO,
            attempt=1,
            idempotent=False,
            allows_retry=True,
        )
        is FailureAction.TERMINATE
    )


@pytest.mark.parametrize(
    "category",
    [
        FailureCategory.CONFIGURATION,
        FailureCategory.CONTRACT,
        FailureCategory.DATASET_INVARIANT,
    ],
)
def test_fatal_failures_terminate_without_retry(category: FailureCategory) -> None:
    assert (
        FailurePolicy().action_for(
            category=category,
            attempt=1,
            idempotent=True,
            allows_retry=True,
            allows_skip=True,
        )
        is FailureAction.TERMINATE
    )


def test_skip_requires_explicit_policy_and_stage_permission() -> None:
    policy = FailurePolicy(allow_skip=True, exhausted_action=FailureAction.SKIP)

    assert (
        policy.action_for(
            category=FailureCategory.EPISODE_DATA,
            attempt=1,
            idempotent=False,
            allows_retry=False,
            allows_skip=True,
        )
        is FailureAction.SKIP
    )
    assert (
        policy.action_for(
            category=FailureCategory.EPISODE_DATA,
            attempt=1,
            idempotent=False,
            allows_retry=False,
            allows_skip=False,
        )
        is FailureAction.TERMINATE
    )


def test_unknown_failure_cannot_be_skipped() -> None:
    policy = FailurePolicy(allow_skip=True, exhausted_action=FailureAction.SKIP)

    assert (
        policy.action_for(
            category=FailureCategory.UNKNOWN,
            attempt=1,
            idempotent=True,
            allows_retry=True,
            allows_skip=True,
        )
        is FailureAction.TERMINATE
    )


def test_backoff_is_bounded_and_jitter_is_controllable() -> None:
    policy = FailurePolicy(jitter_ratio=0.2)

    assert policy.backoff_seconds(attempt=1, jitter_sample=0.5) == 1.0
    assert policy.backoff_seconds(attempt=2, jitter_sample=0.5) == 2.0
    assert policy.backoff_seconds(attempt=10, jitter_sample=0.5) == 30.0
    assert policy.backoff_seconds(attempt=10, jitter_sample=1.0) == 30.0
    assert policy.backoff_seconds(attempt=2000, jitter_sample=1.0) == 30.0
    assert policy.backoff_seconds(attempt=1, jitter_sample=0.0) == 0.8
    assert policy.backoff_seconds(attempt=1, jitter_sample=1.0) == 1.2


@pytest.mark.parametrize(
    "policy",
    [
        lambda: FailurePolicy(initial_backoff_seconds=True),
        lambda: FailurePolicy(backoff_multiplier=True),
        lambda: FailurePolicy(jitter_ratio=True),
        lambda: FailurePolicy(
            allow_skip=True,
            exhausted_action=cast(FailureAction, "skip"),
        ),
    ],
)
def test_policy_direct_construction_rejects_implicit_coercion(
    policy: Callable[[], FailurePolicy],
) -> None:
    with pytest.raises(TypeError):
        policy()


def test_policy_round_trip_expands_effective_defaults() -> None:
    policy = FailurePolicy.from_dict(None)

    assert FailurePolicy.from_dict(policy.to_dict()) == policy
    assert policy.to_dict() == {
        "allow_skip": False,
        "backoff_multiplier": 2.0,
        "exhausted_action": "terminate",
        "initial_backoff_seconds": 1.0,
        "jitter_ratio": 0.2,
        "max_attempts": 3,
        "max_backoff_seconds": 30.0,
    }

    with pytest.raises(ConfigurationError, match="unknown fields"):
        FailurePolicy.from_dict({"worker_count": 4})


def test_failed_task_preserves_context_across_serialization() -> None:
    failed = FailedTask(
        task_id="task_123",
        stage_name="decode",
        episode_uids=("episode_a", "episode_b"),
        category=FailureCategory.WORKER,
        action=FailureAction.TERMINATE,
        error_type="WorkerCrashedError",
        message="worker exited",
        attempts=3,
        run_id="run_456",
    )

    assert FailedTask.from_dict(failed.to_dict()) == failed


def test_execution_error_and_classification_include_task_context() -> None:
    error = ExecutionError(
        "decode failed",
        context=ExecutionContext(
            stage_name="decode",
            task_id="task_123",
            episode_uid="ep_123",
            run_id="run_456",
        ),
        category=FailureCategory.EPISODE_DATA,
    )

    assert str(error) == (
        "decode failed (stage=decode, task_id=task_123, episode_uid=ep_123, run_id=run_456)"
    )
    assert error.category is FailureCategory.EPISODE_DATA
    assert classify_failure(error) is FailureCategory.EPISODE_DATA
    assert classify_failure(ConfigurationError("bad config")) is FailureCategory.CONFIGURATION
    assert classify_failure(ContractError("bad contract")) is FailureCategory.CONTRACT
    assert classify_failure(DataInvariantError("bad data")) is FailureCategory.DATASET_INVARIANT
    assert classify_failure(EpisodeDataError("bad episode")) is FailureCategory.EPISODE_DATA
    assert classify_failure(TransientIOError("temporary storage failure")) is (
        FailureCategory.TRANSIENT_IO
    )
    assert classify_failure(TimeoutError()) is FailureCategory.TRANSIENT_IO
    assert classify_failure(WorkerExecutionError("worker exited")) is FailureCategory.WORKER
    assert classify_failure(FileNotFoundError()) is FailureCategory.UNKNOWN
    assert classify_failure(PermissionError()) is FailureCategory.UNKNOWN


def test_worker_execution_error_preserves_backend_retry_context() -> None:
    error = WorkerExecutionError(
        "worker exited",
        backend_error_type="WorkerCrashedError",
        run_id="run-1",
        stage_names=("read", "write"),
        max_attempts=3,
    )

    assert error.backend_error_type == "WorkerCrashedError"
    assert error.run_id == "run-1"
    assert error.stage_names == ("read", "write")
    assert error.max_attempts == 3
    assert str(error) == (
        "worker exited (backend_error=WorkerCrashedError, stages=read,write, "
        "run_id=run-1, max_attempts=3)"
    )
