import pickle

from recipe.common.core import ExecutionContext, ExecutionError, FailureCategory


def test_execution_error_includes_correlation_context() -> None:
    error = ExecutionError(
        "decode failed",
        context=ExecutionContext(stage_name="decode", episode_uid="ep_123", run_id="run_456"),
    )

    assert str(error) == "decode failed (stage=decode, episode_uid=ep_123, run_id=run_456)"


def test_execution_error_pickle_round_trip_preserves_structured_state() -> None:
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

    restored = pickle.loads(pickle.dumps(error))

    assert isinstance(restored, ExecutionError)
    assert restored.message == error.message
    assert restored.context == error.context
    assert restored.category is FailureCategory.EPISODE_DATA
    assert str(restored) == str(error)
