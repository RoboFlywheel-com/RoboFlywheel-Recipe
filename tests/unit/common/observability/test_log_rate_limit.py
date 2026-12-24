from __future__ import annotations

import logging

import pytest

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity
from recipe.common.observability.logging.rate_limit import FailureRateLimitFilter


def _record(*, action: FailureAction = FailureAction.RETRY) -> logging.LogRecord:
    record = logging.LogRecord(
        name="recipe.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=20,
        msg="failed",
        args=(),
        exc_info=None,
        func="test",
    )
    record.correlation_context = CorrelationContext(run_id="run-1", task_id="task-1")
    record.failure_identity = FailureIdentity(
        failure_category=FailureCategory.TRANSIENT_IO,
        error_type="TimeoutError",
        failure_signature="transient_io:read:timeout",
        failure_action=action,
    )
    return record


def test_rate_limiter_keeps_first_and_latest_after_window_with_visible_counts() -> None:
    now = 0.0
    limiter = FailureRateLimitFilter(window_seconds=10, monotonic=lambda: now)

    first = _record()
    assert limiter.filter(first)
    assert first.failure_occurrence_count == 1
    assert first.failure_suppressed_count == 0

    now = 1.0
    assert not limiter.filter(_record())
    now = 11.0
    latest = _record()
    assert limiter.filter(latest)
    assert latest.failure_occurrence_count == 3
    assert latest.failure_suppressed_count == 1
    assert limiter.drain_summaries() == ()


def test_rate_limiter_never_suppresses_terminal_failure() -> None:
    limiter = FailureRateLimitFilter(window_seconds=10)

    assert limiter.filter(_record())
    terminal = _record(action=FailureAction.TERMINATE)

    assert limiter.filter(terminal)
    assert terminal.failure_occurrence_count == 2


def test_rate_limiter_drains_pending_suppression_summary() -> None:
    limiter = FailureRateLimitFilter(window_seconds=10)
    assert limiter.filter(_record())
    assert not limiter.filter(_record())
    assert not limiter.filter(_record())

    (summary,) = limiter.drain_summaries()

    assert summary.event == "failure.repeat_summary"
    assert summary.failure_occurrence_count == 3
    assert summary.failure_suppressed_count == 2
    assert "suppressed 2" in summary.getMessage()
    assert limiter.drain_summaries() == ()


def test_rate_limiter_ignores_other_runs_and_non_failure_logs() -> None:
    limiter = FailureRateLimitFilter(run_id="run-1")
    other = _record()
    other.correlation_context = CorrelationContext(run_id="run-2")
    plain = logging.LogRecord("recipe.test", logging.INFO, __file__, 1, "ok", (), None)

    assert limiter.filter(other)
    assert limiter.filter(plain)


@pytest.mark.parametrize("value", [0, -1])
def test_rate_limiter_rejects_non_positive_window(value: float) -> None:
    with pytest.raises(ValueError, match="window_seconds must be positive"):
        FailureRateLimitFilter(window_seconds=value)
