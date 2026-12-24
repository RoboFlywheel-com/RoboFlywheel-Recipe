"""Bound repeated failure logs without hiding terminal failures."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from recipe.common.core.errors import FailureAction
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity


@dataclass(slots=True)
class _FailureState:
    occurrence_count: int
    suppressed_count: int
    suppressed_since_emit: int
    last_emitted_at: float
    latest_record: logging.LogRecord


class FailureRateLimitFilter(logging.Filter):
    """Keep first/latest failure records and summarize duplicates at shutdown."""

    def __init__(
        self,
        *,
        window_seconds: float = 30.0,
        run_id: str | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(window_seconds, (int, float)) or isinstance(window_seconds, bool):
            raise TypeError("window_seconds must be a number")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("run_id must be a non-empty string or null")
        self._window_seconds = float(window_seconds)
        self._run_id = run_id
        self._monotonic = monotonic or time.monotonic
        self._states: dict[str, _FailureState] = {}
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "rate_limit_summary", False):
            return True
        failure = getattr(record, "failure_identity", None)
        if not isinstance(failure, FailureIdentity) or not self._matches_run(record):
            return True

        now = self._monotonic()
        with self._lock:
            state = self._states.get(failure.failure_signature)
            if state is None:
                self._states[failure.failure_signature] = _FailureState(
                    occurrence_count=1,
                    suppressed_count=0,
                    suppressed_since_emit=0,
                    last_emitted_at=now,
                    latest_record=record,
                )
                _attach_counts(record, occurrence_count=1, suppressed_count=0)
                return True

            state.occurrence_count += 1
            state.latest_record = record
            terminal = failure.failure_action is FailureAction.TERMINATE
            window_elapsed = now - state.last_emitted_at >= self._window_seconds
            if terminal or window_elapsed:
                _attach_counts(
                    record,
                    occurrence_count=state.occurrence_count,
                    suppressed_count=state.suppressed_count,
                )
                state.last_emitted_at = now
                state.suppressed_since_emit = 0
                return True

            state.suppressed_count += 1
            state.suppressed_since_emit += 1
            return False

    def drain_summaries(self) -> tuple[logging.LogRecord, ...]:
        """Return one bounded summary for each signature suppressed since its last emit."""

        with self._lock:
            summaries = tuple(
                _summary_record(signature, state)
                for signature, state in self._states.items()
                if state.suppressed_since_emit
            )
            for state in self._states.values():
                state.suppressed_since_emit = 0
            return summaries

    def _matches_run(self, record: logging.LogRecord) -> bool:
        if self._run_id is None:
            return True
        context = getattr(record, "correlation_context", None)
        return isinstance(context, CorrelationContext) and context.run_id == self._run_id


def _attach_counts(
    record: logging.LogRecord, *, occurrence_count: int, suppressed_count: int
) -> None:
    record.failure_occurrence_count = occurrence_count
    record.failure_suppressed_count = suppressed_count


def _summary_record(signature: str, state: _FailureState) -> logging.LogRecord:
    latest = state.latest_record
    summary = logging.LogRecord(
        name=latest.name,
        level=logging.WARNING,
        pathname=latest.pathname,
        lineno=latest.lineno,
        msg=(
            f"suppressed {state.suppressed_since_emit} repeated failure log records "
            f"for signature {signature}"
        ),
        args=(),
        exc_info=None,
        func=latest.funcName,
    )
    for name in (
        "component",
        "correlation_context",
        "failure_identity",
        "episode_count",
        "episode_uid_sample",
        "episode_uid_digest",
        "runtime_code_digest",
    ):
        if hasattr(latest, name):
            setattr(summary, name, getattr(latest, name))
    summary.event = "failure.repeat_summary"
    summary.rate_limit_summary = True
    _attach_counts(
        summary,
        occurrence_count=state.occurrence_count,
        suppressed_count=state.suppressed_count,
    )
    return summary
