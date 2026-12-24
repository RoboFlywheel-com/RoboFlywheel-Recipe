"""Lifecycle-safe standard-library logging bootstrap for Curator runs."""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from recipe.common.observability.common.context import CorrelationContext, FailureIdentity
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.logging.context import OperationalContextFilter
from recipe.common.observability.logging.formatting import OperationalJsonFormatter
from recipe.common.observability.logging.rate_limit import FailureRateLimitFilter


@dataclass(frozen=True, slots=True)
class OperationalLoggingHealth:
    """A point-in-time report of best-effort file logging health."""

    degraded: bool
    dropped_records: int
    first_error_type: str | None


class _LoggingHealthTracker:
    def __init__(self) -> None:
        self._dropped_records = 0
        self._first_error_type: str | None = None
        self._lock = threading.Lock()

    def record_failure(self, error: BaseException) -> bool:
        with self._lock:
            self._dropped_records += 1
            first = self._first_error_type is None
            if first:
                self._first_error_type = type(error).__name__
            return first

    def snapshot(self) -> OperationalLoggingHealth:
        with self._lock:
            return OperationalLoggingHealth(
                degraded=self._dropped_records > 0,
                dropped_records=self._dropped_records,
                first_error_type=self._first_error_type,
            )


class HumanConsoleFormatter(logging.Formatter):
    """Concise console output with available correlation identifiers."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", "log.message")
        context = getattr(record, "correlation_context", None)
        failure = getattr(record, "failure_identity", None)
        fields: list[str] = []
        if isinstance(context, CorrelationContext):
            fields.append(f"run_id={context.run_id}")
            if context.stage_name is not None:
                fields.append(f"stage={context.stage_name}")
            if context.task_id is not None:
                fields.append(f"task_id={context.task_id}")
            if context.attempt is not None:
                fields.append(f"attempt={context.attempt}")
        if isinstance(failure, FailureIdentity):
            fields.append(f"failure_signature={failure.failure_signature}")
        suffix = "" if not fields else f" [{', '.join(fields)}]"
        return f"{record.levelname} {record.name} {event}{suffix}: {record.getMessage()}"


class _ParentCreatingRotatingFileHandler(RotatingFileHandler):
    """Open lazily and degrade without changing pipeline result semantics."""

    def __init__(
        self,
        filename: Path,
        *,
        max_bytes: int,
        backup_count: int,
        health_tracker: _LoggingHealthTracker,
        error_stream: TextIO,
        on_degraded: Callable[[OperationalLoggingHealth], None] | None,
    ) -> None:
        super().__init__(
            filename,
            mode="a",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
        )
        self._health_tracker = health_tracker
        self._error_stream = error_stream
        self._on_degraded = on_degraded

    def emit(self, record: logging.LogRecord) -> None:
        try:
            Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        except Exception as error:
            self._record_write_failure(error)
            return
        super().emit(record)

    def handleError(self, record: logging.LogRecord) -> None:  # noqa: N802
        del record
        error = sys.exc_info()[1]
        self._record_write_failure(
            error if error is not None else RuntimeError("unknown logging write failure")
        )

    def _record_write_failure(self, error: BaseException) -> None:
        first = self._health_tracker.record_failure(error)
        if not first:
            return
        health = self._health_tracker.snapshot()
        notice = sanitize_text(
            "ERROR recipe operational logging degraded "
            f"log_file={self.baseFilename} error_type={health.first_error_type} "
            f"write failures will be dropped and counted\n",
            limit=512,
        )
        with suppress(Exception):
            self._error_stream.write(notice + ("" if notice.endswith("\n") else "\n"))
            self._error_stream.flush()
        if self._on_degraded is not None:
            with suppress(Exception):
                self._on_degraded(health)


_ACTIVE_SESSION: ContextVar[object | None] = ContextVar(
    "recipe_operational_logging_session", default=None
)


class _RunIdentityFilter(logging.Filter):
    """Prevent handlers for concurrent Runs from receiving each other's records."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self._run_id = run_id

    def filter(self, record: logging.LogRecord) -> bool:
        context = getattr(record, "correlation_context", None)
        return isinstance(context, CorrelationContext) and context.run_id == self._run_id


@dataclass(slots=True)
class OperationalLoggingSession:
    """Own handlers installed by one bootstrap call and restore logger state."""

    logger: logging.Logger
    handlers: tuple[logging.Handler, ...]
    previous_level: int
    previous_propagate: bool
    rate_limiter: FailureRateLimitFilter
    health_tracker: _LoggingHealthTracker
    run_id: str | None
    log_file: Path
    _closed: bool = field(default=False, init=False)
    _context_token: Token[object | None] | None = field(default=None, init=False, repr=False)

    @property
    def health(self) -> OperationalLoggingHealth:
        return self.health_tracker.snapshot()

    def close(self) -> None:
        if self._closed:
            return
        for summary in self.rate_limiter.drain_summaries():
            self.logger.handle(summary)
        self.logger.removeFilter(self.rate_limiter)
        for handler in self.handlers:
            self.logger.removeHandler(handler)
            handler.close()
        self.logger.setLevel(self.previous_level)
        self.logger.propagate = self.previous_propagate
        if self._context_token is not None:
            _ACTIVE_SESSION.reset(self._context_token)
            self._context_token = None
        self._closed = True

    def __enter__(self) -> OperationalLoggingSession:
        if self._context_token is None:
            self._context_token = _ACTIVE_SESSION.set(self)
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def bootstrap_operational_logging(
    *,
    log_file: Path,
    repository_root: Path | None = None,
    logger_name: str = "recipe",
    console_stream: TextIO | None = None,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    run_id: str | None = None,
    max_bytes: int = 16 * 1024 * 1024,
    backup_count: int = 4,
    failure_rate_limit_window_seconds: float = 30.0,
    error_stream: TextIO | None = None,
    on_degraded: Callable[[OperationalLoggingHealth], None] | None = None,
) -> OperationalLoggingSession:
    """Attach owned console and JSONL handlers without mutating the root logger."""

    _validate_level(console_level, "console_level")
    _validate_level(file_level, "file_level")
    if not isinstance(logger_name, str) or not logger_name.strip():
        raise ValueError("logger_name must be a non-empty string")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        raise ValueError("run_id must be a non-empty string or null")
    _validate_positive_integer(max_bytes, "max_bytes")
    _validate_non_negative_integer(backup_count, "backup_count")
    _validate_positive_number(
        failure_rate_limit_window_seconds, "failure_rate_limit_window_seconds"
    )

    logger = logging.getLogger(logger_name)
    previous_level = logger.level
    previous_propagate = logger.propagate

    console_handler = logging.StreamHandler(console_stream or sys.stderr)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(HumanConsoleFormatter())

    health_tracker = _LoggingHealthTracker()
    file_handler = _ParentCreatingRotatingFileHandler(
        log_file,
        max_bytes=max_bytes,
        backup_count=backup_count,
        health_tracker=health_tracker,
        error_stream=error_stream or sys.stderr,
        on_degraded=on_degraded,
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(OperationalJsonFormatter(repository_root=repository_root))

    context_filter = OperationalContextFilter()
    rate_limiter = FailureRateLimitFilter(
        window_seconds=failure_rate_limit_window_seconds,
        run_id=run_id,
    )
    logger.addFilter(rate_limiter)
    handlers: tuple[logging.Handler, ...] = (console_handler, file_handler)
    for handler in handlers:
        handler.addFilter(context_filter)
        if run_id is not None:
            handler.addFilter(_RunIdentityFilter(run_id))
        logger.addHandler(handler)
    logger.setLevel(min(console_level, file_level))
    return OperationalLoggingSession(
        logger=logger,
        handlers=handlers,
        previous_level=previous_level,
        previous_propagate=previous_propagate,
        rate_limiter=rate_limiter,
        health_tracker=health_tracker,
        run_id=run_id,
        log_file=log_file,
    )


def current_operational_logging_session(
    run_id: str,
) -> OperationalLoggingSession | None:
    """Return the active session for ``run_id`` so nested entry points reuse it."""

    session = _ACTIVE_SESSION.get()
    if (
        isinstance(session, OperationalLoggingSession)
        and not session._closed
        and session.run_id == run_id
    ):
        return session
    return None


def _validate_level(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer logging level")
    if value < logging.NOTSET:
        raise ValueError(f"{field_name} must be a non-negative logging level")


def _validate_positive_integer(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")


def _validate_non_negative_integer(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative")


def _validate_positive_number(value: float, field_name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be a number")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
