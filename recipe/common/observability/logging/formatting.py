"""JSON formatting for versioned Driver operational logs."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import TypeVar, cast

from recipe.common.core.layout import package_root
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.logging.models import (
    OPERATIONAL_LOG_SCHEMA_VERSION,
    CheckpointLogFields,
    OperationalLogRecord,
    StackFrame,
)

_DEFAULT_EVENT = "log.message"
_DEFAULT_MESSAGE_LIMIT = 8 * 1024
_DEFAULT_TRACEBACK_LIMIT = 32 * 1024
_DEFAULT_TEXT_FIELD_LIMIT = 1024
_DEFAULT_EPISODE_UID_LIMIT = 512
_DEFAULT_MAX_EPISODE_UID_SAMPLES = 16
_DEFAULT_MAX_EXCEPTION_CHAIN = 16
_DEFAULT_MAX_STACK_FRAMES = 64
_T = TypeVar("_T")
_CACHE_ATTRIBUTE = "_curator_operational_json_cache"


class OperationalJsonFormatter(logging.Formatter):
    """Format standard library log records as one validated JSON object.

    Package files use repository-relative paths even when installed from a
    wheel. An explicit checkout root includes other files in that checkout.

    ``RotatingFileHandler`` renders every record once to estimate rollover size
    before rendering it again for the write.  The render is memoized on the
    record so one record consumes one sequence number and one clock reading,
    keeping Driver JSONL sequences contiguous.
    """

    def __init__(
        self,
        *,
        repository_root: Path | None = None,
        clock: Callable[[], datetime] | None = None,
        monotonic_ns: Callable[[], int] | None = None,
        message_limit: int = _DEFAULT_MESSAGE_LIMIT,
        traceback_limit: int = _DEFAULT_TRACEBACK_LIMIT,
        text_field_limit: int = _DEFAULT_TEXT_FIELD_LIMIT,
        episode_uid_limit: int = _DEFAULT_EPISODE_UID_LIMIT,
        max_episode_uid_samples: int = _DEFAULT_MAX_EPISODE_UID_SAMPLES,
        max_exception_chain: int = _DEFAULT_MAX_EXCEPTION_CHAIN,
        max_stack_frames: int = _DEFAULT_MAX_STACK_FRAMES,
    ) -> None:
        super().__init__()
        for name, value in (
            ("message_limit", message_limit),
            ("traceback_limit", traceback_limit),
            ("text_field_limit", text_field_limit),
            ("episode_uid_limit", episode_uid_limit),
            ("max_episode_uid_samples", max_episode_uid_samples),
            ("max_exception_chain", max_exception_chain),
            ("max_stack_frames", max_stack_frames),
        ):
            _validate_positive_integer(value, name)
        if repository_root is None:
            self._project_root = package_root()
            self._display_root = self._project_root.parent
        else:
            self._project_root = self._display_root = repository_root.resolve()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._monotonic_ns = monotonic_ns or time.monotonic_ns
        self._message_limit = message_limit
        self._traceback_limit = traceback_limit
        self._text_field_limit = text_field_limit
        self._episode_uid_limit = episode_uid_limit
        self._max_episode_uid_samples = max_episode_uid_samples
        self._max_exception_chain = max_exception_chain
        self._max_stack_frames = max_stack_frames
        self._sequence = 0
        self._sequence_lock = threading.Lock()

    def format(self, record: logging.LogRecord) -> str:
        cached = _cached_render(self, record)
        if cached is not None:
            return cached
        episode_count = _optional_extra_integer(record, "episode_count")
        episode_uid_sample, episode_uids_omitted = _bounded_episode_uid_sample(
            _extra_string_tuple(record, "episode_uid_sample"),
            episode_count=episode_count,
            maximum=self._max_episode_uid_samples,
            item_limit=self._episode_uid_limit,
        )
        exception_chain, exception_chain_omitted = _bounded_exception_chain(
            record,
            maximum=self._max_exception_chain,
            item_limit=self._text_field_limit,
        )
        stack_frames, stack_frames_omitted = self._bounded_stack_frames(
            record.exc_info[2] if record.exc_info is not None else None
        )
        source_file, _ = self._source_location(record.pathname)
        failure = _optional_extra(record, "failure_identity", FailureIdentity)
        failure_occurrence_count = _optional_extra_integer(record, "failure_occurrence_count")
        failure_suppressed_count = _optional_extra_integer(record, "failure_suppressed_count")
        entry = OperationalLogRecord(
            schema_version=OPERATIONAL_LOG_SCHEMA_VERSION,
            sequence=self._next_sequence(),
            observed_at=_format_timestamp(self._clock()),
            monotonic_ns=self._monotonic_ns(),
            level=record.levelname,
            logger=sanitize_text(record.name, limit=self._text_field_limit),
            event=sanitize_text(
                _extra_string(record, "event", default=_DEFAULT_EVENT),
                limit=self._text_field_limit,
            ),
            message=sanitize_text(record.getMessage(), limit=self._message_limit),
            component=sanitize_text(
                _extra_string(record, "component", default=_component(record.name)),
                limit=self._text_field_limit,
            ),
            correlation=_optional_extra(
                record,
                "correlation_context",
                CorrelationContext,
            ),
            failure=failure,
            checkpoint=_optional_extra(record, "checkpoint_fields", CheckpointLogFields),
            failure_occurrence_count=(
                failure_occurrence_count
                if failure_occurrence_count is not None
                else (1 if failure is not None else 0)
            ),
            failure_suppressed_count=failure_suppressed_count or 0,
            pid=record.process if record.process is not None else os.getpid(),
            thread_name=sanitize_text(
                record.threadName or threading.current_thread().name,
                limit=self._text_field_limit,
            ),
            episode_count=episode_count,
            episode_uid_sample=episode_uid_sample,
            episode_uid_digest=_bounded_optional_extra_string(
                record, "episode_uid_digest", limit=self._text_field_limit
            ),
            episode_uids_omitted=episode_uids_omitted,
            exception_chain=exception_chain,
            exception_chain_omitted=exception_chain_omitted,
            traceback_excerpt=_traceback_excerpt(record, limit=self._traceback_limit),
            stack_frames=stack_frames,
            stack_frames_omitted=stack_frames_omitted,
            source_module=sanitize_text(record.module, limit=self._text_field_limit),
            source_function=sanitize_text(record.funcName, limit=self._text_field_limit),
            source_file=sanitize_text(source_file, limit=self._text_field_limit),
            source_line=record.lineno,
            runtime_code_digest=_bounded_optional_extra_string(
                record, "runtime_code_digest", limit=self._text_field_limit
            ),
            logical_stage_name=_bounded_optional_extra_string(
                record, "logical_stage_name", limit=self._text_field_limit
            ),
            physical_group_name=_bounded_optional_extra_string(
                record, "physical_group_name", limit=self._text_field_limit
            ),
            operation=_bounded_optional_extra_string(
                record, "operation", limit=self._text_field_limit
            ),
        )
        rendered = json.dumps(entry.to_dict(), ensure_ascii=False, separators=(",", ":"))
        setattr(record, _CACHE_ATTRIBUTE, (self, rendered))
        return rendered

    def _next_sequence(self) -> int:
        with self._sequence_lock:
            self._sequence += 1
            return self._sequence

    def _source_location(self, filename: str) -> tuple[str, bool]:
        path = Path(filename)
        resolved = path.resolve()
        if resolved.is_relative_to(self._project_root):
            return resolved.relative_to(self._display_root).as_posix(), True
        return path.name, False

    def _bounded_stack_frames(
        self, traceback_value: TracebackType | None
    ) -> tuple[tuple[StackFrame, ...], int]:
        if traceback_value is None:
            return (), 0
        extracted = traceback.extract_tb(traceback_value)
        retained = []
        for frame in extracted[-self._max_stack_frames :]:
            source_file, project_code = self._source_location(frame.filename)
            retained.append(
                StackFrame(
                    source_file=sanitize_text(source_file, limit=self._text_field_limit),
                    source_function=sanitize_text(frame.name, limit=self._text_field_limit),
                    source_line=frame.lineno or 1,
                    project_code=project_code,
                )
            )
        return tuple(retained), len(extracted) - len(retained)


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("logging clock must return a timezone-aware datetime")
    utc_value = value.astimezone(timezone.utc)
    return utc_value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _cached_render(formatter: OperationalJsonFormatter, record: logging.LogRecord) -> str | None:
    cached = getattr(record, _CACHE_ATTRIBUTE, None)
    if not isinstance(cached, tuple) or len(cached) != 2:
        return None
    owner, rendered = cached
    if owner is formatter and isinstance(rendered, str):
        return rendered
    return None


def _component(logger_name: str) -> str:
    parts = logger_name.split(".")
    if parts[0] == "recipe" and len(parts) > 1:
        return parts[1]
    return parts[0] or "root"


def _extra_string(record: logging.LogRecord, name: str, *, default: str) -> str:
    value = getattr(record, name, default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"log extra {name} must be a non-empty string")
    return value


def _optional_extra_string(record: logging.LogRecord, name: str) -> str | None:
    value = getattr(record, name, None)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"log extra {name} must be a non-empty string or null")
    return value


def _optional_extra_integer(record: logging.LogRecord, name: str) -> int | None:
    value = getattr(record, name, None)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"log extra {name} must be an integer or null")
    return value


def _optional_extra(
    record: logging.LogRecord,
    name: str,
    expected_type: type[_T],
) -> _T | None:
    value = getattr(record, name, None)
    if value is None:
        return None
    if not isinstance(value, expected_type):
        raise TypeError(f"log extra {name} must be {expected_type.__name__} or null")
    return value


def _extra_string_tuple(record: logging.LogRecord, name: str) -> tuple[str, ...]:
    value = getattr(record, name, ())
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"log extra {name} must be a sequence of strings")
    if any(not isinstance(item, str) for item in value):
        raise TypeError(f"log extra {name} must be a sequence of strings")
    return tuple(cast(Sequence[str], value))


def _bounded_optional_extra_string(
    record: logging.LogRecord, name: str, *, limit: int
) -> str | None:
    value = _optional_extra_string(record, name)
    return None if value is None else sanitize_text(value, limit=limit)


def _bounded_episode_uid_sample(
    values: tuple[str, ...],
    *,
    episode_count: int | None,
    maximum: int,
    item_limit: int,
) -> tuple[tuple[str, ...], int]:
    sanitized = tuple(dict.fromkeys(sanitize_text(value, limit=item_limit) for value in values))
    if episode_count is None:
        if sanitized:
            raise ValueError("episode_uid_sample requires episode_count")
        return (), 0
    if len(sanitized) > episode_count:
        raise ValueError("episode_uid_sample must not exceed episode_count")
    retained = sanitized[:maximum]
    return retained, max(0, episode_count - len(retained))


def _bounded_exception_chain(
    record: logging.LogRecord, *, maximum: int, item_limit: int
) -> tuple[tuple[str, ...], int]:
    if record.exc_info is None or record.exc_info[1] is None:
        return (), 0
    result: list[str] = []
    current: BaseException | None = record.exc_info[1]
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        result.append(sanitize_text(type(current).__name__, limit=item_limit))
        current = current.__cause__ or current.__context__
    retained = tuple(result[:maximum])
    return retained, len(result) - len(retained)


def _traceback_excerpt(record: logging.LogRecord, *, limit: int) -> str | None:
    if record.exc_info is None or record.exc_info[1] is None:
        return None
    rendered = "".join(traceback.format_exception(*record.exc_info))
    return sanitize_text(rendered, limit=limit, preserve_line_breaks=True)


def _validate_positive_integer(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
