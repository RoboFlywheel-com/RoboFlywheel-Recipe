"""Versioned contracts for operational log records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import cast

from recipe.common.observability.common.context import CorrelationContext, FailureIdentity

OPERATIONAL_LOG_SCHEMA_V1 = "operational-log/v1"
OPERATIONAL_LOG_SCHEMA_V2 = "operational-log/v2"
OPERATIONAL_LOG_SCHEMA_VERSION = "operational-log/v3"
_SUPPORTED_OPERATIONAL_LOG_SCHEMAS = {
    OPERATIONAL_LOG_SCHEMA_V1,
    OPERATIONAL_LOG_SCHEMA_V2,
    OPERATIONAL_LOG_SCHEMA_VERSION,
}


@dataclass(frozen=True, slots=True)
class StackFrame:
    """One bounded, code-identity-aware exception frame."""

    source_file: str
    source_function: str
    source_line: int
    project_code: bool

    def __post_init__(self) -> None:
        _require_non_empty_string(self.source_file, "source_file")
        _require_non_empty_string(self.source_function, "source_function")
        _require_positive_integer(self.source_line, "source_line")
        if not isinstance(self.project_code, bool):
            raise TypeError("project_code must be a boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "source_file": self.source_file,
            "source_function": self.source_function,
            "source_line": self.source_line,
            "project_code": self.project_code,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> StackFrame:
        _reject_unknown_fields(
            raw,
            {"source_file", "source_function", "source_line", "project_code"},
            "stack frame",
        )
        return cls(
            source_file=_required_string(raw, "source_file"),
            source_function=_required_string(raw, "source_function"),
            source_line=_required_integer(raw, "source_line"),
            project_code=_required_bool(raw, "project_code"),
        )


@dataclass(frozen=True, slots=True)
class CheckpointLogFields:
    """Typed checkpoint details flattened into one operational log record."""

    status: str
    lmdb_path: str
    completion_lmdb_read: bool | None = None
    total_episodes: int | None = None
    restored_episodes: int | None = None
    scheduled_episodes: int | None = None
    processed_episodes: int | None = None
    failure_affected_episodes: int | None = None
    task_skipped_episodes: int | None = None
    unresolved_episodes: int | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.status, "checkpoint_status")
        if self.status not in {"running", "incomplete", "finalized"}:
            raise ValueError("checkpoint_status must be 'running', 'incomplete', or 'finalized'")
        _require_non_empty_string(self.lmdb_path, "checkpoint_lmdb_path")
        if self.completion_lmdb_read is not None and not isinstance(
            self.completion_lmdb_read, bool
        ):
            raise TypeError("completion_lmdb_read must be a boolean or null")
        count_values = {
            "total_episodes": self.total_episodes,
            "restored_episodes": self.restored_episodes,
            "scheduled_episodes": self.scheduled_episodes,
            "processed_episodes": self.processed_episodes,
            "failure_affected_episodes": self.failure_affected_episodes,
            "task_skipped_episodes": self.task_skipped_episodes,
            "unresolved_episodes": self.unresolved_episodes,
        }
        for field_name, value in count_values.items():
            if value is not None:
                _require_non_negative_integer(value, field_name)
        partition = (self.total_episodes, self.restored_episodes, self.scheduled_episodes)
        if any(value is not None for value in partition):
            if any(value is None for value in partition):
                raise ValueError(
                    "total_episodes, restored_episodes, and scheduled_episodes "
                    "must be all present or all null"
                )
            assert self.total_episodes is not None
            assert self.restored_episodes is not None
            assert self.scheduled_episodes is not None
            if self.restored_episodes + self.scheduled_episodes != self.total_episodes:
                raise ValueError("restored_episodes + scheduled_episodes must equal total_episodes")
        outcome_values = (
            self.processed_episodes,
            self.failure_affected_episodes,
            self.task_skipped_episodes,
            self.unresolved_episodes,
        )
        if any(value is not None for value in outcome_values) and self.total_episodes is None:
            raise ValueError("checkpoint outcome counts require Episode accounting totals")
        if self.scheduled_episodes is not None:
            for field_name, value in count_values.items():
                if (
                    field_name
                    in {
                        "processed_episodes",
                        "failure_affected_episodes",
                        "task_skipped_episodes",
                        "unresolved_episodes",
                    }
                    and value is not None
                    and value > self.scheduled_episodes
                ):
                    raise ValueError(f"{field_name} must not exceed scheduled_episodes")
        if all(value is not None for value in outcome_values):
            assert self.scheduled_episodes is not None
            if (
                sum(value for value in outcome_values if value is not None)
                != self.scheduled_episodes
            ):
                raise ValueError("checkpoint outcome counts must partition scheduled_episodes")

    def to_flat_dict(self) -> dict[str, object]:
        return {
            "checkpoint_status": self.status,
            "checkpoint_lmdb_path": self.lmdb_path,
            "completion_lmdb_read": self.completion_lmdb_read,
            "total_episodes": self.total_episodes,
            "restored_episodes": self.restored_episodes,
            "scheduled_episodes": self.scheduled_episodes,
            "processed_episodes": self.processed_episodes,
            "failure_affected_episodes": self.failure_affected_episodes,
            "task_skipped_episodes": self.task_skipped_episodes,
            "unresolved_episodes": self.unresolved_episodes,
        }

    @classmethod
    def from_flat_dict(cls, raw: Mapping[str, object]) -> CheckpointLogFields | None:
        values = {field: raw.get(field) for field in _CHECKPOINT_FIELD_NAMES}
        if all(value is None for value in values.values()):
            return None
        return cls(
            status=_required_string(raw, "checkpoint_status"),
            lmdb_path=_required_string(raw, "checkpoint_lmdb_path"),
            completion_lmdb_read=_optional_bool(
                raw.get("completion_lmdb_read"), "completion_lmdb_read"
            ),
            total_episodes=_optional_integer(raw.get("total_episodes"), "total_episodes"),
            restored_episodes=_optional_integer(raw.get("restored_episodes"), "restored_episodes"),
            scheduled_episodes=_optional_integer(
                raw.get("scheduled_episodes"), "scheduled_episodes"
            ),
            processed_episodes=_optional_integer(
                raw.get("processed_episodes"), "processed_episodes"
            ),
            failure_affected_episodes=_optional_integer(
                raw.get("failure_affected_episodes"), "failure_affected_episodes"
            ),
            task_skipped_episodes=_optional_integer(
                raw.get("task_skipped_episodes"), "task_skipped_episodes"
            ),
            unresolved_episodes=_optional_integer(
                raw.get("unresolved_episodes"), "unresolved_episodes"
            ),
        )


@dataclass(frozen=True, slots=True)
class OperationalLogRecord:
    """One JSONL record emitted by the Driver logging pipeline."""

    schema_version: str
    sequence: int
    observed_at: str
    monotonic_ns: int
    level: str
    logger: str
    event: str
    message: str
    component: str
    pid: int
    thread_name: str
    source_module: str
    source_function: str
    source_file: str
    source_line: int
    correlation: CorrelationContext | None = None
    failure: FailureIdentity | None = None
    checkpoint: CheckpointLogFields | None = None
    failure_occurrence_count: int = 0
    failure_suppressed_count: int = 0
    episode_count: int | None = None
    episode_uid_sample: tuple[str, ...] = ()
    episode_uid_digest: str | None = None
    exception_chain: tuple[str, ...] = ()
    exception_chain_omitted: int = 0
    traceback_excerpt: str | None = None
    stack_frames: tuple[StackFrame, ...] = ()
    stack_frames_omitted: int = 0
    episode_uids_omitted: int = 0
    runtime_code_digest: str | None = None
    logical_stage_name: str | None = None
    physical_group_name: str | None = None
    operation: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version not in _SUPPORTED_OPERATIONAL_LOG_SCHEMAS:
            raise ValueError(f"unsupported operational log schema: {self.schema_version!r}")
        if self.schema_version == OPERATIONAL_LOG_SCHEMA_V1 and self.checkpoint is not None:
            raise ValueError("operational-log/v1 does not support checkpoint fields")
        if self.schema_version != OPERATIONAL_LOG_SCHEMA_VERSION and any(
            value is not None
            for value in (
                self.logical_stage_name,
                self.physical_group_name,
                self.operation,
            )
        ):
            raise ValueError(
                f"{self.schema_version} does not support typed observability scope fields"
            )
        _require_positive_integer(self.sequence, "sequence")
        _validate_timestamp(self.observed_at, "observed_at")
        _require_non_negative_integer(self.monotonic_ns, "monotonic_ns")
        for field_name, value in (
            ("level", self.level),
            ("logger", self.logger),
            ("event", self.event),
            ("component", self.component),
            ("thread_name", self.thread_name),
            ("source_module", self.source_module),
            ("source_function", self.source_function),
            ("source_file", self.source_file),
        ):
            _require_non_empty_string(value, field_name)
        if not isinstance(self.message, str):
            raise TypeError("message must be a string")
        _require_positive_integer(self.pid, "pid")
        _require_positive_integer(self.source_line, "source_line")
        if self.correlation is not None and not isinstance(self.correlation, CorrelationContext):
            raise TypeError("correlation must be a CorrelationContext or null")
        if self.failure is not None and not isinstance(self.failure, FailureIdentity):
            raise TypeError("failure must be a FailureIdentity or null")
        if self.checkpoint is not None and not isinstance(self.checkpoint, CheckpointLogFields):
            raise TypeError("checkpoint must be CheckpointLogFields or null")
        _require_non_negative_integer(self.failure_occurrence_count, "failure_occurrence_count")
        _require_non_negative_integer(self.failure_suppressed_count, "failure_suppressed_count")
        if self.failure is None and (
            self.failure_occurrence_count or self.failure_suppressed_count
        ):
            raise ValueError("failure counters require failure identity")
        if self.failure is not None and self.failure_occurrence_count < 1:
            raise ValueError("failure_occurrence_count must be positive for a failure")
        if (
            self.failure is not None
            and self.failure_suppressed_count > self.failure_occurrence_count - 1
        ):
            raise ValueError("failure_suppressed_count must be less than failure_occurrence_count")
        if self.episode_count is not None:
            _require_non_negative_integer(self.episode_count, "episode_count")
        _validate_non_empty_unique_strings(self.episode_uid_sample, "episode_uid_sample")
        if self.episode_uid_sample and self.episode_count is None:
            raise ValueError("episode_uid_sample requires episode_count")
        if self.episode_count is not None and len(self.episode_uid_sample) > self.episode_count:
            raise ValueError("episode_uid_sample must not exceed episode_count")
        _validate_non_empty_strings(self.exception_chain, "exception_chain")
        _require_non_negative_integer(self.exception_chain_omitted, "exception_chain_omitted")
        if any(not isinstance(frame, StackFrame) for frame in self.stack_frames):
            raise TypeError("stack_frames must contain only StackFrame values")
        _require_non_negative_integer(self.stack_frames_omitted, "stack_frames_omitted")
        _require_non_negative_integer(self.episode_uids_omitted, "episode_uids_omitted")
        if self.episode_count is None and self.episode_uids_omitted:
            raise ValueError("episode_uids_omitted requires episode_count")
        if self.episode_count is not None and self.episode_uids_omitted > self.episode_count:
            raise ValueError("episode_uids_omitted must not exceed episode_count")
        for field_name, optional_value in (
            ("episode_uid_digest", self.episode_uid_digest),
            ("traceback_excerpt", self.traceback_excerpt),
            ("runtime_code_digest", self.runtime_code_digest),
            ("logical_stage_name", self.logical_stage_name),
            ("physical_group_name", self.physical_group_name),
            ("operation", self.operation),
        ):
            if optional_value is not None:
                _require_non_empty_string(optional_value, field_name)

    def to_dict(self) -> dict[str, object]:
        correlation = self.correlation.to_dict() if self.correlation is not None else {}
        failure = self.failure.to_dict() if self.failure is not None else {}
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "sequence": self.sequence,
            "observed_at": self.observed_at,
            "monotonic_ns": self.monotonic_ns,
            "level": self.level,
            "logger": self.logger,
            "event": self.event,
            "message": self.message,
            "component": self.component,
            "run_id": correlation.get("run_id"),
            "stage_name": correlation.get("stage_name"),
            "segment_name": correlation.get("segment_name"),
            "task_id": correlation.get("task_id"),
            "attempt": correlation.get("attempt"),
            "flow_generation": correlation.get("flow_generation"),
            "node_id": correlation.get("node_id"),
            "worker_id": correlation.get("worker_id"),
            "actor_id": correlation.get("actor_id"),
            "pid": self.pid,
            "thread_name": self.thread_name,
            "episode_count": self.episode_count,
            "episode_uid_sample": list(self.episode_uid_sample),
            "episode_uid_digest": self.episode_uid_digest,
            "episode_uids_omitted": self.episode_uids_omitted,
            "failure_category": failure.get("failure_category"),
            "error_type": failure.get("error_type"),
            "failure_signature": failure.get("failure_signature"),
            "failure_action": failure.get("failure_action"),
            "failure_occurrence_count": self.failure_occurrence_count,
            "failure_suppressed_count": self.failure_suppressed_count,
            "exception_chain": list(self.exception_chain),
            "exception_chain_omitted": self.exception_chain_omitted,
            "traceback_excerpt": self.traceback_excerpt,
            "stack_frames": [frame.to_dict() for frame in self.stack_frames],
            "stack_frames_omitted": self.stack_frames_omitted,
            "source_module": self.source_module,
            "source_function": self.source_function,
            "source_file": self.source_file,
            "source_line": self.source_line,
            "runtime_code_digest": self.runtime_code_digest,
        }
        if self.schema_version != OPERATIONAL_LOG_SCHEMA_V1 and self.checkpoint is not None:
            payload.update(self.checkpoint.to_flat_dict())
        if self.schema_version == OPERATIONAL_LOG_SCHEMA_VERSION:
            payload.update(
                {
                    "logical_stage_name": self.logical_stage_name,
                    "physical_group_name": self.physical_group_name,
                    "operation": self.operation,
                }
            )
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> OperationalLogRecord:
        schema_version = _required_string(raw, "schema_version")
        if schema_version not in _SUPPORTED_OPERATIONAL_LOG_SCHEMAS:
            raise ValueError(f"unsupported operational log schema: {schema_version!r}")
        allowed_fields = (
            _OPERATIONAL_LOG_V1_FIELDS
            if schema_version == OPERATIONAL_LOG_SCHEMA_V1
            else _OPERATIONAL_LOG_V2_FIELDS
            if schema_version == OPERATIONAL_LOG_SCHEMA_V2
            else _OPERATIONAL_LOG_FIELDS
        )
        _reject_unknown_fields(raw, allowed_fields, "operational log record")
        correlation = _correlation_from_flat_dict(raw)
        failure = _failure_from_flat_dict(raw)
        episode_uid_sample = _required_string_tuple(raw, "episode_uid_sample")
        exception_chain = _required_string_tuple(raw, "exception_chain")
        stack_frames_raw = raw.get("stack_frames")
        if not isinstance(stack_frames_raw, list) or any(
            not isinstance(value, Mapping) for value in stack_frames_raw
        ):
            raise ValueError("stack_frames must be a list of objects")
        return cls(
            schema_version=schema_version,
            sequence=_required_integer(raw, "sequence"),
            observed_at=_required_string(raw, "observed_at"),
            monotonic_ns=_required_integer(raw, "monotonic_ns"),
            level=_required_string(raw, "level"),
            logger=_required_string(raw, "logger"),
            event=_required_string(raw, "event"),
            message=_required_string(raw, "message"),
            component=_required_string(raw, "component"),
            pid=_required_integer(raw, "pid"),
            thread_name=_required_string(raw, "thread_name"),
            source_module=_required_string(raw, "source_module"),
            source_function=_required_string(raw, "source_function"),
            source_file=_required_string(raw, "source_file"),
            source_line=_required_integer(raw, "source_line"),
            correlation=correlation,
            failure=failure,
            checkpoint=(
                None
                if schema_version == OPERATIONAL_LOG_SCHEMA_V1
                else CheckpointLogFields.from_flat_dict(raw)
            ),
            failure_occurrence_count=_required_integer(raw, "failure_occurrence_count"),
            failure_suppressed_count=_required_integer(raw, "failure_suppressed_count"),
            episode_count=_optional_integer(raw.get("episode_count"), "episode_count"),
            episode_uid_sample=episode_uid_sample,
            episode_uid_digest=_optional_string(
                raw.get("episode_uid_digest"), "episode_uid_digest"
            ),
            episode_uids_omitted=_required_integer(raw, "episode_uids_omitted"),
            exception_chain=exception_chain,
            exception_chain_omitted=_required_integer(raw, "exception_chain_omitted"),
            traceback_excerpt=_optional_string(raw.get("traceback_excerpt"), "traceback_excerpt"),
            stack_frames=tuple(
                StackFrame.from_dict(cast(Mapping[str, object], value))
                for value in stack_frames_raw
            ),
            stack_frames_omitted=_required_integer(raw, "stack_frames_omitted"),
            runtime_code_digest=_optional_string(
                raw.get("runtime_code_digest"), "runtime_code_digest"
            ),
            logical_stage_name=_optional_string(
                raw.get("logical_stage_name"), "logical_stage_name"
            ),
            physical_group_name=_optional_string(
                raw.get("physical_group_name"), "physical_group_name"
            ),
            operation=_optional_string(raw.get("operation"), "operation"),
        )


_CORRELATION_FIELDS = {
    "run_id",
    "stage_name",
    "segment_name",
    "task_id",
    "attempt",
    "flow_generation",
    "node_id",
    "worker_id",
    "actor_id",
}
_FAILURE_FIELDS = {
    "failure_category",
    "error_type",
    "failure_signature",
    "failure_action",
}
_CHECKPOINT_FIELD_NAMES = (
    "checkpoint_status",
    "checkpoint_lmdb_path",
    "completion_lmdb_read",
    "total_episodes",
    "restored_episodes",
    "scheduled_episodes",
    "processed_episodes",
    "failure_affected_episodes",
    "task_skipped_episodes",
    "unresolved_episodes",
)
_CHECKPOINT_FIELDS = set(_CHECKPOINT_FIELD_NAMES)
_OPERATIONAL_LOG_V1_FIELDS = {
    "schema_version",
    "sequence",
    "observed_at",
    "monotonic_ns",
    "level",
    "logger",
    "event",
    "message",
    "component",
    *_CORRELATION_FIELDS,
    "pid",
    "thread_name",
    "episode_count",
    "episode_uid_sample",
    "episode_uid_digest",
    "episode_uids_omitted",
    *_FAILURE_FIELDS,
    "failure_occurrence_count",
    "failure_suppressed_count",
    "exception_chain",
    "exception_chain_omitted",
    "traceback_excerpt",
    "stack_frames",
    "stack_frames_omitted",
    "source_module",
    "source_function",
    "source_file",
    "source_line",
    "runtime_code_digest",
}
_OPERATIONAL_LOG_V2_FIELDS = _OPERATIONAL_LOG_V1_FIELDS | _CHECKPOINT_FIELDS
_OPERATIONAL_LOG_FIELDS = _OPERATIONAL_LOG_V2_FIELDS | {
    "logical_stage_name",
    "physical_group_name",
    "operation",
}


def _correlation_from_flat_dict(raw: Mapping[str, object]) -> CorrelationContext | None:
    values = {field: raw.get(field) for field in _CORRELATION_FIELDS}
    if all(value is None for value in values.values()):
        return None
    if values["run_id"] is None:
        raise ValueError("run_id is required when correlation fields are present")
    return CorrelationContext.from_dict(values)


def _failure_from_flat_dict(raw: Mapping[str, object]) -> FailureIdentity | None:
    values = {field: raw.get(field) for field in _FAILURE_FIELDS}
    if all(value is None for value in values.values()):
        return None
    if any(value is None for value in values.values()):
        raise ValueError("failure identity fields must be all present or all null")
    return FailureIdentity.from_dict(values)


def _required_string_tuple(raw: Mapping[str, object], field_name: str) -> tuple[str, ...]:
    value = raw.get(field_name)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a list of strings")
    return tuple(value)


def _reject_unknown_fields(
    raw: Mapping[str, object], allowed: set[str], contract_name: str
) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{contract_name} contains unknown fields: {', '.join(unknown)}")


def _required_string(raw: Mapping[str, object], field_name: str) -> str:
    try:
        value = raw[field_name]
    except KeyError as error:
        raise ValueError(f"{field_name} is required") from error
    _require_non_empty_string(value, field_name)
    return cast(str, value)


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    _require_non_empty_string(value, field_name)
    return cast(str, value)


def _required_integer(raw: Mapping[str, object], field_name: str) -> int:
    try:
        value = raw[field_name]
    except KeyError as error:
        raise ValueError(f"{field_name} is required") from error
    _require_integer(value, field_name)
    return cast(int, value)


def _optional_integer(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    _require_integer(value, field_name)
    return cast(int, value)


def _optional_bool(value: object, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean or null")
    return value


def _required_bool(raw: Mapping[str, object], field_name: str) -> bool:
    try:
        value = raw[field_name]
    except KeyError as error:
        raise ValueError(f"{field_name} is required") from error
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean")
    return value


def _require_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _require_integer(value: object, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")


def _require_positive_integer(value: object, field_name: str) -> None:
    _require_integer(value, field_name)
    if cast(int, value) <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _require_non_negative_integer(value: object, field_name: str) -> None:
    _require_integer(value, field_name)
    if cast(int, value) < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")


def _validate_non_empty_unique_strings(values: tuple[str, ...], field_name: str) -> None:
    _validate_non_empty_strings(values, field_name)
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must not contain duplicates")


def _validate_non_empty_strings(values: tuple[str, ...], field_name: str) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{field_name} must be a tuple")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field_name} must contain only non-empty strings")


def _validate_timestamp(value: object, field_name: str) -> None:
    _require_non_empty_string(value, field_name)
    text = cast(str, value)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field_name} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
