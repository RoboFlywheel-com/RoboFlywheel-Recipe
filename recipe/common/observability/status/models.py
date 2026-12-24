"""Versioned contracts for lightweight Driver-side run observability."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Literal, cast

RUN_STATUS_SCHEMA_VERSION = "run-status/v1"
RUN_ERROR_SCHEMA_VERSION = "run-error/v1"
RUN_TIMING_SCHEMA_VERSION = "run-timing/v1"
MAX_RUN_TIMING_STAGES = 512
MAX_RUN_TIMING_MISSING_REASONS = 32
MultiPassStage = Literal["pass1", "converge", "pass2"]
MULTIPASS_STAGES: tuple[MultiPassStage, ...] = ("pass1", "converge", "pass2")


class RunPhase(str, Enum):
    PREPARING = "preparing"
    EXECUTING = "executing"
    FINALIZING = "finalizing"
    TERMINAL = "terminal"


class RunOutcome(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    SUCCEEDED_WITH_CLEANUP_PENDING = "succeeded_with_cleanup_pending"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


class RunHealth(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    STALLED = "stalled"
    NEEDS_ATTENTION = "needs_attention"
    UNKNOWN = "unknown"


class RunTimingState(str, Enum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class RunPhaseTiming:
    state: RunTimingState
    started_at: str | None
    finished_at: str | None
    elapsed_seconds: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.state, RunTimingState):
            raise TypeError("phase timing state must be a RunTimingState")
        if self.started_at is not None:
            _validate_timestamp(self.started_at, "phase timing started_at")
        if self.finished_at is not None:
            _validate_timestamp(self.finished_at, "phase timing finished_at")
        if self.elapsed_seconds is not None:
            _validate_non_negative_number(self.elapsed_seconds, "phase timing elapsed_seconds")
        if self.state is RunTimingState.NOT_STARTED:
            if any(
                value is not None
                for value in (self.started_at, self.finished_at, self.elapsed_seconds)
            ):
                raise ValueError("not_started phase timing cannot contain measured values")
        elif self.state is RunTimingState.RUNNING:
            if self.started_at is None or self.finished_at is not None:
                raise ValueError("running phase timing requires only started_at")
            if self.elapsed_seconds is None:
                raise ValueError("running phase timing requires elapsed_seconds")
        elif self.started_at is None or self.finished_at is None or self.elapsed_seconds is None:
            raise ValueError("complete phase timing requires all measured values")

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_seconds": self.elapsed_seconds,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunPhaseTiming:
        return cls(
            state=RunTimingState(_required_string(raw, "state")),
            started_at=_optional_string(raw.get("started_at"), "started_at"),
            finished_at=_optional_string(raw.get("finished_at"), "finished_at"),
            elapsed_seconds=_optional_non_negative_number(
                raw.get("elapsed_seconds"), "elapsed_seconds"
            ),
        )


@dataclass(frozen=True, slots=True)
class RunStageTiming:
    name: str
    physical_groups: tuple[str, ...]
    active_started_at: str | None
    active_finished_at: str | None
    active_wall_seconds: float | None
    attempt_service_seconds: float
    batch_elapsed_seconds: float
    retry_backoff_seconds: float
    attempt_count: int
    batch_count: int
    retry_count: int
    complete: bool
    missing_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("stage timing name must be non-empty")
        _validate_string_tuple(self.physical_groups, "physical_groups")
        _validate_string_tuple(self.missing_reasons, "missing_reasons")
        if tuple(sorted(set(self.physical_groups))) != self.physical_groups:
            raise ValueError("physical_groups must be unique and sorted")
        if tuple(sorted(set(self.missing_reasons))) != self.missing_reasons:
            raise ValueError("missing_reasons must be unique and sorted")
        if self.active_started_at is not None:
            _validate_timestamp(self.active_started_at, "active_started_at")
        if self.active_finished_at is not None:
            _validate_timestamp(self.active_finished_at, "active_finished_at")
        for name, value in (
            ("active_wall_seconds", self.active_wall_seconds),
            ("attempt_service_seconds", self.attempt_service_seconds),
            ("batch_elapsed_seconds", self.batch_elapsed_seconds),
            ("retry_backoff_seconds", self.retry_backoff_seconds),
        ):
            if value is not None:
                _validate_non_negative_number(value, name)
        for name, value in (
            ("attempt_count", self.attempt_count),
            ("batch_count", self.batch_count),
            ("retry_count", self.retry_count),
        ):
            if not _is_non_negative_int(value):
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(self.complete, bool):
            raise TypeError("stage timing complete must be a boolean")
        if self.complete and self.missing_reasons:
            raise ValueError("complete stage timing cannot have missing_reasons")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "physical_groups": list(self.physical_groups),
            "active_started_at": self.active_started_at,
            "active_finished_at": self.active_finished_at,
            "active_wall_seconds": self.active_wall_seconds,
            "attempt_service_seconds": self.attempt_service_seconds,
            "batch_elapsed_seconds": self.batch_elapsed_seconds,
            "retry_backoff_seconds": self.retry_backoff_seconds,
            "attempt_count": self.attempt_count,
            "batch_count": self.batch_count,
            "retry_count": self.retry_count,
            "complete": self.complete,
            "missing_reasons": list(self.missing_reasons),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunStageTiming:
        return cls(
            name=_required_string(raw, "name"),
            physical_groups=_string_tuple(raw.get("physical_groups"), "physical_groups"),
            active_started_at=_optional_string(raw.get("active_started_at"), "active_started_at"),
            active_finished_at=_optional_string(
                raw.get("active_finished_at"), "active_finished_at"
            ),
            active_wall_seconds=_optional_non_negative_number(
                raw.get("active_wall_seconds"), "active_wall_seconds"
            ),
            attempt_service_seconds=_required_non_negative_number(raw, "attempt_service_seconds"),
            batch_elapsed_seconds=_required_non_negative_number(raw, "batch_elapsed_seconds"),
            retry_backoff_seconds=_required_non_negative_number(raw, "retry_backoff_seconds"),
            attempt_count=_required_int(raw, "attempt_count"),
            batch_count=_required_int(raw, "batch_count"),
            retry_count=_required_int(raw, "retry_count"),
            complete=_required_bool(raw, "complete"),
            missing_reasons=_string_tuple(raw.get("missing_reasons"), "missing_reasons"),
        )


@dataclass(frozen=True, slots=True)
class RunTimingSnapshot:
    attempt_id: str
    complete: bool
    started_at: str
    finished_at: str | None
    total_elapsed_seconds: float
    startup: RunPhaseTiming
    pipeline: RunPhaseTiming
    finalization: RunPhaseTiming
    stages: tuple[RunStageTiming, ...] = ()
    missing_reasons: tuple[str, ...] = ()
    scope: str = "driver_attempt"
    schema_version: str = RUN_TIMING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RUN_TIMING_SCHEMA_VERSION:
            raise ValueError(f"unsupported run timing schema: {self.schema_version!r}")
        if self.scope != "driver_attempt":
            raise ValueError("run timing scope must be driver_attempt")
        if not isinstance(self.attempt_id, str) or not self.attempt_id.strip():
            raise ValueError("attempt_id must be non-empty")
        if not isinstance(self.complete, bool):
            raise TypeError("run timing complete must be a boolean")
        _validate_timestamp(self.started_at, "timing started_at")
        if self.finished_at is not None:
            _validate_timestamp(self.finished_at, "timing finished_at")
        if self.complete != (self.finished_at is not None):
            raise ValueError("complete run timing requires finished_at and vice versa")
        if self.complete and any(
            phase.state is RunTimingState.RUNNING
            for phase in (self.startup, self.pipeline, self.finalization)
        ):
            raise ValueError("complete run timing cannot contain a running phase")
        _validate_non_negative_number(self.total_elapsed_seconds, "total_elapsed_seconds")
        if len(self.stages) > MAX_RUN_TIMING_STAGES:
            raise ValueError(f"stage timings exceed limit {MAX_RUN_TIMING_STAGES}")
        names = tuple(stage.name for stage in self.stages)
        if names != tuple(sorted(set(names))):
            raise ValueError("stage timings must be unique and sorted by name")
        _validate_string_tuple(self.missing_reasons, "timing missing_reasons")
        if len(self.missing_reasons) > MAX_RUN_TIMING_MISSING_REASONS:
            raise ValueError(
                f"timing missing_reasons exceed limit {MAX_RUN_TIMING_MISSING_REASONS}"
            )
        if tuple(sorted(set(self.missing_reasons))) != self.missing_reasons:
            raise ValueError("timing missing_reasons must be unique and sorted")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "scope": self.scope,
            "attempt_id": self.attempt_id,
            "complete": self.complete,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_elapsed_seconds": self.total_elapsed_seconds,
            "phases": {
                "startup": self.startup.to_dict(),
                "pipeline": self.pipeline.to_dict(),
                "finalization": self.finalization.to_dict(),
            },
            "stages": [stage.to_dict() for stage in self.stages],
            "missing_reasons": list(self.missing_reasons),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunTimingSnapshot:
        phases = raw.get("phases")
        stages = raw.get("stages")
        if not isinstance(phases, Mapping):
            raise ValueError("timing phases must be an object")
        if not isinstance(stages, list) or any(not isinstance(item, Mapping) for item in stages):
            raise ValueError("timing stages must be a list of objects")
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            scope=_required_string(raw, "scope"),
            attempt_id=_required_string(raw, "attempt_id"),
            complete=_required_bool(raw, "complete"),
            started_at=_required_string(raw, "started_at"),
            finished_at=_optional_string(raw.get("finished_at"), "finished_at"),
            total_elapsed_seconds=_required_non_negative_number(raw, "total_elapsed_seconds"),
            startup=RunPhaseTiming.from_dict(_required_mapping(phases, "startup")),
            pipeline=RunPhaseTiming.from_dict(_required_mapping(phases, "pipeline")),
            finalization=RunPhaseTiming.from_dict(_required_mapping(phases, "finalization")),
            stages=tuple(RunStageTiming.from_dict(item) for item in stages),
            missing_reasons=_string_tuple(raw.get("missing_reasons"), "missing_reasons"),
        )


@dataclass(frozen=True, slots=True)
class RunProgress:
    """Episode-level progress; ``None`` means enumeration is not complete."""

    total_episodes: int | None = None
    restored_episodes: int = 0
    scheduled_episodes: int | None = None
    processed_episodes: int = 0
    failure_affected_episodes: int = 0
    task_skipped_episodes: int = 0
    unresolved_episodes: int | None = None
    terminal_episodes: int | None = None
    completion_ratio: float | None = None

    def __post_init__(self) -> None:
        integer_values = (
            self.restored_episodes,
            self.processed_episodes,
            self.failure_affected_episodes,
            self.task_skipped_episodes,
        )
        if any(not _is_non_negative_int(value) for value in integer_values):
            raise ValueError("progress counts must be non-negative integers")
        optional_counts = (
            self.total_episodes,
            self.scheduled_episodes,
            self.unresolved_episodes,
            self.terminal_episodes,
        )
        if any(value is not None and not _is_non_negative_int(value) for value in optional_counts):
            raise ValueError("optional progress counts must be non-negative integers or null")
        if self.total_episodes is None:
            if any(
                value is not None
                for value in (
                    self.scheduled_episodes,
                    self.unresolved_episodes,
                    self.terminal_episodes,
                    self.completion_ratio,
                )
            ):
                raise ValueError("derived progress fields require total_episodes")
            return
        expected_scheduled = self.total_episodes - self.restored_episodes
        if expected_scheduled < 0 or self.scheduled_episodes != expected_scheduled:
            raise ValueError("scheduled_episodes must equal total_episodes - restored_episodes")
        partition = (
            self.restored_episodes
            + self.processed_episodes
            + self.failure_affected_episodes
            + self.task_skipped_episodes
        )
        expected_unresolved = self.total_episodes - partition
        if expected_unresolved < 0 or self.unresolved_episodes != expected_unresolved:
            raise ValueError("progress categories must not exceed total_episodes")
        expected_terminal = self.total_episodes - expected_unresolved
        if self.terminal_episodes != expected_terminal:
            raise ValueError("terminal_episodes must equal total_episodes - unresolved_episodes")
        expected_ratio = (
            1.0 if self.total_episodes == 0 else expected_terminal / self.total_episodes
        )
        if self.completion_ratio != expected_ratio:
            raise ValueError("completion_ratio does not match Episode counts")

    @classmethod
    def enumerating(cls) -> RunProgress:
        return cls()

    @classmethod
    def from_counts(
        cls,
        *,
        total_episodes: int,
        restored_episodes: int = 0,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
    ) -> RunProgress:
        terminal = (
            restored_episodes
            + processed_episodes
            + failure_affected_episodes
            + task_skipped_episodes
        )
        unresolved = total_episodes - terminal
        if unresolved < 0:
            raise ValueError("progress categories must not exceed total_episodes")
        ratio = 1.0 if total_episodes == 0 else terminal / total_episodes
        return cls(
            total_episodes=total_episodes,
            restored_episodes=restored_episodes,
            scheduled_episodes=total_episodes - restored_episodes,
            processed_episodes=processed_episodes,
            failure_affected_episodes=failure_affected_episodes,
            task_skipped_episodes=task_skipped_episodes,
            unresolved_episodes=unresolved,
            terminal_episodes=terminal,
            completion_ratio=ratio,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "total_episodes": self.total_episodes,
            "restored_episodes": self.restored_episodes,
            "scheduled_episodes": self.scheduled_episodes,
            "processed_episodes": self.processed_episodes,
            "failure_affected_episodes": self.failure_affected_episodes,
            "task_skipped_episodes": self.task_skipped_episodes,
            "unresolved_episodes": self.unresolved_episodes,
            "terminal_episodes": self.terminal_episodes,
            "completion_ratio": self.completion_ratio,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunProgress:
        try:
            return cls(
                total_episodes=_optional_int(raw.get("total_episodes"), "total_episodes"),
                restored_episodes=_required_int(raw, "restored_episodes"),
                scheduled_episodes=_optional_int(
                    raw.get("scheduled_episodes"), "scheduled_episodes"
                ),
                processed_episodes=_required_int(raw, "processed_episodes"),
                failure_affected_episodes=_required_int(raw, "failure_affected_episodes"),
                task_skipped_episodes=_required_int(raw, "task_skipped_episodes"),
                unresolved_episodes=_optional_int(
                    raw.get("unresolved_episodes"), "unresolved_episodes"
                ),
                terminal_episodes=_optional_int(raw.get("terminal_episodes"), "terminal_episodes"),
                completion_ratio=_optional_float(raw.get("completion_ratio"), "completion_ratio"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid run progress: {error}") from error


@dataclass(frozen=True, slots=True)
class RunErrorSummary:
    retry_events: int = 0
    skip_events: int = 0
    terminate_events: int = 0
    distinct_error_groups: int = 0
    samples_truncated: bool = False

    def __post_init__(self) -> None:
        values = (
            self.retry_events,
            self.skip_events,
            self.terminate_events,
            self.distinct_error_groups,
        )
        if any(not _is_non_negative_int(value) for value in values):
            raise ValueError("error summary counts must be non-negative integers")
        if not isinstance(self.samples_truncated, bool):
            raise TypeError("samples_truncated must be a boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "retry_events": self.retry_events,
            "skip_events": self.skip_events,
            "terminate_events": self.terminate_events,
            "distinct_error_groups": self.distinct_error_groups,
            "samples_truncated": self.samples_truncated,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunErrorSummary:
        try:
            return cls(
                retry_events=_required_int(raw, "retry_events"),
                skip_events=_required_int(raw, "skip_events"),
                terminate_events=_required_int(raw, "terminate_events"),
                distinct_error_groups=_required_int(raw, "distinct_error_groups"),
                samples_truncated=_required_bool(raw, "samples_truncated"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid run error summary: {error}") from error


@dataclass(frozen=True, slots=True)
class RunAttention:
    required: bool = False
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.required, bool):
            raise TypeError("attention.required must be a boolean")
        if self.required and (self.reason is None or not self.reason.strip()):
            raise ValueError("attention.reason is required when attention is required")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("attention.reason must be a string or null")

    def to_dict(self) -> dict[str, object]:
        return {"required": self.required, "reason": self.reason}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunAttention:
        required = _required_bool(raw, "required")
        reason = raw.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("attention.reason must be a string or null")
        return cls(required=required, reason=reason)


@dataclass(frozen=True, slots=True)
class RunStatusSnapshot:
    schema_version: str
    run_id: str
    phase: RunPhase
    outcome: RunOutcome
    health: RunHealth
    started_at: str
    updated_at: str
    last_progress_at: str
    current_stage: str | None
    progress: RunProgress
    errors: RunErrorSummary
    attention: RunAttention
    completed_at: str | None = None
    timing: RunTimingSnapshot | None = None
    multipass_progress: Mapping[MultiPassStage, RunProgress] | None = None

    def __post_init__(self) -> None:
        if self.schema_version != RUN_STATUS_SCHEMA_VERSION:
            raise ValueError(f"unsupported run status schema: {self.schema_version!r}")
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        for name, value in (
            ("started_at", self.started_at),
            ("updated_at", self.updated_at),
            ("last_progress_at", self.last_progress_at),
        ):
            _validate_timestamp(value, name)
        if self.completed_at is not None:
            _validate_timestamp(self.completed_at, "completed_at")
        if self.current_stage is not None and not self.current_stage.strip():
            raise ValueError("current_stage must be non-empty or null")
        if self.timing is not None and not isinstance(self.timing, RunTimingSnapshot):
            raise TypeError("timing must be a RunTimingSnapshot or null")
        if self.multipass_progress is not None and (
            set(self.multipass_progress) != set(MULTIPASS_STAGES)
            or any(
                not isinstance(value, RunProgress) or value.total_episodes is None
                for value in self.multipass_progress.values()
            )
        ):
            raise ValueError("multipass_progress requires known counts for all three stages")
        if self.phase is RunPhase.TERMINAL and self.outcome is RunOutcome.RUNNING:
            raise ValueError("terminal phase requires a terminal outcome")
        if self.phase is not RunPhase.TERMINAL and self.outcome is not RunOutcome.RUNNING:
            raise ValueError("non-terminal phase requires outcome=running")

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "phase": self.phase.value,
            "outcome": self.outcome.value,
            "health": self.health.value,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "last_progress_at": self.last_progress_at,
            "completed_at": self.completed_at,
            "current_stage": self.current_stage,
            "progress": self.progress.to_dict(),
            "errors": self.errors.to_dict(),
            "attention": self.attention.to_dict(),
        }
        if self.timing is not None:
            result["timing"] = self.timing.to_dict()
        if self.multipass_progress is not None:
            result["multipass_progress"] = {
                stage: progress.to_dict() for stage, progress in self.multipass_progress.items()
            }
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunStatusSnapshot:
        try:
            progress = raw["progress"]
            errors = raw["errors"]
            attention = raw["attention"]
            if not isinstance(progress, Mapping):
                raise ValueError("progress must be an object")
            if not isinstance(errors, Mapping):
                raise ValueError("errors must be an object")
            if not isinstance(attention, Mapping):
                raise ValueError("attention must be an object")
            timing = raw.get("timing")
            if timing is not None and not isinstance(timing, Mapping):
                raise ValueError("timing must be an object or absent")
            multipass = raw.get("multipass_progress")
            if multipass is not None and (
                not isinstance(multipass, Mapping)
                or set(multipass) != set(MULTIPASS_STAGES)
                or not all(isinstance(value, Mapping) for value in multipass.values())
            ):
                raise ValueError("multipass_progress must contain the three stage objects")
            return cls(
                schema_version=_required_string(raw, "schema_version"),
                run_id=_required_string(raw, "run_id"),
                phase=RunPhase(_required_string(raw, "phase")),
                outcome=RunOutcome(_required_string(raw, "outcome")),
                health=RunHealth(_required_string(raw, "health")),
                started_at=_required_string(raw, "started_at"),
                updated_at=_required_string(raw, "updated_at"),
                last_progress_at=_required_string(raw, "last_progress_at"),
                completed_at=_optional_string(raw.get("completed_at"), "completed_at"),
                current_stage=_optional_string(raw.get("current_stage"), "current_stage"),
                progress=RunProgress.from_dict(progress),
                errors=RunErrorSummary.from_dict(errors),
                attention=RunAttention.from_dict(attention),
                timing=(
                    None
                    if timing is None
                    else RunTimingSnapshot.from_dict(cast(Mapping[str, object], timing))
                ),
                multipass_progress=(
                    None
                    if multipass is None
                    else {
                        stage: RunProgress.from_dict(multipass[stage]) for stage in MULTIPASS_STAGES
                    }
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid run status snapshot: {error}") from error


@dataclass(frozen=True, slots=True)
class RunErrorRecord:
    schema_version: str
    run_id: str
    occurred_at: str
    first_occurred_at: str
    stage_name: str
    task_id: str | None
    episode_uids: tuple[str, ...]
    episode_count: int
    category: str
    error_type: str
    message: str
    action: str
    attempts: int
    failure_signature: str
    occurrence_count: int = 1
    node_id: str | None = None
    flow_generation: int | None = None
    execution_condition_digest: str | None = None
    traceback_excerpt: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != RUN_ERROR_SCHEMA_VERSION:
            raise ValueError(f"unsupported run error schema: {self.schema_version!r}")
        for name, value in (
            ("run_id", self.run_id),
            ("stage_name", self.stage_name),
            ("category", self.category),
            ("error_type", self.error_type),
            ("message", self.message),
            ("failure_signature", self.failure_signature),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        occurred_at = _parse_timestamp(self.occurred_at, "occurred_at")
        first_occurred_at = _parse_timestamp(
            self.first_occurred_at,
            "first_occurred_at",
        )
        if occurred_at < first_occurred_at:
            raise ValueError("occurred_at must not precede first_occurred_at")
        if self.task_id is not None and (
            not isinstance(self.task_id, str) or not self.task_id.strip()
        ):
            raise ValueError("task_id must be a non-empty string or null")
        if any(not isinstance(uid, str) or not uid.strip() for uid in self.episode_uids):
            raise ValueError("episode_uids must contain only non-empty strings")
        if len(self.episode_uids) != len(set(self.episode_uids)):
            raise ValueError("episode_uids must not contain duplicates")
        if not _is_non_negative_int(self.episode_count):
            raise ValueError("episode_count must be a non-negative integer")
        if self.episode_count < len(self.episode_uids):
            raise ValueError("episode_count must include every sampled episode_uid")
        if self.action not in {"retry", "skip", "terminate"}:
            raise ValueError("action must be retry, skip, or terminate")
        if not _is_positive_int(self.attempts):
            raise ValueError("attempts must be a positive integer")
        if not _is_positive_int(self.occurrence_count):
            raise ValueError("occurrence_count must be a positive integer")
        if self.node_id is not None and (
            not isinstance(self.node_id, str) or not self.node_id.strip()
        ):
            raise ValueError("node_id must be a non-empty string or null")
        if self.flow_generation is not None and not _is_non_negative_int(self.flow_generation):
            raise ValueError("flow_generation must be a non-negative integer or null")
        optional_text_fields: tuple[tuple[str, str | None], ...] = (
            ("execution_condition_digest", self.execution_condition_digest),
            ("traceback_excerpt", self.traceback_excerpt),
        )
        for optional_name, optional_value in optional_text_fields:
            if optional_value is not None and (
                not isinstance(optional_value, str) or not optional_value.strip()
            ):
                raise ValueError(f"{optional_name} must be a non-empty string or null")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "occurred_at": self.occurred_at,
            "first_occurred_at": self.first_occurred_at,
            "stage_name": self.stage_name,
            "task_id": self.task_id,
            "episode_uids": list(self.episode_uids),
            "episode_count": self.episode_count,
            "category": self.category,
            "error_type": self.error_type,
            "message": self.message,
            "action": self.action,
            "attempts": self.attempts,
            "failure_signature": self.failure_signature,
            "occurrence_count": self.occurrence_count,
            "node_id": self.node_id,
            "flow_generation": self.flow_generation,
            "execution_condition_digest": self.execution_condition_digest,
            "traceback_excerpt": self.traceback_excerpt,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunErrorRecord:
        schema = _required_string(raw, "schema_version")
        if schema != RUN_ERROR_SCHEMA_VERSION:
            raise ValueError(f"unsupported run error schema: {schema!r}")
        episode_uids = raw.get("episode_uids")
        if not isinstance(episode_uids, list) or any(
            not isinstance(value, str) or not value for value in episode_uids
        ):
            raise ValueError("episode_uids must be a list of non-empty strings")
        return cls(
            schema_version=schema,
            run_id=_required_string(raw, "run_id"),
            occurred_at=_required_string(raw, "occurred_at"),
            first_occurred_at=_required_string(raw, "first_occurred_at"),
            stage_name=_required_string(raw, "stage_name"),
            task_id=_optional_string(raw.get("task_id"), "task_id"),
            episode_uids=tuple(episode_uids),
            episode_count=_required_int(raw, "episode_count"),
            category=_required_string(raw, "category"),
            error_type=_required_string(raw, "error_type"),
            message=_required_string(raw, "message"),
            action=_required_string(raw, "action"),
            attempts=_required_int(raw, "attempts"),
            failure_signature=_required_string(raw, "failure_signature"),
            occurrence_count=_required_int(raw, "occurrence_count"),
            node_id=_optional_string(raw.get("node_id"), "node_id"),
            flow_generation=_optional_int(raw.get("flow_generation"), "flow_generation"),
            execution_condition_digest=_optional_string(
                raw.get("execution_condition_digest"), "execution_condition_digest"
            ),
            traceback_excerpt=_optional_string(raw.get("traceback_excerpt"), "traceback_excerpt"),
        )


def _required_string(raw: Mapping[str, object], name: str) -> str:
    value = raw[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string or null")
    return value


def _required_int(raw: Mapping[str, object], name: str) -> int:
    value = raw[name]
    if not _is_non_negative_int(value):
        raise ValueError(f"{name} must be a non-negative integer")
    return cast(int, value)


def _required_non_negative_number(raw: Mapping[str, object], name: str) -> float:
    value = raw[name]
    _validate_non_negative_number(value, name)
    return float(cast(int | float, value))


def _optional_non_negative_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    _validate_non_negative_number(value, name)
    return float(cast(int | float, value))


def _optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if not _is_non_negative_int(value):
        raise ValueError(f"{name} must be a non-negative integer or null")
    return cast(int, value)


def _optional_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be between zero and one")
    return number


def _required_bool(raw: Mapping[str, object], name: str) -> bool:
    value = raw[name]
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _required_mapping(raw: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = raw.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return cast(Mapping[str, object], value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{name} must be a list of non-empty strings")
    return tuple(value)


def _validate_string_tuple(value: tuple[str, ...], name: str) -> None:
    if not isinstance(value, tuple) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{name} must contain non-empty strings")


def _validate_non_negative_number(value: object, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_timestamp(value: str, name: str) -> None:
    _parse_timestamp(value, name)


def _parse_timestamp(value: str, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a timezone-aware ISO 8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be a valid ISO 8601 timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware ISO 8601 timestamp")
    return parsed
