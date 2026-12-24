"""Framework exception hierarchy and backend-independent failure policy."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


class CuratorError(Exception):
    """Base class for expected framework errors."""


class ConfigurationError(CuratorError):
    """Raised when user-supplied configuration is invalid."""


class UnsupportedRecipeSchemaVersionError(ConfigurationError):
    """Raised when a Recipe schema version is not supported."""


class ContractError(CuratorError):
    """Raised when a component violates a framework contract."""


class DataInvariantError(CuratorError):
    """Raised when input data violates a required invariant."""


class DatasetPublicationHardError(ContractError):
    """Stop a Run when its frozen Dataset plan or target identity conflicts."""


class UnsupportedFormatVersionError(DataInvariantError):
    """Raised when a data format version is not supported."""


class EpisodeStateError(ContractError):
    """Raised for an invalid Episode state transition."""


class EpisodeDataError(CuratorError):
    """Raised when one Episode is invalid but the dataset may continue."""


class PermanentEpisodeDataError(EpisodeDataError):
    """Identify a confirmed defect in one Episode's input outside the failure budget."""


class TransientIOError(CuratorError):
    """Raised for an explicitly retryable external I/O failure."""


class WorkerExecutionError(CuratorError):
    """Raised after an execution backend exhausts worker-loss recovery."""

    def __init__(
        self,
        message: str,
        *,
        backend_error_type: str | None = None,
        run_id: str | None = None,
        stage_names: tuple[str, ...] = (),
        max_attempts: int | None = None,
    ) -> None:
        _require_non_empty_string(message, "message")
        if backend_error_type is not None:
            _require_non_empty_string(backend_error_type, "backend_error_type")
        if run_id is not None:
            _require_non_empty_string(run_id, "run_id")
        if not isinstance(stage_names, tuple) or any(
            not isinstance(stage_name, str) or not stage_name.strip() for stage_name in stage_names
        ):
            raise TypeError("stage_names must be a tuple of non-empty strings")
        if max_attempts is not None and (
            not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts <= 0
        ):
            raise ValueError("max_attempts must be a positive integer or null")
        self.message = message
        self.backend_error_type = backend_error_type
        self.run_id = run_id
        self.stage_names = stage_names
        self.max_attempts = max_attempts
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        fields: list[str] = []
        if self.backend_error_type is not None:
            fields.append(f"backend_error={self.backend_error_type}")
        if self.stage_names:
            fields.append(f"stages={','.join(self.stage_names)}")
        if self.run_id is not None:
            fields.append(f"run_id={self.run_id}")
        if self.max_attempts is not None:
            fields.append(f"max_attempts={self.max_attempts}")
        return self.message if not fields else f"{self.message} ({', '.join(fields)})"


class FailureAction(str, Enum):
    """Executor action selected for one failed task attempt."""

    RETRY = "retry"
    SKIP = "skip"
    TERMINATE = "terminate"


class FailureCategory(str, Enum):
    """Portable failure categories understood by every Executor."""

    CONFIGURATION = "configuration"
    CONTRACT = "contract"
    DATASET_INVARIANT = "dataset_invariant"
    EPISODE_DATA = "episode_data"
    TRANSIENT_IO = "transient_io"
    WORKER = "worker"
    UNKNOWN = "unknown"


def normalize_failed_episode_ratio(value: object) -> float | None:
    """Use one numeric representation for execution and checkpoint identities."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("max_failed_episode_ratio must be a finite number between 0 and 1")
    return 0.0 if value == 0 else float(value)


@dataclass(frozen=True, slots=True)
class FailurePolicy:
    """Retry/skip/terminate defaults shared by all execution backends.

    ``max_attempts`` includes the initial attempt. Retry is permitted only for
    retryable categories and stages that declare both idempotence and retry
    support. Skip remains opt-in and is never used for source discovery or
    Writer prepare/finalize boundaries.
    """

    max_attempts: int = 3
    initial_backoff_seconds: float = 1.0
    backoff_multiplier: float = 2.0
    max_backoff_seconds: float = 30.0
    jitter_ratio: float = 0.2
    allow_skip: bool = False
    exhausted_action: FailureAction = FailureAction.TERMINATE
    max_failed_episode_ratio: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.max_attempts, int) or isinstance(self.max_attempts, bool):
            raise TypeError("max_attempts must be an integer")
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer")
        _require_finite_non_negative(self.initial_backoff_seconds, "initial_backoff_seconds")
        _require_finite_number(self.backoff_multiplier, "backoff_multiplier")
        if self.backoff_multiplier < 1:
            raise ValueError(
                "backoff_multiplier must be a finite number greater than or equal to 1"
            )
        _require_finite_non_negative(self.max_backoff_seconds, "max_backoff_seconds")
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError("max_backoff_seconds must not be less than initial_backoff_seconds")
        _require_finite_number(self.jitter_ratio, "jitter_ratio")
        if not 0 <= self.jitter_ratio <= 1:
            raise ValueError("jitter_ratio must be between 0 and 1")
        if not isinstance(self.allow_skip, bool):
            raise TypeError("allow_skip must be a boolean")
        if not isinstance(self.exhausted_action, FailureAction):
            raise TypeError("exhausted_action must be a FailureAction")
        if self.exhausted_action is FailureAction.RETRY:
            raise ValueError("exhausted_action cannot be retry")
        if self.exhausted_action is FailureAction.SKIP and not self.allow_skip:
            raise ValueError("exhausted_action=skip requires allow_skip=true")
        object.__setattr__(
            self,
            "max_failed_episode_ratio",
            normalize_failed_episode_ratio(self.max_failed_episode_ratio),
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> FailurePolicy:
        """Parse an optional JSON-compatible policy mapping."""

        if raw is None:
            return cls()
        allowed = {
            "max_attempts",
            "initial_backoff_seconds",
            "backoff_multiplier",
            "max_backoff_seconds",
            "jitter_ratio",
            "allow_skip",
            "exhausted_action",
            "max_failed_episode_ratio",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ConfigurationError(
                f"failure_policy contains unknown fields: {', '.join(unknown)}"
            )
        values = dict(raw)
        action = values.get("exhausted_action")
        if action is not None:
            try:
                values["exhausted_action"] = FailureAction(action)
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    "failure_policy.exhausted_action must be 'skip' or 'terminate'"
                ) from error
        try:
            return cls(**values)
        except (TypeError, ValueError) as error:
            raise ConfigurationError(f"invalid failure_policy: {error}") from error

    def to_dict(self) -> dict[str, bool | float | int | str]:
        """Return effective defaults as stable JSON-compatible data."""

        result: dict[str, bool | float | int | str] = {
            "allow_skip": self.allow_skip,
            "backoff_multiplier": self.backoff_multiplier,
            "exhausted_action": self.exhausted_action.value,
            "initial_backoff_seconds": self.initial_backoff_seconds,
            "jitter_ratio": self.jitter_ratio,
            "max_attempts": self.max_attempts,
            "max_backoff_seconds": self.max_backoff_seconds,
        }
        if self.max_failed_episode_ratio is not None:
            result["max_failed_episode_ratio"] = self.max_failed_episode_ratio
        return result

    def action_for(
        self,
        *,
        category: FailureCategory,
        attempt: int,
        idempotent: bool,
        allows_retry: bool,
        allows_skip: bool = False,
    ) -> FailureAction:
        """Select the action after a one-based failed attempt."""

        if not isinstance(category, FailureCategory):
            raise TypeError("category must be a FailureCategory")
        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt <= 0:
            raise ValueError("attempt must be a positive integer")
        for field_name, value in (
            ("idempotent", idempotent),
            ("allows_retry", allows_retry),
            ("allows_skip", allows_skip),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{field_name} must be a boolean")
        fatal = {
            FailureCategory.CONFIGURATION,
            FailureCategory.CONTRACT,
            FailureCategory.DATASET_INVARIANT,
            FailureCategory.UNKNOWN,
        }
        retryable = {FailureCategory.TRANSIENT_IO, FailureCategory.WORKER}
        skippable = {
            FailureCategory.EPISODE_DATA,
            FailureCategory.TRANSIENT_IO,
            FailureCategory.WORKER,
        }
        if category in fatal:
            return FailureAction.TERMINATE
        if category in retryable and idempotent and allows_retry and attempt < self.max_attempts:
            return FailureAction.RETRY
        if (
            category in skippable
            and self.allow_skip
            and allows_skip
            and self.exhausted_action is FailureAction.SKIP
        ):
            return FailureAction.SKIP
        return FailureAction.TERMINATE

    def backoff_seconds(self, *, attempt: int, jitter_sample: float = 0.5) -> float:
        """Return delay before the next attempt using bounded symmetric jitter.

        ``attempt`` is the one-based attempt that just failed. Supplying the
        sample makes tests deterministic; Executors pass their random sample.
        """

        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt <= 0:
            raise ValueError("attempt must be a positive integer")
        _require_finite_number(jitter_sample, "jitter_sample")
        if not 0 <= jitter_sample <= 1:
            raise ValueError("jitter_sample must be between 0 and 1")
        base = self._bounded_backoff_base(attempt)
        jitter_factor = 1 + self.jitter_ratio * (2 * jitter_sample - 1)
        return min(base * jitter_factor, self.max_backoff_seconds)

    def _bounded_backoff_base(self, attempt: int) -> float:
        if self.initial_backoff_seconds == 0 or self.backoff_multiplier == 1:
            return min(self.initial_backoff_seconds, self.max_backoff_seconds)

        exponent = attempt - 1
        cap_exponent = math.ceil(
            (math.log(self.max_backoff_seconds) - math.log(self.initial_backoff_seconds))
            / math.log(self.backoff_multiplier)
        )
        if exponent >= cap_exponent:
            return self.max_backoff_seconds
        try:
            base = self.initial_backoff_seconds * self.backoff_multiplier**exponent
        except OverflowError:
            return self.max_backoff_seconds
        return min(base, self.max_backoff_seconds)


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Correlation fields attached to a stage execution failure."""

    stage_name: str
    task_id: str | None = None
    episode_uid: str | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.stage_name, "stage_name")
        for field_name, value in (
            ("task_id", self.task_id),
            ("episode_uid", self.episode_uid),
            ("run_id", self.run_id),
        ):
            if value is not None:
                _require_non_empty_string(value, field_name)

    def to_dict(self) -> dict[str, str | None]:
        return {
            "episode_uid": self.episode_uid,
            "run_id": self.run_id,
            "stage_name": self.stage_name,
            "task_id": self.task_id,
        }


class ExecutionError(CuratorError):
    """An execution failure with enough context for retry or diagnosis."""

    def __init__(
        self,
        message: str,
        *,
        context: ExecutionContext,
        category: FailureCategory = FailureCategory.UNKNOWN,
    ) -> None:
        _require_non_empty_string(message, "message")
        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext")
        if not isinstance(category, FailureCategory):
            raise TypeError("category must be a FailureCategory")
        self.message = message
        self.context = context
        self.category = category
        super().__init__(self._format_message())

    def __reduce__(
        self,
    ) -> tuple[object, tuple[object, ...]]:
        """Rebuild keyword-only state when exceptions cross process boundaries."""

        return _rebuild_execution_error, (self.message, self.context, self.category)

    def _format_message(self) -> str:
        fields = [f"stage={self.context.stage_name}"]
        if self.context.task_id is not None:
            fields.append(f"task_id={self.context.task_id}")
        if self.context.episode_uid is not None:
            fields.append(f"episode_uid={self.context.episode_uid}")
        if self.context.run_id is not None:
            fields.append(f"run_id={self.context.run_id}")
        return f"{self.message} ({', '.join(fields)})"


class EpisodeExecutionError(ExecutionError):
    """An exhausted temporary execution failure attributable to one Episode."""

    def __init__(
        self,
        message: str,
        *,
        context: ExecutionContext,
        category: FailureCategory = FailureCategory.TRANSIENT_IO,
    ) -> None:
        if context.episode_uid is None:
            raise ValueError("EpisodeExecutionError requires episode_uid")
        if category is not FailureCategory.TRANSIENT_IO:
            raise ValueError("EpisodeExecutionError requires a transient_io category")
        super().__init__(message, context=context, category=category)

    def __reduce__(self) -> tuple[object, tuple[str, ExecutionContext, FailureCategory]]:
        return _rebuild_episode_execution_error, (self.message, self.context, self.category)


class TaskStageFailureBudgetError(ExecutionError):
    """A complete original Task exceeded one logical Stage's Episode budget."""

    def __init__(
        self,
        *,
        context: ExecutionContext,
        eligible_count: int,
        failed_episode_uids: tuple[str, ...],
        threshold: float,
    ) -> None:
        self.eligible_count = eligible_count
        self.failed_episode_uids = failed_episode_uids
        self.failed_count = len(failed_episode_uids)
        self.threshold = threshold
        super().__init__(
            json.dumps(
                {
                    "reason": "task_stage_failure_budget_exceeded",
                    "stage": context.stage_name,
                    "eligible": eligible_count,
                    "failed": self.failed_count,
                    "threshold": threshold,
                    "failed_episode_uids": failed_episode_uids,
                },
                sort_keys=True,
            ),
            context=context,
            category=FailureCategory.EPISODE_DATA,
        )

    def __reduce__(self) -> tuple[object, tuple[ExecutionContext, int, tuple[str, ...], float]]:
        return _rebuild_task_stage_failure_budget_error, (
            self.context,
            self.eligible_count,
            self.failed_episode_uids,
            self.threshold,
        )


def _rebuild_episode_execution_error(
    message: str, context: ExecutionContext, category: FailureCategory
) -> EpisodeExecutionError:
    return EpisodeExecutionError(message, context=context, category=category)


def _rebuild_task_stage_failure_budget_error(
    context: ExecutionContext,
    eligible_count: int,
    failed_episode_uids: tuple[str, ...],
    threshold: float,
) -> TaskStageFailureBudgetError:
    return TaskStageFailureBudgetError(
        context=context,
        eligible_count=eligible_count,
        failed_episode_uids=failed_episode_uids,
        threshold=threshold,
    )


def classify_failure(error: BaseException) -> FailureCategory:
    """Classify portable framework and transient I/O exceptions."""

    if isinstance(error, ExecutionError):
        return error.category
    if isinstance(error, ConfigurationError):
        return FailureCategory.CONFIGURATION
    if isinstance(error, ContractError):
        return FailureCategory.CONTRACT
    if isinstance(error, DataInvariantError):
        return FailureCategory.DATASET_INVARIANT
    if isinstance(error, EpisodeDataError):
        return FailureCategory.EPISODE_DATA
    if isinstance(error, (TransientIOError, ConnectionError, TimeoutError)):
        return FailureCategory.TRANSIENT_IO
    if isinstance(error, WorkerExecutionError):
        return FailureCategory.WORKER
    return FailureCategory.UNKNOWN


def _rebuild_execution_error(
    message: str,
    context: ExecutionContext,
    category: FailureCategory,
) -> ExecutionError:
    return ExecutionError(message, context=context, category=category)


def _require_finite_number(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    try:
        is_finite = math.isfinite(value)
    except OverflowError:
        is_finite = False
    if not is_finite:
        raise ValueError(f"{field_name} must be finite")


def _require_finite_non_negative(value: float, field_name: str) -> None:
    _require_finite_number(value, field_name)
    if value < 0:
        raise ValueError(f"{field_name} must be a finite non-negative number")


def _require_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")
