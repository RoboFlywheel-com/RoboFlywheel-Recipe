"""Backend-neutral Stage adaptation and failure conversion."""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from recipe.common.checkpoint.records import CompletionCommit
from recipe.common.core.errors import (
    ContractError,
    DatasetPublicationHardError,
    ExecutionContext,
    ExecutionError,
    FailureAction,
    FailurePolicy,
    classify_failure,
)
from recipe.common.core.models import DatasetManifest
from recipe.common.core.operator import Operator
from recipe.common.core.stage import PipelineStart, Stage, StageRole
from recipe.common.core.tasks import EpisodeTask, FailedTask, SkippedTask
from recipe.common.observability import (
    CorrelationContext,
    bind_log_context,
    current_correlation_context,
)
from recipe.common.observability.metrics import StageMetricBatch
from recipe.executor.oom import OomExecutionError, is_out_of_memory_error

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StageBatchResult:
    """One adapter call's outputs and failures before backend encoding."""

    outputs: tuple[object, ...]
    failures: tuple[FailedTask, ...]
    skipped: tuple[SkippedTask, ...]
    metrics: StageMetricBatch | None = None


@dataclass(slots=True)
class _BatchMetricState:
    input_count: int = 0
    output_count: int = 0
    processed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    attempt_count: int = 0
    retry_count: int = 0
    retry_backoff_seconds: float = 0.0
    service_duration_ns: int = 0
    service_duration_count: int = 0
    service_durations_ns: list[int] = field(default_factory=list)
    attempt_outcomes: list[str] = field(default_factory=list)
    complete: bool = True
    missing_reasons: set[str] = field(default_factory=set)
    outcome_counts: dict[str, int] = field(default_factory=dict)
    attempt_outcome_counts: dict[str, int] = field(default_factory=dict)
    failure_category_counts: dict[str, int] = field(default_factory=dict)
    retry_category_counts: dict[str, int] = field(default_factory=dict)

    def add_count(self, field_name: str, value: int | None, *, reason: str) -> None:
        if value is None:
            self.complete = False
            self.missing_reasons.add(reason)
            return
        setattr(self, field_name, getattr(self, field_name) + value)

    @staticmethod
    def increment(counts: dict[str, int], key: str, value: int = 1) -> None:
        counts[key] = counts.get(key, 0) + value


class StageAdapter:
    """Apply one Stage with backend-independent retry and sentinel semantics."""

    def __init__(
        self,
        stage: Stage[Any, Any],
        *,
        failure_policy: FailurePolicy | None = None,
        run_id: str | None = None,
        completion_reporter: Callable[[tuple[CompletionCommit, ...]], Mapping[str, str] | None]
        | None = None,
        sleep: Callable[[float], None] = time.sleep,
        random_sample: Callable[[], float] = random.random,
        physical_group_name: str | None = None,
        segment_name: str | None = None,
        flow_generation: int | None = None,
        metrics_recorder: Callable[[StageMetricBatch], None] | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        stage_process: Callable[[Stage[Any, Any], object], object] | None = None,
    ) -> None:
        self.stage = stage
        self.failure_policy = failure_policy or FailurePolicy()
        self.run_id = run_id
        self._completion_reporter = completion_reporter
        self._sleep = sleep
        self._random_sample = random_sample
        self.physical_group_name = physical_group_name or stage.name
        self.segment_name = segment_name
        self.flow_generation = flow_generation
        self._metrics_recorder = metrics_recorder
        self._monotonic_ns = monotonic_ns
        self._utc_now = utc_now
        self._stage_process = stage_process

    def process_batch(self, tasks: Iterable[object]) -> StageBatchResult:
        started_at = self._metric_utc_now()
        started_ns = self._metric_monotonic_ns()
        metrics = _BatchMetricState()
        outputs: list[object] = []
        failures: list[FailedTask] = []
        skipped: list[SkippedTask] = []
        for task in tasks:
            if isinstance(task, FailedTask):
                failures.append(task)
                continue
            if isinstance(task, SkippedTask):
                skipped.append(task)
                continue
            metrics.add_count(
                "input_count",
                _episode_count(task),
                reason="input_episode_identity_unavailable",
            )
            task_id = _task_id(task)
            with self._log_scope(task_id=task_id):
                result = self._process_task(task, metrics)
                result, checkpoint_failure = self._report_completion(task, result)
            if checkpoint_failure is not None:
                failures.append(checkpoint_failure)
                failed_count = _episode_count(checkpoint_failure)
                metrics.add_count(
                    "failed_count",
                    failed_count,
                    reason="checkpoint_failure_episode_identity_unavailable",
                )
                metrics.add_count(
                    "processed_count",
                    failed_count,
                    reason="checkpoint_failure_episode_identity_unavailable",
                )
                _BatchMetricState.increment(
                    metrics.outcome_counts,
                    "failed",
                    0 if failed_count is None else failed_count,
                )
                continue
            result_items = result if isinstance(result, tuple) else (result,)
            terminal_count = _episode_count(task)
            metrics.add_count(
                "processed_count",
                terminal_count,
                reason="processed_episode_identity_unavailable",
            )
            for item in result_items:
                if isinstance(item, FailedTask):
                    failures.append(item)
                    item_count = _episode_count(item)
                    metrics.add_count(
                        "failed_count",
                        item_count,
                        reason="failed_episode_identity_unavailable",
                    )
                    _BatchMetricState.increment(
                        metrics.outcome_counts,
                        "failed",
                        0 if item_count is None else item_count,
                    )
                elif isinstance(item, SkippedTask):
                    skipped.append(item)
                    item_count = _episode_count(item)
                    metrics.add_count(
                        "skipped_count",
                        item_count,
                        reason="skipped_episode_identity_unavailable",
                    )
                    _BatchMetricState.increment(
                        metrics.outcome_counts,
                        "skipped",
                        0 if item_count is None else item_count,
                    )
                else:
                    outputs.append(item)
                    item_count = _episode_count(item)
                    metrics.add_count(
                        "output_count",
                        item_count,
                        reason="output_episode_identity_unavailable",
                    )
                    if isinstance(self.stage, Operator) and isinstance(item, EpisodeTask):
                        for episode in item.episodes:
                            record = next(
                                (
                                    r
                                    for r in reversed(episode.governance)
                                    if r.stage_name == self.stage.name
                                ),
                                None,
                            )
                            outcome = "success"
                            if record is not None and record.outcome.value == "skipped":
                                metrics.add_count("skipped_count", 1, reason="conditional_skip")
                                outcome = "skipped"
                                if record.message is not None and record.message.startswith("{"):
                                    reason = _conditional_skip_reason(record.message)
                                    if reason in {
                                        "condition_not_met",
                                        "upstream_skipped",
                                        "remaining_skipped",
                                    }:
                                        outcome = reason
                            elif record is not None and record.outcome.value == "failed":
                                metrics.add_count("failed_count", 1, reason="episode_failed")
                                outcome = "failed"
                            elif record is not None and record.outcome.value == "filtered":
                                outcome = "filtered"
                            _BatchMetricState.increment(metrics.outcome_counts, outcome, 1)
                    else:
                        _BatchMetricState.increment(
                            metrics.outcome_counts,
                            "success",
                            0 if item_count is None else item_count,
                        )
        finished_ns = self._metric_monotonic_ns()
        finished_at = self._metric_utc_now()
        batch_metrics = None
        try:
            if None not in (started_at, finished_at, started_ns, finished_ns):
                assert isinstance(started_at, str)
                assert isinstance(finished_at, str)
                assert isinstance(started_ns, int)
                assert isinstance(finished_ns, int)
                batch_metrics = StageMetricBatch(
                    run_id=self.run_id,
                    logical_stage_name=self.stage.name,
                    physical_group_name=self.physical_group_name,
                    segment_name=self.segment_name,
                    flow_generation=self.flow_generation,
                    started_at=started_at,
                    finished_at=finished_at,
                    input_count=metrics.input_count if metrics.complete else None,
                    output_count=metrics.output_count if metrics.complete else None,
                    processed_count=metrics.processed_count if metrics.complete else None,
                    failed_count=metrics.failed_count if metrics.complete else None,
                    skipped_count=metrics.skipped_count if metrics.complete else None,
                    batch_count=1,
                    attempt_count=metrics.attempt_count,
                    retry_count=metrics.retry_count,
                    retry_backoff_seconds=metrics.retry_backoff_seconds,
                    attempt_service_duration_count=metrics.service_duration_count,
                    attempt_service_duration_seconds=(metrics.service_duration_ns / 1_000_000_000),
                    attempt_service_durations_seconds=tuple(
                        (outcome, duration_ns / 1_000_000_000)
                        for outcome, duration_ns in zip(
                            metrics.attempt_outcomes,
                            metrics.service_durations_ns,
                            strict=True,
                        )
                    ),
                    batch_elapsed_seconds=(max(0, finished_ns - started_ns) / 1_000_000_000),
                    outcome_counts=tuple(sorted(metrics.outcome_counts.items())),
                    attempt_outcome_counts=tuple(sorted(metrics.attempt_outcome_counts.items())),
                    failure_category_counts=tuple(sorted(metrics.failure_category_counts.items())),
                    retry_category_counts=tuple(sorted(metrics.retry_category_counts.items())),
                    complete=metrics.complete,
                    missing_reasons=tuple(sorted(metrics.missing_reasons)),
                )
        except Exception:
            _LOGGER.warning(
                "Stage metric batch construction failed run_id=%s stage=%s",
                self.run_id,
                self.stage.name,
                extra={
                    "event": "observability.stage_metrics.degraded",
                    "component": "stage_adapter",
                    "logical_stage_name": self.stage.name,
                    "physical_group_name": self.physical_group_name,
                    "operation": "batch_construction",
                },
                exc_info=True,
            )
        if self._metrics_recorder is not None and batch_metrics is not None:
            try:
                self._metrics_recorder(batch_metrics)
            except Exception:
                _LOGGER.warning(
                    "Stage metrics recorder failed run_id=%s stage=%s",
                    self.run_id,
                    self.stage.name,
                    extra={
                        "event": "observability.stage_metrics.degraded",
                        "component": "stage_adapter",
                        "logical_stage_name": self.stage.name,
                        "physical_group_name": self.physical_group_name,
                        "operation": "batch_record",
                    },
                    exc_info=True,
                )
        return StageBatchResult(tuple(outputs), tuple(failures), tuple(skipped), batch_metrics)

    def _report_completion(
        self,
        input_task: object,
        result: object | tuple[object, ...],
    ) -> tuple[object | tuple[object, ...], FailedTask | None]:
        if self._completion_reporter is None:
            return result, None
        try:
            records = _completion_records(result)
            if records:
                credentials = self._completion_reporter(records)
                if credentials:
                    result = _attach_completion_credentials(result, credentials)
        except Exception as error:
            return result, self._checkpoint_failure(input_task, error)
        return result, None

    def _checkpoint_failure(self, input_task: object, error: Exception) -> FailedTask:
        _LOGGER.error(
            "failed to persist checkpoint completion record for stage=%s run_id=%s task_id=%s",
            self.stage.name,
            self.run_id,
            _task_id(input_task),
            exc_info=True,
        )
        return FailedTask(
            task_id=_task_id(input_task),
            stage_name=self.stage.name,
            episode_uids=_episode_uids(input_task),
            category=classify_failure(error),
            action=FailureAction.TERMINATE,
            error_type=type(error).__name__,
            message=str(error),
            attempts=1,
            run_id=self.run_id,
        )

    def _process_task(
        self,
        task: object,
        metrics: _BatchMetricState,
    ) -> object | tuple[object, ...]:
        task_id = _task_id(task)
        episode_uids = _episode_uids(task)
        properties = getattr(self.stage, "properties", None)
        idempotent = _boolean_property(properties, "idempotent")
        allows_retry = _boolean_property(properties, "allows_retry")
        allows_skip = _boolean_property(properties, "allows_task_skip")
        requires_clean_attempt = (
            self.failure_policy.max_attempts > 1 and idempotent and allows_retry
        )

        for attempt in range(1, self.failure_policy.max_attempts + 1):
            with self._log_scope(task_id=task_id, attempt=attempt):
                try:
                    attempt_task = (
                        _copy_retry_input(task, stage_name=self.stage.name, task_id=task_id)
                        if requires_clean_attempt
                        else task
                    )
                    started_ns = self._metric_monotonic_ns()
                    try:
                        budget_scope = (
                            self.stage.episode_failure_budget(
                                self.failure_policy.max_failed_episode_ratio
                            )
                            if isinstance(self.stage, Operator)
                            else nullcontext()
                        )
                        with budget_scope:
                            result_value = self.stage.process_task(
                                attempt_task, process=self._stage_process
                            )
                        media_publisher = getattr(self.stage, "_dataset_media_publisher", None)
                        if media_publisher is not None:
                            result_items = (
                                result_value if isinstance(result_value, tuple) else (result_value,)
                            )
                            for result_item in result_items:
                                if not isinstance(result_item, EpisodeTask):
                                    raise ContractError(
                                        "Dataset output Stage must emit EpisodeTask values"
                                    )
                                media_publisher.publish_stage_media(
                                    result_item, stage_name=self.stage.name
                                )
                    except Exception:
                        self._record_service_duration(metrics, started_ns)
                        raise
                    self._record_service_duration(metrics, started_ns)
                    metrics.attempt_count += 1
                    _record_service_outcome(metrics, "success")
                    _BatchMetricState.increment(metrics.attempt_outcome_counts, "success")
                    return result_value
                except Exception as error:
                    metrics.attempt_count += 1
                    result = self._handle_attempt_failure(
                        error,
                        task_id=task_id,
                        episode_uids=episode_uids,
                        attempt=attempt,
                        idempotent=idempotent,
                        allows_retry=allows_retry,
                        allows_skip=allows_skip,
                        metrics=metrics,
                    )
            if result is None:
                continue
            return result
        raise AssertionError("failure-policy loop ended without a result")

    def _handle_attempt_failure(
        self,
        error: Exception,
        *,
        task_id: str,
        episode_uids: tuple[str, ...],
        attempt: int,
        idempotent: bool,
        allows_retry: bool,
        allows_skip: bool,
        metrics: _BatchMetricState,
    ) -> object | None:
        if isinstance(error, DatasetPublicationHardError):
            raise error
        if is_out_of_memory_error(error):
            # OOM recovery changes the physical flow and therefore belongs
            # to the Driver-side generation controller, never this Worker.
            raise OomExecutionError(
                str(error),
                stage_name=self.stage.name,
                episode_uids=episode_uids or (task_id,),
            ) from error
        category = error.category if isinstance(error, ExecutionError) else classify_failure(error)
        action = self.failure_policy.action_for(
            category=category,
            attempt=attempt,
            idempotent=idempotent,
            allows_retry=allows_retry,
            allows_skip=allows_skip,
        )
        if action is FailureAction.RETRY:
            _record_service_outcome(metrics, "retry")
            _BatchMetricState.increment(metrics.attempt_outcome_counts, "retry")
            _BatchMetricState.increment(metrics.failure_category_counts, category.value)
            _BatchMetricState.increment(metrics.retry_category_counts, category.value)
            metrics.retry_count += 1
            delay = self.failure_policy.backoff_seconds(
                attempt=attempt,
                jitter_sample=self._random_sample(),
            )
            started_ns = self._metric_monotonic_ns()
            self._sleep(delay)
            finished_ns = self._metric_monotonic_ns()
            if started_ns is None or finished_ns is None:
                metrics.complete = False
                metrics.missing_reasons.add("retry_backoff_timing_unavailable")
            else:
                metrics.retry_backoff_seconds += max(0, finished_ns - started_ns) / 1_000_000_000
            return None
        _BatchMetricState.increment(
            metrics.attempt_outcome_counts,
            "skipped" if action is FailureAction.SKIP else "failed",
        )
        _record_service_outcome(metrics, "skipped" if action is FailureAction.SKIP else "failed")
        _BatchMetricState.increment(metrics.failure_category_counts, category.value)
        if self.stage.role is StageRole.SOURCE:
            raise ExecutionError(
                str(error),
                context=ExecutionContext(
                    stage_name=self.stage.name,
                    task_id=task_id,
                    run_id=self.run_id,
                ),
                category=category,
            ) from error
        if action is FailureAction.SKIP:
            return SkippedTask(
                task_id=task_id,
                stage_name=self.stage.name,
                episode_uids=episode_uids,
                reason=str(error),
                run_id=self.run_id,
            )
        return FailedTask(
            task_id=task_id,
            stage_name=self.stage.name,
            episode_uids=episode_uids,
            category=category,
            action=action,
            error_type=type(error).__name__,
            message=str(error),
            attempts=attempt,
            run_id=self.run_id,
        )

    def _log_scope(
        self,
        *,
        task_id: str,
        attempt: int | None = None,
    ) -> AbstractContextManager[None]:
        parent = current_correlation_context()
        run_id = (
            self.run_id if self.run_id is not None else (None if parent is None else parent.run_id)
        )
        if run_id is None:
            return nullcontext()
        return bind_log_context(
            CorrelationContext(
                run_id=run_id,
                stage_name=self.stage.name,
                segment_name=None if parent is None else parent.segment_name,
                task_id=task_id,
                attempt=attempt,
                flow_generation=None if parent is None else parent.flow_generation,
                node_id=None if parent is None else parent.node_id,
                worker_id=None if parent is None else parent.worker_id,
                actor_id=None if parent is None else parent.actor_id,
            )
        )

    def _metric_monotonic_ns(self) -> int | None:
        try:
            return self._monotonic_ns()
        except Exception:
            return None

    def _metric_utc_now(self) -> str | None:
        try:
            return self._utc_now().isoformat()
        except Exception:
            return None

    def _record_service_duration(
        self,
        metrics: _BatchMetricState,
        started_ns: int | None,
    ) -> None:
        finished_ns = self._metric_monotonic_ns()
        if started_ns is None or finished_ns is None:
            metrics.complete = False
            metrics.missing_reasons.add("attempt_service_timing_unavailable")
            return
        duration_ns = max(0, finished_ns - started_ns)
        metrics.service_duration_ns += duration_ns
        metrics.service_duration_count += 1
        metrics.service_durations_ns.append(duration_ns)


def _completion_records(
    result: object | tuple[object, ...],
) -> tuple[CompletionCommit, ...]:
    records: list[CompletionCommit] = []
    outputs = result if isinstance(result, tuple) else (result,)
    for output in outputs:
        factory = getattr(output, "checkpoint_completion_records", None)
        if not callable(factory):
            continue
        produced = factory()
        if not isinstance(produced, tuple) or any(
            not isinstance(record, CompletionCommit) for record in produced
        ):
            raise ContractError(
                "checkpoint_completion_records() must return tuple[CompletionCommit, ...]"
            )
        records.extend(produced)
    return tuple(records)


def _attach_completion_credentials(
    result: object | tuple[object, ...],
    credentials: Mapping[str, str],
) -> object | tuple[object, ...]:
    outputs = result if isinstance(result, tuple) else (result,)
    attached: list[object] = []
    for output in outputs:
        method = getattr(output, "with_completion_credentials", None)
        if not callable(method):
            attached.append(output)
            continue
        uids = _episode_uids(output)
        subset = {uid: credentials[uid] for uid in uids if uid in credentials}
        attached.append(method(subset))
    return tuple(attached) if isinstance(result, tuple) else attached[0]


def _task_id(task: object) -> str:
    for attribute in ("task_id", "dataset_id", "episode_uid"):
        value = getattr(task, attribute, None)
        if isinstance(value, str) and value:
            return value
    return "root"


def _episode_uids(task: object) -> tuple[str, ...]:
    explicit = getattr(task, "episode_uids", None)
    if explicit is not None:
        return tuple(dict.fromkeys(uid for uid in explicit if isinstance(uid, str) and uid))
    episodes = getattr(task, "episodes", None)
    if episodes is not None:
        return tuple(str(episode.episode_uid) for episode in episodes)
    refs = getattr(task, "episode_refs", None)
    if refs is not None:
        return tuple(str(ref.episode_uid) for ref in refs)
    episode_uid = getattr(task, "episode_uid", None)
    return (episode_uid,) if isinstance(episode_uid, str) and episode_uid else ()


def _episode_count(task: object) -> int | None:
    """Return an authoritative Episode count, zero for proven control, else unavailable."""

    if isinstance(task, (PipelineStart, DatasetManifest)):
        return 0
    explicit = getattr(task, "episode_uids", None)
    if explicit is not None:
        try:
            identities = tuple(
                dict.fromkeys(uid for uid in explicit if isinstance(uid, str) and uid)
            )
            return len(identities)
        except TypeError:
            return None
    for attribute in ("episodes", "episode_refs"):
        values = getattr(task, attribute, None)
        if values is not None:
            try:
                identities = tuple(
                    uid
                    for item in values
                    if isinstance((uid := getattr(item, "episode_uid", None)), str) and uid
                )
            except TypeError:
                return None
            return len(tuple(dict.fromkeys(identities))) if len(identities) else 0
    episode_uid = getattr(task, "episode_uid", None)
    if isinstance(episode_uid, str) and episode_uid:
        return 1
    return None


def _record_service_outcome(metrics: _BatchMetricState, outcome: str) -> None:
    if len(metrics.attempt_outcomes) < len(metrics.service_durations_ns):
        metrics.attempt_outcomes.append(outcome)


def _boolean_property(value: object, name: str) -> bool:
    candidate = getattr(value, name, False)
    return candidate if isinstance(candidate, bool) else False


def _conditional_skip_reason(message: str) -> str | None:
    """Read optional diagnostic facts without letting custom prose fail a Task."""
    try:
        document = json.loads(message)
    except ValueError:
        return None
    if not isinstance(document, dict) or document.get("version") != 1:
        return None
    reason = document.get("reason_code")
    return reason if isinstance(reason, str) else None


def _copy_retry_input(task: object, *, stage_name: str, task_id: str) -> object:
    """Create an isolated attempt input so a failed attempt cannot poison retry."""

    try:
        return copy.deepcopy(task)
    except Exception as error:
        raise ContractError(
            f"stage {stage_name!r} allows automatic retry, but task {task_id!r} "
            "cannot be copied into an isolated attempt"
        ) from error
