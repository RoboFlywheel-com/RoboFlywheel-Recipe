"""Best-effort Driver-owned aggregation for ``status.json`` and ``errors.jsonl``."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import traceback
import uuid
from collections import OrderedDict
from collections.abc import Callable
from contextvars import copy_context
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Event, RLock, Thread
from time import monotonic
from typing import Protocol

from recipe.common.core.errors import FailureAction
from recipe.common.core.tasks import FailedTask, SkippedTask
from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.common.storage import write_error_records, write_status_snapshot
from recipe.common.observability.metrics import StageMetricAccumulator, StageMetricSnapshot
from recipe.common.observability.status.models import (
    MULTIPASS_STAGES,
    RUN_ERROR_SCHEMA_VERSION,
    RUN_STATUS_SCHEMA_VERSION,
    MultiPassStage,
    RunAttention,
    RunErrorRecord,
    RunErrorSummary,
    RunHealth,
    RunOutcome,
    RunPhase,
    RunPhaseTiming,
    RunProgress,
    RunStageTiming,
    RunStatusSnapshot,
    RunTimingSnapshot,
    RunTimingState,
)
from recipe.govern.pipeline.accounting import ResumeAccounting

_LOGGER = logging.getLogger(__name__)
_BEIJING_TIMEZONE = timezone(timedelta(hours=8))
_DEFAULT_MAX_ERROR_GROUPS = 100
_DEFAULT_MAX_EPISODE_SAMPLES = 10
_DEFAULT_MAX_ERROR_BYTES = 1_048_576
_DEFAULT_MESSAGE_CHARS = 2_000
_DEFAULT_TRACEBACK_CHARS = 8_000
_DEFAULT_REFRESH_INTERVAL_SECONDS = 15.0
_STATUS_LOG_INTERVAL_SECONDS = 60.0
_SPACE_PATTERN = re.compile(r"\s+")
_NUMBER_PATTERN = re.compile(r"\b\d{3,}\b")
_ERROR_ACTION_PRIORITY = {"retry": 0, "skip": 1, "terminate": 2}


class RunObserver(Protocol):
    """Runtime-facing observer contract; implementations must be best effort."""

    def start(self) -> None: ...

    def pause_persistence(self) -> None: ...

    def resume_persistence(self) -> None: ...

    def stage(self, phase: RunPhase, stage_name: str) -> None: ...

    def set_total(self, total_episodes: int, *, stage_name: str = "reader.enumeration") -> None: ...

    def start_multipass(self, total_episodes: int) -> None: ...

    def advance_multipass(
        self, stage: MultiPassStage, episode_count: int, *, restored: bool = False
    ) -> None: ...

    def record_progress(
        self,
        *,
        total_episodes: int,
        restored_episodes: int = 0,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None: ...

    def advance_progress(
        self,
        *,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
    ) -> None: ...

    def record_resume_accounting(
        self,
        accounting: ResumeAccounting,
        *,
        total_episodes: int,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None: ...

    def record_failed_task(self, failure: FailedTask, *, force: bool = False) -> None: ...

    def record_skipped_task(self, skipped: SkippedTask, *, force: bool = False) -> None: ...

    def record_stage_metrics(self, snapshot: StageMetricSnapshot) -> None: ...

    def record_exception(
        self,
        error: BaseException,
        *,
        stage_name: str | None = None,
        incomplete: bool = False,
    ) -> None: ...

    def succeed(
        self,
        *,
        total_episodes: int | None = None,
        cleanup_pending: bool = False,
        cleanup_reason: str | None = None,
    ) -> None: ...


class NullRunStatusObserver:
    """No-op fallback used when diagnostic setup itself is unavailable."""

    def start(self) -> None:
        return None

    def pause_persistence(self) -> None:
        return None

    def resume_persistence(self) -> None:
        return None

    def stage(self, phase: RunPhase, stage_name: str) -> None:
        del phase, stage_name

    def set_total(self, total_episodes: int, *, stage_name: str = "reader.enumeration") -> None:
        del total_episodes, stage_name

    def start_multipass(self, total_episodes: int) -> None:
        del total_episodes

    def advance_multipass(
        self, stage: MultiPassStage, episode_count: int, *, restored: bool = False
    ) -> None:
        del stage, episode_count, restored

    def record_progress(
        self,
        *,
        total_episodes: int,
        restored_episodes: int = 0,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None:
        del (
            total_episodes,
            restored_episodes,
            processed_episodes,
            failure_affected_episodes,
            task_skipped_episodes,
            stage_name,
            force,
        )

    def advance_progress(
        self,
        *,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
    ) -> None:
        del (
            processed_episodes,
            failure_affected_episodes,
            task_skipped_episodes,
            stage_name,
        )

    def record_resume_accounting(
        self,
        accounting: ResumeAccounting,
        *,
        total_episodes: int,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None:
        del accounting, total_episodes, stage_name, force

    def record_failed_task(self, failure: FailedTask, *, force: bool = False) -> None:
        del failure, force

    def record_skipped_task(self, skipped: SkippedTask, *, force: bool = False) -> None:
        del skipped, force

    def record_stage_metrics(self, snapshot: StageMetricSnapshot) -> None:
        del snapshot

    def record_exception(
        self,
        error: BaseException,
        *,
        stage_name: str | None = None,
        incomplete: bool = False,
    ) -> None:
        del error, stage_name, incomplete

    def succeed(
        self,
        *,
        total_episodes: int | None = None,
        cleanup_pending: bool = False,
        cleanup_reason: str | None = None,
    ) -> None:
        del total_episodes, cleanup_pending, cleanup_reason


class SafeRunObserver:
    """Keep observer defects outside the pipeline correctness boundary."""

    def __init__(self, delegate: RunObserver, *, run_id: str, status_path: object) -> None:
        self._delegate = delegate
        self._run_id = run_id
        self._status_path = status_path

    def start(self) -> None:
        self._invoke("start", self._delegate.start)

    def pause_persistence(self) -> None:
        self._invoke("pause_persistence", self._delegate.pause_persistence)

    def resume_persistence(self) -> None:
        self._invoke("resume_persistence", self._delegate.resume_persistence)

    def stage(self, phase: RunPhase, stage_name: str) -> None:
        self._invoke("stage", lambda: self._delegate.stage(phase, stage_name))

    def set_total(self, total_episodes: int, *, stage_name: str = "reader.enumeration") -> None:
        self._invoke(
            "set_total",
            lambda: self._delegate.set_total(total_episodes, stage_name=stage_name),
        )

    def start_multipass(self, total_episodes: int) -> None:
        self._invoke("start_multipass", lambda: self._delegate.start_multipass(total_episodes))

    def advance_multipass(
        self, stage: MultiPassStage, episode_count: int, *, restored: bool = False
    ) -> None:
        self._invoke(
            "advance_multipass",
            lambda: self._delegate.advance_multipass(stage, episode_count, restored=restored),
        )

    def record_progress(
        self,
        *,
        total_episodes: int,
        restored_episodes: int = 0,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None:
        self._invoke(
            "record_progress",
            lambda: self._delegate.record_progress(
                total_episodes=total_episodes,
                restored_episodes=restored_episodes,
                processed_episodes=processed_episodes,
                failure_affected_episodes=failure_affected_episodes,
                task_skipped_episodes=task_skipped_episodes,
                stage_name=stage_name,
                force=force,
            ),
        )

    def advance_progress(
        self,
        *,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
    ) -> None:
        self._invoke(
            "advance_progress",
            lambda: self._delegate.advance_progress(
                processed_episodes=processed_episodes,
                failure_affected_episodes=failure_affected_episodes,
                task_skipped_episodes=task_skipped_episodes,
                stage_name=stage_name,
            ),
        )

    def record_resume_accounting(
        self,
        accounting: ResumeAccounting,
        *,
        total_episodes: int,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None:
        self._invoke(
            "record_resume_accounting",
            lambda: self._delegate.record_resume_accounting(
                accounting,
                total_episodes=total_episodes,
                stage_name=stage_name,
                force=force,
            ),
        )

    def record_failed_task(self, failure: FailedTask, *, force: bool = False) -> None:
        self._invoke(
            "record_failed_task",
            lambda: self._delegate.record_failed_task(failure, force=force),
        )

    def record_skipped_task(self, skipped: SkippedTask, *, force: bool = False) -> None:
        self._invoke(
            "record_skipped_task",
            lambda: self._delegate.record_skipped_task(skipped, force=force),
        )

    def record_stage_metrics(self, snapshot: StageMetricSnapshot) -> None:
        self._invoke(
            "record_stage_metrics",
            lambda: self._delegate.record_stage_metrics(snapshot),
        )

    def record_exception(
        self,
        error: BaseException,
        *,
        stage_name: str | None = None,
        incomplete: bool = False,
    ) -> None:
        self._invoke(
            "record_exception",
            lambda: self._delegate.record_exception(
                error,
                stage_name=stage_name,
                incomplete=incomplete,
            ),
        )

    def succeed(
        self,
        *,
        total_episodes: int | None = None,
        cleanup_pending: bool = False,
        cleanup_reason: str | None = None,
    ) -> None:
        self._invoke(
            "succeed",
            lambda: self._delegate.succeed(
                total_episodes=total_episodes,
                cleanup_pending=cleanup_pending,
                cleanup_reason=cleanup_reason,
            ),
        )

    def _invoke(self, operation: str, callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception as error:
            _LOGGER.error(
                "run observability callback failed run_id=%s status_path=%s "
                "operation=%s error_type=%s",
                self._run_id,
                self._status_path,
                operation,
                type(error).__name__,
                exc_info=True,
            )


class RunStatusObserver:
    """Maintain bounded diagnostic state without participating in run correctness."""

    def __init__(
        self,
        run_id: str,
        paths: RunControlPaths,
        *,
        refresh_interval_seconds: float = _DEFAULT_REFRESH_INTERVAL_SECONDS,
        max_error_groups: int = _DEFAULT_MAX_ERROR_GROUPS,
        max_episode_samples: int = _DEFAULT_MAX_EPISODE_SAMPLES,
        max_error_bytes: int = _DEFAULT_MAX_ERROR_BYTES,
        clock: Callable[[], datetime] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
        attempt_id: str | None = None,
    ) -> None:
        if not run_id.strip():
            raise ValueError("run_id must not be empty")
        if (
            isinstance(refresh_interval_seconds, bool)
            or not isinstance(refresh_interval_seconds, (int, float))
            or not math.isfinite(refresh_interval_seconds)
            or refresh_interval_seconds < 0
        ):
            raise ValueError("refresh_interval_seconds must be a finite non-negative number")
        if max_error_groups <= 0 or max_episode_samples <= 0 or max_error_bytes <= 0:
            raise ValueError("error retention limits must be positive")
        if attempt_id is not None and not attempt_id.strip():
            raise ValueError("attempt_id must be non-empty or null")
        self.run_id = run_id
        self.paths = paths
        self.refresh_interval_seconds = float(refresh_interval_seconds)
        self.max_error_groups = max_error_groups
        self.max_episode_samples = max_episode_samples
        self.max_error_bytes = max_error_bytes
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._monotonic = monotonic_clock or monotonic
        now = self._timestamp()
        started_monotonic = self._monotonic()
        self._phase = RunPhase.PREPARING
        self._outcome = RunOutcome.RUNNING
        self._started_at = now
        self._updated_at = now
        self._last_progress_at = now
        self._completed_at: str | None = None
        self._attempt_id = attempt_id or uuid.uuid4().hex
        self._timing_started_monotonic = started_monotonic
        self._timing_finished_monotonic: float | None = None
        self._phase_started_at: dict[RunPhase, str] = {RunPhase.PREPARING: now}
        self._phase_finished_at: dict[RunPhase, str] = {}
        self._phase_started_monotonic: dict[RunPhase, float] = {
            RunPhase.PREPARING: started_monotonic
        }
        self._phase_elapsed_seconds: dict[RunPhase, float] = {}
        self._stage_metrics = StageMetricAccumulator()
        self._current_stage: str | None = "preparing"
        self._progress = RunProgress.enumerating()
        self._multipass_progress: dict[MultiPassStage, RunProgress] | None = None
        self._retry_events = 0
        self._skip_events = 0
        self._terminate_events = 0
        self._errors: OrderedDict[str, RunErrorRecord] = OrderedDict()
        self._samples_truncated = False
        self._observer_failed = False
        self._attention_reason: str | None = None
        self._last_write = float("-inf")
        self._last_status_log = float("-inf")
        # A fresh Runtime attempt owns both files. Rewriting an empty error snapshot avoids
        # pairing a new status.json with stale errors from an earlier attempt using the same ID.
        self._errors_dirty = True
        self._lock = RLock()
        self._heartbeat_stop = Event()
        self._persistence_paused = False
        self._heartbeat_thread: Thread | None = None

    @property
    def snapshot(self) -> RunStatusSnapshot:
        with self._lock:
            return self._build_snapshot()

    def start(self) -> None:
        with self._lock:
            self._persist(force=True)
            if self.refresh_interval_seconds > 0 and self._heartbeat_thread is None:
                self._heartbeat_thread = Thread(
                    target=copy_context().run,
                    args=(self._heartbeat_loop,),
                    name=f"recipe-status-{self.run_id}",
                    daemon=True,
                )
                self._heartbeat_thread.start()

    def pause_persistence(self) -> None:
        with self._lock:
            self._persistence_paused = True

    def resume_persistence(self) -> None:
        with self._lock:
            self._persistence_paused = False
            # Snapshot restore may have replaced the run directory with an older diagnostic
            # copy. Re-publish the observer's current bounded error state together with status.
            self._errors_dirty = True
            self._persist(force=True)

    def stage(self, phase: RunPhase, stage_name: str) -> None:
        with self._lock:
            if self._phase is RunPhase.TERMINAL:
                return
            changed = self._phase is not phase or self._current_stage != stage_name
            if self._phase is not phase:
                self._transition_phase(phase)
            self._phase = phase
            self._current_stage = stage_name
            if changed:
                self._last_progress_at = self._timestamp()
            self._persist(force=changed)

    def set_total(self, total_episodes: int, *, stage_name: str = "reader.enumeration") -> None:
        with self._lock:
            previous_total = self._progress.total_episodes
            self._progress = RunProgress.from_counts(total_episodes=total_episodes)
            self._current_stage = stage_name
            if previous_total != total_episodes:
                self._last_progress_at = self._timestamp()
            self._persist(force=True)

    def start_multipass(self, total_episodes: int) -> None:
        """Initialize all phase denominators from the same frozen Run plan."""
        with self._lock:
            if self._phase is RunPhase.TERMINAL or self._multipass_progress is not None:
                return
            self._progress = RunProgress.from_counts(total_episodes=total_episodes)
            self._multipass_progress = dict.fromkeys(MULTIPASS_STAGES, self._progress)
            self._last_progress_at = self._timestamp()
            self._persist(force=True)

    def advance_multipass(
        self, stage: MultiPassStage, episode_count: int, *, restored: bool = False
    ) -> None:
        """Account once at a phase boundary; only Pass 2 advances Run completion."""
        with self._lock:
            if self._phase is RunPhase.TERMINAL or self._multipass_progress is None:
                return
            if type(episode_count) is not int or episode_count < 0:
                raise ValueError("episode_count must be a non-negative integer")
            if not episode_count:
                return
            prior = self._multipass_progress[stage]
            assert prior.total_episodes is not None
            progress = RunProgress.from_counts(
                total_episodes=prior.total_episodes,
                restored_episodes=prior.restored_episodes + (episode_count if restored else 0),
                processed_episodes=prior.processed_episodes + (0 if restored else episode_count),
            )
            self._multipass_progress[stage] = progress
            if stage == "pass2":
                self._progress = progress
            self._last_progress_at = self._timestamp()
            self._persist(force=False)

    def record_progress(
        self,
        *,
        total_episodes: int,
        restored_episodes: int = 0,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None:
        with self._lock:
            progress = RunProgress.from_counts(
                total_episodes=total_episodes,
                restored_episodes=restored_episodes,
                processed_episodes=processed_episodes,
                failure_affected_episodes=failure_affected_episodes,
                task_skipped_episodes=task_skipped_episodes,
            )
            prior_terminal = self._progress.terminal_episodes
            self._progress = progress
            if stage_name is not None:
                self._current_stage = stage_name
            if prior_terminal is None or progress.terminal_episodes != prior_terminal:
                self._last_progress_at = self._timestamp()
            self._persist(force=force)

    def advance_progress(
        self,
        *,
        processed_episodes: int = 0,
        failure_affected_episodes: int = 0,
        task_skipped_episodes: int = 0,
        stage_name: str | None = None,
    ) -> None:
        with self._lock:
            current = self._progress
            if current.total_episodes is None:
                return
            self.record_progress(
                total_episodes=current.total_episodes,
                restored_episodes=current.restored_episodes,
                processed_episodes=current.processed_episodes + processed_episodes,
                failure_affected_episodes=(
                    current.failure_affected_episodes + failure_affected_episodes
                ),
                task_skipped_episodes=(current.task_skipped_episodes + task_skipped_episodes),
                stage_name=stage_name,
            )

    def record_resume_accounting(
        self,
        accounting: ResumeAccounting,
        *,
        total_episodes: int,
        stage_name: str | None = None,
        force: bool = False,
    ) -> None:
        self.record_progress(
            total_episodes=total_episodes,
            restored_episodes=accounting.restored_episodes,
            processed_episodes=accounting.processed_episodes,
            failure_affected_episodes=accounting.failure_affected_episodes,
            task_skipped_episodes=accounting.task_skipped_episodes,
            stage_name=stage_name,
            force=force,
        )

    def record_failed_task(self, failure: FailedTask, *, force: bool = False) -> None:
        with self._lock:
            retry_count = max(failure.attempts - 1, 0)
            self._retry_events += retry_count
            if failure.action is FailureAction.SKIP:
                self._skip_events += 1
            elif failure.action is FailureAction.TERMINATE:
                self._terminate_events += 1
                self._attention_reason = f"terminate failure in stage {failure.stage_name}"
            self._merge_error(
                stage_name=failure.stage_name,
                task_id=failure.task_id,
                episode_uids=failure.episode_uids,
                category=failure.category.value,
                error_type=failure.error_type,
                message=failure.message,
                action=failure.action.value,
                attempts=failure.attempts,
            )
            self._persist(force=force)

    def record_skipped_task(self, skipped: SkippedTask, *, force: bool = False) -> None:
        with self._lock:
            self._skip_events += 1
            self._merge_error(
                stage_name=skipped.stage_name,
                task_id=skipped.task_id,
                episode_uids=skipped.episode_uids,
                category="skipped",
                error_type="SkippedTask",
                message=skipped.reason,
                action=FailureAction.SKIP.value,
                attempts=1,
            )
            self._persist(force=force)

    def record_stage_metrics(self, snapshot: StageMetricSnapshot) -> None:
        with self._lock:
            self._stage_metrics.merge_snapshot(snapshot)
            self._persist(force=False)

    def record_exception(
        self,
        error: BaseException,
        *,
        stage_name: str | None = None,
        incomplete: bool = False,
    ) -> None:
        with self._lock:
            stage = stage_name or self._current_stage or "runtime"
            if self._terminate_events == 0:
                self._terminate_events += 1
                self._attention_reason = f"{type(error).__name__} in stage {stage}"
                excerpt = "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                )
                self._merge_error(
                    stage_name=stage,
                    task_id=None,
                    episode_uids=(),
                    category="runtime",
                    error_type=type(error).__name__,
                    message=str(error) or type(error).__name__,
                    action=FailureAction.TERMINATE.value,
                    attempts=1,
                    traceback_excerpt=excerpt,
                )
            completed_at = self._timestamp()
            self._finish_timing(completed_at)
            self._phase = RunPhase.TERMINAL
            self._outcome = RunOutcome.INCOMPLETE if incomplete else RunOutcome.FAILED
            self._completed_at = completed_at
            self._current_stage = stage
            self._heartbeat_stop.set()
            self._persist(force=True)

    def succeed(
        self,
        *,
        total_episodes: int | None = None,
        cleanup_pending: bool = False,
        cleanup_reason: str | None = None,
    ) -> None:
        with self._lock:
            if not isinstance(cleanup_pending, bool):
                raise TypeError("cleanup_pending must be a bool")
            if cleanup_reason is not None and (
                not isinstance(cleanup_reason, str) or not cleanup_reason.strip()
            ):
                raise ValueError("cleanup_reason must be non-empty or null")
            if total_episodes is not None:
                current = self._progress
                if current.total_episodes != total_episodes:
                    current = RunProgress.from_counts(total_episodes=total_episodes)
                unresolved = current.unresolved_episodes or 0
                self._progress = RunProgress.from_counts(
                    total_episodes=total_episodes,
                    restored_episodes=current.restored_episodes,
                    processed_episodes=current.processed_episodes + unresolved,
                    failure_affected_episodes=current.failure_affected_episodes,
                    task_skipped_episodes=current.task_skipped_episodes,
                )
            completed_at = self._timestamp()
            self._finish_timing(completed_at)
            self._phase = RunPhase.TERMINAL
            self._outcome = (
                RunOutcome.SUCCEEDED_WITH_CLEANUP_PENDING
                if cleanup_pending
                else RunOutcome.SUCCEEDED
            )
            if cleanup_pending:
                self._attention_reason = cleanup_reason or "post-Writer cleanup is pending"
            self._current_stage = "completed"
            self._completed_at = completed_at
            self._last_progress_at = self._completed_at
            self._heartbeat_stop.set()
            self._persist(force=True)

    def _heartbeat_loop(self) -> None:
        while not self._heartbeat_stop.wait(self.refresh_interval_seconds):
            with self._lock:
                if self._phase is RunPhase.TERMINAL or self._heartbeat_stop.is_set():
                    return
                if self._persistence_paused:
                    continue
                self._persist(force=True)
                now = self._monotonic()
                if now - self._last_status_log >= _STATUS_LOG_INTERVAL_SECONDS:
                    _LOGGER.info(
                        "Run progress run_id=%s phase=%s stage=%s total_episodes=%s "
                        "processed_episodes=%s restored_episodes=%s elapsed_seconds=%.1f",
                        self.run_id,
                        self._phase.value,
                        self._current_stage,
                        self._progress.total_episodes,
                        self._progress.processed_episodes,
                        self._progress.restored_episodes,
                        now - self._timing_started_monotonic,
                        extra={"event": "run.progress", "logical_stage_name": self._current_stage},
                    )
                    self._last_status_log = now

    def _merge_error(
        self,
        *,
        stage_name: str,
        task_id: str | None,
        episode_uids: tuple[str, ...],
        category: str,
        error_type: str,
        message: str,
        action: str,
        attempts: int,
        traceback_excerpt: str | None = None,
    ) -> None:
        clean_message = _sanitize(message, limit=_DEFAULT_MESSAGE_CHARS, keep="tail")
        clean_traceback = (
            None
            if traceback_excerpt is None
            else _sanitize(traceback_excerpt, limit=_DEFAULT_TRACEBACK_CHARS, keep="tail")
        )
        normalized = _NUMBER_PATTERN.sub("#", _SPACE_PATTERN.sub(" ", clean_message).strip())
        signature_payload = "\x1f".join((stage_name, category, action, error_type, normalized))
        signature = hashlib.sha256(signature_payload.encode("utf-8")).hexdigest()
        now = self._timestamp()
        existing = self._errors.get(signature)
        if existing is not None:
            samples = tuple(dict.fromkeys((*existing.episode_uids, *episode_uids)))[
                : self.max_episode_samples
            ]
            if len(set((*existing.episode_uids, *episode_uids))) > len(samples):
                self._samples_truncated = True
            self._errors[signature] = replace(
                existing,
                occurred_at=now,
                episode_uids=samples,
                episode_count=existing.episode_count + len(episode_uids),
                occurrence_count=existing.occurrence_count + 1,
                attempts=max(existing.attempts, attempts),
                traceback_excerpt=clean_traceback or existing.traceback_excerpt,
            )
        elif len(self._errors) >= self.max_error_groups:
            self._samples_truncated = True
            least_signature, least_record = min(
                self._errors.items(),
                key=lambda item: (
                    _ERROR_ACTION_PRIORITY[item[1].action],
                    item[1].occurred_at,
                ),
            )
            if (
                _ERROR_ACTION_PRIORITY[action],
                now,
            ) > (
                _ERROR_ACTION_PRIORITY[least_record.action],
                least_record.occurred_at,
            ):
                del self._errors[least_signature]
                self._errors[signature] = RunErrorRecord(
                    schema_version=RUN_ERROR_SCHEMA_VERSION,
                    run_id=self.run_id,
                    occurred_at=now,
                    first_occurred_at=now,
                    stage_name=stage_name,
                    task_id=task_id,
                    episode_uids=tuple(dict.fromkeys(episode_uids))[: self.max_episode_samples],
                    episode_count=len(episode_uids),
                    category=category,
                    error_type=error_type,
                    message=clean_message,
                    action=action,
                    attempts=attempts,
                    failure_signature=signature,
                    traceback_excerpt=clean_traceback,
                )
        else:
            samples = tuple(dict.fromkeys(episode_uids))[: self.max_episode_samples]
            if len(set(episode_uids)) > len(samples):
                self._samples_truncated = True
            self._errors[signature] = RunErrorRecord(
                schema_version=RUN_ERROR_SCHEMA_VERSION,
                run_id=self.run_id,
                occurred_at=now,
                first_occurred_at=now,
                stage_name=stage_name,
                task_id=task_id,
                episode_uids=samples,
                episode_count=len(episode_uids),
                category=category,
                error_type=error_type,
                message=clean_message,
                action=action,
                attempts=attempts,
                failure_signature=signature,
                traceback_excerpt=clean_traceback,
            )
        self._errors_dirty = True

    def _build_snapshot(self) -> RunStatusSnapshot:
        health = RunHealth.HEALTHY
        if (
            self._observer_failed
            or self._terminate_events
            or self._outcome is RunOutcome.SUCCEEDED_WITH_CLEANUP_PENDING
        ):
            health = RunHealth.NEEDS_ATTENTION
        elif self._retry_events or self._skip_events:
            health = RunHealth.DEGRADED
        attention = RunAttention(
            required=health is RunHealth.NEEDS_ATTENTION,
            reason=(self._attention_reason or "run observability persistence failed")
            if health is RunHealth.NEEDS_ATTENTION
            else None,
        )
        return RunStatusSnapshot(
            schema_version=RUN_STATUS_SCHEMA_VERSION,
            run_id=self.run_id,
            phase=self._phase,
            outcome=self._outcome,
            health=health,
            started_at=self._started_at,
            updated_at=self._updated_at,
            last_progress_at=self._last_progress_at,
            completed_at=self._completed_at,
            current_stage=self._current_stage,
            progress=self._progress,
            errors=RunErrorSummary(
                retry_events=self._retry_events,
                skip_events=self._skip_events,
                terminate_events=self._terminate_events,
                distinct_error_groups=len(self._errors),
                samples_truncated=self._samples_truncated,
            ),
            attention=attention,
            timing=self._build_timing_snapshot(),
            multipass_progress=(
                None if self._multipass_progress is None else dict(self._multipass_progress)
            ),
        )

    def _transition_phase(self, phase: RunPhase) -> None:
        now_monotonic = self._monotonic()
        now = self._timestamp()
        self._close_phase(self._phase, now_monotonic=now_monotonic, finished_at=now)
        if phase is not RunPhase.TERMINAL:
            self._phase_started_at.setdefault(phase, now)
            self._phase_started_monotonic[phase] = now_monotonic

    def _finish_timing(self, finished_at: str) -> None:
        if self._timing_finished_monotonic is not None:
            return
        now_monotonic = self._monotonic()
        self._close_phase(self._phase, now_monotonic=now_monotonic, finished_at=finished_at)
        self._timing_finished_monotonic = now_monotonic

    def _close_phase(
        self,
        phase: RunPhase,
        *,
        now_monotonic: float,
        finished_at: str,
    ) -> None:
        if phase is RunPhase.TERMINAL:
            return
        started = self._phase_started_monotonic.pop(phase, None)
        if started is None:
            return
        self._phase_elapsed_seconds[phase] = self._phase_elapsed_seconds.get(phase, 0.0) + max(
            0.0, now_monotonic - started
        )
        self._phase_finished_at[phase] = finished_at

    def _build_timing_snapshot(self) -> RunTimingSnapshot:
        now_monotonic = self._monotonic()
        finished_monotonic = self._timing_finished_monotonic
        metric_snapshot = self._stage_metrics.snapshot()
        missing_reasons = set(metric_snapshot.transport_issues)
        missing_reasons.update(metric_snapshot.missing_stage_names)
        if metric_snapshot.rejected_batches:
            missing_reasons.add("rejected_stage_metric_batches")
        return RunTimingSnapshot(
            attempt_id=self._attempt_id,
            complete=finished_monotonic is not None,
            started_at=self._started_at,
            finished_at=self._completed_at,
            total_elapsed_seconds=max(
                0.0,
                (finished_monotonic if finished_monotonic is not None else now_monotonic)
                - self._timing_started_monotonic,
            ),
            startup=self._phase_timing(RunPhase.PREPARING, now_monotonic),
            pipeline=self._phase_timing(RunPhase.EXECUTING, now_monotonic),
            finalization=self._phase_timing(RunPhase.FINALIZING, now_monotonic),
            stages=tuple(
                RunStageTiming(
                    name=summary.logical_stage_name,
                    physical_groups=summary.physical_group_names,
                    active_started_at=_normalize_beijing_timestamp(summary.active_started_at),
                    active_finished_at=_normalize_beijing_timestamp(summary.active_finished_at),
                    active_wall_seconds=summary.active_wall_time_seconds,
                    attempt_service_seconds=summary.attempt_service_duration_seconds,
                    batch_elapsed_seconds=summary.batch_duration_seconds,
                    retry_backoff_seconds=summary.retry_backoff_seconds,
                    attempt_count=summary.attempt_count,
                    batch_count=summary.batch_count,
                    retry_count=summary.retry_count,
                    complete=summary.complete,
                    missing_reasons=summary.missing_reasons,
                )
                for summary in metric_snapshot.stages
            ),
            missing_reasons=tuple(sorted(missing_reasons)),
        )

    def _phase_timing(self, phase: RunPhase, now_monotonic: float) -> RunPhaseTiming:
        started_at = self._phase_started_at.get(phase)
        if started_at is None:
            return RunPhaseTiming(RunTimingState.NOT_STARTED, None, None, None)
        elapsed = self._phase_elapsed_seconds.get(phase, 0.0)
        active_started = self._phase_started_monotonic.get(phase)
        if active_started is not None:
            return RunPhaseTiming(
                RunTimingState.RUNNING,
                started_at,
                None,
                elapsed + max(0.0, now_monotonic - active_started),
            )
        return RunPhaseTiming(
            RunTimingState.COMPLETE,
            started_at,
            self._phase_finished_at[phase],
            elapsed,
        )

    def _persist(self, *, force: bool) -> None:
        if self._persistence_paused:
            return
        now_monotonic = self._monotonic()
        if not force and now_monotonic - self._last_write < self.refresh_interval_seconds:
            return
        self._updated_at = self._timestamp()
        try:
            if self._errors_dirty:
                byte_truncated = write_error_records(
                    self.paths.errors_file,
                    sorted(
                        self._errors.values(),
                        key=lambda record: (
                            _ERROR_ACTION_PRIORITY[record.action],
                            record.occurred_at,
                        ),
                        reverse=True,
                    ),
                    max_bytes=self.max_error_bytes,
                )
                if byte_truncated:
                    self._samples_truncated = True
                self._errors_dirty = False
            write_status_snapshot(self.paths.status_file, self._build_snapshot())
            self._last_write = now_monotonic
        except Exception as error:
            self._observer_failed = True
            self._attention_reason = f"observability write failed: {type(error).__name__}"
            _LOGGER.error(
                "run observability write failed run_id=%s status_path=%s error_type=%s",
                self.run_id,
                self.paths.status_file,
                type(error).__name__,
                exc_info=True,
            )

    def _timestamp(self) -> str:
        return self._clock().astimezone(_BEIJING_TIMEZONE).isoformat(timespec="milliseconds")


def _sanitize(value: str, *, limit: int, keep: str = "head") -> str:
    return sanitize_text(value, limit=limit, keep=keep)


def _normalize_beijing_timestamp(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(
        value.removesuffix("Z") + "+00:00" if value.endswith("Z") else value
    )
    return parsed.astimezone(_BEIJING_TIMEZONE).isoformat(timespec="milliseconds")
