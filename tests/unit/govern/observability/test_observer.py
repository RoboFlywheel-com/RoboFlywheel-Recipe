from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.core.tasks import FailedTask
from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.storage import load_error_records, load_status_snapshot
from recipe.common.observability.metrics import StageMetricSnapshot, StageMetricSummary
from recipe.common.observability.status.models import RunHealth, RunOutcome, RunPhase
from recipe.govern.observability.observer import (
    NullRunStatusObserver,
    RunStatusObserver,
    SafeRunObserver,
)
from recipe.govern.pipeline.accounting import ResumeAccounting


def _paths(tmp_path: Path) -> RunControlPaths:
    logs_directory = tmp_path / "logs"
    return RunControlPaths(
        directory=tmp_path,
        status_file=tmp_path / "status.json",
        errors_file=tmp_path / "errors.jsonl",
        logs_directory=logs_directory,
        driver_log_file=logs_directory / "driver.jsonl",
        log_manifest_file=logs_directory / "manifest.json",
    )


def test_observer_separates_refresh_from_business_progress_and_aggregates_errors(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 9, 9, tzinfo=timezone.utc)

    def clock() -> datetime:
        return now

    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0, clock=clock)
    observer.start()
    observer.set_total(3)
    first_progress_at = observer.snapshot.last_progress_at
    now += timedelta(seconds=1)
    observer.record_progress(total_episodes=3, force=True)
    assert observer.snapshot.updated_at != first_progress_at
    assert observer.snapshot.last_progress_at == first_progress_at

    failure = FailedTask(
        task_id="task-1",
        stage_name="quality",
        episode_uids=("episode-1",),
        category=FailureCategory.TRANSIENT_IO,
        action=FailureAction.TERMINATE,
        error_type="RuntimeError",
        message="token=secret transient 12345",
        attempts=3,
        run_id="run-1",
    )
    observer.record_failed_task(failure, force=True)
    observer.record_failed_task(failure, force=True)

    snapshot = load_status_snapshot(tmp_path / "status.json")
    assert snapshot.errors.retry_events == 4
    assert snapshot.errors.terminate_events == 2
    assert snapshot.errors.distinct_error_groups == 1
    assert snapshot.attention.required
    records = load_error_records(tmp_path / "errors.jsonl")
    assert records[0].occurrence_count == 2
    assert "secret" not in records[0].message


def test_multipass_status_keeps_stage_counts_and_run_completion_separate(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)

    def clock() -> datetime:
        return now

    paths = _paths(tmp_path)
    observer = RunStatusObserver("run-1", paths, refresh_interval_seconds=0, clock=clock)
    observer.start()
    assert load_status_snapshot(paths.status_file).multipass_progress is None
    observer.stage(RunPhase.EXECUTING, "multi_pass")
    observer.start_multipass(4)
    started = load_status_snapshot(paths.status_file)
    assert started.progress.total_episodes == 4
    assert started.multipass_progress is not None

    now += timedelta(seconds=1)
    observer.advance_multipass("pass1", 1, restored=True)
    observer.advance_multipass("pass1", 3)
    observer.advance_multipass("converge", 2)
    running = load_status_snapshot(paths.status_file)
    assert running.last_progress_at > started.last_progress_at
    assert running.progress.processed_episodes == 0
    assert running.multipass_progress is not None
    assert running.multipass_progress["pass1"].restored_episodes == 1
    assert running.multipass_progress["pass1"].terminal_episodes == 4
    assert running.multipass_progress["converge"].processed_episodes == 2

    observer.advance_multipass("converge", 2)
    observer.advance_multipass("pass2", 1, restored=True)
    observer.advance_multipass("pass2", 3)
    observer.succeed(total_episodes=4)
    terminal = load_status_snapshot(paths.status_file)
    assert terminal.multipass_progress is not None
    assert terminal.progress == terminal.multipass_progress["pass2"]
    assert terminal.progress.restored_episodes == 1
    assert terminal.progress.processed_episodes == 3


def test_observer_error_message_keeps_tail_when_over_limit(tmp_path: Path) -> None:
    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0)
    observer.start()
    long_message = "Reading video stream: 1%| progress-spam\r" * 200 + "VIPE REAL ERROR TAIL"
    observer.record_failed_task(
        FailedTask(
            task_id="task-tail",
            stage_name="vipe_camera_pose",
            episode_uids=("episode-1",),
            category=FailureCategory.EPISODE_DATA,
            action=FailureAction.SKIP,
            error_type="EpisodeMarkedFailed",
            message=long_message,
            attempts=1,
            run_id="run-1",
        ),
        force=True,
    )

    records = load_error_records(tmp_path / "errors.jsonl")
    assert len(records) == 1
    assert records[0].message.endswith("VIPE REAL ERROR TAIL")
    assert records[0].message.startswith("...[truncated original_chars=")


def test_observer_exposes_success_with_cleanup_pending_as_needs_attention(
    tmp_path: Path,
) -> None:
    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0)
    observer.start()

    observer.succeed(
        total_episodes=2,
        cleanup_pending=True,
        cleanup_reason="node-local cache remains on node-a",
    )

    snapshot = load_status_snapshot(tmp_path / "status.json")
    assert snapshot.outcome is RunOutcome.SUCCEEDED_WITH_CLEANUP_PENDING
    assert snapshot.health is RunHealth.NEEDS_ATTENTION
    assert snapshot.attention.required
    assert snapshot.attention.reason == "node-local cache remains on node-a"


def test_checkpoint_progress_uses_full_enumerated_total(tmp_path: Path) -> None:
    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0)
    observer.start()
    observer.set_total(10)
    observer.stage(RunPhase.EXECUTING, "page-1")
    observer.record_resume_accounting(
        ResumeAccounting(
            total_episodes=4,
            restored_episodes=1,
            processed_episodes=2,
            failure_affected_episodes=0,
            task_skipped_episodes=0,
            unresolved_episodes=1,
        ),
        total_episodes=10,
    )

    progress = observer.snapshot.progress
    assert progress.terminal_episodes == 3
    assert progress.unresolved_episodes == 7


def test_observer_records_lifecycle_and_stage_timing_in_one_status_file(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 9, 23, tzinfo=timezone.utc)
    monotonic_seconds = 10.0

    observer = RunStatusObserver(
        "run-1",
        _paths(tmp_path),
        refresh_interval_seconds=0,
        clock=lambda: now,
        monotonic_clock=lambda: monotonic_seconds,
        attempt_id="attempt-1",
    )
    observer.start()
    now += timedelta(seconds=2)
    monotonic_seconds += 2
    observer.stage(RunPhase.EXECUTING, "quality")
    observer.record_stage_metrics(StageMetricSnapshot(stages=(_stage_summary(),)))
    now += timedelta(seconds=5)
    monotonic_seconds += 5
    observer.stage(RunPhase.FINALIZING, "writer.finalize")
    now += timedelta(seconds=3)
    monotonic_seconds += 3
    observer.succeed(total_episodes=1)

    snapshot = load_status_snapshot(tmp_path / "status.json")
    assert snapshot.timing is not None
    assert snapshot.timing.attempt_id == "attempt-1"
    assert snapshot.timing.complete is True
    assert snapshot.timing.total_elapsed_seconds == pytest.approx(10.0)
    assert snapshot.timing.startup.elapsed_seconds == pytest.approx(2.0)
    assert snapshot.timing.pipeline.elapsed_seconds == pytest.approx(5.0)
    assert snapshot.timing.finalization.elapsed_seconds == pytest.approx(3.0)
    assert snapshot.timing.stages[0].name == "quality"
    assert snapshot.timing.stages[0].active_wall_seconds == pytest.approx(4.0)
    assert snapshot.timing.stages[0].attempt_service_seconds == pytest.approx(7.5)
    assert snapshot.started_at == "2026-09-23T08:00:00.000+08:00"
    assert snapshot.updated_at == snapshot.completed_at == "2026-09-23T08:00:10.000+08:00"
    assert snapshot.timing.started_at == snapshot.started_at
    assert snapshot.timing.startup.finished_at == "2026-09-23T08:00:02.000+08:00"
    assert snapshot.timing.stages[0].active_started_at == "2026-09-23T08:00:02.000+08:00"
    assert snapshot.timing.stages[0].active_finished_at == "2026-09-23T08:00:06.000+08:00"


def test_observer_keeps_unstarted_phases_explicit_on_startup_failure(tmp_path: Path) -> None:
    monotonic_seconds = 1.0
    observer = RunStatusObserver(
        "run-1",
        _paths(tmp_path),
        refresh_interval_seconds=0,
        monotonic_clock=lambda: monotonic_seconds,
        attempt_id="attempt-1",
    )
    observer.start()
    monotonic_seconds = 2.5
    observer.record_exception(RuntimeError("startup failed"))

    timing = load_status_snapshot(tmp_path / "status.json").timing
    assert timing is not None
    assert timing.complete is True
    assert timing.startup.elapsed_seconds == pytest.approx(1.5)
    assert timing.pipeline.state.value == "not_started"
    assert timing.finalization.state.value == "not_started"


def test_observer_heartbeat_refreshes_status_without_claiming_business_progress(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 9, 9, tzinfo=timezone.utc)

    def clock() -> datetime:
        return now

    observer = RunStatusObserver(
        "run-1",
        _paths(tmp_path),
        refresh_interval_seconds=0.01,
        clock=clock,
    )
    observer.start()
    initial = load_status_snapshot(tmp_path / "status.json")
    now += timedelta(seconds=30)

    deadline = time.monotonic() + 1
    refreshed = initial
    while refreshed.updated_at == initial.updated_at and time.monotonic() < deadline:
        time.sleep(0.01)
        refreshed = load_status_snapshot(tmp_path / "status.json")

    observer.succeed(total_episodes=0)
    assert refreshed.updated_at != initial.updated_at
    assert refreshed.last_progress_at == initial.last_progress_at


def test_observer_coalesces_routine_progress_and_stage_metric_writes(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 9, 23, tzinfo=timezone.utc)
    monotonic_seconds = 0.0
    observer = RunStatusObserver(
        "run-1",
        _paths(tmp_path),
        refresh_interval_seconds=15.0,
        clock=lambda: now,
        monotonic_clock=lambda: monotonic_seconds,
    )
    observer.start()
    initial = load_status_snapshot(tmp_path / "status.json")

    now += timedelta(seconds=1)
    monotonic_seconds = 1.0
    observer.record_resume_accounting(
        ResumeAccounting(
            total_episodes=2,
            restored_episodes=0,
            processed_episodes=1,
            failure_affected_episodes=0,
            task_skipped_episodes=0,
            unresolved_episodes=1,
        ),
        total_episodes=2,
    )
    observer.record_stage_metrics(StageMetricSnapshot(stages=(_stage_summary(),)))
    observer.stage(RunPhase.PREPARING, "preparing")

    throttled = load_status_snapshot(tmp_path / "status.json")
    assert throttled == initial

    now += timedelta(seconds=14)
    monotonic_seconds = 15.0
    observer.record_progress(total_episodes=2, processed_episodes=1)

    refreshed = load_status_snapshot(tmp_path / "status.json")
    assert refreshed.progress.processed_episodes == 1
    assert refreshed.timing is not None
    assert refreshed.timing.stages[0].name == "quality"

    now += timedelta(seconds=1)
    monotonic_seconds = 16.0
    observer.stage(RunPhase.EXECUTING, "quality")
    transitioned = load_status_snapshot(tmp_path / "status.json")
    observer.succeed(total_episodes=2)

    assert transitioned.phase is RunPhase.EXECUTING
    assert transitioned.updated_at != refreshed.updated_at


def test_observer_pause_blocks_heartbeat_and_resume_republishes_current_state(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 9, 9, tzinfo=timezone.utc)

    def clock() -> datetime:
        return now

    observer = RunStatusObserver(
        "run-1",
        _paths(tmp_path),
        refresh_interval_seconds=0.01,
        clock=clock,
    )
    observer.start()
    observer.pause_persistence()
    paused = load_status_snapshot(tmp_path / "status.json")
    now += timedelta(seconds=30)
    time.sleep(0.05)

    assert load_status_snapshot(tmp_path / "status.json").updated_at == paused.updated_at

    (tmp_path / "errors.jsonl").write_text("stale restored data\n", encoding="utf-8")
    observer.resume_persistence()
    resumed = load_status_snapshot(tmp_path / "status.json")
    observer.succeed(total_episodes=0)

    assert resumed.updated_at != paused.updated_at
    assert load_error_records(tmp_path / "errors.jsonl") == ()


def test_observer_start_clears_stale_errors_for_a_new_attempt(tmp_path: Path) -> None:
    (tmp_path / "errors.jsonl").write_text("stale attempt data\n", encoding="utf-8")

    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0)
    observer.start()

    assert load_error_records(tmp_path / "errors.jsonl") == ()


def test_observer_retains_actionable_error_when_group_limit_is_reached(tmp_path: Path) -> None:
    observer = RunStatusObserver(
        "run-1",
        _paths(tmp_path),
        refresh_interval_seconds=0,
        max_error_groups=1,
    )
    observer.start()
    observer.record_failed_task(
        FailedTask(
            task_id="retry-task",
            stage_name="quality",
            episode_uids=("episode-1",),
            category=FailureCategory.TRANSIENT_IO,
            action=FailureAction.RETRY,
            error_type="TimeoutError",
            message="temporary failure",
            attempts=2,
            run_id="run-1",
        ),
        force=True,
    )
    observer.record_failed_task(
        FailedTask(
            task_id="terminate-task",
            stage_name="writer.finalize",
            episode_uids=("episode-2",),
            category=FailureCategory.DATASET_INVARIANT,
            action=FailureAction.TERMINATE,
            error_type="RuntimeError",
            message="requires intervention",
            attempts=1,
            run_id="run-1",
        ),
        force=True,
    )

    records = load_error_records(tmp_path / "errors.jsonl")
    assert len(records) == 1
    assert records[0].action == "terminate"
    assert load_status_snapshot(tmp_path / "status.json").errors.samples_truncated


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0, True])
def test_observer_rejects_invalid_refresh_interval(tmp_path: Path, value: float) -> None:
    with pytest.raises(ValueError, match="finite non-negative"):
        RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=value)


def test_safe_observer_logs_and_swallows_delegate_failure(caplog) -> None:
    class BrokenObserver(NullRunStatusObserver):
        def stage(self, phase: RunPhase, stage_name: str) -> None:
            del phase, stage_name
            raise RuntimeError("observer bug")

    observer = SafeRunObserver(
        BrokenObserver(),
        run_id="run-1",
        status_path="/tmp/status.json",
    )

    with caplog.at_level(logging.ERROR):
        observer.stage(RunPhase.EXECUTING, "quality")

    assert "run observability callback failed" in caplog.text
    assert "operation=stage" in caplog.text


def test_safe_observer_swallows_persistence_control_failure(caplog) -> None:
    class BrokenObserver(NullRunStatusObserver):
        def pause_persistence(self) -> None:
            raise RuntimeError("observer bug")

        def resume_persistence(self) -> None:
            raise RuntimeError("observer bug")

    observer = SafeRunObserver(
        BrokenObserver(),
        run_id="run-1",
        status_path="/tmp/status.json",
    )

    with caplog.at_level(logging.ERROR):
        observer.pause_persistence()
        observer.resume_persistence()

    assert "operation=pause_persistence" in caplog.text
    assert "operation=resume_persistence" in caplog.text


def _stage_summary() -> StageMetricSummary:
    return StageMetricSummary(
        logical_stage_name="quality",
        physical_group_names=("fusion[quality+writer]",),
        flow_generations=(0,),
        active_started_at="2026-09-23T00:00:02.000+00:00",
        active_finished_at="2026-09-23T00:00:06.000+00:00",
        active_wall_time_seconds=4.0,
        input_count=1,
        output_count=1,
        processed_count=1,
        failed_count=0,
        skipped_count=0,
        batch_count=1,
        attempt_count=2,
        retry_count=1,
        retry_backoff_seconds=0.5,
        attempt_service_duration_count=2,
        attempt_service_duration_seconds=7.5,
        batch_duration_count=1,
        batch_duration_seconds=4.5,
        throughput_per_second=0.25,
        complete=True,
        missing_reasons=(),
        outcome_counts=(("success", 1),),
        attempt_outcome_counts=(("retry", 1), ("success", 1)),
        failure_category_counts=(),
        retry_category_counts=(("transient_io", 1),),
    )


def test_heartbeat_logs_waiting_phase_without_advancing_business_progress(tmp_path, caplog):
    observer = RunStatusObserver("waiting-run", _paths(tmp_path), refresh_interval_seconds=0.01)
    import io

    from recipe.common.observability.common.context import CorrelationContext
    from recipe.common.observability.logging.context import bind_log_context
    from recipe.common.observability.logging.setup import bootstrap_operational_logging

    output = io.StringIO()
    with (
        bootstrap_operational_logging(
            log_file=tmp_path / "driver.jsonl",
            repository_root=tmp_path,
            console_stream=output,
            run_id="waiting-run",
        ),
        bind_log_context(CorrelationContext(run_id="waiting-run")),
        caplog.at_level(logging.INFO, logger="recipe.govern.observability.observer"),
    ):
        observer.start()
        try:
            deadline = time.monotonic() + 2
            while not any(
                getattr(record, "event", None) == "run.progress" for record in caplog.records
            ):
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            observer.succeed(total_episodes=0)
    records = [
        record for record in caplog.records if getattr(record, "event", None) == "run.progress"
    ]
    assert len(records) == 1
    assert "run_id=waiting-run phase=preparing" in records[0].getMessage()
    assert "processed_episodes=0" in records[0].getMessage()
    assert "run.progress [run_id=waiting-run]" in output.getvalue()
    assert '"event":"run.progress"' in (tmp_path / "driver.jsonl").read_text()
