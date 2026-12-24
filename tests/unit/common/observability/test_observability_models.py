from __future__ import annotations

import pytest

from recipe.common.observability.status.models import (
    RUN_ERROR_SCHEMA_VERSION,
    RUN_STATUS_SCHEMA_VERSION,
    RUN_TIMING_SCHEMA_VERSION,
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


def test_run_status_round_trip_and_empty_completion() -> None:
    snapshot = RunStatusSnapshot(
        schema_version=RUN_STATUS_SCHEMA_VERSION,
        run_id="run-1",
        phase=RunPhase.TERMINAL,
        outcome=RunOutcome.SUCCEEDED,
        health=RunHealth.HEALTHY,
        started_at="2026-09-09T00:00:00.000Z",
        updated_at="2026-09-09T00:00:01.000Z",
        last_progress_at="2026-09-09T00:00:01.000Z",
        completed_at="2026-09-09T00:00:01.000Z",
        current_stage="completed",
        progress=RunProgress.from_counts(total_episodes=0),
        errors=RunErrorSummary(),
        attention=RunAttention(),
    )

    assert RunStatusSnapshot.from_dict(snapshot.to_dict()) == snapshot
    assert snapshot.progress.completion_ratio == 1.0


def test_run_status_round_trips_optional_timing_projection() -> None:
    complete_phase = RunPhaseTiming(
        RunTimingState.COMPLETE,
        "2026-09-09T00:00:00.000Z",
        "2026-09-09T00:00:01.000Z",
        1.0,
    )
    snapshot = RunStatusSnapshot(
        schema_version=RUN_STATUS_SCHEMA_VERSION,
        run_id="run-1",
        phase=RunPhase.TERMINAL,
        outcome=RunOutcome.SUCCEEDED,
        health=RunHealth.HEALTHY,
        started_at="2026-09-09T00:00:00.000Z",
        updated_at="2026-09-09T00:00:03.000Z",
        last_progress_at="2026-09-09T00:00:03.000Z",
        completed_at="2026-09-09T00:00:03.000Z",
        current_stage="completed",
        progress=RunProgress.from_counts(total_episodes=1, processed_episodes=1),
        errors=RunErrorSummary(),
        attention=RunAttention(),
        timing=RunTimingSnapshot(
            schema_version=RUN_TIMING_SCHEMA_VERSION,
            attempt_id="attempt-1",
            complete=True,
            started_at="2026-09-09T00:00:00.000Z",
            finished_at="2026-09-09T00:00:03.000Z",
            total_elapsed_seconds=3.0,
            startup=complete_phase,
            pipeline=complete_phase,
            finalization=complete_phase,
            stages=(
                RunStageTiming(
                    name="quality",
                    physical_groups=("fusion[quality+writer]",),
                    active_started_at="2026-09-09T00:00:01.000Z",
                    active_finished_at="2026-09-09T00:00:02.000Z",
                    active_wall_seconds=1.0,
                    attempt_service_seconds=2.0,
                    batch_elapsed_seconds=1.5,
                    retry_backoff_seconds=0.0,
                    attempt_count=2,
                    batch_count=1,
                    retry_count=0,
                    complete=True,
                ),
            ),
        ),
    )

    assert RunStatusSnapshot.from_dict(snapshot.to_dict()) == snapshot


def test_run_status_remains_compatible_without_timing() -> None:
    payload = _status_without_timing()

    restored = RunStatusSnapshot.from_dict(payload)

    assert restored.timing is None
    assert "timing" not in restored.to_dict()


def test_progress_rejects_non_partitioning_counts() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        RunProgress.from_counts(total_episodes=1, processed_episodes=2)


def _status_without_timing() -> dict[str, object]:
    return {
        "schema_version": RUN_STATUS_SCHEMA_VERSION,
        "run_id": "legacy-run",
        "phase": "executing",
        "outcome": "running",
        "health": "healthy",
        "started_at": "2026-09-09T00:00:00.000Z",
        "updated_at": "2026-09-09T00:00:01.000Z",
        "last_progress_at": "2026-09-09T00:00:01.000Z",
        "completed_at": None,
        "current_stage": "quality",
        "progress": RunProgress.from_counts(total_episodes=1).to_dict(),
        "errors": RunErrorSummary().to_dict(),
        "attention": RunAttention().to_dict(),
    }


@pytest.mark.parametrize("value", ["2026-10-15T20:09:38.027+08:00", "2026-10-15T12:09:38.027Z"])
def test_status_roundtrips_timezone_aware_timestamps(value: str) -> None:
    raw = _status_without_timing()
    raw.update(started_at=value, updated_at=value, last_progress_at=value)
    assert RunStatusSnapshot.from_dict(raw).to_dict()["last_progress_at"] == value


def test_status_rejects_timestamps_without_a_timezone() -> None:
    raw = _status_without_timing()
    raw["last_progress_at"] = "2026-10-15T20:09:38.027"
    with pytest.raises(ValueError, match="timezone-aware"):
        RunStatusSnapshot.from_dict(raw)


def test_run_error_record_rejects_invalid_counts_and_duplicate_samples() -> None:
    values = {
        "schema_version": RUN_ERROR_SCHEMA_VERSION,
        "run_id": "run-1",
        "occurred_at": "2026-09-09T00:00:01.000Z",
        "first_occurred_at": "2026-09-09T00:00:00.000Z",
        "stage_name": "quality",
        "task_id": "task-1",
        "episode_uids": ("episode-1", "episode-1"),
        "episode_count": 1,
        "category": "transient_io",
        "error_type": "RuntimeError",
        "message": "failed",
        "action": "terminate",
        "attempts": 1,
        "failure_signature": "signature",
    }

    with pytest.raises(ValueError, match="duplicates"):
        RunErrorRecord(**values)

    values["episode_uids"] = ("episode-1",)
    values["attempts"] = 0
    with pytest.raises(ValueError, match="attempts"):
        RunErrorRecord(**values)
