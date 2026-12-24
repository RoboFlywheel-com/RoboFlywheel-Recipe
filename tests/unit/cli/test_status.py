from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from recipe.cli.status import _with_observed_health, main
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import write_error_records, write_status_snapshot
from recipe.common.observability.status.models import (
    RUN_ERROR_SCHEMA_VERSION,
    RUN_STATUS_SCHEMA_VERSION,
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


def _snapshot(*, terminal: bool = False) -> RunStatusSnapshot:
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return RunStatusSnapshot(
        schema_version=RUN_STATUS_SCHEMA_VERSION,
        run_id="run-1",
        phase=RunPhase.TERMINAL if terminal else RunPhase.EXECUTING,
        outcome=RunOutcome.SUCCEEDED if terminal else RunOutcome.RUNNING,
        health=RunHealth.HEALTHY,
        started_at=now,
        updated_at=now,
        last_progress_at=now,
        completed_at=now if terminal else None,
        current_stage="completed" if terminal else "quality",
        progress=RunProgress.from_counts(total_episodes=2, processed_episodes=2),
        errors=RunErrorSummary(),
        attention=RunAttention(),
        timing=_timing(now) if terminal else None,
    )


def test_status_prints_separate_multipass_phases(tmp_path: Path, capsys) -> None:
    path = tmp_path / "status.json"
    first = RunProgress.from_counts(total_episodes=2, processed_episodes=2)
    converge = RunProgress.from_counts(total_episodes=2, restored_episodes=1)
    final = RunProgress.from_counts(total_episodes=2)
    write_status_snapshot(
        path,
        replace(
            _snapshot(),
            progress=final,
            multipass_progress={"pass1": first, "converge": converge, "pass2": final},
        ),
    )
    assert main(["--run-id", "run-1", "--status-file", str(path)]) == 0
    human = capsys.readouterr().out
    assert "progress=0/2" in human
    assert "pass1=2/2 restored:0 processed:2" in human
    assert "converge=1/2 restored:1 processed:0" in human
    assert "pass2=0/2 restored:0 processed:0" in human
    assert main(["--run-id", "run-1", "--status-file", str(path), "--json"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["multipass_progress"]["converge"] == converge.to_dict()
    )


def test_status_prints_human_and_json(tmp_path: Path, capsys) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    write_status_snapshot(paths.status_file, _snapshot(terminal=True))

    assert main(["--run-id", "run-1", "--run-root", str(tmp_path)]) == 0
    human = capsys.readouterr().out
    assert "outcome=succeeded" in human
    assert "timing=attempt:attempt-1 total:6.000s complete:true" in human
    assert "slow_stage=quality,active_wall:4.000s" in human

    assert main(["--run-id", "run-1", "--run-root", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == "run-1"
    assert payload["progress"]["completion_ratio"] == 1.0
    assert payload["timing"]["phases"]["pipeline"]["elapsed_seconds"] == 4.0


def test_status_reports_missing_file_as_unknown(tmp_path: Path, capsys) -> None:
    assert main(["--run-id", "missing", "--run-root", str(tmp_path)]) == 1
    assert "health=unknown" in capsys.readouterr().err


def test_status_watch_waits_for_first_snapshot(tmp_path: Path, capsys, monkeypatch) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    sleep_calls = 0

    def publish_first_snapshot(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        write_status_snapshot(paths.status_file, _snapshot(terminal=True))

    monkeypatch.setattr("recipe.cli.status.time.sleep", publish_first_snapshot)

    assert (
        main(
            [
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--watch",
                "--interval",
                "0.01",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert sleep_calls == 1
    assert "observation=waiting_for_status" in captured.err
    assert "outcome=succeeded" in captured.out


def test_status_watch_does_not_retry_a_corrupt_snapshot(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    paths.status_file.parent.mkdir(parents=True)
    paths.status_file.write_text("not-json", encoding="utf-8")

    def unexpected_sleep(_seconds: float) -> None:
        raise AssertionError("corrupt status must fail instead of waiting")

    monkeypatch.setattr("recipe.cli.status.time.sleep", unexpected_sleep)

    assert main(["--run-id", "run-1", "--run-root", str(tmp_path), "--watch"]) == 1
    assert "health=unknown" in capsys.readouterr().err


def test_status_reports_invalid_run_root_as_unknown(capsys) -> None:
    assert main(["--run-id", "run-1", "--run-root", "oss://bucket/run"]) == 1
    assert "health=unknown" in capsys.readouterr().err


def test_status_distinguishes_stalled_work_from_stale_observer() -> None:
    snapshot = _snapshot()
    now = datetime.now(timezone.utc)
    stale_progress = replace_timestamp(snapshot, "last_progress_at", now - timedelta(minutes=10))
    observed, reason = _with_observed_health(stale_progress, stalled_after_seconds=60, now=now)
    assert observed.health is RunHealth.STALLED
    assert reason == "business_progress_stalled"

    stale_observer = replace_timestamp(stale_progress, "updated_at", now - timedelta(minutes=10))
    observed, reason = _with_observed_health(stale_observer, stalled_after_seconds=60, now=now)
    assert observed.health is RunHealth.UNKNOWN
    assert reason == "observer_stale"


def test_status_uses_the_instant_of_beijing_timestamps_for_stall_detection() -> None:
    raw = _snapshot().to_dict()
    raw.update(
        started_at="2026-10-15T20:09:00.000+08:00",
        updated_at="2026-10-15T20:09:38.027+08:00",
        last_progress_at="2026-10-15T20:09:38.027+08:00",
    )
    snapshot = RunStatusSnapshot.from_dict(raw)
    now = datetime(2026, 10, 15, 12, 9, 39, tzinfo=timezone.utc)
    observed, reason = _with_observed_health(snapshot, stalled_after_seconds=60, now=now)
    assert observed.health is RunHealth.HEALTHY
    assert reason == "current"
    observed, reason = _with_observed_health(
        snapshot, stalled_after_seconds=60, now=now + timedelta(seconds=61)
    )
    assert observed.health is RunHealth.UNKNOWN
    assert reason == "observer_stale"


def test_status_prioritizes_actionable_errors_over_newer_retries(
    tmp_path: Path,
    capsys,
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    write_status_snapshot(paths.status_file, _snapshot())
    records = (
        _error_record("retry", "2026-09-09T00:00:03.000Z"),
        _error_record("terminate", "2026-09-09T00:00:01.000Z"),
        _error_record("skip", "2026-09-09T00:00:02.000Z"),
        _error_record("retry", "2026-09-09T00:00:04.000Z"),
    )
    write_error_records(paths.errors_file, records, max_bytes=100_000)

    assert main(["--run-id", "run-1", "--run-root", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert [record["action"] for record in payload["recent_errors"]] == [
        "terminate",
        "skip",
        "retry",
    ]
    assert payload["recent_errors"][-1]["occurred_at"] == "2026-09-09T00:00:04.000Z"


def test_status_rejects_non_finite_intervals(capsys) -> None:
    assert main(["--run-id", "run-1", "--interval", "nan"]) == 2
    assert "finite and positive" in capsys.readouterr().err


def _error_record(action: str, occurred_at: str) -> RunErrorRecord:
    return RunErrorRecord(
        schema_version=RUN_ERROR_SCHEMA_VERSION,
        run_id="run-1",
        occurred_at=occurred_at,
        first_occurred_at="2026-09-09T00:00:00.000Z",
        stage_name="quality",
        task_id=f"task-{action}",
        episode_uids=(f"episode-{action}",),
        episode_count=1,
        category="test",
        error_type="RuntimeError",
        message=f"{action} failure",
        action=action,
        attempts=1,
        failure_signature=action,
    )


def _timing(timestamp: str) -> RunTimingSnapshot:
    complete = RunPhaseTiming(RunTimingState.COMPLETE, timestamp, timestamp, 1.0)
    return RunTimingSnapshot(
        attempt_id="attempt-1",
        complete=True,
        started_at=timestamp,
        finished_at=timestamp,
        total_elapsed_seconds=6.0,
        startup=complete,
        pipeline=RunPhaseTiming(RunTimingState.COMPLETE, timestamp, timestamp, 4.0),
        finalization=complete,
        stages=(
            RunStageTiming(
                name="quality",
                physical_groups=("quality",),
                active_started_at=timestamp,
                active_finished_at=timestamp,
                active_wall_seconds=4.0,
                attempt_service_seconds=3.0,
                batch_elapsed_seconds=4.0,
                retry_backoff_seconds=0.0,
                attempt_count=1,
                batch_count=1,
                retry_count=0,
                complete=True,
            ),
        ),
    )


def replace_timestamp(
    snapshot: RunStatusSnapshot, field: str, value: datetime
) -> RunStatusSnapshot:
    payload = snapshot.to_dict()
    payload[field] = value.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return RunStatusSnapshot.from_dict(payload)
