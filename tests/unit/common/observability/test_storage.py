from __future__ import annotations

import json
from pathlib import Path

from recipe.common.observability.common.storage import (
    load_error_records,
    load_status_snapshot,
    write_error_records,
    write_status_snapshot,
)
from recipe.common.observability.status.models import (
    RUN_ERROR_SCHEMA_VERSION,
    RUN_STATUS_SCHEMA_VERSION,
    RunAttention,
    RunErrorRecord,
    RunErrorSummary,
    RunHealth,
    RunOutcome,
    RunPhase,
    RunProgress,
    RunStatusSnapshot,
)


def _snapshot(run_id: str) -> RunStatusSnapshot:
    return RunStatusSnapshot(
        schema_version=RUN_STATUS_SCHEMA_VERSION,
        run_id=run_id,
        phase=RunPhase.EXECUTING,
        outcome=RunOutcome.RUNNING,
        health=RunHealth.HEALTHY,
        started_at="2026-09-09T00:00:00.000Z",
        updated_at="2026-09-09T00:00:01.000Z",
        last_progress_at="2026-09-09T00:00:00.000Z",
        current_stage="stage",
        progress=RunProgress.from_counts(total_episodes=2),
        errors=RunErrorSummary(),
        attention=RunAttention(),
    )


def test_status_is_replaced_as_one_valid_json_object(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    write_status_snapshot(path, _snapshot("first"))
    write_status_snapshot(path, _snapshot("second"))

    assert load_status_snapshot(path).run_id == "second"
    assert json.loads(path.read_text())["schema_version"] == RUN_STATUS_SCHEMA_VERSION
    assert not tuple(tmp_path.glob(".status.json.*"))


def test_error_file_is_bounded(tmp_path: Path) -> None:
    record = RunErrorRecord(
        schema_version=RUN_ERROR_SCHEMA_VERSION,
        run_id="run-1",
        occurred_at="2026-09-09T00:00:01.000Z",
        first_occurred_at="2026-09-09T00:00:00.000Z",
        stage_name="stage",
        task_id="task",
        episode_uids=("episode-1",),
        episode_count=1,
        category="unknown",
        error_type="ValueError",
        message="x" * 200,
        action="terminate",
        attempts=1,
        failure_signature="a" * 64,
    )

    assert write_error_records(tmp_path / "errors.jsonl", (record, record), max_bytes=500)
    assert len(load_error_records(tmp_path / "errors.jsonl")) <= 1
