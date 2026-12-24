from __future__ import annotations

import json
from pathlib import Path

from recipe.common.observability.finalization_profile import build_finalization_profile


def test_profile_separates_overlapping_work_from_wall_time(tmp_path: Path) -> None:
    log_path = tmp_path / "driver.jsonl"
    events = (
        {
            "event": "governance.spool_batch.completed",
            "run_id": "profile-run",
            "message": (
                "rows=100 payload_bytes=1000 serialize_seconds=2.000 "
                "sqlite_execute_seconds=3.000 elapsed_seconds=6.000 "
                "sqlite_bytes=8000 wal_bytes=4000"
            ),
        },
        {
            "event": "governance.write_step.completed",
            "run_id": "profile-run",
            "operation": "part_encode_00000",
            "message": "elapsed_seconds=10.000 cpu_seconds=8.000",
        },
        {
            "event": "governance.write_step.completed",
            "run_id": "profile-run",
            "operation": "part_encode_00001",
            "message": "elapsed_seconds=10.000 cpu_seconds=8.000",
        },
        {
            "event": "writer.finalization.completed",
            "run_id": "profile-run",
            "message": "elapsed_seconds=12.000",
        },
        {
            "event": "checkpoint.result_shard_write",
            "run_id": "profile-run",
            "message": "rows_seconds=1.000 arrow_seconds=2.000 parquet_seconds=3.000",
        },
        {
            "event": "checkpoint.result_shard_drain",
            "run_id": "profile-run",
            "message": "wait_seconds=0.500 write_seconds=6.000 total_seconds=7.000",
        },
    )
    log_path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
    batch_path = tmp_path / "batch-ingestion.json"
    batch_path.write_text(json.dumps({"driver_peak_rss_bytes": 4096}))

    profile = build_finalization_profile(log_path, batch_path)

    assert profile["run_id"] == "profile-run"
    assert profile["driver_peak_rss_bytes"] == 4096
    assert profile["operations"]["governance.write_step.completed:part_encode"] == {
        "count": 2,
        "elapsed_seconds": 20.0,
        "cpu_seconds": 16.0,
    }
    assert profile["operations"]["writer.finalization.completed"]["elapsed_seconds"] == 12.0
    assert profile["operations"]["governance.spool_batch.completed"]["peak_wal_bytes"] == 4000
    assert profile["operations"]["checkpoint.result_shard_write"]["arrow_seconds"] == 2.0
    assert profile["operations"]["checkpoint.result_shard_drain"]["wait_seconds"] == 0.5
