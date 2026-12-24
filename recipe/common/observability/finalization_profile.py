"""Aggregate bounded finalization timings from the Driver operational log."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_NUMBER = re.compile(r"([a-z_]+)=([0-9.]+)")
_PROFILE_EVENTS = {
    "source_plan.completed",
    "checkpoint.result_shard_drain",
    "checkpoint.result_shard_write",
    "checkpoint.result_stream.completed",
    "governance.spool_batch.completed",
    "governance.coverage.completed",
    "governance.part_ranges.completed",
    "governance.write_step.completed",
    "governance.publication.completed",
    "governance.publication_queue.admitted",
    "governance.preseal_queue.admitted",
    "catalog.project_shard.completed",
    "catalog.shard_plan.completed",
    "catalog.publication_step.completed",
    "catalog.publication.completed",
    "writer.finalization.completed",
    "runtime.finalization_step.completed",
}


def build_finalization_profile(log_path: Path, batch_report_path: Path) -> dict[str, Any]:
    """Summarize cumulative work without treating overlapping timers as wall time."""

    groups: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[str, int] = defaultdict(int)
    slow_datasets: list[tuple[float, str]] = []
    run_id: str | None = None
    for line in log_path.open(encoding="utf-8"):
        event = json.loads(line)
        name = event.get("event")
        if name not in _PROFILE_EVENTS:
            continue
        run_id = event.get("run_id") or run_id
        message = event.get("message", "")
        operation = event.get("operation")
        if name == "governance.write_step.completed" and isinstance(operation, str):
            operation = re.sub(r"_\d{5}$", "", operation)
        group = f"{name}:{operation}" if operation else str(name)
        counts[group] += 1
        values = {key: float(value) for key, value in _NUMBER.findall(message)}
        for key, value in values.items():
            if key.endswith("_seconds") or key in {
                "rows",
                "bytes",
                "payload_bytes",
                "encoded_bytes",
                "parts",
                "datasets",
                "shards",
            }:
                groups[group][key] += value
            elif key in {"sqlite_bytes", "wal_bytes", "active_datasets", "active_parts"}:
                groups[group][f"peak_{key}"] = max(groups[group][f"peak_{key}"], value)
        if name == "governance.spool_batch.completed":
            groups[group]["peak_sqlite_and_wal_bytes"] = max(
                groups[group]["peak_sqlite_and_wal_bytes"],
                values.get("sqlite_bytes", 0.0) + values.get("wal_bytes", 0.0),
            )
        if name == "governance.publication.completed":
            match = re.search(r"dataset_uri=(\S+)", message)
            if match is not None:
                slow_datasets.append((values.get("elapsed_seconds", 0.0), match.group(1)))
    batch_report = (
        json.loads(batch_report_path.read_text(encoding="utf-8"))
        if batch_report_path.exists()
        else {}
    )
    resource_reports = {}
    for name in ("transfer-budget", "publication-queue", "dataset-window", "plan-preparation"):
        path = batch_report_path.parent / f"{name}.json"
        if path.exists():
            resource_reports[name] = json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": "finalization-profile/v1",
        "run_id": run_id,
        "timer_semantics": (
            "operation sums may overlap; writer.finalization and catalog.publication "
            "elapsed_seconds are phase wall time"
        ),
        "operations": {
            group: {"count": counts[group], **values} for group, values in sorted(groups.items())
        },
        "slow_governance_datasets": [
            {"dataset_uri": uri, "elapsed_seconds": elapsed}
            for elapsed, uri in sorted(slow_datasets, reverse=True)[:10]
        ],
        "driver_peak_rss_bytes": batch_report.get("driver_peak_rss_bytes"),
        "resource_reports": resource_reports,
    }
