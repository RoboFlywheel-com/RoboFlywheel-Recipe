from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from recipe.common.observability.logging.index import (
    build_driver_log_manifest,
    load_log_manifest,
    write_log_manifest,
)
from recipe.common.observability.logging.manifest import LogAvailability
from recipe.common.observability.logging.setup import OperationalLoggingHealth


def _line(sequence: int, observed_at: str) -> bytes:
    return (json.dumps({"sequence": sequence, "observed_at": observed_at}) + "\n").encode()


def test_build_driver_log_manifest_indexes_rotations_ranges_and_checksums(
    tmp_path: Path,
) -> None:
    logs = tmp_path / "run" / "logs"
    logs.mkdir(parents=True)
    driver = logs / "driver.jsonl"
    oldest = _line(1, "2026-09-09T10:00:00.000Z")
    current = _line(2, "2026-09-09T10:01:00.000Z") + _line(3, "2026-09-09T10:02:00.000Z")
    (logs / "driver.jsonl.1").write_bytes(oldest)
    driver.write_bytes(current)

    manifest = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=driver,
        health=OperationalLoggingHealth(False, 0, None),
        clock=lambda: datetime(2026, 9, 9, 10, 3, tzinfo=timezone.utc),
    )

    assert [source.rotation_index for source in manifest.sources] == [1, 0]
    assert manifest.sources[0].sequence_start == 1
    assert manifest.sources[1].sequence_end == 3
    assert manifest.sources[1].byte_end == len(current)
    assert manifest.sources[1].checksum == f"sha256:{hashlib.sha256(current).hexdigest()}"
    assert manifest.sources[1].path_or_backend == "logs/driver.jsonl"

    path = logs / "manifest.json"
    write_log_manifest(path, manifest)
    assert load_log_manifest(path) == manifest


def test_build_driver_log_manifest_marks_missing_degraded_source_unavailable(
    tmp_path: Path,
) -> None:
    manifest = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=tmp_path / "run" / "logs" / "driver.jsonl",
        health=OperationalLoggingHealth(True, 2, "PermissionError"),
    )

    assert manifest.logging_degraded
    assert manifest.dropped_records == 2
    assert len(manifest.sources) == 1
    pointer = manifest.sources[0]
    assert pointer.availability is LogAvailability.UNAVAILABLE
    assert "2 dropped" in (pointer.unavailable_reason or "")
    assert pointer.byte_start is None


def test_build_log_manifest_indexes_bounded_ray_worker_and_raylet_logs(tmp_path: Path) -> None:
    from recipe.common.observability.logging.index import ray_log_sources

    run = tmp_path / "run"
    logs = run / "logs"
    driver = logs / "driver.jsonl"
    logs.mkdir(parents=True)
    driver.write_bytes(_line(1, "2026-09-09T10:00:00.000Z"))
    ray_root = logs / "ray"
    ray_logs = ray_root / "session_2026-09-09_10-00-00" / "logs"
    ray_logs.mkdir(parents=True)
    (ray_root / "cluster.log").write_text("cluster", encoding="utf-8")
    worker = ray_logs / "worker-abc123-job-4567.out"
    worker.write_text("worker warning", encoding="utf-8")
    (ray_logs / "raylet.err").write_text("raylet error", encoding="utf-8")
    (ray_logs / "ignored.log").write_text("ignored", encoding="utf-8")

    manifest = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=driver,
        health=OperationalLoggingHealth(False, 0, None),
        external_sources=ray_log_sources(ray_root),
    )

    assert [pointer.source for pointer in manifest.sources] == [
        "driver",
        "ray.cluster",
        "ray.raylet",
        "ray.worker",
    ]
    worker_pointer = manifest.sources[-1]
    assert worker_pointer.path_or_backend.endswith("worker-abc123-job-4567.out")
    assert worker_pointer.worker_id == "abc123"
    assert worker_pointer.process_id == 4567
    assert worker_pointer.byte_end == len(b"worker warning")
    assert worker_pointer.checksum == f"sha256:{hashlib.sha256(b'worker warning').hexdigest()}"


def test_external_log_index_is_non_recursive_ignores_symlinks_and_reports_truncation(
    tmp_path: Path,
) -> None:
    from recipe.common.observability.logging.index import ExternalLogSource

    run = tmp_path / "run"
    logs = run / "logs"
    driver = logs / "driver.jsonl"
    external = logs / "external"
    nested = external / "nested"
    nested.mkdir(parents=True)
    driver.write_bytes(_line(1, "2026-09-09T10:00:00.000Z"))
    for index in range(3):
        (external / f"worker-{index}.out").write_text(str(index), encoding="utf-8")
    (nested / "worker-nested.out").write_text("nested", encoding="utf-8")
    (external / "worker-link.out").symlink_to(external / "worker-0.out")

    manifest = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=driver,
        health=OperationalLoggingHealth(False, 0, None),
        external_sources=(
            ExternalLogSource(
                source="ray",
                directory=external,
                patterns=("worker-*.out",),
                max_files=2,
                node_id="10.20.0.11",
                truncated_filenames=("worker-0.out",),
            ),
        ),
    )

    external_pointers = manifest.sources[1:]
    assert [pointer.path_or_backend for pointer in external_pointers[:2]] == [
        "logs/external/worker-0.out",
        "logs/external/worker-1.out",
    ]
    assert external_pointers[-1].source == "ray.index"
    assert all(pointer.node_id == "10.20.0.11" for pointer in external_pointers)
    assert external_pointers[0].truncated is True
    assert external_pointers[1].truncated is False
    assert external_pointers[-1].availability is LogAvailability.UNAVAILABLE
    assert external_pointers[-1].truncated is True
    assert "selected 2 of 3" in (external_pointers[-1].unavailable_reason or "")


def test_missing_explicit_ray_directory_is_recorded_as_unavailable(tmp_path: Path) -> None:
    from recipe.common.observability.logging.index import ray_log_sources

    driver = tmp_path / "run" / "logs" / "driver.jsonl"
    driver.parent.mkdir(parents=True)
    driver.write_bytes(_line(1, "2026-09-09T10:00:00.000Z"))

    manifest = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=driver,
        health=OperationalLoggingHealth(False, 0, None),
        external_sources=ray_log_sources(tmp_path / "missing-ray"),
    )

    assert len(manifest.sources) == 3
    assert all(
        pointer.availability is LogAvailability.UNAVAILABLE for pointer in manifest.sources[1:]
    )
    assert {pointer.source for pointer in manifest.sources[1:]} == {"ray", "ray.cluster"}
