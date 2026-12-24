from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe.cli.logs import main
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.logging.index import build_driver_log_manifest, write_log_manifest
from recipe.common.observability.logging.setup import OperationalLoggingHealth


def _record(
    sequence: int,
    *,
    run_id: str = "run-1",
    stage: str = "quality",
    task_id: str = "task-1",
    failure_signature: str | None = None,
    message: str | None = None,
) -> dict[str, object]:
    return {
        "schema_version": "operational-log/v1",
        "sequence": sequence,
        "observed_at": f"2026-09-09T10:00:{sequence:02d}.000Z",
        "level": "ERROR" if failure_signature else "INFO",
        "logger": "recipe.test",
        "message": message or f"record-{sequence}",
        "run_id": run_id,
        "stage_name": stage,
        "task_id": task_id,
        "failure_signature": failure_signature,
    }


def _write_jsonl(path: Path, *records: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def _output_records(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    output = capsys.readouterr().out
    return [json.loads(line) for line in output.splitlines()]


def test_logs_reads_manifest_and_filters_structured_fields(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    _write_jsonl(
        paths.driver_log_file,
        _record(1),
        _record(2, stage="export", task_id="task-2", failure_signature="sig-2"),
        _record(3, stage="export", task_id="task-3", failure_signature="sig-3"),
    )
    manifest = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=paths.driver_log_file,
        health=OperationalLoggingHealth(False, 0, None),
    )
    write_log_manifest(paths.log_manifest_file, manifest)

    assert (
        main(
            [
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--stage",
                "export",
                "--task-id",
                "task-2",
                "--failure-signature",
                "sig-2",
            ]
        )
        == 0
    )

    assert [record["sequence"] for record in _output_records(capsys)] == [2]


def test_logs_falls_back_to_rotations_and_applies_tail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    _write_jsonl(paths.logs_directory / "driver.jsonl.1", _record(1), _record(2))
    _write_jsonl(paths.driver_log_file, _record(3), _record(4))

    assert (
        main(
            [
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--tail",
                "2",
            ]
        )
        == 0
    )

    assert [record["sequence"] for record in _output_records(capsys)] == [3, 4]


def test_logs_scan_budget_prioritizes_newest_file_and_reports_truncation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    _write_jsonl(
        paths.logs_directory / "driver.jsonl.1",
        _record(1, message="old" * 200),
    )
    newest = _record(2, message="newest")
    _write_jsonl(paths.driver_log_file, newest)
    budget = paths.driver_log_file.stat().st_size

    assert (
        main(
            [
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--max-scan-bytes",
                str(budget),
            ]
        )
        == 0
    )

    captured = capsys.readouterr()
    assert [json.loads(line)["sequence"] for line in captured.out.splitlines()] == [2]
    assert f"scan truncated after {budget} bytes" in captured.err


def test_logs_rejects_manifest_path_traversal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    outside = tmp_path / "outside.jsonl"
    _write_jsonl(outside, _record(1))
    manifest_payload = {
        "schema_version": "log-manifest/v1",
        "run_id": "run-1",
        "generated_at": "2026-09-09T10:00:00.000Z",
        "logging_degraded": False,
        "dropped_records": 0,
        "sources": [
            {
                "schema_version": "log-pointer/v1",
                "source": "driver",
                "format": "operational-jsonl/v1",
                "path_or_backend": "../../../../outside.jsonl",
                "availability": "available",
                "node_id": None,
                "worker_id": None,
                "actor_id": None,
                "process_id": None,
                "timestamp_start": None,
                "timestamp_end": None,
                "sequence_start": None,
                "sequence_end": None,
                "byte_start": None,
                "byte_end": None,
                "checksum": None,
                "query": {},
                "unavailable_reason": None,
                "truncated": False,
                "rotation_index": None,
            }
        ],
    }
    paths.log_manifest_file.parent.mkdir(parents=True, exist_ok=True)
    paths.log_manifest_file.write_text(json.dumps(manifest_payload), encoding="utf-8")

    assert main(["--run-id", "run-1", "--run-root", str(tmp_path)]) == 1
    assert "outside the run control directory" in capsys.readouterr().err


def test_logs_rejects_manifest_for_another_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    _write_jsonl(paths.driver_log_file, _record(1))
    manifest = build_driver_log_manifest(
        run_id="another-run",
        driver_log_file=paths.driver_log_file,
        health=OperationalLoggingHealth(False, 0, None),
    )
    write_log_manifest(paths.log_manifest_file, manifest)

    assert main(["--run-id", "run-1", "--run-root", str(tmp_path)]) == 1
    assert "log manifest run_id mismatch" in capsys.readouterr().err


def test_logs_reports_missing_logs_and_invalid_arguments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--run-id", "missing", "--run-root", str(tmp_path)]) == 1
    assert "no Driver logs are available" in capsys.readouterr().err

    assert main(["--run-id", "run-1", "--tail", "0"]) == 2
    assert "--tail must be positive" in capsys.readouterr().err

    assert main(["--run-id", "run-1", "--max-scan-bytes", "0"]) == 2
    assert "--max-scan-bytes must be positive" in capsys.readouterr().err


def test_logs_rejects_non_local_run_root(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--run-id", "run-1", "--run-root", "oss://bucket/run"]) == 1
    assert "run control root must be a local or POSIX path" in capsys.readouterr().err
