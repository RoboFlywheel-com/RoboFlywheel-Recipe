from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe.cli.diagnose import main
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import write_status_snapshot
from recipe.common.observability.diagnostics.models import (
    CodePointer,
    CodePointerRole,
    DiagnosticCompleteness,
    DiagnosticReference,
    DiagnosticScope,
    DiagnosticSliceManifest,
    DiagnosticTimeWindow,
)
from recipe.common.observability.diagnostics.report_models import (
    DiagnosisHypothesis,
    DiagnosisReport,
    LocatedFailurePoint,
)
from recipe.common.observability.status.models import (
    RUN_STATUS_SCHEMA_VERSION,
    RunAttention,
    RunErrorSummary,
    RunHealth,
    RunOutcome,
    RunPhase,
    RunProgress,
    RunStatusSnapshot,
)


def _write_status(tmp_path: Path) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    write_status_snapshot(
        paths.status_file,
        RunStatusSnapshot(
            schema_version=RUN_STATUS_SCHEMA_VERSION,
            run_id="run-1",
            phase=RunPhase.EXECUTING,
            outcome=RunOutcome.RUNNING,
            health=RunHealth.HEALTHY,
            started_at="2026-09-09T10:00:00.000Z",
            updated_at="2026-09-09T10:01:00.000Z",
            last_progress_at="2026-09-09T10:00:50.000Z",
            completed_at=None,
            current_stage="quality",
            progress=RunProgress(),
            errors=RunErrorSummary(),
            attention=RunAttention(),
        ),
    )


def test_curator_diagnose_locate_emits_versioned_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_status(tmp_path)

    assert (
        main(
            [
                "locate",
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "diagnostic-slice/v1"
    assert payload["run_id"] == "run-1"
    assert payload["completeness"] == "insufficient"
    assert payload["scope"]["stages"] == ["quality"]


def test_curator_diagnose_locate_human_summary_and_failures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_status(tmp_path)

    assert main(["locate", "--run-id", "run-1", "--run-root", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "completeness=insufficient" in output
    assert "diagnostic_slice_digest=sha256:" in output
    assert "recommended_query=recipe-logs --run-id run-1" in output

    assert main(["locate", "--run-id", "missing", "--run-root", str(tmp_path)]) == 1
    assert "no diagnostic inputs are available" in capsys.readouterr().err

    assert main(["locate", "--run-id", "run-1", "--max-log-records", "0"]) == 1
    assert "max_log_records must be a positive integer" in capsys.readouterr().err


_CODE_IDENTITY = "sha256:" + "a" * 64


def _diagnostic_slice() -> DiagnosticSliceManifest:
    return DiagnosticSliceManifest(
        run_id="run-1",
        incident_id="incident-1",
        generated_at="2026-09-09T12:00:00.000Z",
        selection_reason="terminal failure",
        scope=DiagnosticScope(stages=("quality",), episode_count=1),
        time_window=DiagnosticTimeWindow(
            start="2026-09-09T11:59:30.000Z",
            end="2026-09-09T12:00:30.000Z",
            basis="error_occurred_at",
            clock_uncertainty=0.0,
        ),
        completeness=DiagnosticCompleteness.PARTIAL,
        error_refs=(
            DiagnosticReference(
                reference_id="error:1",
                source="errors.jsonl",
                locator="line:1",
                checksum="sha256:" + "b" * 64,
            ),
        ),
        code_identity=DiagnosticReference(
            reference_id="code:runtime",
            source="runtime",
            locator="git",
            identity=_CODE_IDENTITY,
        ),
    )


def _diagnosis_report(slice_manifest: DiagnosticSliceManifest) -> DiagnosisReport:
    pointer = CodePointer(
        role=CodePointerRole.SYMPTOM_FRAME,
        source_file="recipe/pipeline/runtime.py",
        source_function="run",
        source_line=100,
        project_code=True,
        code_identity=_CODE_IDENTITY,
        reference_ids=("error:1",),
    )
    return DiagnosisReport(
        diagnosis_id="diagnosis-1",
        run_id="run-1",
        incident_id="incident-1",
        created_at="2026-09-09T12:01:00.000Z",
        diagnostic_slice_digest=slice_manifest.content_digest(),
        summary="The operator raised while processing one Episode.",
        located_failure_point=LocatedFailurePoint(symptom_location=pointer),
        ranked_hypotheses=(
            DiagnosisHypothesis(
                statement="The input violated an operator assumption.",
                confidence=0.75,
                evidence_refs=("error:1",),
            ),
        ),
        missing_evidence=(),
        recommended_next_steps=("Inspect the selected Episode.",),
        agent_identity="external-agent",
        model_identity="unavailable",
        tool_version="recipe-diagnose/0.1",
        runtime_code_identity=_CODE_IDENTITY,
    )


def _write_diagnosis_inputs(tmp_path: Path) -> tuple[Path, Path]:
    slice_manifest = _diagnostic_slice()
    report = _diagnosis_report(slice_manifest)
    slice_path = tmp_path / "slice.json"
    report_path = tmp_path / "report.json"
    slice_path.write_text(json.dumps(slice_manifest.to_dict()), encoding="utf-8")
    report_path.write_text(json.dumps(report.to_dict()), encoding="utf-8")
    return slice_path, report_path


def test_curator_diagnose_record_writes_advisory_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_status(tmp_path)
    slice_path, report_path = _write_diagnosis_inputs(tmp_path)

    assert (
        main(
            [
                "record",
                "--slice-manifest",
                str(slice_path),
                "--report",
                str(report_path),
                "--run-root",
                str(tmp_path),
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "diagnosis_id=diagnosis-1" in output
    assert "diagnosis-report.json" in output
    assert "slice-manifest.json" in output
    assert "authoritative=false" in output
    assert "status=advisory" in output


def test_curator_diagnose_record_rejects_invalid_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_status(tmp_path)
    slice_path, report_path = _write_diagnosis_inputs(tmp_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["diagnostic_slice_digest"] = "sha256:" + "0" * 64
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        main(
            [
                "record",
                "--slice-manifest",
                str(slice_path),
                "--report",
                str(report_path),
                "--run-root",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "diagnostic_slice_digest mismatch" in capsys.readouterr().err


def test_curator_diagnose_record_does_not_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_status(tmp_path)
    slice_path, report_path = _write_diagnosis_inputs(tmp_path)
    argv = [
        "record",
        "--slice-manifest",
        str(slice_path),
        "--report",
        str(report_path),
        "--run-root",
        str(tmp_path),
    ]

    assert main(argv) == 0
    capsys.readouterr()
    assert main(argv) == 1
    assert "cannot be overwritten" in capsys.readouterr().err


def test_curator_diagnose_inspect_reports_disabled_without_side_effects(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)

    assert main(["inspect", "--run-id", "run-1", "--run-root", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "run_id=run-1" in output
    assert "evidence_state=disabled" in output
    assert "detailed_evidence_enabled=false" in output
    assert "missing=evidence_not_enabled" in output
    assert not (paths.directory / "evidence").exists()


def test_curator_diagnose_inspect_emits_complete_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

    from recipe.common.observability.evidence.config import EvidenceConfig
    from recipe.common.observability.evidence.paths import resolve_evidence_paths
    from recipe.common.observability.evidence.recorder import create_run_evidence_recorder

    evidence_paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(
        run_id="run-1", paths=evidence_paths, config=EvidenceConfig()
    )
    assert recorder is not None
    recorder.start(_manifest())
    recorder.finish(_summary())

    assert (
        main(
            [
                "inspect",
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == "run-1"
    assert payload["state"] == "complete"
    assert payload["missing"] == []
    assert payload["checksum_failures"] == []


def test_curator_diagnose_inspect_returns_failure_for_corrupt_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

    from recipe.common.observability.evidence.config import EvidenceConfig
    from recipe.common.observability.evidence.paths import resolve_evidence_paths
    from recipe.common.observability.evidence.recorder import create_run_evidence_recorder

    evidence_paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(
        run_id="run-1", paths=evidence_paths, config=EvidenceConfig()
    )
    assert recorder is not None
    recorder.start(_manifest())
    recorder.finish(_summary())
    evidence_paths.run_summary_file.write_text('{"tampered": true}', encoding="utf-8")

    assert main(["inspect", "--run-id", "run-1", "--run-root", str(tmp_path)]) == 1

    output = capsys.readouterr().out
    assert "evidence_state=corrupt" in output
    assert "checksum_failures=run-summary.json:checksum" in output


def test_curator_diagnose_compare_emits_identity_first_and_json_deltas(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from dataclasses import replace

    from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

    from recipe.common.observability.evidence.config import EvidenceConfig
    from recipe.common.observability.evidence.paths import resolve_evidence_paths
    from recipe.common.observability.evidence.recorder import create_run_evidence_recorder
    from recipe.common.observability.evidence.run_models import StageRunSummary

    for run_id, throughput in (("baseline", 2.0), ("candidate", 4.0)):
        evidence_paths = resolve_evidence_paths(
            resolve_run_control_paths(run_id, run_root=tmp_path)
        )
        recorder = create_run_evidence_recorder(
            run_id=run_id, paths=evidence_paths, config=EvidenceConfig()
        )
        assert recorder is not None
        recorder.start(replace(_manifest(), run_id=run_id))
        recorder.finish(
            replace(
                _summary(),
                run_id=run_id,
                stages=(
                    StageRunSummary(
                        stage_name="reader",
                        input_count=10,
                        output_count=10,
                        processed_count=10,
                        failed_count=0,
                        skipped_count=0,
                        retry_count=0,
                        wall_time_seconds=10 / throughput,
                        throughput_per_second=throughput,
                        effective_parallelism_high_watermark=2,
                        in_flight_high_watermark=4,
                    ),
                ),
            )
        )

    args = [
        "compare",
        "--baseline-run",
        "baseline",
        "--candidate-run",
        "candidate",
        "--run-root",
        str(tmp_path),
    ]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert output.index("identity_compatible=true") < output.index("stage_delta_count=")

    assert main([*args, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "run-evidence-comparison/v1"
    throughput_delta = next(
        item for item in payload["stage_deltas"] if item["metric"] == "throughput_per_second"
    )
    assert throughput_delta["ratio"] == 2.0


def test_curator_diagnose_compare_rejects_missing_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "compare",
                "--baseline-run",
                "baseline",
                "--candidate-run",
                "candidate",
                "--run-root",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "baseline Run has evidence disabled" in capsys.readouterr().err


def test_curator_diagnose_slice_emits_nonreplayable_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.govern.observability.test_repro_manifest import _evidence

    paths = _evidence(tmp_path)

    assert (
        main(
            [
                "slice",
                "--run-id",
                "run-1",
                "--incident-id",
                "incident-1",
                "--run-root",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["replayable"] is False
    assert payload["incident_id"] == "incident-1"
    assert paths.incident("incident-1").repro_manifest_file.is_file()


def test_curator_diagnose_slice_with_recipe_writes_replayable_copy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.govern.observability.test_repro_manifest import _evidence, _recipe

    recipe = _recipe()
    recipe_path = tmp_path / "recipe.yaml"
    recipe.to_yaml(recipe_path)
    _evidence(tmp_path, with_episode=True, recipe=recipe)
    output = tmp_path / "exports" / "repro.json"

    assert (
        main(
            [
                "slice",
                "--run-id",
                "run-1",
                "--incident-id",
                "incident-1",
                "--run-root",
                str(tmp_path),
                "--recipe",
                str(recipe_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    assert "replayable=true" in capsys.readouterr().out
    assert json.loads(output.read_text())["replayable"] is True


def test_curator_diagnose_snapshot_freezes_ring_and_emits_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.common.observability.test_manual_snapshot import _started_run

    _started_run(tmp_path)

    assert (
        main(
            [
                "snapshot",
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--incident-id",
                "manual-cli",
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "manual-evidence-snapshot/v1"
    assert payload["incident_id"] == "manual-cli"
    assert payload["sample_count"] >= 2
    assert payload["run_bundle_indexed"] is False


def test_curator_diagnose_snapshot_reports_disabled_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "snapshot",
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "evidence may be disabled" in capsys.readouterr().err


def test_curator_diagnose_collect_creates_tar_gz_and_emits_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import tarfile

    from tests.unit.common.observability.test_evidence_collection import _complete_evidence

    _complete_evidence(tmp_path)
    output = tmp_path / "exports" / "run-1.tar.gz"

    assert (
        main(
            [
                "collect",
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--output",
                str(output),
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "evidence-archive/v1"
    assert payload["run_id"] == "run-1"
    assert payload["evidence_state"] == "complete"
    assert payload["output"] == str(output.resolve())
    assert payload["file_count"] >= 3
    assert payload["source_bytes"] > 0
    assert payload["archive_bytes"] == output.stat().st_size
    assert payload["archive_checksum"].startswith("sha256:")
    with tarfile.open(output, mode="r:gz") as archive:
        assert "evidence/bundle-manifest.json" in archive.getnames()


def test_curator_diagnose_collect_reports_existing_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.common.observability.test_evidence_collection import _complete_evidence

    _complete_evidence(tmp_path)
    output = tmp_path / "run-1.tar.gz"
    output.write_bytes(b"existing")

    assert (
        main(
            [
                "collect",
                "--run-id",
                "run-1",
                "--run-root",
                str(tmp_path),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == b"existing"
