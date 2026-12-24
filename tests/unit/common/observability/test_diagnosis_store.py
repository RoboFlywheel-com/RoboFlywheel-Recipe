from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import recipe.common.observability.diagnostics.store as diagnosis_store
from recipe.common.observability.common.paths import resolve_run_control_paths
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

_CODE_IDENTITY = "sha256:" + "a" * 64


def _pointer(
    *,
    source_file: str = "recipe/pipeline/runtime.py",
    reference_ids: tuple[str, ...] = ("error:1",),
) -> CodePointer:
    return CodePointer(
        role=CodePointerRole.SYMPTOM_FRAME,
        source_file=source_file,
        source_function="run",
        source_line=100,
        project_code=True,
        code_identity=_CODE_IDENTITY,
        reference_ids=reference_ids,
    )


def _slice(*, code_pointers: tuple[CodePointer, ...] | None = None) -> DiagnosticSliceManifest:
    return DiagnosticSliceManifest(
        run_id="run-1",
        incident_id="incident-1",
        generated_at="2026-09-09T12:00:00.000Z",
        selection_reason="terminal failure",
        scope=DiagnosticScope(
            stages=("quality",),
            tasks=("task-1",),
            attempts=(1,),
            episode_count=1,
            episode_uid_sample=("episode-1",),
        ),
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
        code_pointers=(_pointer(),) if code_pointers is None else code_pointers,
    )


def _report(slice_manifest: DiagnosticSliceManifest) -> DiagnosisReport:
    return DiagnosisReport(
        diagnosis_id="diagnosis-1",
        run_id=slice_manifest.run_id,
        incident_id=slice_manifest.incident_id,
        created_at="2026-09-09T12:01:00.000Z",
        diagnostic_slice_digest=slice_manifest.content_digest(),
        summary="The operator raised while processing one Episode.",
        located_failure_point=LocatedFailurePoint(
            symptom_location=_pointer(),
            stage_name="quality",
            task_id="task-1",
            attempt=1,
        ),
        ranked_hypotheses=(
            DiagnosisHypothesis(
                statement="The input violated an operator assumption.",
                confidence=0.75,
                evidence_refs=("error:1",),
            ),
        ),
        missing_evidence=("resource_samples",),
        recommended_next_steps=("Inspect the selected Episode.",),
        agent_identity="external-agent",
        model_identity="unavailable",
        tool_version="recipe-diagnose/0.1",
        runtime_code_identity=_CODE_IDENTITY,
    )


def _existing_paths(tmp_path: Path):
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    paths.directory.mkdir(parents=True)
    return paths


def test_record_diagnosis_writes_reloadable_append_only_pair(tmp_path: Path) -> None:
    paths = _existing_paths(tmp_path)
    slice_manifest = _slice()
    report = _report(slice_manifest)

    recorded = diagnosis_store.record_diagnosis(
        slice_manifest=slice_manifest,
        report=report,
        paths=paths,
    )

    assert recorded.directory == paths.directory / "diagnosis" / "diagnosis-1"
    assert diagnosis_store.load_diagnosis_report(recorded.diagnosis_report_file) == report
    assert diagnosis_store.load_diagnostic_slice(recorded.slice_manifest_file) == slice_manifest


def test_record_diagnosis_publishes_slice_completion_marker_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _existing_paths(tmp_path)
    slice_manifest = _slice()
    report = _report(slice_manifest)
    writes: list[str] = []

    def capture_write(path: Path, value: object) -> None:
        del value
        writes.append(path.name)

    monkeypatch.setattr(diagnosis_store, "write_json_object_atomic", capture_write)

    diagnosis_store.record_diagnosis(
        slice_manifest=slice_manifest,
        report=report,
        paths=paths,
    )

    assert writes == ["diagnosis-report.json", "slice-manifest.json"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"diagnostic_slice_digest": "sha256:" + "0" * 64}, "digest mismatch"),
        ({"run_id": "run-2"}, "run_id mismatch"),
        ({"incident_id": "incident-2"}, "incident_id must match"),
        ({"runtime_code_identity": "sha256:" + "c" * 64}, "code identity"),
    ],
)
def test_validate_diagnosis_report_rejects_identity_mismatches(
    change: dict[str, str],
    message: str,
) -> None:
    slice_manifest = _slice()
    report = replace(_report(slice_manifest), **change)

    with pytest.raises(ValueError, match=message):
        diagnosis_store.validate_diagnosis_report(
            slice_manifest=slice_manifest,
            report=report,
        )


def test_validate_diagnosis_report_rejects_unknown_evidence_reference() -> None:
    slice_manifest = _slice()
    report = replace(
        _report(slice_manifest),
        ranked_hypotheses=(
            DiagnosisHypothesis(
                statement="Unsupported guess.",
                confidence=0.2,
                evidence_refs=("outside-slice:1",),
            ),
        ),
    )

    with pytest.raises(ValueError, match="unknown evidence refs: outside-slice:1"):
        diagnosis_store.validate_diagnosis_report(
            slice_manifest=slice_manifest,
            report=report,
        )


@pytest.mark.parametrize("diagnosis_id", ["../escape", "/absolute", "bad/id", ".."])
def test_record_diagnosis_rejects_unsafe_diagnosis_id(
    tmp_path: Path,
    diagnosis_id: str,
) -> None:
    paths = _existing_paths(tmp_path)
    slice_manifest = _slice()
    report = replace(_report(slice_manifest), diagnosis_id=diagnosis_id)

    with pytest.raises(ValueError, match="diagnosis_id"):
        diagnosis_store.record_diagnosis(
            slice_manifest=slice_manifest,
            report=report,
            paths=paths,
        )


@pytest.mark.parametrize("source_file", ["/tmp/runtime.py", "../runtime.py", "recipe/../x.py"])
def test_validate_diagnosis_report_rejects_unsafe_report_code_pointer(
    source_file: str,
) -> None:
    slice_manifest = _slice()
    report = replace(
        _report(slice_manifest),
        located_failure_point=LocatedFailurePoint(
            symptom_location=_pointer(source_file=source_file),
        ),
    )

    with pytest.raises(ValueError, match="repository-relative POSIX path"):
        diagnosis_store.validate_diagnosis_report(
            slice_manifest=slice_manifest,
            report=report,
        )


def test_validate_diagnosis_report_rejects_unsafe_slice_code_pointer() -> None:
    slice_manifest = _slice(code_pointers=(_pointer(source_file="../runtime.py"),))
    report = _report(slice_manifest)

    with pytest.raises(ValueError, match="repository-relative POSIX path"):
        diagnosis_store.validate_diagnosis_report(
            slice_manifest=slice_manifest,
            report=report,
        )


def test_record_diagnosis_does_not_overwrite_existing_diagnosis(tmp_path: Path) -> None:
    paths = _existing_paths(tmp_path)
    slice_manifest = _slice()
    report = _report(slice_manifest)
    diagnosis_store.record_diagnosis(
        slice_manifest=slice_manifest,
        report=report,
        paths=paths,
    )

    with pytest.raises(ValueError, match="cannot be overwritten"):
        diagnosis_store.record_diagnosis(
            slice_manifest=slice_manifest,
            report=report,
            paths=paths,
        )


def test_record_diagnosis_requires_existing_run_control_directory(tmp_path: Path) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    slice_manifest = _slice()

    with pytest.raises(ValueError, match="run control directory does not exist"):
        diagnosis_store.record_diagnosis(
            slice_manifest=slice_manifest,
            report=_report(slice_manifest),
            paths=paths,
        )

    assert not paths.directory.exists()


def test_record_diagnosis_only_adds_files_below_diagnosis_directory(tmp_path: Path) -> None:
    paths = _existing_paths(tmp_path)
    protected = {
        paths.status_file: b"status sentinel\n",
        paths.errors_file: b"errors sentinel\n",
        paths.logs_directory / "driver.jsonl": b"log sentinel\n",
        paths.directory / "evidence" / "sample.json": b"evidence sentinel\n",
        paths.directory / "checkpoint" / "state.json": b"checkpoint sentinel\n",
    }
    for path, payload in protected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    slice_manifest = _slice()

    recorded = diagnosis_store.record_diagnosis(
        slice_manifest=slice_manifest,
        report=_report(slice_manifest),
        paths=paths,
    )

    assert all(path.read_bytes() == payload for path, payload in protected.items())
    assert recorded.directory.parent == paths.directory / "diagnosis"


def test_record_diagnosis_rejects_symlinked_diagnosis_directory(tmp_path: Path) -> None:
    paths = _existing_paths(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (paths.directory / "diagnosis").symlink_to(outside, target_is_directory=True)
    slice_manifest = _slice()

    with pytest.raises(ValueError, match="must not be a symbolic link"):
        diagnosis_store.record_diagnosis(
            slice_manifest=slice_manifest,
            report=_report(slice_manifest),
            paths=paths,
        )

    assert list(outside.iterdir()) == []
