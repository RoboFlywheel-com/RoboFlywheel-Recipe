"""Validated append-only persistence for advisory diagnosis reports."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.diagnostics.models import CodePointer, DiagnosticSliceManifest
from recipe.common.observability.diagnostics.report_models import DiagnosisReport

_DIAGNOSIS_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


@dataclass(frozen=True, slots=True)
class RecordedDiagnosisPaths:
    directory: Path
    slice_manifest_file: Path
    diagnosis_report_file: Path


def load_diagnostic_slice(path: Path) -> DiagnosticSliceManifest:
    return DiagnosticSliceManifest.from_dict(_load_json_object(path, "diagnostic slice"))


def load_diagnosis_report(path: Path) -> DiagnosisReport:
    return DiagnosisReport.from_dict(_load_json_object(path, "diagnosis report"))


def record_diagnosis(
    *,
    slice_manifest: DiagnosticSliceManifest,
    report: DiagnosisReport,
    paths: RunControlPaths,
) -> RecordedDiagnosisPaths:
    """Validate and append one immutable advisory diagnosis directory."""

    validate_diagnosis_report(slice_manifest=slice_manifest, report=report)
    if not paths.directory.is_dir():
        raise ValueError(f"run control directory does not exist: {paths.directory}")
    diagnosis_root = paths.directory / "diagnosis"
    if diagnosis_root.is_symlink():
        raise ValueError("diagnosis directory must not be a symbolic link")
    diagnosis_root.mkdir(parents=True, exist_ok=True)
    if diagnosis_root.resolve() != paths.directory.resolve() / "diagnosis":
        raise ValueError("diagnosis directory must remain inside the run control directory")
    target = diagnosis_root / report.diagnosis_id
    try:
        target.mkdir()
    except FileExistsError as error:
        raise ValueError(
            f"diagnosis already exists and cannot be overwritten: {report.diagnosis_id}"
        ) from error

    report_file = target / "diagnosis-report.json"
    slice_file = target / "slice-manifest.json"
    write_json_object_atomic(report_file, report.to_dict())
    # The slice manifest is the completion marker and is intentionally published last.
    write_json_object_atomic(slice_file, slice_manifest.to_dict())
    return RecordedDiagnosisPaths(
        directory=target,
        slice_manifest_file=slice_file,
        diagnosis_report_file=report_file,
    )


def validate_diagnosis_report(
    *,
    slice_manifest: DiagnosticSliceManifest,
    report: DiagnosisReport,
) -> None:
    if not _DIAGNOSIS_ID_PATTERN.fullmatch(report.diagnosis_id):
        raise ValueError(
            "diagnosis_id must contain only letters, digits, dot, underscore, or hyphen"
        )
    if report.diagnosis_id in {".", ".."}:
        raise ValueError("diagnosis_id cannot be a relative path segment")
    if report.run_id != slice_manifest.run_id:
        raise ValueError(
            f"diagnosis run_id mismatch: expected {slice_manifest.run_id!r}, "
            f"found {report.run_id!r}"
        )
    if report.incident_id != slice_manifest.incident_id:
        raise ValueError("diagnosis incident_id must match the diagnostic slice incident_id")
    expected_digest = slice_manifest.content_digest()
    if report.diagnostic_slice_digest != expected_digest:
        raise ValueError(
            "diagnostic_slice_digest mismatch: "
            f"expected {expected_digest!r}, found {report.diagnostic_slice_digest!r}"
        )

    expected_code_identity = (
        slice_manifest.code_identity.identity
        if slice_manifest.code_identity is not None
        and slice_manifest.code_identity.identity is not None
        else "unavailable"
    )
    if report.runtime_code_identity != expected_code_identity:
        raise ValueError("runtime_code_identity must match the diagnostic slice code identity")

    known_references = {
        reference.reference_id
        for reference in (
            slice_manifest.status_refs
            + slice_manifest.error_refs
            + slice_manifest.event_refs
            + slice_manifest.evidence_refs
        )
    }
    if slice_manifest.code_identity is not None:
        known_references.add(slice_manifest.code_identity.reference_id)
    used_references = {
        reference
        for hypothesis in report.ranked_hypotheses
        for reference in hypothesis.evidence_refs + hypothesis.counter_evidence_refs
    }
    for pointer in _report_code_pointers(report):
        used_references.update(pointer.reference_ids)
        _validate_repository_path(pointer.source_file)
        if (
            pointer.code_identity is not None
            and pointer.code_identity != report.runtime_code_identity
        ):
            raise ValueError("report code pointer identity must match runtime_code_identity")
    for pointer in slice_manifest.code_pointers:
        _validate_repository_path(pointer.source_file)
    unknown = sorted(used_references - known_references)
    if unknown:
        raise ValueError(f"diagnosis report contains unknown evidence refs: {', '.join(unknown)}")


def _report_code_pointers(report: DiagnosisReport) -> tuple[CodePointer, ...]:
    location = report.located_failure_point
    pointers = list(location.candidate_origin_locations)
    if location.symptom_location is not None:
        pointers.append(location.symptom_location)
    return tuple(pointers)


def _validate_repository_path(value: str) -> None:
    if "\\" in value:
        raise ValueError("code pointer source_file must use a repository-relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("code pointer source_file must use a repository-relative POSIX path")


def _load_json_object(path: Path, description: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {description} {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must contain one JSON object: {path}")
    return cast(Mapping[str, object], value)
