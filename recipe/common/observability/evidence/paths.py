"""Deterministic paths for bounded Run evidence artifacts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from recipe.common.observability.common.paths import RunControlPaths

_INCIDENT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


@dataclass(frozen=True, slots=True)
class EvidencePaths:
    directory: Path
    run_manifest_file: Path
    storage_qualification_file: Path
    run_summary_file: Path
    recent_directory: Path
    incidents_directory: Path
    bundle_manifest_file: Path

    def incident(self, incident_id: str) -> IncidentEvidencePaths:
        _validate_incident_id(incident_id)
        directory = self.incidents_directory / incident_id
        return IncidentEvidencePaths(
            directory=directory,
            incident_file=directory / "incident.json",
            event_window_file=directory / "event-window.jsonl",
            resource_window_file=directory / "resource-window.jsonl",
            log_index_file=directory / "log-index.json",
            repro_manifest_file=directory / "repro-manifest.json",
            bundle_manifest_file=directory / "bundle-manifest.json",
        )


@dataclass(frozen=True, slots=True)
class IncidentEvidencePaths:
    directory: Path
    incident_file: Path
    event_window_file: Path
    resource_window_file: Path
    log_index_file: Path
    repro_manifest_file: Path
    bundle_manifest_file: Path


def resolve_evidence_paths(run_paths: RunControlPaths) -> EvidencePaths:
    directory = run_paths.directory / "evidence"
    return EvidencePaths(
        directory=directory,
        run_manifest_file=directory / "run-manifest.json",
        storage_qualification_file=directory / "storage-qualification.json",
        run_summary_file=directory / "run-summary.json",
        recent_directory=directory / "recent",
        incidents_directory=directory / "incidents",
        bundle_manifest_file=directory / "bundle-manifest.json",
    )


def _validate_incident_id(incident_id: str) -> None:
    if not isinstance(incident_id, str) or not _INCIDENT_ID_PATTERN.fullmatch(incident_id):
        raise ValueError(
            "incident_id must contain only letters, digits, dot, underscore, or hyphen"
        )
    if incident_id in {".", ".."}:
        raise ValueError("incident_id cannot be a relative path segment")
