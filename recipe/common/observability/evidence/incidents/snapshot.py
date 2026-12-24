"""Manual freezing of an already-persisted Run evidence ring."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from recipe.common.core.errors import CuratorError
from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.storage import load_status_snapshot
from recipe.common.observability.evidence.incidents.models import (
    IncidentRecord,
    IncidentSeverity,
    LoadEvidence,
    TopologyEvidence,
    build_failure_signature,
)
from recipe.common.observability.evidence.incidents.store import (
    freeze_incident_bundle,
    index_incident_in_run_bundle,
)
from recipe.common.observability.evidence.models import EvidenceBundleManifest
from recipe.common.observability.evidence.paths import EvidencePaths
from recipe.common.observability.evidence.ring import AtomicEvidenceRing
from recipe.common.observability.evidence.run_models import RunEvidenceManifest

MANUAL_SNAPSHOT_SCHEMA_VERSION = "manual-evidence-snapshot/v1"
MAX_MANUAL_SNAPSHOT_WINDOW_BYTES = 64 * 1024 * 1024
MAX_MANUAL_SNAPSHOTS_PER_RUN = 16


class ManualSnapshotError(CuratorError):
    """Raised when a persisted evidence ring cannot be frozen safely."""


@dataclass(frozen=True, slots=True)
class ManualSnapshotResult:
    run_id: str
    incident_id: str
    captured_at: str
    incident_directory: Path
    incident_manifest: EvidenceBundleManifest
    run_bundle_indexed: bool
    schema_version: str = MANUAL_SNAPSHOT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "incident_id": self.incident_id,
            "captured_at": self.captured_at,
            "incident_directory": str(self.incident_directory),
            "completeness": self.incident_manifest.completeness.value,
            "sample_count": self.incident_manifest.sample_count,
            "truncated_fields": self.incident_manifest.truncated_fields,
            "missing": list(self.incident_manifest.missing),
            "run_bundle_indexed": self.run_bundle_indexed,
        }


def snapshot_run_evidence(
    *,
    run_id: str,
    run_paths: RunControlPaths,
    evidence_paths: EvidencePaths,
    incident_id: str | None = None,
    captured_at: str | None = None,
    max_window_bytes: int = MAX_MANUAL_SNAPSHOT_WINDOW_BYTES,
) -> ManualSnapshotResult:
    """Freeze trusted on-disk ring slots without depending on Runtime process memory."""

    if not isinstance(max_window_bytes, int) or isinstance(max_window_bytes, bool):
        raise TypeError("max_window_bytes must be an integer")
    if max_window_bytes <= 0 or max_window_bytes > MAX_MANUAL_SNAPSHOT_WINDOW_BYTES:
        raise ValueError(f"max_window_bytes must be > 0 and <= {MAX_MANUAL_SNAPSHOT_WINDOW_BYTES}")
    _validate_run_manifest(run_id, evidence_paths.run_manifest_file)
    ring = _load_persisted_ring(evidence_paths)
    snapshot_at = captured_at or _utc_now()
    stage_name, status_missing = _load_current_stage(run_id, run_paths)
    selected_incident_id = incident_id or _new_incident_id(snapshot_at)
    incident_paths = evidence_paths.incident(selected_incident_id)
    _reserve_incident_directory(evidence_paths, incident_paths.directory)

    signature_stage = stage_name or "run"
    record = IncidentRecord(
        incident_id=selected_incident_id,
        run_id=run_id,
        trigger="manual.snapshot",
        severity=IncidentSeverity.WARNING,
        failure_signature=build_failure_signature(
            category="manual_snapshot",
            exception_type="ManualSnapshot",
            stage_name=signature_stage,
            action="inspect",
            message="Manual evidence snapshot requested",
        ),
        first_seen_at=snapshot_at,
        last_seen_at=snapshot_at,
        occurrence_count=1,
        stage_name=stage_name,
        task_id=None,
        attempt=None,
        exception_type="ManualSnapshot",
        message="Manual evidence snapshot requested",
        action="inspect",
        load=LoadEvidence(None, None, None, None, None),
        topology=TopologyEvidence(),
        missing=tuple(
            sorted(
                {
                    "episode_samples",
                    "load_evidence",
                    "manual_snapshot_not_coordinated_with_recorder",
                    "topology_evidence",
                    *status_missing,
                }
            )
        ),
    )
    incident_manifest = freeze_incident_bundle(
        record=record,
        paths=incident_paths,
        ring=ring,
        max_window_bytes=max_window_bytes,
    )
    run_bundle = index_incident_in_run_bundle(
        run_paths=evidence_paths,
        incident_paths=incident_paths,
        incident_manifest=incident_manifest,
    )
    return ManualSnapshotResult(
        run_id=run_id,
        incident_id=selected_incident_id,
        captured_at=snapshot_at,
        incident_directory=incident_paths.directory,
        incident_manifest=incident_manifest,
        run_bundle_indexed=run_bundle is not None,
    )


def _validate_run_manifest(run_id: str, path: Path) -> None:
    if not path.is_file():
        raise ManualSnapshotError(
            f"Run {run_id!r} has no persisted evidence manifest; evidence may be disabled"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("root must be an object")
        manifest = RunEvidenceManifest.from_dict(cast(Mapping[str, object], raw))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ManualSnapshotError(f"cannot read Run evidence manifest: {error}") from error
    if manifest.run_id != run_id:
        raise ManualSnapshotError(
            f"evidence run_id mismatch: expected {run_id!r}, found {manifest.run_id!r}"
        )


def _load_persisted_ring(paths: EvidencePaths) -> AtomicEvidenceRing:
    if not paths.recent_directory.is_dir():
        raise ManualSnapshotError("persisted evidence ring is unavailable")
    ring = AtomicEvidenceRing(paths.recent_directory, slots=1, slot_bytes=1)
    if not ring.ordered_files("events") and not ring.ordered_files("resources"):
        raise ManualSnapshotError("persisted evidence ring contains no trusted slots")
    return ring


def _load_current_stage(
    run_id: str,
    paths: RunControlPaths,
) -> tuple[str | None, tuple[str, ...]]:
    if not paths.status_file.is_file():
        return None, ("run_status",)
    try:
        status = load_status_snapshot(paths.status_file)
    except (OSError, TypeError, ValueError):
        return None, ("run_status_invalid",)
    if status.run_id != run_id:
        raise ManualSnapshotError(
            f"status run_id mismatch: expected {run_id!r}, found {status.run_id!r}"
        )
    if status.current_stage is None:
        return None, ("current_stage",)
    return status.current_stage, ()


def _reserve_incident_directory(paths: EvidencePaths, directory: Path) -> None:
    existing_manual = sum(1 for path in paths.incidents_directory.glob("manual-*") if path.is_dir())
    if existing_manual >= MAX_MANUAL_SNAPSHOTS_PER_RUN:
        raise ManualSnapshotError(f"manual snapshot limit reached: {MAX_MANUAL_SNAPSHOTS_PER_RUN}")
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ManualSnapshotError(
            f"Incident {directory.name!r} already exists; refusing to overwrite it"
        ) from error


def _new_incident_id(captured_at: str) -> str:
    timestamp = "".join(character for character in captured_at if character.isdigit())[:20]
    return f"manual-{timestamp}-{uuid.uuid4().hex[:8]}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
