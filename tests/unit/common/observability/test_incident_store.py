from __future__ import annotations

import hashlib
import json
from pathlib import Path

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.evidence.incidents.models import (
    IncidentRecord,
    IncidentSeverity,
    LoadEvidence,
    TopologyEvidence,
    build_failure_signature,
)
from recipe.common.observability.evidence.incidents.store import freeze_incident_bundle
from recipe.common.observability.evidence.models import EvidenceBundleManifest, EvidenceCompleteness
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.ring import AtomicEvidenceRing


def _incident() -> IncidentRecord:
    signature = build_failure_signature(
        category="cpu_oom",
        exception_type="MemoryError",
        stage_name="decode",
        action="terminate",
        message="allocation failed",
    )
    return IncidentRecord(
        incident_id="incident-1",
        run_id="run-1",
        trigger="oom",
        severity=IncidentSeverity.CRITICAL,
        failure_signature=signature,
        first_seen_at="2026-09-09T00:00:00Z",
        last_seen_at="2026-09-09T00:00:01Z",
        occurrence_count=1,
        stage_name="decode",
        task_id="task-1",
        attempt=1,
        exception_type="MemoryError",
        message="allocation failed",
        action="terminate",
        load=LoadEvidence(8, 4, 16, 1, "sha256:" + "a" * 64),
        topology=TopologyEvidence(node_ids=("node-1",)),
    )


def test_freeze_incident_writes_manifest_last_with_verified_files(tmp_path: Path) -> None:
    evidence = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    ring = AtomicEvidenceRing(evidence.recent_directory, slots=3, slot_bytes=4096)
    ring.write("events", ({"event": "stage.started"},))
    ring.write("resources", ({"rss_bytes": 100},))
    paths = evidence.incident("incident-1")

    manifest = freeze_incident_bundle(
        record=_incident(),
        paths=paths,
        ring=ring,
        repro_manifest={"schema_version": "repro-manifest/v1", "run_id": "run-1"},
        max_window_bytes=8192,
    )

    assert manifest.completeness is EvidenceCompleteness.COMPLETE
    assert paths.bundle_manifest_file.is_file()
    loaded = EvidenceBundleManifest.from_dict(
        json.loads(paths.bundle_manifest_file.read_text(encoding="utf-8"))
    )
    for artifact in loaded.files:
        payload = (paths.directory / artifact.path).read_bytes()
        assert artifact.checksum == "sha256:" + hashlib.sha256(payload).hexdigest()


def test_freeze_incident_marks_missing_repro_and_truncated_window(tmp_path: Path) -> None:
    evidence = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    ring = AtomicEvidenceRing(evidence.recent_directory, slots=2, slot_bytes=4096)
    ring.write("events", ({"message": "x" * 1000},))

    manifest = freeze_incident_bundle(
        record=_incident(),
        paths=evidence.incident("incident-1"),
        ring=ring,
        max_window_bytes=100,
    )

    assert manifest.completeness is EvidenceCompleteness.PARTIAL
    assert "event_window_truncated" in manifest.missing
    assert "repro_manifest" in manifest.missing
