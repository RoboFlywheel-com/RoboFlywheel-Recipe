from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import write_status_snapshot
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.evidence.incidents.snapshot import (
    ManualSnapshotError,
    snapshot_run_evidence,
)
from recipe.common.observability.evidence.models import EvidenceBundleManifest
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.recorder import RunEvidenceRecorder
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

_CAPTURED_AT = "2026-09-09T12:00:00.000Z"


def _started_run(tmp_path: Path, *, finish: bool = False):  # type: ignore[no-untyped-def]
    run_paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    evidence_paths = resolve_evidence_paths(run_paths)
    recorder = RunEvidenceRecorder(
        run_id="run-1",
        paths=evidence_paths,
        config=EvidenceConfig(post_event_window_seconds=0),
        resource_sampler=None,
    )
    recorder.start(_manifest())
    recorder.record_event("stage.progress", {"stage_name": "quality", "processed": 7})
    write_status_snapshot(
        run_paths.status_file,
        RunStatusSnapshot(
            schema_version=RUN_STATUS_SCHEMA_VERSION,
            run_id="run-1",
            phase=RunPhase.EXECUTING,
            outcome=RunOutcome.RUNNING,
            health=RunHealth.HEALTHY,
            started_at="2026-09-09T10:00:00.000Z",
            updated_at="2026-09-09T11:59:59.000Z",
            last_progress_at="2026-09-09T11:59:59.000Z",
            completed_at=None,
            current_stage="quality",
            progress=RunProgress(),
            errors=RunErrorSummary(),
            attention=RunAttention(),
        ),
    )
    if finish:
        recorder.finish(_summary())
    return run_paths, evidence_paths


def test_manual_snapshot_freezes_persisted_ring_without_runtime_memory(tmp_path: Path) -> None:
    run_paths, evidence_paths = _started_run(tmp_path)

    result = snapshot_run_evidence(
        run_id="run-1",
        run_paths=run_paths,
        evidence_paths=evidence_paths,
        incident_id="manual-test",
        captured_at=_CAPTURED_AT,
    )

    assert result.run_bundle_indexed is False
    assert result.incident_id == "manual-test"
    assert result.incident_manifest.sample_count >= 2
    assert "manual_snapshot_not_coordinated_with_recorder" in result.incident_manifest.missing
    incident_paths = evidence_paths.incident("manual-test")
    record = IncidentRecord.from_dict(json.loads(incident_paths.incident_file.read_text()))
    assert record.trigger == "manual.snapshot"
    assert record.stage_name == "quality"
    assert record.action == "inspect"
    assert "stage.progress" in incident_paths.event_window_file.read_text()
    assert incident_paths.bundle_manifest_file.is_file()

    with pytest.raises(ManualSnapshotError, match="refusing to overwrite"):
        snapshot_run_evidence(
            run_id="run-1",
            run_paths=run_paths,
            evidence_paths=evidence_paths,
            incident_id="manual-test",
            captured_at=_CAPTURED_AT,
        )


def test_manual_snapshot_indexes_new_incident_in_completed_run_bundle(tmp_path: Path) -> None:
    run_paths, evidence_paths = _started_run(tmp_path, finish=True)

    result = snapshot_run_evidence(
        run_id="run-1",
        run_paths=run_paths,
        evidence_paths=evidence_paths,
        incident_id="manual-after-finish",
        captured_at=_CAPTURED_AT,
    )

    assert result.run_bundle_indexed is True
    run_bundle = EvidenceBundleManifest.from_dict(
        json.loads(evidence_paths.bundle_manifest_file.read_text())
    )
    declared = {artifact.path for artifact in run_bundle.files}
    assert "incidents/manual-after-finish/incident.json" in declared
    assert "incidents/manual-after-finish/bundle-manifest.json" in declared


def test_manual_snapshot_rejects_disabled_or_untrusted_evidence(tmp_path: Path) -> None:
    run_paths = resolve_run_control_paths("run-1", run_root=tmp_path / "disabled")
    evidence_paths = resolve_evidence_paths(run_paths)
    with pytest.raises(ManualSnapshotError, match="evidence may be disabled"):
        snapshot_run_evidence(
            run_id="run-1",
            run_paths=run_paths,
            evidence_paths=evidence_paths,
        )
    assert not evidence_paths.directory.exists()

    run_paths, evidence_paths = _started_run(tmp_path / "empty")
    for path in evidence_paths.recent_directory.glob("*.jsonl"):
        path.unlink()
    with pytest.raises(ManualSnapshotError, match="no trusted slots"):
        snapshot_run_evidence(
            run_id="run-1",
            run_paths=run_paths,
            evidence_paths=evidence_paths,
        )


def test_manual_snapshot_rejects_status_from_another_run(tmp_path: Path) -> None:
    run_paths, evidence_paths = _started_run(tmp_path)
    raw = json.loads(run_paths.status_file.read_text())
    raw["run_id"] = "other-run"
    run_paths.status_file.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ManualSnapshotError, match="status run_id mismatch"):
        snapshot_run_evidence(
            run_id="run-1",
            run_paths=run_paths,
            evidence_paths=evidence_paths,
        )
