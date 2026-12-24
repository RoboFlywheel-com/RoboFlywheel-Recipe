from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.evidence.models import (
    EVIDENCE_BUNDLE_SCHEMA_VERSION,
    EvidenceArtifact,
    EvidenceBundleManifest,
    EvidenceCompleteness,
)
from recipe.common.observability.evidence.paths import resolve_evidence_paths


def _artifact(path: str = "run-manifest.json") -> EvidenceArtifact:
    return EvidenceArtifact(
        path=path,
        size_bytes=123,
        checksum="sha256:" + "a" * 64,
        schema_version="run-evidence/v1",
    )


def _manifest() -> EvidenceBundleManifest:
    return EvidenceBundleManifest(
        run_id="run-1",
        created_at="2026-09-09T12:00:00.000Z",
        completeness=EvidenceCompleteness.COMPLETE,
        files=(_artifact(),),
        last_trusted_at="2026-09-09T11:59:59.000Z",
        sample_count=3,
    )


def test_evidence_bundle_manifest_round_trip() -> None:
    manifest = _manifest()

    restored = EvidenceBundleManifest.from_dict(manifest.to_dict())

    assert restored == manifest
    assert restored.schema_version == EVIDENCE_BUNDLE_SCHEMA_VERSION


def test_partial_bundle_records_missing_and_loss_counts() -> None:
    manifest = EvidenceBundleManifest(
        run_id="run-1",
        created_at="2026-09-09T12:00:00.000Z",
        completeness=EvidenceCompleteness.PARTIAL,
        files=(_artifact(),),
        last_trusted_at="2026-09-09T11:59:59.000Z",
        sample_count=3,
        dropped_records=2,
        truncated_fields=1,
        missing=("resource_window",),
    )

    assert manifest.completeness is EvidenceCompleteness.PARTIAL
    assert manifest.dropped_records == 2
    assert manifest.missing == ("resource_window",)


def test_complete_bundle_cannot_hide_missing_items() -> None:
    with pytest.raises(ValueError, match="cannot declare missing"):
        EvidenceBundleManifest(
            run_id="run-1",
            created_at="2026-09-09T12:00:00.000Z",
            completeness=EvidenceCompleteness.COMPLETE,
            files=(_artifact(),),
            last_trusted_at=None,
            missing=("resources",),
        )


@pytest.mark.parametrize("path", ["/tmp/data.json", "../data.json", "a/../data.json", r"a\\b"])
def test_evidence_artifact_rejects_paths_outside_bundle(path: str) -> None:
    with pytest.raises(ValueError, match="relative POSIX path"):
        _artifact(path)


def test_evidence_bundle_rejects_duplicate_files_and_self_reference() -> None:
    with pytest.raises(ValueError, match="paths must be unique"):
        EvidenceBundleManifest(
            run_id="run-1",
            created_at="2026-09-09T12:00:00.000Z",
            completeness=EvidenceCompleteness.COMPLETE,
            files=(_artifact(), _artifact()),
            last_trusted_at=None,
        )

    with pytest.raises(ValueError, match="cannot include itself"):
        EvidenceBundleManifest(
            run_id="run-1",
            created_at="2026-09-09T12:00:00.000Z",
            completeness=EvidenceCompleteness.COMPLETE,
            files=(_artifact("bundle-manifest.json"),),
            last_trusted_at=None,
        )


def test_evidence_paths_match_adr_layout_and_reject_unsafe_incident_id(
    tmp_path: Path,
) -> None:
    run_paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    paths = resolve_evidence_paths(run_paths)
    incident = paths.incident("incident-1")

    assert paths.directory == run_paths.directory / "evidence"
    assert paths.run_manifest_file == paths.directory / "run-manifest.json"
    assert paths.recent_directory == paths.directory / "recent"
    assert incident.incident_file == paths.directory / "incidents/incident-1/incident.json"
    assert incident.repro_manifest_file.name == "repro-manifest.json"
    with pytest.raises(ValueError, match="incident_id"):
        paths.incident("../escape")
