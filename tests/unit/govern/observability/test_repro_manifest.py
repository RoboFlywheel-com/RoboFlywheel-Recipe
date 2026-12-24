from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.unit.common.observability.test_evidence_recorder import _incident, _manifest

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.evidence.identity import canonical_sha256
from recipe.common.observability.evidence.incidents.models import EpisodeEvidence
from recipe.common.observability.evidence.incidents.store import freeze_incident_bundle
from recipe.common.observability.evidence.models import EvidenceBundleManifest
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.ring import AtomicEvidenceRing
from recipe.govern.observability.reproduction.manifest import (
    ReproManifestError,
    create_repro_manifest,
)
from recipe.govern.spec import GovernSpec


def _recipe() -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "quality",
            "reader": {"type": "lerobot", "paths": ["/datasets/input"]},
            "pipeline": [{"quality_gate": {"threshold": 0.5}}],
            "writer": {"type": "lerobot_writer", "output_path": "/datasets/output"},
        }
    )


def _evidence(tmp_path: Path, *, with_episode: bool = False, recipe: GovernSpec | None = None):
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    run = _manifest()
    if recipe is not None:
        run = replace(
            run,
            plan=replace(run.plan, recipe_fingerprint=canonical_sha256(recipe.to_dict())),
        )
    paths.directory.mkdir(parents=True)
    write_json_object_atomic(paths.run_manifest_file, run.to_dict())
    incident = _incident("incident-1")
    if with_episode:
        incident = replace(
            incident,
            episode_samples=(
                EpisodeEvidence(
                    episode_uid="episode-1",
                    dataset_id="d1",
                    source_ref=(("episode_index", 7), ("path", "episode-1.parquet")),
                    input_bytes=1024,
                    frame_count=32,
                    duration_seconds=1.5,
                    artifact_checksum="sha256:" + "b" * 64,
                ),
            ),
        )
    ring = AtomicEvidenceRing(paths.recent_directory, slots=2, slot_bytes=4096)
    ring.write("events", ({"event": "task.failed"},))
    ring.write("resources", ({"rss_bytes": 100},))
    freeze_incident_bundle(
        record=incident,
        paths=paths.incident(incident.incident_id),
        ring=ring,
        max_window_bytes=8192,
    )
    return paths


def test_create_repro_manifest_records_explicit_nonreplayable_gaps(tmp_path: Path) -> None:
    paths = _evidence(tmp_path)

    manifest = create_repro_manifest(run_id="run-1", incident_id="incident-1", paths=paths)

    assert manifest.replayable is False
    assert "canonical_recipe" in manifest.missing
    assert "episode_allowlist" in manifest.missing
    bundle = EvidenceBundleManifest.from_dict(
        json.loads(paths.incident("incident-1").bundle_manifest_file.read_text())
    )
    assert "repro_manifest" not in bundle.missing
    assert any(item.path == "repro-manifest.json" for item in bundle.files)


def test_create_repro_manifest_with_matching_recipe_is_replayable(tmp_path: Path) -> None:
    recipe = _recipe()
    recipe_path = tmp_path / "recipe.yaml"
    recipe.to_yaml(recipe_path)
    paths = _evidence(tmp_path, with_episode=True, recipe=recipe)

    manifest = create_repro_manifest(
        run_id="run-1",
        incident_id="incident-1",
        paths=paths,
        recipe_path=recipe_path,
    )

    assert manifest.replayable is True
    assert manifest.canonical_recipe == recipe.to_dict()
    assert [item.episode_uid for item in manifest.episode_allowlist] == ["episode-1"]


def test_create_repro_manifest_rejects_recipe_identity_drift(tmp_path: Path) -> None:
    recipe = _recipe()
    recipe_path = tmp_path / "recipe.yaml"
    recipe.to_yaml(recipe_path)
    paths = _evidence(tmp_path, with_episode=True)

    with pytest.raises(ReproManifestError, match="fingerprint"):
        create_repro_manifest(
            run_id="run-1",
            incident_id="incident-1",
            paths=paths,
            recipe_path=recipe_path,
        )


def test_create_repro_manifest_refuses_corrupt_incident_bundle(tmp_path: Path) -> None:
    paths = _evidence(tmp_path)
    incident_paths = paths.incident("incident-1")
    incident_paths.event_window_file.write_text('{"tampered":true}\n')

    with pytest.raises(ValueError, match="checksum mismatch"):
        create_repro_manifest(run_id="run-1", incident_id="incident-1", paths=paths)

    assert not incident_paths.repro_manifest_file.exists()
