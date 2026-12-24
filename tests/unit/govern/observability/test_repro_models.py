from __future__ import annotations

from dataclasses import replace

import pytest
from tests.unit.common.observability.test_evidence_recorder import _incident, _manifest

from recipe.govern.observability.reproduction.models import ReproManifest, ReproSafetyLimits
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


def _repro() -> ReproManifest:
    run = _manifest()
    incident = _incident()
    return ReproManifest(
        original_run_id=run.run_id,
        incident_id=incident.incident_id,
        created_at="2026-09-09T00:00:02Z",
        failure_signature=incident.failure_signature,
        expected_triggers=(incident.trigger,),
        expected_failure_signatures=(incident.failure_signature.value,),
        episode_allowlist=(),
        code=run.code,
        plan=run.plan,
        datasets=run.datasets,
        deployment=run.deployment,
        load=incident.load,
        topology=incident.topology,
        canonical_recipe=None,
        replayable=False,
        safety_limits=ReproSafetyLimits(1, 900, 2, False),
        missing=("canonical_recipe", "episode_allowlist"),
    )


def test_repro_manifest_round_trip_preserves_strict_contract() -> None:
    manifest = _repro()

    assert ReproManifest.from_dict(manifest.to_dict()) == manifest


def test_repro_manifest_rejects_unknown_fields() -> None:
    raw = _repro().to_dict()
    raw["unexpected"] = True

    with pytest.raises(ValueError, match="unknown fields"):
        ReproManifest.from_dict(raw)


def test_repro_manifest_requires_recipe_and_allowlist_for_replayable() -> None:
    manifest = _repro()

    with pytest.raises(ValueError, match="replayable must be true exactly"):
        replace(manifest, replayable=True)


def test_repro_manifest_requires_canonical_recipe_defaults() -> None:
    manifest = _repro()
    noncanonical = _recipe().to_dict()
    del noncanonical["failure_policy"]

    with pytest.raises(ValueError, match="canonical defaults"):
        replace(manifest, canonical_recipe=noncanonical)
