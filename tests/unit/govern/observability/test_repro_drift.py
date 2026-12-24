from __future__ import annotations

from dataclasses import replace

import pytest
from tests.unit.common.observability.test_evidence_recorder import DIGEST, _manifest
from tests.unit.govern.observability.test_repro_models import _recipe, _repro

from recipe.common.observability.evidence.incidents.models import EpisodeEvidence, LoadEvidence
from recipe.govern.observability.reproduction.drift import (
    REPRO_PREFLIGHT_SCHEMA_VERSION,
    compare_reproduction_environment,
)

OTHER_DIGEST = "sha256:" + "b" * 64


def _replayable_manifest():
    return replace(
        _repro(),
        episode_allowlist=(
            EpisodeEvidence(
                episode_uid="episode-1",
                dataset_id="d1",
                source_ref=(("episode_index", 0), ("path", "/data/episode-1")),
                frame_count=10,
            ),
        ),
        canonical_recipe=_recipe().to_dict(),
        replayable=True,
        missing=(),
    )


def _compare(*, current=None, current_load=None, content_replay_ready: bool = True):
    manifest = _replayable_manifest()
    return compare_reproduction_environment(
        manifest=manifest,
        replay_run_id="run-replay",
        current=current or _manifest(),
        current_load=current_load or manifest.load,
        content_replay_ready=content_replay_ready,
    )


def test_preflight_report_has_stable_dimension_order_and_json_contract() -> None:
    report = _compare()

    assert report.schema_version == REPRO_PREFLIGHT_SCHEMA_VERSION
    assert tuple(item.name for item in report.dimensions) == (
        "code",
        "plan",
        "datasets",
        "deployment",
        "load",
    )
    assert report.load_condition_reproduced is True
    assert report.environment_equivalent is True
    assert report.to_dict() == {
        "schema_version": REPRO_PREFLIGHT_SCHEMA_VERSION,
        "original_run_id": "run-1",
        "replay_run_id": "run-replay",
        "incident_id": "incident-a",
        "content_replay_ready": True,
        "load_condition_reproduced": True,
        "environment_equivalent": True,
        "dimensions": [item.to_dict() for item in report.dimensions],
    }


@pytest.mark.parametrize(
    ("dimension", "current", "current_load", "field"),
    [
        (
            "code",
            replace(_manifest(), code=replace(_manifest().code, runtime_code_digest=OTHER_DIGEST)),
            None,
            "runtime_code_digest",
        ),
        (
            "plan",
            replace(
                _manifest(), plan=replace(_manifest().plan, execution_plan_digest=OTHER_DIGEST)
            ),
            None,
            "execution_plan_digest",
        ),
        (
            "datasets",
            replace(
                _manifest(),
                datasets=(
                    replace(_manifest().datasets[0], source_enumeration_digest=OTHER_DIGEST),
                ),
            ),
            None,
            "d1.source_enumeration_digest",
        ),
        (
            "deployment",
            replace(
                _manifest(),
                deployment=replace(
                    _manifest().deployment,
                    deployment_profile_digest=OTHER_DIGEST,
                ),
            ),
            None,
            "deployment_profile_digest",
        ),
        (
            "load",
            None,
            LoadEvidence(8, 1, 4, 1, DIGEST),
            "parallelism",
        ),
    ],
)
def test_each_identity_drift_is_reported_in_its_dimension(
    dimension: str,
    current,
    current_load,
    field: str,
) -> None:  # type: ignore[no-untyped-def]
    report = _compare(current=current, current_load=current_load)
    by_name = {item.name: item for item in report.dimensions}

    assert by_name[dimension].equivalent is False
    assert field in {item.field for item in by_name[dimension].differences}
    assert report.environment_equivalent is False


def test_missing_identity_field_is_unavailable_not_equivalent() -> None:
    current = replace(_manifest(), missing=("code.image_digest",))

    report = _compare(current=current)
    code = report.dimensions[0]

    assert code.name == "code"
    assert code.differences == ()
    assert code.unavailable == ("code.image_digest",)
    assert code.equivalent is False
    assert report.environment_equivalent is False


def test_load_drift_prevents_claiming_load_condition_reproduction() -> None:
    manifest = _replayable_manifest()
    report = _compare(current_load=replace(manifest.load, flow_generation=2))

    assert report.load_condition_reproduced is False
    assert report.environment_equivalent is False
    assert report.dimensions[-1].name == "load"
    assert {item.field for item in report.dimensions[-1].differences} == {"flow_generation"}


def test_content_selection_failure_prevents_environment_equivalence() -> None:
    report = _compare(content_replay_ready=False)

    assert all(item.equivalent for item in report.dimensions)
    assert report.load_condition_reproduced is True
    assert report.environment_equivalent is False
