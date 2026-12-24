"""Deployment serialization and immutable recovery policy for temporal verification."""

from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.common.media.dedup_verification import DedupVerificationConfig
from recipe.deployment.configuration import DeploymentProfile
from recipe.deployment.resume import record_compatible_deployment_resume


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {
            "enabled": True,
            "upper_threshold": None,
            "min_match_seconds": 10,
            "min_match_fraction": 0.5,
            "spatial_diagnostics": True,
        },
        {"enabled": True, "upper_threshold": 0.999, "max_in_flight_requests": 2},
    ],
)
def test_policy_roundtrips_author_effective_and_frozen(tmp_path: Path, settings):
    raw = deployment_document(tmp_path)
    raw["dedup_verification"] = settings
    profile = DeploymentProfile.from_dict(raw)
    assert profile.dedup_verification == DedupVerificationConfig.from_dict(settings)
    assert profile.to_dict()["dedup_verification"] == profile.dedup_verification.to_dict()
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert DeploymentProfile.from_effective_dict(profile.to_effective_dict()) == profile
    assert profile.freeze().thaw() == profile


def test_automatic_duration_and_explicit_settings_survive_freeze(tmp_path: Path):
    raw = deployment_document(tmp_path)
    raw["dedup_verification"] = {"enabled": True}
    profile = DeploymentProfile.from_dict(raw).freeze().thaw()
    policy = profile.dedup_verification.to_dict()
    assert "min_match_seconds" not in policy and "min_match_fraction" not in policy
    assert (policy["max_seed_clocks"], policy["max_holdouts"]) == (3, 6)
    raw["dedup_verification"].update(min_match_seconds=5, max_seed_clocks=6, max_holdouts=12)
    explicit = DeploymentProfile.from_dict(raw).freeze().thaw().dedup_verification
    assert (explicit.min_match_seconds, explicit.min_match_fraction) == (5, 0)
    assert (explicit.max_seed_clocks, explicit.max_holdouts) == (6, 12)
    assert DedupVerificationConfig(min_match_fraction=0.5).min_match_seconds == 5


def test_absent_or_null_policy_preserves_legacy_identity(tmp_path: Path):
    raw = deployment_document(tmp_path)
    baseline = DeploymentProfile.from_dict(raw)
    assert baseline.dedup_verification is None
    assert "dedup_verification" not in baseline.to_dict()
    assert "dedup_verification" not in baseline.to_effective_dict()
    raw["dedup_verification"] = None
    assert DeploymentProfile.from_dict(raw).freeze() == baseline.freeze()
    effective = baseline.to_effective_dict()
    effective["dedup_verification"] = None
    assert DeploymentProfile.from_effective_dict(effective).freeze() == baseline.freeze()
    explicit = replace(baseline, dedup_verification=DedupVerificationConfig())
    assert explicit.to_effective_dict()["contract_versions"] == effective["contract_versions"]


@pytest.mark.parametrize(
    "invalid", [True, "1", float("nan"), float("inf"), float("-inf"), 10**1000, -(10**1000), []]
)
@pytest.mark.parametrize(
    "name",
    [
        item.name
        for item in fields(DedupVerificationConfig)
        if item.name not in {"enabled", "spatial_diagnostics"}
    ],
)
def test_numeric_policy_fields_reject_invalid_types_and_nonfinite(name, invalid):
    with pytest.raises(ConfigurationError, match=f"dedup_verification.{name}"):
        DedupVerificationConfig.from_dict({name: invalid})


@pytest.mark.parametrize(
    "settings",
    [
        {"enabled": 1},
        {"spatial_diagnostics": 1},
        {"min_match_fraction": -0.1},
        {"min_match_seconds": None},
        {"min_match_fraction": None},
        {"min_match_fraction": 1.01},
        {"enabled": "false"},
        {"upper_threshold": 0},
        {"upper_threshold": 1.1},
        {"coarse_fps": 0},
        {"coarse_fps": 6},
        {"verification_fps": 11},
        {"verification_fps": 0.5},
        {"verification_fps": 2},
        {"search_partner_fps": 1},
        {"window_seconds": 30, "verification_fps": 3},
        {"max_seed_clocks": 13},
        {"max_holdouts": 25},
        {"max_piecewise_holdouts": 13},
        {"window_seconds": 61},
        {"window_seconds": 60, "verification_fps": 6},
        {"min_match_seconds": 21},
        {"max_candidates": 0},
        {"max_candidates": 11},
        {"max_candidates": 3.0},
        {"max_cached_videos": 33},
        {"max_in_flight_requests": 0},
        {"max_in_flight_requests": 33},
        {"max_in_flight_requests": 4.0},
        {"max_cached_videos": 8.0},
        {"coarse_similarity_threshold": 0.96},
        {"gap_penalty": -0.01},
        {"contrast_margin": -0.01},
        {"min_frame_ratio": 0},
        {"max_alignment_error_seconds": -1},
        {"search_positions": [0.15, 0.5, 0.85]},
        {"unknown": 1},
    ],
)
def test_author_and_effective_policy_validate_before_execution(tmp_path: Path, settings):
    raw = deployment_document(tmp_path)
    effective = DeploymentProfile.from_dict(raw).to_effective_dict()
    for document, parser in (
        (raw, DeploymentProfile.from_dict),
        (effective, DeploymentProfile.from_effective_dict),
    ):
        document["dedup_verification"] = settings
        with pytest.raises(ConfigurationError, match="dedup_verification"):
            parser(document)


@pytest.mark.parametrize("invalid", [False, [], "enabled"])
def test_policy_requires_typed_mapping(tmp_path: Path, invalid):
    raw = deployment_document(tmp_path)
    raw["dedup_verification"] = invalid
    with pytest.raises(ConfigurationError, match="dedup_verification"):
        DeploymentProfile.from_dict(raw)
    with pytest.raises(ConfigurationError, match="DedupVerificationConfig"):
        DeploymentProfile(dedup_verification=invalid)


def test_equivalent_numbers_have_one_frozen_identity(tmp_path: Path):
    baseline = DeploymentProfile.from_dict(deployment_document(tmp_path))
    first = replace(baseline, dedup_verification=DedupVerificationConfig(coarse_fps=1))
    second = replace(baseline, dedup_verification=DedupVerificationConfig(coarse_fps=1.0))
    assert first.freeze() == second.freeze()


@pytest.mark.parametrize(
    "settings",
    [
        {"window_seconds": 5, "min_match_seconds": 5},
        {"window_seconds": 10},
        {"window_seconds": 6, "min_match_seconds": 5},
        {"window_seconds": 6.1, "min_match_seconds": 5.8},
        {"window_seconds": 10, "coarse_fps": 0.5, "min_match_seconds": 8},
        {"window_seconds": 1, "min_match_seconds": 0.1},
        {"window_seconds": 1.5, "min_match_seconds": 0.1},
        {"window_seconds": 20, "coarse_fps": 5e-324},
    ],
)
def test_policy_reserves_fitting_and_independent_validation_duration(tmp_path: Path, settings):
    raw = deployment_document(tmp_path)
    effective = DeploymentProfile.from_dict(raw).to_effective_dict()
    for document, parser in (
        (raw, DeploymentProfile.from_dict),
        (effective, DeploymentProfile.from_effective_dict),
    ):
        document["dedup_verification"] = settings
        with pytest.raises(ConfigurationError, match="fitting and validation samples"):
            parser(document)


@pytest.mark.parametrize(
    "settings",
    [
        {"window_seconds": 7, "min_match_seconds": 5},
        {"window_seconds": 6.1, "min_match_seconds": 5},
        {"window_seconds": 7, "verification_fps": 3, "min_match_seconds": 5},
        {"window_seconds": 10, "coarse_fps": 0.5, "min_match_seconds": 7},
    ],
)
def test_policy_accepts_windows_with_verification_margin(settings):
    config = DedupVerificationConfig.from_dict(settings)
    assert config.min_match_seconds == settings["min_match_seconds"]


@pytest.mark.parametrize("effective", [False, True])
@pytest.mark.parametrize("change", ["add", "enable", "threshold", "sampling", "remove"])
def test_policy_changes_cannot_reuse_a_committed_run(tmp_path: Path, effective, change):
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    if change != "add":
        profile = replace(profile, dedup_verification=DedupVerificationConfig())
    original = profile.to_effective_dict() if effective else profile.to_dict()
    requested = deepcopy(original)
    if change == "add":
        requested["dedup_verification"] = {"enabled": True}
    elif change == "remove":
        del requested["dedup_verification"]
    else:
        field_name, value = {
            "enable": ("enabled", True),
            "threshold": ("upper_threshold", 0.999),
            "sampling": ("verification_fps", 4),
        }[change]
        requested["dedup_verification"][field_name] = value
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    with pytest.raises(ConfigurationError, match="dedup_verification"):
        record_compatible_deployment_resume(target, requested)
    assert yaml.safe_load(target.read_text()) == original
    assert not target.with_name("deployment-current.yaml").exists()
