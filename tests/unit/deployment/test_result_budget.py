from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.configuration import DeploymentProfile, RuntimeDeploymentProfile
from recipe.deployment.resume import record_compatible_deployment_resume
from recipe.govern.runtime.context import _recovery_plan_identity


@pytest.mark.parametrize(
    "mib,expected", [(None, 40 * 1024**2), (24576, 24 * 1024**3), (0.5, 524288)]
)
def test_budget_author_effective_roundtrip(tmp_path: Path, mib, expected, monkeypatch):
    from recipe.executor import memory_pressure

    monkeypatch.setattr(
        memory_pressure,
        "read_memory_headroom",
        lambda: memory_pressure.MemoryHeadroom(100 * 1024**2, 95 * 1024**2),
    )
    raw = deployment_document(tmp_path)
    if mib is not None:
        raw["runtime"]["result_processing_memory_budget_mib"] = mib
    profile = DeploymentProfile.from_dict(raw)
    assert profile.runtime.result_processing_memory_budget_bytes == expected
    assert profile.to_dict()["runtime"]["result_processing_memory_budget_mib"] == expected / 1048576
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert profile.freeze().thaw() == profile
    plan = profile.runtime.to_runtime_plan()
    assert plan.result_processing_memory_budget_bytes == expected
    assert plan.to_dict()["result_processing_memory_budget_bytes"] == expected
    assert RuntimeDeploymentProfile.from_runtime_plan(plan) == profile.runtime
    assert RuntimeDeploymentProfile.from_dict(profile.runtime.to_dict()) == profile.runtime
    assert plan.value_sources["result_processing_memory_budget_bytes"].source == "deployment"


@pytest.mark.parametrize(
    "value", [True, False, 0, -1, float("inf"), float("-inf"), float("nan"), 0.0000001, "24", None]
)
def test_budget_author_invalid(tmp_path: Path, value):
    raw = deployment_document(tmp_path)
    raw["runtime"]["result_processing_memory_budget_mib"] = value
    with pytest.raises(ConfigurationError, match="runtime.result_processing_memory_budget_mib"):
        DeploymentProfile.from_dict(raw)


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, None])
def test_budget_effective_invalid(tmp_path: Path, value):
    runtime = DeploymentProfile.from_dict(deployment_document(tmp_path)).runtime
    raw = runtime.to_dict()
    raw["result_processing_memory_budget_bytes"] = value
    with pytest.raises(ConfigurationError, match="result_processing_memory_budget_bytes"):
        RuntimeDeploymentProfile.from_dict(raw)
    with pytest.raises(ValueError, match="result_processing_memory_budget_bytes"):
        replace(runtime.to_runtime_plan(), result_processing_memory_budget_bytes=value)


def test_budget_effective_recovery_identity_exclusion(tmp_path: Path):
    original = DeploymentProfile.from_dict(deployment_document(tmp_path)).runtime.to_runtime_plan()
    updated = replace(original, result_processing_memory_budget_bytes=24 * 1024**3)
    assert _recovery_plan_identity({"plan": original.to_dict()}) == _recovery_plan_identity(
        {"plan": updated.to_dict()}
    )
    incompatible = deepcopy(updated.to_dict())
    incompatible["checkpoint"]["path"] = "/different/path"
    assert _recovery_plan_identity({"plan": original.to_dict()}) != _recovery_plan_identity(
        {"plan": incompatible}
    )


@pytest.mark.parametrize("existing_explicit", [False, True])
def test_budget_author_resume_is_mutable_and_preserves_original(
    tmp_path: Path, existing_explicit: bool
):
    original = deployment_document(tmp_path)
    if existing_explicit:
        original["runtime"]["result_processing_memory_budget_mib"] = 16384
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    updated = deepcopy(original)
    updated["runtime"]["result_processing_memory_budget_mib"] = 24576
    record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated


@pytest.mark.parametrize("existing_explicit", [False, True])
def test_budget_effective_resume_is_mutable(tmp_path: Path, existing_explicit: bool):
    original = DeploymentProfile.from_dict(deployment_document(tmp_path)).to_effective_dict()
    if not existing_explicit:
        original["runtime"].pop("result_processing_memory_budget_bytes")
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    updated = deepcopy(original)
    updated["runtime"]["result_processing_memory_budget_bytes"] = 24 * 1024**3
    record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated
