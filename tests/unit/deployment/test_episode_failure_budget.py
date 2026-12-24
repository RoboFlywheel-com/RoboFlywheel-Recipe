import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.configuration import DeploymentProfile
from recipe.deployment.resume import record_compatible_deployment_resume
from recipe.govern.runtime import RuntimeBootstrapCompiler
from recipe.govern.runtime.context import _recovery_plan_identity


@pytest.mark.parametrize("ratio", [0, 0.05, 1])
def test_episode_failure_budget_author_effective_and_frozen_roundtrip(tmp_path: Path, ratio):
    raw = deployment_document(tmp_path)
    raw["execution"] = {"max_failed_episode_ratio": ratio}
    profile = DeploymentProfile.from_dict(raw)

    assert profile.max_failed_episode_ratio == ratio
    assert profile.to_dict()["execution"]["max_failed_episode_ratio"] == ratio
    assert "max_failed_episode_ratio" not in profile.to_dict()["runtime"]
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert profile.to_effective_dict()["execution"]["max_failed_episode_ratio"] == ratio
    assert "max_failed_episode_ratio" not in profile.to_effective_dict()["runtime"]
    assert DeploymentProfile.from_effective_dict(profile.to_effective_dict()) == profile
    assert profile.freeze().thaw() == profile


@pytest.mark.parametrize(
    "ratio", [True, False, -0.01, 1.01, float("nan"), float("inf"), float("-inf"), "0.05", []]
)
def test_episode_failure_budget_rejects_invalid_values(tmp_path: Path, ratio):
    raw = deployment_document(tmp_path)
    raw["execution"] = {"max_failed_episode_ratio": ratio}
    with pytest.raises(ConfigurationError, match="execution.max_failed_episode_ratio"):
        DeploymentProfile.from_dict(raw)
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    effective = profile.to_effective_dict()
    effective["execution"]["max_failed_episode_ratio"] = ratio
    with pytest.raises(ConfigurationError, match="execution.max_failed_episode_ratio"):
        DeploymentProfile.from_effective_dict(effective)
    with pytest.raises(ConfigurationError, match="execution.max_failed_episode_ratio"):
        replace(profile, max_failed_episode_ratio=ratio)
    with pytest.raises(ValueError, match="max_failed_episode_ratio"):
        replace(profile.runtime.to_runtime_plan(), max_failed_episode_ratio=ratio)


def test_episode_failure_budget_missing_and_null_preserve_identity(tmp_path: Path):
    raw = deployment_document(tmp_path)
    baseline = DeploymentProfile.from_dict(raw)
    raw["execution"] = {"max_failed_episode_ratio": None}
    profile = DeploymentProfile.from_dict(raw)

    assert profile == baseline
    assert "max_failed_episode_ratio" not in profile.to_dict()["execution"]
    assert profile.to_effective_dict() == baseline.to_effective_dict()
    assert profile.freeze() == baseline.freeze()
    plan = profile.runtime.to_runtime_plan()
    assert plan.max_failed_episode_ratio is None
    assert "max_failed_episode_ratio" not in plan.to_dict()
    effective = profile.to_effective_dict()
    effective["execution"]["max_failed_episode_ratio"] = None
    assert DeploymentProfile.from_effective_dict(effective).freeze() == baseline.freeze()


@pytest.mark.parametrize("ratio,equivalent", [(0, 0.0), (0, -0.0), (1, 1.0)])
def test_equivalent_deployment_and_runtime_budget_have_one_serialized_identity(
    tmp_path, ratio, equivalent
):
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    assert (
        replace(profile, max_failed_episode_ratio=ratio).freeze()
        == replace(profile, max_failed_episode_ratio=equivalent).freeze()
    )
    plan = profile.runtime.to_runtime_plan()
    assert json.dumps(replace(plan, max_failed_episode_ratio=ratio).to_dict()) == json.dumps(
        replace(plan, max_failed_episode_ratio=equivalent).to_dict()
    )


def test_versioned_budget_reads_and_resumes_earlier_explicit_budget(tmp_path):
    profile = replace(
        DeploymentProfile.from_dict(deployment_document(tmp_path)), max_failed_episode_ratio=0.05
    )
    current = profile.to_effective_dict()
    legacy = deepcopy(current)
    assert current["contract_versions"]["runtime_policy"] == 2
    legacy["contract_versions"]["runtime_policy"] = 1
    assert DeploymentProfile.from_effective_dict(legacy) == profile
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(legacy))
    record_compatible_deployment_resume(target, current)
    assert yaml.safe_load(target.read_text()) == legacy
    assert yaml.safe_load(target.with_name("deployment-current.yaml").read_text()) == current
    changed = replace(profile, max_failed_episode_ratio=0.1)
    with pytest.raises(ConfigurationError, match="execution.max_failed_episode_ratio"):
        record_compatible_deployment_resume(target, changed.to_effective_dict())
    context = replace(profile.runtime.to_runtime_plan(), max_failed_episode_ratio=0.05).bind(
        "existing-budget", generate=False
    )
    plan_path = context.persist_effective_plan()
    old_plan = json.loads(plan_path.read_text())
    assert old_plan["contract_versions"]["runtime_policy"] == 2
    old_plan["contract_versions"]["runtime_policy"] = 1
    plan_path.write_text(json.dumps(old_plan))
    assert context.persist_effective_plan() == plan_path
    assert json.loads(plan_path.read_text()) == old_plan


def test_policy_version_two_requires_explicit_budget(tmp_path):
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    raw = profile.to_effective_dict()
    assert raw["contract_versions"]["runtime_policy"] == 1
    raw["contract_versions"]["runtime_policy"] = 2
    with pytest.raises(ConfigurationError, match="unsupported"):
        DeploymentProfile.from_effective_dict(raw)


@pytest.mark.parametrize("section", ["runtime", "effective_runtime"])
def test_episode_failure_budget_is_not_a_runtime_configuration(tmp_path: Path, section):
    raw = deployment_document(tmp_path)
    if section == "effective_runtime":
        raw = DeploymentProfile.from_dict(raw).to_effective_dict()
    raw["runtime"]["max_failed_episode_ratio"] = 0.05
    parser = (
        DeploymentProfile.from_dict
        if section == "runtime"
        else DeploymentProfile.from_effective_dict
    )
    with pytest.raises(ConfigurationError, match="max_failed_episode_ratio"):
        parser(raw)


@pytest.mark.parametrize("effective", [False, True])
def test_episode_failure_budget_changes_are_incompatible_on_resume(tmp_path: Path, effective):
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    original = profile.to_effective_dict() if effective else profile.to_dict()
    requested = deepcopy(original)
    requested["execution"]["max_failed_episode_ratio"] = 0.05
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    with pytest.raises(ConfigurationError, match="execution.max_failed_episode_ratio"):
        record_compatible_deployment_resume(target, requested)
    assert yaml.safe_load(target.read_text()) == original
    assert (
        profile.freeze().sha256 != replace(profile, max_failed_episode_ratio=0.05).freeze().sha256
    )


@pytest.mark.parametrize("ratio", [None, 0, 0.05, 1])
def test_bootstrap_compiles_episode_failure_budget(tmp_path: Path, ratio):
    raw = deployment_document(tmp_path)
    raw["execution"] = {"max_failed_episode_ratio": ratio}
    profile = DeploymentProfile.from_dict(raw)
    bootstrap = RuntimeBootstrapCompiler(
        {"EC_MAX_FAILED_EPISODE_RATIO": "0.9"},
        deployment=profile,
        cluster_client=object(),
        executor=object(),
    ).compile("budget-run", generate=False)
    try:
        plan = bootstrap.context.plan
        assert plan.max_failed_episode_ratio == ratio
        assert ("max_failed_episode_ratio" in plan.to_dict()) == (ratio is not None)
        if ratio is not None:
            assert plan.value_sources["max_failed_episode_ratio"].source == "deployment"
        changed = replace(plan, max_failed_episode_ratio=0.1)
        assert _recovery_plan_identity({"plan": plan.to_dict()}) != _recovery_plan_identity(
            {"plan": changed.to_dict()}
        )
        bootstrap.context.persist_effective_plan()
        with pytest.raises(ConfigurationError, match="immutable"):
            replace(bootstrap.context, plan=changed).persist_effective_plan()
    finally:
        bootstrap.stores.close()


@pytest.mark.parametrize(
    "deployment_ratio,plan_ratio", [(0.05, 0.05), (0.05, 0.1), (0.05, None), (None, 0.05)]
)
@pytest.mark.parametrize("precompiled", ["plan", "context"])
def test_bootstrap_preserves_precompiled_failure_budget(
    tmp_path: Path, deployment_ratio, plan_ratio, precompiled
):
    profile = replace(
        DeploymentProfile.from_dict(deployment_document(tmp_path)),
        max_failed_episode_ratio=deployment_ratio,
    )
    plan = replace(profile.runtime.to_runtime_plan(), max_failed_episode_ratio=plan_ratio)
    inputs = (
        {"runtime_plan": plan}
        if precompiled == "plan"
        else {"runtime_context": plan.bind("budget-run", generate=False)}
    )
    bootstrap = RuntimeBootstrapCompiler(
        {},
        deployment=profile,
        cluster_client=object(),
        executor=object(),
        **inputs,
    ).compile("budget-run", generate=False)
    try:
        assert bootstrap.context.plan is plan
        assert bootstrap.context.plan.max_failed_episode_ratio == plan_ratio
    finally:
        bootstrap.stores.close()


def test_bootstrap_compiles_budget_without_runtime_section(tmp_path: Path):
    bootstrap = RuntimeBootstrapCompiler(
        {},
        default_root=tmp_path,
        deployment=DeploymentProfile(max_failed_episode_ratio=0.05),
        cluster_client=object(),
        executor=object(),
    ).compile("budget-run", generate=False)
    assert bootstrap.context.plan.max_failed_episode_ratio == 0.05
