from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.configuration import (
    DeploymentProfile,
    FrozenDeploymentView,
    RuntimeDeploymentProfile,
    load_deployment_profile,
)
from recipe.deployment.multipass import MultiPassStorageConfig
from recipe.govern.runtime.context import RuntimeContextCompiler


def test_multipass_policy_is_immutable_and_round_trips_through_deployment(tmp_path: Path) -> None:
    policy = {
        "local_root": str(tmp_path / "state"),
        "nas_root": str(tmp_path / "nas"),
        "local_max_bytes": 100_000,
        "reserve_free_bytes": 1024,
        "read_batch_rows": 17,
    }
    raw = deployment_document(tmp_path)
    raw["runtime"]["multipass_state"] = policy
    profile = DeploymentProfile.from_dict(raw)
    assert profile.runtime.multipass_state.to_dict() == policy
    with pytest.raises(FrozenInstanceError):
        profile.runtime.multipass_state.local_max_bytes = 2
    assert profile.to_dict()["runtime"]["multipass_state"] == policy
    assert FrozenDeploymentView.from_dict(profile.freeze().to_dict()).thaw() == profile
    runtime_plan = profile.runtime.to_runtime_plan()
    assert runtime_plan.multipass_state.to_dict() == policy
    assert (
        RuntimeDeploymentProfile.from_runtime_plan(runtime_plan).multipass_state.to_dict() == policy
    )
    assert (
        RuntimeDeploymentProfile.from_dict(profile.runtime.to_dict()).multipass_state.to_dict()
        == policy
    )
    assert runtime_plan.value_sources["multipass_state.local_root"].source == "deployment"


def test_default_policy_keeps_existing_deployment_serialization_unchanged(tmp_path: Path) -> None:
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    assert profile.runtime.multipass_state == MultiPassStorageConfig()
    assert "multipass_state" not in profile.runtime.to_dict()
    assert "multipass_state" not in profile.to_dict()["runtime"]


def test_environment_values_and_provenance_compile_once(tmp_path: Path) -> None:
    plan = RuntimeContextCompiler(
        {
            "EC_RUN_DIR": str(tmp_path / "run"),
            "EC_MULTIPASS_LOCAL_ROOT": str(tmp_path / "local"),
            "EC_MULTIPASS_NAS_ROOT": str(tmp_path / "nas"),
            "EC_MULTIPASS_LOCAL_MAX_BYTES": "12345",
            "EC_MULTIPASS_RESERVE_FREE_BYTES": "0",
            "EC_MULTIPASS_READ_BATCH_ROWS": "8",
        }
    ).compile()
    assert plan.multipass_state.local_root == tmp_path / "local"
    assert plan.multipass_state.nas_root == tmp_path / "nas"
    assert plan.multipass_state.local_max_bytes == 12345
    assert plan.multipass_state.reserve_free_bytes == 0
    assert plan.multipass_state.read_batch_rows == 8
    assert all(
        value.source == "environment"
        for name, value in plan.value_sources.items()
        if name.startswith("multipass_state.")
    )
    assert plan.to_dict()["multipass_state"] == plan.multipass_state.to_dict()


@pytest.mark.parametrize(
    "field,value",
    [
        ("local_root", "relative/state"),
        ("nas_root", "oss://bucket/state"),
        ("local_root", "file:///tmp/state"),
        ("local_root", ""),
        ("local_max_bytes", 0),
        ("local_max_bytes", True),
        ("reserve_free_bytes", -1),
        ("reserve_free_bytes", 1.5),
        ("read_batch_rows", 0),
        ("read_batch_rows", False),
        ("unknown", 1),
    ],
)
def test_invalid_policy_rejected_at_boundary(field: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=field):
        MultiPassStorageConfig.from_dict({field: value})


@pytest.mark.parametrize("value", ["", "1.5", "-1", "0"])
def test_invalid_environment_number_rejected(value: str) -> None:
    with pytest.raises(ConfigurationError):
        RuntimeContextCompiler({"EC_MULTIPASS_READ_BATCH_ROWS": value}).compile()


def test_yaml_resolves_policy_paths_and_rejects_remote_uri(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["runtime"]["multipass_state"] = {"local_root": "state", "nas_root": "nas"}
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(raw))
    profile = load_deployment_profile(target)
    assert profile.runtime.multipass_state.local_root == tmp_path / "state"
    assert profile.runtime.multipass_state.nas_root == tmp_path / "nas"
    raw["runtime"]["multipass_state"]["nas_root"] = "oss://bucket/state"
    target.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigurationError, match="nas_root"):
        load_deployment_profile(target)


def test_existing_default_effective_plan_without_new_policy_remains_reusable(
    tmp_path: Path,
) -> None:
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)})
        .compile()
        .bind("single", generate=False)
    )
    target = context.persist_effective_plan()
    payload = json.loads(target.read_text())
    payload["plan"].pop("multipass_state")
    for provenance in (payload["plan"]["value_sources"], payload["effective_value_sources"]):
        for key in tuple(provenance):
            if key.startswith("multipass_state."):
                provenance.pop(key)
    original = json.dumps(payload)
    target.write_text(original)
    assert context.persist_effective_plan() == target
    assert target.read_text() == original


def test_explicit_policy_change_remains_part_of_effective_identity(tmp_path: Path) -> None:
    environment = {"EC_RUN_DIR": str(tmp_path), "EC_MULTIPASS_LOCAL_MAX_BYTES": "1234"}
    context = RuntimeContextCompiler(environment).compile().bind("multi", generate=False)
    target = context.persist_effective_plan()
    original = target.read_bytes()
    changed = (
        RuntimeContextCompiler({**environment, "EC_MULTIPASS_LOCAL_MAX_BYTES": "5678"})
        .compile()
        .bind("multi", generate=False)
    )
    with pytest.raises(ConfigurationError, match="immutable"):
        changed.persist_effective_plan()
    assert target.read_bytes() == original
