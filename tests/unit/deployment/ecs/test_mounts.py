from __future__ import annotations

import shlex

import pytest
from tests.ecs_deployment_fakes import generic_ecs_dict

from recipe.deployment.ecs import EcsDeploymentConfig, EcsDeploymentError
from recipe.deployment.ecs.cluster_launcher import generate_cluster_launcher_config
from recipe.deployment.ecs.mounts import EcsBindMount, normalize_bind_mounts
from recipe.deployment.ecs.preflight import build_ecs_preflight_plan


@pytest.mark.parametrize("secret", ["credentials_host_path", "model_api_key_host_path"])
@pytest.mark.parametrize(
    "location",
    [
        "head_checkpoint_root",
        "head_catalog_root",
        "worker_data_root",
        "model_cache_root",
        "run_root",
        "diagnostics_root",
    ],
)
def test_writable_source_cannot_alias_secret_file(secret: str, location: str) -> None:
    raw = generic_ecs_dict()
    raw["mounts"].update(nas_root=None, model_cache_root="/models")
    raw["shared_paths"] = {
        "run_root": "/data/head/work",
        "diagnostics_root": "/data/head/diagnostics",
    }
    root = raw["mounts"].get(location) or raw["shared_paths"][location]
    raw["mounts"][secret] = root + "/credential"
    if secret == "model_api_key_host_path":
        raw["mounts"]["model_api_key_container_path"] = "/run/secrets/model-api-key"
    role = "worker" if location == "worker_data_root" else "head"
    with pytest.raises(EcsDeploymentError, match=role + " writable mount source"):
        EcsDeploymentConfig.from_dict(raw)


def test_source_sibling_is_not_treated_as_secret_descendant() -> None:
    raw = generic_ecs_dict()
    raw["mounts"].update(
        nas_root=None, model_cache_root="/models", credentials_host_path="/models-other/credentials"
    )
    EcsDeploymentConfig.from_dict(raw)


def test_launcher_and_preflight_share_deduplicated_target_plan() -> None:
    raw = generic_ecs_dict()
    raw["mounts"]["nas_root"] = None
    raw["shared_paths"] = {
        "run_root": raw["mounts"]["head_checkpoint_root"],
        "diagnostics_root": raw["mounts"]["head_catalog_root"],
    }
    config = EcsDeploymentConfig.from_dict(raw)
    docker = generate_cluster_launcher_config(config, token="abcdef123456").document["docker"]
    checks = build_ecs_preflight_plan(config)
    for role in ("head", "worker"):
        launch = [
            x.removeprefix("--mount=")
            for x in (*docker["run_options"], *docker[role + "_run_options"])
            if x.startswith("--mount=")
        ]
        targets = [
            dict(v.split("=", 1) for v in spec.split(",") if "=" in v)["target"] for spec in launch
        ]
        assert len(targets) == len(set(targets))
        command = next(
            c.remote_command
            for c in checks
            if c.check_id == "container.mount_access" and c.target.role.value == role
        )
        args = shlex.split(command)
        probe = [args[i + 1] for i, value in enumerate(args) if value == "--mount"]
        assert probe == launch
        isolation = next(
            c.remote_command
            for c in checks
            if c.check_id == "secret.writable_mount_isolation" and c.target.role.value == role
        )
        assert "readlink -f" in isolation and 'case "$secret"' in isolation
        for spec in launch:
            if "readonly" not in spec:
                source = dict(v.split("=", 1) for v in spec.split(",") if "=" in v)["source"]
                assert source in isolation


def test_same_target_requires_identical_source_and_access_mode() -> None:
    mount = EcsBindMount("/source", "/target")
    assert normalize_bind_mounts((mount, mount)) == (mount,)
    for other in (EcsBindMount("/other", "/target"), EcsBindMount("/source", "/target", True)):
        with pytest.raises(EcsDeploymentError, match="conflicting ECS bind target"):
            normalize_bind_mounts((mount, other))
