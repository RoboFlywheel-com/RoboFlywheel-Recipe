from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import pytest
from tests.ecs_deployment_fakes import (
    VALID_IMAGE_REFERENCE,
    generic_ecs_dict,
)

from recipe.deployment.ecs import (
    EcsDeploymentConfig,
    EcsDeploymentError,
    EcsRayConfig,
    load_ecs_deployment_config,
)


@pytest.mark.parametrize("worker_count", [1, 2, 3])
def test_generic_ecs_deployment_supports_variable_worker_count(worker_count: int) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=worker_count))

    assert config.profile is None
    assert config.ssh.user == "clusterops"
    assert len(config.nodes.worker_ips) == worker_count
    assert config.ray.worker_gpus == 0


def test_load_ecs_deployment_reads_only_ecs_section(tmp_path: Path) -> None:
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        "storage:\n"
        "  stores: {}\n"
        "ecs:\n"
        "  schema_version: '1'\n"
        "  cluster_name_prefix: example\n"
        "  ssh:\n"
        "    user: deployer\n"
        "    private_key_path: /home/deployer/.ssh/id_ed25519\n"
        "  nodes:\n"
        "    head_ip: 10.20.0.10\n"
        "    worker_ips: [10.20.0.11, 10.20.0.12, 10.20.0.13]\n"
        "  image:\n"
        f"    reference: {VALID_IMAGE_REFERENCE}\n"
        "  software:\n"
        "    architecture: x86_64\n"
        "    python_version: '3.12'\n"
        "    ray_version: 2.58.0\n"
        "    recipe_version: 0.1.0.dev0\n"
        "  mounts:\n"
        "    nas_root: /mnt/shared\n"
        "    head_checkpoint_root: /data/head/checkpoints\n"
        "    worker_data_root: /data/worker\n",
        encoding="utf-8",
    )

    config = load_ecs_deployment_config(deployment)

    assert config.ssh.user == "deployer"
    assert config.nodes.worker_ips == ("10.20.0.11", "10.20.0.12", "10.20.0.13")
    assert config.mounts.head_catalog_root == "/data/head/catalogs"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda raw: raw["nodes"].update({"worker_ips": []}),
            "at least one",
        ),
        (
            lambda raw: raw["nodes"].update({"worker_ips": ["10.20.0.10"]}),
            "must be unique",
        ),
        (
            lambda raw: raw["nodes"].update({"head_ip": "8.8.8.8"}),
            "RFC1918",
        ),
        (
            lambda raw: raw["ssh"].update({"user": "root"}),
            "non-root",
        ),
        (
            lambda raw: raw["image"].update(
                {"reference": "registry.example.invalid/ray/recipe:latest"}
            ),
            "@sha256",
        ),
        (
            lambda raw: raw["mounts"].update({"head_checkpoint_root": "/mnt/shared/checkpoints"}),
            "Head-local storage",
        ),
        (
            lambda raw: raw["mounts"].update({"head_checkpoint_root": "/mnt"}),
            "head_checkpoint_root.*must not overlap nas_root",
        ),
        (
            lambda raw: raw["mounts"].update({"head_catalog_root": "/mnt/shared/catalogs"}),
            "head_catalog_root must be on Head-local storage",
        ),
        (
            lambda raw: raw["mounts"].update({"head_catalog_root": "/mnt"}),
            "head_catalog_root.*must not overlap nas_root",
        ),
        (
            lambda raw: raw["mounts"].update(
                {"head_catalog_root": raw["mounts"]["head_checkpoint_root"]}
            ),
            "head_catalog_root must not overlap head_checkpoint_root",
        ),
        (
            lambda raw: raw["mounts"].update(
                {"head_catalog_root": f"{raw['mounts']['head_checkpoint_root']}/catalogs"}
            ),
            "head_catalog_root must not overlap head_checkpoint_root",
        ),
        (
            lambda raw: raw["mounts"].update(
                {"head_checkpoint_root": f"{raw['mounts']['head_catalog_root']}/checkpoints"}
            ),
            "head_catalog_root must not overlap head_checkpoint_root",
        ),
        (
            lambda raw: raw["mounts"].update({"worker_data_root": "/mnt/shared/workers"}),
            "Worker-local storage",
        ),
        (
            lambda raw: raw["mounts"].update({"worker_data_root": "/mnt"}),
            "worker_data_root.*must not overlap nas_root",
        ),
    ],
)
def test_generic_ecs_deployment_rejects_invalid_contract(
    mutate: Callable[[dict[str, object]], object], match: str
) -> None:
    raw = generic_ecs_dict()
    mutate(raw)

    with pytest.raises(EcsDeploymentError, match=match):
        EcsDeploymentConfig.from_dict(raw)


def test_preloaded_local_image_id_requires_pull_to_be_disabled() -> None:
    raw = generic_ecs_dict()
    raw["image"] = {
        "reference": "sha256:" + "b" * 64,
        "pull_before_run": False,
    }

    config = EcsDeploymentConfig.from_dict(raw)

    assert config.image.reference == "sha256:" + "b" * 64
    assert config.image.is_local_image_id is True
    assert config.image.pull_before_run is False

    raw["image"] = {"reference": "sha256:" + "b" * 64}
    with pytest.raises(EcsDeploymentError, match="pull_before_run must be false"):
        EcsDeploymentConfig.from_dict(raw)

    raw["image"] = {
        "reference": "sha256:" + "b" * 64,
        "pull_before_run": "false",
    }
    with pytest.raises(EcsDeploymentError, match="pull_before_run must be a boolean"):
        EcsDeploymentConfig.from_dict(raw)


def test_shared_paths_default_below_nas_and_allow_explicit_generic_layout() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    assert config.shared_paths.all_paths == (
        "/mnt/shared/workspace",
        "/mnt/shared/diagnostics",
    )

    raw = generic_ecs_dict()
    raw["shared_paths"] = {
        "run_root": "/mnt/shared/project-runs",
        "diagnostics_root": "/mnt/shared/project-diagnostics",
    }
    explicit = EcsDeploymentConfig.from_dict(raw)
    assert explicit.shared_paths.run_root == "/mnt/shared/project-runs"

    raw["shared_paths"] = {
        "run_root": "/outside/runs",
        "diagnostics_root": "/mnt/shared/diagnostics",
    }
    with pytest.raises(EcsDeploymentError, match="must be below mounts.nas_root"):
        EcsDeploymentConfig.from_dict(raw)


def test_ecs_software_identity_is_explicit_and_validated() -> None:
    raw = generic_ecs_dict()
    raw["software"] = {
        "architecture": "ppc64le",
        "python_version": "3.12.1",
        "ray_version": "latest",
        "recipe_version": "0.1.0.dev0",
    }

    with pytest.raises(EcsDeploymentError, match="architecture"):
        EcsDeploymentConfig.from_dict(raw)

    raw = generic_ecs_dict()
    software = deepcopy(raw["software"])
    assert isinstance(software, dict)
    software["ray_version"] = "latest"
    raw["software"] = software
    with pytest.raises(EcsDeploymentError, match="explicit package version"):
        EcsDeploymentConfig.from_dict(raw)

    raw = generic_ecs_dict()
    software = deepcopy(raw["software"])
    assert isinstance(software, dict)
    software["python_version"] = "3.12.1"
    raw["software"] = software
    with pytest.raises(EcsDeploymentError, match="major.minor"):
        EcsDeploymentConfig.from_dict(raw)


def test_ecs_deployment_rejects_embedded_secret_before_unknown_field_handling() -> None:
    raw = generic_ecs_dict()
    raw["registry_password"] = "must-not-persist"

    with pytest.raises(EcsDeploymentError, match="credential material"):
        EcsDeploymentConfig.from_dict(raw)


def test_ecs_deployment_rejects_unknown_fields_and_non_normalized_paths() -> None:
    raw = generic_ecs_dict()
    raw["autoscaling"] = True
    with pytest.raises(EcsDeploymentError, match="unknown fields: autoscaling"):
        EcsDeploymentConfig.from_dict(raw)

    raw = generic_ecs_dict()
    mounts = deepcopy(raw["mounts"])
    assert isinstance(mounts, dict)
    mounts["nas_root"] = "/mnt//shared"
    raw["mounts"] = mounts
    with pytest.raises(EcsDeploymentError, match="must be normalized"):
        EcsDeploymentConfig.from_dict(raw)


def test_generic_ray_resources_are_configurable_and_validated() -> None:
    config = EcsRayConfig(
        head_cpus=16,
        head_gpus=2,
        worker_cpus=32,
        worker_gpus=4,
        head_resources=(("coordinator", 1),),
    )

    assert config.head_gpus == 2
    assert config.worker_gpus == 4
    assert config.head_resources == (("coordinator", 1),)

    with pytest.raises(EcsDeploymentError, match="non-negative integer"):
        EcsRayConfig(worker_gpus=-1)
    with pytest.raises(EcsDeploymentError, match="worker_shm_bytes must be greater"):
        EcsRayConfig(worker_shm_bytes=2 * 1024**3)
    with pytest.raises(EcsDeploymentError, match="reserved by Ray"):
        EcsRayConfig(head_resources=(("GPU", 1),))


@pytest.mark.parametrize("role", ["head", "worker"])
def test_ecs_schema_one_shm_error_names_byte_fields(role: str) -> None:
    raw = generic_ecs_dict()
    ray = raw["ray"]
    assert isinstance(ray, dict)
    ray[f"{role}_shm_bytes"] = ray[f"{role}_object_store_bytes"]
    with pytest.raises(
        EcsDeploymentError,
        match=f"{role}_shm_bytes must be greater than {role}_object_store_bytes",
    ):
        EcsDeploymentConfig.from_dict(raw)


def test_unknown_project_profile_is_rejected() -> None:
    raw = generic_ecs_dict()
    raw["profile"] = "another-team-profile"

    with pytest.raises(EcsDeploymentError, match="unsupported ecs.profile"):
        EcsDeploymentConfig.from_dict(raw)
