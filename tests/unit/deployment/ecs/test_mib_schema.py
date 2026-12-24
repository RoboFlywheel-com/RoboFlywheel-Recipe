from __future__ import annotations

import pytest
from tests.ecs_deployment_fakes import generic_ecs_dict

from recipe.deployment.ecs.config import EcsDeploymentConfig
from recipe.deployment.ecs.errors import EcsDeploymentError


def _schema_two() -> dict[str, object]:
    raw = generic_ecs_dict()
    raw["schema_version"] = "2"
    ray = raw["ray"]
    assert isinstance(ray, dict)
    for field in ("head_object_store", "worker_object_store", "head_shm", "worker_shm"):
        ray[f"{field}_mib"] = ray.pop(f"{field}_bytes") // (1024 * 1024)
    return raw


def test_ecs_schema_two_uses_mib_authoring_and_integer_byte_runtime() -> None:
    config = EcsDeploymentConfig.from_dict(_schema_two())
    assert config.ray.worker_object_store_bytes == 3 * 1024**3
    assert config.schema_version == "2"


def test_ecs_schema_two_rejects_old_byte_field() -> None:
    raw = _schema_two()
    ray = raw["ray"]
    assert isinstance(ray, dict)
    ray["worker_shm_bytes"] = ray.pop("worker_shm_mib") * 1024 * 1024
    with pytest.raises(EcsDeploymentError, match="worker_shm_mib"):
        EcsDeploymentConfig.from_dict(raw)


def test_ecs_schema_two_rejects_inexact_fraction() -> None:
    raw = _schema_two()
    ray = raw["ray"]
    assert isinstance(ray, dict)
    ray["worker_shm_mib"] = 0.1
    with pytest.raises(EcsDeploymentError, match="exactly"):
        EcsDeploymentConfig.from_dict(raw)


@pytest.mark.parametrize("role", ["head", "worker"])
def test_ecs_schema_two_shm_error_names_mib_fields(role: str) -> None:
    raw = _schema_two()
    ray = raw["ray"]
    assert isinstance(ray, dict)
    ray[f"{role}_shm_mib"] = ray[f"{role}_object_store_mib"]
    with pytest.raises(
        EcsDeploymentError,
        match=f"{role}_shm_mib must be greater than {role}_object_store_mib",
    ):
        EcsDeploymentConfig.from_dict(raw)
