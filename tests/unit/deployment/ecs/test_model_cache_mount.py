"""Tests for the model cache mount (TORCH_HOME/HF_HOME injection channel)."""

from __future__ import annotations

import pytest
from tests.ecs_deployment_fakes import valid_ecs_dict

from recipe.deployment.ecs import EcsDeploymentConfig, EcsDeploymentError


def test_model_cache_root_defaults_to_none() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    assert config.mounts.model_cache_root is None


def test_model_cache_root_must_be_absolute() -> None:
    raw = valid_ecs_dict()
    raw["mounts"]["model_cache_root"] = "models/vipe"

    with pytest.raises(EcsDeploymentError, match="model_cache_root"):
        EcsDeploymentConfig.from_dict(raw)


def test_model_cache_root_must_live_under_nas_root() -> None:
    raw = valid_ecs_dict()
    raw["mounts"]["model_cache_root"] = "/data/models/vipe"

    with pytest.raises(EcsDeploymentError, match="under ecs.mounts.nas_root"):
        EcsDeploymentConfig.from_dict(raw)

    raw["mounts"]["model_cache_root"] = "/mnt/shared/models/vipe"
    config = EcsDeploymentConfig.from_dict(raw)
    assert config.mounts.model_cache_root == "/mnt/shared/models/vipe"


def test_model_cache_root_must_not_equal_nas_root() -> None:
    raw = valid_ecs_dict()
    raw["mounts"]["model_cache_root"] = "/mnt/shared"

    with pytest.raises(EcsDeploymentError, match="under ecs.mounts.nas_root"):
        EcsDeploymentConfig.from_dict(raw)
