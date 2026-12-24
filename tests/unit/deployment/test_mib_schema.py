from pathlib import Path

import pytest
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.configuration import DeploymentProfile
from recipe.executor.memory import ExecutionMemoryProfile


def test_default_task_limit_is_256_mib_across_author_and_effective_profiles(tmp_path: Path) -> None:
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    expected = 268435456
    assert profile.memory.max_serialized_task_bytes == expected
    assert ExecutionMemoryProfile().max_serialized_task_bytes == expected
    assert ExecutionMemoryProfile.from_dict({}).max_serialized_task_bytes == expected
    assert profile.to_dict()["execution"]["max_serialized_task_mib"] == 256
    assert profile.freeze().thaw().memory.max_serialized_task_bytes == expected


def test_schema_three_mib_compiles_and_round_trips(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["execution"] = {"max_serialized_task_mib": 0.5}
    raw["runtime"]["checkpoint_lmdb_map_size_mib"] = 1.25
    profile = DeploymentProfile.from_dict(raw)
    assert profile.memory.max_serialized_task_bytes == 524288
    assert profile.runtime.checkpoint.lmdb_map_size_bytes == 1310720
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert profile.freeze().thaw() == profile


@pytest.mark.parametrize("version", ["1", "2", 3, None])
def test_old_or_non_string_versions_are_rejected(tmp_path: Path, version: object) -> None:
    raw = deployment_document(tmp_path)
    raw["schema_version"] = version
    with pytest.raises(ConfigurationError, match="string '3'"):
        DeploymentProfile.from_dict(raw)


@pytest.mark.parametrize("value", [True, -1, 0, float("inf"), 0.0000001])
def test_serialized_task_mib_must_be_exact_positive_bytes(tmp_path: Path, value: object) -> None:
    raw = deployment_document(tmp_path)
    raw["execution"] = {"max_serialized_task_mib": value}
    with pytest.raises(ConfigurationError):
        DeploymentProfile.from_dict(raw)
