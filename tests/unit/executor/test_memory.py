from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError, ContractError
from recipe.executor.memory import ExecutionMemoryProfile


def test_serialized_source_boundary_allows_equality() -> None:
    profile = ExecutionMemoryProfile(max_serialized_task_bytes=32)
    profile.validate_serialized_task(b"x" * 32, task_id="task", run_id="run")
    with pytest.raises(ContractError, match="task_bytes=33 limit_bytes=32"):
        profile.validate_serialized_task(b"x" * 33, task_id="task", run_id="run")


@pytest.mark.parametrize(
    "field",
    [
        "ray_object_store_bytes",
        "max_inline_bytes_per_episode",
        "max_inline_bytes_per_task",
        "max_inflight_bytes_per_worker",
    ],
)
def test_retired_effective_memory_fields_fail(field: str) -> None:
    with pytest.raises(ConfigurationError, match="retired"):
        ExecutionMemoryProfile.from_dict({field: 1024})


def test_spill_must_be_bound_to_absolute_worker_path(tmp_path: Path) -> None:
    profile = ExecutionMemoryProfile(ray_spill_directory=tmp_path / "ray-spill")
    assert ExecutionMemoryProfile.from_dict(profile.to_dict()) == profile
    with pytest.raises(ConfigurationError, match="absolute"):
        ExecutionMemoryProfile(ray_spill_directory=Path("spill"))
