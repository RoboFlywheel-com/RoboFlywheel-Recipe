# ruff: noqa: E402
from collections.abc import Iterator
from pathlib import Path

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.govern.checkpoint import RunCheckpointRecord, create_run_checkpoint
from recipe.govern.checkpoint.ray_actor import (
    create_or_get_checkpoint_actor,
    shutdown_checkpoint_actor,
)


@pytest.fixture
def local_ray_cluster(tmp_path: Path) -> Iterator[None]:
    ray.init(address="local", num_cpus=2, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


def test_checkpoint_actor_is_hard_bound_to_real_head(
    local_ray_cluster: None, tmp_path: Path
) -> None:
    root = tmp_path / "checkpoints"
    create_run_checkpoint(root, record=RunCheckpointRecord("head-run", "a" * 64, "b" * 64))
    actor = create_or_get_checkpoint_actor(
        root, run_id="head-run", result_protocol="result-shard/v1"
    )
    try:
        description = ray.get(actor.describe.remote())
        head = next(
            node
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("node:__internal_head__")
        )
        assert description["node_id"] == head["NodeID"]
        assert description["node_id"] == ray.get_runtime_context().get_node_id()
        assert ray.get(actor.lookup_result_tasks.remote(["missing"])) == [None]
    finally:
        shutdown_checkpoint_actor(run_id="head-run")
