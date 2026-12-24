from __future__ import annotations

# ruff: noqa: E402, I001

import shutil
import tempfile
from pathlib import Path

import pytest

ray = pytest.importorskip("ray")
from ray.cluster_utils import Cluster

from recipe.common.core.errors import ConfigurationError
from recipe.executor.stage_cpu import validate_cpu_node_admission

pytestmark = pytest.mark.ray


def test_two_ray_nodes_cannot_pool_cpu_for_one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    temporary = tempfile.mkdtemp(prefix="rfc-cpu-nodes-", dir="/tmp")
    monkeypatch.setenv("RAY_TMPDIR", temporary)
    Path(temporary, "ray").mkdir()
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=4, include_dashboard=False, temp_dir=temporary)
        cluster.add_node(num_cpus=4)
        ray.init(address=cluster.address)
        assert ray.cluster_resources()["CPU"] == 8
        nodes = ray.nodes()
        assert sum(bool(n["Alive"]) for n in nodes) == 2
        with pytest.raises(ConfigurationError, match="cannot fit one alive node"):
            validate_cpu_node_admission(
                stage_name="eight-cpu-worker", requests={"num_cpus": 8}, nodes=nodes
            )
        validate_cpu_node_admission(
            stage_name="four-cpu-worker", requests={"num_cpus": 4}, nodes=nodes
        )
    finally:
        ray.shutdown()
        cluster.shutdown()
        shutil.rmtree(temporary, ignore_errors=True)
