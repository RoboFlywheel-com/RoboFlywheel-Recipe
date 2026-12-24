"""Result admission must preserve progress with persistent Actors on other nodes."""

from __future__ import annotations

import time
from collections.abc import Iterator

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from ray.cluster_utils import Cluster  # noqa: E402
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy  # noqa: E402

from recipe.executor.ray_data.object_transport import NodeResultOwner  # noqa: E402
from recipe.executor.ray_data.result_admission import NodeOutputAdmission  # noqa: E402


@ray.remote(num_cpus=1)
class CpuHolder:
    def ready(self) -> str:
        return ray.get_runtime_context().get_node_id()


@ray.remote(num_cpus=1, max_retries=0)
def identify_node() -> str:
    return ray.get_runtime_context().get_node_id()


@pytest.fixture
def two_nodes() -> Iterator[tuple[str, str, dict]]:
    cluster = Cluster()
    try:
        for _ in range(2):
            cluster.add_node(num_cpus=1, object_store_memory=96 * 1024**2)
        ray.init(address=cluster.address, log_to_driver=False)
        nodes = [node["NodeID"] for node in ray.nodes() if node["Alive"]]
        assert len(nodes) == 2
        owners = {
            node: ray.remote(NodeResultOwner)
            .options(
                num_cpus=0, scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
            )
            .remote(budget_bytes=32 * 1024**2)
            for node in nodes
        }
        ray.get([owner.snapshot.remote() for owner in owners.values()])
        yield nodes[0], nodes[1], owners
    finally:
        ray.shutdown()
        cluster.shutdown()


def _admit(gate: NodeOutputAdmission) -> None:
    deadline = time.monotonic() + 15
    while not gate.ready():
        assert time.monotonic() < deadline, "Writer admission did not progress"
        time.sleep(0.05)
    gate.active, gate.granted = gate.granted, None


def test_writer_uses_spare_node_while_first_node_has_persistent_actor(two_nodes) -> None:
    first, second, owners = two_nodes
    holder = CpuHolder.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(first, soft=False)
    ).remote()
    assert ray.get(holder.ready.remote(), timeout=15) == first
    gate = NodeOutputAdmission(owners, 1, {"num_cpus": 1})
    try:
        _admit(gate)
        assert gate.active[0] == second, "Writer was bound to the node with no available CPU"
        assert ray.get(identify_node.options(**gate()).remote(), timeout=10) == second
        gate.release(gate.active)
        assert all(
            snap["work_reserved_bytes"] == 0
            for snap in ray.get([owner.snapshot.remote() for owner in owners.values()])
        )
    finally:
        gate.close()


def test_admitted_cpu_cannot_be_taken_by_a_new_actor(two_nodes) -> None:
    _, second, owners = two_nodes
    gate = NodeOutputAdmission({second: owners[second]}, 1, {"num_cpus": 1})
    try:
        _admit(gate)
        competitor = CpuHolder.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(second, soft=False)
        ).remote()
        waiting = competitor.ready.remote()
        ready, _ = ray.wait([waiting], timeout=1)
        assert not ready, "Another Actor stole the Writer's admitted CPU"
        assert ray.get(identify_node.options(**gate()).remote(), timeout=10) == second
        gate.release(gate.active)
        assert ray.get(waiting, timeout=10) == second
    finally:
        gate.close()


def test_close_releases_admitted_cpu_and_memory_without_submitting(two_nodes) -> None:
    _, second, owners = two_nodes
    gate = NodeOutputAdmission({second: owners[second]}, 1, {"num_cpus": 1})
    _admit(gate)
    gate.close()
    gate.close()
    assert (
        ray.get(
            identify_node.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(second, soft=False)
            ).remote(),
            timeout=10,
        )
        == second
    )
    assert ray.get(owners[second].snapshot.remote())["work_reserved_bytes"] == 0


def test_retained_result_blocks_next_batch_until_driver_releases_it(two_nodes) -> None:
    _, second, owners = two_nodes
    owner = owners[second]
    gate = NodeOutputAdmission({second: owner}, 1, {"num_cpus": 1})
    retained = None
    try:
        _admit(gate)
        first = gate.active
        ray.get(owner.observe_work.remote(first[1], 5 * 1024**2, 1))
        retained = ray.get(owner.take_result_lease.remote(first[1], 5 * 1024**2))
        gate.release(first)
        for _ in range(10):
            assert not gate.ready(), "Retained results must backpressure the next batch"
            time.sleep(0.05)
        assert ray.get(owner.snapshot.remote())["reserved_bytes"] == 5 * 1024**2
        ray.get(owner.release.remote(retained))
        retained = None
        _admit(gate)
        ray.get(owner.observe_work.remote(gate.active[1], 20 * 1024**2, 1))
        assert ray.get(identify_node.options(**gate()).remote(), timeout=10) == second
        assert ray.get(owner.snapshot.remote())["total_reserved_bytes"] == 32 * 1024**2
        gate.release(gate.active)
        assert ray.get(owner.snapshot.remote())["total_reserved_bytes"] == 0
    finally:
        if retained is not None:
            ray.get(owner.release.remote(retained))
        gate.close()
