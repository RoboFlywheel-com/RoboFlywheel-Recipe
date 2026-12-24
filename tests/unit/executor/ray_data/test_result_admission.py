from types import SimpleNamespace

import pytest
import ray

from recipe.executor.ray_data import result_admission as admission_module
from recipe.executor.ray_data.result_admission import NodeOutputAdmission


@pytest.fixture(autouse=True)
def placement_api(monkeypatch):
    groups = []

    def create(bundles, *, strategy, bundle_label_selector):
        group = SimpleNamespace(
            bundles=bundles,
            strategy=strategy,
            selector=bundle_label_selector,
            state="CREATED",
        )
        group.ready = lambda: group
        groups.append(group)
        return group

    monkeypatch.setattr(admission_module, "placement_group", create)
    monkeypatch.setattr(
        admission_module, "placement_group_table", lambda group: {"state": group.state}
    )
    monkeypatch.setattr(
        admission_module, "remove_placement_group", lambda group: setattr(group, "state", "REMOVED")
    )
    monkeypatch.setattr(
        admission_module,
        "available_resources_per_node",
        lambda: {node["NodeID"]: node["Resources"] for node in ray.nodes()},
    )
    monkeypatch.setattr(
        ray,
        "wait",
        lambda refs, **kwargs: (
            [ref for ref in refs if not hasattr(ref, "state") or ref.state == "CREATED"],
            [],
        ),
    )
    return groups


def _grant(gate):
    for _ in range(10):
        if gate.ready():
            return
    pytest.fail("admission did not become ready")


def test_inspection_does_not_acquire_and_eligible_node_binds_before_execution(
    monkeypatch, placement_api
):
    calls = []
    owner = SimpleNamespace(
        reserve_work=SimpleNamespace(remote=lambda rows: calls.append(rows) or "rpc"),
        release_work=SimpleNamespace(remote=lambda token: calls.append(token) or "released"),
    )
    nodes = [
        {"Alive": True, "NodeID": "a" * 56, "Resources": {"CPU": 1}},
        {"Alive": True, "NodeID": "b" * 56, "Resources": {"CPU": 4, "custom": 1}},
    ]
    monkeypatch.setattr(ray, "nodes", lambda: nodes)
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ("token", 100) if ref == "rpc" else None)
    gate = NodeOutputAdmission(
        {"a" * 56: owner, "b" * 56: owner}, 100, {"num_cpus": 2, "resources": {"custom": 1}}
    )
    assert gate() == {} and not calls
    assert not gate.ready()
    assert calls == [100]
    _grant(gate)
    assert gate.granted == ("b" * 56, "token")
    gate.active, gate.granted = gate.granted, None
    strategy = gate()["scheduling_strategy"]
    assert strategy.placement_group is placement_api[0]
    assert strategy.placement_group_bundle_index == 0
    assert placement_api[0].bundles == [{"CPU": 2, "custom": 1}]
    assert placement_api[0].selector == [{"ray.io/node-id": "b" * 56}]
    gate.release(gate.active)
    assert calls[-1] == "token"
    assert placement_api[0].state == "REMOVED"


def test_unused_grant_is_released_and_impossible_capacity_fails(monkeypatch):
    released = []
    owner = SimpleNamespace(
        reserve_work=SimpleNamespace(remote=lambda rows: "pending"),
        release_work=SimpleNamespace(remote=lambda token: released.append(token)),
    )
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"Alive": True, "NodeID": "n", "Resources": {"CPU": 1}}]
    )
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ("unused", 1) if ref else None)
    gate = NodeOutputAdmission({"n": owner}, 1, {})
    assert not gate.ready()
    gate.close()
    assert released == ["unused"]

    def too_large(*args, **kwargs):
        raise ValueError("batch exceeds memory")

    monkeypatch.setattr(ray, "get", too_large)
    monkeypatch.setattr(ray, "wait", lambda refs, **kwargs: (refs, []))
    assert not gate.ready()
    with pytest.raises(ValueError, match="cannot fit any eligible"):
        gate.ready()
    assert gate.pending is None
    gate.close()  # Cleanup must not repeat a failed RPC and replace the original error.


def test_unresponsive_node_control_fails_with_bounded_wait(monkeypatch):
    monkeypatch.setattr(ray, "wait", lambda refs, **kwargs: ([], refs))
    monkeypatch.setattr("recipe.executor.ray_data.result_admission.monotonic", lambda: 31)
    gate = NodeOutputAdmission(
        {}, 1, {}, candidates=["node"], pending="rpc", pending_node="node", pending_since=0
    )
    with pytest.raises(TimeoutError, match="node_id=node"):
        gate.ready()


def test_busy_nodes_are_skipped_without_reserving_memory(monkeypatch):
    reserved = []
    owner = SimpleNamespace(reserve_work=SimpleNamespace(remote=lambda rows: reserved.append(rows)))
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {"Alive": True, "NodeID": "busy", "Resources": {"CPU": 8}},
            {"Alive": True, "NodeID": "free", "Resources": {"CPU": 8}},
        ],
    )
    monkeypatch.setattr(
        admission_module, "available_resources_per_node", lambda: {"busy": {}, "free": {"CPU": 2}}
    )
    gate = NodeOutputAdmission({"busy": owner, "free": owner}, 1, {"num_cpus": 1})
    assert not gate.ready()
    assert gate.pending_node == "free" and reserved == [1]


def test_no_cpu_available_defers_without_holding_memory(monkeypatch):
    owner = SimpleNamespace(
        reserve_work=SimpleNamespace(remote=lambda rows: pytest.fail("busy node"))
    )
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {"Alive": True, "NodeID": "busy", "Resources": {"CPU": 1}},
        ],
    )
    monkeypatch.setattr(admission_module, "available_resources_per_node", lambda: {"busy": {}})
    gate = NodeOutputAdmission({"busy": owner}, 1, {"num_cpus": 1})
    assert not gate.ready() and gate.pending is None and gate.granted is None


def test_cpu_taken_during_group_creation_releases_and_uses_another_node(monkeypatch, placement_api):
    released = []
    owners = {
        node: SimpleNamespace(
            reserve_work=SimpleNamespace(remote=lambda rows: "rpc"),
            release_work=SimpleNamespace(remote=lambda token, node=node: released.append(node)),
        )
        for node in ("a", "b")
    }
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [{"Alive": True, "NodeID": node, "Resources": {"CPU": 1}} for node in owners],
    )
    available = {"a": {"CPU": 1}, "b": {"CPU": 1}}
    monkeypatch.setattr(admission_module, "available_resources_per_node", lambda: available)
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ("token", 100) if ref == "rpc" else None)
    gate = NodeOutputAdmission(owners, 1, {"num_cpus": 1})
    assert not gate.ready() and not gate.ready()
    assert gate.granted == ("a", "token")
    placement_api[0].state = "PENDING"
    available["a"] = {}
    _grant(gate)
    assert gate.granted == ("b", "token")
    assert placement_api[0].state == "REMOVED" and released == ["a"]
    gate.close()
    assert released == ["a", "b"] and all(g.state == "REMOVED" for g in placement_api)


def test_failed_placement_is_reported_instead_of_waiting_forever(monkeypatch, placement_api):
    owner = SimpleNamespace(
        reserve_work=SimpleNamespace(remote=lambda rows: "rpc"),
        release_work=SimpleNamespace(remote=lambda token: None),
    )
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"Alive": True, "NodeID": "a", "Resources": {"CPU": 1}}]
    )
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ("token", 100) if ref == "rpc" else None)
    gate = NodeOutputAdmission({"a": owner}, 1, {"num_cpus": 1})
    assert not gate.ready() and not gate.ready()
    placement_api[0].state = "REMOVED"
    with pytest.raises(RuntimeError, match="placement.*REMOVED"):
        gate.ready()
    gate.close()


@pytest.mark.parametrize("failure_phase", ["pending", "release"])
def test_close_attempts_all_reservations_when_one_owner_fails(
    monkeypatch, placement_api, failure_phase
):
    released = []
    owners = {
        node: SimpleNamespace(
            reserve_work=SimpleNamespace(remote=lambda rows: "rpc"),
            release_work=SimpleNamespace(remote=lambda token, node=node: f"release:{node}"),
        )
        for node in ("a", "b")
    }
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [{"Alive": True, "NodeID": node, "Resources": {"CPU": 1}} for node in owners],
    )

    def get(ref, **kwargs):
        if ref == "rpc":
            return "token", 100
        if ref == "failed-pending" or (ref == "release:a" and failure_phase == "release"):
            raise RuntimeError("owner a failed")
        if isinstance(ref, str) and ref.startswith("release:"):
            released.append(ref)

    monkeypatch.setattr(ray, "get", get)
    gate = NodeOutputAdmission(owners, 1, {"num_cpus": 1})
    for _ in range(2):
        _grant(gate)
        gate.active, gate.granted = gate.granted, None
    assert len(placement_api) == 2
    if failure_phase == "pending":
        gate.pending, gate.pending_node = "failed-pending", "a"
    with pytest.raises(RuntimeError) as failure:
        gate.close()
    assert "owner a failed" in str(failure.value.__cause__ or failure.value)
    assert all(group.state == "REMOVED" for group in placement_api)
    assert "release:b" in released


def test_prepared_group_keeps_reservation_until_compute_ready(monkeypatch, placement_api):
    released = []
    owner = SimpleNamespace(
        reserve_work=SimpleNamespace(remote=lambda rows: "rpc"),
        release_work=SimpleNamespace(remote=lambda token: released.append(token)),
    )
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"Alive": True, "NodeID": "a", "Resources": {"CPU": 1}}]
    )
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ("token", 100) if ref == "rpc" else None)
    gate = NodeOutputAdmission({"a": owner}, 1, {"num_cpus": 1})
    assert not gate.ready() and not gate.ready()
    placement_api[0].state = "PREPARED"
    monkeypatch.setattr(admission_module, "available_resources_per_node", lambda: {"a": {}})
    assert not gate.ready()
    assert gate.granted == ("a", "token") and not released
    placement_api[0].state = "CREATED"
    assert gate.ready()
    gate.close()
    assert released == ["token"] and placement_api[0].state == "REMOVED"
