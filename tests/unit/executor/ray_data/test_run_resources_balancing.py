"""CPU placement uses held authorizations, not a deployment-specific node count."""

from collections import Counter

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.executor.ray_data.run_resources import RunResourceBroker


def scope(generation="1", group="compute"):
    return {"phase": "stage1", "generation": generation, "group": group}


@pytest.mark.parametrize("count", [31, 32])
@pytest.mark.parametrize("mode", ["initial", "cohort_expansion", "resident_expansion"])
def test_cpu_actor_initial_cohort_and_expansion_balance_all_six_nodes(count, mode):
    broker = RunResourceBroker({f"n{i}": {"CPU": 10, "memory": 24} for i in range(6)})
    minimum = count if mode == "initial" else 1
    broker.register_group(scope(), count, {"CPU": 1, "memory": 2}, minimum, count)
    broker.register_group(scope(group="writer"), 1, {"CPU": 1}, role="drain")
    grants = broker.request_actor_cohort(scope(), "minimum")
    if mode == "cohort_expansion":
        grants += broker.request_actor_cohort(scope(), "expansion", count=count - 1)
    elif mode == "resident_expansion":
        grants += [broker.request(scope(), str(i), "resident") for i in range(count - 1)]
    counts = Counter(grant["node_id"] for grant in grants)
    assert len(grants) == count and len(counts) == 6
    assert max(counts.values()) - min(counts.values()) <= 1
    assert broker.snapshot()["grant_count"] == count


@pytest.mark.parametrize("kind", ["task", "drain", "helper"])
def test_cpu_calls_balance_reservations_before_submission(kind):
    broker = RunResourceBroker({f"n{i}": {"CPU": 10} for i in range(6)})
    broker.register_group(scope(), 32, {"CPU": 1})
    grants = [broker.request(scope(), str(i), kind) for i in range(32)]
    counts = Counter(grant["node_id"] for grant in grants)
    assert len(counts) == 6 and sorted(counts.values()) == [5, 5, 5, 5, 6, 6]
    assert all(grant["state"] == "granted" for grant in grants)
    assert broker.snapshot()["used"] == {node: {"CPU": count} for node, count in counts.items()}


def test_queued_cpu_tasks_balance_by_authorized_cpu_instead_of_task_count():
    capacities = {f"n{i}": {"CPU": 10} for i in range(6)}
    broker = RunResourceBroker(capacities, lambda: {node: {"CPU": 0} for node in capacities})
    broker.register_group(scope(), 32, {"CPU": 1})
    for index, cpu in enumerate([0.5, 1.5] * 12):
        assert broker.request(scope(), str(index), "task", {"CPU": cpu}) is not None
    used = [resources["CPU"] for resources in broker.snapshot()["used"].values()]
    assert sum(used) == 24 and max(used) - min(used) <= 1.5
    assert all(cpu > 0 for cpu in used)


@pytest.mark.parametrize("kind", ["task", "drain", "helper", "resident"])
def test_cpu_placement_weights_heterogeneous_capacity(kind):
    broker = RunResourceBroker({"small": {"CPU": 2}, "medium": {"CPU": 4}, "large": {"CPU": 8}})
    broker.register_group(scope(), 14, {"CPU": 1}, int(kind == "resident"), 7)
    grants = [broker.request(scope(), str(i), kind) for i in range(7)]
    assert Counter(grant["node_id"] for grant in grants) == {"small": 1, "medium": 2, "large": 4}


def test_actor_density_uses_slots_limited_by_declared_memory_and_custom_resources():
    broker = RunResourceBroker(
        {
            "memory_limited": {"CPU": 8, "memory": 2, "custom": 8},
            "custom_limited": {"CPU": 8, "memory": 8, "custom": 4},
            "cpu_limited": {"CPU": 8, "memory": 16, "custom": 16},
        }
    )
    broker.register_group(scope(), 7, {"CPU": 1, "memory": 1, "custom": 1}, 7, 7)
    grants = broker.request_actor_cohort(scope(), "minimum")
    assert Counter(grant["node_id"] for grant in grants) == {
        "memory_limited": 1,
        "custom_limited": 2,
        "cpu_limited": 4,
    }


@pytest.mark.parametrize("kind", ["task", "resident"])
def test_same_group_density_precedes_other_group_run_load(kind):
    broker = RunResourceBroker({"a": {"CPU": 10}, "b": {"CPU": 10}})
    broker.register_group(scope(), 10, {"CPU": 1}, 0, 10)
    other = scope(group="other")
    broker.register_group(other, 10, {"CPU": 1})
    broker.request(scope(), "same", kind, node_hint="a")
    broker.request(other, "unrelated", "task", {"CPU": 4}, node_hint="b")
    assert broker.request(scope(), "balanced", kind)["node_id"] == "b"


@pytest.mark.parametrize("kind", ["task", "resident"])
@pytest.mark.parametrize("state", ["granted", "submitted", "started", "revoking"])
def test_run_density_breaks_equal_group_density(kind, state):
    broker = RunResourceBroker({"a": {"CPU": 10}, "b": {"CPU": 10}})
    broker.register_group(scope(), 10, {"CPU": 1}, 0, 10)
    other = scope(group="other")
    broker.register_group(other, 10, {"CPU": 1})
    held = broker.request(other, "unrelated", "task", {"CPU": 4}, node_hint="a")
    if state != "granted":
        broker.submitted(held["token"])
    if state == "started":
        broker.started(held["token"])
    if state == "revoking":
        broker.cancel_unstarted(held["token"])
    cursor = broker.request(other, "rotate", "task", node_hint="b")
    broker.confirm_terminal(cursor["token"])
    assert broker.request(scope(), "balanced", kind)["node_id"] == "b"


def test_tasks_prefer_real_runnable_node_before_same_group_and_run_density():
    available = {"queued": {"CPU": 0}, "runnable": {"CPU": 8}}
    broker = RunResourceBroker({node: {"CPU": 8} for node in available}, lambda: available)
    broker.register_group(scope(), 10, {"CPU": 1})
    held = broker.request(scope(), "held", "task", {"CPU": 4}, node_hint="runnable")
    broker.started(held["token"])
    assert broker.request(scope(), "next", "task")["node_id"] == "runnable"
    assert broker.request(scope(), "hint", "task", node_hint="queued")["node_id"] == "queued"


@pytest.mark.parametrize("kind", ["task", "resident"])
def test_balancing_excludes_missing_nodes_and_declared_memory_or_custom_rejection(kind):
    capacities = {node: {"CPU": 4, "memory": 4, "custom": 1} for node in ("gone", "a", "b", "c")}
    available = {
        "a": {"CPU": 4, "memory": 0, "custom": 1},
        "b": {"CPU": 4, "memory": 4, "custom": 0},
        "c": {"CPU": 4, "memory": 4, "custom": 1},
    }
    broker = RunResourceBroker(capacities, lambda: available)
    broker.register_group(scope(), 4, {"CPU": 1, "memory": 1, "custom": 1}, 0, 4)
    # Tasks preserve native-Ray queuing under Run quota; physical resident
    # requests must exclude the memory/custom-rejected nodes altogether.
    assert broker.request(scope(), "next", kind)["node_id"] == "c"
    if kind == "resident":
        assert broker.request(scope(), "blocked", kind) is None
        assert broker.snapshot()["grant_count"] == 1


@pytest.mark.parametrize("kind", ["task", "resident"])
def test_cpu_balancing_respects_node_hint_and_impossible_resource_shape(kind):
    broker = RunResourceBroker({"a": {"CPU": 4}, "b": {"CPU": 4}})
    broker.register_group(scope(), 8, {"CPU": 1}, 0, 8)
    grants = [broker.request(scope(), str(i), kind, node_hint="a") for i in range(3)]
    assert {grant["node_id"] for grant in grants} == {"a"}
    assert broker.request(scope(), "balanced", kind)["node_id"] == "b"
    with pytest.raises(ConfigurationError, match="cannot fit any node"):
        broker.request(scope(), "oversized", kind, {"CPU": 5})


@pytest.mark.parametrize("kind", ["task", "resident"])
def test_preflight_and_admission_probes_do_not_move_cpu_rotation(kind):
    broker = RunResourceBroker({"a": {"CPU": 4}, "b": {"CPU": 4}, "c": {"CPU": 4}})
    broker.register_group(scope(), 8, {"CPU": 1}, 0, 8)
    first = broker.request(scope(), "first", kind)
    assert first["node_id"] == "a"
    broker.confirm_terminal(first["token"])
    for _ in range(3):
        broker.preflight()
        assert broker.can_admit(scope(), {"CPU": 1})
        assert broker.can_start_generation(scope())
        assert broker.helper_spare(scope())
    assert broker.request(scope(), "second", kind)["node_id"] == "b"


@pytest.mark.parametrize("kind", ["task", "resident"])
def test_old_generation_and_revoking_grants_remain_in_cpu_density_until_terminal(kind):
    broker = RunResourceBroker({"a": {"CPU": 4}, "b": {"CPU": 4}})
    broker.register_group(scope(), 8, {"CPU": 1}, 0, 8)
    held = broker.request(scope(), "held", kind, node_hint="a")
    broker.submitted(held["token"])
    assert not broker.cancel_unstarted(held["token"])
    broker.close_scope(scope())
    newer = scope(generation="2")
    broker.register_group(newer, 8, {"CPU": 1}, 0, 8)
    next_grant = broker.request(newer, "next", kind)
    assert next_grant["node_id"] == "b"
    assert broker.snapshot()["used"] == {"a": {"CPU": 1}, "b": {"CPU": 1}}
    assert not broker.release(held["token"])
    broker.confirm_terminal(held["token"])
    assert broker.request(newer, "replacement", kind)["node_id"] == "a"


def test_infeasible_cohort_does_not_advance_rotation_or_partially_reserve():
    available = {"a": {"CPU": 1}, "b": {"CPU": 0}}
    broker = RunResourceBroker({node: {"CPU": 2} for node in available}, lambda: available)
    broker.register_group(scope(), 4, {"CPU": 1}, 2, 4)
    assert broker.request_actor_cohort(scope(), "minimum") is None
    assert broker.snapshot()["grant_count"] == 0
    broker.cancel_request(scope(), "minimum")
    available["b"]["CPU"] = 1
    grants = broker.request_actor_cohort(scope(), "retry")
    assert [grant["node_id"] for grant in grants] == ["a", "b"]


@pytest.mark.parametrize("nodes,cpu,actors,drain_cpu", [(6, 8, 32, 8), (2, 200, 300, 100)])
@pytest.mark.parametrize("drain_first", [False, True])
def test_balancing_preserves_a_feasible_drain_grant(nodes, cpu, actors, drain_cpu, drain_first):
    broker = RunResourceBroker({f"n{i}": {"CPU": cpu} for i in range(nodes)})
    broker.register_group(scope(), actors, {"CPU": 1}, actors, actors)
    writer = scope(group="writer")
    broker.register_group(writer, 1, {"CPU": drain_cpu}, role="drain")
    broker.preflight()
    drain = broker.request(writer, "write", "drain") if drain_first else None
    grants = broker.request_actor_cohort(scope(), "minimum")
    assert len(grants) == actors
    if not drain_first:
        drain = broker.request(writer, "write", "drain")
    counts = Counter(grant["node_id"] for grant in grants)
    assert counts[drain["node_id"]] + drain_cpu <= cpu
    if nodes == 6:
        assert sorted(counts.values()) == [6, 6, 6, 7, 7]


def test_first_fit_fallback_keeps_capacity_for_another_minimum_actor_cohort():
    broker = RunResourceBroker({"a": {"CPU": 16}, "b": {"CPU": 16}})
    broker.register_group(scope(), 16, {"CPU": 1}, 16, 16)
    large = scope(group="large")
    broker.register_group(large, 1, {"CPU": 16}, 1, 1)
    broker.preflight()
    small_grants = broker.request_actor_cohort(scope(), "small")
    (large_grant,) = broker.request_actor_cohort(large, "large")
    assert len(small_grants) == 16
    assert all(grant["node_id"] != large_grant["node_id"] for grant in small_grants)


def test_gpu_and_zero_cpu_requests_keep_existing_order_and_do_not_move_cpu_cursor():
    broker = RunResourceBroker({"a": {"CPU": 8, "GPU": 4}, "b": {"CPU": 8, "GPU": 4}})
    broker.register_group(scope(), 8, {"CPU": 1}, 0, 8)
    gpu = broker.request(scope(), "gpu", "task", {"CPU": 1, "GPU": 1})
    assert gpu["node_id"] == "a"
    broker.confirm_terminal(gpu["token"])
    control = broker.request(scope(), "control", "task", {})
    assert control["node_id"] == "a"
    assert broker.request(scope(), "cpu", "task")["node_id"] == "a"
