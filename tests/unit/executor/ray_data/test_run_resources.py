"""Ledger tests use synthetic capacities; they do not validate real GPU scheduling."""

from __future__ import annotations

import asyncio

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.executor.ray_data.run_resources import (
    RunResourceBroker,
    RunResourceScope,
    create_run_resource_scope,
    normalize_resources,
)


def scope(phase="stage1", generation="1", group="compute"):
    return {"phase": phase, "generation": generation, "group": group}


def register(broker, identity=None, *, cap=8, resources=None, **kwargs):
    identity = identity or scope()
    broker.register_group(identity, cap, resources or {"num_cpus": 1}, **kwargs)
    return identity


@pytest.mark.parametrize("gpu", [False, True])
def test_serial_phases_validate_independently_and_retire_only_after_release(gpu):
    capacities = {"n": {"CPU": 4, "GPU": 1} if gpu else {"CPU": 4}}
    broker = RunResourceBroker(capacities)
    resources = {"num_cpus": 2, **({"num_gpus": 1} if gpu else {})}

    def declarations(phase):
        return (
            dict(scope=scope(phase), cap=1, resources=resources, actor_min=1, actor_max=1),
            dict(scope=scope(phase, group="drain"), cap=1, resources={"CPU": 1}, role="drain"),
        )

    before = broker.snapshot()
    for phase in ("stage1", "stage2"):
        broker.validate_groups(declarations(phase))
    after = broker.snapshot()
    for key in ("active_generations", "phase_watermarks", "counters", "slots_remaining_by_group"):
        assert after[key] == before[key]
    for declaration in declarations("stage1"):
        broker.register_group(**declaration)
    broker.preflight()
    held = broker.request_actor_cohort(scope(), "minimum")[0]
    broker.started(held["token"])
    broker.set_phase_pressure("stage1", normal_demand=0, producer_done=True)
    with pytest.raises(ConfigurationError, match="unconfirmed"):
        broker.retire_phase("stage1")
    broker.close_scope(scope())
    with pytest.raises(ConfigurationError, match="unconfirmed"):
        broker.retire_phase("stage1")
    broker.confirm_terminal(held["token"])
    broker.retire_phase("stage1")
    for declaration in declarations("stage2"):
        broker.register_group(**declaration)
    broker.preflight()
    assert broker.request_actor_cohort(scope("stage2"), "minimum")
    assert broker.snapshot()["retired_phases"] == ["stage1"]
    with pytest.raises(ConfigurationError, match="retired"):
        register(
            broker, scope(generation="2"), cap=1, resources=resources, actor_min=1, actor_max=1
        )
    with pytest.raises(ConfigurationError, match="retired"):
        broker.set_phase_pressure("stage1", normal_demand=1)
    assert broker.request(scope(), "late", "task") is None


def test_serial_validation_keeps_phase_internal_drain_and_node_fit_guarantees():
    broker = RunResourceBroker({"a": {"CPU": 2}, "b": {"CPU": 1}})
    with pytest.raises(ConfigurationError, match="coexist"):
        broker.validate_groups(
            (
                dict(scope=scope(), cap=1, resources={"CPU": 2}, actor_min=1, actor_max=1),
                dict(scope=scope(group="drain"), cap=1, resources={"CPU": 2}, role="drain"),
            )
        )
    assert broker.snapshot()["active_generations"] == 0


@pytest.mark.parametrize("kind", ["task", "helper", "resident"])
@pytest.mark.parametrize("state", ["granted", "submitted", "started", "revoking"])
def test_retirement_requires_all_grant_kinds_and_states_to_confirm(kind, state):
    broker = RunResourceBroker({"n": {"CPU": 4}})
    identity = register(broker, actor_min=int(kind == "resident"), actor_max=1)
    if kind == "resident":
        grant = broker.request_actor_cohort(identity, "held")[0]
    else:
        grant = broker.request(identity, "held", kind)
    with pytest.raises(ConfigurationError, match="producer"):
        broker.retire_phase("stage1")
    broker.set_phase_pressure("stage1", normal_demand=0, producer_done=True)
    if state != "granted":
        broker.submitted(grant["token"])
    if state == "started":
        broker.started(grant["token"])
    if state == "revoking":
        broker.cancel_unstarted(grant["token"])
    assert broker.grant_state(grant["token"]) == state
    with pytest.raises(ConfigurationError, match="unconfirmed"):
        broker.retire_phase("stage1")
    broker.confirm_terminal(grant["token"])
    broker.retire_phase("stage1")


def test_retirement_rejects_pending_work_and_does_not_mutate_live_phase():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    identity = register(broker)
    held = broker.request(identity, "held", "task")
    broker.started(held["token"])
    assert broker.request(identity, "pending", "task") is None
    broker.confirm_terminal(held["token"])
    broker.set_phase_pressure("stage1", normal_demand=0, producer_done=True)
    with pytest.raises(ConfigurationError, match="pending"):
        broker.retire_phase("stage1")
    assert not broker.scope_status(identity)["closed"]
    broker.cancel_request(identity, "pending")
    broker.retire_phase("stage1")
    assert broker.scope_status(identity)["closed"]


def test_retired_drain_does_not_reserve_downstream_helper_capacity():
    broker = RunResourceBroker({"n": {"CPU": 4}})
    register(broker, scope(group="drain"), resources={"CPU": 3}, role="drain")
    broker.set_phase_pressure("stage1", producer_done=True)
    broker.retire_phase("stage1")
    downstream = register(broker, scope("stage2"), resources={"CPU": 4})
    assert broker.request(downstream, "helper", "helper") is not None


def test_scope_is_backend_only_and_derivations_preserve_owner():
    owner = object()
    original = RunResourceScope(owner, "stage1", "1")
    derived = original.with_phase("stage2", "2").for_group("g").for_generation("3")
    assert derived.broker is owner
    assert derived.as_dict() == scope("stage2", "3", "g")
    assert original.group == ""


def test_pending_retarget_preserves_requirements_and_granted_requests_are_immutable():
    broker = RunResourceBroker({"a": {"CPU": 1}, "b": {"CPU": 1}})
    identity = register(broker, cap=3)
    held = broker.request(identity, "held", "task", node_hint="a")
    broker.submitted(held["token"])
    broker.started(held["token"])
    assert broker.request(identity, "work", "task", node_hint="a") is None
    before = broker.snapshot()
    with pytest.raises(ConfigurationError, match="pending resource request changed requirements"):
        broker.request(identity, "work", "task", node_hint="b")
    with pytest.raises(
        ConfigurationError, match="retargeting changed pending resource requirements"
    ):
        broker.retarget_request(identity, "work", "drain", node_hint="b")
    with pytest.raises(
        ConfigurationError, match="retargeting changed pending resource requirements"
    ):
        broker.retarget_request(identity, "work", "task", {"num_cpus": 0.5}, "b")
    with pytest.raises(
        ConfigurationError, match="retargeting changed pending resource requirements"
    ):
        broker.retarget_request(identity, "work", "task", node_hint="b", slot_units=0)
    after = broker.snapshot()
    for key in ("grants", "pending", "grant_count", "pending_count", "used"):
        assert after[key] == before[key]
    grant = broker.retarget_request(identity, "work", "task", node_hint="b")
    assert grant["node_id"] == "b"
    broker.submitted(grant["token"])
    broker.started(grant["token"])
    with pytest.raises(ConfigurationError, match="identity reused with changed requirements"):
        broker.retarget_request(identity, "work", "task", node_hint="a")
    assert broker.grant_state(grant["token"]) == "started"
    assert broker.grant_state(held["token"]) == "started"
    broker.confirm_terminal(grant["token"])
    broker.confirm_terminal(held["token"])
    assert broker.snapshot()["grant_count"] == 0


def test_retarget_notifies_when_the_old_fitting_binding_no_longer_blocks_a_peer():
    broker = RunResourceBroker({"a": {"CPU": 1}, "b": {"CPU": 1}})
    identity = register(broker, cap=4)
    peer = register(broker, scope("stage2", "1"), cap=1)
    held = [broker.request(identity, node, "task", node_hint=node) for node in ("a", "b")]
    for grant in held:
        broker.submitted(grant["token"])
        broker.started(grant["token"])
    assert broker.request(identity, "oldest", "task", node_hint="a") is None
    assert broker.request(peer, "next", "task", node_hint="a") is None
    broker.confirm_terminal(held[0]["token"])
    before = broker.progress(peer)["revision"]
    assert broker.retarget_request(identity, "oldest", "task", node_hint="b") is None
    assert broker.progress(peer)["revision"] > before
    assert [item["work_key"] for item in broker.snapshot()["pending"]] == ["oldest", "next"]
    grant = broker.request(peer, "next", "task", node_hint="a")
    assert grant["node_id"] == "a"
    broker.confirm_terminal(grant["token"])
    broker.confirm_terminal(held[1]["token"])
    broker.cancel_request(identity, "oldest")
    assert broker.snapshot()["pending_count"] == 0
    assert broker.snapshot()["grant_count"] == 0


def test_helpers_choose_remaining_ratio_and_rotate_equal_nodes():
    available = {"small": {"CPU": 8}, "large": {"CPU": 16}}
    broker = RunResourceBroker(available, lambda: available)
    identity = register(broker, cap=10)
    first = broker.request(identity, "first", "helper")
    assert first["node_id"] == "small"
    broker.confirm_terminal(first["token"])
    second = broker.request(identity, "second", "helper")
    assert second["node_id"] == "large"
    broker.confirm_terminal(second["token"])
    available["small"]["CPU"] = 2
    available["large"]["CPU"] = 8
    third = broker.request(identity, "third", "helper")
    assert third["node_id"] == "large"


def test_helper_placement_includes_gpu_and_pending_reservations():
    capacity = {"a": {"CPU": 16, "GPU": 2}, "b": {"CPU": 16, "GPU": 2}}
    available = {"a": {"CPU": 16, "GPU": 0.5}, "b": {"CPU": 8, "GPU": 2}}
    broker = RunResourceBroker(capacity, lambda: available)
    identity = register(broker, resources={"num_cpus": 2, "num_gpus": 0.5})
    grants = [broker.request(identity, str(i), "helper") for i in range(4)]
    assert [grant["node_id"] for grant in grants] == ["b", "b", "b", "a"]
    snapshot = broker.snapshot()
    assert snapshot["helpers_by_node"] == {"a": 1, "b": 3}
    assert snapshot["unstarted"]["b"] == {"CPU": 6, "GPU": 1.5}
    assert snapshot["free"]["b"] == {"CPU": 2, "GPU": 0.5}


def test_waiting_parent_quota_is_not_borrowed_even_when_ray_reports_idle():
    broker = RunResourceBroker({"n": {"CPU": 2}}, lambda: {"n": {"CPU": 2}})
    identity = register(broker, cap=3000)
    parent = broker.request(identity, "parent", "task", {"num_cpus": 2})
    broker.submitted(parent["token"])
    broker.started(parent["token"])
    assert broker.request(identity, "helper", "helper") is None
    snapshot = broker.snapshot()
    assert snapshot["ray_available"]["n"]["CPU"] == 2
    assert snapshot["quota_remaining"]["n"]["CPU"] == 0
    assert snapshot["slots_remaining_by_group"]["stage1/compute"] == 2999
    assert snapshot["pending"][0]["wait_reason"] == "run_resources"
    assert not broker.release(parent["token"])
    assert broker.confirm_terminal(parent["token"])
    assert broker.request(identity, "helper", "helper") is not None


def test_3000_call_limit_does_not_supply_3000_cpus():
    capacities = {str(i): {"CPU": 128} for i in range(15)}
    broker = RunResourceBroker(capacities)
    identity = register(broker, cap=3000)
    parents = [broker.request(identity, f"p-{i}", "task") for i in range(1532)]
    assert all(parents)
    helpers = [broker.request(identity, f"h-{i}", "helper") for i in range(388)]
    assert all(helpers)
    assert broker.request(identity, "excess", "helper") is None
    snapshot = broker.snapshot()
    assert snapshot["slots_by_group"]["stage1/compute"] == 1920
    assert snapshot["pending"][0]["wait_reason"] == "run_resources"
    assert all(values["CPU"] == 128 for values in snapshot["used"].values())


@pytest.mark.parametrize("raw", [{"CPU": -1}, {"GPU": float("inf")}, {"CPU": True}])
def test_invalid_resource_vectors_fail(raw):
    with pytest.raises(ConfigurationError, match="invalid resource"):
        normalize_resources(raw)


def test_ray_resources_normalized_and_fractional_gpu_is_node_local():
    assert normalize_resources(
        {"num_cpus": 1, "num_gpus": 0.25, "memory": 16, "resources": {"custom": 0.5}}
    ) == {
        "CPU": 1,
        "GPU": 0.25,
        "memory": 16,
        "custom": 0.5,
    }
    broker = RunResourceBroker({"cpu": {"CPU": 8}, "gpu": {"CPU": 2, "GPU": 1}})
    identity = register(broker, resources={"num_cpus": 1, "num_gpus": 0.5})
    first = broker.request(identity, "a", "task")
    second = broker.request(identity, "b", "task")
    assert first["node_id"] == second["node_id"] == "gpu"
    assert broker.request(identity, "c", "task") is None
    assert len(broker.snapshot()["grants"]) == 2
    with pytest.raises(ConfigurationError, match="cannot fit"):
        broker.request(identity, "d", "task", {"num_gpus": 2})


def test_total_capacity_and_stale_available_snapshot_never_duplicate_grants():
    broker = RunResourceBroker({"n": {"CPU": 2}}, lambda: {"n": {"CPU": 2}})
    identity = register(broker)
    first = broker.request(identity, "a", "task")
    assert broker.request(identity, "a", "task") == first
    assert broker.submitted(first["token"])
    second = broker.request(identity, "b", "task")
    assert second is not None
    assert broker.request(identity, "c", "task") is None
    assert broker.started(first["token"])
    assert broker.request(identity, "c", "task") is None


def test_started_grant_is_not_subtracted_twice_from_ray_available():
    available = {"n": {"CPU": 2}}
    broker = RunResourceBroker({"n": {"CPU": 2}}, lambda: available)
    identity = register(broker)
    first = broker.request(identity, "a", "task")
    broker.submitted(first["token"])
    broker.started(first["token"])
    available["n"]["CPU"] = 1
    assert broker.request(identity, "b", "task") is not None


def test_other_run_cpu_usage_queues_normal_work_without_exceeding_own_capacity():
    available = {"n": {"CPU": 1}}
    broker = RunResourceBroker({"n": {"CPU": 4}}, lambda: available)
    identity = register(broker)
    grants = [broker.request(identity, key, "task") for key in "abcd"]
    assert all(grant is not None for grant in grants)
    assert broker.request(identity, "b", "task") == grants[1]
    assert broker.request(identity, "e", "task") is None
    assert broker.snapshot()["used"]["n"]["CPU"] == 4
    assert broker.snapshot()["free"]["n"]["CPU"] == 0
    for grant in grants:
        assert broker.cancel_unstarted(grant["token"])
    assert broker.snapshot()["grant_count"] == 0
    assert broker.snapshot()["free"]["n"]["CPU"] == 1


def test_group_cap_aggregates_generations_and_helper_calls():
    broker = RunResourceBroker({"n": {"CPU": 8}})
    first_scope = register(broker, cap=1)
    second_scope = register(broker, scope(generation="2"), cap=1)
    first = broker.request(first_scope, "a", "task")
    assert broker.request(second_scope, "b", "task") is None
    assert broker.request(second_scope, "helper", "helper") is None
    broker.release(first["token"])
    assert broker.request(second_scope, "b", "task") is not None


def test_actor_residency_and_call_slots_are_separate():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    identity = register(broker, cap=1, actor_min=1, actor_max=1)
    resident = broker.request_actor_cohort(identity, "actors")[0]
    broker.submitted(resident["token"])
    broker.started(resident["token"])
    call = broker.request(identity, "a", "actor_call", {}, "n")
    assert call["resources"] == {} and resident["slot_units"] == 0
    assert broker.request(identity, "b", "actor_call", {}, "n") is None
    broker.cancel_request(identity, "b")
    broker.release(call["token"])
    assert broker.request(identity, "helper", "helper") is not None


def test_normal_demand_fences_unstarted_helpers_but_never_started_work():
    broker = RunResourceBroker({"n": {"CPU": 3}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"))
    running = broker.request(stage1, "running", "helper")
    broker.submitted(running["token"])
    broker.started(running["token"])
    submitted = broker.request(stage1, "submitted", "helper")
    broker.submitted(submitted["token"])
    granted = broker.request(stage1, "granted", "helper")
    normal = broker.request(stage2, "normal", "task")
    assert normal is not None
    assert broker.grant_state(running["token"]) == "started"
    assert broker.grant_state(granted["token"]) == "revoked"
    assert broker.grant_state(submitted["token"]) == "revoking"
    assert not broker.started(submitted["token"])
    assert not broker.release(submitted["token"])
    assert len(broker.snapshot()["grants"]) == 3
    assert broker.confirm_terminal(submitted["token"])
    assert broker.grant_state(submitted["token"]) == "terminal"


def test_start_wins_revoke_race_without_killing_running_helper():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    identity = register(broker)
    grant = broker.request(identity, "helper", "helper")
    broker.submitted(grant["token"])
    assert broker.started(grant["token"])
    assert not broker.cancel_unstarted(grant["token"])
    assert broker.grant_state(grant["token"]) == "started"
    assert not broker.release(grant["token"])
    assert broker.confirm_terminal(grant["token"])


def test_normal_request_revokes_helper_before_inflight_backpressure_check():
    broker = RunResourceBroker({"n": {"CPU": 1}}, max_inflight=1)
    identity = register(broker)
    helper = broker.request(identity, "h", "helper")
    normal = broker.request(identity, "n", "task")
    assert normal is not None
    assert broker.grant_state(helper["token"]) == "revoked"


def test_phase_ready_demand_blocks_helpers_without_reserving_compute():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    stage1 = register(broker)
    register(broker, scope("stage2"))
    broker.set_phase_pressure("stage2", normal_demand=1)
    assert not broker.helper_spare(stage1)
    assert broker.request(stage1, "h", "helper") is None
    assert broker.snapshot()["grants"] == []
    broker.set_phase_pressure("stage2", normal_demand=0)
    assert broker.helper_spare(stage1)


def test_helper_preference_changes_under_downstream_pressure():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"))
    busy = broker.request(stage1, "busy", "task")
    assert broker.request(stage1, "first", "helper") is None
    assert broker.request(stage2, "second", "helper") is None
    broker.release(busy["token"])
    assert broker.request(stage2, "second", "helper") is None
    broker.set_phase_pressure("stage2", backlog=True)
    assert broker.request(stage1, "first", "helper") is None
    assert broker.request(stage2, "second", "helper") is not None


def test_stale_pending_is_removed_and_scope_close_cannot_release_started_work():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"))
    first = broker.request(stage1, "a", "task")
    broker.started(first["token"])
    assert broker.request(stage2, "b", "task") is None
    broker.cancel_request(stage2, "b")
    assert broker.scope_status(stage2)["normal_pending"] == 0
    broker.close_scope(stage1)
    assert broker.grant_state(first["token"]) == "started"
    assert broker.request(stage1, "c", "task") is None
    broker.confirm_terminal(first["token"])
    assert broker.helper_spare(stage2)


def test_idle_registered_stage2_has_zero_compute_grants():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"), actor_min=1, actor_max=1)
    broker.preflight()
    assert broker.can_start_generation(stage2)
    assert broker.snapshot()["grants"] == []
    assert broker.request(stage1, "a", "task", {"num_cpus": 2}) is not None


def test_stage2_residency_requests_yield_for_stage1_actual_demand():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    register(broker)
    stage2 = register(broker, scope("stage2"), actor_min=1, actor_max=1)
    resident = broker.request_actor_cohort(stage2, "a")[0]
    broker.started(resident["token"])
    assert not broker.scope_status(stage2)["yield_requested"]
    broker.set_phase_pressure("stage1", normal_demand=1)
    assert broker.scope_status(stage2)["yield_requested"]
    assert broker.grant_state(resident["token"]) == "started"


def test_actor_minimum_cohort_is_atomic_when_available_capacity_is_temporary_small():
    available = {"n": {"CPU": 1}}
    broker = RunResourceBroker({"n": {"CPU": 3}}, lambda: available)
    actors = register(broker, actor_min=2, actor_max=2)
    register(broker, scope(group="writer"), role="drain")
    broker.preflight()
    assert broker.request_actor_cohort(actors, "a") is None
    assert not broker.snapshot()["grants"]
    with pytest.raises(ConfigurationError, match="cohort"):
        broker.request(actors, "a", "resident")
    available["n"]["CPU"] = 3
    grants = broker.request_actor_cohort(actors, "a")
    assert len(grants) == 2
    assert broker.request_actor_cohort(actors, "a") == grants
    assert broker.snapshot()["free"]["n"]["CPU"] == 1


def test_incompatible_gpu_actor_minimum_and_other_phase_normal_task_fail_preflight():
    broker = RunResourceBroker({"n": {"CPU": 4, "GPU": 1}})
    register(broker, actor_min=1, actor_max=1, resources={"num_cpus": 1, "num_gpus": 1})
    register(broker, scope("stage2"), resources={"num_cpus": 1, "num_gpus": 0.5})
    with pytest.raises(ConfigurationError, match="normal/drain"):
        broker.preflight()
    assert broker.snapshot()["grants"] == []


def test_actor_minima_and_drain_require_node_fit_not_cluster_resource_sum():
    broker = RunResourceBroker({"a": {"CPU": 1, "GPU": 1}, "b": {"CPU": 2}})
    register(broker, actor_min=1, actor_max=1, resources={"num_cpus": 1, "num_gpus": 1})
    register(broker, scope("stage2"), resources={"num_cpus": 1, "num_gpus": 0.5})
    with pytest.raises(ConfigurationError, match="coexist"):
        broker.preflight()


def test_extra_resident_cannot_take_normal_drain_capacity():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    actors = register(broker, actor_min=1, actor_max=2)
    register(broker, scope(group="writer"), role="drain")
    first = broker.request_actor_cohort(actors, "a")
    assert len(first) == 1
    assert broker.request(actors, "extra", "resident") is None
    assert len(broker.snapshot()["grants"]) == 1


def test_actor_pool_can_scale_one_at_a_time_after_atomic_minimum_and_replace_missing():
    broker = RunResourceBroker({"n": {"CPU": 5}})
    actors = register(broker, actor_min=2, actor_max=3)
    register(broker, scope(group="writer"), role="drain")
    minimum = broker.request_actor_cohort(actors, "minimum")
    assert len(minimum) == 2
    extra = broker.request(actors, "extra", "resident")
    assert extra is not None
    assert broker.request(actors, "fourth", "resident") is None
    broker.cancel_request(actors, "fourth")
    broker.confirm_terminal(extra["token"])
    broker.confirm_terminal(minimum[0]["token"])
    replacement = broker.request_actor_cohort(actors, "replacement", count=1)
    assert len(replacement) == 1


def test_helper_preserves_registered_drain_capacity_without_idle_phase_reservation():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    identity = register(broker)
    register(broker, scope("stage2", group="drain"), role="drain")
    first = broker.request(identity, "a", "helper")
    assert first is not None
    assert broker.request(identity, "b", "helper") is None
    assert broker.request(identity, "normal", "task") is not None


def test_cohort_placement_search_avoids_consuming_specialized_drain_node():
    broker = RunResourceBroker({"special": {"CPU": 1, "GPU": 1}, "other": {"CPU": 2}})
    actors = register(broker, actor_min=1, actor_max=1)
    register(broker, scope(group="drain"), resources={"num_cpus": 1, "num_gpus": 1}, role="drain")
    broker.preflight()
    grants = broker.request_actor_cohort(actors, "a")
    assert grants[0]["node_id"] == "other"


def test_generation_probe_obeys_cross_generation_actor_pool_max_without_grants():
    broker = RunResourceBroker({"n": {"CPU": 4}})
    first = register(broker, actor_min=1, actor_max=1)
    second = register(broker, scope(generation="2"), actor_min=1, actor_max=1)
    broker.request_actor_cohort(first, "a")
    before = broker.snapshot()
    before.pop("resources_observed_at")
    assert not broker.can_start_generation(second)
    after = broker.snapshot()
    after.pop("resources_observed_at")
    assert after == before


def test_generation_frontier_ignores_lagging_ray_free_but_actual_cohort_does_not():
    available = {"n": {"CPU": 1}}
    provider_calls = []

    def provider():
        provider_calls.append(True)
        return available

    broker = RunResourceBroker({"n": {"CPU": 1}}, provider)
    first = register(broker, actor_min=1, actor_max=1)
    second = register(broker, scope(generation="2"), actor_min=1, actor_max=1)
    resident = broker.request_actor_cohort(first, "minimum")[0]
    broker.started(resident["token"])
    available["n"]["CPU"] = 0
    broker.confirm_terminal(resident["token"])
    calls_before = len(provider_calls)
    progress_before = broker.progress(second)

    assert broker.can_start_generation(second)
    assert len(provider_calls) == calls_before
    assert broker.progress(second) == progress_before
    assert broker.request_actor_cohort(second, "minimum") is None
    assert broker._grants == {}

    available["n"]["CPU"] = 1
    admitted = broker.request_actor_cohort(second, "minimum")
    assert len(admitted) == 1 and admitted[0]["node_id"] == "n"


def test_generation_frontier_still_accounts_for_held_resident_resources():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    first = register(broker, actor_min=1, actor_max=2)
    second = register(broker, scope(generation="2"), actor_min=1, actor_max=2)
    resident = broker.request_actor_cohort(first, "minimum")[0]
    broker.started(resident["token"])
    assert not broker.can_start_generation(second)
    broker.confirm_terminal(resident["token"])
    assert broker.can_start_generation(second)


def test_producer_done_is_sticky_and_partial_pressure_updates_do_not_overwrite():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    broker.set_phase_pressure("stage1", normal_demand=3, producer_done=True)
    broker.set_phase_pressure("stage1", storage_pressure=True, producer_done=False)
    state = broker.snapshot()["phase_pressure"]["stage1"]
    assert state == {
        "normal_demand": 3,
        "producer_done": True,
        "storage_pressure": True,
        "backlog": False,
    }


def test_graph_activity_requires_every_generation_group_and_rejects_stale_observer():
    broker = RunResourceBroker({"n": {"CPU": 4}})
    first = register(broker)
    second = register(broker, scope(group="other"))
    register(broker, scope(group="control-drain"), role="drain")
    next_generation = register(broker, scope(generation="2"))
    assert not broker.graph_activity(first)["complete"]
    broker.report_group_activity(first, partial=True, active=0, observer_sequence=10)
    assert not broker.graph_activity(first)["complete"]
    broker.report_group_activity(second, partial=False, active=1)
    status = broker.graph_activity(first)
    assert status["complete"] and status["partial"] and status["active"] == 1
    assert status["age_seconds"] >= 0
    broker.report_group_activity(first, partial=False, active=5, observer_sequence=9)
    assert broker.graph_activity(first)["active"] == 1
    assert not broker.graph_activity(next_generation)["complete"]
    broker.close_scope(first)
    broker.report_group_activity(first, partial=True, active=3)
    assert broker.graph_activity(first)["groups"] == {}


def test_ledger_and_terminal_history_are_bounded():
    broker = RunResourceBroker({"n": {"CPU": 1}}, max_inflight=2, history_limit=2)
    identity = register(broker)
    grant = broker.request(identity, "a", "task")
    assert broker.request(identity, "b", "task") is None
    assert broker.request(identity, "c", "task") is None
    assert broker.snapshot()["ledger_waits"] == 1
    broker.cancel_request(identity, "b")
    broker.release(grant["token"])
    for index in range(4):
        item = broker.request(identity, str(index), "task")
        broker.release(item["token"])
    assert broker.snapshot()["history_size"] == 2


def test_closed_generations_do_not_accumulate_or_reopen_after_watermark_advances():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    for number in range(1000):
        identity = register(broker, scope("stage2", str(number)), cap=1)
        broker.report_group_activity(identity, partial=False, active=0)
        broker.close_scope(identity)
    state = broker.snapshot()
    assert state["active_generations"] == 0
    assert state["phase_watermarks"] == {"stage2": 999}
    assert not broker.graph_activity(scope("stage2", "1"))["groups"]
    assert broker.request(scope("stage2", "1"), "late", "task") is None
    with pytest.raises(ConfigurationError, match="cannot reopen"):
        register(broker, scope("stage2", "1"), cap=1)


def test_generation_guard_backpressures_and_scales_with_declared_capacity():
    broker = RunResourceBroker({"n": {"CPU": 100}}, max_active_generations=2)
    first = register(broker, scope(generation="1"), cap=10)
    register(broker, scope(generation="2"), cap=10)
    third = scope(generation="3")
    assert not broker.register_group(third, 10, {"num_cpus": 1})
    assert not broker.can_start_generation(third)
    assert broker.snapshot()["generation_waits"] == 1
    broker.close_scope(first)
    assert broker.register_group(third, 10, {"num_cpus": 1})
    large = RunResourceBroker({"n": {"CPU": 100000}})
    register(large, cap=100000)
    assert large.snapshot()["ledger_limit"] > 100000
    assert large.snapshot()["generation_limit"] > 100000


def test_idle_other_phase_does_not_reserve_gpu_and_done_phase_yields_all_gpu():
    broker = RunResourceBroker({"n": {"CPU": 4, "GPU": 1}})
    stage1 = register(
        broker, scope(), actor_min=1, actor_max=2, resources={"num_gpus": 0.5, "num_cpus": 0}
    )
    stage2 = register(
        broker,
        scope("stage2"),
        actor_min=1,
        actor_max=2,
        resources={"num_gpus": 0.5, "num_cpus": 0},
    )
    register(broker, scope(group="drain"), role="drain")
    broker.preflight()
    minimum = broker.request_actor_cohort(stage1, "minimum")[0]
    extra = broker.request(stage1, "extra", "resident")
    assert extra is not None
    for grant in (minimum, extra):
        broker.submitted(grant["token"])
        broker.started(grant["token"])
    assert broker.snapshot()["used"]["n"]["GPU"] == 1
    # Static deployment feasibility ignores temporary elastic residents.
    broker.preflight()
    broker.set_phase_pressure("stage2", normal_demand=1, backlog=True)
    pressure = broker.scope_status(stage1)
    assert not pressure["scale_up_allowed"] and pressure["retire_idle_residents"] == 1
    assert broker.request_actor_cohort(stage2, "minimum") is None
    assert not broker.release(extra["token"])
    broker.confirm_terminal(extra["token"])
    stage2_minimum = broker.request_actor_cohort(stage2, "minimum")[0]
    broker.started(stage2_minimum["token"])
    broker.set_phase_pressure("stage1", producer_done=True, normal_demand=0)
    broker.confirm_terminal(minimum["token"])
    assert broker.scope_status(stage2)["scale_up_allowed"]
    assert broker.request(stage2, "extra", "resident") is not None
    assert broker.snapshot()["used"]["n"]["GPU"] == 1


def test_large_simple_cohort_avoids_recursive_stack_and_diagnostics_are_bounded():
    broker = RunResourceBroker({"n": {"CPU": 1001}})
    identity = register(broker, cap=1000, actor_min=1000, actor_max=1000)
    register(broker, scope(group="drain"), role="drain")
    grants = broker.request_actor_cohort(identity, "cohort")
    assert len(grants) == 1000
    diagnostic = broker.snapshot(limit=4)
    assert len(diagnostic["grants"]) == 4
    assert diagnostic["grant_count"] == diagnostic["counters"]["peak_active_grants"] == 1000
    assert diagnostic["truncated"] and diagnostic["used"] == {"n": {"CPU": 1000}}
    assert diagnostic["counters"]["grants_issued"] == 1000


def test_minimum_actor_placement_preserves_future_gpu_node_without_reserving_extra_quota():
    broker = RunResourceBroker({"gpu": {"CPU": 1, "GPU": 1}, "cpu": {"CPU": 2}})
    stage1 = register(broker, actor_min=1, actor_max=2)
    stage2 = register(
        broker, scope("stage2"), actor_min=1, actor_max=1, resources={"num_cpus": 1, "num_gpus": 1}
    )
    register(broker, scope(group="drain"), role="drain")
    minimum = broker.request_actor_cohort(stage1, "minimum")[0]
    assert minimum["node_id"] == "cpu" and minimum["minimum"]
    # Future Stage2 quota is not reserved: only the nonretirable minimum's
    # placement is constrained, and this elastic actor may use the GPU node.
    extra = broker.request(stage1, "extra", "resident")
    assert extra["node_id"] == "gpu" and not extra["minimum"]
    broker.set_phase_pressure("stage2", normal_demand=1)
    assert broker.request_actor_cohort(stage2, "minimum") is None
    status = broker.scope_status(stage1)
    assert status["retire_idle_tokens"] == [extra["token"]]
    assert minimum["token"] not in status["retire_idle_tokens"]
    broker.confirm_terminal(extra["token"])
    assert broker.request_actor_cohort(stage2, "minimum")[0]["node_id"] == "gpu"


def test_lost_minimum_is_not_silently_replaced_by_topologically_unsafe_extra():
    broker = RunResourceBroker({"gpu": {"CPU": 1, "GPU": 1}, "cpu": {"CPU": 2}})
    stage1 = register(broker, actor_min=1, actor_max=2)
    register(
        broker, scope("stage2"), actor_min=1, actor_max=1, resources={"num_cpus": 1, "num_gpus": 1}
    )
    register(broker, scope(group="drain"), role="drain")
    minimum = broker.request_actor_cohort(stage1, "minimum")[0]
    extra = broker.request(stage1, "extra", "resident")
    broker.confirm_terminal(minimum["token"])
    status = broker.scope_status(stage1)
    assert status["minimum_residents"] == 0 and status["minimum_deficit"] == 1
    assert status["retire_idle_tokens"] == [extra["token"]]
    replacement = broker.request_actor_cohort(stage1, "replacement", count=1)[0]
    assert replacement["minimum"] and replacement["node_id"] == "cpu"


def test_taskpool_generation_starts_control_graph_while_all_cpus_are_busy():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"))
    for index in range(2):
        grant = broker.request(stage1, str(index), "task")
        broker.started(grant["token"])
    assert broker.can_start_generation(stage2)
    assert broker.request(stage2, "ready", "task") is None
    assert broker.scope_status(stage2)["normal_pending"] == 1


def test_waiting_other_phase_normal_cannot_be_starved_by_new_phase1_requests():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"))
    first = broker.request(stage1, "first", "task")
    second = broker.request(stage1, "second", "task")
    assert broker.request(stage2, "waiting", "task") is None
    broker.confirm_terminal(first["token"])
    for index in range(3):
        assert broker.request(stage1, f"new-{index}", "task") is None
    assert broker.request(stage2, "waiting", "task") is not None
    broker.confirm_terminal(second["token"])
    assert broker.request(stage1, "new-1", "task") is None
    assert broker.request(stage1, "new-0", "task") is not None


def test_actual_fitting_drain_has_priority_over_older_normal_and_helper():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    normal = register(broker)
    writer = register(broker, scope("stage2", group="actual-writer"), role="drain")
    busy = broker.request(normal, "busy", "task")
    assert broker.request(normal, "older-normal", "task") is None
    assert broker.request(writer, "writer", "drain") is None
    broker.confirm_terminal(busy["token"])
    assert broker.request(normal, "older-normal", "task") is None
    assert broker.request(normal, "helper", "helper") is None
    assert broker.request(writer, "writer", "drain") is not None


def test_temporarily_unfitting_gpu_drain_does_not_block_cpu_normal():
    broker = RunResourceBroker({"n": {"CPU": 2, "GPU": 1}})
    gpu = register(broker, resources={"num_cpus": 0, "num_gpus": 1})
    writer = register(
        broker,
        scope("stage2", group="writer"),
        role="drain",
        resources={"num_cpus": 1, "num_gpus": 1},
    )
    cpu = register(broker, scope(group="cpu"))
    broker.request(gpu, "busy-gpu", "task")
    assert broker.request(writer, "waiting-gpu", "drain") is None
    assert broker.request(cpu, "fits-cpu", "task") is not None


def test_unfitting_atomic_cohort_does_not_hold_queue_head_with_one_fitting_member():
    broker = RunResourceBroker({"n": {"CPU": 3}})
    normal = register(broker)
    actors = register(broker, scope("stage2"), actor_min=2, actor_max=2)
    busy = broker.request(normal, "busy", "task", {"num_cpus": 2})
    assert busy is not None
    assert broker.request_actor_cohort(actors, "cohort") is None
    assert broker.request(normal, "fits-one", "task") is not None


def test_helper_preparation_releases_only_idle_extra_after_terminal_confirmation():
    broker = RunResourceBroker({"n": {"CPU": 2, "GPU": 1}})
    identity = register(
        broker, actor_min=1, actor_max=2, cap=2, resources={"num_cpus": 0, "num_gpus": 0.5}
    )
    register(broker, scope(group="drain"), role="drain")
    minimum = broker.request_actor_cohort(identity, "minimum")[0]
    extra = broker.request(identity, "extra", "resident")
    for resident in (minimum, extra):
        broker.started(resident["token"])
    call = broker.request(identity, "tail", "actor_call", {})
    broker.started(call["token"])
    assert not broker.prepare_helper(identity)
    status = broker.scope_status(identity)
    assert status["prepare_helper"] and not status["scale_up_allowed"]
    assert status["retire_idle_tokens"] == [extra["token"]]
    assert not broker.release(extra["token"])
    assert broker.request(identity, "helper", "helper") is None
    broker.confirm_terminal(extra["token"])
    assert broker.prepare_helper(identity)
    assert broker.request(identity, "helper", "helper") is not None
    broker.clear_helper_preparation(identity)
    assert not broker.scope_status(identity)["prepare_helper"]


def test_minimum_can_rotate_to_running_extra_so_idle_same_node_actor_can_retire():
    broker = RunResourceBroker({"n": {"CPU": 2, "GPU": 1}})
    identity = register(
        broker, actor_min=1, actor_max=2, resources={"num_cpus": 0, "num_gpus": 0.5}
    )
    minimum = broker.request_actor_cohort(identity, "minimum")[0]
    extra = broker.request(identity, "extra", "resident")
    broker.started(extra["token"])
    assert not broker.prepare_helper(identity)
    assert broker.rotate_minimum(identity, minimum["token"], extra["token"])
    assert broker.scope_status(identity)["retire_idle_tokens"] == [minimum["token"]]
    assert broker.grant_state(extra["token"]) == "started"
    broker.confirm_terminal(minimum["token"])
    assert broker.helper_spare(identity)


def test_minimum_rotation_cannot_poison_future_gpu_minimum_topology():
    broker = RunResourceBroker({"gpu": {"CPU": 1, "GPU": 1}, "cpu": {"CPU": 2}})
    identity = register(broker, actor_min=1, actor_max=2)
    register(
        broker, scope("stage2"), actor_min=1, actor_max=1, resources={"num_cpus": 1, "num_gpus": 1}
    )
    register(broker, scope(group="drain"), role="drain")
    minimum = broker.request_actor_cohort(identity, "minimum")[0]
    extra = broker.request(identity, "extra", "resident")
    assert not broker.rotate_minimum(identity, minimum["token"], extra["token"])
    broker.set_phase_pressure("stage2", normal_demand=1)
    assert broker.scope_status(identity)["retire_idle_tokens"] == [extra["token"]]


def test_normal_demand_clears_helper_preparation_before_any_extra_retirement():
    broker = RunResourceBroker({"n": {"CPU": 2}})
    stage1 = register(broker)
    stage2 = register(broker, scope("stage2"))
    assert broker.prepare_helper(stage1)
    broker.request(stage2, "ordinary", "task")
    assert not broker.scope_status(stage1)["prepare_helper"]


def test_runtime_oom_minimum_may_shrink_without_changing_immutable_baseline():
    broker = RunResourceBroker({"n": {"CPU": 4}})
    identity = register(broker, cap=2, actor_min=2, actor_max=2)
    register(broker, scope(group="drain"), role="drain")
    broker.update_group_runtime(identity, 1, 1, 1, 1, {"num_cpus": 1})
    cohort = broker.request_actor_cohort(identity, "actual-one", count=1)
    assert len(cohort) == 1 and cohort[0]["minimum"]
    # Re-registering the original declaration remains idempotent.
    assert broker.register_group(identity, 2, {"num_cpus": 1}, actor_min=2, actor_max=2)
    broker.preflight()


def test_oom_cap_and_actor_max_remain_shared_across_new_graph_generations():
    broker = RunResourceBroker({"n": {"CPU": 8}})
    old = register(broker, cap=2, actor_min=2, actor_max=2)
    broker.update_group_runtime(old, 1, 1, 1, 1, {"num_cpus": 1})
    next_graph = register(broker, scope(generation="2"), cap=2, actor_min=2, actor_max=2)
    stale = broker.update_group_runtime(next_graph, 2, 2, 2, 0, {"num_cpus": 1})
    assert stale == {
        "cap": 1,
        "actor_min": 1,
        "actor_max": 1,
        "flow_generation": 1,
        "resources": {"CPU": 1},
    }
    resident = broker.request_actor_cohort(old, "minimum", count=1)[0]
    assert broker.request_actor_cohort(next_graph, "minimum", count=1) is None
    broker.confirm_terminal(resident["token"])
    broker.close_scope(old)
    assert broker.request_actor_cohort(next_graph, "minimum", count=1) is not None


def test_runtime_oom_reduces_existing_labels_and_limits_without_killing_started_actors():
    broker = RunResourceBroker({"n": {"CPU": 4}})
    identity = register(broker, cap=2, actor_min=2, actor_max=2)
    cohort = broker.request_actor_cohort(identity, "minimum")
    for grant in cohort:
        broker.started(grant["token"])
    broker.update_group_runtime(identity, 1, 1, 1, 1)
    status = broker.scope_status(identity)
    assert status["minimum_residents"] == 1 and status["minimum_deficit"] == 0
    assert status["retire_idle_tokens"] == [cohort[1]["token"]]
    assert all(broker.grant_state(grant["token"]) == "started" for grant in cohort)
    assert broker.request(identity, "extra", "resident") is None


def test_oom_resource_shape_is_used_for_cohort_and_stale_shape_is_reported():
    broker = RunResourceBroker({"n": {"CPU": 4, "memory": 100}})
    identity = register(
        broker, cap=2, actor_min=2, actor_max=2, resources={"num_cpus": 1, "memory": 10}
    )
    broker.update_group_runtime(identity, 1, 1, 1, 1, {"num_cpus": 1, "memory": 20})
    actual = broker.request_actor_cohort(identity, "minimum", count=1)[0]
    assert actual["resources"] == {"CPU": 1, "memory": 20}
    newer = register(
        broker,
        scope(generation="2"),
        cap=2,
        actor_min=2,
        actor_max=2,
        resources={"num_cpus": 1, "memory": 10},
    )
    stale = broker.update_group_runtime(newer, 2, 2, 2, 0, {"num_cpus": 1, "memory": 10})
    assert stale["flow_generation"] == 1 and stale["resources"]["memory"] == 20


def test_impossible_adaptive_minimum_shape_refuses_instead_of_waiting_forever():
    broker = RunResourceBroker({"n": {"CPU": 4, "GPU": 1}})
    stage1 = register(broker, actor_min=1, actor_max=1, resources={"num_cpus": 1, "num_gpus": 0.5})
    register(
        broker,
        scope("stage2"),
        actor_min=1,
        actor_max=1,
        resources={"num_cpus": 1, "num_gpus": 0.5},
    )
    broker.preflight()
    with pytest.raises(ConfigurationError, match="adaptive Actor minima"):
        broker.update_group_runtime(stage1, 1, 1, 1, 1, {"num_cpus": 1, "num_gpus": 1})


def test_cancel_cohort_base_removes_all_pending_members():
    broker = RunResourceBroker({"n": {"CPU": 2}}, lambda: {"n": {"CPU": 1}})
    identity = register(broker, actor_min=2, actor_max=2)
    assert broker.request_actor_cohort(identity, "cohort") is None
    assert broker.snapshot()["pending_count"] == 2
    broker.cancel_request(identity, "cohort")
    assert broker.snapshot()["pending_count"] == 0


def test_progress_arm_race_returns_change_that_happened_before_rpc_arrival():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        identity = register(broker)
        observed = broker.progress(identity)
        broker.notify_progress(identity)
        result = await broker.wait_progress(identity, observed["revision"])
        assert result == broker.progress(identity)
        assert result["revision"] > observed["revision"]
        assert broker.snapshot()["progress"]["pending_watchers"] == 0

    asyncio.run(scenario())


def test_progress_recheck_cleans_watch_if_change_occurs_while_arming(monkeypatch):
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        identity = register(broker)
        revision = broker.progress(identity)["revision"]
        original = broker.progress
        calls = 0

        def racing_read(selected):
            nonlocal calls
            calls += 1
            if calls == 2:
                broker.notify_progress(identity)
            return original(selected)

        monkeypatch.setattr(broker, "progress", racing_read)
        result = await broker.wait_progress(identity, revision)
        assert result["revision"] > revision
        assert not broker._progress_waiters

    asyncio.run(scenario())


def test_progress_observation_and_repeated_noops_do_not_wake_or_advance():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 2}})
        identity = register(broker)
        broker.update_group_runtime(identity, 8, 0, 0, 0)
        broker.report_group_activity(identity, partial=False, active=0)
        grant = broker.request(identity, "busy", "task")
        broker.submitted(grant["token"])
        broker.started(grant["token"])
        before = broker.progress(identity)
        watch = asyncio.create_task(broker.wait_progress(identity, before["revision"]))
        await asyncio.sleep(0)
        for _ in range(3):
            assert broker.register_group(identity, 8, {"num_cpus": 1})
            broker.update_group_runtime(identity, 8, 0, 0, 0)
            broker.report_group_activity(identity, partial=False, active=0)
            broker.set_phase_pressure("stage1", normal_demand=0)
            assert broker.request(identity, "busy", "task")["token"] == grant["token"]
            broker.submitted(grant["token"])
            broker.started(grant["token"])
            assert not broker.release(grant["token"])
            broker.cancel_unstarted(grant["token"])
            broker.cancel_request(identity, "missing")
            broker.confirm_terminal("missing")
            broker.scope_status(identity)
            broker.graph_activity(identity)
            broker.snapshot()
            broker.can_admit(identity, {"num_cpus": 1})
            broker.can_start_generation(identity)
            broker.helper_spare(identity)
        assert broker.progress(identity) == before
        assert not watch.done()
        broker.confirm_terminal(grant["token"])
        result = await watch
        assert result["revision"] > before["revision"]

    asyncio.run(scenario())


def test_repeated_denied_request_does_not_self_wake_progress_watch():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        stage1 = register(broker)
        stage2 = register(broker, scope("stage2"))
        grant = broker.request(stage1, "busy", "task")
        broker.started(grant["token"])
        assert broker.request(stage2, "waiting", "task") is None
        before = broker.progress(stage2)
        watch = asyncio.create_task(broker.wait_progress(stage2, before["revision"]))
        await asyncio.sleep(0)
        for _ in range(10):
            assert broker.request(stage2, "waiting", "task") is None
        assert broker.progress(stage2) == before and not watch.done()
        broker.confirm_terminal(grant["token"])
        assert not (await watch)["closed"]

    asyncio.run(scenario())


def test_progress_targeted_queue_notification_and_shared_resource_cross_generation():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 2}})
        first = register(broker, scope("stage2", "1"))
        second = register(broker, scope("stage2", "2"))
        one = asyncio.create_task(broker.wait_progress(first, broker.progress(first)["revision"]))
        two = asyncio.create_task(broker.wait_progress(second, broker.progress(second)["revision"]))
        await asyncio.sleep(0)
        broker.notify_progress(first)
        assert not (await one)["closed"]
        assert not two.done()
        one = asyncio.create_task(broker.wait_progress(first, broker.progress(first)["revision"]))
        await asyncio.sleep(0)
        assert broker.request(second, "actual-work", "task") is not None
        assert (await one)["revision"] == (await two)["revision"]
        assert not broker._progress_waiters

    asyncio.run(scenario())


def test_progress_watch_sharing_cancelled_old_rpc_and_close_are_bounded():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        identity = register(broker)
        observed = broker.progress(identity)["revision"]
        first = asyncio.create_task(broker.wait_progress(identity, observed))
        second = asyncio.create_task(broker.wait_progress(identity, observed))
        await asyncio.sleep(0)
        assert len(broker._progress_waiters) == 1
        assert next(iter(broker._progress_waiters.values())).clients == 2
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert len(broker._progress_waiters) == 1 and not second.done()
        broker.close_scope(identity)
        result = await second
        assert result["closed"] and not broker._progress_waiters
        assert not broker._scope_revisions
        closed_revision = broker.progress(identity)
        broker.close_scope(identity)
        assert broker.progress(identity) == closed_revision
        assert await broker.wait_progress(identity, observed) == closed_revision

    asyncio.run(scenario())


def test_last_cancelled_watch_is_removed_and_replacement_can_arm():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        identity = register(broker)
        revision = broker.progress(identity)["revision"]
        old = asyncio.create_task(broker.wait_progress(identity, revision))
        await asyncio.sleep(0)
        old.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old
        assert not broker._progress_waiters
        replacement = asyncio.create_task(broker.wait_progress(identity, revision))
        await asyncio.sleep(0)
        broker.notify_progress(identity)
        assert (await replacement)["revision"] > revision
        assert not broker._progress_waiters

    asyncio.run(scenario())


def test_closed_scope_releases_all_shared_watch_clients_once():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        identity = register(broker)
        revision = broker.progress(identity)["revision"]
        watches = [asyncio.create_task(broker.wait_progress(identity, revision)) for _ in range(3)]
        await asyncio.sleep(0)
        assert len(broker._progress_waiters) == 1
        broker.close_scope(identity)
        results = await asyncio.gather(*watches)
        assert results[0] == results[1] == results[2]
        assert results[0]["closed"] and not broker._progress_waiters

    asyncio.run(scenario())


def test_async_actor_factory_uses_wire_limit_without_starting_ray(monkeypatch):
    import inspect
    from types import SimpleNamespace

    import ray

    remote_options = {}
    handle = object()

    def remote(**options):
        remote_options.update(options)

        def decorate(cls):
            assert inspect.iscoroutinefunction(cls.wait_progress)
            return SimpleNamespace(options=lambda **_: SimpleNamespace(remote=lambda _: handle))

        return decorate

    monkeypatch.setattr(ray, "remote", remote)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"Alive": True, "NodeID": "n", "Resources": {"CPU": 1}}]
    )
    assert create_run_resource_scope("control-only-test").broker is handle
    assert remote_options["max_concurrency"] == 2**31 - 1
    assert remote_options["num_cpus"] == 0
    assert "concurrency_groups" not in remote_options


def test_cancel_pending_request_wakes_other_scope_without_releasing_started_resources():
    async def scenario():
        broker = RunResourceBroker({"n": {"CPU": 1}})
        first = register(broker)
        second = register(broker, scope("stage2"))
        grant = broker.request(first, "busy", "task")
        broker.started(grant["token"])
        broker.request(second, "pending", "task")
        watch = asyncio.create_task(broker.wait_progress(first, broker.progress(first)["revision"]))
        await asyncio.sleep(0)
        broker.cancel_request(second, "pending")
        assert not (await watch)["closed"]
        assert broker.grant_state(grant["token"]) == "started"

    asyncio.run(scenario())


def test_progress_metadata_does_not_read_resources_or_wide_results():
    async def scenario():
        def forbidden_io():
            raise AssertionError("progress metadata must not inspect external resources or results")

        broker = RunResourceBroker({"n": {"CPU": 1}}, forbidden_io)
        identity = register(broker)
        before = broker.progress(identity)
        watch = asyncio.create_task(broker.wait_progress(identity, before["revision"]))
        await asyncio.sleep(0)
        broker.notify_progress(identity)
        result = await watch
        assert set(result) == {"revision", "closed"}
        assert type(result["revision"]) is int and type(result["closed"]) is bool

    asyncio.run(scenario())


def test_graph_activity_revision_matches_atomic_progress_and_noop_heartbeat_does_not_advance():
    broker = RunResourceBroker({"n": {"CPU": 1}})
    identity = register(broker)
    broker.report_group_activity(identity, partial=True, active=0)
    activity = broker.graph_activity(identity)
    assert activity["partial"] and activity["complete"]
    assert activity["progress_revision"] == broker.progress(identity)["revision"]
    broker.report_group_activity(identity, partial=True, active=0)
    assert broker.graph_activity(identity)["progress_revision"] == activity["progress_revision"]
    broker.report_group_activity(identity, partial=False, active=1)
    updated = broker.graph_activity(identity)
    assert updated["active"] == 1 and not updated["partial"]
    assert updated["progress_revision"] > activity["progress_revision"]
    assert updated["progress_revision"] == broker.progress(identity)["revision"]


def test_more_than_default_async_actor_limit_watches_do_not_block_core_mutation():
    async def scenario():
        count = 1001
        broker = RunResourceBroker({"n": {"CPU": 1}}, max_active_generations=count)
        identities = [
            register(broker, scope("stage2", str(index + 1)), cap=count) for index in range(count)
        ]
        watches = [
            asyncio.create_task(broker.wait_progress(item, broker.progress(item)["revision"]))
            for item in identities
        ]
        await asyncio.sleep(0)
        assert len(broker._progress_waiters) == count
        broker.request(identities[0], "actual-control-still-progresses", "task")
        results = await asyncio.gather(*watches)
        assert all(not result["closed"] for result in results)
        assert not broker._progress_waiters

    asyncio.run(scenario())


def test_queue_holds_cpu_memory_custom_quota_across_all_grant_states():
    available = {"n": {"CPU": 0, "memory": 0, "custom": 0}}
    broker = RunResourceBroker({"n": {"CPU": 3, "memory": 10, "custom": 2}}, lambda: available)
    first_scope = register(broker, cap=1, resources={"CPU": 1, "memory": 6, "custom": 1})
    second_scope = register(broker, scope("stage2"), resources={"CPU": 1, "memory": 6, "custom": 1})
    first = broker.request(first_scope, "a", "task")
    assert first is not None and broker.grant_state(first["token"]) == "granted"
    assert broker.request(first_scope, "cap", "task") is None
    assert broker.request(second_scope, "b", "task") is None
    assert broker.submitted(first["token"])
    assert broker.request(second_scope, "b", "task") is None
    assert broker.started(first["token"])
    assert broker.request(second_scope, "b", "task") is None
    assert not broker.cancel_unstarted(first["token"])
    broker.cancel_request(first_scope, "cap")
    assert broker.confirm_terminal(first["token"])
    assert broker.request(second_scope, "b", "task") is not None


def test_physical_spare_node_precedes_queue_and_node_hint_is_respected():
    available = {"busy": {"CPU": 0}, "free": {"CPU": 1}}
    broker = RunResourceBroker({"busy": {"CPU": 2}, "free": {"CPU": 2}}, lambda: available)
    identity = register(broker)
    first = broker.request(identity, "first", "task")
    assert first["node_id"] == "free"
    second = broker.request(identity, "hinted", "task", node_hint="busy")
    assert second["node_id"] == "busy"
    assert broker.request(identity, "third", "task", node_hint="busy")["node_id"] == "busy"
    assert broker.request(identity, "fourth", "task", node_hint="busy") is None


def test_missing_snapshot_node_cannot_receive_queued_normal_grant():
    available = {"active": {"CPU": 0}}
    broker = RunResourceBroker({"missing": {"CPU": 9}, "active": {"CPU": 1}}, lambda: available)
    identity = register(broker)
    assert broker.request(identity, "missing", "task", node_hint="missing") is None
    assert broker.request(identity, "active", "task")["node_id"] == "active"


def test_actual_drain_and_waiting_other_phase_keep_priority_in_queue_mode():
    broker = RunResourceBroker({"n": {"CPU": 2}}, lambda: {"n": {"CPU": 0}})
    normal = register(broker)
    writer = register(broker, scope("stage2", group="writer"), role="drain")
    busy = broker.request(normal, "busy", "task", resources={"CPU": 2})
    assert broker.request(writer, "drain", "drain") is None
    assert broker.request(normal, "old-normal", "task") is None
    broker.confirm_terminal(busy["token"])
    assert broker.request(normal, "new-normal", "task") is None
    assert broker.request(writer, "drain", "drain") is not None
    assert broker.request(normal, "new-normal", "task") is None
    assert broker.request(normal, "old-normal", "task") is not None


def test_cancel_queued_submitted_grant_holds_quota_until_terminal_proof():
    broker = RunResourceBroker({"n": {"CPU": 1}}, lambda: {"n": {"CPU": 0}})
    identity = register(broker)
    queued = broker.request(identity, "queued", "task")
    assert broker.submitted(queued["token"])
    assert not broker.cancel_unstarted(queued["token"])
    assert broker.grant_state(queued["token"]) == "revoking"
    assert not broker.started(queued["token"])
    assert not broker.release(queued["token"])
    assert broker.request(identity, "replacement", "task") is None
    assert broker.confirm_terminal(queued["token"])
    assert broker.request(identity, "replacement", "task") is not None


def test_helpers_gpu_normal_and_actor_residency_still_need_physical_free():
    broker = RunResourceBroker({"n": {"CPU": 4, "GPU": 1}}, lambda: {"n": {"CPU": 0, "GPU": 0}})
    helper = register(broker, scope(group="helper"))
    assert broker.request(helper, "helper", "helper") is None
    broker.cancel_request(helper, "helper")
    gpu = register(broker, scope(group="gpu"), resources={"CPU": 1, "GPU": 0.25})
    assert broker.request(gpu, "normal-gpu", "task") is None
    actors = register(
        broker, scope(group="actors"), resources={"CPU": 1, "GPU": 0.5}, actor_min=1, actor_max=1
    )
    assert broker.request_actor_cohort(actors, "minimum") is None
    cpu = register(broker, scope(group="cpu"))
    assert broker.request(cpu, "cpu", "task") is not None


def test_actor_calls_preserve_zero_resource_node_and_slot_protocol():
    available = {"n": {"CPU": 2, "GPU": 1}}
    broker = RunResourceBroker({"n": {"CPU": 2, "GPU": 1}}, lambda: available)
    actors = register(broker, cap=1, resources={"CPU": 1, "GPU": 0.5}, actor_min=1, actor_max=1)
    resident = broker.request_actor_cohort(actors, "resident")[0]
    broker.started(resident["token"])
    available["n"] = {"CPU": 0, "GPU": 0}
    call = broker.request(actors, "call", "actor_call", {}, "n")
    assert call["resources"] == {} and call["node_id"] == "n"
    assert broker.request(actors, "second", "actor_call", {}, "n") is None


def test_normal_does_not_reuse_submitted_helper_quota_without_terminal():
    available = {"n": {"CPU": 1}}
    broker = RunResourceBroker({"n": {"CPU": 1}}, lambda: available)
    identity = register(broker)
    helper = broker.request(identity, "helper", "helper")
    broker.submitted(helper["token"])
    available["n"]["CPU"] = 0
    assert broker.request(identity, "normal", "task") is None
    assert broker.grant_state(helper["token"]) == "revoking"
    broker.confirm_terminal(helper["token"])
    assert broker.request(identity, "normal", "task") is not None


def test_queued_normal_identity_is_idempotent_and_does_not_notify_on_repoll():
    broker = RunResourceBroker({"n": {"CPU": 1}}, lambda: {"n": {"CPU": 0}})
    identity = register(broker)
    grant = broker.request(identity, "queued", "task")
    before = broker.progress(identity)
    for _ in range(3):
        assert broker.request(identity, "queued", "task") == grant
    assert broker.progress(identity) == before
    assert broker.snapshot()["grant_count"] == 1
    assert broker.snapshot()["used"]["n"]["CPU"] == 1
    assert broker.snapshot()["counters"]["grants_issued"] == 1
