# ruff: noqa: E402, I001
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core import ConfigurationError
from recipe.executor import ActorPoolMode, EffectiveStageFlow, RayDiagnosticsMode
from recipe.executor.ray_data import diagnostics


def _flow() -> EffectiveStageFlow:
    return EffectiveStageFlow(
        stage_name="decode",
        actor_stage=True,
        parallelism_cap=2,
        baseline_parallelism_cap=4,
        batch_size=3,
        flow_generation=1,
        recovering=True,
        actor_mode=ActorPoolMode.BOUNDED_AUTO,
        actor_min_workers=1,
        actor_initial_workers=1,
        actor_max_workers=2,
        max_tasks_in_flight_per_actor=1,
        task_max_calls=None,
        resource_cap=8,
        execution_condition_digest="digest-1",
    )


def test_structured_event_is_stable_json() -> None:
    encoded = diagnostics.format_structured_event(
        "flow_policy_degraded", stage_name="decode", run_id="run-1", generation=2
    )

    assert encoded == (
        '{"event":"flow_policy_degraded","generation":2,"run_id":"run-1","stage_name":"decode"}'
    )
    assert json.loads(encoded)["event"] == "flow_policy_degraded"


def test_public_diagnostics_capture_public_resources_and_physical_flow(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    context = SimpleNamespace(
        op_resource_reservation_enabled=True,
        op_resource_reservation_ratio=0.4,
        downstream_capacity_backpressure_ratio=0.7,
    )
    monkeypatch.setattr(ray, "cluster_resources", lambda: {"CPU": 8, "GPU": 2})
    monkeypatch.setattr(ray, "available_resources", lambda: {"CPU": 3})
    monkeypatch.setattr(
        diagnostics.DataContext if hasattr(diagnostics, "DataContext") else ray.data.DataContext,
        "get_current",
        lambda: context,
    )

    with caplog.at_level("INFO", logger=diagnostics.__name__):
        snapshot = diagnostics.capture_public_diagnostics(run_id="run-1", flow=_flow())

    assert snapshot.run_id == "run-1"
    assert snapshot.cluster_resources == {"CPU": 8.0, "GPU": 2.0}
    assert snapshot.available_resources == {"CPU": 3.0}
    assert snapshot.op_resource_reservation_ratio == 0.4
    assert snapshot.physical_flow["parallelism_cap"] == 2
    assert snapshot.physical_flow["recovering"] is True
    event = json.loads(caplog.records[-1].getMessage())
    assert event["max_tasks_in_flight_per_actor"] == 1
    assert event["task_max_calls"] is None


def test_unsupported_scheduler_diagnostics_degrade_or_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ray, diagnostics._INSTALL_MARKER, False, raising=False)
    monkeypatch.setattr(ray, "__version__", "9.9.9")

    assert (
        diagnostics.install_scheduler_diagnostics(RayDiagnosticsMode.SCHEDULER_BEST_EFFORT)
        is diagnostics.DiagnosticsInstallStatus.UNSUPPORTED
    )
    with pytest.raises(ConfigurationError, match="support only Ray"):
        diagnostics.install_scheduler_diagnostics(RayDiagnosticsMode.SCHEDULER_REQUIRED)


def test_certified_scheduler_diagnostics_install_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapped: list[str] = []
    monkeypatch.setattr(ray, diagnostics._INSTALL_MARKER, False, raising=False)
    monkeypatch.setattr(ray, "__version__", diagnostics._SUPPORTED_RAY_VERSION)
    monkeypatch.setattr(
        diagnostics,
        "_validate_private_scheduler_api",
        lambda **kwargs: wrapped.append("validated"),
    )
    monkeypatch.setattr(
        diagnostics,
        "_install_resource_admission_diagnostics",
        lambda *args: wrapped.append("resource"),
    )
    monkeypatch.setattr(
        diagnostics,
        "_install_downstream_capacity_diagnostics",
        lambda *args: wrapped.append("downstream"),
    )
    monkeypatch.setattr(
        diagnostics,
        "_install_scheduling_reason_diagnostics",
        lambda *args: wrapped.append("scheduler"),
    )
    monkeypatch.setattr(
        diagnostics,
        "_install_actor_autoscaling_diagnostics",
        lambda *args: wrapped.append("autoscaler"),
    )

    first = diagnostics.install_scheduler_diagnostics(RayDiagnosticsMode.SCHEDULER_BEST_EFFORT)
    second = diagnostics.install_scheduler_diagnostics(RayDiagnosticsMode.SCHEDULER_BEST_EFFORT)

    assert first is diagnostics.DiagnosticsInstallStatus.INSTALLED
    assert second is diagnostics.DiagnosticsInstallStatus.ALREADY_INSTALLED
    assert wrapped == [
        "validated",
        "resource",
        "downstream",
        "scheduler",
        "autoscaler",
    ]


@pytest.mark.parametrize("allowed", [False, True])
def test_resource_admission_wrapper_preserves_existing_policy_decision(allowed: bool) -> None:
    class Policy:
        name = "resource"

        def can_add_input(self, op: object) -> bool:
            return allowed

    existing = Policy()
    policy_module = SimpleNamespace(ResourceBudgetBackpressurePolicy=Policy)
    resource_module = SimpleNamespace(ReservationOpResourceAllocator=type("Allocator", (), {}))
    op = type("Operator", (), {"name": "decode [run_id=run-1]"})()

    diagnostics._install_resource_admission_diagnostics(resource_module, policy_module)

    assert existing.can_add_input(op) is allowed
    assert existing._roboflywheel_admission_states[op] is allowed


def test_downstream_wrapper_supports_instances_created_before_install() -> None:
    class Policy:
        name = "downstream"

        def _should_apply_backpressure(self, op: object) -> bool:
            return False

    existing = Policy()
    module = SimpleNamespace(DownstreamCapacityBackpressurePolicy=Policy)
    op = type("Operator", (), {"name": "decode [run_id=run-1]"})()

    diagnostics._install_downstream_capacity_diagnostics(module)

    assert existing._should_apply_backpressure(op) is False
    assert existing._roboflywheel_admission_states


def test_operator_name_helpers_extract_run_from_each_operator() -> None:
    run_one = SimpleNamespace(name="decode [run_id=run-1]")
    ray_operator = SimpleNamespace(name="MapBatches(decode [run_id=run-1])")

    assert diagnostics._operator_run_id(run_one) == "run-1"
    assert diagnostics._operator_stage_name(run_one) == "decode"
    assert diagnostics._operator_run_id(ray_operator) == "run-1"
    assert diagnostics._operator_stage_name(ray_operator) == "decode"


def test_scheduler_diagnostics_failure_preserves_eligible_operators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = object()
    expected = [op]
    module = SimpleNamespace(get_eligible_operators=lambda *args, **kwargs: expected)

    def broken_event(*args: object, **kwargs: object) -> str:
        raise ValueError("diagnostic probe failed")

    monkeypatch.setattr(diagnostics, "format_structured_event", broken_event)
    diagnostics._install_scheduling_reason_diagnostics(module)

    assert module.get_eligible_operators({op: object()}, [], ensure_liveness=True) is expected


def test_resource_admission_reason_explains_budget_dimension() -> None:
    requested = SimpleNamespace(cpu=2, gpu=0, memory=0, object_store_memory=0)
    budget = SimpleNamespace(cpu=1, gpu=0, memory=0, object_store_memory=0)

    reason = diagnostics._resource_admission_reason(
        allowed=False,
        incremental=requested,
        budget=budget,
        pending_output=0,
    )

    assert reason == "incremental_cpu_exceeds_budget"


def test_scheduling_reason_wrapper_preserves_result_and_records_policy() -> None:
    expected = [object()]

    class Operator:
        name = "decode"

        @staticmethod
        def has_completed() -> bool:
            return False

        @staticmethod
        def can_add_input() -> bool:
            return True

        @staticmethod
        def num_active_tasks() -> int:
            return 1

    op = Operator()
    status = SimpleNamespace(runnable=False, under_resource_limits=False)
    state = SimpleNamespace(_scheduling_status=status)
    policy = SimpleNamespace(
        name="ResourceBudget",
        _roboflywheel_admission_states={op: False},
    )
    module = SimpleNamespace(
        get_eligible_operators=lambda *args, **kwargs: expected,
    )
    diagnostics._install_scheduling_reason_diagnostics(module)

    actual = module.get_eligible_operators(
        {op: state},
        [policy],
        ensure_liveness=False,
    )

    assert actual is expected
    assert status.reason == "ResourceBudget"


def test_actor_autoscaling_wrapper_preserves_request() -> None:
    request = SimpleNamespace(delta=1, reason="pool below min size")

    class Manager:
        @staticmethod
        def get_allocation(op: object) -> None:
            return None

        @staticmethod
        def get_op_usage(op: object) -> None:
            return None

        @staticmethod
        def get_budget(op: object) -> None:
            return None

        @staticmethod
        def get_mem_op_internal(op: object) -> int:
            return 0

        @staticmethod
        def get_mem_op_outputs(op: object) -> int:
            return 0

    class Autoscaler:
        def __init__(self) -> None:
            self._resource_manager = Manager()

        def _derive_target_scaling_config(
            self, actor_pool: object, op: object, op_state: object
        ) -> object:
            return request

    module = SimpleNamespace(DefaultActorAutoscaler=Autoscaler)
    diagnostics._install_actor_autoscaling_diagnostics(module)

    class ActorPool:
        pass

    scaler = Autoscaler()
    pool = ActorPool()
    op = SimpleNamespace(name="decode")
    state = SimpleNamespace(
        _scheduling_status=SimpleNamespace(reason="runnable"),
    )

    actual = scaler._derive_target_scaling_config(pool, op, state)

    assert actual is request


def test_actor_autoscaling_wrapper_supports_instances_created_before_install() -> None:
    request = SimpleNamespace(delta=0, reason="steady")

    class Autoscaler:
        def _derive_target_scaling_config(
            self, actor_pool: object, op: object, op_state: object
        ) -> object:
            return request

    existing = Autoscaler()
    diagnostics._install_actor_autoscaling_diagnostics(
        SimpleNamespace(DefaultActorAutoscaler=Autoscaler)
    )

    actual = existing._derive_target_scaling_config(
        object(),
        SimpleNamespace(name="decode [run_id=run-1]"),
        SimpleNamespace(_scheduling_status=SimpleNamespace(reason="runnable")),
    )

    assert actual is request
    assert existing._roboflywheel_previous_scaling_decisions == {}


def test_explicit_dataset_context_does_not_modify_global_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default = ray.data.DataContext.get_current()
    monkeypatch.setattr(default, "enable_fallback_to_arrow_object_ext_type", False)
    context = default.copy()
    context.op_resource_reservation_ratio = 0.23
    monkeypatch.setattr(ray, "cluster_resources", lambda: {})
    monkeypatch.setattr(ray, "available_resources", lambda: {})
    diagnostics.configure_arrow_object_fallback(context=context)
    snapshot = diagnostics.capture_public_diagnostics(run_id="run", flow=_flow(), context=context)
    assert snapshot.op_resource_reservation_ratio == 0.23
    assert context.enable_fallback_to_arrow_object_ext_type is True
    assert default.enable_fallback_to_arrow_object_ext_type is False
