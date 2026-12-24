"""Stable Ray Data flow diagnostics plus an exact-version private shim."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, cast

from recipe.common.core.errors import ConfigurationError
from recipe.executor.flow_control import EffectiveStageFlow, RayDiagnosticsMode

if TYPE_CHECKING:
    from ray.data import DataContext

_LOGGER = logging.getLogger(__name__)
_SUPPORTED_RAY_VERSION = "2.58.0"
_INSTALL_MARKER = "_roboflywheel_ray_data_diagnostics_installed"
_INSTALL_LOCK = threading.Lock()
_RUN_ID_SUFFIX = re.compile(r"\s+\[run_id=(?P<run_id>[^\]]+)\]")


class _ArrowFallbackDetailsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.levelno == logging.DEBUG
            and isinstance(record.msg, str)
            and record.msg.startswith("Full details for Arrow conversion error on column ")
        ):
            # ArrowConversionError contains str(column_values), potentially an
            # entire loaded Episode. Both Ray Data file handlers format it.
            error_type = record.exc_info[0] if record.exc_info else None
            record.msg = "Arrow conversion diagnostics; payload details omitted (exception_type=%s)"
            record.args = (error_type.__name__ if error_type else "unknown",)
            record.exc_info = None
            record.exc_text = None
        return True


def configure_arrow_object_fallback(*, context: DataContext | None = None) -> None:
    """Keep opaque Task transport and its fallback diagnostics safe in this process."""

    from ray.data import DataContext

    # Dataset contexts can be restored independently in each Worker, including
    # workers recycled after every Task. A Driver-only assignment is insufficient.
    target = DataContext.get_current() if context is None else context
    target.enable_fallback_to_arrow_object_ext_type = True
    logger = logging.getLogger("ray.data._internal.tensor_extensions.arrow")
    with _INSTALL_LOCK:
        if not any(isinstance(item, _ArrowFallbackDetailsFilter) for item in logger.filters):
            logger.addFilter(_ArrowFallbackDetailsFilter())


class DiagnosticsInstallStatus(str, Enum):
    PUBLIC_ONLY = "public_only"
    INSTALLED = "installed"
    ALREADY_INSTALLED = "already_installed"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class RayFlowDiagnosticsSnapshot:
    run_id: str | None
    stage_name: str
    flow_generation: int
    execution_condition_digest: str
    cluster_resources: dict[str, float]
    available_resources: dict[str, float]
    object_store_capacity_bytes: int | None
    op_resource_reservation_enabled: bool | None
    op_resource_reservation_ratio: float | None
    downstream_capacity_backpressure_ratio: float | None
    physical_flow: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def format_structured_event(event: str, **fields: object) -> str:
    payload = {"event": event, **fields}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def capture_public_diagnostics(
    *, run_id: str | None, flow: EffectiveStageFlow, context: DataContext | None = None
) -> RayFlowDiagnosticsSnapshot:
    """Capture only public Ray APIs and framework-owned physical policy."""

    import ray
    from ray.data import DataContext

    context = DataContext.get_current() if context is None else context
    cluster = {str(k): float(v) for k, v in cast(Any, ray.cluster_resources)().items()}
    available = {str(k): float(v) for k, v in cast(Any, ray.available_resources)().items()}
    object_store = cluster.get("object_store_memory")
    snapshot = RayFlowDiagnosticsSnapshot(
        run_id=run_id,
        stage_name=flow.stage_name,
        flow_generation=flow.flow_generation,
        execution_condition_digest=flow.execution_condition_digest,
        cluster_resources=cluster,
        available_resources=available,
        object_store_capacity_bytes=None if object_store is None else int(object_store),
        op_resource_reservation_enabled=_optional_bool(
            getattr(context, "op_resource_reservation_enabled", None)
        ),
        op_resource_reservation_ratio=_optional_float(
            getattr(context, "op_resource_reservation_ratio", None)
        ),
        downstream_capacity_backpressure_ratio=_optional_float(
            getattr(context, "downstream_capacity_backpressure_ratio", None)
        ),
        physical_flow={
            "actor_pool_util_upscaling_threshold": _optional_float(
                getattr(
                    getattr(context, "autoscaling_config", None),
                    "actor_pool_util_upscaling_threshold",
                    None,
                )
            ),
            "actor_initial_workers": flow.actor_initial_workers,
            "actor_max_workers": flow.actor_max_workers,
            "actor_min_workers": flow.actor_min_workers,
            "actor_mode": None if flow.actor_mode is None else flow.actor_mode.value,
            "actor_stage": flow.actor_stage,
            "batch_size": flow.batch_size,
            "max_tasks_in_flight_per_actor": flow.max_tasks_in_flight_per_actor,
            "parallelism_cap": flow.parallelism_cap,
            "recovering": flow.recovering,
            "resource_cap": flow.resource_cap,
            "resource_requests": dict(flow.resource_requests),
            "ray_version": flow.ray_version,
            "op_resource_reservation_ratio": flow.op_resource_reservation_ratio,
            "downstream_capacity_backpressure_ratio": flow.downstream_capacity_backpressure_ratio,
            "object_store_budget_gate": flow.object_store_budget_gate,
            "object_store_capacity_bytes": flow.object_store_capacity_bytes,
            "spill_directory": flow.spill_directory,
            "task_max_calls": flow.task_max_calls,
        },
    )
    _LOGGER.info(
        format_structured_event(
            "physical_flow_resolved",
            run_id=run_id,
            stage_name=flow.stage_name,
            flow_generation=flow.flow_generation,
            execution_condition_digest=flow.execution_condition_digest,
            parallelism_cap=flow.parallelism_cap,
            batch_size=flow.batch_size,
            recovering=flow.recovering,
            max_tasks_in_flight_per_actor=flow.max_tasks_in_flight_per_actor,
            task_max_calls=flow.task_max_calls,
        )
    )
    return snapshot


def install_scheduler_diagnostics(mode: RayDiagnosticsMode) -> DiagnosticsInstallStatus:
    """Install observation-only scheduler hooks for the certified Ray patch release."""

    if mode is RayDiagnosticsMode.PUBLIC:
        return DiagnosticsInstallStatus.PUBLIC_ONLY

    import ray

    with _INSTALL_LOCK:
        if getattr(ray, _INSTALL_MARKER, False):
            return DiagnosticsInstallStatus.ALREADY_INSTALLED
        if ray.__version__ != _SUPPORTED_RAY_VERSION:
            if mode is RayDiagnosticsMode.SCHEDULER_REQUIRED:
                raise ConfigurationError(
                    "scheduler_required diagnostics support only Ray "
                    f"{_SUPPORTED_RAY_VERSION}; found {ray.__version__}"
                )
            _LOGGER.warning(
                "Ray scheduler diagnostics unsupported for version=%s; using public diagnostics",
                ray.__version__,
            )
            return DiagnosticsInstallStatus.UNSUPPORTED
        try:
            from ray.data._internal.actor_autoscaler import default_actor_autoscaler
            from ray.data._internal.execution import resource_manager, streaming_executor_state
            from ray.data._internal.execution.backpressure_policy import (
                downstream_capacity_backpressure_policy,
                resource_budget_backpressure_policy,
            )

            _validate_private_scheduler_api(
                resource_manager=resource_manager,
                streaming_executor_state=streaming_executor_state,
                resource_policy=resource_budget_backpressure_policy,
                downstream_policy=downstream_capacity_backpressure_policy,
                actor_autoscaler=default_actor_autoscaler,
            )
            _install_resource_admission_diagnostics(
                resource_manager, resource_budget_backpressure_policy
            )
            _install_downstream_capacity_diagnostics(downstream_capacity_backpressure_policy)
            _install_scheduling_reason_diagnostics(streaming_executor_state)
            _install_actor_autoscaling_diagnostics(default_actor_autoscaler)
        except (AttributeError, ImportError, TypeError) as error:
            if mode is RayDiagnosticsMode.SCHEDULER_REQUIRED:
                raise ConfigurationError(
                    "scheduler_required diagnostics could not install for certified Ray "
                    f"{_SUPPORTED_RAY_VERSION}: {error}"
                ) from error
            _LOGGER.warning("Ray scheduler diagnostics installation failed: %s", error)
            return DiagnosticsInstallStatus.UNSUPPORTED
        setattr(ray, _INSTALL_MARKER, True)
        return DiagnosticsInstallStatus.INSTALLED


def _validate_private_scheduler_api(
    *,
    resource_manager: Any,
    streaming_executor_state: Any,
    resource_policy: Any,
    downstream_policy: Any,
    actor_autoscaler: Any,
) -> None:
    required = (
        resource_manager.OpResourceAllocator.can_submit_new_task,
        resource_manager.ReservationOpResourceAllocator.get_budget,
        resource_policy.ResourceBudgetBackpressurePolicy.can_add_input,
        downstream_policy.DownstreamCapacityBackpressurePolicy._should_apply_backpressure,
        streaming_executor_state.get_eligible_operators,
        actor_autoscaler.DefaultActorAutoscaler._derive_target_scaling_config,
    )
    if not all(callable(item) for item in required):
        raise TypeError("certified Ray scheduler API contains a non-callable hook")


def _install_resource_admission_diagnostics(
    resource_manager_module: Any, resource_policy_module: Any
) -> None:
    policy_cls = resource_policy_module.ResourceBudgetBackpressurePolicy
    original_init = policy_cls.__init__
    original_can_add_input = policy_cls.can_add_input

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self._roboflywheel_admission_states = {}
        self._roboflywheel_admission_signatures = {}
        self._roboflywheel_resource_blocked_since = {}

    def can_add_input(self: Any, op: Any) -> bool:
        allowed = bool(original_can_add_input(self, op))
        try:
            states = _diagnostic_state(self, "_roboflywheel_admission_states")
            states[op] = allowed
            try:
                fields = _resource_admission_fields(self, op, allowed, resource_manager_module)
            except Exception as error:
                _LOGGER.debug("Ray resource diagnostics probe failed: %s", error)
                fields = {"reason": "allowed" if allowed else "resource_budget_denied"}
            signature = (allowed, fields.get("reason"))
            previous = _diagnostic_state(self, "_roboflywheel_admission_signatures")
            if previous.get(op) != signature:
                fields["blocked_duration_ms"] = _blocked_duration_ms(
                    _diagnostic_state(self, "_roboflywheel_resource_blocked_since"),
                    op,
                    blocked=not allowed,
                )
                _LOGGER.debug(
                    format_structured_event(
                        "resource_admission_blocked",
                        run_id=_operator_run_id(op),
                        stage_name=_operator_stage_name(op),
                        operator=_operator_name(op),
                        state="allowed" if allowed else "blocked",
                        policy=getattr(self, "name", type(self).__name__),
                        **fields,
                    )
                )
                previous[op] = signature
        except Exception as error:  # diagnostics must never change scheduler behavior
            _LOGGER.debug("Ray resource diagnostics update failed: %s", error)
        return allowed

    policy_cls.__init__ = init
    policy_cls.can_add_input = can_add_input


def _resource_admission_fields(
    policy: Any, op: Any, allowed: bool, resource_manager_module: Any
) -> dict[str, object]:
    manager = policy._resource_manager
    allocator = manager._op_resource_allocator
    if allocator is None:
        return {"reason": "unlimited", **_object_store_memory_fields(manager, op)}

    budget = allocator.get_budget(op)
    incremental = op.incremental_resource_usage() if budget is not None else None
    pending_output = getattr(
        getattr(op, "metrics", None), "obj_store_mem_max_pending_output_per_task", None
    )
    reason = _resource_admission_reason(
        allowed=allowed,
        incremental=incremental,
        budget=budget,
        pending_output=pending_output,
    )
    usage = manager.get_op_usage(op) if budget is not None else None
    allocation = manager.get_allocation(op) if budget is not None else None
    return {
        "reason": reason,
        **_execution_resource_fields("requested", incremental),
        **_execution_resource_fields("remaining_budget", budget),
        "pending_output_estimate_bytes": pending_output,
        **_execution_resource_fields("usage", usage),
        **_execution_resource_fields("allocation", allocation),
        **_object_store_memory_fields(manager, op),
        "allocator": type(allocator).__name__,
        "reservation_allocator": isinstance(
            allocator, resource_manager_module.ReservationOpResourceAllocator
        ),
    }


def _resource_admission_reason(
    *, allowed: bool, incremental: Any, budget: Any, pending_output: object
) -> str:
    if budget is None:
        return "unlimited"
    if allowed:
        return "allowed"
    for field, reason in (
        ("cpu", "incremental_cpu_exceeds_budget"),
        ("gpu", "incremental_gpu_exceeds_budget"),
        ("memory", "incremental_heap_memory_exceeds_budget"),
        ("object_store_memory", "incremental_object_store_memory_exceeds_budget"),
    ):
        requested = _optional_float(getattr(incremental, field, None))
        remaining = _optional_float(getattr(budget, field, None))
        if requested is not None and remaining is not None and requested > remaining:
            return reason
    output = _optional_float(pending_output)
    remaining_object_store = _optional_float(getattr(budget, "object_store_memory", None))
    if (
        output is not None
        and remaining_object_store is not None
        and output > remaining_object_store
    ):
        return "pending_output_exceeds_object_store_budget"
    return "resource_budget_denied"


def _install_downstream_capacity_diagnostics(downstream_policy_module: Any) -> None:
    policy_cls = downstream_policy_module.DownstreamCapacityBackpressurePolicy
    original_init = policy_cls.__init__
    original_should_apply = policy_cls._should_apply_backpressure

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self._roboflywheel_admission_states = {}
        self._roboflywheel_downstream_signatures = {}
        self._roboflywheel_downstream_blocked_since = {}

    def should_apply_backpressure(self: Any, op: Any) -> bool:
        blocked = bool(original_should_apply(self, op))
        try:
            states = _diagnostic_state(self, "_roboflywheel_admission_states")
            states[op] = not blocked
            try:
                fields = _downstream_capacity_fields(self, op, downstream_policy_module)
            except Exception as error:
                _LOGGER.debug("Ray downstream diagnostics probe failed: %s", error)
                fields = {}
            signature = (blocked,)
            previous = _diagnostic_state(self, "_roboflywheel_downstream_signatures")
            if previous.get(op) != signature:
                fields["blocked_duration_ms"] = _blocked_duration_ms(
                    _diagnostic_state(self, "_roboflywheel_downstream_blocked_since"),
                    op,
                    blocked=blocked,
                )
                _LOGGER.debug(
                    format_structured_event(
                        "backpressure_state_changed",
                        run_id=_operator_run_id(op),
                        stage_name=_operator_stage_name(op),
                        operator=_operator_name(op),
                        state="blocked" if blocked else "allowed",
                        policy=getattr(self, "name", type(self).__name__),
                        **fields,
                    )
                )
                previous[op] = signature
        except Exception as error:  # diagnostics must never change scheduler behavior
            _LOGGER.debug("Ray downstream diagnostics update failed: %s", error)
        return blocked

    policy_cls.__init__ = init
    policy_cls._should_apply_backpressure = should_apply_backpressure


def _downstream_capacity_fields(
    policy: Any, op: Any, downstream_policy_module: Any
) -> dict[str, object]:
    manager = policy._resource_manager
    utilized_fraction = downstream_policy_module.get_utilized_object_store_budget_fraction(
        manager,
        op,
        consider_downstream_ineligible_ops=True,
    )
    capacity = policy._get_downstream_capacity_size_bytes(op)
    output_bytes = manager.get_mem_op_outputs(op, include_ineligible_downstream=True)
    return {
        "output_bytes": output_bytes,
        "downstream_capacity_bytes": capacity,
        "output_pressure": policy._get_output_pressure(op),
        "configured_ratio": policy._backpressure_capacity_ratio,
        "utilized_object_store_budget_fraction": utilized_fraction,
        "object_store_budget_util_threshold": policy.OBJECT_STORE_BUDGET_UTIL_THRESHOLD,
        **_object_store_memory_fields(manager, op),
    }


def _install_scheduling_reason_diagnostics(module: Any) -> None:
    original = module.get_eligible_operators
    previous_reasons: dict[int, tuple[object, ...]] = {}

    def record_reasons(eligible: Any, *args: Any, **kwargs: Any) -> None:
        topology = args[0] if args else kwargs.get("topology", {})
        policies = args[1] if len(args) > 1 else kwargs.get("backpressure_policies", ())
        ensure_liveness = bool(kwargs.get("ensure_liveness", False))
        eligible_ids = {id(op) for op in eligible}
        for op, state in topology.items():
            reason, triggered_policy = _scheduling_reason(
                op,
                state,
                policies,
                eligible=id(op) in eligible_ids,
            )
            status = getattr(state, "_scheduling_status", None)
            if status is not None:
                status.reason = reason
            signature = (
                reason,
                bool(getattr(status, "runnable", False)),
                bool(getattr(status, "under_resource_limits", False)),
            )
            if previous_reasons.get(id(op)) == signature:
                continue
            _LOGGER.debug(
                format_structured_event(
                    "scheduler_decision_changed",
                    run_id=_operator_run_id(op),
                    stage_name=_operator_stage_name(op),
                    operator=_operator_name(op),
                    reason=reason,
                    triggered_policy=triggered_policy,
                    runnable=signature[1],
                    under_resource_limits=signature[2],
                    ensure_liveness=ensure_liveness,
                    active_tasks=_safe_call(op, "num_active_tasks"),
                )
            )
            previous_reasons[id(op)] = signature

    def get_eligible_operators(*args: Any, **kwargs: Any) -> Any:
        eligible = original(*args, **kwargs)
        try:
            record_reasons(eligible, *args, **kwargs)
        except Exception as error:
            _LOGGER.debug("Ray scheduler diagnostics failed: %s", error)
        return eligible

    module.get_eligible_operators = get_eligible_operators


def _scheduling_reason(
    op: Any, state: Any, policies: Any, *, eligible: bool
) -> tuple[str, str | None]:
    if bool(_safe_call(op, "has_completed")):
        return "completed", None
    triggered = next(
        (
            str(getattr(policy, "name", type(policy).__name__))
            for policy in policies
            if getattr(policy, "_roboflywheel_admission_states", {}).get(op) is False
        ),
        None,
    )
    status = getattr(state, "_scheduling_status", None)
    if triggered is not None or (
        status is not None and not bool(getattr(status, "under_resource_limits", True))
    ):
        return triggered or "resource_or_backpressure", triggered
    if eligible or bool(getattr(status, "runnable", False)):
        return "runnable", None
    if _safe_call(op, "can_add_input") is False:
        pools = _safe_call(op, "get_autoscaling_actor_pools")
        return ("no_actor_slot" if pools else "operator_cannot_accept_input"), None
    if _safe_call(state, "has_pending_bundles") is False:
        return "no_pending_inputs", None
    return "not_eligible", None


def _install_actor_autoscaling_diagnostics(autoscaler_module: Any) -> None:
    autoscaler_cls = autoscaler_module.DefaultActorAutoscaler
    original_init = autoscaler_cls.__init__
    original_derive = autoscaler_cls._derive_target_scaling_config

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self._roboflywheel_previous_scaling_decisions = {}

    def derive(self: Any, actor_pool: Any, op: Any, op_state: Any) -> Any:
        request = original_derive(self, actor_pool, op, op_state)
        try:
            decision = (
                "scale_up" if request.delta > 0 else "scale_down" if request.delta < 0 else "no_op"
            )
            scheduling_status = getattr(op_state, "_scheduling_status", None)
            scheduling_reason = getattr(scheduling_status, "reason", None)
            signature = (decision, request.delta, request.reason, scheduling_reason)
            previous = _diagnostic_state(self, "_roboflywheel_previous_scaling_decisions")
            if previous.get(actor_pool) != signature:
                manager = self._resource_manager
                _LOGGER.debug(
                    format_structured_event(
                        "actor_autoscaling_decision_changed",
                        run_id=_operator_run_id(op),
                        stage_name=_operator_stage_name(op),
                        operator=_operator_name(op),
                        decision=decision,
                        delta=request.delta,
                        scaling_reason=request.reason,
                        scheduling_reason=scheduling_reason,
                        current_actors=_safe_call(actor_pool, "current_size"),
                        min_actors=_safe_call(actor_pool, "min_size"),
                        max_actors=_safe_call(actor_pool, "max_size"),
                        running_actors=_safe_call(actor_pool, "num_running_actors"),
                        pending_actors=_safe_call(actor_pool, "num_pending_actors"),
                        active_actors=_safe_call(actor_pool, "num_active_actors"),
                        idle_actors=_safe_call(actor_pool, "num_idle_actors"),
                        utilization=_safe_call(actor_pool, "get_pool_util"),
                        tasks_in_flight=_safe_call(actor_pool, "num_tasks_in_flight"),
                        queued_input_blocks=_safe_call(op_state, "total_enqueued_input_blocks"),
                        queued_input_bytes=_safe_call(
                            op_state, "total_enqueued_input_blocks_bytes"
                        ),
                        **_execution_resource_fields("allocation", manager.get_allocation(op)),
                        **_execution_resource_fields("usage", manager.get_op_usage(op)),
                        **_execution_resource_fields("remaining_budget", manager.get_budget(op)),
                        **_object_store_memory_fields(manager, op),
                    )
                )
                previous[actor_pool] = signature
        except Exception as error:  # diagnostics must never change scheduler behavior
            _LOGGER.debug("Ray actor autoscaling diagnostics failed: %s", error)
        return request

    autoscaler_cls.__init__ = init
    autoscaler_cls._derive_target_scaling_config = derive


def _diagnostic_state(instance: Any, name: str) -> dict[Any, Any]:
    state = getattr(instance, name, None)
    if isinstance(state, dict):
        return state
    state = {}
    setattr(instance, name, state)
    return state


def _execution_resource_fields(prefix: str, resources: Any) -> dict[str, object]:
    return {
        f"{prefix}_cpu": None if resources is None else getattr(resources, "cpu", None),
        f"{prefix}_gpu": None if resources is None else getattr(resources, "gpu", None),
        f"{prefix}_heap_memory": (
            None if resources is None else getattr(resources, "memory", None)
        ),
        f"{prefix}_object_store_memory": (
            None if resources is None else getattr(resources, "object_store_memory", None)
        ),
    }


def _object_store_memory_fields(manager: Any, op: Any) -> dict[str, object]:
    return {
        "object_store_internal_bytes": manager.get_mem_op_internal(op),
        "object_store_output_bytes": manager.get_mem_op_outputs(op),
    }


def _blocked_duration_ms(states: dict[Any, float], op: Any, *, blocked: bool) -> float | None:
    if blocked:
        states.setdefault(op, time.monotonic())
        return None
    started = states.pop(op, None)
    return None if started is None else round((time.monotonic() - started) * 1000, 3)


def _operator_name(op: Any) -> str:
    name = getattr(op, "name", None)
    return str(name) if name else type(op).__name__


def _operator_run_id(op: Any) -> str | None:
    match = _RUN_ID_SUFFIX.search(_operator_name(op))
    return None if match is None else match.group("run_id")


def _operator_stage_name(op: Any) -> str:
    name = _RUN_ID_SUFFIX.sub("", _operator_name(op))
    prefix = "MapBatches("
    if name.startswith(prefix) and name.endswith(")"):
        return name[len(prefix) : -1]
    return name


def _safe_call(target: Any, method: str) -> object:
    callback = getattr(target, method, None)
    if not callable(callback):
        return None
    try:
        return callback()
    except Exception:
        return None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _optional_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def find_ray_worker_failure(error: BaseException) -> BaseException | None:
    """Return a nested Ray worker-loss exception without classifying user errors."""

    import ray

    worker_failure_types = (
        ray.exceptions.WorkerCrashedError,
        ray.exceptions.NodeDiedError,
        ray.exceptions.ActorDiedError,
        ray.exceptions.RayActorError,
        ray.exceptions.RaySystemError,
    )
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, worker_failure_types):
            return cast(BaseException, current)
        for candidate in (
            current.__cause__,
            current.__context__,
            getattr(current, "cause", None),
        ):
            if isinstance(candidate, BaseException):
                pending.append(candidate)
    return None
