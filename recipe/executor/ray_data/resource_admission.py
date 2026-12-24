"""Ray 2.58 scheduling gates for one shared Run resource owner."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any, cast
from uuid import uuid4

from recipe.common.core.errors import ContractError
from recipe.executor.ray_data.result_admission import NodeOutputAdmission
from recipe.executor.ray_data.run_resources import RunResourceScope

_INSTALL_LOCK = Lock()
_LOGGER = logging.getLogger(__name__)
_WORKER_LOGGER = logging.getLogger("ray.data.recipe.resource_admission")


def _get(reference: Any) -> Any:
    import ray

    return ray.get(reference, timeout=30)


def _ready(reference: Any) -> bool:
    import ray

    return bool(ray.wait([reference], timeout=0)[0])


def _find_gate(op: Any) -> RunMapAdmission | None:
    def find(value: Any) -> RunMapAdmission | None:
        if isinstance(value, RunMapAdmission):
            return value
        for inner in getattr(value, "__defaults__", None) or ():
            if callable(inner):
                gate = find(inner)
                if gate is not None:
                    return gate
        return None

    return find(getattr(op, "_ray_remote_args_fn", None))


@dataclass
class RunMapAdmission:
    scope: RunResourceScope
    resources: dict[str, Any]
    actor: bool = False
    output: NodeOutputAdmission | None = None
    kind: str = "task"
    run_id: str | None = None
    admission_task_capacity: int = 0
    admission_activity_consumer: Callable[[int, int, int], None] | None = None
    sdk_progress: Any = None
    pending_bundle: Any = None
    request: Any = None
    request_node_hint: str | None = None
    work_key: str | None = None
    granted: dict[str, Any] | None = None
    active: dict[str, Any] | None = None
    resident_queue: list[dict[str, Any]] = field(default_factory=list)
    resident_active: dict[str, Any] | None = None
    residents: dict[str, dict[str, Any]] = field(default_factory=dict)
    retiring: dict[str, tuple[str, float]] = field(default_factory=dict)
    cohort_request: Any = None
    cohort_key: str | None = None
    cohort_count: int = 0
    cohort_stale: bool = False
    cohort_denied_revision: tuple[int | None, int] | None = None
    runtime_epoch: int = -1
    input_finished: bool = False
    has_external_input: bool = False
    observation: Any = None
    observed_at: float = 0.0
    observed_state: tuple[bool, int] | None = None
    status_request: Any = None
    status_since: float = 0.0
    status_revision: tuple[int | None, int] | None = None
    denied_revision: tuple[int | None, int] | None = None
    denied_work_key: str | None = None
    scale_up_allowed: bool = True
    retire_idle_residents: int = 0
    minimum_deficit: int = 0
    preparing_helper: bool = False
    rotation_cursor: int = 0
    live: dict[str, tuple[Any, dict[str, Any], tuple[str, str] | None]] = field(
        default_factory=dict
    )

    def observe(self, op: Any, external: bool) -> None:
        self.has_external_input = external
        self.poll_live()
        if self.actor:
            if self.status_request is not None and _ready(self.status_request):
                status = _get(self.status_request)
                self.status_request = None
                self.scale_up_allowed = bool(status.get("scale_up_allowed", True))
                self.retire_idle_residents = int(status.get("retire_idle_residents", 0))
                self.minimum_deficit = int(status.get("minimum_deficit", 0))
                self.preparing_helper = bool(status.get("prepare_helper", False))
                self.synchronize_actor_status(op._actor_pool, status)
            self.discard_stale_cohort()
            pool = op._actor_pool
            if self.preparing_helper:
                idle_minima = [
                    self.residents[actor._actor_id.hex()]
                    for actor, state in pool._running_actors.items()
                    if state.num_tasks_in_flight == 0
                    and self.residents.get(actor._actor_id.hex(), {}).get("minimum", False)
                ]
                active_extras = [
                    self.residents[actor._actor_id.hex()]
                    for actor, state in pool._running_actors.items()
                    if state.num_tasks_in_flight > 0
                    and not self.residents.get(actor._actor_id.hex(), {}).get("minimum", True)
                ]
                pairs = len(idle_minima) * len(active_extras)
                for _ in range(min(4, pairs)):
                    index = self.rotation_cursor % pairs
                    self.rotation_cursor += 1
                    old = idle_minima[index // len(active_extras)]
                    new = active_extras[index % len(active_extras)]
                    if _get(
                        self.scope.broker.rotate_minimum.remote(
                            self.scope.as_dict(), old["token"], new["token"]
                        )
                    ):
                        old["minimum"], new["minimum"] = False, True
                        break
            while self.retire_idle_residents > 0 and (
                self.minimum_deficit > 0
                or pool.num_running_actors() + pool.num_pending_actors() > pool.min_size()
            ):
                if not pool._remove_inactive_actor():
                    break
                self.retire_idle_residents -= 1
            if self.minimum_deficit and pool.current_size() < pool.max_size():
                from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import (
                    ActorPoolScalingRequest,
                )

                pool.scale(
                    ActorPoolScalingRequest(
                        delta=self.minimum_deficit, reason="repairing minimum resource placement"
                    )
                )
            revision = None if self.sdk_progress is None else self.sdk_progress.resource_revision
            if self.status_request is None and (
                revision is None or self.status_revision != revision
            ):
                self.status_revision = revision
                self.status_since = time.monotonic()
                self.status_request = self.scope.broker.scope_status.remote(self.scope.as_dict())
        partial = op._block_ref_bundler.num_blocks() > 0 and not op._block_ref_bundler.has_next()
        state = partial, op.num_active_tasks()
        if self.observation is not None:
            if not _ready(self.observation):
                return
            _get(self.observation)
            self.observation = None
        if state != self.observed_state:
            self.observed_state = state
            self.observed_at = time.monotonic()
            self.observation = self.scope.broker.report_group_activity.remote(
                self.scope.as_dict(), partial, state[1]
            )

    def synchronize_actor_status(self, pool: Any, status: dict[str, Any]) -> None:
        runtime = status.get("runtime")
        if runtime is None or int(runtime["flow_generation"]) < self.runtime_epoch:
            return
        epoch = int(runtime["flow_generation"])
        minimum, maximum = int(runtime["actor_min"]), int(runtime["actor_max"])
        config = pool._config
        changed = (
            (minimum, maximum) != (config.min_size, config.max_size)
            or self.runtime_epoch >= 0
            and epoch > self.runtime_epoch
        )
        pool._config = replace(
            config,
            min_size=minimum,
            max_size=maximum,
            initial_size=max(minimum, min(config.initial_size, maximum)),
        )
        self.runtime_epoch = epoch
        roles = status["resident_roles"]
        for grant in (*self.residents.values(), *self.resident_queue):
            if grant["token"] in roles:
                grant["minimum"] = roles[grant["token"]]
        if changed:
            self.cancel_actor_cohort()

    def cancel_actor_cohort(self) -> None:
        """Withdraw unused expansion demand without releasing started residents."""
        for grant in self.resident_queue:
            if not _get(self.scope.broker.cancel_unstarted.remote(grant["token"])):
                raise ContractError("an unused Actor resident grant unexpectedly started")
        self.resident_queue.clear()
        if self.cohort_key is not None:
            _get(self.scope.broker.cancel_request.remote(self.scope.as_dict(), self.cohort_key))
        self.cohort_stale = True
        self.discard_stale_cohort()

    def discard_stale_cohort(self) -> None:
        if not self.cohort_stale:
            return
        if self.cohort_request is not None:
            if not _ready(self.cohort_request):
                return
            for grant in _get(self.cohort_request) or ():
                if not _get(self.scope.broker.cancel_unstarted.remote(grant["token"])):
                    raise ContractError("an unsubmitted Actor cohort unexpectedly started")
        self.cohort_request = None
        self.cohort_key = None
        self.cohort_count = 0
        self.cohort_stale = False
        self.cohort_denied_revision = None

    def __call__(self) -> dict[str, Any]:
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        grant = self.resident_active if self.actor else self.active
        if grant is None:
            return {}
        if self.output is not None and not self.actor:
            return self.output()
        return {"scheduling_strategy": NodeAffinitySchedulingStrategy(grant["node_id"], soft=False)}

    def ready(self, work_key: str, *, node_hint: str | None = None) -> bool:
        if self.granted is not None:
            return True
        revision = None if self.sdk_progress is None else self.sdk_progress.resource_revision
        if (
            revision is not None
            and self.request is None
            and self.denied_work_key == work_key
            and self.denied_revision == revision
        ):
            return False
        if self.output is not None and not self.output.ready():
            return False
        if self.output is not None:
            assert self.output.granted is not None
            node_hint = self.output.granted[0]
        if self.work_key is None:
            self.work_key = work_key
        if self.request is None:
            retargeted = self.denied_work_key is not None and self.request_node_hint != node_hint
            method = self.scope.broker.retarget_request if retargeted else self.scope.broker.request
            self.request_node_hint = node_hint
            self.request = method.remote(
                self.scope.as_dict(),
                self.work_key,
                "actor_call" if self.actor else self.kind,
                {} if self.actor else self.resources,
                node_hint,
                1,
            )
            return False
        if not _ready(self.request):
            return False
        self.granted = _get(self.request)
        self.request = None
        if self.granted is None:
            if self.output is not None and self.output.granted is not None:
                self.output.release(self.output.granted)
                self.output.granted = None
            self.denied_work_key, self.denied_revision = work_key, revision
            return False
        self.denied_work_key = None
        self.denied_revision = None
        return True

    def activate(self) -> dict[str, Any]:
        assert self.granted is not None
        grant, self.granted = self.granted, None
        if not _get(self.scope.broker.submitted.remote(grant["token"])):
            raise ContractError("normal resource authorization was revoked before submission")
        self.active = grant
        grant["_release_pending"] = True
        if self.output is not None:
            self.output.active, self.output.granted = self.output.granted, None
        return grant

    def finish(self, grant: dict[str, Any], output: tuple[str, str] | None = None) -> None:
        if not grant.pop("_release_pending", False):
            return
        self.live.pop(grant["token"], None)
        try:
            if output is not None and self.output is not None:
                self.output.release(output)
        finally:
            _get(self.scope.broker.confirm_terminal.remote(grant["token"]))

    def poll_live(self) -> None:
        for reference, grant, output in tuple(self.live.values()):
            if _ready(reference):
                self.finish(grant, output)

    def retire_actor(self, actor: Any, *, active: bool) -> None:
        import ray

        identity = actor._actor_id.hex()
        grant = self.residents.pop(identity, None)
        if grant is None:
            return
        # Pending/idle actors have no started Episode. Active actors retain their
        # credits until Ray reports actual death; removal from a pool is not release.
        if not active:
            ray.kill(actor, no_restart=True)
        self.retiring[identity] = grant["token"], time.monotonic()

    def poll_retired(self) -> None:
        from ray._private.state import actors

        for identity, (token, since) in tuple(self.retiring.items()):
            info = actors(identity)
            if info and info.get("State") == "DEAD":
                _get(self.scope.broker.confirm_terminal.remote(token))
                del self.retiring[identity]
            elif time.monotonic() - since > 30:
                raise ContractError("removed Ray Actor has not released its resident resources")

    def close(self) -> None:
        import ray

        deadline = time.monotonic() + 30
        while self.live:
            self.poll_live()
            if not self.live:
                break
            if time.monotonic() >= deadline:
                raise ContractError(
                    "Run resource Tasks did not become terminal during graph shutdown"
                )
            ray.wait(
                [reference for reference, _, _ in self.live.values()],
                num_returns=1,
                timeout=max(0, deadline - time.monotonic()),
                fetch_local=False,
            )
        if self.request is not None:
            grant = _get(self.request)
            self.request = None
            if grant is not None:
                _get(self.scope.broker.release.remote(grant["token"]))
        if self.granted is not None:
            _get(self.scope.broker.release.remote(self.granted["token"]))
            self.granted = None
        if self.work_key is not None:
            _get(self.scope.broker.cancel_request.remote(self.scope.as_dict(), self.work_key))
            self.work_key = None
        if self.cohort_request is not None:
            grants = _get(self.cohort_request)
            self.cohort_request = None
            for grant in grants or ():
                _get(self.scope.broker.release.remote(grant["token"]))
        if self.cohort_key is not None:
            for index in range(self.cohort_count):
                _get(
                    self.scope.broker.cancel_request.remote(
                        self.scope.as_dict(), f"{self.cohort_key}/{index}"
                    )
                )
        for grant in self.resident_queue:
            _get(self.scope.broker.release.remote(grant["token"]))
        self.resident_queue.clear()
        if self.output is not None:
            self.output.close()
        observation = None
        try:
            while self.retiring:
                self.poll_retired()
                if not self.retiring:
                    break
                from ray.data._internal.execution.streaming_executor_state import (
                    WAIT_FOR_TASK_COMPLETION_TIMEOUT_S,
                )

                if observation is None:
                    facts = _get(self.scope.broker.progress.remote(self.scope.as_dict()))
                    observation = self.scope.broker.wait_progress.remote(
                        self.scope.as_dict(), facts["revision"]
                    )
                ready, _ = ray.wait(
                    [observation],
                    num_returns=1,
                    timeout=WAIT_FOR_TASK_COMPLETION_TIMEOUT_S,
                    fetch_local=False,
                )
                if ready:
                    _get(observation)
                    observation = None
        finally:
            if observation is not None:
                ray.cancel(observation, force=False)


def confirm_worker_grant() -> None:
    """A finite start/fence handshake, never a request for compute while holding it."""
    from ray.data._internal.execution.interfaces.task_context import TaskContext

    context = TaskContext.get_current()
    grant = None if context is None else context.kwargs.get("recipe_resource_grant")
    if grant is not None:
        broker, token = grant
        if not _get(broker.started.remote(token)):
            raise ContractError("normal Task lost its Run resource authorization before execution")


def _observe_actor_call(blocks: Any, context: Any) -> Any:
    dispatch = context.kwargs.get("recipe_actor_dispatch")
    if dispatch is not None:
        started = time.time()
        _WORKER_LOGGER.info(
            "Run Actor call started run_id=%s group=%s dispatch_id=%s actor_id=%s "
            "started_at_unix=%.6f dispatch_to_start_seconds=%.6f",
            dispatch["run_id"],
            dispatch["group"],
            dispatch["dispatch_id"],
            dispatch["actor_id"],
            started,
            max(0.0, started - dispatch["submitted_at_unix"]),
        )
    yield from blocks


def install_run_resource_admission() -> None:
    import ray
    from ray.data._internal.execution import streaming_executor_state as streaming
    from ray.data._internal.execution.backpressure_policy import (
        resource_budget_backpressure_policy as budget_policy,
    )
    from ray.data._internal.execution.interfaces.physical_operator import PhysicalOperator
    from ray.data._internal.execution.operators.actor_pool_map_operator import (
        ActorPoolMapOperator,
        _ActorPool,
    )
    from ray.data._internal.execution.operators.task_pool_map_operator import TaskPoolMapOperator

    if ray.__version__ != "2.58.0":
        raise ContractError("Run resource admission requires certified Ray 2.58.0")
    with _INSTALL_LOCK:
        if getattr(TaskPoolMapOperator, "_recipe_run_resources", False):
            return
        original_task_schedule = TaskPoolMapOperator._try_schedule_task
        original_task_can_add = TaskPoolMapOperator.can_add_input
        original_task_done = TaskPoolMapOperator.all_inputs_done
        original_task_completed = TaskPoolMapOperator.has_completed
        original_task_bytes = TaskPoolMapOperator.internal_input_queue_num_bytes
        original_task_blocks = TaskPoolMapOperator.internal_input_queue_num_blocks
        original_eligible = streaming.get_eligible_operators
        original_budget_can_add = budget_policy.ResourceBudgetBackpressurePolicy.can_add_input

        def budget_can_add(policy: Any, op: Any) -> bool:
            if _find_gate(op) is None:
                return bool(original_budget_can_add(policy, op))
            allocator = policy._resource_manager._op_resource_allocator
            if allocator is None:
                return True
            budget = allocator.get_budget(op)
            if budget is None:
                return True
            # Per-graph compute reservations cannot arbitrate overlapping graphs.
            # The Run broker owns CPU/GPU; retain SDK memory and output backpressure.
            return bool(
                op.incremental_resource_usage().copy(cpu=0, gpu=0).satisfies_limit(budget)
                and budget.object_store_memory
                >= (op.metrics.obj_store_mem_max_pending_output_per_task or 0)
            )

        budget_policy.ResourceBudgetBackpressurePolicy.can_add_input = budget_can_add

        def submit_pending(op: Any, gate: RunMapAdmission) -> None:
            bundle = gate.pending_bundle
            if bundle is None:
                return
            if not gate.ready(f"{op.id}:{op._next_data_task_idx}"):
                return
            grant = gate.activate()
            output = None if gate.output is None else gate.output.active
            gate.pending_bundle = None
            op._metrics.on_input_dequeued(bundle, input_index=0)
            try:
                original_task_schedule(op, bundle, strict=False)
            except BaseException:
                if grant["token"] not in gate.live:
                    gate.finish(grant, output)
                raise
            finally:
                gate.active = None
                gate.work_key = None
                if gate.output is not None:
                    gate.output.active = None

        def pump_tail(op: Any, gate: RunMapAdmission) -> None:
            submit_pending(op, gate)
            if (
                gate.pending_bundle is None
                and gate.input_finished
                and op._block_ref_bundler.has_next()
            ):
                bundle, originals = op._block_ref_bundler.get_next_with_original()
                for original in originals:
                    op._metrics.on_input_dequeued(original, input_index=0)
                schedule(op, bundle, strict=False)

        def schedule(op: Any, bundle: Any, strict: bool) -> Any:
            gate = _find_gate(op)
            if gate is None:
                return original_task_schedule(op, bundle, strict)
            if gate.pending_bundle is not None:
                raise ContractError("Run admission retained more than one complete Task bundle")
            gate.pending_bundle = bundle
            op._metrics.on_input_queued(bundle, input_index=0)
            submit_pending(op, gate)
            return None

        def can_add(op: Any) -> bool:
            gate = _find_gate(op)
            return original_task_can_add(op) and (gate is None or gate.pending_bundle is None)

        def all_done(op: Any) -> Any:
            gate = _find_gate(op)
            if gate is None:
                return original_task_done(op)
            op._block_ref_bundler.finalize()
            gate.input_finished = True
            PhysicalOperator.all_inputs_done(op)
            pump_tail(op, gate)
            return None

        def completed(op: Any) -> bool:
            gate = _find_gate(op)
            if gate is not None and (
                gate.pending_bundle is not None
                or gate.input_finished
                and op._block_ref_bundler.has_next()
            ):
                return False
            return bool(original_task_completed(op))

        def queued_bytes(op: Any) -> int:
            gate = _find_gate(op)
            return int(original_task_bytes(op)) + (
                0
                if gate is None or gate.pending_bundle is None
                else gate.pending_bundle.size_bytes()
            )

        def queued_blocks(op: Any) -> int:
            gate = _find_gate(op)
            return int(original_task_blocks(op)) + (
                0
                if gate is None or gate.pending_bundle is None
                else len(gate.pending_bundle.blocks)
            )

        def eligible(topology: Any, *args: Any, **kwargs: Any) -> Any:
            for op in topology:
                gate = _find_gate(op)
                if gate is not None:
                    gate.poll_retired()
                    gate.observe(op, topology[op].has_pending_bundles())
                    if not gate.actor:
                        pump_tail(op, gate)
                    else:
                        op._try_schedule_tasks_internal()
                        if (
                            gate.input_finished
                            and not op._bundle_queue.has_next()
                            and op._block_ref_bundler.has_next()
                        ):
                            bundle, originals = op._block_ref_bundler.get_next_with_original()
                            for original in originals:
                                op._metrics.on_input_dequeued(original, input_index=0)
                            op._try_schedule_task(bundle, strict=False)
            return original_eligible(topology, *args, **kwargs)

        TaskPoolMapOperator._try_schedule_task = schedule
        TaskPoolMapOperator.can_add_input = can_add
        TaskPoolMapOperator.all_inputs_done = all_done
        TaskPoolMapOperator.has_completed = completed
        TaskPoolMapOperator.internal_input_queue_num_bytes = queued_bytes
        TaskPoolMapOperator.internal_input_queue_num_blocks = queued_blocks
        streaming.get_eligible_operators = eligible

        def patch_lifecycle(cls: Any) -> None:
            original_kwargs = cls.get_map_task_kwargs
            original_submit = cls._submit_data_task
            original_shutdown = cls._do_shutdown

            def kwargs(op: Any) -> dict[str, Any]:
                values = original_kwargs(op)
                gate = _find_gate(op)
                if gate is not None and gate.active is not None:
                    values["recipe_resource_grant"] = (gate.scope.broker, gate.active["token"])
                    if "_actor_dispatch" in gate.active:
                        values["recipe_actor_dispatch"] = gate.active["_actor_dispatch"]
                    if gate.output is not None:
                        values["recipe_result_lease"] = gate.output.active
                return cast(dict[str, Any], values)

            def submit(
                op: Any, gen: Any, inputs: Any, task_done_callback: Callable[[], None] | None = None
            ) -> Any:
                gate = _find_gate(op)
                if gate is None or gate.active is None:
                    return original_submit(op, gen, inputs, task_done_callback)
                grant = gate.active
                output = None if gate.output is None else gate.output.active
                completed = gen.completed()
                gate.live[grant["token"]] = (completed, grant, output)
                dispatch = grant.get("_actor_dispatch")
                if dispatch is not None:
                    _LOGGER.info(
                        "Run Actor call dispatched run_id=%s group=%s dispatch_id=%s actor_id=%s "
                        "actor_in_flight_before=%s pool_running=%s submitted_at_unix=%.6f",
                        dispatch["run_id"],
                        gate.scope.group,
                        dispatch["dispatch_id"],
                        dispatch["actor_id"],
                        dispatch["actor_in_flight_before"],
                        dispatch["pool_running"],
                        dispatch["submitted_at_unix"],
                    )

                def done() -> None:
                    try:
                        if task_done_callback is not None:
                            task_done_callback()
                    finally:
                        gate.finish(grant, output)

                try:
                    return original_submit(op, gen, inputs, done)
                finally:
                    if gate.actor:
                        gate.active = None
                        gate.work_key = None

            def shutdown(op: Any, force: bool = False) -> Any:
                try:
                    return original_shutdown(op, force)
                finally:
                    gate = _find_gate(op)
                    if gate is not None:
                        gate.pending_bundle = None
                        gate.close()

            cls.get_map_task_kwargs = kwargs
            cls._submit_data_task = submit
            cls._do_shutdown = shutdown

        patch_lifecycle(TaskPoolMapOperator)
        patch_lifecycle(ActorPoolMapOperator)
        _install_actor_hooks(ActorPoolMapOperator, _ActorPool)
        from recipe.executor.ray_data.scoped_progress import install_scoped_progress_hooks

        install_scoped_progress_hooks(_find_gate)
        TaskPoolMapOperator._recipe_run_resources = True


def _install_actor_hooks(actor_cls: Any, pool_cls: Any) -> None:
    original_operator_start = getattr(actor_cls, "start", None)
    original_scale = pool_cls.scale
    original_start = actor_cls._start_actor
    original_schedule = actor_cls._try_schedule_task
    original_internal = actor_cls._try_schedule_tasks_internal
    original_select = pool_cls.select_actors
    original_submitted = pool_cls.on_task_submitted
    original_release_pending = pool_cls._release_pending_actors
    original_remove_pending = pool_cls._try_remove_pending_actor
    original_release_running = pool_cls._release_running_actor
    original_running = pool_cls.pending_to_running
    original_remove_inactive = pool_cls._remove_inactive_actor
    original_can_add = actor_cls.can_add_input
    original_all_done = actor_cls.all_inputs_done

    def gate_for_pool(pool: Any) -> RunMapAdmission | None:
        op = getattr(pool._create_actor_fn, "__self__", None)
        return None if op is None else _find_gate(op)

    def start_operator(op: Any, *args: Any, **kwargs: Any) -> Any:
        assert original_operator_start is not None
        if _find_gate(op) is not None and not getattr(op, "_recipe_call_observer", False):
            from ray.data._internal.execution.operators.map_transformer import BlockMapTransformFn

            # Install before Ray freezes the transformer. Its explicit context
            # remains available before the UDF thread boundary.
            op._map_transformer.get_transform_fns().insert(
                0, BlockMapTransformFn(_observe_actor_call, disable_block_shaping=True)
            )
            op._recipe_call_observer = True
        return original_operator_start(op, *args, **kwargs)

    def scale(pool: Any, request: Any) -> Any:
        gate = gate_for_pool(pool)
        if gate is None:
            return original_scale(pool, request)
        if request.delta <= 0:
            # Ray may stop asking for an expansion before its asynchronous
            # admission completes. An abandoned FIFO entry would block calls
            # on idle residents, preventing utilization from recovering.
            gate.cancel_actor_cohort()
            return original_scale(pool, request)
        gate.discard_stale_cohort()
        if gate.cohort_stale:
            return 0
        current = pool.num_running_actors() + pool.num_pending_actors()
        count = min(request.delta, pool.max_size() - current)
        if count <= 0:
            gate.cancel_actor_cohort()
            return 0
        if current >= pool.min_size() and not gate.minimum_deficit and not gate.scale_up_allowed:
            gate.cancel_actor_cohort()
            return 0
        op = pool._create_actor_fn.__self__
        if (
            current >= pool.min_size()
            and not gate.minimum_deficit
            and not (
                gate.has_external_input
                or op._bundle_queue.has_next()
                or op._block_ref_bundler.num_blocks() > 0
            )
        ):
            gate.cancel_actor_cohort()
            return 0
        if not gate.resident_queue:
            if gate.cohort_request is None:
                revision = (
                    None if gate.sdk_progress is None else gate.sdk_progress.resource_revision
                )
                if (
                    revision is not None
                    and gate.cohort_key is not None
                    and gate.cohort_denied_revision == revision
                ):
                    return 0
                needed = max(1, gate.minimum_deficit, pool.min_size() - current)
                if gate.cohort_key is None:
                    gate.cohort_key = f"actor-cohort:{uuid4().hex}"
                    gate.cohort_count = needed
                gate.cohort_request = gate.scope.broker.request_actor_cohort.remote(
                    gate.scope.as_dict(), gate.cohort_key, gate.cohort_count
                )
                return 0
            if not _ready(gate.cohort_request):
                return 0
            gate.resident_queue = list(_get(gate.cohort_request) or ())
            gate.cohort_denied_revision = (
                None
                if gate.sdk_progress is None or gate.resident_queue
                else gate.sdk_progress.resource_revision
            )
            gate.cohort_request = None
            if gate.resident_queue:
                gate.cohort_key = None
        allowed = min(count, len(gate.resident_queue))
        if not allowed:
            return 0
        return original_scale(pool, replace(request, delta=allowed))

    def start(op: Any, labels: Any, logical_actor_id: str) -> Any:
        gate = _find_gate(op)
        if gate is None:
            return original_start(op, labels, logical_actor_id)
        if not gate.resident_queue:
            raise ContractError("Actor startup lacks a Run resident resource grant")
        grant = gate.resident_queue.pop(0)
        if not _get(gate.scope.broker.submitted.remote(grant["token"])):
            raise ContractError("Actor resident grant was revoked before creation")
        gate.resident_active = grant
        try:
            result = original_start(op, labels, logical_actor_id)
            gate.residents[result[0]._actor_id.hex()] = grant
            return result
        except BaseException:
            _get(gate.scope.broker.confirm_terminal.remote(grant["token"]))
            raise
        finally:
            gate.resident_active = None

    def running(pool: Any, ready_ref: Any) -> Any:
        gate = gate_for_pool(pool)
        actor = pool._pending_actors.get(ready_ref)
        try:
            result = original_running(pool, ready_ref)
        except BaseException:
            if gate is not None and actor is not None:
                gate.retire_actor(actor, active=False)
            raise
        if gate is not None and result is not None:
            grant = gate.residents[result._actor_id.hex()]
            if not _get(gate.scope.broker.started.remote(grant["token"])):
                raise ContractError("Actor became ready with a revoked resident grant")
        return result

    def select(pool: Any, bundle: Any = None, actor_locality_enabled: bool = False) -> Any:
        actor = original_select(pool, bundle, actor_locality_enabled)
        gate = gate_for_pool(pool)
        if gate is None or bundle is None or actor is None:
            return actor
        if not gate.scale_up_allowed or gate.minimum_deficit:
            candidates = [
                handle
                for handle, state in pool._running_actors.items()
                if gate.residents.get(handle._actor_id.hex(), {}).get("minimum", False)
                and state.num_tasks_in_flight < pool.max_tasks_in_flight_per_actor()
                and handle in pool._alive_actors_to_in_flight_tasks_heap
            ]
            if not candidates:
                return None
            actor = min(
                candidates, key=lambda handle: pool._running_actors[handle].num_tasks_in_flight
            )
        op = pool._create_actor_fn.__self__
        if not gate.ready(
            f"{op.id}:{op._next_data_task_idx}", node_hint=pool.get_actor_location(actor)
        ):
            return None
        grant = gate.activate()
        dispatch = {
            "run_id": gate.run_id,
            "group": gate.scope.group,
            "dispatch_id": grant["token"],
            "actor_id": actor._actor_id.hex(),
            "submitted_at_unix": time.time(),
            "actor_in_flight_before": pool._running_actors[actor].num_tasks_in_flight,
            "pool_running": pool.num_running_actors(),
        }
        grant["_actor_dispatch"] = dispatch
        return actor

    def on_submitted(pool: Any, actor: Any) -> Any:
        return original_submitted(pool, actor)

    def internal(op: Any) -> Any:
        gate = _find_gate(op)
        if gate is None:
            return original_internal(op)
        # The original loop can dispatch several Actor calls. Keep one granted
        # call active at a time so each callback captures its own slot token.
        try:
            return original_internal(op)
        finally:
            gate.active = None
            if gate.request is None and gate.granted is None:
                gate.work_key = None

    def schedule(op: Any, bundle: Any, strict: bool) -> Any:
        if _find_gate(op) is None:
            return original_schedule(op, bundle, strict)
        return original_schedule(op, bundle, strict=False)

    def can_add(op: Any) -> bool:
        gate = _find_gate(op)
        return original_can_add(op) and (gate is None or not op._bundle_queue.has_next())

    def all_done(op: Any) -> Any:
        gate = _find_gate(op)
        if gate is None:
            return original_all_done(op)
        from ray.data._internal.execution.interfaces.physical_operator import PhysicalOperator

        op._block_ref_bundler.finalize()
        gate.input_finished = True
        PhysicalOperator.all_inputs_done(op)
        return None

    def release_pending(pool: Any, force: bool) -> Any:
        gate = gate_for_pool(pool)
        actors = list(pool._pending_actors.values())
        result = original_release_pending(pool, force)
        if gate is not None:
            for actor in actors:
                gate.retire_actor(actor, active=False)
        return result

    def remove_pending(pool: Any) -> bool:
        gate = gate_for_pool(pool)
        actor = next(iter(pool._pending_actors.values()), None)
        result = original_remove_pending(pool)
        if result and gate is not None and actor is not None:
            gate.retire_actor(actor, active=False)
        return bool(result)

    def remove_inactive(pool: Any) -> bool:
        gate = gate_for_pool(pool)
        if gate is None:
            return bool(original_remove_inactive(pool))
        for ready_ref, actor in list(pool._pending_actors.items()):
            grant = gate.residents.get(actor._actor_id.hex())
            if grant is not None and not grant.get("minimum", False):
                # The original removal method chooses the first pending Actor.
                pool._pending_actors = {
                    ready_ref: actor,
                    **{
                        key: value
                        for key, value in pool._pending_actors.items()
                        if key != ready_ref
                    },
                }
                return remove_pending(pool)
        for actor, state in list(pool._running_actors.items()):
            grant = gate.residents.get(actor._actor_id.hex())
            if (
                grant is not None
                and not grant.get("minimum", False)
                and state.num_tasks_in_flight == 0
            ):
                release_running(pool, actor)
                return True
        return False

    def release_running(pool: Any, actor: Any) -> Any:
        gate = gate_for_pool(pool)
        state = pool._running_actors.get(actor)
        active = state is not None and state.num_tasks_in_flight > 0
        result = original_release_running(pool, actor)
        if gate is not None:
            gate.retire_actor(actor, active=active)
        return result

    pool_cls.scale = scale
    pool_cls.pending_to_running = running
    pool_cls.select_actors = select
    pool_cls.on_task_submitted = on_submitted
    pool_cls._release_pending_actors = release_pending
    pool_cls._try_remove_pending_actor = remove_pending
    pool_cls._remove_inactive_actor = remove_inactive
    pool_cls._release_running_actor = release_running
    if original_operator_start is not None:
        actor_cls.start = start_operator
    actor_cls._start_actor = start
    actor_cls._try_schedule_task = schedule
    actor_cls._try_schedule_tasks_internal = internal
    actor_cls.can_add_input = can_add
    actor_cls.all_inputs_done = all_done
