"""Run-scoped SDK readiness and progress notifications; no resource ownership."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from threading import Condition, Lock, local
from types import FunctionType, SimpleNamespace
from typing import Any, cast

from recipe.common.core.errors import ContractError
from recipe.executor.oom import OomExecutionError, extract_oom_evidence
from recipe.executor.ray_data.run_resources import RunResourceScope

GateLookup = Callable[[Any], Any]
_MISSING = object()


def _attribute_oom(error: BaseException, group: str | None) -> BaseException:
    evidence = extract_oom_evidence(error)
    if evidence is None or evidence.stage_name is not None or not group:
        return error
    attributed = OomExecutionError(
        evidence.message,
        stage_name=group,
        episode_uids=evidence.episode_uids,
        worker_id=evidence.worker_id,
    )
    attributed.__cause__ = error
    return attributed


class _MetadataObserver:
    def __init__(self, fetcher: Any, context: ScopedProgress) -> None:
        self._fetcher, self._context = fetcher, context

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fetcher, name)

    def emit_ready_and_fire_done_callbacks(self) -> list[tuple[str, BaseException]]:
        failures = self._fetcher.emit_ready_and_fire_done_callbacks()
        if not failures:
            return []
        groups = {
            op.name: gate.scope.group
            for op in self._context.topology
            if (gate := self._context.lookup(op)) is not None
        }
        return [(name, _attribute_oom(error, groups.get(name))) for name, error in failures]


class ProgressNotifier:
    """Coalesce real changes behind one in-flight notification, without a timer."""

    def __init__(self, scope: RunResourceScope) -> None:
        self.scope = scope
        self._lock = Lock()
        self._pending: Any = None
        self._dirty = False
        self._closed = False
        self._error: BaseException | None = None

    def notify(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._error is not None:
                raise ContractError("Run progress notification failed") from self._error
            if self._pending is not None:
                self._dirty = True
                return
            future = self._send_locked()
        future.add_done_callback(self._done)

    def _send_locked(self) -> Any:
        ref = self.scope.broker.notify_progress.remote(self.scope.as_dict())
        self._pending = ref
        return ref.future()

    def _done(self, future: Any) -> None:
        try:
            future.result()
        except BaseException as error:
            with self._lock:
                self._error = error
                self._pending = None
            return
        with self._lock:
            self._pending = None
            again = self._dirty and not self._closed
            self._dirty = False
        if again:
            self.notify()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._dirty = False


def notify_run_progress(scope: RunResourceScope) -> Any:
    """Notify an actual source/credit/control transition, never an observation."""
    return scope.broker.notify_progress.remote(scope.as_dict())


class _BudgetObserver:
    def __init__(self, policy: Any, progress: ScopedProgress) -> None:
        self._policy, self._progress = policy, progress

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def max_task_output_bytes_to_read(self, op: Any) -> int | None:
        value = self._policy.max_task_output_bytes_to_read(op)
        if value is not None:
            previous = self._progress.budgets.get(op)
            self._progress.budgets[op] = value if previous is None else min(previous, value)
        return cast(int | None, value)


class _GuardObserver:
    def __init__(self, guard: Any, progress: ScopedProgress) -> None:
        self._guard, self._progress = guard, progress

    def should_unblock(self, op: Any) -> bool:
        allowed = bool(self._guard.should_unblock(op))
        if allowed:
            self._progress.budgets[op] = 1
        return allowed


class ScopedProgress:
    def __init__(self, scope: RunResourceScope, lookup: GateLookup) -> None:
        self.scope, self.lookup = scope, lookup
        self.notifier = ProgressNotifier(scope)
        self.condition = Condition()
        self.revision = 0
        self.closed = False
        self.control: Any = None
        self._control_refs: set[Any] = set()
        self.observed_revision: int | None = None
        self.health_checks = 0
        self.topology: Any = {}
        self.fetcher: Any = None
        self.budgets: dict[Any, int | None] = {}
        self.refs: dict[Any, tuple[Any, Any]] = {}
        self.suppressed: dict[Any, tuple[Any, ...]] = {}
        self._ready: set[Any] = set()
        self._before: dict[Any, tuple[Any, ...]] = {}
        self._bindings: list[Any] = []
        self._signature: tuple[Any, ...] | None = None
        self._activity: tuple[int, int, int] | None = None
        self._readers: dict[Any, Any] = {}
        self._consumer = local()
        self._starving: dict[int, int] = {}
        self._processor: Any = None
        self._task_budgets: dict[Any, int | None] = {}
        self._task_methods: dict[Any, tuple[Any, Any, Any]] = {}

    def notify(self) -> None:
        with self.condition:
            if self.closed:
                return
            self.revision += 1
            self.condition.notify_all()
        self.notifier.notify()

    def bind(self, topology: Any, fetcher: Any = None) -> None:
        self.topology = topology
        if fetcher is not None:
            self.fetcher = fetcher
            self._attach(fetcher)
        for op, state in topology.items():
            self._attach(state)
            self._attach(state.output_queue)
            for queue in state.input_queues:
                self._attach(queue)
            gate = self.lookup(op)
            if gate is not None:
                if (gate.scope.phase, gate.scope.generation) != (
                    self.scope.phase,
                    self.scope.generation,
                ):
                    raise ContractError("one SDK graph cannot mix Run resource generations")
                gate.sdk_progress = self

    def _attach(self, value: Any) -> None:
        existing = getattr(value, "_recipe_scoped_progress", None)
        if existing is self:
            return
        if existing is not None:
            raise ContractError("SDK progress object belongs to another live graph")
        value._recipe_scoped_progress = self
        self._bindings.append(value)

    def _collect_refs(self) -> dict[Any, tuple[Any, Any]]:
        return {
            task.get_waitable(): (op, task)
            for op in self.topology
            for task in op.get_active_tasks()
        }

    def _metadata_ready(self, task: Any) -> tuple[Any, ...]:
        fetcher = self.fetcher
        if fetcher is None or not hasattr(fetcher, "_results_lock"):
            return ()
        refs = [
            item.meta_ref for fifo in fetcher._fifos.values() for item in fifo if item.task is task
        ]
        with fetcher._results_lock:
            return tuple((ref, ref in fetcher._results) for ref in refs)

    def _stamp(self, ref: Any) -> tuple[Any, ...]:
        op, task = self.refs[ref]
        return (
            self.budgets.get(op),
            getattr(task, "_state", None),
            id(getattr(task, "_pending_block_ref", None)),
            id(getattr(task, "_pending_meta_ref", None)),
            getattr(task, "_pending_emit_count", 0),
            id(getattr(task, "_last_block_meta", None)),
            self._metadata_ready(task),
        )

    def begin(self) -> None:
        self.refs = self._collect_refs()
        for ref in set(self._task_methods) - self.refs.keys():
            self._restore_task_method(ref)
        for ref, (_, task) in self.refs.items():
            if ref in self._task_methods or not hasattr(task, "on_data_ready"):
                continue
            original = task.on_data_ready
            previous = vars(task).get("on_data_ready", _MISSING)

            def consume(
                budget: int | None, fetcher: Any, *, _original: Any = original, _ref: Any = ref
            ) -> Any:
                self._task_budgets[_ref] = budget
                try:
                    return _original(budget, fetcher)
                except Exception as error:
                    gate = self.lookup(self.refs[_ref][0])
                    attributed = _attribute_oom(error, None if gate is None else gate.scope.group)
                    if attributed is not error:
                        raise attributed from error
                    raise

            task.on_data_ready = consume
            self._task_methods[ref] = task, previous, consume
        self._task_budgets.clear()
        self.suppressed = {ref: stamp for ref, stamp in self.suppressed.items() if ref in self.refs}
        self.budgets.clear()
        self._ready.clear()
        self._before.clear()

    def _arm(self) -> None:
        if self.control is None and not self.closed:
            self.control = (
                self.scope.broker.progress.remote(self.scope.as_dict())
                if self.observed_revision is None
                else self.scope.broker.wait_progress.remote(
                    self.scope.as_dict(), self.observed_revision
                )
            )
            self._control_refs.add(self.control)

    def _take_control(self, ready: list[Any]) -> list[Any]:
        import ray

        result = []
        for ref in ready:
            if ref not in self._control_refs:
                result.append(ref)
                continue
            self._control_refs.discard(ref)
            if self.control == ref:
                self.control = None
            if not self.closed:
                reply = ray.get(ref)
                self.observed_revision = max(self.observed_revision or 0, int(reply["revision"]))
                if reply["closed"]:
                    raise ContractError(
                        "Run resource generation closed while its SDK graph was active"
                    )
        return result

    def wait_ready(self, refs: list[Any], **kwargs: Any) -> tuple[list[Any], list[Any]]:
        """SDK body remains nonblocking so dispatch always gets a progress opportunity."""
        import ray

        allowed = [ref for ref in refs if self.suppressed.get(ref) != self._stamp(ref)]
        self._arm()
        waiting = [*allowed, *([] if self.control is None else [self.control])]
        if not waiting:
            return [], refs
        ready, _ = ray.wait(
            waiting,
            num_returns=len(waiting),
            timeout=0,
            fetch_local=kwargs.get("fetch_local", False),
        )
        ready = self._take_control(ready)
        self._ready.update(ready)
        self._before.update((ref, self._stamp(ref)) for ref in ready)
        return ready, [ref for ref in refs if ref not in ready]

    def after(self) -> None:
        current = self._collect_refs()
        for ref in self._ready:
            if ref in current and self._before[ref] == self._stamp(ref):
                stamp = self._stamp(ref)
                self.suppressed[ref] = (self._task_budgets.get(ref, stamp[0]), *stamp[1:])
            else:
                self.suppressed.pop(ref, None)
        self.report_activity()

    def _restore_task_method(self, ref: Any) -> None:
        task, previous, wrapped = self._task_methods.pop(ref)
        if task.on_data_ready is wrapped:
            if previous is _MISSING:
                del task.on_data_ready
            else:
                task.on_data_ready = previous

    def report_activity(self) -> None:
        entries = [(op, self.lookup(op)) for op in self.topology]
        entries = [(op, gate) for op, gate in entries if gate is not None]
        if not entries:
            return
        active = sum(op.num_active_tasks() for op, _ in entries)
        pending = sum(
            int(gate.pending_bundle is not None)
            + op._block_ref_bundler.num_blocks()
            + (op._bundle_queue.num_bundles() if gate.actor else 0)
            for op, gate in entries
        )
        resident = sum(len(gate.residents) + len(gate.retiring) for _, gate in entries)
        facts = active, pending, resident
        if facts != self._activity:
            self._activity = facts
            listener = entries[0][1].admission_activity_consumer
            if listener is not None:
                listener(*facts)

    def _progress_signature(self) -> tuple[Any, ...]:
        return tuple(
            (
                id(op),
                *(
                    getattr(op.metrics, name, 0)
                    for name in (
                        "num_tasks_submitted",
                        "num_tasks_finished",
                        "num_task_outputs_generated",
                        "num_outputs_taken",
                        "num_inputs_received",
                    )
                ),
                state.output_queue.num_blocks,
                op.num_active_tasks(),
            )
            for op, state in self.topology.items()
        )

    def wait_idle(self) -> None:
        import ray
        from ray.data._internal.execution.streaming_executor_state import (
            WAIT_FOR_TASK_COMPLETION_TIMEOUT_S,
        )

        signature = self._progress_signature()
        progressed, self._signature = self._signature != signature, signature
        self.report_activity()
        if progressed or self.closed:
            return
        with self.condition:
            observed_local = self.revision
        self.refs = self._collect_refs()
        allowed = [ref for ref in self.refs if self.suppressed.get(ref) != self._stamp(ref)]
        self._arm()
        with self.condition:
            if self.revision != observed_local or self.closed:
                return
        waiting = [*allowed, *([] if self.control is None else [self.control])]
        waiting.extend(self._driver_refs())
        if waiting:
            ready, _ = ray.wait(
                waiting,
                num_returns=1,
                timeout=WAIT_FOR_TASK_COMPLETION_TIMEOUT_S,
                fetch_local=False,
            )
            self._take_control(ready)
            if not ready:
                self.health_checks += 1

    @property
    def resource_revision(self) -> tuple[int | None, int]:
        return self.observed_revision, self.health_checks

    def _driver_refs(self) -> list[Any]:
        return [
            ref
            for op in self.topology
            if (gate := self.lookup(op)) is not None
            for name in ("request", "cohort_request", "status_request", "observation")
            if (ref := getattr(gate, name, None)) is not None
        ]

    def _observe_starvation(self, state: Any) -> None:
        count = state.num_waiting_consumers
        key = id(state)
        with self.condition:
            changed = self._starving.get(key, 0) != count
            self._starving[key] = count
        if changed:
            self.notify()

    def consumer_wait(self, _: float) -> None:
        state, split = self._consumer.target
        self._observe_starvation(state)
        with self.condition:
            observed = self.revision
            self.condition.wait_for(
                lambda: (
                    self.closed
                    or self.revision != observed
                    or state._finished
                    or state._exception is not None
                    or state.output_queue.has_next(split)
                )
            )

    def get_output(self, original: Any, state: Any, split: Any) -> Any:
        if original not in self._readers:
            cloned = FunctionType(
                original.__code__,
                {**original.__globals__, "time": SimpleNamespace(sleep=self.consumer_wait)},
                original.__name__,
                original.__defaults__,
                original.__closure__,
            )
            cloned.__kwdefaults__ = original.__kwdefaults__
            self._readers[original] = cloned
        self._consumer.target = state, split
        succeeded = False
        try:
            value = self._readers[original](state, split)
            succeeded = True
            return value
        finally:
            del self._consumer.target
            self._observe_starvation(state)
            if succeeded:
                self.notify()

    def close(self) -> None:
        import ray

        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.condition.notify_all()
        self.notifier.close()
        if self.control is not None:
            ray.cancel(self.control, force=False)
            self.control = None
        for value in self._bindings:
            if getattr(value, "_recipe_scoped_progress", None) is self:
                del value._recipe_scoped_progress
        for op in self.topology:
            gate = self.lookup(op)
            if gate is not None and gate.sdk_progress is self:
                gate.sdk_progress = None
        self._bindings.clear()
        self.topology = {}
        self.fetcher = None
        self.refs.clear()
        self.suppressed.clear()
        self._ready.clear()
        self._before.clear()
        for ref in list(self._task_methods):
            self._restore_task_method(ref)
        self._task_budgets.clear()
        self._processor = None
        self._readers.clear()


def bind_progress(topology: Any, lookup: GateLookup, fetcher: Any = None) -> ScopedProgress | None:
    first = next((gate for op in topology if (gate := lookup(op)) is not None), None)
    if first is None:
        return None
    context = first.sdk_progress
    if context is None:
        context = ScopedProgress(first.scope, lookup)
    context.bind(topology, fetcher)
    return cast(ScopedProgress, context)


def make_scoped_completion_processor(original: Any, lookup: GateLookup) -> Any:
    if getattr(original, "_recipe_event_completion", False):
        return original

    @wraps(original)
    def process(
        topology: Any,
        backpressure_policies: Any,
        max_errored_blocks: int,
        output_backpressure_guard: Any,
        metadata_fetcher: Any,
    ) -> Any:
        context = bind_progress(topology, lookup, metadata_fetcher)
        if context is None:
            return original(
                topology,
                backpressure_policies,
                max_errored_blocks,
                output_backpressure_guard,
                metadata_fetcher,
            )
        context.begin()
        if context._processor is None:
            context._processor = FunctionType(
                original.__code__,
                {**original.__globals__, "ray": SimpleNamespace(wait=context.wait_ready)},
                original.__name__,
                original.__defaults__,
                original.__closure__,
            )
            context._processor.__kwdefaults__ = original.__kwdefaults__
        try:
            return context._processor(
                topology,
                [_BudgetObserver(policy, context) for policy in backpressure_policies],
                max_errored_blocks,
                _GuardObserver(output_backpressure_guard, context),
                _MetadataObserver(metadata_fetcher, context),
            )
        finally:
            context.after()

    process.__dict__.update(_recipe_event_completion=True, _recipe_sdk_original=original)
    return process


def install_scoped_progress_hooks(lookup: GateLookup) -> None:
    from ray.data._internal.execution import streaming_executor as execution
    from ray.data._internal.execution import streaming_executor_state as state
    from ray.data._internal.execution.metadata_fetcher import ThreadedMetadataFetcher

    cls = execution.StreamingExecutor
    if getattr(cls, "_recipe_event_progress", False):
        return
    processor = make_scoped_completion_processor(state.process_completed_tasks, lookup)
    state.process_completed_tasks = execution.process_completed_tasks = processor
    original_step, original_shutdown = cls._scheduling_loop_step, cls.shutdown

    def step(executor: Any, topology: Any) -> Any:
        context = bind_progress(topology, lookup, executor._metadata_fetcher)
        if context is None:
            return original_step(executor, topology)
        executor._recipe_scoped_progress = context
        continuing = original_step(executor, topology)
        if continuing:
            context.wait_idle()
        else:
            context.close()
        return continuing

    def shutdown(executor: Any, *args: Any, **kwargs: Any) -> Any:
        context = getattr(executor, "_recipe_scoped_progress", None)
        if context is not None:
            context.close()
        return original_shutdown(executor, *args, **kwargs)

    cls._scheduling_loop_step, cls.shutdown = step, shutdown
    for name in ("append", "pop", "clear"):
        original = getattr(state.OpBufferQueue, name)

        def queue_change(
            queue: Any, *args: Any, _method: Any = original, _name: str = name, **kwargs: Any
        ) -> Any:
            before = len(queue) if _name == "clear" else 0
            value = _method(queue, *args, **kwargs)
            changed = _name == "append" or _name == "pop" and value is not None or before > 0
            context = getattr(queue, "_recipe_scoped_progress", None)
            if changed and context is not None:
                context.notify()
            return value

        setattr(state.OpBufferQueue, name, queue_change)
    original_output, original_finished = (
        state.OpState.get_output_blocking,
        state.OpState.mark_finished,
    )

    def get_output(op_state: Any, split: Any) -> Any:
        context = getattr(op_state, "_recipe_scoped_progress", None)
        if context is None:
            return original_output(op_state, split)
        return context.get_output(original_output, op_state, split)

    def finished(op_state: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_finished(op_state, *args, **kwargs)
        context = getattr(op_state, "_recipe_scoped_progress", None)
        if context is not None:
            context.notify()
        return result

    state.OpState.get_output_blocking, state.OpState.mark_finished = get_output, finished
    original_fetch = ThreadedMetadataFetcher._fetch

    def fetch(fetcher: Any, pending: Any) -> Any:
        context = getattr(fetcher, "_recipe_scoped_progress", None)
        if context is None:
            return original_fetch(fetcher, pending)
        with fetcher._results_lock:
            before = set(fetcher._results)
        result = original_fetch(fetcher, pending)
        with fetcher._results_lock:
            changed = bool(set(fetcher._results) - before)
        if changed:
            context.notify()
        return result

    ThreadedMetadataFetcher._fetch = fetch
    cls._recipe_event_progress = True
