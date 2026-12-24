from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import ray
from ray.data._internal.execution import streaming_executor_state as sdk
from ray.data._internal.execution.interfaces.physical_operator import DataOpTask

from recipe.executor.ray_data.resource_admission import RunMapAdmission, _find_gate
from recipe.executor.ray_data.run_resources import RunResourceScope
from recipe.executor.ray_data.scoped_progress import (
    ProgressNotifier,
    ScopedProgress,
    make_scoped_completion_processor,
)


class Ref:
    def __init__(self, value=None, *, pending=False):
        self.result = Future()
        if not pending:
            self.result.set_result(value)

    def future(self):
        return self.result


class Broker:
    def __init__(self):
        self.revision = 0
        self.calls = []
        self.watch = None

    def __getattr__(self, name):
        def remote(scope, *args):
            self.calls.append((name, args))
            if name == "progress":
                return Ref({"revision": self.revision, "closed": False})
            if name == "wait_progress":
                assert args[0] >= 0
                assert self.watch is None or self.watch.result.done()
                self.watch = Ref(pending=True)
                return self.watch
            assert name == "notify_progress"
            self.revision += 1
            if self.watch is not None and not self.watch.result.done():
                self.watch.result.set_result({"revision": self.revision, "closed": False})
            return Ref(self.revision)

        return SimpleNamespace(remote=remote)


class Queue:
    num_blocks = 0

    def has_next(self, split=None):
        return bool(self.num_blocks)


class Op:
    def __init__(self, gate, tasks=()):
        self._ray_remote_args_fn = gate
        self.tasks = tasks
        self.name = "probe"
        self.metrics = self._metrics = SimpleNamespace(
            num_tasks_submitted=0,
            num_tasks_finished=0,
            num_task_outputs_generated=0,
            num_outputs_taken=0,
            num_inputs_received=0,
        )
        self._block_ref_bundler = SimpleNamespace(num_blocks=lambda: 0)

    def get_active_tasks(self):
        return self.tasks

    def num_active_tasks(self):
        return len(self.tasks)

    def notify_in_task_output_backpressure(self, *args):
        pass

    def has_next(self):
        return False


class State:
    def __init__(self, op):
        self.op = op
        self.input_queues = []
        self.output_queue = Queue()


@pytest.fixture
def setup(monkeypatch):
    assert not ray.is_initialized()
    monkeypatch.setattr(ray, "init", lambda *a, **k: pytest.fail("no Ray in pure tests"))
    monkeypatch.setattr(ray, "get", lambda ref, **kw: ref.result.result())
    waits = []

    def wait(refs, **kwargs):
        waits.append((tuple(refs), kwargs))
        ready = [ref for ref in refs if ref.result.done()]
        ready = ready[: kwargs.get("num_returns", 1)]
        return ready, [ref for ref in refs if ref not in ready]

    monkeypatch.setattr(ray, "wait", wait)
    monkeypatch.setattr(ray, "cancel", lambda ref, **kw: ref.result.cancel())
    broker = Broker()
    scope = RunResourceScope(broker, "stage2", "1", "work")
    gate = RunMapAdmission(scope, {"num_cpus": 1})
    return broker, scope, gate, waits


def test_immediately_completed_notify_future_does_not_reenter_lock(setup):
    broker, scope, gate, waits = setup
    notifier = ProgressNotifier(scope)
    notifier.notify()
    notifier.notify()
    assert broker.revision == 2 and notifier._pending is None
    notifier.close()
    notifier.notify()
    assert broker.revision == 2


@pytest.mark.parametrize("kind", ["raw_oom", "marked_oom", "other"])
def test_worker_oom_keeps_producing_group_identity_before_reaching_sink(setup, kind):
    from recipe.executor.oom import OomExecutionError, extract_oom_evidence

    _, scope, _, _ = setup
    group = "fusion[validate+quality]"
    gate = RunMapAdmission(scope.for_group(group), {"num_cpus": 1})
    error = (
        OomExecutionError("allocation failed", stage_name="quality", worker_id="worker-known")
        if kind == "marked_oom"
        else ray.exceptions.OutOfMemoryError("node memory exceeded threshold")
    )
    if kind == "other":
        error = ValueError("invalid result")

    class Generator(Ref):
        def _stream_exhausted(self):
            return False

        def _next_sync(self, **kwargs):
            raise error

    task = DataOpTask(0, Generator("failed"), None, "probe")
    op = Op(gate, [task])
    context = ScopedProgress(scope, _find_gate)
    context.bind({op: State(op)})
    try:
        context.begin()
        with pytest.raises(ValueError if kind == "other" else OomExecutionError) as caught:
            task.on_data_ready(None, SimpleNamespace())
        evidence = extract_oom_evidence(caught.value)
        if kind == "other":
            assert evidence is None
            assert caught.value is error
        elif kind == "marked_oom":
            assert evidence.stage_name == "quality"
            assert caught.value is error
            assert evidence.worker_id == "worker-known"
        else:
            assert evidence.stage_name == group
            assert caught.value.__cause__ is error
    finally:
        context.close()


@pytest.mark.parametrize("known_operator", [False, True])
def test_deferred_worker_oom_is_attributed_after_threaded_metadata_completion(
    setup, known_operator
):
    from ray.data._internal.execution.metadata_fetcher import ThreadedMetadataFetcher

    from recipe.executor.oom import OomExecutionError, extract_oom_evidence

    _, scope, _, _ = setup
    gate = RunMapAdmission(scope.for_group("fusion[validate+quality]"), {"num_cpus": 1})

    class Block(Ref):
        def is_nil(self):
            return False

    block = Block(pending=True)
    block.result.set_exception(ray.exceptions.OutOfMemoryError("node memory exceeded threshold"))

    class Generator(Ref):
        taken = False

        def _stream_exhausted(self):
            return False

        def _next_sync(self, **kwargs):
            if self.taken:
                raise StopIteration
            self.taken = True
            return block

    task = DataOpTask(0, Generator("failed"), None, "probe", operator_name="MapBatches(validate)")
    op = Op(gate, [task])
    op.name = task.operator_name if known_operator else "unrelated operator"
    topology = {op: State(op)}
    fetcher = ThreadedMetadataFetcher()
    policy = SimpleNamespace(name="budget", max_task_output_bytes_to_read=lambda op: None)
    guard = SimpleNamespace(should_unblock=lambda op: False)
    original = getattr(
        sdk.process_completed_tasks, "_recipe_sdk_original", sdk.process_completed_tasks
    )
    process = make_scoped_completion_processor(original, _find_gate)
    try:
        with pytest.raises(
            OomExecutionError if known_operator else ray.exceptions.OutOfMemoryError
        ) as caught:
            process(topology, [policy], 0, guard, fetcher)
        assert extract_oom_evidence(caught.value).stage_name == (
            "fusion[validate+quality]" if known_operator else None
        )
        assert not fetcher._drained_tasks
    finally:
        gate.sdk_progress.close()
        fetcher.stop()


def test_single_control_bootstraps_legal_revision_filters_and_reuses_watch(setup):
    broker, scope, gate, waits = setup
    context = ScopedProgress(scope, _find_gate)
    context._arm()
    bootstrap = context.control
    assert context._take_control([bootstrap]) == []
    assert context.observed_revision == 0
    context._arm()
    watch = context.control
    context._arm()
    assert context.control is watch
    assert broker.calls[:2] == [("progress", ()), ("wait_progress", (0,))]
    context.close()
    assert context._take_control([watch]) == []


def test_real_sdk_zero_budget_ready_ref_is_suppressed_until_actual_budget_changes(setup):
    broker, scope, gate, waits = setup

    class Generator(Ref):
        def _next_sync(self, **kwargs):
            raise AssertionError("zero output budget cannot read a block")

    generator = Generator("ready")
    task = DataOpTask(0, generator, None, "probe")
    op = Op(gate, [task])
    topology = {op: State(op)}
    fetcher = SimpleNamespace(
        submit=lambda *args: None, emit_ready_and_fire_done_callbacks=lambda: []
    )
    policy = SimpleNamespace(name="budget", max_task_output_bytes_to_read=lambda op: 0)
    guard = SimpleNamespace(should_unblock=lambda op: False)
    original = getattr(
        sdk.process_completed_tasks, "_recipe_sdk_original", sdk.process_completed_tasks
    )
    process = make_scoped_completion_processor(original, _find_gate)
    assert process(topology, [policy], 0, guard, fetcher) == 0
    context = gate.sdk_progress
    assert generator in context.suppressed
    start = len(waits)
    assert process(topology, [policy], 0, guard, fetcher) == 0
    assert all(generator not in refs for refs, _ in waits[start:])
    op.metrics.num_task_outputs_generated += (
        1  # unrelated observed op progress does not consume this ref
    )
    start = len(waits)
    assert process(topology, [policy], 0, guard, fetcher) == 0
    assert all(generator not in refs for refs, _ in waits[start:])
    context.close()


def test_health_wait_uses_sdk_existing_timeout_without_sleep_and_activity_only_changes(setup):
    broker, scope, gate, waits = setup
    facts = []
    gate.admission_activity_consumer = lambda *value: facts.append(value)
    op = Op(gate)
    context = ScopedProgress(scope, _find_gate)
    context.bind({op: State(op)})
    context.wait_idle()  # first actual state is observed, no blocking wait
    assert waits == [] and facts == [(0, 0, 0)]
    context.wait_idle()  # bootstrap control snapshot is immediately ready
    context.wait_idle()  # then watch actual changes
    assert waits[-1][1]["timeout"] == sdk.WAIT_FOR_TASK_COMPLETION_TIMEOUT_S
    assert waits[-1][1]["num_returns"] == 1
    assert facts == [(0, 0, 0)]
    context.close()


def test_scope_none_keeps_original_sdk_call_and_no_notification(setup):
    broker, scope, gate, waits = setup
    calls = []

    def original(*args):
        calls.append(args)
        return 7

    process = make_scoped_completion_processor(original, _find_gate)
    op = Op(None)
    assert process({op: State(op)}, [], 0, object(), object()) == 7
    assert len(calls) == 1 and broker.calls == []


def test_per_task_remaining_budget_does_not_starve_later_ready_task(setup):
    _, _, gate, _ = setup
    calls = []

    class Task(DataOpTask):
        def on_data_ready(self, budget, fetcher):
            calls.append((self.task_index(), budget))
            if budget:
                self._pending_emit_count += 1
                return 10
            return 0

    first, second = Ref("first"), Ref("second")
    tasks = [Task(0, first, None, "probe"), Task(1, second, None, "probe")]
    op = Op(gate, [tasks[1], tasks[0]])
    topology = {op: State(op)}
    fetcher = SimpleNamespace(
        submit=lambda *args: None, emit_ready_and_fire_done_callbacks=lambda: []
    )
    policy = SimpleNamespace(name="budget", max_task_output_bytes_to_read=lambda op: 10)
    guard = SimpleNamespace(should_unblock=lambda op: False)
    original = getattr(
        sdk.process_completed_tasks, "_recipe_sdk_original", sdk.process_completed_tasks
    )
    process = make_scoped_completion_processor(original, _find_gate)
    process(topology, [policy], 0, guard, fetcher)
    assert calls == [(0, 10), (1, 0)]
    op.tasks = [tasks[1]]
    process(topology, [policy], 0, guard, fetcher)
    assert calls[-1] == (1, 10)
    assert "on_data_ready" not in vars(tasks[0])
    gate.sdk_progress.close()
    assert "on_data_ready" not in vars(tasks[1])


def test_no_active_metadata_failure_still_uses_sdk_unconditional_emission(setup):
    _, _, gate, _ = setup
    op = Op(gate)
    topology = {op: State(op)}
    fetcher = SimpleNamespace(
        submit=lambda *args: None,
        emit_ready_and_fire_done_callbacks=lambda: [("probe", ValueError("metadata-failed"))],
    )
    original = getattr(
        sdk.process_completed_tasks, "_recipe_sdk_original", sdk.process_completed_tasks
    )
    process = make_scoped_completion_processor(original, _find_gate)
    with pytest.raises(ValueError, match="metadata-failed"):
        process(topology, [], 0, SimpleNamespace(should_unblock=lambda op: False), fetcher)
    assert gate.sdk_progress._processor.__code__ is original.__code__
    gate.sdk_progress.close()


def test_notifications_coalesce_without_losing_a_later_real_change(setup):
    _, scope, _, _ = setup
    pending = []

    def notify(scope):
        ref = Ref(pending=True)
        pending.append(ref)
        return ref

    scope.broker.notify_progress = SimpleNamespace(remote=notify)
    notifier = ProgressNotifier(scope)
    notifier.notify()
    notifier.notify()
    notifier.notify()
    assert len(pending) == 1
    pending[0].result.set_result(1)
    assert len(pending) == 2
    pending[1].result.set_result(2)
    assert notifier._pending is None
    notifier.close()
