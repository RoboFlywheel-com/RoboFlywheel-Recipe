from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
from queue import Empty, Queue
from threading import Event, Lock
from types import SimpleNamespace

import pytest

from recipe.common.core import ContractError, EpisodeRef, EpisodeRefTask, FailurePolicy, SourceRef
from recipe.executor import memory_pressure
from recipe.executor.ray_data import executor as executor_module
from recipe.executor.ray_data.adapter import (
    _split_stage_transport,
    _transform_terminal_batch,
    create_stage_task,
)
from recipe.executor.ray_data.dataset_admission import (
    DATASET_BOUNDARY,
    DynamicDatasetTaskAdmission,
    compute_task_coverage,
)
from recipe.executor.ray_data.dynamic_stream import (
    GENERATION_SEALED,
    WAIT,
    BackendTaskContext,
    BackendTaskEnvelope,
    DynamicDatasetSealed,
)
from recipe.executor.ray_data.executor import ExecutionResult, RayDataExecutor
from recipe.executor.ray_data.task_source import _TaskHandoffActorImpl


def _task(index=0):
    return EpisodeRefTask.from_refs(
        (EpisodeRef.from_source(SourceRef("test", "file:///dataset", str(index), index)),)
    )


def _uids(item):
    return tuple(ref.episode_uid for ref in item.episode_refs)


def _context(dataset_id="z", generation="generation-1", lease_id="lease-1", views=()):
    return BackendTaskContext(dataset_id, "a" * 64, generation, lease_id, views)


class Source:
    def __init__(self, events=()):
        self.events = Queue()
        for event in events:
            self.events.put(event)
        self.waker = None
        self.polls = 0
        self.lock = Lock()
        self.controls = Queue()
        self.deferred = []

    def poll(self):
        self.polls += 1
        try:
            return self.events.get_nowait()
        except Empty:
            return WAIT

    def set_waker(self, callback):
        with self.lock:
            self.waker = callback
            if callback is not None and not self.events.empty():
                callback()

    def poll_control(self):
        try:
            return self.controls.get_nowait()
        except Empty:
            return WAIT

    def defer_unsubmitted(self, payload):
        self.deferred.append(payload)

    def push_control(self, event):
        self.controls.put(event)
        with self.lock:
            if self.waker is not None:
                self.waker()

    def push(self, event):
        self.events.put(event)
        with self.lock:
            if self.waker is not None:
                self.waker()


def _admission(tmp_path, source, **kwargs):
    return DynamicDatasetTaskAdmission(
        source=source,
        validate_context=kwargs.pop("validate_context", lambda _: None),
        index_path=tmp_path / "index.sqlite",
        serialize_task=executor_module.ray.cloudpickle.dumps,
        terminal_consumer=kwargs.pop("terminal_consumer", lambda _: None),
        task_identity=lambda item: item.task_id,
        task_uids=_uids,
        terminal_task_identity=lambda item: item.task_id,
        terminal_task_coverage=lambda item: compute_task_coverage(_uids(item)),
        **kwargs,
    )


def test_dynamic_admission_wait_and_reverse_datasets_complete_before_generation_end(tmp_path):
    a = BackendTaskEnvelope(_task(0), _context("z"))
    b = BackendTaskEnvelope(_task(1), _context("a", lease_id="lease-2"))
    source = Source([WAIT, a, DynamicDatasetSealed("z", "a" * 64), b])
    futures = {}
    received = []

    def complete(dataset_id):
        futures[dataset_id] = Future()
        return futures[dataset_id]

    admission = _admission(
        tmp_path, source, terminal_consumer=received.append, dataset_completion_submitter=complete
    )
    try:
        assert admission.pull() is WAIT
        assert isinstance(admission.pull(), bytes)
        assert admission.pull() is DATASET_BOUNDARY
        admission.terminal(a)
        assert "z" in futures and not futures["z"].done()
        assert admission.pull() is not None
        admission.terminal(b)
        futures["z"].set_result(None)
        admission.poll_completions()
        assert admission.completed_dataset_count == 1
        assert admission.pull() is WAIT
        source.push(DynamicDatasetSealed("a", "a" * 64))
        assert admission.pull() is DATASET_BOUNDARY
        futures["a"].set_result(None)
        admission.poll_completions()
        source.push(GENERATION_SEALED)
        assert admission.pull() is None
        admission.verify_complete()
        assert admission.completed_dataset_count == 2
        tables = {item[0] for item in admission._db.execute("SELECT name FROM sqlite_master")}
        assert "uid" not in tables
        assert received == [a, b]
    finally:
        admission.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_id", "other"),
        ("binding_digest", "b" * 64),
        ("generation", "old"),
        ("lease_id", "revoked"),
    ],
)
def test_dynamic_admission_rejects_forged_terminal_context(tmp_path, field, value):
    original = BackendTaskEnvelope(_task(), _context())
    admission = _admission(tmp_path, Source([original]))
    try:
        admission.pull()
        forged = replace(original, context=replace(original.context, **{field: value}))
        with pytest.raises(ContractError, match="binding, generation or lease"):
            admission.terminal(forged)
        admission.terminal(original)
    finally:
        admission.close()


def test_dynamic_capacity_lookahead_is_spilled_and_lease_is_rechecked(tmp_path):
    envelope = BackendTaskEnvelope(_task(), _context())
    source = Source([envelope])
    valid, capacity = True, False

    def validate(context):
        assert context == envelope.context
        if not valid:
            raise ContractError("stale generation")

    admission = _admission(
        tmp_path, source, validate_context=validate, task_payload_admitted=lambda *args: capacity
    )
    try:
        assert admission.pull() is WAIT
        assert admission.pull() is WAIT
        assert source.polls == 1
        assert admission._db.execute("SELECT source_payload FROM task").fetchone()[0]
        valid = False
        with pytest.raises(ContractError, match="stale generation"):
            admission.pull()
        valid, capacity = True, True
        assert isinstance(admission.pull(), bytes)
        assert admission._db.execute("SELECT source_payload FROM task").fetchone()[0] is None
        assert source.polls == 1
    finally:
        admission.close()


@pytest.mark.parametrize("admitted", [False, True])
def test_generation_seal_transfers_one_unsubmitted_payload_without_completing_dataset(
    tmp_path, admitted
):
    original = BackendTaskEnvelope(_task(), _context())
    source = Source([original])
    complete = []
    cleanup = []
    admission = _admission(
        tmp_path,
        source,
        task_payload_admitted=lambda *args: admitted,
        dataset_completion_consumer=complete.append,
    )
    payload = admission.pull()
    source.push_control(DynamicDatasetSealed("z", "a" * 64))
    assert admission.poll_control() is DATASET_BOUNDARY
    source.push_control(GENERATION_SEALED)
    assert admission.poll_control() is None
    deferred = admission.defer_unsubmitted(
        payload if admitted else None,
        deserialize=executor_module.ray.cloudpickle.loads,
        cleanup=lambda: cleanup.append("closed"),
    )
    assert deferred is not None
    admission.verify_complete()
    admission.close()
    assert complete == []
    assert deferred.load() == original
    assert deferred.task_id == original.item.task_id and deferred.rows == 1
    deferred.close()
    assert cleanup == ["closed"]


def test_control_seal_does_not_drop_lookahead_waiting_for_dataset_admission(tmp_path):
    original = BackendTaskEnvelope(_task(), _context())
    source = Source([original])
    completed = []
    admission = _admission(
        tmp_path,
        source,
        dataset_admitted=lambda _: False,
        dataset_completion_consumer=completed.append,
    )
    assert admission.pull() is WAIT
    source.push_control(DynamicDatasetSealed("z", "a" * 64))
    assert admission.poll_control() is DATASET_BOUNDARY
    assert completed == []
    source.push_control(GENERATION_SEALED)
    assert admission.poll_control() is None
    deferred = admission.defer_unsubmitted(
        None, deserialize=executor_module.ray.cloudpickle.loads, cleanup=lambda: None
    )
    assert deferred is not None
    admission.verify_complete()
    admission.close()
    assert deferred.load() == original


def test_safe_seal_waits_for_submitted_slot_to_be_taken():
    actor = _TaskHandoffActorImpl()
    # Reproduce the submitted-not-taken window without relying on thread scheduling.
    actor._requested = True
    actor.submit(b"must-not-disappear")
    started = Event()

    def seal():
        started.set()
        actor.seal()

    with ThreadPoolExecutor(max_workers=1) as pool:
        sealed = pool.submit(seal)
        assert started.wait(1)
        assert not sealed.done()
        assert actor.execution_progress() == (False, 1)
        assert actor.take() == (True, b"must-not-disappear")
        sealed.result(timeout=2)
    assert actor.take() == (False, None)
    assert actor.execution_progress() == (True, 1)


def test_pull_source_seal_is_asynchronous_and_wakes_owner(monkeypatch):
    from recipe.executor.ray_data import task_source

    seal: Future[None] = Future()
    reference = SimpleNamespace(future=lambda: seal)
    notifications = []
    calls = []
    actor = SimpleNamespace(seal=SimpleNamespace(remote=lambda: calls.append("seal") or reference))
    monkeypatch.setattr(task_source.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(task_source, "_TaskHandoffActor", SimpleNamespace(remote=lambda: actor))
    monkeypatch.setattr(
        task_source.ray, "wait", lambda refs, **kw: (refs if seal.done() else [], [])
    )
    monkeypatch.setattr(task_source.ray, "get", lambda ref: seal.result())
    source = task_source.PullTaskSource(on_request=lambda: notifications.append("sealed"))
    source.request_seal()
    source.request_seal()
    assert calls == ["seal"]
    assert not source.seal_complete()
    assert notifications == []
    with pytest.raises(ContractError, match="no longer accepts input"):
        source.submit(b"late-input")
    seal.set_result(None)
    assert source.seal_complete()
    assert notifications == ["sealed"]


@dataclass(frozen=True)
class View:
    stage_name: str = "probe"
    outputs: int = 1

    def bind(self, stage):
        bound = copy(stage)
        bound.outputs = self.outputs
        return bound


@pytest.mark.parametrize("metrics_enabled", [False, True])
def test_dynamic_adapter_preserves_context_and_uses_isolated_views(metrics_enabled):
    from tests.contract.executor.test_ray_data_adapter import ProbeStage, ProbeTask

    stage = ProbeStage()
    first = BackendTaskEnvelope(ProbeTask("a", 1), _context("z", views=(View(outputs=2),)))
    second = BackendTaskEnvelope(
        ProbeTask("b", 2), _context("a", lease_id="lease-2", views=(View(),))
    )
    fn = create_stage_task(
        stage, failure_policy=FailurePolicy(), run_id="run", metrics_enabled=metrics_enabled
    )
    output = fn({"item": [first, second]})
    items, batches, issues = _split_stage_transport(output["item"], enabled=metrics_enabled)
    assert not issues
    assert [item.item.task_id for item in items] == ["a:0", "a:1", "b:0"]
    assert [item.context for item in items] == [first.context, first.context, second.context]
    assert stage.process_calls == 0
    assert stage.outputs == 1
    assert bool(batches) == metrics_enabled


def test_dynamic_terminal_encoder_gets_envelope_and_keeps_processing_scope():
    from contextlib import contextmanager

    from tests.contract.executor.test_ray_data_adapter import ProbeStage, ProbeTask

    events = []
    envelope = BackendTaskEnvelope(ProbeTask("a", 1), _context())

    class Encoder:
        @contextmanager
        def processing_scope(self, items):
            assert items == [envelope]
            events.append("scope")
            try:
                yield
            finally:
                events.append("released")

        def __call__(self, item):
            pytest.fail("context-aware encoder must receive the original backend envelope")

        def encode_with_context(self, item):
            assert item.context == envelope.context
            assert events == ["scope"]
            return replace(item.item, value=99)

    fn = create_stage_task(
        ProbeStage(),
        failure_policy=FailurePolicy(),
        run_id="run",
        terminal_transform=Encoder(),
        metrics_enabled=True,
    )
    output = list(fn({"item": [envelope]}))
    items, batches, issues = _split_stage_transport(output[0]["item"], enabled=True)
    assert not issues and batches
    assert items[0].context == envelope.context
    assert items[0].item.value == 99
    assert events == ["scope", "released"]
    with pytest.raises(ContractError, match="changed the backend Task context"):
        list(
            _transform_terminal_batch(
                {"item": [envelope]}, lambda raw: BackendTaskEnvelope(raw, _context("other"))
            )
        )


def test_dynamic_control_loop_does_not_build_graph_during_wait_and_publishes_before_eof(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    source = Source()
    graph_sources = []
    first_published = Event()

    class Handoff:
        def __init__(self, *, on_request):
            self.values = Queue()
            self.closed = False
            self.on_request = on_request
            graph_sources.append(self)

        def requested(self):
            return not self.closed and self.values.empty()

        def submit(self, payload):
            self.values.put(payload)

        def request_seal(self):
            self.close()

        def seal_complete(self):
            return self.closed

        def close(self):
            if not self.closed:
                self.closed = True
                self.values.put(None)
                self.on_request()

        def shutdown(self):
            self.close()

    monkeypatch.setattr(executor_module, "PullTaskSource", Handoff)
    executor = RayDataExecutor(driver_scratch_root=tmp_path)

    def consume(pipeline, *, source, terminal_event_consumer, **kwargs):
        while (payload := source.values.get(timeout=3)) is not None:
            source.on_request()
            terminal_event_consumer(executor_module.ray.cloudpickle.loads(payload))
        return ExecutionResult((), (), ())

    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    received, completed = [], []

    def complete(dataset_id):
        completed.append(dataset_id)
        if dataset_id == "z":
            first_published.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            executor.execute_dynamic_task_stream,
            SimpleNamespace(),
            source=source,
            failure_policy=FailurePolicy(),
            run_id="dynamic",
            terminal_event_consumer=received.append,
            task_identity=lambda item: item.task_id,
            task_uids=_uids,
            terminal_task_identity=lambda item: item.task_id,
            terminal_task_coverage=lambda item: compute_task_coverage(_uids(item)),
            validate_context=lambda _: None,
            dataset_completion_consumer=complete,
        )
        time.sleep(0.08)
        assert graph_sources == []
        assert 1 <= source.polls < 30
        source.push(BackendTaskEnvelope(_task(0), _context("z")))
        source.push(DynamicDatasetSealed("z", "a" * 64))
        assert first_published.wait(2)
        assert len(graph_sources) == 1 and not graph_sources[0].closed and not result.done()
        source.push(BackendTaskEnvelope(_task(1), _context("a", lease_id="lease-2")))
        source.push(DynamicDatasetSealed("a", "a" * 64))
        source.push(GENERATION_SEALED)
        assert result.result(timeout=4).succeeded
    assert completed == ["z", "a"]
    assert len(received) == 2
    assert source.waker is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("admitted", [False, True])
def test_executor_seals_under_full_budget_and_transfers_scratch_custody(
    tmp_path, monkeypatch, admitted
):
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    original = BackendTaskEnvelope(_task(), _context())
    source = Source([original])
    graphs = []
    executor = RayDataExecutor(driver_scratch_root=tmp_path)

    class Receiver:
        allow = True

        def poll(self):
            pass

        def can_admit(self):
            return self.allow

        def wait_for_progress(self):
            pass

        def task_payload_admitted(self, *args):
            if not admitted:
                self.allow = False
                source.push_control(GENERATION_SEALED)
            return admitted

        def task_admitted(self, *args):
            pass

        def complete_dataset(self, dataset_id):
            pytest.fail("unsubmitted Task must not finalize its Dataset")

    receiver = Receiver()

    class Handoff:
        def __init__(self, *, on_request):
            self.values = Queue()
            self.closed = False
            self.on_request = on_request
            graphs.append(self)
            receiver.allow = False
            source.push_control(GENERATION_SEALED)

        def requested(self):
            return not self.closed and self.values.empty()

        def submit(self, payload):
            pytest.fail("the prefetched Task must move to the next generation")

        def request_seal(self):
            self.close()

        def seal_complete(self):
            return self.closed

        def close(self):
            if not self.closed:
                self.closed = True
                self.values.put(None)
                self.on_request()

        def shutdown(self):
            self.close()

    def consume(pipeline, *, source, **kwargs):
        assert source.values.get(timeout=2) is None
        return ExecutionResult((), (), ())

    monkeypatch.setattr(executor_module, "PullTaskSource", Handoff)
    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    result = executor.execute_dynamic_task_stream(
        SimpleNamespace(),
        source=source,
        failure_policy=FailurePolicy(),
        run_id="control",
        terminal_event_consumer=lambda _: None,
        task_identity=lambda item: item.task_id,
        task_uids=_uids,
        terminal_task_identity=lambda item: item.task_id,
        terminal_task_coverage=lambda item: compute_task_coverage(_uids(item)),
        validate_context=lambda _: None,
        result_receiver=receiver,
    )
    assert result.succeeded
    assert len(graphs) == int(admitted)
    assert len(source.deferred) == 1
    assert list(tmp_path.iterdir())
    deferred = source.deferred.pop()
    assert deferred.load() == original
    # Exactly the original Task, with only the next temporary lease changed.
    next_envelope = BackendTaskEnvelope(
        deferred.load().item, replace(original.context, generation="next", lease_id="next")
    )
    next_source = Source([next_envelope, DynamicDatasetSealed("z", "a" * 64), GENERATION_SEALED])
    next_root = tmp_path / "next"
    next_root.mkdir()
    received = []
    next_admission = _admission(next_root, next_source, terminal_consumer=received.append)
    try:
        assert isinstance(next_admission.pull(), bytes)
        next_admission.mark_submitted()
        next_admission.terminal(next_envelope)
        assert next_admission.pull() is DATASET_BOUNDARY
        assert next_admission.pull() is None
        next_admission.verify_complete()
        assert received == [next_envelope]
    finally:
        next_admission.close()
    deferred.close()
    assert [path.name for path in tmp_path.iterdir()] == ["next"]


def test_budget_blocked_result_does_not_block_generation_or_dataset_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    original = BackendTaskEnvelope(_task(), _context())
    source = Source([original])
    received, completed, graphs = [], [], []

    class Handoff:
        def __init__(self, *, on_request):
            self.values = Queue()
            self.closed = False
            self.on_request = on_request
            graphs.append(self)

        def requested(self):
            return not self.closed and self.values.empty()

        def submit(self, payload):
            self.values.put(payload)

        def request_seal(self):
            self.close()

        def seal_complete(self):
            return self.closed

        def close(self):
            if not self.closed:
                self.closed = True
                self.values.put(None)
                self.on_request()

        def shutdown(self):
            self.close()

    class Receiver:
        full = False

        def poll(self):
            pass

        def can_admit(self):
            return not self.full

        def task_admitted(self, *args):
            pass

        def prepare(self, item):
            self.full = True
            source.push_control(DynamicDatasetSealed("z", "a" * 64))
            source.push_control(GENERATION_SEALED)

        def try_receive(self, item):
            if not graphs[0].closed:
                return False
            received.append(item)
            return True

        def can_acknowledge(self):
            return graphs[0].closed

        def wait_for_progress(self):
            pass

        def complete_dataset(self, dataset_id):
            completed.append(dataset_id)
            result = Future()
            result.set_result(None)
            return result

    executor = RayDataExecutor(driver_scratch_root=tmp_path)

    def consume(pipeline, *, source, terminal_event_consumer, **kwargs):
        terminal_event_consumer(executor_module.ray.cloudpickle.loads(source.values.get(timeout=2)))
        assert source.values.get(timeout=2) is None
        return ExecutionResult((), (), ())

    monkeypatch.setattr(executor_module, "PullTaskSource", Handoff)
    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    executor.execute_dynamic_task_stream(
        SimpleNamespace(),
        source=source,
        failure_policy=FailurePolicy(),
        run_id="control",
        terminal_event_consumer=lambda _: None,
        task_identity=lambda item: item.task_id,
        task_uids=_uids,
        terminal_task_identity=lambda item: item.task_id,
        terminal_task_coverage=lambda item: compute_task_coverage(_uids(item)),
        validate_context=lambda _: None,
        result_receiver=Receiver(),
    )
    assert received == [original] and completed == ["z"]
    assert source.deferred == []
    assert not list(tmp_path.iterdir())


def test_real_service_receiver_wait_does_not_self_wake_before_first_task(tmp_path, monkeypatch):
    from recipe.govern.pipeline.multipass.stage2_service import (
        Stage2ExecutionService,
        _Generation,
        _Receiver,
        _Source,
    )

    monkeypatch.setattr(
        memory_pressure,
        "read_memory_headroom",
        lambda: memory_pressure.MemoryHeadroom(1024**3, 900 * 1024**2),
    )
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        executor_module, "PullTaskSource", lambda **kw: pytest.fail("WAIT must not build a graph")
    )
    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    service = Stage2ExecutionService(
        executor=executor,
        cluster_context=SimpleNamespace(),
        run_id="wait-combination",
        budget_bytes=64 * 1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    generation = _Generation("1", executor)
    service._generations["1"] = generation
    service._accepting = "1"
    source, receiver = _Source(service, generation), _Receiver(service, generation)
    polls = [0, 0]
    first_source_poll = Event()
    original_source, original_receiver = source.poll, receiver.poll

    def poll_source():
        polls[0] += 1
        first_source_poll.set()
        return original_source()

    def poll_receiver():
        polls[1] += 1
        return original_receiver()

    monkeypatch.setattr(source, "poll", poll_source)
    monkeypatch.setattr(receiver, "poll", poll_receiver)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(
                executor.execute_dynamic_task_stream,
                SimpleNamespace(),
                source=source,
                failure_policy=FailurePolicy(),
                run_id=service.run_id,
                terminal_event_consumer=lambda _: None,
                task_identity=lambda item: item.task_id,
                task_uids=_uids,
                terminal_task_identity=lambda item: item.task_id,
                terminal_task_coverage=lambda item: compute_task_coverage(_uids(item)),
                validate_context=service.validate_context,
                result_receiver=receiver,
            )
            try:
                assert first_source_poll.wait(3)
                time.sleep(0.08)
            finally:
                with service._condition:
                    generation.seal_reason = "test"
                    service._wake()
            assert result.result(timeout=3).succeeded
        assert 1 <= polls[0] < 30
        assert 1 <= polls[1] < 30
        assert generation.waker is None
        assert not list(tmp_path.iterdir())
    finally:
        service.close()
