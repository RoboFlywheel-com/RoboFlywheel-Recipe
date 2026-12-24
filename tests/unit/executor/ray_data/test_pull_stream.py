from __future__ import annotations

from concurrent.futures import Future
from contextvars import ContextVar
from pathlib import Path
from queue import Queue
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")

from recipe.common.core import ContractError, EpisodeRef, EpisodeRefTask, FailurePolicy, SourceRef
from recipe.executor.ray_data import executor as executor_module
from recipe.executor.ray_data.dataset_admission import compute_task_coverage
from recipe.executor.ray_data.executor import ExecutionResult, RayDataExecutor
from recipe.govern.pipeline.multipass.pass1 import _Pass1ResultReceiver


class Receiver:
    def __init__(self, *, failure: bool = False) -> None:
        self.failure = failure
        self.completions: dict[str, Future[None]] = {}
        self.received: list[object] = []
        self.admitted = 0
        self.polls = 0

    def poll(self) -> None:
        self.polls += 1
        for future in self.completions.values():
            if not future.done() and self.polls > 2:
                if self.failure:
                    future.set_exception(RuntimeError("publication failed"))
                else:
                    future.set_result(None)

    def complete_dataset(self, dataset_id: str) -> Future[None]:
        future: Future[None] = Future()
        self.completions[dataset_id] = future
        return future

    def can_admit(self) -> bool:
        return True

    def task_admitted(self, rows: int, dataset_id: str) -> None:
        self.admitted += rows

    def prepare(self, item: object) -> None:
        pass

    def try_receive(self, item: object) -> bool:
        self.received.append(item)
        return True

    def can_acknowledge(self) -> bool:
        return True

    def wait_for_progress(self) -> None:
        pass


def test_pass1_file_write_yields_to_input_owner_and_seals_after_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    writing, admitted_next = Event(), Event()
    source_values = Queue()
    order = []
    owner_thread = get_ident()
    run_context: ContextVar[str | None] = ContextVar("pass1-run-context", default=None)
    context_token = run_context.set("run")

    class Source:
        def __init__(self, **kwargs):
            self.closed = False
            self.submitted = 0

        def requested(self):
            return not self.closed and (not self.submitted or writing.is_set())

        def submit(self, value):
            self.submitted += 1
            source_values.put(value)
            if writing.is_set():
                assert order == []
                admitted_next.set()

        def close(self):
            if not self.closed:
                self.closed = True
                source_values.put(None)

        def shutdown(self):
            self.close()

    monkeypatch.setattr(executor_module, "PullTaskSource", Source)
    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    tasks = tuple(
        EpisodeRefTask.from_refs(
            (EpisodeRef.from_source(SourceRef("test", "file:///dataset", str(i), i)),)
        )
        for i in range(2)
    )

    def execute(pipeline, *, source, terminal_event_consumer, **kwargs):
        while (payload := source_values.get(timeout=5)) is not None:
            terminal_event_consumer(executor_module.ray.cloudpickle.loads(payload))
        return ExecutionResult(outputs=(), failures=(), skipped=())

    monkeypatch.setattr(executor, "execute_admitted_pipeline", execute)

    def prepare(item):
        assert get_ident() == owner_thread

        def write():
            assert get_ident() != owner_thread
            assert run_context.get() == "run"
            if item.task_id == tasks[0].task_id:
                writing.set()
                assert admitted_next.wait(3), "input owner blocked by file work"
            order.append(("receipt", item.task_id))

        return item.task_id, write

    def received(task_id):
        assert get_ident() == owner_thread

    def seal(dataset_id):
        assert run_context.get() == "run"
        index = int(dataset_id)
        assert ("receipt", tasks[index].task_id) in order
        order.append(("sealed", dataset_id))

    receiver = _Pass1ResultReceiver(prepare, received, seal)
    try:
        executor.execute_dataset_pipeline(
            SimpleNamespace(),
            datasets=(("0", tasks[:1]), ("1", tasks[1:])),
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda _: pytest.fail("synchronous consumer used"),
            run_id="pass1-files",
            checkpoint_enabled=False,
            terminal_task_identity=lambda task: task.task_id,
            terminal_task_coverage=lambda task: compute_task_coverage(
                tuple(ref.episode_uid for ref in task.episode_refs)
            ),
            result_receiver=receiver,
        )
    finally:
        admitted_next.set()
        receiver.close()
        run_context.reset(context_token)
    assert [kind for kind, _ in order] == ["receipt", "sealed", "receipt", "sealed"]


@pytest.mark.parametrize("failure_point", ["write", "seal"])
def test_pass1_receiver_propagates_file_errors_and_drains_worker(failure_point):
    wrote = []

    def write():
        if failure_point == "write":
            raise OSError("write failed")
        wrote.append("receipt")

    def seal(dataset_id):
        raise OSError("seal failed")

    receiver = _Pass1ResultReceiver(lambda _: ("task", write), lambda _: None, seal)
    assert receiver.try_receive(object())
    assert not receiver.try_receive(object())
    assert not receiver.can_acknowledge()
    completion = receiver.complete_dataset("dataset")
    try:
        with pytest.raises(OSError, match=f"{failure_point} failed"):
            while True:
                receiver.poll()
                receiver.wait_for_progress()
    finally:
        with pytest.raises(OSError, match=f"{failure_point} failed"):
            receiver.close()
    assert completion.cancelled()
    assert wrote == ([] if failure_point == "write" else ["receipt"])


@pytest.mark.parametrize("failure", [False, True])
def test_restored_only_stream_waits_for_publication_without_ray_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: bool
) -> None:
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)

    def unexpected_source() -> None:
        pytest.fail("a restored-only stream must not start a Ray Data source")

    monkeypatch.setattr(executor_module, "PullTaskSource", unexpected_source)
    executor = RayDataExecutor(driver_scratch_root=tmp_path, collect_stage_metrics=True)
    receiver = Receiver(failure=failure)

    def execute():
        return executor._execute_pull_stream(
            SimpleNamespace(),
            datasets=(("dataset-a", ()), ("dataset-b", ())),
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda _: None,
            run_id="restored",
            checkpoint_enabled=False,
            result_receiver=receiver,
        )

    if failure:
        with pytest.raises(RuntimeError, match="publication failed"):
            execute()
    else:
        result = execute()
        assert result.output_count == 0
        assert result.stage_metrics is not None
        assert result.stage_metrics.stages == ()
        assert executor._last_dataset_task_report == {
            "schema_version": "4",
            "status": "completed",
            "dataset_count": 2,
            "completed_dataset_count": 2,
        }
    assert receiver.admitted == 0
    assert all(future.done() for future in receiver.completions.values())
    assert not list(tmp_path.iterdir())


def test_mixed_stream_preserves_first_pending_task_and_later_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    sources = []

    class Source:
        def __init__(self, *, on_request=None) -> None:
            self.values: Queue[bytes | None] = Queue()
            self.closed = False
            self.stopped = False
            sources.append(self)

        def requested(self) -> bool:
            return not self.closed

        def submit(self, value: bytes) -> None:
            self.values.put(value)

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                self.values.put(None)

        def shutdown(self) -> None:
            self.close()
            self.stopped = True

    monkeypatch.setattr(executor_module, "PullTaskSource", Source)
    executor = RayDataExecutor(driver_scratch_root=tmp_path)

    def consume(pipeline, *, source, terminal_event_consumer, **kwargs):
        while (payload := source.values.get(timeout=5)) is not None:
            terminal_event_consumer(executor_module.ray.cloudpickle.loads(payload))
        return ExecutionResult(outputs=(), failures=(), skipped=())

    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    tasks = tuple(
        EpisodeRefTask.from_refs(
            (EpisodeRef.from_source(SourceRef("test", "file:///dataset", str(i), i)),)
        )
        for i in range(2)
    )
    receiver = Receiver()
    monkeypatch.setattr(
        receiver, "can_admit", lambda: receiver.admitted - len(receiver.received) < 1
    )
    executor._execute_pull_stream(
        SimpleNamespace(),
        datasets=(("dataset-a", ()), ("dataset-b", tasks[:1]), ("dataset-c", tasks[1:])),
        failure_policy=FailurePolicy(),
        terminal_event_consumer=lambda _: None,
        run_id="mixed",
        checkpoint_enabled=False,
        terminal_task_identity=lambda task: task.task_id,
        terminal_task_coverage=lambda task: compute_task_coverage(
            tuple(ref.episode_uid for ref in task.episode_refs)
        ),
        result_receiver=receiver,
    )
    assert [item.task_id for item in receiver.received] == [task.task_id for task in tasks]
    assert receiver.admitted == 2
    assert len(sources) == 1 and sources[0].stopped
    assert executor._last_dataset_task_report["completed_dataset_count"] == 3
    assert not list(tmp_path.iterdir())


def test_source_failure_before_first_pending_task_cleans_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)

    def failed_tasks():
        raise RuntimeError("checkpoint lookup failed")
        yield

    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    with pytest.raises(RuntimeError, match="checkpoint lookup failed"):
        executor._execute_pull_stream(
            SimpleNamespace(),
            datasets=(("dataset", failed_tasks()),),
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda _: None,
            run_id="failed",
            checkpoint_enabled=False,
            result_receiver=Receiver(),
        )
    assert not list(tmp_path.iterdir())


def test_empty_stream_still_requires_checkpoint_actor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(executor_module, "get_checkpoint_actor_handle", lambda **_: None)
    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    with pytest.raises(ContractError, match="requires an active actor"):
        executor._execute_pull_stream(
            SimpleNamespace(),
            datasets=(),
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda _: None,
            run_id="empty",
            checkpoint_enabled=True,
            result_receiver=Receiver(),
        )
    assert not list(tmp_path.iterdir())


def test_publication_error_cancels_consumer_before_first_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from threading import Event

    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    started, cancelled = Event(), Event()

    class Source:
        def __init__(self, *, on_request=None):
            pass

        def requested(self):
            return False

        def close(self):
            pass

        def shutdown(self):
            pass

    class RunningExecution:
        def shutdown(self, force, exception=None):
            assert force
            cancelled.set()

    def consume(*args, **kwargs):
        scope = kwargs.get("cancellation")
        if scope is not None:
            scope.register(RunningExecution())
        started.set()
        cancelled.wait(3)
        return ExecutionResult(outputs=(), failures=(), skipped=())

    receiver = Receiver()

    def poll():
        if started.is_set():
            raise RuntimeError("publication failed before first result")

    receiver.poll = poll
    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    monkeypatch.setattr(executor_module, "PullTaskSource", Source)
    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    task = EpisodeRefTask.from_refs(
        (EpisodeRef.from_source(SourceRef("test", "file:///dataset", "0", 0)),)
    )
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="publication failed before first result"):
        executor._execute_pull_stream(
            SimpleNamespace(),
            datasets=(("dataset", (task,)),),
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda _: None,
            run_id="cancelled",
            checkpoint_enabled=False,
            result_receiver=receiver,
        )
    assert cancelled.is_set(), "the already-running consumer was not cancelled"
    assert time.monotonic() - began < 1
    assert not list(tmp_path.iterdir())


def test_cancel_before_ray_executor_registration_preserves_first_error() -> None:
    from recipe.executor.ray_data.cancellation import PullStreamCancellation

    calls = []
    scope = PullStreamCancellation()
    error = RuntimeError("first publication error")
    scope.cancel(error)
    scope.cancel(RuntimeError("secondary cleanup error"))
    with pytest.raises(RuntimeError, match="first publication error") as caught:
        scope.register(SimpleNamespace(shutdown=lambda **kwargs: calls.append(kwargs)))
    assert caught.value is error
    assert calls == [{"force": True, "exception": error}]


def test_prepare_returning_after_cleanup_deadline_does_not_wait_for_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    entered, release, finished = Event(), Event(), Event()
    pending = []
    consumer_errors = []
    original_error = RuntimeError("publication failed during prepare")

    class ObservedFuture(Future):
        def __init__(self):
            super().__init__()
            pending.append(self)

    class Source:
        def __init__(self, *, on_request=None):
            pass

        def requested(self):
            return False

        def close(self):
            pass

        def shutdown(self):
            pass

    receiver = Receiver()

    def prepare(item):
        entered.set()
        assert release.wait(5)

    def poll():
        if entered.is_set():
            raise original_error

    receiver.prepare, receiver.poll = prepare, poll
    task = EpisodeRefTask.from_refs(
        (EpisodeRef.from_source(SourceRef("test", "file:///dataset", "0", 0)),)
    )

    def consume(*args, terminal_event_consumer, **kwargs):
        try:
            terminal_event_consumer(task)
        except BaseException as error:
            consumer_errors.append(error)
            raise
        finally:
            finished.set()

    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(executor_module, "PullTaskSource", Source)
    monkeypatch.setattr(executor_module, "Future", ObservedFuture)
    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    # Advance only this Driver's cleanup clock beyond its ten-second deadline.
    ticks = iter((0.0, 11.0))
    monkeypatch.setattr(executor_module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    try:
        with pytest.raises(RuntimeError, match="publication failed during prepare") as caught:
            executor._execute_pull_stream(
                SimpleNamespace(),
                datasets=(("dataset", (task,)),),
                failure_policy=FailurePolicy(),
                terminal_event_consumer=lambda _: None,
                run_id="late-prepare",
                checkpoint_enabled=False,
                result_receiver=receiver,
            )
        assert caught.value is original_error
        release.set()
        assert finished.wait(1), "late relay blocked on an abandoned acknowledgement"
        assert consumer_errors == [original_error]
        assert not list(tmp_path.iterdir())
    finally:
        release.set()
        # Unblock the old implementation after a failing reproduction.
        for future in pending:
            if not future.done():
                future.set_exception(RuntimeError("test cleanup"))
        assert finished.wait(2)


def test_cancellable_iterator_preserves_priming_and_populated_stats() -> None:
    from recipe.executor.ray_data.cancellation import (
        CancellableDataIterator,
        PullStreamCancellation,
    )

    scope = PullStreamCancellation()
    primed = False
    captured_stats = []

    def bundles(executor):
        nonlocal primed
        assert scope._executor is executor, "cancellation must be possible before row one"
        primed = True
        yield "first"
        yield "second"

    executor = SimpleNamespace(get_stats=lambda: {"primed": primed})
    dataset = SimpleNamespace(
        _logical_plan=SimpleNamespace(dag="dag"),
        _cache=SimpleNamespace(get_bundle=lambda _: None, set_stats=captured_stats.append),
        _create_executor=lambda: executor,
        _build_bundle_iterator=bundles,
    )
    rows, stats, owns_blocks, running = CancellableDataIterator(
        dataset, scope
    )._to_ref_bundle_iterator()
    assert list(rows) == ["first", "second"]
    assert stats == {"primed": True}
    assert captured_stats == [stats]
    assert not owns_blocks and running is executor


@pytest.mark.parametrize("register_before_cancel", [False, True])
def test_acknowledgement_registration_and_cancellation_are_coordinated(
    register_before_cancel: bool,
) -> None:
    from recipe.executor.ray_data.cancellation import PullStreamCancellation

    scope = PullStreamCancellation()
    error = RuntimeError("publication failed")
    if register_before_cancel:
        acknowledgement = scope.register_acknowledgement()

        def shutdown(**kwargs):
            assert acknowledgement.done(), "SDK shutdown must not wait for a blocked callback"

        scope.register(SimpleNamespace(shutdown=shutdown))
        scope.cancel(error)
        # A late Driver acknowledgement must not double-resolve the Future.
        scope.acknowledge(acknowledgement)
        with pytest.raises(RuntimeError, match="publication failed") as caught:
            acknowledgement.result(timeout=0)
    else:
        scope.cancel(error)
        with pytest.raises(RuntimeError, match="publication failed") as caught:
            scope.register_acknowledgement()
    assert caught.value is error


def test_completed_acknowledgement_is_preserved_by_later_cancellation() -> None:
    from recipe.executor.ray_data.cancellation import PullStreamCancellation

    scope = PullStreamCancellation()
    acknowledgement = scope.register_acknowledgement()
    scope.acknowledge(acknowledgement)
    scope.cancel(RuntimeError("later publication failure"))
    assert acknowledgement.result(timeout=0) is None


def test_cancellable_iterator_reuses_cached_bundle_without_executor() -> None:
    from recipe.executor.ray_data.cancellation import (
        CancellableDataIterator,
        PullStreamCancellation,
    )

    dataset = SimpleNamespace(
        _logical_plan=SimpleNamespace(dag="dag"),
        _cache=SimpleNamespace(get_bundle=lambda _: "cached", get_stats=lambda: "stats"),
    )
    rows, stats, owns_blocks, executor = CancellableDataIterator(
        dataset, PullStreamCancellation()
    )._to_ref_bundle_iterator()
    assert list(rows) == ["cached"] and stats == "stats"
    assert not owns_blocks and executor is None
    assert dataset._current_executor is None


@pytest.mark.parametrize("ending", ["exhaust", "close", "failure"])
def test_zero_prefetch_terminal_iteration_owns_all_ray_access_until_closed(ending: str) -> None:
    import threading

    from ray.data._internal.block_batching.interfaces import BatchMetadata, FinalizedBatch
    from ray.data._internal.stats import DatasetStats

    from recipe.executor.ray_data.cancellation import (
        CancellableDataIterator,
        PullStreamCancellation,
    )

    owner = threading.get_ident()
    events = []
    stats = DatasetStats(metadata={}, parent=None)
    iterator = CancellableDataIterator(SimpleNamespace(), PullStreamCancellation())
    batches = iterator._create_batch_iterator(
        iter(()),
        stats=stats,
        dataset_tags=None,
        clear_block_after_read=False,
        batch_size=1,
        batch_format="numpy",
        prefetch_batches=0,
    )
    prefetch_thread = batches._prefetcher._thread

    def pipeline(refs):
        try:
            events.append(("produce", threading.get_ident()))
            yield FinalizedBatch(
                BatchMetadata(batch_idx=0, num_rows=1),
                {"item": ["payload"]},
                on_consume=lambda: events.append(("consume", threading.get_ident())),
            )
            if ending == "failure":
                raise OSError("producer failed")
        finally:
            events.append(("closed", threading.get_ident()))

    batches._pipeline = pipeline
    rows = iter(batches)
    assert next(rows) == {"item": ["payload"]}
    if ending == "close":
        rows.close()
    elif ending == "failure":
        with pytest.raises(OSError, match="producer failed"):
            next(rows)
    else:
        assert list(rows) == []
    assert events == [("produce", owner), ("consume", owner), ("closed", owner)]
    assert not prefetch_thread.is_alive()
    assert stats.iter_user_s.get() >= 0
    assert stats.iter_total_blocked_s.get() > 0
