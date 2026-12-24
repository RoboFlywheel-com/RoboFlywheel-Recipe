from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from recipe.common.core import DatasetManifest, Episode, EpisodeRef, SourceRef
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask, EpisodeTask
from recipe.executor import memory_pressure
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.pipeline.multipass import stage2_service as module
from recipe.govern.pipeline.multipass.cooperative import run_steps
from recipe.govern.pipeline.multipass.stage2_service import Stage2ExecutionService
from recipe.govern.pipeline.result_transport import StagedTaskResult, terminal_task_coverage
from recipe.govern.stages.writers.governance import GovernanceSidecarWriter
from recipe.govern.stages.writers.prepared_view import GovernanceWriterView


@pytest.fixture(autouse=True)
def host_memory_headroom(monkeypatch):
    monkeypatch.setattr(
        memory_pressure,
        "read_memory_headroom",
        lambda: memory_pressure.MemoryHeadroom(8 * 1024**3, 7 * 1024**3),
    )


def test_state_codec_shares_result_credit_and_abort_wakes_blocked_reader():
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="codec",
        budget_bytes=64 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    waiting, acquired = threading.Event(), threading.Event()

    def reader():
        waiting.set()
        with service.state_workspace(40 * 1024, 64 * 1024):
            acquired.set()

    try:
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            service.state_workspace(40 * 1024, 64 * 1024) as amount,
        ):
            assert amount == 64 * 1024
            future = pool.submit(reader)
            assert waiting.wait(1)
            assert not acquired.is_set()
            service.abort(RuntimeError("cancel shared state read"))
            with pytest.raises(RuntimeError, match="cancel shared state read"):
                future.result(timeout=1)
        snapshot = service.inbox.snapshot()
        assert snapshot["reserved_bytes"] == 0
        assert snapshot["peak_total_reserved_bytes"] <= 64 * 1024
    finally:
        service.close()


def test_stage2_reuses_physical_memory_validation_and_pressure_wakeup(monkeypatch):
    checked = []
    caller = threading.current_thread()
    pressured = True

    class Gate:
        sample_interval_seconds = 0.001

        def validate_budget(self, amount):
            checked.append(amount)

        def pressured(self):
            # Pressure subsides before the watcher takes its next sample.
            return pressured and threading.current_thread() is caller

    monkeypatch.setattr(module, "MemoryPressureGate", Gate)
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="pressure",
        budget_bytes=65536,
        dataset_ids=(),
        max_episode_rows=1,
    )
    try:
        assert checked == [65536]
        progress = service.progress_future()
        assert not service.inbox.can_admit()
        pressured = False
        progress.result(timeout=1)
        assert service.inbox.can_admit()

        progress = service.progress_future()
        pressured = True
        assert not service.inbox.can_admit()
        pressured = False
        progress.result(timeout=1)
        assert service.inbox.can_admit()
    finally:
        service.close()


def test_stage2_does_not_admit_work_while_stopping_pressure_monitor(monkeypatch):
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="closed-pressure-monitor",
        budget_bytes=65536,
        dataset_ids=(),
        max_episode_rows=1,
    )
    assert service.inbox.can_admit()
    close_inbox = service.inbox.close
    admissions = []

    def close_after_late_admission():
        admissions.append(service.inbox.can_admit())
        close_inbox()

    monkeypatch.setattr(service.inbox, "close", close_after_late_admission)
    service.close()

    assert admissions == [False]


def test_state_codec_rejects_impossible_own_completion_window_without_waiting():
    from recipe.common.core.errors import DataInvariantError

    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="impossible",
        budget_bytes=1_000_000,
        dataset_ids=("dataset",),
        max_episode_rows=1,
    )
    try:
        assert service.inbox.dataset_admitted("dataset")
        with (
            pytest.raises(DataInvariantError, match="codec and Dataset completion"),
            service.state_workspace(999_990, 1_000_000, "dataset"),
        ):
            pytest.fail("impossible codec lease was admitted")
    finally:
        service.close()


def test_state_codec_returns_idle_dataset_notice_credit_without_serializing_work(tmp_path):
    a, b = _request(tmp_path, "a"), _request(tmp_path, "b")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="idle-notice",
        budget_bytes=65536,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    try:
        service._datasets = {
            a[0].dataset_id: _dataset_request(a),
            b[0].dataset_id: _dataset_request(b),
        }
        assert service.inbox.dataset_admitted(a[0].dataset_id)
        one = service.inbox.snapshot()["completion_control_bytes"]
        assert service.inbox.dataset_admitted(b[0].dataset_id)
        with service.state_workspace(65536 - one, 65536, a[0].dataset_id):
            assert service.inbox.snapshot()["completion_control_bytes"] == one
            assert b[0].dataset_id in service._datasets
        assert service.inbox.dataset_admitted(b[0].dataset_id)
    finally:
        service.close()


def test_state_codec_capacity_seals_partial_source_for_progress(monkeypatch):
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="partial-batch",
        budget_bytes=256 * 1024,
        dataset_ids=("dataset",),
        max_episode_rows=1,
    )
    service.inbox._estimate_workspace = lambda rows, size: 1
    sealed, retried = threading.Event(), threading.Event()
    generation = module._Generation("old", cast(Any, None))
    service._generations[generation.identity] = generation
    service._accepting = generation.identity
    original_seal = service.request_seal
    original_acquire = service.inbox.try_acquire_up_to
    attempts = 0

    def seal(reason, **kwargs):
        original_seal(reason, **kwargs)
        sealed.set()

    def acquire(*args, **kwargs):
        nonlocal attempts
        result = original_acquire(*args, **kwargs)
        attempts += 1
        if attempts >= 2:
            retried.set()
        return result

    monkeypatch.setattr(service, "request_seal", seal)
    monkeypatch.setattr(service.inbox, "try_acquire_up_to", acquire)

    def read():
        with service.state_workspace(200 * 1024, 256 * 1024, "dataset"):
            return True

    try:
        assert service.inbox.dataset_admitted("dataset")
        service.inbox.configure_source_batches((("batch", 2),))
        assert service.inbox.task_payload_admitted("task", 1, "dataset", 128)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(read)
            assert sealed.wait(1)
            assert generation.seal_reason == "state_codec_capacity"
            service.release_workspace(0)
            assert retried.wait(1)
            with service._condition:
                assert service._accepting is None
                assert not service._seal_requested
            service.inbox.discard_source("task", 1)
            service.release_workspace(0)
            assert future.result(timeout=1)
        following = module._Generation("next", cast(Any, None))
        service._generations[following.identity] = following
        service._accepting = following.identity
        assert service._poll_control(following) is module.WAIT
    finally:
        service.close()


class _Identity(Stage):
    def __init__(self):
        super().__init__(name="source", role=StageRole.SOURCE)

    def process(self, task):
        return task


class _LocalReference:
    def __init__(self, result):
        self.result = result

    def load(self, cancelled):
        return self.result

    def release(self, cancelled):
        pass


class _Transport:
    def __init__(self, **kwargs):
        self.owners = {}

    def close(self):
        pass


class _Executor:
    def __init__(self, root):
        self.root = root
        self.generations = 0
        self.defer_once = False
        self.deferred_cleanup = 0
        self.fail_after_receive = False
        self.contexts = []
        self.before_task = None

    def execute_dynamic_task_stream(self, pipeline, **kwargs):
        from recipe.executor.ray_data.dynamic_stream import (
            BackendTaskEnvelope,
            DeferredTaskPayload,
            DynamicDatasetSealed,
            GenerationSealed,
        )

        self.generations += 1
        source, receiver = kwargs["source"], kwargs["result_receiver"]
        deadline = time.monotonic() + 15
        sealed = []
        receiver.configure_source_batches(())
        source.set_waker(lambda: None)
        try:
            while time.monotonic() < deadline:
                receiver.poll()
                if not receiver.can_admit():
                    receiver.wait_for_progress()
                    continue
                item = source.poll()
                if isinstance(item, BackendTaskEnvelope):
                    task = item.item
                    assert receiver.task_payload_admitted(
                        task.task_id,
                        len(task.episode_uids),
                        item.context.dataset_id,
                        128,
                    )
                    kwargs["validate_context"](item.context)
                    self.contexts.append(item.context)
                    if self.before_task is not None:
                        self.before_task(source, item)
                    if self.defer_once:
                        self.defer_once = False
                        source.service.request_seal()
                        source.defer_unsubmitted(
                            DeferredTaskPayload(
                                task.task_id,
                                item.context,
                                len(task.episode_uids),
                                128,
                                lambda item=item: item,
                                lambda: setattr(self, "deferred_cleanup", 1),
                            )
                        )
                        return
                    result = task.payload
                    for stage in pipeline.stages:
                        view = next(
                            (
                                value
                                for value in item.context.stage_views
                                if value.stage_name == stage.name
                            ),
                            None,
                        )
                        selected = stage if view is None else view.bind(stage)
                        result = selected.process(result)
                    view = item.context.stage_views[0]
                    descriptor = ResultShardFiles(self.root, run_id="run").write(
                        (result,),
                        plan_fingerprint=view.plan_fingerprint,
                        source_fingerprint=view.source_fingerprint,
                    )
                    staged = StagedTaskResult(
                        item.context.dataset_id,
                        cast(Any, _LocalReference(result)),
                        result.task_id,
                        terminal_task_coverage(result),
                        1024,
                        64 * 1024,
                        descriptor,
                    )
                    envelope = BackendTaskEnvelope(staged, item.context)
                    receiver.prepare(envelope)
                    while not receiver.try_receive(envelope):
                        receiver.poll()
                        receiver.wait_for_progress()
                    if self.fail_after_receive:
                        self.fail_after_receive = False
                        raise RuntimeError("injected graph loss")
                elif isinstance(item, DynamicDatasetSealed):
                    sealed.append(receiver.complete_dataset(item.dataset_id))
                elif isinstance(item, GenerationSealed):
                    while any(not future.done() for future in sealed):
                        receiver.poll()
                        receiver.wait_for_progress()
                    return
                else:
                    receiver.wait_for_progress(0.001)
            raise AssertionError("dynamic execution did not make progress")
        finally:
            source.set_waker(None)


def _request(tmp_path: Path, name: str):
    uri = (tmp_path / name).as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/episodes.jsonl",
        expected_episode_count=2,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef(manifest.format_name, uri, str(i), i)) for i in range(2)
    )
    ref_tasks = tuple(EpisodeRefTask.from_refs((ref,)) for ref in refs)
    writer = GovernanceSidecarWriter()
    writer.prepare(
        (DatasetTaskPlan(manifest, ref_tasks),), run_id="run", governance_plan_fingerprint="a" * 64
    )
    binding = DatasetCheckpointBinding(
        manifest.dataset_id, "a" * 64, "b" * 64, str(tmp_path / "plan"), "c" * 64, 2, 2
    )
    view = GovernanceWriterView.from_writer(
        writer, uri, plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    tasks = tuple(
        SimpleNamespace(
            payload=EpisodeTask.from_episodes(
                (Episode(ref, metadata={"frame_count": 1, "fps": 1.0}),)
            ),
            task_id=EpisodeTask.from_episodes(
                (Episode(ref, metadata={"frame_count": 1, "fps": 1.0}),)
            ).task_id,
            episode_uids=(ref.episode_uid,),
        )
        for ref in refs
    )
    return manifest, writer, binding, view, tasks


def _dataset_request(data):
    return module._Dataset(
        data[2],
        data[3],
        iter(data[4]),
        lambda _: (),
        lambda: (),
        lambda task: task.task_id,
        lambda task: task.episode_uids,
    )


def test_source_preparation_wait_does_not_block_same_dataset_flush(tmp_path, monkeypatch):
    from concurrent.futures import Future

    data = _request(tmp_path, "same-owner")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=1,
    )
    monkeypatch.setattr(service, "_run", lambda: None)
    prepared = Future()
    owner_threads = []

    def tasks():
        owner_threads.append(threading.get_ident())
        yield prepared
        owner_threads.append(threading.get_ident())
        yield data[4][0]

    def flush():
        owner_threads.append(threading.get_ident())
        prepared.set_result(None)
        return ()

    steps = service.execute_task_stream_steps(
        Pipeline.from_stages((_Identity(), data[1]), name="pass2-test"),
        tasks=tasks(),
        failure_policy=None,
        run_id="run",
        terminal_event_consumer=lambda _: (),
        stream_completion_consumer=flush,
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
        binding=data[2],
        writer_view=data[3],
    )
    try:
        next(steps)
        request = service._datasets[data[0].dataset_id]
        with service._condition:
            service._prepare_source_head()
        next(steps)
        assert request.source_wait is prepared
        assert service._pending_source is None
        with service._condition:
            commit = service._call(request, "flush")
        next(steps)
        assert commit.response.result(timeout=1) == ()
        with service._condition:
            service._prepare_source_head()
        next(steps)
        assert request.next_call.response.result(timeout=1) is data[4][0]
        assert owner_threads == [threading.get_ident()] * 3
        request.done.set_result(module.ExecutionResult((), (), ()))
        with pytest.raises(StopIteration):
            next(steps)
    finally:
        steps.close()
        service.close()


def test_caller_close_aborts_before_removing_dataset_with_live_leases(tmp_path, monkeypatch):
    data = _request(tmp_path, "cancel-owner")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=1,
    )
    monkeypatch.setattr(service, "_run", lambda: None)
    steps = service.execute_task_stream_steps(
        Pipeline.from_stages((_Identity(), data[1]), name="pass2-test"),
        tasks=iter(data[4]),
        failure_policy=None,
        run_id="run",
        terminal_event_consumer=lambda _: (),
        stream_completion_consumer=lambda: (),
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
        binding=data[2],
        writer_view=data[3],
    )
    try:
        next(steps)
        request = service._datasets[data[0].dataset_id]
        generation = module._Generation("1", cast(Any, None))
        service._lease_task(request, data[4][0], generation)
        steps.close()
        assert isinstance(service._error, GeneratorExit)
        with pytest.raises(GeneratorExit):
            service._advance()
    finally:
        steps.close()
        service.close()


def test_source_waiting_on_service_progress_does_not_wake_itself(tmp_path, monkeypatch):
    data = _request(tmp_path, "progress-source")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=1,
    )
    monkeypatch.setattr(service, "_run", lambda: None)
    waits = []

    def tasks():
        for _ in range(3):
            waits.append(service.progress_future())
            yield waits[-1]
        yield data[4][0]

    steps = service.execute_task_stream_steps(
        Pipeline.from_stages((_Identity(), data[1]), name="progress-source"),
        tasks=tasks(),
        failure_policy=None,
        run_id="run",
        terminal_event_consumer=lambda _: (),
        stream_completion_consumer=lambda: (),
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
        binding=data[2],
        writer_view=data[3],
    )
    try:
        next(steps)
        request = service._datasets[data[0].dataset_id]
        with service._condition:
            service._prepare_source_head()
        next(steps)
        for index in range(3):
            assert len(waits) == index + 1
            assert request.source_wait is waits[-1]
            with service._condition:
                service._prepare_source_head()
                assert request.next_call is None
                assert not waits[-1].done()
                service._wake()
                service._prepare_source_head()
            next(steps)
        assert request.next_call.response.result(timeout=1) is data[4][0]
        request.done.set_result(module.ExecutionResult((), (), ()))
        with pytest.raises(StopIteration):
            next(steps)
    finally:
        steps.close()
        service.close()


@pytest.mark.parametrize(
    "gap,graphs,defer",
    [
        (0.0, 1, False),
        (0.08, 1, False),
        (0.0, 2, True),
    ],
)
def test_datasets_finish_independently_with_caller_owned_state_and_one_graph(
    tmp_path,
    monkeypatch,
    gap,
    graphs,
    defer,
):
    monkeypatch.setattr(module, "ResultTransport", _Transport)
    a = _request(tmp_path, "z-first")
    b = _request(tmp_path, "a-later")
    executor = _Executor(tmp_path / "results")
    executor.defer_once = defer
    service = Stage2ExecutionService(
        executor=cast(Any, executor),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    service.register_producer()
    service.register_producer()
    service.seal_producers()
    results = []

    def run_request(data):
        manifest, writer, binding, view, tasks = data
        owner = threading.get_ident()
        buffered = []

        def iterate():
            for task in tasks:
                assert threading.get_ident() == owner
                yield task

        def consume(result):
            assert threading.get_ident() == owner
            assert result.dataset_uri == manifest.dataset_uri
            buffered.append(result.task_id)
            results.append(result)
            return ()

        def flush():
            assert threading.get_ident() == owner
            committed = tuple(buffered)
            buffered.clear()
            return committed

        try:
            return service.execute_task_stream(
                Pipeline.from_stages((_Identity(), writer), name="test"),
                tasks=iterate(),
                failure_policy=None,
                run_id="run",
                terminal_event_consumer=consume,
                stream_completion_consumer=flush,
                task_identity=lambda task: task.task_id,
                task_uids=lambda task: task.episode_uids,
                binding=binding,
                writer_view=view,
            )
        finally:
            service.producer_done()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(run_request, a)
            first_result = first.result(timeout=10)
            assert first_result.output_count == 2
            assert first_result.outputs == ()
            assert len(results) == 2
            assert service.metrics["generations"] == (2 if defer else 1)
            time.sleep(gap)
            second = pool.submit(run_request, b)
            second_result = second.result(timeout=10)
            assert second_result.output_count == 2
            assert second_result.outputs == ()
        assert len(results) == 4
        assert service.metrics["generations"] == graphs
        assert not service._datasets
        assert service.metrics["durable_tasks"] == 4
        assert service.inbox.snapshot()["inflight_tasks"] == 0
        assert executor.deferred_cleanup == int(defer)
        assert service.inbox.snapshot()["peak_total_reserved_bytes"] <= service.inbox.budget_bytes
        assert set(a[1]._identities) == {a[0].dataset_uri}
    finally:
        service.close()


def test_worker_view_excludes_driver_source_and_other_datasets(tmp_path):
    manifest, writer, _, view, _ = _request(tmp_path, "dataset")
    writer._sealed_source = cast(Any, object())
    bound = cast(GovernanceSidecarWriter, view.bind(writer))
    assert bound is not writer
    assert bound._sealed_source is None
    assert bound._refs == {}
    assert tuple(bound._manifests) == (manifest.dataset_uri,)
    assert bound.get_prepared_identity(manifest.dataset_uri) == writer.get_prepared_identity(
        manifest.dataset_uri,
    )
    assert writer._sealed_source is not None


def test_source_error_before_first_task_is_returned_to_original_caller(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ResultTransport", _Transport)
    manifest, writer, binding, view, _ = _request(tmp_path, "dataset")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )

    def broken():
        raise ValueError("source snapshot changed")
        yield

    try:
        with pytest.raises(ValueError, match="snapshot changed"):
            service.execute_task_stream(
                Pipeline.from_stages((_Identity(), writer), name="test"),
                tasks=broken(),
                failure_policy=None,
                run_id="run",
                terminal_event_consumer=lambda _: (),
                stream_completion_consumer=lambda: (),
                task_identity=lambda task: task.task_id,
                task_uids=lambda task: task.episode_uids,
                binding=binding,
                writer_view=view,
            )
        assert service.metrics["admitted_tasks"] == 0
        assert not service._leases
    finally:
        service.close()


def test_finalization_ingestion_window_is_explicit_and_keeps_default_unchanged(tmp_path):
    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
    from recipe.govern.governance import GovernancePublisher
    from recipe.govern.stages.writers.governance import GovernanceFinalizationSession

    _, writer, _, _, tasks = _request(tmp_path, "publish")
    publisher = GovernancePublisher(
        StoreSet({"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)}),
        scratch_root=tmp_path / "scratch",
        row_batch_size=2,
        file_work_concurrency=1,
    )
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, ingestion_batch_row_limit=1
    )
    try:
        assert session.batch_row_limit == 1
        session.append_many(writer.process(task.payload) for task in tasks)
        assert session.batch_transaction_count == 2
        assert session.finish().total_episodes == 2
    finally:
        session.close()


def test_graph_failure_commits_received_tasks_before_reopening_source(tmp_path, monkeypatch):
    from recipe.common.core.errors import ContractError

    monkeypatch.setattr(module, "ResultTransport", _Transport)
    manifest, writer, binding, view, tasks = _request(tmp_path, "retry")
    executor = _Executor(tmp_path / "results")
    executor.fail_after_receive = True
    service = Stage2ExecutionService(
        executor=cast(Any, executor),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    buffered, committed = [], []

    def consume(result):
        buffered.append(result.task_id)
        return ()

    def flush():
        acknowledged = tuple(buffered)
        committed.extend(acknowledged)
        buffered.clear()
        return acknowledged

    def execute(pending):
        return service.execute_task_stream(
            Pipeline.from_stages((_Identity(), writer), name="test"),
            tasks=iter(pending),
            failure_policy=None,
            run_id="run",
            terminal_event_consumer=consume,
            stream_completion_consumer=flush,
            task_identity=lambda task: task.task_id,
            task_uids=lambda task: task.episode_uids,
            binding=binding,
            writer_view=view,
        )

    try:
        with pytest.raises(RuntimeError, match="graph loss"):
            execute(tasks)
        assert committed == [tasks[0].task_id]
        with pytest.raises(ContractError):
            service.validate_context(executor.contexts[0])
        result = execute(tasks[1:])
        assert result.output_count == 2
        assert result.outputs == ()
        assert committed == [task.task_id for task in tasks]
        assert service.metrics["generations"] == 2
        assert service.inbox.snapshot()["inflight_tasks"] == 0
    finally:
        service.close()


def test_credited_deferred_lookahead_can_reuse_full_source_window(tmp_path, monkeypatch):
    manifest, _, binding, view, tasks = _request(tmp_path, "budget")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    from recipe.executor.ray_data.dynamic_stream import BackendTaskContext, DeferredTaskPayload

    context = BackendTaskContext(manifest.dataset_id, binding.digest, "1", "1", (view,))
    receiver = module._Receiver(service)
    task_id = tasks[0].task_id
    service._datasets[manifest.dataset_id] = _dataset_request(
        (manifest, None, binding, view, tasks)
    )
    assert receiver.task_payload_admitted(task_id, 1, manifest.dataset_id, 128)
    service._deferred_input = DeferredTaskPayload(
        task_id, context, 1, 128, lambda: None, lambda: None
    )
    monkeypatch.setattr(service.inbox, "can_admit", lambda: False)
    try:
        assert receiver.can_admit()
        assert receiver.task_payload_admitted(task_id, 1, manifest.dataset_id, 128)
        assert service.inbox.snapshot()["inflight_tasks"] == 1
        service._credited_sources.clear()
        assert not receiver.can_admit()
    finally:
        service.close()


@pytest.mark.parametrize("resident", [False, True])
def test_resource_residency_not_elapsed_time_controls_safe_seal(tmp_path, resident):
    from recipe.executor.ray_data.dynamic_stream import (
        GENERATION_SEALED,
        WAIT,
        SourceAdmissionWindow,
    )

    manifest, _, binding, view, tasks = _request(tmp_path, "residency")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    generation = module._Generation("1", service.executor)
    service._generations["1"] = generation
    service._accepting = "1"
    receiver = module._Receiver(service, generation)
    receiver.configure_admission_window(
        SourceAdmissionWindow(
            revision=1,
            task_credits=1,
            byte_credits=1024 * 1024,
            active_tasks=0,
            pending_tasks=0,
            resident_actors=int(resident),
        )
    )
    request = module._Dataset(
        binding,
        view,
        iter(()),
        lambda _: (),
        lambda: (),
        lambda task: task.task_id,
        lambda task: task.episode_uids,
    )
    request.source_sealed = True
    service._datasets[binding.dataset_id] = request
    generation.datasets.add(binding.dataset_id)
    generation.requests[binding.dataset_id] = request
    generation.sealed_datasets.add(binding.dataset_id)
    envelope = service._lease_task(request, tasks[0], generation)
    try:
        assert service._poll_control(generation) is WAIT
        # Terminal receipt returns execution credit; durable publication may still wait.
        service._received.add(tasks[0].task_id)
        assert service._poll_control(generation) is (GENERATION_SEALED if resident else WAIT)
        assert not request.done.done()
        if resident:
            assert generation.seal_reason == "actor_idle"
    finally:
        service._leases.pop(tasks[0].task_id)
        service._context_leases.pop(envelope.context.lease_id)
        service._datasets.clear()
        service._generations.clear()
        service.close()


def test_unchanged_receiver_poll_does_not_wake_its_own_backend(tmp_path):
    manifest, *_ = _request(tmp_path, "idle-poll")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    wakeups = []
    generation = module._Generation("1", cast(Any, _Executor(tmp_path / "results")))
    generation.waker = lambda: wakeups.append(True)
    service._generations["1"] = generation
    receiver = module._Receiver(service, generation)
    try:
        from recipe.executor.ray_data.dynamic_stream import SourceAdmissionWindow

        receiver.configure_admission_window(SourceAdmissionWindow(1, 4, 0))
        wakeups.clear()
        for revision in range(2, 102):
            receiver.poll()
            service._advance()
            receiver.configure_admission_window(SourceAdmissionWindow(revision, 4, 0))
        assert wakeups == []
    finally:
        service._generations.clear()
        service.close()


def _execute_request(service, data, committed, pending=None):
    _, writer, binding, view, tasks = data
    owner = threading.get_ident()
    buffered = []

    def consume(result):
        assert threading.get_ident() == owner
        buffered.append(result.task_id)
        return ()

    def flush():
        acknowledged = tuple(buffered)
        committed.extend(acknowledged)
        buffered.clear()
        return acknowledged

    return service.execute_task_stream(
        Pipeline.from_stages((_Identity(), writer), name="test"),
        tasks=iter(tasks if pending is None else pending),
        failure_policy=None,
        run_id="run",
        terminal_event_consumer=consume,
        stream_completion_consumer=flush,
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
        binding=binding,
        writer_view=view,
    )


@pytest.mark.parametrize("graph", ["not_started", "accepting", "sealed"])
def test_ready_dataset_commits_while_another_cursor_waits_for_preparation(
    tmp_path, monkeypatch, graph
):
    monkeypatch.setattr(module, "ResultTransport", _Transport)
    a, b = _request(tmp_path, "preparing"), _request(tmp_path, "ready")
    executor = _Executor(tmp_path / "results")
    service = Stage2ExecutionService(
        executor=cast(Any, executor),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    service.register_producer()
    service.seal_producers()
    waiting, prepared = threading.Event(), Future()
    committed_a, committed_b = [], []

    def slow_source():
        tasks = iter(a[4])
        if graph != "not_started":
            yield next(tasks)
        if graph == "sealed":
            service.request_seal("helper")
        waiting.set()
        yield prepared
        yield from tasks

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            slow = pool.submit(_execute_request, service, a, committed_a, slow_source())
            try:
                assert waiting.wait(3)
                fast = pool.submit(_execute_request, service, b, committed_b)
                assert fast.result(timeout=3).output_count == 2
                assert sorted(committed_b) == sorted(task.task_id for task in b[4])
                assert not slow.done()
            except BaseException as error:
                service.abort(error)
                raise
            finally:
                prepared.set_result(None)
            assert slow.result(timeout=3).output_count == 2
        assert sorted(committed_a) == sorted(task.task_id for task in a[4])
        assert service.metrics["durable_tasks"] == 4
        assert service.inbox.snapshot()["peak_total_reserved_bytes"] <= service.inbox.budget_bytes
    finally:
        service.producer_done()
        service.close()


def test_source_task_returned_after_generation_seal_runs_in_successor(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ResultTransport", _Transport)
    data = _request(tmp_path, "sealing")
    executor = _Executor(tmp_path / "results")
    service = Stage2ExecutionService(
        executor=cast(Any, executor),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=1,
    )
    records = []

    def source():
        yield data[4][0]
        service.request_seal("helper")
        yield data[4][1]

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(_execute_request, service, data, records, source())
            try:
                assert result.result(timeout=3).output_count == 2
            except BaseException as error:
                service.abort(error)
                raise
        assert sorted(records) == sorted(task.task_id for task in data[4])
        assert len({context.generation for context in executor.contexts}) == 2
    finally:
        service.close()


@pytest.mark.parametrize("resume_waiter", [False, True])
def test_pending_preparation_respects_shared_credit_and_can_resume_at_capacity(
    tmp_path, resume_waiter
):
    import json

    a, b = _request(tmp_path, "preparing"), _request(tmp_path, "ready")
    path = tmp_path / "service.json"
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=64 * 1024,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
        diagnostic_path=path,
    )
    wait = Future()
    for data in (a, b):
        service._datasets[data[0].dataset_id] = _dataset_request(data)
        assert service.inbox.dataset_admitted(data[0].dataset_id)
    first, second = service._datasets.values()
    first.source_wait = wait
    held = service.inbox.snapshot()["available_bytes"]
    assert service.inbox.try_acquire(held)
    try:
        with service._condition:
            service._prepare_source_head()
            assert service._pending_source is None
            assert service.inbox.snapshot()["control_capacity_waiting"] == ["source_preparation"]
            service._write_diagnostics()
            assert json.loads(path.read_bytes())["datasets_waiting_for_preparation"] == 1
            if resume_waiter:
                wait.set_result(None)
            else:
                service.release_workspace(held)
                held = 0
            service._prepare_source_head()
            selected, _, _ = service._pending_source
            assert selected is (first if resume_waiter else second)
    finally:
        if held:
            service.release_workspace(held)
        service.close()


def test_preparation_cannot_exceed_budget_when_next_notice_is_larger():
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=12500,
        dataset_ids=("short", "x" * 1000),
        max_episode_rows=1,
    )
    try:
        assert not service.inbox.dataset_admitted("short", prepare_extra=True)
        assert service.inbox.snapshot()["total_reserved_bytes"] == 0
    finally:
        service.close()


def test_ready_parked_cursor_keeps_credit_while_waiting_to_reacquire_its_notice(tmp_path):
    a, b = _request(tmp_path, "ready"), _request(tmp_path, "holding-notice")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=65536,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    ready, busy = _dataset_request(a), _dataset_request(b)
    service._datasets = {a[0].dataset_id: ready, b[0].dataset_id: busy}
    busy.blocked = True
    busy.action = module._Call("flush")
    ready.source_wait = Future()
    ready.source_wait.set_result(None)
    try:
        assert service.inbox.dataset_admitted(b[0].dataset_id)
        assert service.inbox.dataset_admitted(a[0].dataset_id, prepare_extra=True)
        assert service.inbox.suspend_dataset_admission(a[0].dataset_id)
        state = service.inbox.snapshot()
        assert service.inbox.try_acquire(state["available_bytes"])
        with service._condition:
            service._prepare_source_head()
            assert service._pending_source is None
            assert (
                service.inbox.snapshot()["source_preparation_bytes"]
                == state["per_task_control_hint_bytes"]
            )
            service.release_workspace(state["available_bytes"])
            service._prepare_source_head()
            assert service._pending_source[0] is ready
            assert (
                service.inbox.snapshot()["source_preparation_bytes"]
                == state["per_task_control_hint_bytes"]
            )
            service.abort(RuntimeError("stop"))
            assert service.inbox.snapshot()["source_preparation_bytes"] == 0
    finally:
        service.close()


@pytest.mark.parametrize("peer", ["checkpoint", "state"])
def test_checkpoint_replay_progresses_with_a_second_parked_source(tmp_path, monkeypatch, peer):
    a, b = _request(tmp_path, "a"), _request(tmp_path, "b")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=65536,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    service.register_producer()
    service.seal_producers()
    workspace = 55680
    consumed = []
    started = threading.Event()

    def recover(data):
        started.set()
        with (yield from service.replay_workspace_steps(data[0].dataset_id, workspace)):
            consumed.append(data[0].dataset_id)

    def publish(store):
        with service.state_workspace(workspace, workspace, b[0].dataset_id):
            consumed.append(b[0].dataset_id)
        return SimpleNamespace(task_id="prepared")

    def state_source():
        ready = service.publish_task_state(None)
        yield ready
        assert ready.result().task_id == "prepared"

    monkeypatch.setattr(service._state_transport, "publish", publish)
    try:
        with (
            ThreadPoolExecutor(max_workers=1) as publisher,
            ThreadPoolExecutor(max_workers=2) as callers,
        ):
            service.bind_state_preparation_executor(publisher)
            assert service.inbox.try_acquire(10000)
            try:
                first = callers.submit(_execute_request, service, a, [], recover(a))
                assert started.wait(3)
                second = callers.submit(
                    _execute_request,
                    service,
                    b,
                    [],
                    recover(b) if peer == "checkpoint" else state_source(),
                )
                with service._condition:
                    assert service._condition.wait_for(
                        lambda: (
                            len(service._datasets) == 2
                            and all(
                                request.source_wait is not None
                                for request in service._datasets.values()
                            )
                        ),
                        timeout=3,
                    )
                    assert not consumed
                    assert service.inbox.snapshot()["source_preparation_bytes"] == 4096
                service.release_workspace(10000)
                assert (
                    first.result(timeout=3).output_count
                    == second.result(timeout=3).output_count
                    == 0
                )
            except BaseException as error:
                service.abort(error)
                raise
        assert sorted(consumed) == sorted([a[0].dataset_id, b[0].dataset_id])
        snapshot = service.inbox.snapshot()
        assert (
            snapshot["source_preparation_bytes"] == snapshot["source_preparation_codec_bytes"] == 0
        )
        assert snapshot["reserved_bytes"] == 0
        assert snapshot["peak_total_reserved_bytes"] <= 65536
    finally:
        service.producer_done()
        service.close()


def test_parallel_state_reads_hold_preparation_credit_and_share_one_large_codec(
    tmp_path, monkeypatch
):
    import ray
    from tests.unit.govern.pipeline.multipass.test_task_state import _state

    from recipe.govern.pipeline.multipass import state_transport
    from recipe.govern.pipeline.multipass.models import canonical_json_bytes
    from recipe.govern.pipeline.multipass.task_state import TaskStateStore

    data = [_request(tmp_path, name) for name in ("first", "second", "third")]
    budget = 65536
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=budget,
        dataset_ids=tuple(item[0].dataset_id for item in data),
        max_episode_rows=1,
    )
    service.register_producer()
    service.seal_producers()
    entered = [threading.Event() for _ in data]
    release = threading.Event()
    uses = []
    original = service.inbox.try_preparation_codec

    def acquire(*args):
        amount, credits = original(*args)
        if credits:
            uses.append((amount, credits.copy()))
        return amount, credits

    monkeypatch.setattr(service.inbox, "try_preparation_codec", acquire)
    monkeypatch.setattr(ray, "put", lambda payload: object())
    monkeypatch.setattr(state_transport, "release_object_references", lambda refs: None)

    def source(index):
        dataset_id = data[index][0].dataset_id
        identity = f"task-{index}"
        store = TaskStateStore(
            tmp_path / identity,
            run_id="run",
            segment="pass1",
            plan_digest="plan",
            dataset_id=dataset_id,
        )
        state = _state(0)
        state["metadata_patch"]["set"]["value"] = ""
        # Each row fits with its own completion notice but not with two extra
        # 4 KiB source controls. This is the actual Parquet codec floor.
        state["metadata_patch"]["set"]["value"] = "x" * (6000 - len(canonical_json_bytes(state)))
        store.write(identity, task_digest="digest", states=[state])
        store.storage.bind_workspace(service.state_workspace)
        read = store.iter_column_batches

        def slow_read(*args, **kwargs):
            entered[index].set()
            assert release.wait(5)
            yield from read(*args, **kwargs)

        monkeypatch.setattr(store, "iter_column_batches", slow_read)
        ready = service.publish_task_state(
            store, task_id=identity, source_task_id=identity, task_digest="digest", positions=(0,)
        )
        yield ready
        assert ready.result().task_id == identity

    try:
        with (
            ThreadPoolExecutor(max_workers=3) as publishers,
            ThreadPoolExecutor(max_workers=3) as callers,
        ):
            service.bind_state_preparation_executor(publishers)
            results = []
            try:
                for index, item in enumerate(data):
                    results.append(
                        callers.submit(_execute_request, service, item, [], source(index))
                    )
                    assert entered[index].wait(3)
                snapshot = service.inbox.snapshot()
                assert (
                    snapshot["source_preparation_bytes"]
                    == 2 * snapshot["per_task_control_hint_bytes"]
                )
                assert not service.inbox.try_acquire(budget - snapshot["completion_control_bytes"])
                assert service.inbox.try_acquire(snapshot["available_bytes"])
                service.release_workspace(snapshot["available_bytes"])
                release.set()
                assert [result.result(timeout=4).output_count for result in results] == [0, 0, 0]
            except BaseException as error:
                service.abort(error)
                raise
            finally:
                release.set()
        assert uses
        snapshot = service.inbox.snapshot()
        assert (
            snapshot["source_preparation_bytes"] == snapshot["source_preparation_codec_bytes"] == 0
        )
        assert snapshot["peak_total_reserved_bytes"] <= budget
    finally:
        service.producer_done()
        service.close()


@pytest.mark.parametrize("abort", [False, True])
def test_parked_state_publication_is_reused_on_retry_and_released_on_abort(
    tmp_path, monkeypatch, abort
):
    import ray
    from tests.unit.govern.pipeline.multipass.test_task_state import _state

    from recipe.govern.pipeline.multipass import state_transport
    from recipe.govern.pipeline.multipass.task_state import TaskStateStore

    data = _request(tmp_path, "preparing")
    service = Stage2ExecutionService(
        executor=cast(Any, None),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=1,
    )
    store = TaskStateStore(tmp_path / "states", run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=[_state(0)])
    created, released = [], []
    entered, release = threading.Event(), threading.Event()

    def put(payload):
        entered.set()
        assert release.wait(3)
        created.append(payload)
        return "state-object"

    monkeypatch.setattr(ray, "put", put)
    monkeypatch.setattr(state_transport, "release_object_references", released.extend)
    identity = dict(task_id="target", source_task_id="source", task_digest="digest", positions=(0,))
    request = _dataset_request(data)
    service._datasets[data[0].dataset_id] = request
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            service.bind_state_preparation_executor(pool)
            waiting = service.publish_task_state(store, **identity)
            try:
                assert entered.wait(2)
                request.source_wait = waiting
                request.blocked = True
                request.retry_error = RuntimeError("graph failed")
                service._resolve_retries()
                assert not request.done.done()
                if abort:
                    service.abort(RuntimeError("stop"))
                    service.close()
            finally:
                release.set()
            if abort:
                with pytest.raises(RuntimeError, match="stop"):
                    waiting.result(timeout=2)
                assert released == ["state-object"]
            else:
                reference = waiting.result(timeout=2)
                service._resolve_retries()
                with pytest.raises(RuntimeError, match="graph failed"):
                    request.done.result()
                assert service.publish_task_state(store, **identity).result(timeout=2) is reference
            assert len(created) == 1
    finally:
        service.close()
    assert released == ["state-object"]


def test_next_generation_finishes_another_dataset_while_old_tail_is_running(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ResultTransport", _Transport)
    a, b = _request(tmp_path, "old-tail"), _request(tmp_path, "new-dataset")
    entered, release = threading.Event(), threading.Event()
    executor = _Executor(tmp_path / "results")

    def before(source, envelope):
        if envelope.item.task_id == a[4][0].task_id:
            source.request_seal("helper")
            entered.set()
            assert release.wait(10)

    executor.before_task = before
    service = Stage2ExecutionService(
        executor=cast(Any, executor),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    service.register_producer()
    service.register_producer()
    service.seal_producers()
    committed = []
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(_execute_request, service, a, committed)
            assert entered.wait(3)
            second = pool.submit(_execute_request, service, b, committed)
            try:
                second.result(timeout=5)
                service.producer_done()
                assert not first.done()
                assert service.metrics["peak_active_generations"] >= 2
                assert set(committed) >= {task.task_id for task in b[4]}
            finally:
                release.set()
            first.result(timeout=5)
            service.producer_done()
        assert len(committed) == len(set(committed)) == 4
    finally:
        release.set()
        service.close()


def test_failed_generation_waits_for_healthy_same_dataset_lease_before_retry(tmp_path, monkeypatch):
    from recipe.common.core.errors import WorkerExecutionError

    monkeypatch.setattr(module, "ResultTransport", _Transport)
    data = _request(tmp_path, "split-dataset")
    old_started, healthy_started = threading.Event(), threading.Event()
    fail_old, finish_healthy = threading.Event(), threading.Event()
    executor = _Executor(tmp_path / "results")
    attempts = set()

    def before(source, envelope):
        task_id = envelope.item.task_id
        if task_id in attempts:
            return
        attempts.add(task_id)
        if task_id == data[4][0].task_id:
            source.request_seal("helper")
            old_started.set()
            assert fail_old.wait(10)
            raise WorkerExecutionError("old generation lost")
        healthy_started.set()
        assert finish_healthy.wait(10)

    executor.before_task = before
    service = Stage2ExecutionService(
        executor=cast(Any, executor),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=1,
    )
    service.register_producer()
    service.seal_producers()
    committed = []
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(_execute_request, service, data, committed)
            assert old_started.wait(3)
            assert healthy_started.wait(3)
            fail_old.set()
            time.sleep(0.05)
            assert not first.done()
            assert data[4][1].task_id not in committed
            finish_healthy.set()
            with pytest.raises(WorkerExecutionError, match="old generation"):
                first.result(timeout=5)
            assert committed == [data[4][1].task_id]
            retry = pool.submit(_execute_request, service, data, committed, data[4][:1])
            retry.result(timeout=5)
            service.producer_done()
        assert len(committed) == len(set(committed)) == 2
        assert service.metrics["failed_generations"] == 1
    finally:
        fail_old.set()
        finish_healthy.set()
        service.close()


def test_retry_does_not_wait_for_healthy_graph_to_pull_unsubmitted_cursor(tmp_path):
    from recipe.common.core.errors import WorkerExecutionError

    manifest, _, binding, view, _ = _request(tmp_path, "pending-retry")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    request = module._Dataset(
        binding,
        view,
        iter(()),
        lambda _: (),
        lambda: (),
        lambda task: task.task_id,
        lambda task: task.episode_uids,
    )
    request.blocked = True
    request.retry_error = WorkerExecutionError("another generation failed")
    call = module._Call("next")
    call.response.set_result(object())
    request.next_call = call
    service._datasets[manifest.dataset_id] = request
    service._pending_source = request, call, "healthy"
    try:
        service._resolve_retries()
        assert service._pending_source is None
        assert request.next_call is None
        with pytest.raises(WorkerExecutionError):
            request.done.result()
    finally:
        service._datasets.clear()
        service.close()


@pytest.mark.parametrize("missing", [False, True])
def test_checkpoint_only_source_needs_no_gpu_but_missing_task_checks_frontier(
    tmp_path,
    monkeypatch,
    missing,
):
    import ray

    from recipe.common.core.errors import ConfigurationError
    from recipe.executor.ray_data.run_resources import RunResourceScope

    data = _request(tmp_path, "gpu-recovery")
    manifest, writer, binding, view, tasks = data
    calls = []

    class NoGpu(_Executor):
        def preflight_run_resources(self, pipelines):
            calls.append("gpu-frontier")
            raise ConfigurationError("GPU is unavailable")

    remote = SimpleNamespace(remote=lambda *args, **kwargs: None)
    broker = SimpleNamespace(set_phase_pressure=remote, close_scope=remote)
    monkeypatch.setattr(ray, "get", lambda value: value)
    service = Stage2ExecutionService(
        executor=cast(Any, NoGpu(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
        resource_scope=RunResourceScope(broker, "stage2", "0"),
        source_scratch_root=tmp_path / "local-driver-work",
    )

    def restored_source():
        with service.replay_slot(binding.dataset_id, 65536, 2):
            pass
        if missing:
            yield tasks[0]

    try:
        if missing:
            with pytest.raises(ConfigurationError, match="GPU is unavailable"):
                service.execute_task_stream(
                    Pipeline.from_stages((_Identity(), writer), name="test"),
                    tasks=restored_source(),
                    failure_policy=None,
                    run_id="run",
                    terminal_event_consumer=lambda _: (),
                    stream_completion_consumer=lambda: (),
                    task_identity=lambda task: task.task_id,
                    task_uids=lambda task: task.episode_uids,
                    binding=binding,
                    writer_view=view,
                )
            assert calls == ["gpu-frontier"]
        else:
            result = service.execute_task_stream(
                Pipeline.from_stages((_Identity(), writer), name="test"),
                tasks=restored_source(),
                failure_policy=None,
                run_id="run",
                terminal_event_consumer=lambda _: (),
                stream_completion_consumer=lambda: (),
                task_identity=lambda task: task.task_id,
                task_uids=lambda task: task.episode_uids,
                binding=binding,
                writer_view=view,
            )
            assert result.output_count == 0
            assert calls == []
            assert service.metrics["generations"] == 0
            assert service._transport is None
    finally:
        service.close()
    assert not list((tmp_path / "local-driver-work").glob("stage2-source-*"))
    assert service.inbox.snapshot()["inflight_tasks"] == 0


@pytest.mark.parametrize("slot_kind", ["replay", "finalization"])
def test_abort_unblocks_saturated_budget_waiters(tmp_path, monkeypatch, slot_kind):
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=("dataset",),
        max_episode_rows=1,
    )
    budget = service.inbox.budget_bytes
    assert service.inbox.try_acquire(budget)
    waiting = threading.Event()
    original_wake = service._wake

    def observed_wake():
        if service._budget_waiters:
            waiting.set()
        original_wake()

    monkeypatch.setattr(service, "_wake", observed_wake)
    error = RuntimeError("Stage1 cancelled")

    def wait_for_slot():
        if slot_kind == "replay":
            with service.replay_slot("dataset", 65536, 1):
                pytest.fail("a saturated budget slot was acquired")
        else:
            run_steps(service.publication_workspace_steps("dataset"))
            pytest.fail("a saturated publication workspace was acquired")

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(wait_for_slot)
            try:
                assert waiting.wait(2)
                service.abort(error)
                with pytest.raises(RuntimeError, match="Stage1 cancelled"):
                    future.result(timeout=2)
            finally:
                # A failed assertion must not leave the test's worker blocked.
                service.abort(error)
        assert service._budget_waiters == 0
        assert service.inbox.snapshot()["reserved_bytes"] == budget
    finally:
        service.inbox.release(budget)
        service.close()


@pytest.mark.parametrize("task_rows", [100, 4096])
def test_publications_share_budget_without_serial_dataset_lock(tmp_path, task_rows):
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=512 * 1024 * 1024,
        dataset_ids=("dataset", "other"),
        max_episode_rows=task_rows,
    )
    workspace = task_rows * 65536
    service._finalization_workspace["dataset"] = workspace, 65536
    service._finalization_workspace["other"] = workspace // 2, 32768
    try:
        first = run_steps(service.publication_workspace_steps("dataset"))
        second = run_steps(service.publication_workspace_steps("other"))
        assert first == workspace and second == workspace // 2
        assert service.inbox.snapshot()["reserved_bytes"] == first + second
        service.release_workspace(first)
        service.release_workspace(second)
        assert service.inbox.snapshot()["reserved_bytes"] == 0
        service.finish_publication("dataset")
        service.finish_publication("other")
        assert not service._finalization_workspace
    finally:
        service.close()


def test_ready_datasets_share_native_source_before_any_previous_task_is_terminal(tmp_path):
    from recipe.executor.ray_data.dynamic_stream import SourceAdmissionWindow

    a, b = _request(tmp_path, "large-a"), _request(tmp_path, "small-b")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(a[0].dataset_id, b[0].dataset_id),
        max_episode_rows=1,
    )
    generation = module._Generation("1", service.executor)
    generation.admission = SourceAdmissionWindow(1, 1, 1)
    service._accepting = "1"
    for data in (a, b):
        service._datasets[data[0].dataset_id] = _dataset_request(data)
    receiver = module._Receiver(service, generation)
    selected = []
    try:
        for _ in range(4):
            assert receiver.can_admit()
            assert service._poll_input(generation) is module.WAIT
            request, call, _ = service._pending_source
            request.calls.remove(call)
            task = next(request.tasks)
            call.response.set_result(task)
            envelope = service._poll_input(generation)
            assert receiver.task_payload_admitted(task.task_id, 1, request.binding.dataset_id, 128)
            selected.append(envelope.context.dataset_id)
        assert selected == [a[0].dataset_id, b[0].dataset_id] * 2
        assert len(service._leases) == 4 > generation.admission.task_credits
        assert not service._received
        assert service.inbox.snapshot()["source_control_bytes"] > 0
        # Physical/byte backpressure still gates the source, independent of Dataset rotation.
        state = service.inbox.snapshot()
        held = state["available_bytes"] + state["progress_workspace_bytes"]
        assert service.inbox.try_acquire(held)
        assert not receiver.can_admit()
        service.inbox.release(held)
        assert receiver.can_admit()
    finally:
        service._datasets.clear()
        service._leases.clear()
        service.close()


def test_blocked_or_unadmitted_dataset_does_not_block_another_ready_source(tmp_path, monkeypatch):
    data = [_request(tmp_path, name) for name in ("blocked", "unadmitted", "ready")]
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=tuple(item[0].dataset_id for item in data),
        max_episode_rows=1,
    )
    generation = module._Generation("1", service.executor)
    service._accepting = "1"
    for item in data:
        service._datasets[item[0].dataset_id] = _dataset_request(item)
    service._datasets[data[0][0].dataset_id].blocked = True
    original = service.inbox.dataset_admitted
    monkeypatch.setattr(
        service.inbox,
        "dataset_admitted",
        lambda dataset_id, **kwargs: (
            dataset_id != data[1][0].dataset_id and original(dataset_id, **kwargs)
        ),
    )
    try:
        service._poll_input(generation)
        assert service._pending_source[0].binding.dataset_id == data[2][0].dataset_id
    finally:
        service._datasets.clear()
        service.close()


def test_service_owner_waits_for_real_progress_without_timer(tmp_path, monkeypatch):
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    waiting = threading.Event()
    observed = []
    original_wait = service._owner_wake.wait

    def wait(timeout=None):
        observed.append(timeout)
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(service._owner_wake, "wait", wait)
    service.register_producer()
    thread = threading.Thread(target=service._run, daemon=True)
    thread.start()
    try:
        assert waiting.wait(2)
        assert observed == [None]
        service.producer_done()
        service.seal_producers()
        thread.join(2)
        assert not thread.is_alive()
        assert all(timeout is None for timeout in observed)
    finally:
        service.abort(RuntimeError("test cleanup"))
        thread.join(2)
        service.close()


def test_candidate_resource_watch_is_single_and_does_not_notify_itself(tmp_path, monkeypatch):
    from concurrent.futures import Future

    import ray

    from recipe.executor.ray_data.run_resources import RunResourceScope

    future = Future()
    calls = []
    broker = SimpleNamespace(
        progress=SimpleNamespace(remote=lambda scope: {"revision": 3, "closed": False}),
        wait_progress=SimpleNamespace(
            remote=lambda scope, revision: (
                calls.append((scope, revision)) or SimpleNamespace(future=lambda: future)
            )
        ),
    )
    monkeypatch.setattr(ray, "get", lambda value: value)
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    candidate = module._Generation("1", service.executor, RunResourceScope(broker, "stage2", "1"))
    wakeups = []
    candidate.waker = lambda: wakeups.append(True)
    service._generations["1"] = candidate
    try:
        with service._condition:
            service._watch_candidate_resources(candidate)
            service._watch_candidate_resources(candidate)
            previous = service._revision
        assert len(calls) == 1
        with service._condition:
            completing = threading.Thread(
                target=lambda: future.set_result({"revision": 4, "closed": False}), daemon=True
            )
            completing.start()
            completing.join(2)
            assert not completing.is_alive(), "Ray callback blocked on the service Condition"
            assert service._owner_wake.is_set()
            assert service._revision == previous
            assert service._resource_watch is future
            service._consume_resource_progress()
        assert service._revision == previous + 1
        assert wakeups == []
        assert service._resource_watch is None
    finally:
        service._generations.clear()
        service.close()


@pytest.mark.parametrize("operation", ["source", "payload", "result"])
def test_new_budget_pressure_wakes_owner_once_without_repeated_false_poll(tmp_path, operation):
    from recipe.executor.ray_data.dynamic_stream import BackendTaskEnvelope

    manifest, _, binding, view, tasks = _request(tmp_path, "pressure")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    request = module._Dataset(
        binding,
        view,
        iter(()),
        lambda _: (),
        lambda: (),
        lambda task: task.task_id,
        lambda task: task.episode_uids,
    )
    generation = module._Generation("1", service.executor)
    wakeups = []
    generation.waker = lambda: wakeups.append(True)
    service._generations["1"] = generation
    service._datasets[binding.dataset_id] = request
    envelope = service._lease_task(request, tasks[0], generation)
    receiver = module._Receiver(service, generation)
    budget = service.inbox.budget_bytes
    assert service.inbox.try_acquire(budget)
    if operation == "source":
        probe = receiver.can_admit
    elif operation == "payload":

        def probe():
            return receiver.task_payload_admitted(tasks[0].task_id, 1, manifest.dataset_id, 128)
    else:
        item = BackendTaskEnvelope(SimpleNamespace(task_id=tasks[0].task_id), envelope.context)

        def probe():
            return receiver.try_receive(item)

    try:
        assert not probe()
        assert wakeups == [True]
        for _ in range(100):
            assert not probe()
        assert wakeups == [True]
    finally:
        service.inbox.release(budget)
        service._generations.clear()
        service._leases.clear()
        service.close()


def test_combined_source_window_waits_for_shared_credit_event(tmp_path, monkeypatch):
    data = _request(tmp_path, "batch-credit")
    manifest = data[0]
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    generation = module._Generation("1", service.executor)
    service._generations["1"] = generation
    service._datasets[manifest.dataset_id] = _dataset_request(data)
    assert service.inbox.task_payload_admitted("task", 1, manifest.dataset_id, 128)
    state = service.inbox.snapshot()
    held = state["available_bytes"] + state["progress_workspace_bytes"]
    assert service.inbox.try_acquire(held)
    waiting = threading.Event()
    original_wait = service._condition.wait

    def wait(timeout=None):
        assert timeout is None
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(service._condition, "wait", wait)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(service._configure_batches, generation, (("physical", 4),))
            try:
                assert waiting.wait(2)
                assert not future.done()
                assert service._budget_waiters == 1
                assert service._owner_wake.is_set()
                with service._condition:
                    service.inbox.release(held)
                    held = 0
                    service._wake()
                future.result(timeout=2)
                assert service.inbox.snapshot()["source_window_tasks"] == 4
                assert service._budget_waiters == 0
            finally:
                service.abort(RuntimeError("test cleanup"))
    finally:
        if held:
            service.inbox.release(held)
        service._generations.clear()
        service.close()


@pytest.mark.parametrize("state", ["pending", "completed", "closed", "error", "shutdown"])
def test_owner_consumes_only_done_resource_watch_and_handles_close_error(tmp_path, state):
    from concurrent.futures import Future

    from recipe.common.core.errors import ContractError

    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    future = Future()
    service._resource_watch = future
    service._resource_watch_scope = "1"
    service._candidate = module._Generation("1", service.executor)
    if state == "error":
        future.set_exception(RuntimeError("broker failed"))
    elif state != "pending":
        future.set_result({"revision": 4, "closed": state in {"closed", "shutdown"}})
    if state == "shutdown":
        service._closed = True
    try:
        with service._condition:
            if state == "error":
                with pytest.raises(RuntimeError, match="broker failed"):
                    service._consume_resource_progress()
            elif state == "closed":
                with pytest.raises(ContractError, match="closed before candidate admission"):
                    service._consume_resource_progress()
            else:
                service._consume_resource_progress()
        assert (service._resource_watch is future) == (state == "pending")
    finally:
        service._candidate = None
        service.close()


def test_new_deferred_result_wakes_owner_for_flush_but_repeated_failure_does_not(tmp_path):
    from recipe.govern.pipeline.result_handoff import ResultReference

    manifest, _, binding, view, tasks = _request(tmp_path, "deferred-flush")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    request = module._Dataset(
        binding,
        view,
        iter(()),
        lambda _: (),
        lambda: (),
        lambda task: task.task_id,
        lambda task: task.episode_uids,
    )
    service._datasets[binding.dataset_id] = request
    generation = module._Generation("1", service.executor)
    for task in tasks:
        service._lease_task(request, task, generation)
        service._received.add(task.task_id)
    first = service._leases[tasks[0].task_id]
    first.buffered = True
    first.reference = ResultReference(first.task_id, manifest.dataset_id, None)
    first.workspace = 700_000
    assert service.inbox.try_acquire(first.workspace)
    staged = StagedTaskResult(
        manifest.dataset_id,
        cast(Any, _LocalReference(None)),
        tasks[1].task_id,
        (1, "a" * 64),
        1024,
        65536,
        cast(Any, None),
    )
    assert service.inbox.try_receive(staged)
    service._owner_wake.clear()
    try:
        service._advance()
        assert service._deferred_reference is not None
        assert request.action is None
        assert service._owner_wake.is_set()
        service._owner_wake.clear()
        service._advance()
        assert request.action.operation == "flush"
        assert service._owner_wake.is_set()
        # The pending flush, not another failed probe, owns the next notification.
        service._owner_wake.clear()
        service._advance()
        assert not service._owner_wake.is_set()
    finally:
        service._datasets.clear()
        service._leases.clear()
        service.close()


def test_impossible_single_generation_window_fails_before_wait(tmp_path, monkeypatch):
    from recipe.common.core.errors import DataInvariantError

    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    generation = module._Generation("1", service.executor)
    service._generations["1"] = generation

    def forbidden_wait(*args, **kwargs):
        pytest.fail("an intrinsically impossible window cannot wait for progress")

    monkeypatch.setattr(service._condition, "wait", forbidden_wait)
    try:
        with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
            service._configure_batches(generation, (("physical", 512),))
        assert service._budget_waiters == 0
        assert service.inbox.snapshot()["source_window_tasks"] == 1
    finally:
        service._generations.clear()
        service.close()


def test_combined_generations_wait_for_retirement_when_each_window_is_feasible(
    tmp_path, monkeypatch
):
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    old = module._Generation("1", service.executor, batches=(("physical", 160),))
    new = module._Generation("2", service.executor)
    service._generations.update({"1": old, "2": new})
    waiting = threading.Event()
    original_wait = service._condition.wait

    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(service._condition, "wait", wait)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(service._configure_batches, new, (("physical", 160),))
            try:
                assert waiting.wait(2)
                assert not future.done()
                assert service._budget_waiters == 1
                with service._condition:
                    old.done = True
                    service._wake()
                future.result(timeout=2)
                assert service.inbox.snapshot()["source_window_tasks"] == 160
                assert service._budget_waiters == 0
            finally:
                service.abort(RuntimeError("test cleanup"))
    finally:
        service._generations.clear()
        service.close()


@pytest.mark.parametrize("impossible", [False, True])
def test_candidate_intrinsic_window_fails_but_combined_capacity_waits(tmp_path, impossible):
    from recipe.common.core.errors import DataInvariantError
    from recipe.executor.ray_data.dynamic_stream import BackendTaskContext, DeferredTaskPayload

    manifest, writer, binding, view, _ = _request(tmp_path, "candidate-budget")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    service._pipeline = Pipeline.from_stages((_Identity(), writer), name="budget")
    service._known_batches = (("physical", 512 if impossible else 160),)
    if not impossible:
        service._generation_index = 1
        service._generations["1"] = module._Generation(
            "1", service.executor, batches=(("physical", 160),)
        )
    context = BackendTaskContext(manifest.dataset_id, binding.digest, "0", "peek", (view,))
    service._deferred_input = DeferredTaskPayload(
        "peek", context, 1, 128, lambda: None, lambda: None
    )
    try:
        if impossible:
            with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
                service._maybe_start_generation()
        else:
            with service._condition:
                service._owner_wake.clear()
                service._maybe_start_generation()
                assert service._owner_wake.is_set()
                service._owner_wake.clear()
                service._maybe_start_generation()
                assert not service._owner_wake.is_set()
            assert service._waiting_reason == "result_budget"
            request = module._Dataset(
                binding,
                view,
                iter(()),
                lambda _: (),
                lambda: (),
                lambda task: task.task_id,
                lambda task: task.episode_uids,
            )
            service._datasets[binding.dataset_id] = request
            old_context = BackendTaskContext(binding.dataset_id, binding.digest, "1", "buffered")
            service._leases["buffered"] = module._Lease(old_context, "buffered", 1, buffered=True)
            service._advance()
            assert request.action.operation == "flush"
        assert service._transport is None
        assert service.metrics["generations"] == 0
    finally:
        service._generations.clear()
        service._candidate = None
        service.close()


def test_diagnostics_publish_control_changes_immediately_without_a_clock(tmp_path, monkeypatch):
    import json

    from recipe.govern.pipeline.multipass import pass1

    writes = []
    original = pass1._write_json_atomically

    def write(path, value):
        writes.append(value)
        original(path, value)

    def forbidden_clock():
        pytest.fail("diagnostic state publication must not depend on elapsed time")

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=forbidden_clock), raising=False)
    monkeypatch.setattr(pass1, "_write_json_atomically", write)
    path = tmp_path / "driver-local" / "stage2-service.json"
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
        diagnostic_path=path,
    )
    try:
        service._write_diagnostics()
        assert len(writes) == 1
        service.metrics["budget_waits"] = 12
        service._waiting_reason = "result_budget"
        service._write_diagnostics()
        assert len(writes) == 2
        latest = json.loads(path.read_bytes())
        assert latest["waiting_reason"] == "result_budget"
        assert latest["metrics"]["budget_waits"] == 12
        service._write_diagnostics()
        assert len(writes) == 2
        service._waiting_reason = None
        service._write_diagnostics()
        assert len(writes) == 3
        assert json.loads(path.read_bytes())["waiting_reason"] is None
    finally:
        service.close()


def test_diagnostics_skip_counter_only_progress_and_force_final_fresh_snapshot(
    tmp_path, monkeypatch
):
    import json

    from recipe.govern.pipeline.multipass import pass1

    writes = []
    original = pass1._write_json_atomically

    def write(path, value):
        writes.append(value)
        original(path, value)

    monkeypatch.setattr(pass1, "_write_json_atomically", write)
    path = tmp_path / "driver-local" / "stage2-service.json"
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
        diagnostic_path=path,
    )
    try:
        service._write_diagnostics()
        for count in range(100):
            service.metrics.update(admitted_tasks=count, durable_tasks=count, resource_waits=count)
            service._write_diagnostics()
        assert len(writes) == 1
        lease = cast(Any, SimpleNamespace(context=SimpleNamespace(generation="1")))
        service._leases["first"] = lease
        service._write_diagnostics()
        assert len(writes) == 2
        service._leases["second"] = lease
        service.metrics["durable_tasks"] = 1000
        service._write_diagnostics()
        assert len(writes) == 2
        service._write_diagnostics(force=True)
        assert len(writes) == 3
        latest = json.loads(path.read_bytes())
        assert latest["task_leases"] == 2
        assert latest["metrics"]["durable_tasks"] == 1000
        service._write_diagnostics(force=True)
        assert len(writes) == 4
    finally:
        service._leases.clear()
        service.close()


def test_diagnostics_notice_ready_identity_and_generation_control_changes(tmp_path, monkeypatch):
    from recipe.govern.pipeline.multipass import pass1

    writes = []
    monkeypatch.setattr(pass1, "_write_json_atomically", lambda path, value: writes.append(value))
    first, second = _request(tmp_path, "ready-first"), _request(tmp_path, "ready-second")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
        diagnostic_path=tmp_path / "driver-local" / "stage2-service.json",
    )

    def request(data):
        return module._Dataset(
            data[2],
            data[3],
            iter(()),
            lambda _: (),
            lambda: (),
            lambda task: task.task_id,
            lambda task: task.episode_uids,
        )

    try:
        service._datasets[first[0].dataset_id] = request(first)
        service._write_diagnostics()
        service._datasets.clear()
        service._datasets[second[0].dataset_id] = request(second)
        service._write_diagnostics()
        assert len(writes) == 2
        assert writes[0]["ready_datasets"] == writes[1]["ready_datasets"] == 1
        generation = module._Generation("1", service.executor)
        service._generations["1"] = generation
        service._write_diagnostics()
        generation.seal_reason = "helper"
        service._write_diagnostics()
        generation.done = True
        service._write_diagnostics()
        generation.error = RuntimeError("failed generation")
        service._write_diagnostics()
        assert len(writes) == 6
        assert writes[-1]["generations"][0]["error_type"] == "RuntimeError"
        service._producers += 1
        service._write_diagnostics()
        service._registration_sealed = True
        service._write_diagnostics()
        service._closed = True
        service._write_diagnostics()
        assert len(writes) == 9
        service._write_diagnostics()
        assert len(writes) == 9
    finally:
        service._generations.clear()
        service._datasets.clear()
        service.close()


def test_seal_retires_published_namespace_before_durable_without_expanding_desired_graph(tmp_path):
    from recipe.executor.ray_data.dynamic_stream import DeferredTaskPayload

    data = _request(tmp_path, "sealed-guard")
    manifest, _, binding, view, tasks = data
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(manifest.dataset_id,),
        max_episode_rows=1,
    )
    request = _dataset_request(data)
    service._datasets[manifest.dataset_id] = request
    old = module._Generation("1", service.executor, batches=(("new-oom-name", 8),))
    desired = module._Generation("2", service.executor, batches=(("unpublished", 64),))
    healthy = module._Generation("10", service.executor, batches=(("healthy", 4),))
    service._generations.update({"1": old, "2": desired, "10": healthy})
    service._accepting = "1"
    service.inbox.configure_source_batches((("1:previous-oom-name", 8), ("10:healthy", 4)))
    envelope = service._lease_task(request, tasks[0], old)
    receiver = module._Receiver(service, old)
    assert receiver.task_payload_admitted(tasks[0].task_id, 1, manifest.dataset_id, 128)
    before = service.inbox.snapshot()
    workspace = service.inbox._workspaces[tasks[0].task_id]
    try:
        service.request_seal("partial_batch_tail", generation=old)
        after = service.inbox.snapshot()
        assert after["source_window_tasks"] == 4
        assert after["source_control_bytes"] == before["source_control_bytes"]
        assert service.inbox._workspaces[tasks[0].task_id] == workspace
        assert service.metrics["durable_tasks"] == 0
        assert not old.done
        assert service._poll_input(old) is module.GENERATION_SEALED
        revision = service._revision
        service.request_seal("partial_batch_tail", generation=old)
        assert service._revision == revision
        # A previously admitted lookahead remains charged while its ownership moves.
        service._defer_unsubmitted(
            DeferredTaskPayload(
                tasks[0].task_id,
                envelope.context,
                1,
                128,
                lambda: envelope,
                lambda: None,
            )
        )
        assert tasks[0].task_id not in service._leases
        assert service.inbox.snapshot()["source_control_bytes"] == before["source_control_bytes"]
        assert module._Receiver(service, desired).task_payload_admitted(
            tasks[0].task_id, 1, manifest.dataset_id, 128
        )
        assert service.inbox.snapshot()["source_window_tasks"] == 4
        service._configure_batches(desired, (("actual-new-shape", 8),))
        assert service.inbox.snapshot()["source_window_tasks"] == 11
        assert service.inbox.snapshot()["source_control_bytes"] == before["source_control_bytes"]
    finally:
        service._datasets.clear()
        service._generations.clear()
        service._leases.clear()
        service.close()


def test_stage2_reuses_schema_aware_estimator_floor_and_preserves_old_task_hints(tmp_path):
    from dataclasses import replace

    from recipe.govern.governance.descriptor import (
        GovernanceOutputDescriptor,
        GovernanceOutputSource,
        GovernanceOutputType,
        GovernanceSchemaDescriptor,
    )
    from recipe.govern.pipeline.result_processing import ResultMemoryEstimator

    narrow, wide = _request(tmp_path, "narrow-schema"), _request(tmp_path, "wide-schema")
    wide_schema = GovernanceSchemaDescriptor(
        tuple(
            GovernanceOutputDescriptor(
                2,
                "feature",
                GovernanceOutputSource.SCORE,
                str(i),
                f"score_{i}",
                GovernanceOutputType.FLOAT64,
            )
            for i in range(32)
        )
    )
    wide_view = replace(
        wide[3],
        schema=wide_schema,
        identity=replace(wide[3].identity, governance_schema_digest=wide_schema.digest),
    )
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=16 * 1024 * 1024,
        dataset_ids=(narrow[0].dataset_id, wide[0].dataset_id),
        max_episode_rows=1,
    )
    service._datasets[narrow[0].dataset_id] = _dataset_request(narrow)
    wide_request = _dataset_request(wide)
    wide_request.view = wide_view
    service._datasets[wide[0].dataset_id] = wide_request
    estimator = ResultMemoryEstimator()
    expected = max(
        estimator.estimate_input_workspace(schema, 1, 128)
        for schema in (narrow[3].schema, wide_schema)
    )
    try:
        assert service._estimate_input_workspace(1, 128) == expected
        assert expected >= 6 * 64 * 1024
        assert service.inbox.task_payload_admitted("old-wide", 1, wide[0].dataset_id, 128)
        assert service.inbox._workspaces["old-wide"] == expected
        assert len(service._estimator._schemas) == 2
        del service._datasets[wide[0].dataset_id]
        current = estimator.estimate_input_workspace(narrow[3].schema, 1, 128)
        assert current < expected
        assert service._estimate_input_workspace(1, 128) == current
        assert service.inbox._workspaces["old-wide"] == expected
        assert service.inbox.task_payload_admitted("new-narrow", 1, narrow[0].dataset_id, 128)
        assert service.inbox._workspaces["new-narrow"] == current
        assert service.inbox.snapshot()["progress_workspace_bytes"] == expected
    finally:
        service._datasets.clear()
        service.close()


def test_stage2_source_requires_registered_frozen_schema_before_pulling(tmp_path):
    from recipe.common.core.errors import DataInvariantError

    data = _request(tmp_path, "missing-schema")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(),
        max_episode_rows=1,
    )
    pulled = []

    def source():
        pulled.append(True)
        yield data[4][0]

    try:
        with pytest.raises(DataInvariantError, match="registered Governance schema"):
            service.inbox.task_payload_admitted("before-schema", 1, "d", 128)
        with pytest.raises(DataInvariantError, match="frozen Governance schema"):
            service.execute_task_stream(
                Pipeline.from_stages((_Identity(), data[1]), name="test"),
                tasks=source(),
                failure_policy=None,
                run_id="run",
                terminal_event_consumer=lambda _: (),
                stream_completion_consumer=lambda: (),
                task_identity=lambda task: task.task_id,
                task_uids=lambda task: task.episode_uids,
                binding=data[2],
                writer_view=cast(Any, SimpleNamespace(schema=None)),
            )
        assert pulled == []
        assert service._thread is None
        assert service.inbox.snapshot()["inflight_tasks"] == 0
    finally:
        service.close()


def test_stage2_schema_aware_completion_window_rejects_too_small_batch_budget(tmp_path):
    from recipe.common.core.errors import DataInvariantError

    data = _request(tmp_path, "schema-capacity")
    service = Stage2ExecutionService(
        executor=cast(Any, _Executor(tmp_path / "results")),
        cluster_context=nullcontext(),
        run_id="run",
        budget_bytes=1024 * 1024,
        dataset_ids=(data[0].dataset_id,),
        max_episode_rows=10,
    )
    service._datasets[data[0].dataset_id] = _dataset_request(data)
    try:
        assert service.inbox.task_payload_admitted("ten-rows", 10, data[0].dataset_id, 1000)
        workspace = service._estimate_input_workspace(10, 1000)
        assert service.inbox._workspaces["ten-rows"] == workspace
        with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
            service.inbox.validate_source_batch_capacity((("physical", 8),), task_ids=("ten-rows",))
        assert service.inbox.snapshot()["source_window_tasks"] == 1
    finally:
        service._datasets.clear()
        service.close()
