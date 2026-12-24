from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from pathlib import Path
from threading import Barrier, Event, Lock, Thread
from types import SimpleNamespace

import pytest

from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.executor.ray_data.dataset_admission import compute_task_coverage
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.governance import GovernanceEpisodeState, GovernanceFileIdentity, GovernanceRow
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.observability.observer import NullRunStatusObserver
from recipe.govern.pipeline.result_handoff import ResultHandoff
from recipe.govern.pipeline.result_processing import ResultMemoryEstimator
from recipe.govern.pipeline.result_transport import StagedTaskResult
from recipe.govern.pipeline.shard_checkpoint_runtime import ShardCheckpointTaskRunner
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.stages.writers.governance import GovernanceTaskResult


@pytest.fixture
def runtime_boundary(monkeypatch: pytest.MonkeyPatch):
    """Exercise real owner/plan/files, replacing only external Ray RPCs and host pressure."""
    ray = pytest.importorskip("ray")
    pytest.importorskip("pyarrow")
    from recipe.govern.pipeline import distributed_result_runtime as runtime

    class Transport:
        owners: dict = {}
        max_tasks = 16

        def __init__(self, **kwargs):
            pass

        def snapshot(self):
            return {}

        def close(self):
            pass

    class InlineReplayDecoder:
        workspace_factor = 1

        def __init__(self, checkpoint_path, *, budget_bytes, max_workers):
            self.path = checkpoint_path

        def submit(self, descriptor, task_id, *, budget_bytes=None):
            from concurrent.futures import Future

            from recipe.govern.pipeline.replay_decoder import DecodedReplay

            future = Future()
            try:
                files = ResultShardFiles(self.path, run_id=descriptor.run_id)
                (result,) = tuple(files.iter_results(descriptor, task_id=task_id))
                measured = ResultMemoryEstimator().measure(result)
                future.set_result(
                    DecodedReplay(
                        result,
                        measured.raw_bytes + 3 * measured.encoded_hint_bytes,
                        0,
                        measured.raw_bytes + 3 * measured.encoded_hint_bytes,
                    )
                )
            except Exception as error:
                future.set_exception(error)
            return future

        def close(self):
            pass

    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(ray, "cluster_resources", lambda: {"CPU": 12})
    monkeypatch.setattr(runtime, "ResultTransport", Transport)
    monkeypatch.setattr(runtime, "ReplayDecoder", InlineReplayDecoder)
    monkeypatch.setattr(
        runtime,
        "MemoryPressureGate",
        lambda: SimpleNamespace(validate_budget=lambda _: None, pressured=lambda: False),
    )


def _prepare(tmp_path: Path, counts: tuple[int, ...]):
    manifests = tuple(
        DatasetManifest(
            "test",
            f"file:///dataset-{index}",
            f"file:///dataset-{index}/episodes.jsonl",
            expected_episode_count=count,
        )
        for index, count in enumerate(counts)
    )
    tasks = {
        manifest.dataset_id: tuple(
            EpisodeRefTask.from_refs(
                (
                    EpisodeRef.from_source(
                        SourceRef("test", manifest.dataset_uri, str(index), index)
                    ),
                )
            )
            for index in range(count)
        )
        for manifest, count in zip(manifests, counts, strict=True)
    }
    source = (
        TaskPlanStore(tmp_path / "plan")
        .prepare(
            SimpleNamespace(
                manifests=manifests,
                source_identity="a" * 64,
                dataset_operator_results=lambda _: {},
                iter_dataset_tasks=lambda manifest: iter(tasks[manifest.dataset_id]),
            ),
            memory_budget_bytes=1,
        )
        .source
    )
    schema = GovernanceSchemaDescriptor()
    results = {}
    for manifest in manifests:
        identity = GovernanceFileIdentity(
            "test-run",
            manifest.dataset_id,
            manifest.dataset_uri,
            manifest.format_name,
            "a" * 64,
            "b" * 64,
            schema.digest,
        )
        for task in tasks[manifest.dataset_id]:
            ref = task.episode_refs[0]
            row = GovernanceRow.create(
                identity,
                episode_uid=ref.episode_uid,
                source_ref=ref.source_ref,
                episode_state=GovernanceEpisodeState.ACTIVE,
                schema_descriptor=schema,
            )
            results[task.task_id] = GovernanceTaskResult(manifest.dataset_uri, task.task_id, (row,))
    return source, tasks, results


def _runner(
    tmp_path,
    source,
    execute,
    *,
    lookup=None,
    on_result=lambda _: True,
    on_complete=None,
    commit=lambda _: None,
    before_commit_result=None,
):
    path = tmp_path / "accounting.sqlite3"
    accounting = TaskStreamAccounting(
        path, total_episodes=sum(m.expected_episode_count for m in source.manifests), source=source
    )
    actor = SimpleNamespace(
        lookup_result_tasks=SimpleNamespace(remote=lookup or (lambda ids: [None] * len(ids))),
        lookup_local_inputs=SimpleNamespace(remote=lambda ids: [None] * len(ids)),
        commit_result_shard=SimpleNamespace(remote=commit),
        commit_replayed_task=SimpleNamespace(
            remote=lambda descriptor, task_id, proof: commit(descriptor, {task_id: proof})
        ),
    )
    actor.lookup_task_commits = SimpleNamespace(
        remote=lambda ids: [
            None if descriptor is None else {"descriptor": descriptor, "local_inputs": proof}
            for descriptor, proof in zip(
                actor.lookup_result_tasks.remote(ids),
                actor.lookup_local_inputs.remote(ids),
                strict=True,
            )
        ]
    )
    return ShardCheckpointTaskRunner(
        run_id="test-run",
        source_fingerprint="b" * 64,
        checkpoint_path=tmp_path / "checkpoint",
        actor=actor,
        source=source,
        accounting=accounting,
        accounting_path=path,
        executor=SimpleNamespace(execute_dataset_task_stream=execute),
        plan=SimpleNamespace(
            fingerprint="a" * 64,
            pipeline=SimpleNamespace(
                stages=(SimpleNamespace(governance_schema=GovernanceSchemaDescriptor()),)
            ),
        ),
        start_stage_index=0,
        observer=NullRunStatusObserver(),
        on_result=on_result,
        on_dataset_complete=on_complete,
        before_commit_result=before_commit_result,
    )


def _staged(
    tmp_path: Path, result: GovernanceTaskResult, *, before_read: Callable[[], None] = lambda: None
):
    from recipe.govern.checkpoint.result_shards import encode_result_shard

    descriptor, payload = encode_result_shard(
        (result,),
        run_id="test-run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        max_bytes=1024**2,
    )

    def blocks(size, cancelled, chunk_bytes=65536):
        for offset in range(0, len(payload), chunk_bytes):
            yield payload[offset : offset + chunk_bytes]

    released = Event()

    def load(cancelled):
        before_read()
        return result

    measurement = ResultMemoryEstimator().measure(result)
    return StagedTaskResult(
        result.rows[0].identity.dataset_id,
        SimpleNamespace(load=load, blocks=blocks, release=lambda cancelled: released.set()),
        result.task_id,
        compute_task_coverage(result.episode_uids),
        measurement.raw_bytes,
        measurement.encoded_hint_bytes,
        descriptor,
    )


@pytest.mark.parametrize("legacy_actor", [False, True])
def test_live_writer_results_commit_as_a_bounded_group_with_tail(
    tmp_path, runtime_boundary, legacy_actor
):
    source, _tasks, results = _prepare(tmp_path, (5,))
    observed = []
    ingested = []
    flushed = []
    finished = []
    commit_lock = Lock()
    later_batch_finished = Event()
    release_first_batch = Event()
    capabilities = {"schema_version": "sqlite-publication-inputs/v1", "digest": "c" * 64}
    staged = {name: _staged(tmp_path, result) for name, result in results.items()}

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            for task in pending:
                inbox.task_admitted(1, dataset)
                assert inbox.try_receive(staged[task.task_id])
            completion = inbox.complete_dataset(dataset)
            if not legacy_actor:
                try:
                    assert later_batch_finished.wait(5)
                    assert not completion.done()
                finally:
                    release_first_batch.set()
            completion.result(timeout=5)
        return SimpleNamespace()

    def commit(descriptors, proofs):
        task_ids = tuple(descriptor["tasks"][0]["task_id"] for descriptor in descriptors)
        assert set(task_ids).issubset(flushed)
        assert proofs == dict.fromkeys(task_ids, capabilities)
        with commit_lock:
            first = not observed
            observed.append(task_ids)
        if first and not legacy_actor:
            assert release_first_batch.wait(5)

    def on_committed_task(task, _manifest):
        finished.append(task.task_id)
        with commit_lock:
            if task.task_id not in observed[0]:
                later_batch_finished.set()

    runner = _runner(
        tmp_path,
        source,
        execute,
        on_result=lambda result: ingested.append(result.task_id),
        commit=lambda descriptor, proofs: commit([descriptor], proofs),
    )
    if not legacy_actor:
        runner.actor.commit_result_shards = SimpleNamespace(remote=commit)
    runner.result_commit_batch_size = 4
    runner.persisted_inputs = lambda *_: capabilities
    runner.on_ingestion_flush = lambda: flushed.extend(ingested)
    runner.on_committed_task = on_committed_task
    try:
        runner.run()
        assert sorted(map(len, observed)) == ([1] * 5 if legacy_actor else [1, 4])
        assert {task_id for group in observed for task_id in group} == results.keys()
        assert len(finished) == 5 and set(finished) == results.keys()
        assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("commit_fails", [False, True])
def test_live_memory_result_reuses_object_without_checkpoint_decode(
    tmp_path, monkeypatch, runtime_boundary, commit_fails
):
    source, tasks, results = _prepare(tmp_path, (1,))
    manifest = source.manifests[0]
    task = tasks[manifest.dataset_id][0]
    result = results[task.task_id]
    ingested, committed = [], []
    staged = _staged(tmp_path, result)

    def no_decode(*args, **kwargs):
        pytest.fail("live result must not decode a checkpoint shard")

    monkeypatch.setattr(ResultShardFiles, "iter_results", no_decode)

    def commit(descriptor):
        assert not ingested
        assert (tmp_path / "checkpoint" / "test-run" / descriptor["relative_path"]).exists()
        if commit_fails:
            raise RuntimeError("checkpoint commit rejected")
        committed.append(descriptor)

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            assert list(pending) == [task]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    def ingest(value):
        assert value is result
        assert committed
        ingested.append(value.task_id)
        return True

    runner = _runner(tmp_path, source, execute, on_result=ingest, commit=commit)
    try:
        if commit_fails:
            with pytest.raises(RuntimeError, match="commit rejected"):
                runner.run()
            assert not ingested
        else:
            runner.run()
            assert ingested == [task.task_id]
            assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("persisted_inputs", [False, True])
@pytest.mark.parametrize("artifact_fails", [False, True])
def test_external_artifact_is_committed_before_checkpoint_and_replay_receives_plain_result(
    tmp_path, runtime_boundary, artifact_fails, persisted_inputs
):
    from dataclasses import replace

    source, tasks, results = _prepare(tmp_path, (1,))
    task = next(iter(tasks.values()))[0]
    result = replace(
        results[task.task_id],
        frame_detections=((results[task.task_id].rows[0].episode_uid, {}),),
    )
    staged = _staged(tmp_path, result)
    events = []

    def execute(_plan, **kwargs):
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            list(pending)
            inbox = kwargs["result_receiver"]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    def persist_artifact(value):
        assert value is result
        events.append("artifact")
        if artifact_fails:
            raise RuntimeError("artifact commit failed")
        return replace(value, frame_detections=None)

    def commit(_descriptor, _local_inputs=None):
        assert events == (["artifact", "ingest"] if persisted_inputs else ["artifact"])
        events.append("checkpoint")

    def ingest(value):
        assert value.frame_detections is None
        assert events[0] == "artifact"
        events.append("ingest")
        return True

    runner = _runner(
        tmp_path,
        source,
        execute,
        before_commit_result=persist_artifact,
        commit=commit,
        on_result=ingest,
    )
    if persisted_inputs:
        runner.persisted_inputs = lambda _task, _manifest: {"governance/spool": "durable"}
        runner.on_ingestion_flush = lambda: None
    try:
        if artifact_fails:
            with pytest.raises(RuntimeError, match="artifact commit failed"):
                runner.run()
            assert events == ["artifact"]
        else:
            runner.run()
            assert events == (
                ["artifact", "ingest", "checkpoint"]
                if persisted_inputs
                else ["artifact", "checkpoint", "ingest"]
            )
    finally:
        runner.accounting.close()


def test_live_memory_lease_is_acquired_before_load(tmp_path, runtime_boundary):
    from dataclasses import replace

    from recipe.common.core.errors import DataInvariantError

    source, tasks, results = _prepare(tmp_path, (1,))
    task = next(iter(tasks.values()))[0]
    staged = replace(_staged(tmp_path, results[task.task_id]), raw_bytes=32 * 1024**2)
    staged.object.load = lambda cancelled: pytest.fail("unadmitted result was loaded")

    def execute(_plan, **kwargs):
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            list(pending)
            inbox = kwargs["result_receiver"]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(tmp_path, source, execute)
    runner.budget_bytes = 32 * 1024**2
    with pytest.raises(DataInvariantError, match="exceeds budget"):
        runner.run()


def test_memory_payload_must_match_worker_checkpoint_digest(tmp_path, runtime_boundary):
    from dataclasses import replace

    from recipe.common.core.errors import DataInvariantError

    source, tasks, results = _prepare(tmp_path, (1,))
    task = next(iter(tasks.values()))[0]
    result = results[task.task_id]
    staged = _staged(tmp_path, result)
    changed = replace(result, rows=(replace(result.rows[0], task_names=("different",)),))
    staged.object.load = lambda _: changed
    committed, ingested = [], []

    def execute(_plan, **kwargs):
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            list(pending)
            inbox = kwargs["result_receiver"]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        commit=committed.append,
        on_result=lambda value: ingested.append(value.task_id),
    )
    with pytest.raises(DataInvariantError, match="digest or coverage differs"):
        runner.run()
    assert committed == ingested == []


def test_last_live_future_releases_payload_while_publication_is_pending(tmp_path, runtime_boundary):
    from dataclasses import fields, replace

    source, tasks, results = _prepare(tmp_path, (1,))
    task = next(iter(tasks.values()))[0]
    original = results[task.task_id]
    references = []
    polled = Event()

    class ObservableResult(GovernanceTaskResult):
        pass

    def load(cancelled):
        result = ObservableResult(**{f.name: getattr(original, f.name) for f in fields(original)})
        references.append(weakref.ref(result))
        return result

    staged = replace(
        _staged(tmp_path, original),
        object=SimpleNamespace(
            load=load, blocks=_staged(tmp_path, original).object.blocks, release=lambda _: None
        ),
    )

    def publication_poll():
        gc.collect()
        assert references and references[0]() is None
        assert runner.processing_diagnostics == {}, "owner is still awaiting publication"
        polled.set()
        return True

    def execute(_plan, **kwargs):
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            list(pending)
            inbox = kwargs["result_receiver"]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(tmp_path, source, execute, on_complete=lambda *_: publication_poll)
    try:
        runner.run()
        assert polled.is_set()
        assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


def test_replay_payload_is_released_before_pending_task_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_boundary
) -> None:
    source, tasks_by_dataset, results = _prepare(tmp_path, (2,))
    first, pending = next(iter(tasks_by_dataset.values()))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write(
        (results[first.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    results.clear()
    references = []
    decoded_threads = []
    original_read = ResultShardFiles.iter_results
    completed = Event()
    original_completed = ResultHandoff.completed

    class WeakResult(GovernanceTaskResult):
        pass

    class InspectionComplete(Exception):
        pass

    def read(self, *args, **kwargs):
        from threading import current_thread

        decoded_threads.append(current_thread().name)
        for result in original_read(self, *args, **kwargs):
            tracked = WeakResult(result.dataset_uri, result.task_id, result.rows)
            references.append(weakref.ref(tracked))
            yield tracked

    def signal_completed(self, *args):
        original_completed(self, *args)
        completed.set()

    def execute(_plan, **kwargs):
        datasets = iter(kwargs["datasets"])
        _, tasks = next(datasets)
        try:
            assert next(tasks) == pending
            assert completed.wait(3), "replay owner did not finish"
            assert kwargs["result_receiver"].snapshot()["reserved_bytes"] == 0
            gc.collect()
            assert len(references) == 1 and references[0]() is None
            assert not any(name.startswith("recipe-driver-control") for name in decoded_threads)
            raise InspectionComplete
        finally:
            tasks.close()
            datasets.close()

    monkeypatch.setattr(ResultShardFiles, "iter_results", read)
    monkeypatch.setattr(ResultHandoff, "completed", signal_completed)
    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [
            descriptor.to_dict() if task == first.task_id else None for task in ids
        ],
    )
    with pytest.raises(InspectionComplete):
        runner.run()


@pytest.mark.parametrize("shared_replay_shard", [False, True])
def test_dataset_completion_waits_only_for_its_actual_shards(
    tmp_path: Path, runtime_boundary, shared_replay_shard: bool
) -> None:
    source, tasks_by_dataset, results = _prepare(tmp_path, (1, 1))
    a, b = source.manifests
    a_task, b_task = tasks_by_dataset[a.dataset_id][0], tasks_by_dataset[b.dataset_id][0]
    ingested = []
    committed = []
    staged = {task_id: _staged(tmp_path, result) for task_id, result in results.items()}
    replay = None
    if shared_replay_shard:
        replay = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run").write(
            tuple(results.values()), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        )

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        datasets = iter(kwargs["datasets"])
        dataset, values = next(datasets)
        assert dataset == a.dataset_id
        pending = list(values)
        if not shared_replay_shard:
            assert pending == [a_task]
            inbox.task_admitted(1, a.dataset_id)
            assert inbox.try_receive(staged[a_task.task_id])
        assert inbox.dataset_admitted(a.dataset_id)
        assert inbox.dataset_admitted(b.dataset_id)
        first = inbox.complete_dataset(a.dataset_id)
        first.result(timeout=3)
        assert ingested == [a_task.task_id], "Dataset A waited for unsubmitted sibling"
        dataset, values = next(datasets)
        assert dataset == b.dataset_id
        pending = list(values)
        if not shared_replay_shard:
            assert pending == [b_task]
            inbox.task_admitted(1, b.dataset_id)
            assert inbox.try_receive(staged[b_task.task_id])
        inbox.complete_dataset(b.dataset_id).result(timeout=3)
        assert list(datasets) == []
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [None if replay is None else replay.to_dict() for _ in ids],
        on_result=lambda result: ingested.append(result.task_id),
        commit=committed.append,
    )
    try:
        _, accounting, count = runner.run()
        summary = accounting.verify_complete()
        assert summary.restored_episodes == (2 if shared_replay_shard else 0)
        assert summary.processed_episodes == (0 if shared_replay_shard else 2)
        assert count == len(committed) == (0 if shared_replay_shard else 2)
        assert ingested == [a_task.task_id, b_task.task_id]
        assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("slow_operation", ["transfer", "commit"])
def test_slow_result_io_does_not_block_unrelated_dataset_completion(
    tmp_path: Path, runtime_boundary, slow_operation: str
) -> None:
    source, tasks_by_dataset, results = _prepare(tmp_path, (1, 0))
    active = next(m for m in source.manifests if m.expected_episode_count)
    empty = next(m for m in source.manifests if not m.expected_episode_count)
    task = tasks_by_dataset[active.dataset_id][0]
    transfer_started, release_transfer = Event(), Event()

    def block_transfer():
        transfer_started.set()
        assert release_transfer.wait(5), "slow transfer was never released"

    staged = _staged(
        tmp_path,
        results[task.task_id],
        before_read=block_transfer if slow_operation == "transfer" else lambda: None,
    )

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, values in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            list(values)
        inbox.task_admitted(1, active.dataset_id)
        assert inbox.try_receive(staged)
        active_completion = inbox.complete_dataset(active.dataset_id)
        try:
            assert transfer_started.wait(3)
            empty_completion = inbox.complete_dataset(empty.dataset_id)
            empty_completion.result(timeout=1)
            assert not active_completion.done()
        finally:
            release_transfer.set()
        active_completion.result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        commit=lambda _: block_transfer() if slow_operation == "commit" else None,
    )
    try:
        _, accounting, count = runner.run()
        assert count == accounting.verify_complete().processed_episodes == 1
    finally:
        release_transfer.set()
        runner.accounting.close()


def test_live_descriptor_coverage_is_validated_before_commit(tmp_path: Path, runtime_boundary):
    from dataclasses import replace

    from recipe.common.core.errors import DataInvariantError

    source, tasks_by_dataset, results = _prepare(tmp_path, (1,))
    manifest = source.manifests[0]
    task = tasks_by_dataset[manifest.dataset_id][0]
    staged = _staged(tmp_path, results[task.task_id])
    staged = replace(staged, coverage=(1, "invalid"))
    commits = []

    def execute(_plan, **kwargs):
        for dataset, values in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            list(values)
        inbox = kwargs["result_receiver"]
        inbox.task_admitted(1, manifest.dataset_id)
        assert inbox.try_receive(staged)
        return SimpleNamespace()

    runner = _runner(tmp_path, source, execute, commit=commits.append)
    with pytest.raises(DataInvariantError, match="coverage differs"):
        runner.run()
    assert not commits


def test_mixed_replay_and_live_flushes_retained_work_before_next_lease(
    tmp_path: Path, monkeypatch, runtime_boundary
):
    source, tasks_by_dataset, results = _prepare(tmp_path, (2,))
    manifest = source.manifests[0]
    restored, live = tasks_by_dataset[manifest.dataset_id]
    descriptor = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run").write(
        (results[restored.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    from dataclasses import replace

    staged = replace(_staged(tmp_path, results[live.task_id]), raw_bytes=5 * 1024**2)
    observed = []
    flushes = []

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, values in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            assert list(values) == [live]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    def append(result):
        observed.append(result.task_id)
        return False

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [
            descriptor.to_dict() if task_id == restored.task_id else None for task_id in ids
        ],
        on_result=append,
    )
    runner.budget_bytes = 32 * 1024**2
    runner.on_ingestion_flush = lambda: flushes.append(tuple(observed))
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", lambda *args: 20 * 1024**2)
    original_measure = ResultMemoryEstimator.measure
    monkeypatch.setattr(
        ResultMemoryEstimator,
        "measure",
        lambda estimator, item: replace(original_measure(estimator, item), raw_bytes=17 * 1024**2),
    )
    try:
        _, accounting, count = runner.run()
        assert count == 1
        assert accounting.verify_complete().restored_episodes == 1
        assert observed == [restored.task_id, live.task_id]
        assert flushes[0] == (restored.task_id,)
        assert runner.processing_diagnostics["reserved_bytes"] == 0
        assert runner.processing_diagnostics["peak_reserved_bytes"] <= runner.budget_bytes
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("serial_fallback", [False, True])
def test_prepared_replay_owner_keeps_live_and_serial_paths(
    tmp_path, monkeypatch, runtime_boundary, serial_fallback
):
    from recipe.govern.governance.replay_records import (
        PreparedTaskReplay,
        ReplayEncodingSpec,
        prepare_task_replay,
    )
    from recipe.govern.pipeline import distributed_result_runtime as runtime
    from recipe.govern.pipeline.replay_decoder import DecodedReplay

    source, tasks_by_dataset, results = _prepare(tmp_path, (2,))
    manifest = source.manifests[0]
    restored, live = tasks_by_dataset[manifest.dataset_id]
    descriptor = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run").write(
        (results[restored.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    staged = _staged(tmp_path, results[live.task_id])
    observed = []

    class Decoder:
        workspace_factor = 1

        def __init__(self, *args, **kwargs):
            pass

        def submit(self, descriptor, task_id, *, encoding_spec, budget_bytes=None):
            from concurrent.futures import Future

            future = Future()
            prepared = prepare_task_replay(results[task_id], encoding_spec)
            required = runner.budget_bytes if serial_fallback else 4096
            future.set_result(
                DecodedReplay(None if serial_fallback else prepared, required, 0, 4096)
            )
            return future

        def close(self):
            pass

    monkeypatch.setattr(runtime, "ReplayDecoder", Decoder)

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            assert list(pending) == [live]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [
            descriptor.to_dict() if item == restored.task_id else None for item in ids
        ],
        on_result=lambda result: observed.append(("model", result.task_id)),
    )
    runner.replay_encoding_spec = lambda m: ReplayEncodingSpec(m, 0, None)

    def prepared_consumer(result):
        assert isinstance(result, PreparedTaskReplay)
        observed.append(("prepared", result.task_id))

    runner.on_replay_records = prepared_consumer
    try:
        _, accounting, _ = runner.run()
        assert set(observed) == {
            ("model" if serial_fallback else "prepared", restored.task_id),
            ("model", live.task_id),
        }
        summary = accounting.verify_complete()
        assert summary.restored_episodes == summary.processed_episodes == 1
        assert runner.processing_diagnostics["reserved_bytes"] == 0
        assert runner.processing_diagnostics["peak_reserved_bytes"] <= runner.budget_bytes
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("replay", [True])
@pytest.mark.parametrize("over_budget", [False, True])
def test_underestimated_result_grows_lease_or_rejects_over_budget(
    tmp_path, monkeypatch, runtime_boundary, replay, over_budget
):
    from dataclasses import fields, replace

    from recipe.common.core.errors import DataInvariantError

    source, tasks, results = _prepare(tmp_path, (1,))
    task = next(iter(tasks.values()))[0]
    result = results[task.task_id]
    staged = _staged(tmp_path, result)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    original_read = ResultShardFiles.iter_results
    refs = []

    class ObservableResult(GovernanceTaskResult):
        pass

    def read(self, *args, **kwargs):
        if refs:
            gc.collect()
            assert refs[-1]() is None, "wide result retained while waiting for new credit"
        for decoded in original_read(self, *args, **kwargs):
            decoded = ObservableResult(
                **{f.name: getattr(decoded, f.name) for f in fields(decoded)}
            )
            refs.append(weakref.ref(decoded))
            yield decoded

    monkeypatch.setattr(ResultShardFiles, "iter_results", read)
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", lambda *args: 1024**2)
    original_measure = ResultMemoryEstimator.measure

    def measure(self, item):
        value = original_measure(self, item)
        return replace(value, raw_bytes=(40 if over_budget else 20) * 1024**2)

    monkeypatch.setattr(ResultMemoryEstimator, "measure", measure)
    ingested = []
    committed = []

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            planned = list(pending)
            if not replay:
                assert planned == [task]
                inbox.task_admitted(1, dataset)
                assert inbox.try_receive(staged)
            else:
                assert planned == []
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptor.to_dict() if replay else None for _ in ids],
        on_result=lambda value: ingested.append(value.task_id) or True,
        commit=committed.append,
    )
    runner.budget_bytes = 32 * 1024**2
    try:
        if over_budget:
            with pytest.raises(DataInvariantError, match="completion lease exceeds budget"):
                runner.run()
            assert ingested == committed == []
            assert len(refs) == 1
        else:
            runner.run()
            assert ingested == [task.task_id]
            assert len(refs) == 1, "a fitting measured lease must not decode the Task twice"
            assert runner.processing_diagnostics["reserved_bytes"] == 0
            assert runner.processing_diagnostics["peak_reserved_bytes"] <= runner.budget_bytes
    finally:
        runner.accounting.close()


def test_underestimated_replay_discards_before_waiting_for_retained_credit(
    tmp_path, monkeypatch, runtime_boundary
):
    from dataclasses import fields, replace

    source, tasks, results = _prepare(tmp_path, (2,))
    first, second = next(iter(tasks.values()))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptors = {
        task_id: files.write(
            (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        ).to_dict()
        for task_id, result in results.items()
    }
    original_read = ResultShardFiles.iter_results
    references = {}

    class ObservableResult(GovernanceTaskResult):
        pass

    def read(self, *args, **kwargs):
        task_id = kwargs["task_id"]
        if task_id in references:
            gc.collect()
            assert references[task_id][-1]() is None, "unadmitted wide result was retained"
        for result in original_read(self, *args, **kwargs):
            tracked = ObservableResult(**{f.name: getattr(result, f.name) for f in fields(result)})
            references.setdefault(task_id, []).append(weakref.ref(tracked))
            yield tracked

    monkeypatch.setattr(ResultShardFiles, "iter_results", read)
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", lambda *args: 1024**2)
    original_measure = ResultMemoryEstimator.measure
    monkeypatch.setattr(
        ResultMemoryEstimator,
        "measure",
        lambda estimator, item: replace(original_measure(estimator, item), raw_bytes=17 * 1024**2),
    )
    ingested = []

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            assert list(pending) == []
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptors[task_id] for task_id in ids],
        on_result=lambda value: ingested.append(value.task_id) or False,
    )
    runner.budget_bytes = 32 * 1024**2
    try:
        runner.run()
        assert ingested == [first.task_id, second.task_id]
        assert len(references[first.task_id]) == 1
        assert len(references[second.task_id]) == 2
        assert runner.processing_diagnostics["reserved_bytes"] == 0
        assert runner.processing_diagnostics["peak_reserved_bytes"] <= runner.budget_bytes
    finally:
        runner.accounting.close()


def test_replay_process_preserves_immutable_results_and_closes_children(tmp_path):
    from dataclasses import replace

    from recipe.common.core.aggregation import AggregateEpisodeRecord
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    source, tasks, results = _prepare(tmp_path, (2,))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    enriched = {}
    descriptors = {}
    for task_id, result in results.items():
        ref = result.rows[0].source_ref
        record = AggregateEpisodeRecord.from_dict(
            {
                "episode_uid": result.episode_uids[0],
                "source_ref": ref.to_dict(),
                "activity": "active",
                "terminal_outcome": "passed",
                "frame_count": 10,
                "fps": 30,
                "task_description": "回放",
                "source_to_episode_fields": {},
                "operator_results": {"nested": {"values": [1, "中文", None]}},
            }
        )
        enriched[task_id] = replace(result, aggregate_episodes=(record,))
        descriptors[task_id] = files.write(
            (enriched[task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        )
    decoder = ReplayDecoder(tmp_path / "checkpoint", budget_bytes=32 * 1024**2, max_workers=2)
    try:
        jobs = {
            task_id: decoder.submit(descriptor, task_id)
            for task_id, descriptor in descriptors.items()
        }
        for task_id, job in jobs.items():
            decoded = job.result(timeout=20)
            assert decoded.result == enriched[task_id]
            assert decoded.required_bytes > 0 and decoded.decode_seconds >= 0
        assert 1 <= len(decoder._processes) <= 4
    finally:
        decoder.close()
    assert all(process.poll() is not None for process in decoder._processes)


def test_replay_process_propagates_corruption_without_usable_result(tmp_path):
    from recipe.govern.checkpoint.result_shards import TaskReplayError
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    source, tasks, results = _prepare(tmp_path, (1,))
    result = next(iter(results.values()))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    path = files.root / descriptor.relative_path
    payload = bytearray(path.read_bytes())
    payload[len(payload) // 2] ^= 1
    path.write_bytes(payload)
    decoder = ReplayDecoder(tmp_path / "checkpoint", budget_bytes=32 * 1024**2, max_workers=2)
    try:
        with pytest.raises(TaskReplayError, match="SHA"):
            decoder.submit(descriptor, result.task_id).result(timeout=20)
    finally:
        decoder.close()
    assert all(process.poll() is not None for process in decoder._processes)


def test_replay_child_exit_does_not_mask_failure_during_close(tmp_path):
    from recipe.common.core.errors import DataInvariantError
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    source, tasks, results = _prepare(tmp_path, (1,))
    result = next(iter(results.values()))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    decoder = ReplayDecoder(tmp_path / "checkpoint", budget_bytes=32 * 1024**2, max_workers=2)
    try:
        decoder.submit(descriptor, result.task_id).result(timeout=20)
        for process in decoder._processes:
            process.kill()
            process.wait(timeout=5)
        with pytest.raises((BrokenPipeError, DataInvariantError)):
            decoder.submit(descriptor, result.task_id).result(timeout=10)
    finally:
        decoder.close()
    assert all(process.poll() is not None for process in decoder._processes)


def test_fresh_starts_no_replay_children_and_keeps_two_transfers_two_commits(
    tmp_path, monkeypatch, runtime_boundary
):

    from recipe.govern.pipeline import distributed_result_runtime as runtime
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    source, tasks, results = _prepare(tmp_path, (4,))
    transfer_gate, commit_gate = Barrier(2), Barrier(2)
    lock = Lock()
    active = {"transfer": 0, "commit": 0}
    peak = dict(active)
    decoders = []

    class TrackingDecoder(ReplayDecoder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            decoders.append(self)

        def submit(self, *args, **kwargs):
            pytest.fail("fresh run must not submit replay work")

    def overlap(kind, gate):
        with lock:
            active[kind] += 1
            peak[kind] = max(peak[kind], active[kind])
        try:
            gate.wait(timeout=5)
        finally:
            with lock:
                active[kind] -= 1

    staged = {
        task_id: _staged(tmp_path, result, before_read=lambda: overlap("transfer", transfer_gate))
        for task_id, result in results.items()
    }

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            for task in pending:
                inbox.task_admitted(1, dataset)
                assert inbox.try_receive(staged[task.task_id])
            inbox.complete_dataset(dataset).result(timeout=10)
        return SimpleNamespace()

    monkeypatch.setattr(runtime, "ReplayDecoder", TrackingDecoder)
    runner = _runner(tmp_path, source, execute, commit=lambda _: overlap("commit", commit_gate))
    try:
        _, accounting, count = runner.run()
        assert count == 4
        assert accounting.verify_complete().processed_episodes == 4
        assert peak == {"transfer": 2, "commit": 2}
        assert decoders[0]._processes == []
        assert runner.processing_diagnostics["reserved_bytes"] == 0
        assert runner.processing_diagnostics["inflight_tasks"] == 0
    finally:
        runner.accounting.close()


def test_mixed_live_can_finish_while_one_replay_future_remains_blocked(
    tmp_path, monkeypatch, runtime_boundary
):
    from concurrent.futures import Future

    from recipe.govern.pipeline import distributed_result_runtime as runtime
    from recipe.govern.pipeline.replay_decoder import DecodedReplay

    source, tasks, results = _prepare(tmp_path, (2,))
    restored, live = next(iter(tasks.values()))
    descriptor = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run").write(
        (results[restored.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    replay = Future()
    live_ingested = Event()
    staged = _staged(tmp_path, results[live.task_id])

    class BlockedDecoder:
        workspace_factor = 1

        def __init__(self, *args, **kwargs):
            pass

        def submit(self, *args, **kwargs):
            return replay

        def close(self):
            pass

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            assert list(pending) == [live]
            inbox.task_admitted(1, dataset)
            assert inbox.try_receive(staged)
            assert live_ingested.wait(5), "live was blocked by an unrelated replay future"
            replay.set_result(DecodedReplay(results[restored.task_id], 1024**2, 0, 1024**2))
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    def ingest(result):
        if result.task_id == live.task_id:
            assert not replay.done()
            live_ingested.set()
        return True

    monkeypatch.setattr(runtime, "ReplayDecoder", BlockedDecoder)
    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [
            descriptor.to_dict() if task_id == restored.task_id else None for task_id in ids
        ],
        on_result=ingest,
    )
    try:
        _, accounting, _ = runner.run()
        snapshot = accounting.verify_complete()
        assert snapshot.restored_episodes == snapshot.processed_episodes == 1
        assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("later replay failed"),
        OSError(11, "later replay failed"),
        MemoryError("later replay failed"),
    ],
)
def test_later_replay_failure_is_detected_without_waiting_for_first_decode(
    tmp_path, monkeypatch, runtime_boundary, failure
):
    from concurrent.futures import Future

    from recipe.govern.pipeline import distributed_result_runtime as runtime
    from recipe.govern.pipeline.replay_decoder import DecodedReplay

    source, tasks, results = _prepare(tmp_path, (2,))
    first, second = next(iter(tasks.values()))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptors = {
        task_id: files.write(
            (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        ).to_dict()
        for task_id, result in results.items()
    }
    first_job = Future()
    later_failed = Event()
    cancelled = Event()
    fail_states = []
    original_fail = runtime.ResultHandoff.fail

    def fail(inbox, error):
        fail_states.append(first_job.done())
        cancelled.set()
        return original_fail(inbox, error)

    class FailingDecoder:
        workspace_factor = 1

        def __init__(self, *args, **kwargs):
            pass

        def submit(self, descriptor, task_id, *, budget_bytes=None):
            if task_id == first.task_id:
                return first_job
            future = Future()
            future.set_exception(failure)
            later_failed.set()
            return future

        def close(self):
            pass

    def release_first_only_if_failure_was_not_collected():
        assert later_failed.wait(5)
        if not cancelled.wait(0.3):
            first_job.set_result(DecodedReplay(results[first.task_id], 1024**2, 0, 1024**2))

    watchdog = Thread(target=release_first_only_if_failure_was_not_collected)
    watchdog.start()

    def execute(_plan, **kwargs):
        for dataset, pending in kwargs["datasets"]:
            assert kwargs["result_receiver"].dataset_admitted(dataset)
            assert not list(pending)
            kwargs["result_receiver"].complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    monkeypatch.setattr(runtime, "ReplayDecoder", FailingDecoder)
    monkeypatch.setattr(runtime.ResultHandoff, "fail", fail)
    runner = _runner(
        tmp_path, source, execute, lookup=lambda ids: [descriptors[task_id] for task_id in ids]
    )
    try:
        with pytest.raises(type(failure), match="later replay failed"):
            runner.run()
        assert fail_states == [False], "later failure was hidden until the earlier decode completed"
    finally:
        watchdog.join(timeout=5)
        runner.accounting.close()


def test_fitting_live_result_bypasses_waiting_descriptor(tmp_path, runtime_boundary):
    from dataclasses import replace

    source, tasks_by_dataset, results = _prepare(tmp_path, (3,))
    tasks = next(iter(tasks_by_dataset.values()))
    release_first = Event()
    seen = []
    staged = [
        replace(
            _staged(
                tmp_path,
                results[task.task_id],
                before_read=(lambda: release_first.wait(3)) if i == 0 else lambda: None,
            ),
            raw_bytes=350000 if i == 1 else 200000,
        )
        for i, task in enumerate(tasks)
    ]

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            assert list(pending) == list(tasks)
            for item in staged:
                inbox.task_admitted(1, dataset)
                assert inbox.try_receive(item)
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    def consume(result):
        seen.append(result.task_id)
        if result.task_id == tasks[2].task_id:
            release_first.set()
        return True

    runner = _runner(tmp_path, source, execute, on_result=consume)
    runner.budget_bytes = 2 * 1024**2
    try:
        runner.run()
        assert seen[0] == tasks[2].task_id
        assert set(seen) == {task.task_id for task in tasks}
        assert runner.processing_diagnostics["processing_capacity_waits"] > 0
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
    finally:
        release_first.set()
        runner.accounting.close()


def test_replay_child_returns_capacity_without_allocating_parent_payload(tmp_path):
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    _, _, results = _prepare(tmp_path, (1,))
    result = next(iter(results.values()))
    descriptor = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run").write(
        (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    decoder = ReplayDecoder(tmp_path / "checkpoint", budget_bytes=32 * 1024**2, max_workers=2)
    try:
        reply = decoder.submit(descriptor, result.task_id, budget_bytes=1024).result(timeout=20)
        assert reply.result is None and reply.required_bytes > 1024
        reply = decoder.submit(descriptor, result.task_id, budget_bytes=16 * 1024**2).result(
            timeout=20
        )
        assert reply.result.task_id == result.task_id
    finally:
        decoder.close()


def test_shared_control_occupancy_uses_serial_replay_when_parallel_copies_do_not_fit(
    tmp_path, monkeypatch, runtime_boundary
):
    from recipe.govern.pipeline import distributed_result_runtime as runtime

    source, _, results = _prepare(tmp_path, (8,))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptors = {
        task_id: files.write(
            (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        ).to_dict()
        for task_id, result in results.items()
    }
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", lambda *args: 280000)
    monkeypatch.setattr(runtime.ReplayDecoder, "workspace_factor", 2)
    produced = Event()
    seen = []

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            assert list(pending) == []
            produced.set()
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptors[task_id] for task_id in ids],
        on_result=lambda result: seen.append(result.task_id),
    )
    runner.budget_bytes = 600000
    runner.on_progress = lambda: produced.wait(3)
    try:
        runner.run()
        assert set(seen) == set(results)
        assert runner.processing_diagnostics["processing_capacity_waits"] > 0
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
    finally:
        runner.accounting.close()


def test_replay_descriptor_wait_flushes_retained_ingestion_without_ready_results(
    tmp_path, monkeypatch, runtime_boundary
):
    import json
    import time
    from concurrent.futures import Future

    from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY
    from recipe.govern.pipeline import distributed_result_runtime as runtime
    from recipe.govern.pipeline.replay_decoder import DecodedReplay

    source, tasks, results = _prepare(tmp_path, (2,))
    first, second = next(iter(tasks.values()))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    a = files.write(
        (results[first.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    b = files.write(tuple(results.values()), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    assert len(json.dumps(b.to_dict())) > len(json.dumps(a.to_dict()))
    budget = 1024**2
    dataset = source.manifests[0].dataset_id
    notice = 4096 + len(dataset.encode()) * 8
    descriptor_fee = 4096 + 8 * len(json.dumps(a.to_dict()).encode())
    ingested = Event()
    flushes = []
    seen = []
    lookup_count = 0

    class Decoder:
        workspace_factor = 1

        def __init__(self, *args, **kwargs):
            pass

        def submit(self, descriptor, task_id, **kwargs):
            job = Future()
            required = budget - notice - descriptor_fee - 1 if task_id == first.task_id else 1000
            job.set_result(DecodedReplay(results[task_id], required, 0, required))
            return job

        def close(self):
            pass

    monkeypatch.setattr(runtime, "ReplayDecoder", Decoder)
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", lambda *args: 1000)

    def settled(_dataset):
        nonlocal lookup_count
        lookup_count += 1
        if lookup_count == 2:
            assert ingested.wait(3)
        return False

    def consume(result):
        seen.append(result.task_id)
        ingested.set()
        return False

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        deadline = time.monotonic() + 3
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            for item in pending:
                assert item is DATASET_BOUNDARY
                if time.monotonic() > deadline:
                    raise TimeoutError("retained ingestion stranded replay descriptor admission")
                inbox.wait_for_progress()
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [a.to_dict() if i == first.task_id else b.to_dict() for i in ids],
        on_result=consume,
    )
    runner.budget_bytes = budget
    runner.settled_datasets = settled
    runner.on_ingestion_flush = lambda: flushes.append(True)
    try:
        runner.run()
        assert seen == [first.task_id, second.task_id]
        assert flushes
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("fits_with_half_batch", [True, False])
def test_replay_between_two_recomputed_batch_inputs_can_drain(
    tmp_path, monkeypatch, runtime_boundary, fits_with_half_batch
):
    import time

    from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY

    source, tasks_by_dataset, results = _prepare(tmp_path, (3,))
    tasks = next(iter(tasks_by_dataset.values()))
    first, replay, last = tasks
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write(
        (results[replay.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    seen = []
    staged = {task.task_id: _staged(tmp_path, results[task.task_id]) for task in (first, last)}
    live_workspace = max(4 * item.raw_bytes + 6 * item.encoded_bytes for item in staged.values())
    notice = 4096 + 8 * len(source.manifests[0].dataset_id.encode())
    budget = 2 * (64 * 1024 + 9) + live_workspace + 2 * notice
    if fits_with_half_batch:
        replay_workspace = live_workspace + 50000
    else:
        import json

        descriptor_fee = 4096 + 8 * len(json.dumps(descriptor.to_dict()).encode())
        replay_workspace = budget - notice - descriptor_fee - 1
        assert replay_workspace + notice + descriptor_fee <= budget
        assert replay_workspace + notice + descriptor_fee + 64 * 1024 + 9 > budget
    monkeypatch.setattr(
        ResultMemoryEstimator, "estimate_input_workspace", lambda *args: live_workspace
    )
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", lambda *args: replay_workspace)

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        inbox.configure_source_batches((("batch", 2),))
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            batch = []
            for item in pending:
                if item is DATASET_BOUNDARY:
                    inbox.wait_for_progress()
                    continue
                while not inbox.task_payload_admitted(item.task_id, 1, dataset, 1):
                    inbox.wait_for_progress()
                batch.append(item)
                if len(batch) == 2:
                    for task in batch:
                        assert inbox.try_receive(staged[task.task_id])
            assert len(batch) == 2
            inbox.complete_dataset(dataset).result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptor.to_dict() if key == replay.task_id else None for key in ids],
        on_result=lambda result: seen.append(result.task_id),
    )
    runner.budget_bytes = budget
    started = time.monotonic()

    def poll():
        if time.monotonic() - started > 3:
            raise TimeoutError("replay blocked the second recomputed batch input")

    runner.on_progress = poll
    try:
        runner.run()
        assert set(seen) == set(results)
        assert runner.processing_diagnostics["replay_admission_deferrals"] > 0
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("scenario", ["later_fits", "delayed_publication", "none_fit"])
def test_deferred_replay_sweeps_past_other_dataset_notice_with_actual_estimates(
    tmp_path, runtime_boundary, scenario
):
    import json
    import time
    from dataclasses import replace

    import ray

    source, tasks_by_dataset, results = _prepare(tmp_path, (2, 2))
    a, b = [tasks_by_dataset[key] for key in sorted(tasks_by_dataset)]
    live_tasks, replay_tasks = (a[0], b[0]), (a[1], b[1])
    for task, width in zip(
        replay_tasks, (20000, 20000 if scenario == "none_fit" else 19500), strict=True
    ):
        original = results[task.task_id]
        results[task.task_id] = replace(
            original, rows=(replace(original.rows[0], task_names=("x" * width,)),)
        )
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptors = {
        task.task_id: files.write(
            (results[task.task_id],), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        )
        for task in replay_tasks
    }
    staged = {task.task_id: _staged(tmp_path, results[task.task_id]) for task in live_tasks}
    first = descriptors[a[1].task_id]
    notice = 4096 + 8 * len(source.manifests[0].dataset_id.encode())
    descriptor_fee = 4096 + 8 * len(json.dumps(first.to_dict()).encode())
    budget = files.estimate_task_workspace(first, a[1].task_id) + notice + descriptor_fee + 1
    payload_sizes = {task.task_id: len(ray.cloudpickle.dumps(task)) for task in live_tasks}
    seen, publications = [], []
    polls = {}

    def publish(dataset, fail):
        if scenario != "delayed_publication":
            publications.append(dataset)
            return None

        def poll_publication():
            polls[dataset] = polls.get(dataset, 0) + 1
            if polls[dataset] < 4:
                return False
            publications.append(dataset)
            return True

        return poll_publication

    def execute(_plan, **kwargs):
        box = kwargs["result_receiver"]
        box.configure_source_batches((("batch", 2),))
        batch, datasets = [], []
        for dataset, pending in kwargs["datasets"]:
            assert box.dataset_admitted(dataset)
            datasets.append(dataset)
            for task in pending:
                assert box.task_payload_admitted(
                    task.task_id, 1, dataset, payload_sizes[task.task_id]
                )
                batch.append(task)
        assert len(batch) == 2
        for task in batch:
            assert box.try_receive(staged[task.task_id])
        futures = [box.complete_dataset(dataset) for dataset in datasets]
        for future in futures:
            future.result(timeout=3)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [
            descriptors[key].to_dict() if key in descriptors else None for key in ids
        ],
        on_result=lambda result: seen.append(result.task_id),
        on_complete=publish,
    )
    runner.budget_bytes = budget
    started = time.monotonic()

    def poll():
        if time.monotonic() - started > 3:
            raise TimeoutError("deferred replay head prevented a later fitting Dataset")

    runner.on_progress = poll
    try:
        if scenario == "none_fit":
            from recipe.common.core.errors import DataInvariantError

            with pytest.raises(DataInvariantError, match="consumption window cannot fit"):
                runner.run()
            assert set(seen) == {task.task_id for task in live_tasks}
            assert not publications
            assert runner.processing_diagnostics["cancelled"]
            assert runner.processing_diagnostics["total_reserved_bytes"] == 0
            return
        runner.run()
        assert set(seen) == set(results)
        assert seen.index(b[1].task_id) < seen.index(a[1].task_id)
        assert publications == [source.manifests[1].dataset_id, source.manifests[0].dataset_id]
        assert runner.processing_diagnostics["replay_admission_deferrals"] == 2
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize(
    "failure", [None, "transfer", "validation", "release", "annotation", "proof", "commit"]
)
def test_durable_inputs_precede_task_commit_and_release_budget(
    tmp_path, monkeypatch, runtime_boundary, failure
):
    import threading

    from recipe.govern.pipeline import shard_checkpoint_runtime as runtime

    source, tasks, results = _prepare(tmp_path, (2,))
    manifest = source.manifests[0]
    events = []
    inboxes = []
    staged = {
        task.task_id: _staged(tmp_path, results[task.task_id])
        for task in tasks[manifest.dataset_id]
    }
    original_import = ResultShardFiles.import_blocks
    original_validate = runtime._validate_result

    def imported(self, descriptor, blocks):
        if failure == "transfer":
            raise RuntimeError("checkpoint import interrupted")
        original_import(self, descriptor, blocks)
        events.append(("checkpoint-durable", descriptor.tasks[0].task_id))

    def validated(task, result, manifest):
        original_validate(task, result, manifest)
        if failure == "validation":
            raise RuntimeError("result validation interrupted")
        events.append(("validated", task.task_id))

    def release(task_id):
        assert ("checkpoint-durable", task_id) in events
        assert ("validated", task_id) in events
        assert ("governance", task_id) not in events
        assert inboxes[0].snapshot()["reserved_bytes"] > 0
        if failure == "release":
            raise RuntimeError("node release interrupted")
        events.append(("node-released", task_id))

    for task_id, reference in staged.items():
        reference.object.release = lambda cancelled, task_id=task_id: release(task_id)
    monkeypatch.setattr(ResultShardFiles, "import_blocks", imported)
    monkeypatch.setattr(runtime, "_validate_result", validated)
    proof = {"schema_version": "sqlite-publication-inputs/v1", "digest": "c" * 64}

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        inboxes.append(inbox)
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            for task in pending:
                inbox.task_admitted(1, dataset)
                assert inbox.try_receive(staged[task.task_id])
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    def ingest(result):
        assert ("node-released", result.task_id) in events
        events.append(("ingest-thread", threading.get_ident()))
        events.append(("governance", result.task_id))
        return False

    def flush():
        if failure == "annotation":
            raise RuntimeError("annotation input write interrupted")
        events.append(("annotation-durable", None))

    def commit(descriptor, capabilities):
        task_id = descriptor["tasks"][0]["task_id"]
        assert ("governance", task_id) in events
        assert ("annotation-durable", None) in events
        assert capabilities == {task_id: proof}
        if failure == "commit":
            raise RuntimeError("LMDB commit interrupted")
        events.append(("commit", task_id))

    def inputs(task, manifest):
        assert ("governance", task.task_id) in events
        assert ("annotation-durable", None) in events
        assert ("ingest-thread", threading.get_ident()) in events
        if failure == "proof":
            raise RuntimeError("publication proof interrupted")
        return proof

    runner = _runner(tmp_path, source, execute, on_result=ingest, commit=commit)
    runner.persisted_inputs = inputs
    runner.on_ingestion_flush = flush
    try:
        if failure:
            with pytest.raises(RuntimeError, match="interrupted"):
                runner.run()
            assert not any(event[0] == "commit" for event in events)
            if failure in {"transfer", "validation", "release"}:
                assert not any(event[0] == "node-released" for event in events)
        else:
            runner.run()
            assert sum(event[0] == "commit" for event in events) == 2
        assert runner.processing_diagnostics["reserved_bytes"] == 0
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
    finally:
        runner.accounting.close()


def test_sql_inputs_are_checked_in_the_bounded_consumer_without_checkpoint_decode(
    tmp_path, monkeypatch, runtime_boundary
):
    from recipe.govern.pipeline import distributed_result_runtime as module

    source, tasks, results = _prepare(tmp_path, (2,))
    manifest = source.manifests[0]
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write(
        tuple(results.values()), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    proof = {
        "schema_version": "sqlite-publication-inputs/v2",
        "files": {"governance/index.sqlite3": "0:" + "c" * 32},
    }
    inboxes, checks = [], []

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        inboxes.append(inbox)
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            assert list(pending) == []
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    def no_decode(*args, **kwargs):
        pytest.fail("SQL input reuse decoded or reingested a Task")

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptor.to_dict()] * len(ids),
        on_result=no_decode,
    )
    runner.actor.lookup_local_inputs.remote = lambda ids: [proof] * len(ids)

    def checked(task, manifest):
        assert inboxes[0].snapshot()["reserved_bytes"] > 0
        checks.append(task.task_id)
        return proof

    runner.persisted_inputs = checked
    import pyarrow.parquet as pq

    monkeypatch.setattr(ResultShardFiles, "iter_results", no_decode)
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", no_decode)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", no_decode)
    monkeypatch.setattr(module.ReplayDecoder, "submit", no_decode)
    try:
        runner.run()
        assert set(checks) == {task.task_id for task in tasks[manifest.dataset_id]}
        assert runner.processing_diagnostics["sqlite_reused_tasks"] == 2
        assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


def test_sql_miss_expands_replay_workspace_only_once(tmp_path, monkeypatch, runtime_boundary):
    from collections import Counter

    source, tasks, results = _prepare(tmp_path, (2,))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write(
        tuple(results.values()), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    proof = {"schema_version": "sqlite-publication-inputs/v1", "digest": "c" * 64}
    ingested = set()
    estimates = Counter()
    original = ResultShardFiles.estimate_task_workspace

    def measured(self, descriptor, task_id):
        estimates[task_id] += 1
        return original(self, descriptor, task_id)

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            assert list(pending) == []
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptor.to_dict()] * len(ids),
        on_result=lambda result: ingested.add(result.task_id),
        commit=lambda descriptor, capabilities: None,
    )
    runner.actor.lookup_local_inputs.remote = lambda ids: [proof] * len(ids)
    runner.persisted_inputs = lambda task, manifest: proof if task.task_id in ingested else None
    runner.on_ingestion_flush = lambda: None
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", measured)
    try:
        runner.run()
        expected = {task.task_id for group in tasks.values() for task in group}
        assert estimates == dict.fromkeys(expected, 1)
        assert ingested == expected
        assert runner.processing_diagnostics["sqlite_reused_tasks"] == 0
        assert runner.processing_diagnostics["replay_decoded_tasks"] == 2
        assert runner.processing_diagnostics["reserved_bytes"] == 0
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("proof_entries", [0, 200, 400])
def test_sql_proof_admission_falls_back_to_checkpoint_under_original_small_budget(
    tmp_path, monkeypatch, runtime_boundary, proof_entries
):
    from collections import Counter

    source, tasks, results = _prepare(tmp_path, (2,))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptor = files.write(
        tuple(results.values()), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    proof = {
        "schema_version": "sqlite-publication-inputs/v2",
        "files": {f"governance/input-{i}.sqlite3": "0:" + "c" * 32 for i in range(proof_entries)},
    }
    ingested, checks, estimates = set(), [], Counter()
    original = ResultShardFiles.estimate_task_workspace

    def measured(self, descriptor, task_id):
        estimates[task_id] += 1
        return original(self, descriptor, task_id)

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        for dataset, pending in kwargs["datasets"]:
            assert inbox.dataset_admitted(dataset)
            assert list(pending) == []
            inbox.complete_dataset(dataset).result(timeout=5)
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptor.to_dict()] * len(ids),
        on_result=lambda result: ingested.add(result.task_id),
        commit=lambda *args: None,
    )
    runner.budget_bytes = 180_000
    runner.actor.lookup_local_inputs.remote = lambda ids: (
        [proof if proof_entries else None] * len(ids)
    )

    def persisted(task, manifest):
        checks.append(task.task_id)
        assert task.task_id in ingested, "SQL check should be bypassed before checkpoint decode"
        return proof

    runner.persisted_inputs = persisted
    runner.on_ingestion_flush = lambda: None
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", measured)
    try:
        runner.run()
        expected = {task.task_id for group in tasks.values() for task in group}
        assert ingested == expected
        assert estimates == dict.fromkeys(expected, 1)
        assert set(checks) == expected
        assert runner.processing_diagnostics["replay_decoded_tasks"] == 2
        assert runner.processing_diagnostics["sqlite_reused_tasks"] == 0
        assert runner.processing_diagnostics["reserved_bytes"] == 0
        assert runner.processing_diagnostics["peak_reserved_bytes"] <= 180_000
    finally:
        runner.accounting.close()


@pytest.mark.parametrize("proof_entries", [0, 200, 400])
def test_deferred_replay_releases_unadmitted_workspace_estimates(
    tmp_path, monkeypatch, runtime_boundary, proof_entries
):
    source, tasks, results = _prepare(tmp_path, (64,))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="test-run")
    descriptors = {
        task_id: files.write(
            (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        ).to_dict()
        for task_id, result in results.items()
    }
    proof = {
        "schema_version": "sqlite-publication-inputs/v2",
        "files": {f"governance/input-{i}.sqlite3": "0:" + "c" * 32 for i in range(proof_entries)},
    }
    enumerated = Event()
    inboxes, lifetimes, consumed = [], [], set()
    original = ResultShardFiles.estimate_task_workspace

    class Lifetime:
        pass

    class Workspace(int):
        pass

    def measured(self, descriptor, task_id):
        value = Workspace(original(self, descriptor, task_id))
        value.lifetime = Lifetime()
        lifetimes.append(weakref.ref(value.lifetime))
        return value

    def execute(_plan, **kwargs):
        inbox = kwargs["result_receiver"]
        inboxes.append(inbox)
        try:
            for dataset, pending in kwargs["datasets"]:
                assert inbox.dataset_admitted(dataset)
                assert list(pending) == []
                enumerated.set()
                inbox.complete_dataset(dataset).result(timeout=10)
        finally:
            enumerated.set()
        return SimpleNamespace()

    runner = _runner(
        tmp_path,
        source,
        execute,
        lookup=lambda ids: [descriptors[task_id] for task_id in ids],
        on_result=lambda result: consumed.add(result.task_id),
        commit=lambda *args: None,
    )
    runner.budget_bytes = 180_000
    if proof_entries:
        runner.actor.lookup_local_inputs.remote = lambda ids: [proof] * len(ids)

        def persisted(task, manifest):
            assert task.task_id in consumed
            return proof

        runner.persisted_inputs = persisted
        runner.on_ingestion_flush = lambda: None
    checked = False

    def pause_consumer():
        nonlocal checked
        if checked:
            return
        assert enumerated.wait(10)
        gc.collect()
        admitted = inboxes[0].snapshot()["restored_tasks"]
        assert 0 < admitted < len(results)
        assert sum(ref() is not None for ref in lifetimes) <= admitted
        checked = True

    runner.on_progress = pause_consumer
    monkeypatch.setattr(ResultShardFiles, "estimate_task_workspace", measured)
    try:
        runner.run()
        assert checked
        assert consumed == {task.task_id for group in tasks.values() for task in group}
        assert runner.processing_diagnostics["replay_admission_deferrals"] > 0
        assert runner.processing_diagnostics["peak_total_reserved_bytes"] <= runner.budget_bytes
        assert runner.processing_diagnostics["total_reserved_bytes"] == 0
        gc.collect()
        assert all(ref() is None for ref in lifetimes)
    finally:
        runner.accounting.close()
