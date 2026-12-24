from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.unit.govern.pipeline.multipass.test_converge_runtime import _provider, _ThresholdConverge

from recipe.common.core import DataInvariantError, DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import PosixArtifactStore, StorageRole, StorageScope
from recipe.common.storage._io import compute_file_identity
from recipe.govern.pipeline.multipass.converge_execution import ConvergeExecutionContext
from recipe.govern.pipeline.multipass.ray_converge import (
    RayConvergeWorkerExecutor,
    _compute_node,
    _DatasetWorker,
    _SpoolSource,
    _SpoolState,
    _TransferredStore,
    _WorkerClaimGuard,
)
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.task_plan_store import task_to_dict


def _worker(tmp_path: Path, operation: Any) -> _DatasetWorker:
    provider = _provider(tmp_path)
    context = ConvergeExecutionContext(
        "run-1",
        "cv1",
        DatasetManifest("lerobot_v2.1", "file:///source", "file:///source/meta"),
        tmp_path / "scratch",
    )
    worker = _DatasetWorker(operation, context, provider.manifest, False)
    for shard in provider.manifest.shards:
        worker.append_records(
            shard.logical_shard_id,
            shard.logical_shard_id,
            0,
            [(dict(record), pos, {}) for pos, record in enumerate(provider.iter_records(shard))],
        )
    return worker


def test_task_transport_preserves_frozen_reference_without_repeating_dataset(tmp_path):
    worker = _worker(tmp_path, _ThresholdConverge())
    try:
        manifest = worker.context.dataset
        ref = EpisodeRef.from_source(
            SourceRef(
                manifest.format_name,
                manifest.dataset_uri,
                "0",
                0,
                media_refs=(("videos/0.mp4", "etag", 7, "a" * 64),),
            )
        )
        task = EpisodeRefTask.from_refs((ref,))
        worker.append_tasks(0, [task_to_dict(task, manifest=manifest)])
        source = _SpoolSource(worker.connection, manifest)
        assert tuple(source.iter_dataset_tasks(manifest)) == (task,)
        with pytest.raises(DataInvariantError):
            tuple(
                source.iter_dataset_tasks(
                    DatasetManifest("lerobot_v2.1", "file:///other", "file:///other/meta")
                )
            )
    finally:
        worker.close()


@pytest.mark.parametrize("corrupt", [None, "identity", "coverage"])
def test_source_state_binding_uses_committed_media_without_source_stat(tmp_path, corrupt):
    worker = _worker(tmp_path, _ThresholdConverge())
    try:
        manifest = worker.context.dataset
        ref = EpisodeRef.from_source(SourceRef(manifest.format_name, manifest.dataset_uri, "0", 0))
        task = EpisodeRefTask.from_refs((ref,))
        worker.append_tasks(0, [task_to_dict(task, manifest=manifest)])
        state = {
            "schema_version": "2",
            "source_media": {"left": {"location": {"uri": "file:///left"}}},
        }
        worker.append_records(
            "source",
            task.task_id,
            0,
            [
                (
                    {"episode_uid": "other" if corrupt == "identity" else ref.episode_uid},
                    0,
                    state,
                )
            ],
        )
        if corrupt == "coverage":
            worker.append_records(
                "source", task.task_id, 1, [({"episode_uid": ref.episode_uid}, 1, state)]
            )
        source = _SpoolSource(worker.connection, manifest)
        if corrupt:
            with pytest.raises((DataInvariantError, ValueError)):
                list(worker._source_states(source))
        else:
            assert list(worker._source_states(source)) == [(ref, state)]
            assert ref.source_ref.media_refs == ()
    finally:
        worker.close()


def test_source_state_binding_preserves_explicit_positions_across_row_reordering(tmp_path):
    worker = _worker(tmp_path, _ThresholdConverge())
    try:
        manifest = worker.context.dataset
        refs = tuple(
            EpisodeRef.from_source(SourceRef(manifest.format_name, manifest.dataset_uri, str(i), i))
            for i in range(2)
        )
        task = EpisodeRefTask.from_refs(refs)
        worker.append_tasks(0, [task_to_dict(task, manifest=manifest)])
        states = tuple({"source_media": {"main": f"file:///{i}.mp4"}} for i in range(2))
        worker.append_records(
            "source",
            task.task_id,
            0,
            [
                ({"episode_uid": refs[0].episode_uid}, 1, states[1]),
                ({"episode_uid": refs[1].episode_uid}, 0, states[0]),
            ],
        )
        source = _SpoolSource(worker.connection, manifest)
        assert list(worker._source_states(source)) == list(zip(refs, states, strict=True))
        assert list(_SpoolState(worker.connection).iter_terminal_states(task.task_id)) == list(
            enumerate(states)
        )
    finally:
        worker.close()


def test_worker_streams_canonical_decisions_and_refuses_incomplete_commit(tmp_path, monkeypatch):
    class Publisher(_ThresholdConverge):
        def publish_dataset(self, context):
            raise AssertionError("incomplete control facts must prevent publication")

    worker = _worker(tmp_path, Publisher())
    monkeypatch.setattr(worker, "node_id", lambda: "test-node")
    try:
        worker.run()
        records = worker.next_decisions()
        assert [record["decision"] for record in records] == ["keep", "drop", "keep"]
        assert worker.next_decisions() == []
        assert not (worker.root / "decisions.jsonl").exists()
        assert worker.next_decisions() == []
        from recipe.govern.pipeline.multipass.models import DecisionRecord

        store = CommittedControlStore(tmp_path / "committed")
        manifest = store.commit_decisions(
            run_id="run-1",
            segment="cv1",
            dataset_catalog_digest="catalog",
            episode_index_manifest_digest="index",
            records=[DecisionRecord.from_dict(record) for record in records],
            shard_size=2,
        )
        worker.append_file(
            "committed-decisions/manifest.json", (store.root / "manifest.json").read_bytes()
        )
        with pytest.raises(DataInvariantError, match="not committed"):
            worker.publish(manifest, None)
    finally:
        worker.close()


def test_transferred_artifact_preserves_original_reference_and_verifies_content(tmp_path):
    original = PosixArtifactStore(
        tmp_path / "original", create=True, scope=StorageScope.CLUSTER_SHARED
    )
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"status": "filtered", "topk": [0.94]}))
    ref = original.commit_file(
        source,
        original.resolve("final.json", role=StorageRole.ARTIFACT),
        compute_file_identity(source),
    )
    worker = _worker(tmp_path / "input", _ThresholdConverge())
    try:
        worker.append_file("copy.json", source.read_bytes())
        worker.finish_file("copy.json", ref, ref.size_bytes, ref.sha256)
        phase = _DatasetWorker(*worker.phase_input())
        try:
            assert _TransferredStore(phase.root, phase.refs).verify(ref).valid
        finally:
            phase.close(remove_scratch=False)
        transferred = _TransferredStore(worker.root, worker.refs)
        assert transferred.verify(ref).valid
        with transferred.open_reader(ref.location, expected_version=ref.version) as stream:
            assert json.load(stream)["status"] == "filtered"
        mapped = transferred.parse_location(ref.location.uri, role=StorageRole.ARTIFACT)
        with transferred.open_reader(mapped) as stream:
            assert json.load(stream)["topk"] == [0.94]
        with pytest.raises(DataInvariantError, match="content identity"):
            worker.finish_file("copy.json", ref, ref.size_bytes + 1, ref.sha256)
    finally:
        worker.close()


def test_worker_compute_node_excludes_zero_cpu_head():
    nodes = [
        {"NodeID": "head", "Alive": True, "Resources": {"CPU": 0}},
        {"NodeID": "dead", "Alive": False, "Resources": {"CPU": 8}},
        {"NodeID": "worker", "Alive": True, "Resources": {"CPU": 1}},
    ]
    assert _compute_node(nodes, "dataset") == "worker"
    with pytest.raises(RuntimeError, match="live CPU Worker"):
        _compute_node(nodes[:2], "dataset")


@pytest.mark.parametrize("fail", [False, True])
def test_compute_phase_exposes_info_logs_and_restores_handlers(tmp_path, monkeypatch, capsys, fail):
    import logging

    from recipe.govern.pipeline.multipass.ray_converge import _run_phase

    worker = _worker(tmp_path, _ThresholdConverge())
    logger = logging.getLogger("recipe")
    before = logger.level, logger.propagate, tuple(logger.handlers), tuple(logger.filters)

    def run(self):
        logging.getLogger("recipe.any_component").info("phase metrics requests=4")
        if fail:
            raise DataInvariantError("phase failed")
        return {"done": True}

    monkeypatch.setattr(_DatasetWorker, "run", run)
    try:
        if fail:
            with pytest.raises(DataInvariantError, match="phase failed"):
                _run_phase(worker.phase_input(), "run", ())
        else:
            assert _run_phase(worker.phase_input(), "run", ()) == {"done": True}
        assert "phase metrics requests=4" in capsys.readouterr().err
        rows = [
            json.loads(line)
            for line in (worker.root / "operational.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 1
        assert rows[0]["run_id"] == "run-1"
        assert rows[0]["stage_name"] == "cv1"
        assert before == (
            logger.level,
            logger.propagate,
            tuple(logger.handlers),
            tuple(logger.filters),
        )
    finally:
        worker.close()


def test_worker_write_guard_rejects_expired_and_replaced_owner(tmp_path):
    import time

    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    location = store.resolve("claim.json", role=StorageRole.RUN_METADATA)
    version = store.write_control_record(
        location,
        json.dumps(
            {
                "owner": "original",
                "expires": time.time() + 100,
            }
        ).encode(),
        expected_version=None,
    )
    guard = _WorkerClaimGuard(None, None, "workspace", store.root_uri, "claim.json", "original")
    guard()
    version = store.write_control_record(
        location,
        json.dumps(
            {
                "owner": "new",
                "expires": time.time() + 100,
            }
        ).encode(),
        expected_version=version,
    )
    with pytest.raises(DataInvariantError, match="ownership was lost"):
        guard()
    store.write_control_record(
        location,
        json.dumps(
            {
                "owner": "original",
                "expires": time.time() - 1,
            }
        ).encode(),
        expected_version=version,
    )
    with pytest.raises(DataInvariantError, match="ownership was lost"):
        guard()


def test_actor_submission_failure_releases_dataset_claim(tmp_path, monkeypatch):
    import ray

    from recipe.common.storage import StoreSet

    provider = _provider(tmp_path)
    context = ConvergeExecutionContext(
        "run-1",
        "cv1",
        DatasetManifest("lerobot_v2.1", "file:///source", "file:///source/meta"),
        tmp_path / "scratch",
    )
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    executor = RayConvergeWorkerExecutor(StoreSet({"workspace": store}))

    class FailedSubmission:
        def options(self, **kwargs):
            return self

        def remote(self, *args):
            raise TypeError("cannot serialize operation")

    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {"NodeID": "a" * 56, "Alive": True, "Resources": {"CPU": 1}},
        ],
    )
    monkeypatch.setattr(ray, "remote", lambda **kwargs: lambda cls: FailedSubmission())
    with pytest.raises(TypeError, match="cannot serialize"):
        executor.execute(_ThresholdConverge(), provider, context).__iter__().__next__()
    executor.close()
    value = json.loads(
        store.read_control_record(
            store.resolve(
                f"converge/claims/{context.dataset.dataset_id}.json",
                role=StorageRole.RUN_METADATA,
            )
        ).payload
    )
    assert value["expires"] == 0
    assert not executor.sessions


def test_failed_input_transfer_closes_owned_scratch_before_killing_actor(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import ray

    from recipe.common.storage import StoreSet

    provider = _provider(tmp_path)
    context = ConvergeExecutionContext(
        "run-1",
        "cv1",
        DatasetManifest("lerobot_v2.1", "file:///source", "file:///meta"),
        tmp_path,
    )
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    executor = RayConvergeWorkerExecutor(StoreSet({"workspace": store}))
    created, killed = [], []

    class Builder:
        def options(self, **kwargs):
            return self

        def remote(self, *args):
            worker = _DatasetWorker(*args)
            created.append(worker)

            def append(*args):
                worker.append_records(*args)
                raise DataInvariantError("input transfer failed after append")

            return SimpleNamespace(
                append_records=SimpleNamespace(remote=append),
                close=SimpleNamespace(remote=worker.close),
            )

    monkeypatch.setattr(ray, "remote", lambda **kwargs: lambda cls: Builder())
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(ray, "kill", lambda actor: killed.append(actor))
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"NodeID": "a" * 56, "Alive": True, "Resources": {"CPU": 1}}]
    )
    with pytest.raises(DataInvariantError, match="after append"):
        next(iter(executor.execute(_ThresholdConverge(), provider, context)))
    executor.close()
    assert len(created) == len(killed) == 1
    assert not created[0].root.exists()
    assert not executor.sessions


def test_close_releases_all_dataset_claims_when_one_actor_close_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import ray

    from recipe.common.storage import StoreSet

    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    executor = RayConvergeWorkerExecutor(StoreSet({"workspace": store}))
    contexts, killed = [], []
    for index in range(2):
        context = ConvergeExecutionContext(
            "run-1",
            "cv1",
            DatasetManifest("lerobot_v2.1", f"file:///source-{index}", f"file:///meta-{index}"),
            tmp_path,
        )
        claim, owned = executor._claim(context)

        def close(fail=index == 0):
            if fail:
                raise RuntimeError("worker cleanup failed")

        actor = SimpleNamespace(close=SimpleNamespace(remote=close))
        executor.sessions[executor._key(context)] = (actor, claim, owned)
        contexts.append(context)
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(ray, "kill", lambda actor: killed.append(actor))
    with pytest.raises(RuntimeError, match="failed to clean 1"):
        executor.close()
    assert not executor.sessions
    assert len(killed) == 2
    for context in contexts:
        record = store.read_control_record(
            store.resolve(
                f"converge/claims/{context.dataset.dataset_id}.json",
                role=StorageRole.RUN_METADATA,
            )
        )
        assert json.loads(record.payload)["expires"] == 0


@pytest.mark.ray
def test_actual_dataset_phases_retain_single_cpu_admission(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    import ray

    if ray.is_initialized():
        pytest.skip("requires an isolated one-CPU cluster")

    class SlowConverge(_ThresholdConverge):
        def converge(self, provider):
            time.sleep(0.2)
            return ()

    provider = _provider(tmp_path)
    ray.init(address="local", num_cpus=1, include_dashboard=False)
    try:
        actors = [
            ray.remote(num_cpus=0)(_DatasetWorker).remote(
                SlowConverge(),
                ConvergeExecutionContext(
                    "cpu-run",
                    "cv1",
                    DatasetManifest("lerobot_v2.1", f"file:///source-{i}", f"file:///index-{i}"),
                    tmp_path,
                ),
                provider.manifest,
                False,
            )
            for i in range(2)
        ]
        ray.get([actor.node_id.remote() for actor in actors])
        from recipe.common.storage import StoreSet

        executor = RayConvergeWorkerExecutor(
            StoreSet({"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)})
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(executor._phase, actor, "run") for actor in actors]
            intervals = [(r.result(timeout=30)) for r in results]
        intervals.sort(key=lambda value: value["started_ns"])
        assert intervals[0]["finished_ns"] <= intervals[1]["started_ns"]
    finally:
        ray.shutdown()
