"""Fresh Worker verification evidence at the Training completion boundary.

The Worker Stage, admission, callback and checkpoint execute in-process; only the
Ray transport is substituted.
"""

from __future__ import annotations

import copy
import json
import os
import pickle
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import pytest
from tests.storage_fakes import FakeOssTransport
from tests.unit.training.test_samples import VIEW, write_sample_dataset

from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionIdentity
from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.core.errors import ContractError
from recipe.common.storage import (
    ArtifactRef,
    StorageRole,
    StorageScope,
    StoreSet,
    VerificationLevel,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.object import ObjectArtifactStore
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.common.storage.verification import ContentVerificationScope
from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY, DatasetTaskAdmission
from recipe.training import sample_runtime as runtime
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_library import finalize_library


class Harness:
    def __init__(self, root, monkeypatch, *, backend="oss", qualified=True, versioned=True):
        self.root = root
        self.stack = ExitStack()
        self.scope = self.stack.enter_context(ContentVerificationScope())
        self.transport = FakeOssTransport(content_version=qualified)
        self.output = (
            ObjectArtifactStore("oss://independent/b", transport=self.transport)
            if backend == "oss"
            else PosixArtifactStore(root / "output", create=True, scope=StorageScope.CLUSTER_SHARED)
        )
        self.backend = backend
        inputs = root / "inputs"
        inputs.mkdir()
        self.stores = StoreSet(
            {
                "inputs": PosixArtifactStore(inputs, scope=StorageScope.CLUSTER_SHARED),
                "output": self.output,
            }
        )
        self.artifacts = TrainingArtifacts(
            self.stores, "output", root / "scratch", verification=self.scope
        )
        self.resources = SimpleNamespace(source_stores=lambda: self.stores)
        self.spec = TrainingSampleSpec.from_dict(
            {
                "use": "full",
                "format": "evo1_pickle_v1",
                "image_size": 224,
                "jpeg_quality": 90,
                "action_horizon": 50,
                "bindings": {
                    "source": {"state": "observation.state", "action": "action", "views": [VIEW]}
                },
            }
        )
        self.jobs = []
        for d in range(2):
            source = inputs / f"dataset-{d}"
            write_sample_dataset(source, count=1, frames=3 + d)
            self.jobs.append(
                {
                    "ordinal": d,
                    "row": {
                        "source_id": "source",
                        "dataset_id": f"dataset-{d}",
                        "episode_uid": f"episode-{d}",
                        "episode_key": "0",
                        "dataset_ordinal": d,
                        "source_order": 0,
                        "frame_count": 3 + d,
                    },
                    "dataset": {
                        "metadata": [{"uri": (source / "meta/tasks.jsonl").as_uri()}],
                        "info": {"total_episodes": 1, "total_frames": 3 + d},
                        "fields": {
                            field: {
                                "components": [{"name": "joint", "unit": "test_only"}],
                                "transform_digest": "native",
                            }
                            for field in ["action", "observation.state"]
                        },
                    },
                    "files": {
                        "data": {
                            "uri": (source / "data/chunk-000/episode_000000.parquet").as_uri()
                        },
                        "media": {
                            VIEW: {
                                "uri": (
                                    source / f"videos/chunk-000/{VIEW}/episode_000000.mp4"
                                ).as_uri()
                            }
                        },
                    },
                }
            )
        self.identity = CompletionIdentity.from_hex(
            plan_fingerprint=digest("worker-proof-plan"),
            source_fingerprint=digest("worker-proof-source"),
        )
        self.checkpoint = self.stack.enter_context(
            LmdbCompletionStore(root / "checkpoint", run_id="worker-proof")
        )
        self.sequence = 0
        self.phase = "idle"
        self.calls = []
        self.completions = []
        self.nonces = []
        self.mutate = None
        self.replay = None
        self.after_worker = None
        self.duplicate = False
        original_verify = self.output.verify

        def counted(ref, *, level=VerificationLevel.IDENTITY):
            if ref.location.uri.endswith(".bin"):
                self.calls.append(
                    {"phase": self.phase, "uri": ref.location.uri, "level": level.value}
                )
            return original_verify(ref, level=level)

        monkeypatch.setattr(self.output, "verify", counted)
        if not versioned:
            original_commit = self.output.commit_file

            def unversioned(*args, **kwargs):
                return replace(original_commit(*args, **kwargs), version=None)

            monkeypatch.setattr(self.output, "commit_file", unversioned)
        monkeypatch.setattr(runtime, "execute_sample_pipeline", self.pipeline)

    def close(self):
        self.stack.close()

    def pipeline(self, pipeline, tasks, *, commit, result_receiver, **kwargs):
        del kwargs
        self.sequence += 1
        stage = pipeline.stages[0]
        self.nonces.append(stage.verification_nonce)
        tasks = list(tasks)
        admission = DatasetTaskAdmission(
            datasets=(("stream", tasks),),
            index_path=self.root / f"admission-{self.sequence}.sqlite",
            serialize_task=pickle.dumps,
            terminal_consumer=commit,
            dataset_completion_submitter=result_receiver.complete_dataset,
            task_identity=lambda t: t.task_id,
            task_uids=lambda t: t.episode_uids,
        )
        try:
            while (serialized := admission.pull()) is not None:
                if serialized is DATASET_BOUNDARY:
                    continue
                task = pickle.loads(serialized)
                self.phase = "worker"
                item = pipeline.process((task,))[0] if self.replay is None else self.replay
                self.completions.append(item)
                if self.after_worker is not None:
                    self.after_worker(item, stage)
                if self.mutate is not None:
                    item = self.mutate(item, stage)
                self.phase = "callback"
                result_receiver.prepare(item)
                while not admission.try_terminal(item, result_receiver.try_receive):
                    result_receiver.wait_for_progress()
                # Keep fault injection phases separate from the background writer.
                while result_receiver._pending or result_receiver._inflight:
                    result_receiver.wait_for_progress()
                    time.sleep(0.001)
                if self.duplicate:
                    admission.terminal(item)
            while admission.poll_completions():
                result_receiver.wait_for_progress()
            admission.verify_complete()
        finally:
            self.phase = "idle"
            admission.close()

    def run(self, *, jobs=None, prefix="library", checkpoint=None):
        runtime.execute_sample_tasks(
            (runtime.SampleTask(job) for job in (self.jobs if jobs is None else jobs)),
            resources=self.resources,
            spec=self.spec,
            prefix=prefix,
            store_name="output",
            shard_bytes=1,
            environment={},
            checkpoint=checkpoint or self.checkpoint,
            identity=self.identity,
            artifacts=self.artifacts,
            assert_owned=lambda: None,
        )

    def lookup(self, job=None):
        return self.checkpoint.lookup_many(
            ((job or self.jobs[0])["row"]["episode_uid"],), expected_identity=self.identity
        )[0]

    def refs(self):
        return [raw for item in self.completions for raw in item.result["files"]]

    def verify_refs(self, refs=None):
        self.phase = "driver-later"
        try:
            for raw in self.refs() if refs is None else refs:
                self.artifacts.verify(raw)
        finally:
            self.phase = "idle"

    def content_calls(self, phase):
        return [row for row in self.calls if row["phase"] == phase and row["level"] == "content"]


def resign(item, stage, result):
    return replace(
        item,
        result=result,
        verification_digest=digest({"nonce": stage.verification_nonce, "result": result}),
    )


@pytest.fixture
def harness(tmp_path, monkeypatch):
    h = Harness(tmp_path, monkeypatch)
    try:
        yield h
    finally:
        h.close()


def test_fresh_worker_content_is_used_once_and_proof_not_checkpointed(harness):
    h = harness
    h.run()
    assert len(h.nonces) == 1 and isinstance(h.nonces[0], str) and h.nonces[0]
    for item in h.completions:
        assert item.verification_digest == digest({"nonce": h.nonces[0], "result": item.result})
        found = h.lookup(
            next(job for job in h.jobs if job["row"]["episode_uid"] == item.episode_uids[0])
        )
        assert found.restore_payload == item.result
        assert h.nonces[0] not in json.dumps(found.restore_payload)
        assert "verification_digest" not in found.restore_payload
    for _ in range(3):
        h.verify_refs()
    assert len(h.content_calls("worker")) == len(h.refs())
    assert not h.content_calls("callback") and not h.content_calls("driver-later")
    assert len({row["uri"] for row in h.content_calls("worker")}) == len(h.refs())


@pytest.mark.parametrize(
    "backend,qualified,versioned",
    [("posix", True, True), ("oss", False, True), ("oss", True, False)],
)
def test_unqualified_worker_evidence_cannot_skip_driver_content(
    tmp_path, monkeypatch, backend, qualified, versioned
):
    h = Harness(tmp_path, monkeypatch, backend=backend, qualified=qualified, versioned=versioned)
    try:
        h.run(jobs=h.jobs[:1])
        h.verify_refs()
        h.verify_refs()
        assert len(h.content_calls("worker")) == len(h.refs())
        assert len(h.content_calls("driver-later")) == 2 * len(h.refs())
        assert not h.content_calls("callback")
    finally:
        h.close()


@pytest.mark.parametrize(
    "fault",
    [
        "missing-proof",
        "wrong-proof",
        "changed-result",
        "implementation",
        "files-digest",
        "mismatched-uid",
        "multiple-uids",
    ],
)
def test_invalid_completion_never_commits_or_seeds_scope(harness, fault):
    h = harness

    def mutate(item, stage):
        if fault == "missing-proof":
            return replace(item, verification_digest=None)
        if fault == "wrong-proof":
            return replace(item, verification_digest="0" * 64)
        result = copy.deepcopy(item.result)
        if fault == "changed-result":
            result["missing_prompts"] += 1
            return replace(item, result=result)
        if fault == "implementation":
            result["implementation_digest"] = "0" * 64
        if fault == "files-digest":
            result["verified_files_digest"] = "0" * 64
        if fault == "mismatched-uid":
            result["episode_uid"] = "other-episode"
        if fault == "multiple-uids":
            return replace(item, episode_uids=item.episode_uids + ("another",))
        return resign(item, stage, result)

    h.mutate = mutate
    with pytest.raises((ValueError, ContractError)):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is None
    h.verify_refs()
    assert len(h.content_calls("driver-later")) == len(h.refs())


def test_another_library_even_with_fresh_digest_is_not_adopted(harness):
    h = harness

    def mutate(item, stage):
        result = copy.deepcopy(item.result)
        foreign = []
        for i, raw in enumerate(result["files"]):
            ref = ArtifactRef.from_dict(raw)
            foreign.append(
                h.output.copy_committed(
                    ref,
                    h.output.resolve(
                        f"other-library/data_{i:08d}_000.bin", role=StorageRole.ARTIFACT
                    ),
                    ref.identity,
                ).to_dict()
            )
        result["files"] = foreign
        result["verified_files_digest"] = digest(foreign)
        return resign(item, stage, result)

    h.mutate = mutate
    with pytest.raises(ValueError):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is None
    h.verify_refs()
    assert len(h.content_calls("driver-later")) == len(h.refs())


def test_old_completion_cannot_replay_into_new_invocation(harness):
    h = harness
    h.run(jobs=h.jobs[:1])
    old = h.completions[0]
    h.replay = old
    with LmdbCompletionStore(h.root / "second-checkpoint", run_id="second") as second:
        with pytest.raises(ValueError):
            h.run(jobs=h.jobs[:1], checkpoint=second)
        assert (
            second.lookup_many((h.jobs[0]["row"]["episode_uid"],), expected_identity=h.identity)[0]
            is None
        )
    assert h.nonces[0] != h.nonces[1]


@pytest.mark.parametrize("fault", ["version", "metadata", "missing", "second-shard"])
def test_worker_success_then_object_change_rejects_registration(harness, fault):
    h = harness

    def after(item, stage):
        index = 1 if fault == "second-shard" else 0
        raw = item.result["files"][index]
        parsed = urlsplit(raw["location"]["uri"])
        key = unquote(parsed.path.lstrip("/"))
        obj = h.transport.objects[(parsed.hostname, key)]
        if fault == "missing":
            del h.transport.objects[(parsed.hostname, key)]
        elif fault == "metadata":
            obj.metadata["sha256"] = "0" * 64
        else:
            h.transport.corrupt(
                parsed.hostname, key, b"X" * len(obj.payload), preserve_metadata=True
            )

    h.after_worker = after
    with pytest.raises((ValueError, RuntimeError)):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is None
    if fault == "second-shard":
        h.verify_refs([h.refs()[0]])
        assert len(h.content_calls("driver-later")) == 1


def test_worker_content_failure_produces_no_completion_or_checkpoint(harness, monkeypatch):
    h = harness
    original = runtime.encode_episode

    def encode_then_damage(*args, **kwargs):
        result = original(*args, **kwargs)
        parsed = urlsplit(result["files"][0]["location"]["uri"])
        key = unquote(parsed.path.lstrip("/"))
        obj = h.transport.objects[(parsed.hostname, key)]
        obj.payload = b"X" * len(obj.payload)
        return result

    monkeypatch.setattr(runtime, "encode_episode", encode_then_damage)
    with pytest.raises(ValueError, match="content identity"):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is None and not h.completions
    assert not h.content_calls("callback")


def test_checkpoint_write_failure_invalidates_imported_evidence(harness, monkeypatch):
    h = harness

    def fail(*args, **kwargs):
        raise OSError("injected checkpoint failure")

    monkeypatch.setattr(h.checkpoint, "put_commits", fail)
    with pytest.raises(OSError, match="checkpoint failure"):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is None
    h.verify_refs()
    h.verify_refs()
    assert len(h.content_calls("driver-later")) == 2 * len(h.refs())


def test_historical_checkpoint_and_independent_verify_recheck_content(harness):
    h = harness
    h.run()
    h.calls.clear()
    with ContentVerificationScope() as new_scope:
        restored = TrainingArtifacts(h.stores, "output", h.root / "restore", verification=new_scope)
        h.phase = "recovery"
        try:
            for job in h.jobs:
                assert runtime.recovered_episode(h.checkpoint, job, h.identity, restored)
        finally:
            h.phase = "idle"
        assert len(h.content_calls("recovery")) == len(h.refs())
    independent = TrainingArtifacts(h.stores, "output", h.root / "independent")
    h.phase = "standalone"
    try:
        for raw in h.refs():
            independent.verify(raw)
    finally:
        h.phase = "idle"
    assert len(h.content_calls("standalone")) == len(h.refs())


def test_duplicate_terminal_rejected_at_existing_admission(harness):
    h = harness
    h.duplicate = True
    with pytest.raises(ContractError, match="provenance"):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is not None
    # A valid first terminal can remain committed; the duplicate must not seed a second result.
    assert len(h.content_calls("worker")) == len(h.refs())


def test_posix_mutation_preserving_version_detected_before_publication(tmp_path, monkeypatch):
    h = Harness(tmp_path, monkeypatch, backend="posix")

    def mutate_after_worker(item, stage):
        path = Path(unquote(urlsplit(item.result["files"][0]["location"]["uri"]).path))
        before = path.stat()
        path.write_bytes(b"X" * before.st_size)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    h.after_worker = mutate_after_worker
    try:
        h.run(jobs=h.jobs[:1])
        assert h.lookup() is not None
        assert not h.content_calls("callback")
        with pytest.raises(ValueError, match="identity"):
            h.verify_refs()
        with pytest.raises(ValueError, match="identity"):
            runtime.recovered_episode(h.checkpoint, h.jobs[0], h.identity, h.artifacts)
        plan = h.root / "jobs.jsonl"
        plan.write_bytes(canonical_bytes(h.jobs[0]) + b"\n")
        with pytest.raises(ValueError, match="identity"):
            finalize_library(
                plan, h.checkpoint, h.identity, h.artifacts, h.spec, "source", "library", 1, 3, {}
            )
        assert h.artifacts.load_key("library/receipt.json") is None
    finally:
        h.close()


def test_worker_evidence_database_failure_does_not_commit_or_leave_cache(harness):
    import sqlite3

    h = harness
    h.scope._connection.execute("PRAGMA query_only=ON")
    with pytest.raises(sqlite3.OperationalError):
        h.run(jobs=h.jobs[:1])
    assert h.lookup() is None
    assert not h.scope._active
    # Invalidation is in-memory: even broken SQLite cannot hide the original error
    # or prevent subsequent safe full-content verification.
    h.verify_refs()
    assert len(h.content_calls("driver-later")) == len(h.refs())


@pytest.mark.parametrize("fault", [None, "check", "checkpoint", "ownership"])
def test_batch_checks_overlap_and_drain_before_commit_or_invalidation(harness, monkeypatch, fault):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock

    from recipe.common.storage.config import TransferStorageProfile
    from recipe.common.storage.transfer import TransferBudget

    h = harness
    budget = TransferBudget(TransferStorageProfile(max_transfer_workers=2))
    h.stack.callback(budget.close)
    h.stores = replace(h.stores, transfer_budget=budget)
    h.artifacts.stores = h.stores
    entered, release = Event(), Event()
    lock = Lock()
    active = peak = finished = 0
    committed = []
    original_accept = h.scope._accept_worker_verified
    original_commit = h.checkpoint.put_commits

    def checked(store, ref):
        nonlocal active, peak, finished
        with lock:
            active += 1
            peak = max(active, peak)
            if active == 2:
                entered.set()
        try:
            assert release.wait(10)
            if fault == "check" and "data_00000000_" in ref.location.uri:
                raise OSError("injected version check failure")
            return original_accept(store, ref)
        finally:
            with lock:
                active -= 1
                finished += 1

    def put(items, **kwargs):
        assert active == 0 and finished == len(h.refs())
        committed.extend(item.episode_uid for item in items)
        if fault == "checkpoint":
            raise OSError("injected checkpoint failure")
        if fault == "ownership":

            def lost():
                raise OSError("injected ownership loss")

            kwargs["before_commit"] = lost
        return original_commit(items, **kwargs)

    def pipeline(pipeline, tasks, *, result_receiver, **kwargs):
        items = [pipeline.process((task,))[0] for task in tasks]
        h.completions.extend(items)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(result_receiver._commit, items)
            try:
                assert entered.wait(10), "batch checks did not overlap"
                assert not committed
                assert all(h.lookup(job) is None for job in h.jobs)
            finally:
                release.set()
            future.result(timeout=10)
        result_receiver.complete_dataset("stream").result(timeout=10)

    monkeypatch.setattr(h.scope, "_accept_worker_verified", checked)
    monkeypatch.setattr(h.checkpoint, "put_commits", put)
    monkeypatch.setattr(runtime, "execute_sample_pipeline", pipeline)
    if fault is None:
        h.run()
        assert committed == [job["row"]["episode_uid"] for job in h.jobs]
        assert all(h.lookup(job) is not None for job in h.jobs)
        assert not h.scope._worker_evidence_invalidated
    else:
        with pytest.raises(OSError, match="injected"):
            h.run()
        assert all(h.lookup(job) is None for job in h.jobs)
        assert h.scope._worker_evidence_invalidated
        h.verify_refs()
        assert len(h.content_calls("driver-later")) == len(h.refs())
    assert peak == 2 and active == 0
    assert budget.snapshot().pending_transfers == 0
