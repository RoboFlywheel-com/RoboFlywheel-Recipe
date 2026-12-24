from __future__ import annotations

import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.unit.govern.pipeline.multipass.test_converge_execution_ports import _context, _execute
from tests.unit.govern.pipeline.multipass.test_converge_runtime import _ThresholdConverge

from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeExecutionMode,
    cancel_converge_on_error,
)
from recipe.govern.pipeline.multipass.ray_converge import (
    RayConvergeWorkerExecutor,
    _DatasetWorker,
)


class ReadOnlyConverge(_ThresholdConverge):
    execution_mode = ConvergeExecutionMode.DATASET_WORKER

    def requires_shared_write_coordination(self):
        return False


class ProtectedConverge(_ThresholdConverge):
    execution_mode = ConvergeExecutionMode.DATASET_WORKER


class ObservedStore(PosixArtifactStore):
    def __init__(self, root):
        super().__init__(root, create=True, scope=StorageScope.CLUSTER_SHARED)
        self.control_reads = 0
        self.control_writes = 0

    def read_control_record(self, target):
        self.control_reads += 1
        return super().read_control_record(target)

    def write_control_record(self, target, payload, *, expected_version=None):
        self.control_writes += 1
        return super().write_control_record(target, payload, expected_version=expected_version)


def _executor(tmp_path, monkeypatch, *, append=None):
    import ray

    store = ObservedStore(tmp_path / "coordination")
    executor = RayConvergeWorkerExecutor(StoreSet({"workspace": store}))
    workers = []

    class Builder:
        def options(self, **kwargs):
            return self

        def remote(self, *args):
            worker = _DatasetWorker(*args)
            workers.append(worker)
            return SimpleNamespace(
                worker=worker,
                append_records=SimpleNamespace(remote=append or worker.append_records),
                next_decisions=SimpleNamespace(remote=worker.next_decisions),
                close=SimpleNamespace(remote=worker.close),
            )

    monkeypatch.setattr(ray, "remote", lambda **kwargs: lambda cls: Builder())
    monkeypatch.setattr(ray, "get", lambda result, **kwargs: result)
    monkeypatch.setattr(ray, "kill", lambda actor: None)
    monkeypatch.setattr(
        ray, "nodes", lambda: [{"NodeID": "a" * 56, "Alive": True, "Resources": {"CPU": 1}}]
    )
    monkeypatch.setattr(_DatasetWorker, "node_id", lambda self: "a" * 56)
    monkeypatch.setattr(
        executor, "_phase", lambda actor, method, *args: getattr(actor.worker, method)(*args)
    )
    return executor, store, workers


@pytest.mark.parametrize("operation", [ReadOnlyConverge, ProtectedConverge])
def test_readonly_skips_all_coordination_io_and_existing_writers_keep_protection(
    tmp_path, monkeypatch, operation
):
    executor, store, workers = _executor(tmp_path, monkeypatch)
    try:
        result = _execute(tmp_path, operation(), executor, _context(tmp_path))
        assert result.decisions_manifest.keep_count == 2
        assert result.decisions_manifest.drop_count == 1
        if operation is ReadOnlyConverge:
            assert (store.control_reads, store.control_writes) == (0, 0)
            assert workers[0].write_guard is None
        else:
            assert store.control_reads > 0 and store.control_writes > 0
            assert workers[0].write_guard is not None
    finally:
        executor.close()
    if operation is ReadOnlyConverge:
        assert (store.control_reads, store.control_writes) == (0, 0)
    assert not workers[0].root.exists()


def test_cancel_notifies_preparation_before_pool_join_and_incomplete_run_resumes(
    tmp_path, monkeypatch
):
    import ray

    started = threading.Event()
    blocked = object()
    executor, store, workers = _executor(tmp_path, monkeypatch, append=lambda *args: blocked)

    def get(reference, **kwargs):
        if reference is blocked:
            started.set()
            threading.Event().wait(0.01)
            raise ray.exceptions.GetTimeoutError("waiting for private input")
        return reference

    monkeypatch.setattr(ray, "get", get)

    class ControlledStop(BaseException):
        pass

    with (
        pytest.raises(ControlledStop),
        ThreadPoolExecutor(max_workers=1) as pool,
        cancel_converge_on_error(executor),
    ):
        pending = pool.submit(_execute, tmp_path, ReadOnlyConverge(), executor, _context(tmp_path))
        assert started.wait(5)
        raise ControlledStop()
    with pytest.raises(CancelledError):
        pending.result(timeout=1)
    executor.close()
    assert not executor.sessions
    assert not workers[0].root.exists()
    assert (store.control_reads, store.control_writes) == (0, 0)
    assert not (tmp_path / "decisions/segment-completion.json").exists()

    resumed, _, _ = _executor(tmp_path, monkeypatch)
    try:
        result = _execute(tmp_path, ReadOnlyConverge(), resumed, _context(tmp_path))
        assert result.decisions_manifest.total_count == 3
        assert result.decisions_manifest.keep_count == 2
        assert not result.resumed
        assert _execute(tmp_path, ReadOnlyConverge(), resumed, _context(tmp_path)).resumed
    finally:
        resumed.close()


def test_unacknowledged_phase_cancellation_keeps_claim_and_scratch(tmp_path, monkeypatch):
    import ray

    executor, store, workers = _executor(tmp_path, monkeypatch)
    from tests.unit.govern.pipeline.multipass.test_converge_runtime import _provider

    context = _context(tmp_path)
    actor = executor._session(ProtectedConverge(), _provider(tmp_path), context)
    reference = object()
    executor._phases[id(actor)] = reference
    monkeypatch.setattr(ray, "cancel", lambda *args, **kwargs: None)

    def not_finished(*args, **kwargs):
        raise ray.exceptions.GetTimeoutError("phase has not acknowledged cancellation")

    original = store.control_writes
    monkeypatch.setattr(ray, "get", not_finished)
    with pytest.raises(RuntimeError, match="not acknowledged"):
        executor.close()
    assert executor.sessions and executor._phases
    assert store.control_writes == original
    assert workers[0].root.exists()
    monkeypatch.setattr(ray, "get", lambda result, **kwargs: result)
    executor.close()
    assert not workers[0].root.exists()


def test_normal_preparation_exit_does_not_cancel_adapter():
    calls = []
    with cancel_converge_on_error(SimpleNamespace(cancel=lambda: calls.append("cancel"))):
        pass
    assert calls == []


class _SlowQuery:
    def __init__(self, marker):
        self.marker = marker

    def prepare(self, block):
        Path(self.marker).touch()
        time.sleep(30)
        return block


class _QueryConverge(ReadOnlyConverge):
    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    def bind_ordered_read_workers(self, execute):
        self.execute = execute

    def converge(self, provider):
        for _ in self.execute(partial(_SlowQuery, self.marker), [(1,)], 1):
            yield from super().converge(provider)


@pytest.mark.ray
def test_actual_query_cancellation_drains_preparation_and_child_actors(tmp_path):
    import ray
    from ray._private.state import actors

    if ray.is_initialized():
        pytest.skip("requires an isolated cluster")
    store = ObservedStore(tmp_path / "coordination")
    executor = RayConvergeWorkerExecutor(StoreSet({"workspace": store}))
    marker = tmp_path / "query-started"
    ray.init(address="local", num_cpus=2, include_dashboard=False)

    class ControlledStop(BaseException):
        pass

    try:
        with (
            pytest.raises(ControlledStop),
            ThreadPoolExecutor(max_workers=1) as pool,
            cancel_converge_on_error(executor),
        ):
            pending = pool.submit(
                _execute, tmp_path, _QueryConverge(str(marker)), executor, _context(tmp_path)
            )
            deadline = time.monotonic() + 20
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert marker.exists(), "real query Actor did not start"
            stopped = time.monotonic()
            raise ControlledStop()
        assert time.monotonic() - stopped < 10
        with pytest.raises(CancelledError):
            pending.result(timeout=1)
        executor.close()
        deadline = time.monotonic() + 10
        while True:
            live = [
                a
                for a in actors().values()
                if a["ActorClassName"] in {"_DatasetWorker", "_ReadWorker"}
                and a["State"] == "ALIVE"
            ]
            if not live or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        assert not live
        assert not executor.sessions and not executor._phases
        assert (store.control_reads, store.control_writes) == (0, 0)
        assert not (tmp_path / "decisions/segment-completion.json").exists()
    finally:
        ray.shutdown()
