from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pyarrow
import pytest
from tests.unit.govern.checkpoint.test_result_shards import _result

from recipe.govern.checkpoint import result_shards
from recipe.govern.pipeline import _replay_worker


@pytest.mark.parametrize("changed", [False, True])
def test_worker_checks_same_actual_shard_once_and_rechecks_changes(tmp_path, monkeypatch, changed):
    results = tuple(_result(tmp_path / str(index), task_id=f"task-{index}") for index in range(2))
    files = result_shards.ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write(results, plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    requests = [
        json.dumps(
            {
                "checkpoint_path": str(tmp_path / "checkpoint"),
                "descriptor": descriptor.to_dict(),
                "task_id": result.task_id,
                "budget_bytes": 1024**3,
            }
        ).encode()
        + b"\n"
        for result in results
    ]
    path = files.root / descriptor.relative_path

    def inputs():
        yield requests[0]
        if changed:
            content = path.read_bytes()
            path.write_bytes(content[:-1] + bytes((content[-1] ^ 1,)))
        yield requests[1]

    scans = []
    real_hash = result_shards._sha256_file

    def hashed(path):
        scans.append(path)
        return real_hash(path)

    output = io.BytesIO()
    monkeypatch.setattr(_replay_worker.sys, "stdin", SimpleNamespace(buffer=inputs()))
    monkeypatch.setattr(_replay_worker.sys, "stdout", SimpleNamespace(buffer=output))
    monkeypatch.setattr(result_shards, "_sha256_file", hashed)
    cpu, io_threads = pyarrow.cpu_count(), pyarrow.io_thread_count()
    try:
        _replay_worker.main()
    finally:
        pyarrow.set_cpu_count(cpu)
        pyarrow.set_io_thread_count(io_threads)
    output.seek(0)
    first = json.loads(output.readline())
    assert first["status"] == "ok"
    output.read(first["payload_bytes"])
    second = json.loads(output.readline())
    assert second["status"] == ("error" if changed else "ok")
    assert len(scans) == (2 if changed else 1)


@pytest.mark.parametrize("failure", [MemoryError("out of memory"), OSError(28, "disk full")])
def test_worker_does_not_label_resource_failures_as_task_corruption(tmp_path, monkeypatch, failure):
    result = _result(tmp_path)
    files = result_shards.ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    request = {
        "checkpoint_path": str(tmp_path / "checkpoint"),
        "descriptor": descriptor.to_dict(),
        "task_id": result.task_id,
        "budget_bytes": 1024**3,
    }
    output = io.BytesIO()
    monkeypatch.setattr(
        _replay_worker.sys, "stdin", SimpleNamespace(buffer=[json.dumps(request).encode() + b"\n"])
    )
    monkeypatch.setattr(_replay_worker.sys, "stdout", SimpleNamespace(buffer=output))

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(result_shards.ResultShardFiles, "iter_results", fail)
    cpu, threads = pyarrow.cpu_count(), pyarrow.io_thread_count()
    try:
        _replay_worker.main()
    finally:
        pyarrow.set_cpu_count(cpu)
        pyarrow.set_io_thread_count(threads)
    response = json.loads(output.getvalue())
    assert response["error_type"] == type(failure).__name__
    assert response["status"] == "error"


@pytest.mark.parametrize("error_type", ["MemoryError", "OSError", "RuntimeError"])
def test_decoder_resource_replies_stop_without_task_invalidation(tmp_path, monkeypatch, error_type):
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    result = _result(tmp_path)
    files = result_shards.ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    process = SimpleNamespace(
        stdin=io.BytesIO(),
        stdout=io.BytesIO(
            json.dumps(
                {"status": "error", "error_type": error_type, "message": "resource failure"}
            ).encode()
            + b"\n"
        ),
    )
    decoder = ReplayDecoder(tmp_path / "checkpoint", budget_bytes=1024**3, max_workers=1)
    monkeypatch.setattr(decoder, "_process", lambda: process)
    try:
        with pytest.raises(RuntimeError, match=error_type) as caught:
            decoder._decode(descriptor, result.task_id)
        assert not isinstance(caught.value, result_shards.TaskReplayError)
    finally:
        decoder.close()
