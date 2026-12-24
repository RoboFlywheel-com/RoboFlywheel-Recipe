from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ByteRange, StorageRole
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.errors import StorageNotFoundError, StoragePreconditionFailedError
from recipe.govern.governance.range_replay import ReplayRangeCapacityError
from recipe.govern.pipeline.replay_memory import ReplayByteOwner, ReplayMemory


def _upload(owner, key, payload):
    token = owner.begin(key, len(payload), {"sha256": hashlib.sha256(payload).hexdigest()})
    for offset in range(0, len(payload), 1024**2):
        owner.append(token, offset, payload[offset : offset + 1024**2])
    return owner.finish(token)


def test_file_bytes_roundtrip_preserves_identity_and_ranges_without_provider(tmp_path, monkeypatch):
    owner = ReplayByteOwner(16 * 1024**2)
    actor = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(owner, name))
            for name in ("begin", "append", "finish", "abort", "head", "read", "remove")
        }
    )
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda value: value))
    store = ReplayMemory(actor, "memory://replay-attempt/").build()
    payload = bytes(range(256)) * (16 * 1024 + 1)
    source = tmp_path / "checkpoint.parquet"
    source.write_bytes(payload)
    location = store.resolve("inputs/checkpoint.parquet", role=StorageRole.CHECKPOINT)
    ref = store.commit_file(source, location, compute_file_identity(source))
    with store.open_reader(location, expected_version=ref.version) as stream:
        assert stream.read() == payload
    with store.open_reader(location, byte_range=ByteRange(2047, 4097)) as stream:
        assert stream.read() == payload[2047:4097]
    assert store.commit_file(source, location, ref.identity) == ref
    with pytest.raises(StoragePreconditionFailedError):
        store.open_reader(location, expected_version="wrong-generation")
    owner.remove(("inputs/checkpoint.parquet",))
    assert owner.snapshot()["reserved_bytes"] == 0
    with pytest.raises(StorageNotFoundError):
        owner.head("inputs/checkpoint.parquet")


def test_memory_capacity_is_reserved_before_upload_and_released_on_abort():
    owner = ReplayByteOwner(4096 + 20)
    token = owner.begin("input", 10, {})
    with pytest.raises(ReplayRangeCapacityError):
        owner.begin("second", 1, {})
    assert owner.snapshot()["reserved_bytes"] == owner.budget_bytes
    owner.abort(token)
    assert owner.snapshot()["reserved_bytes"] == owner.snapshot()["uploads"] == 0


def test_partial_or_corrupt_upload_never_becomes_a_readable_input():
    owner = ReplayByteOwner(65536)
    token = owner.begin("input", 4, {"sha256": "a" * 64})
    with pytest.raises(DataInvariantError, match="out of order"):
        owner.append(token, 1, b"x")
    owner.append(token, 0, b"ab")
    with pytest.raises(DataInvariantError, match="incomplete"):
        owner.finish(token)
    owner.append(token, 2, b"cd")
    with pytest.raises(DataInvariantError, match="SHA256"):
        owner.finish(token)
    with pytest.raises(StorageNotFoundError):
        owner.head("input")
    owner.abort(token)
    assert owner.snapshot()["reserved_bytes"] == 0


def test_identical_legacy_shard_uploads_share_one_object_and_conflicts_fail():
    owner = ReplayByteOwner(65536)
    first = _upload(owner, "shared", b"same")
    assert _upload(owner, "shared", b"same") == first
    assert owner.snapshot()["objects"] == 1
    token = owner.begin("shared", 5, {"sha256": hashlib.sha256(b"other").hexdigest()})
    owner.append(token, 0, b"other")
    with pytest.raises(StoragePreconditionFailedError):
        owner.finish(token)
    owner.abort(token)
    assert owner.read("shared", 0, 4, first) == b"same"
    owner.clear()
    assert owner.snapshot()["reserved_bytes"] == owner.snapshot()["objects"] == 0


def test_legacy_input_is_retained_until_every_task_reader_finishes(monkeypatch):
    from recipe.govern.pipeline.ray_range_replay import RayReplayRangeExecutor

    removed = []
    engine = object.__new__(RayReplayRangeExecutor)
    engine.prefix, engine._input_remaining = "attempt", {"shard": 2}
    engine.memory = SimpleNamespace(
        owner=SimpleNamespace(remove=SimpleNamespace(remote=lambda keys: removed.extend(keys)))
    )
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda value: value))
    request = SimpleNamespace(tasks=[SimpleNamespace(descriptor=SimpleNamespace(shard_id="shard"))])
    engine._release_inputs(request)
    assert removed == [] and engine._input_remaining["shard"] == 1
    engine._release_inputs(request)
    assert removed == ["attempt/inputs/shard.parquet"] and engine._input_remaining["shard"] == 0
