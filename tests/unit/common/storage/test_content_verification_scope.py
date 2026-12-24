from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import ArtifactRef, ObjectArtifactStore, PosixArtifactStore, StorageScope
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.models import StorageRole
from recipe.common.storage.verification import ContentVerificationScope


def committed(tmp_path, *, content_version=True):
    transport = FakeOssTransport(content_version=content_version)
    store = ObjectArtifactStore("oss://tests/samples", transport=transport)
    path = tmp_path / "payload"
    path.write_bytes(b"known-good-content")
    ref = store.commit_file(
        path, store.resolve("data.bin", role=StorageRole.ARTIFACT), compute_file_identity(path)
    )
    transport.opened_objects.clear()
    return store, transport, ref


@pytest.mark.parametrize("content_version,versioned", [(True, True), (False, True), (True, False)])
def test_same_invocation_requires_one_content_read_only_with_version_capability(
    tmp_path, content_version, versioned
):
    store, transport, ref = committed(tmp_path, content_version=content_version)
    if not versioned:
        ref = replace(ref, version=None)
    with ContentVerificationScope() as scope:
        for _ in range(3):
            assert scope.verify(store, ref).valid
    assert len(transport.opened_objects) == (1 if content_version and versioned else 3)
    with ContentVerificationScope() as scope:
        assert scope.verify(store, ref).valid
    assert len(transport.opened_objects) == (2 if content_version and versioned else 4)


@pytest.mark.parametrize("change", ["content", "metadata", "delete", "different_ref"])
def test_cached_evidence_still_rejects_changed_exact_artifact(tmp_path, change):
    store, transport, ref = committed(tmp_path)
    with ContentVerificationScope() as scope:
        assert scope.verify(store, ref).valid
        if change == "content":
            transport.corrupt(
                "tests", "samples/data.bin", b"wrong-same-length!", preserve_metadata=True
            )
        elif change == "metadata":
            transport.objects[("tests", "samples/data.bin")].metadata["sha256"] = "0" * 64
        elif change == "delete":
            del transport.objects[("tests", "samples/data.bin")]
        else:
            raw = ref.to_dict()
            raw["sha256"] = "0" * 64
            ref = ArtifactRef.from_dict(raw)
        assert not scope.verify(store, ref).valid


def test_version_replacement_after_content_read_cannot_seed_evidence(tmp_path, monkeypatch):
    store, transport, ref = committed(tmp_path)
    original = store.verify
    calls = []

    def verify(ref, *, level):
        calls.append(level.value)
        result = original(ref, level=level)
        if len(calls) == 1:
            transport.corrupt(
                "tests", "samples/data.bin", b"wrong-same-length!", preserve_metadata=True
            )
        return result

    monkeypatch.setattr(store, "verify", verify)
    with ContentVerificationScope() as scope:
        assert not scope.verify(store, ref).valid
        assert not scope.verify(store, ref).valid
    assert calls == ["content", "identity", "content"]


def test_parallel_waiters_share_content_but_each_has_a_version_barrier(tmp_path, monkeypatch):
    store, transport, ref = committed(tmp_path)
    original = store.verify
    calls = []

    def verify(ref, *, level):
        calls.append(level.value)
        return original(ref, level=level)

    monkeypatch.setattr(store, "verify", verify)
    with ContentVerificationScope() as scope, ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(lambda _: scope.verify(store, ref).valid, range(32)))
    assert calls.count("content") == 1
    assert calls.count("identity") == 32
    assert len(transport.opened_objects) == 1
    with pytest.raises(RuntimeError, match="closed"):
        scope.verify(store, ref)


def test_posix_preserved_mtime_does_not_hide_corruption(tmp_path):
    store = PosixArtifactStore(tmp_path / "store", create=True, scope=StorageScope.CLUSTER_SHARED)
    source = tmp_path / "source"
    source.write_bytes(b"abc")
    ref = store.commit_file(
        source, store.resolve("data", role=StorageRole.ARTIFACT), compute_file_identity(source)
    )
    target = tmp_path / "store/data"
    with ContentVerificationScope() as scope:
        assert scope.verify(store, ref).valid
        before = target.stat()
        target.write_bytes(b"bad")
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert not scope.verify(store, ref).valid


def test_identical_reference_does_not_share_evidence_across_stores(tmp_path):
    store, transport, ref = committed(tmp_path)
    other = ObjectArtifactStore("oss://tests/samples", transport=FakeOssTransport())
    with ContentVerificationScope() as scope:
        assert scope.verify(store, ref).valid
        assert not scope.verify(other, ref).valid
