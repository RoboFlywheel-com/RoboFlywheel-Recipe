"""DatasetMirrorMediaFileStore serves episode-rate reads without a shared manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core.errors import DataInvariantError
from recipe.common.media import DatasetMirrorMediaFileStore
from recipe.common.storage import ArtifactRef, ArtifactState, OssArtifactStore, StorageRole

_REMOTE_URI = "oss://dataset-bucket/data/test-dataset"
_MEDIA_KEY = "videos/chunk-000/camera/episode_000000.mp4"
_PAYLOAD = b"remote-compressed-video"


def _oss_source(
    tmp_path: Path,
    *,
    payload: bytes = _PAYLOAD,
    size_delta: int = 0,
) -> tuple[ArtifactRef, OssArtifactStore, FakeOssTransport]:
    transport = FakeOssTransport()
    payload_path = tmp_path / "episode_000000.mp4"
    payload_path.write_bytes(payload)
    transport.upload_file(
        bucket="dataset-bucket",
        key=f"data/test-dataset/{_MEDIA_KEY}",
        local_path=payload_path,
        metadata={},
        forbid_overwrite=True,
    )
    store = OssArtifactStore(_REMOTE_URI, transport=transport, write_prefixes=())
    location = store.resolve(_MEDIA_KEY, role=StorageRole.ARTIFACT)
    observed = store.stat(location)
    return (
        ArtifactRef(
            location=location,
            kind="media",
            size_bytes=observed.size_bytes + size_delta,
            state=ArtifactState.PRESENT_UNVERIFIED,
            sha256=hashlib.sha256(payload).hexdigest(),
            version=observed.version,
        ),
        store,
        transport,
    )


def _mirror_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DatasetMirrorMediaFileStore, Path]:
    def _raise(*args: object, **kwargs: object) -> object:
        raise AssertionError("episode-rate media reads must not touch the managed cache")

    monkeypatch.setattr("recipe.common.media.store.CacheManager", _raise, raising=False)
    dataset_cache_root = tmp_path / "datasets" / "test-dataset"
    dataset_cache_root.mkdir(parents=True)
    store = DatasetMirrorMediaFileStore(
        {_REMOTE_URI: dataset_cache_root},
        store_id="dataset-cache",
        node_id="node-a",
    )
    return store, dataset_cache_root


def _seeded_file(dataset_cache_root: Path, payload: bytes = _PAYLOAD) -> Path:
    target = dataset_cache_root.joinpath(*_MEDIA_KEY.split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target


def test_hit_reads_seeded_mirror_file_without_managed_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ref, source_store, _ = _oss_source(tmp_path)
    store, dataset_cache_root = _mirror_store(tmp_path, monkeypatch)
    seeded = _seeded_file(dataset_cache_root)

    lease = store.acquire(source_ref, source_store=source_store)

    assert lease.path == seeded
    assert lease.path.read_bytes() == _PAYLOAD
    assert lease.materialization.locator == _MEDIA_KEY
    assert lease.materialization.identity.size_bytes == len(_PAYLOAD)
    assert lease.materialization.identity.sha256 == source_ref.sha256
    assert not (dataset_cache_root / "roboflywheel").exists()
    lease.release()


def test_miss_seeds_mirror_without_managed_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ref, source_store, transport = _oss_source(tmp_path)
    store, dataset_cache_root = _mirror_store(tmp_path, monkeypatch)

    lease = store.acquire(source_ref, source_store=source_store)

    expected = dataset_cache_root.joinpath(*_MEDIA_KEY.split("/"))
    assert lease.path == expected
    assert expected.read_bytes() == _PAYLOAD
    assert lease.materialization.identity.size_bytes == len(_PAYLOAD)
    assert not list(dataset_cache_root.rglob("*.download"))
    assert not (dataset_cache_root / "roboflywheel").exists()

    transport.objects.clear()
    reused = store.acquire(source_ref, source_store=source_store)

    assert reused.path == expected
    assert reused.materialization == lease.materialization
    lease.release()
    reused.release()


def test_miss_rejects_size_drift_and_leaves_no_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ref, source_store, _ = _oss_source(tmp_path, size_delta=1)
    store, dataset_cache_root = _mirror_store(tmp_path, monkeypatch)

    with pytest.raises(DataInvariantError, match="size"):
        store.acquire(source_ref, source_store=source_store)

    assert not dataset_cache_root.joinpath(*_MEDIA_KEY.split("/")).exists()
    assert not list(dataset_cache_root.rglob("*.download"))


def test_unmarked_size_mismatch_is_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ref, source_store, _ = _oss_source(tmp_path)
    store, dataset_cache_root = _mirror_store(tmp_path, monkeypatch)
    _seeded_file(dataset_cache_root, payload=_PAYLOAD + b"x")

    lease = store.acquire(source_ref, source_store=source_store)

    assert lease.path.read_bytes() == _PAYLOAD


def test_unmarked_checksum_mismatch_is_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ref, source_store, _ = _oss_source(tmp_path)
    store, dataset_cache_root = _mirror_store(tmp_path, monkeypatch)
    _seeded_file(dataset_cache_root, payload=b"x" * len(_PAYLOAD))

    lease = store.acquire(source_ref, source_store=source_store)

    assert lease.path.read_bytes() == _PAYLOAD
