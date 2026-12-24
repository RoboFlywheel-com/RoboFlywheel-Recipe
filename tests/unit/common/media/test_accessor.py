from __future__ import annotations

import json
import logging
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, SourceRef
from recipe.common.core.errors import DataInvariantError, EpisodeDataError
from recipe.common.media import (
    DatasetMirrorMediaFileStore,
    DirectPosixMediaFileStore,
    LocalMediaFileStore,
    MediaAccessor,
)
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ByteRange,
    OssArtifactStore,
    PosixArtifactStore,
    StorageLocation,
    StorageRole,
    StorageScope,
    StoreSet,
)


class CountingPosixArtifactStore(PosixArtifactStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root, scope=StorageScope.NODE_LOCAL)
        self._count_lock = threading.Lock()
        self.open_count = 0

    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        with self._count_lock:
            self.open_count += 1
        time.sleep(0.05)
        return super().open_reader(
            location,
            byte_range=byte_range,
            expected_version=expected_version,
        )


def _episode(media: ArtifactRef | None) -> Episode:
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri="file:///datasets/example",
                episode_key="0",
                source_order=0,
            )
        )
    )
    if media is not None:
        episode.media["observation.images.left_wrist"] = EpisodeMedia(source_ref=media)
    return episode


def _local_source(
    tmp_path: Path, payload: bytes = b"compressed-video"
) -> tuple[ArtifactRef, PosixArtifactStore]:
    source_root = tmp_path / "source"
    source_root.mkdir()
    source_path = source_root / "videos" / "episode_000000.mp4"
    source_path.parent.mkdir()
    source_path.write_bytes(payload)
    source_store = PosixArtifactStore(source_root, scope=StorageScope.NODE_LOCAL)
    location = source_store.resolve("videos/episode_000000.mp4", role=StorageRole.ARTIFACT)
    observed = source_store.stat(location)
    return (
        ArtifactRef(
            location=location,
            kind="media",
            size_bytes=observed.size_bytes,
            state=ArtifactState.PRESENT_UNVERIFIED,
            version=observed.version,
        ),
        source_store,
    )


def _declared_source(
    tmp_path: Path, *, payload: bytes | None = b"compressed-video"
) -> tuple[ArtifactRef, PosixArtifactStore]:
    """Build the unmeasured media reference that Readers declare without I/O."""

    source_root = tmp_path / "source"
    source_root.mkdir()
    if payload is not None:
        source_path = source_root / "videos" / "episode_000000.mp4"
        source_path.parent.mkdir()
        source_path.write_bytes(payload)
    source_store = PosixArtifactStore(source_root, scope=StorageScope.NODE_LOCAL)
    location = source_store.resolve("videos/episode_000000.mp4", role=StorageRole.ARTIFACT)
    return (
        ArtifactRef(
            location=location,
            kind="media",
            size_bytes=0,
            state=ArtifactState.PRESENT_UNVERIFIED,
        ),
        source_store,
    )


def test_accessor_materializes_native_key_and_records_node_local_association(
    tmp_path: Path,
) -> None:
    source_ref, source_store = _local_source(tmp_path)
    episode = _episode(source_ref)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="worker-media",
            node_id="node-a",
        ),
    )

    lease = accessor.acquire(episode, "observation.images.left_wrist")

    assert lease.path.read_bytes() == b"compressed-video"
    assert lease.path.name.endswith(".mp4")
    assert str(tmp_path) not in lease.materialization.locator
    assert lease.materialization.node_id == "node-a"
    assert episode.media["observation.images.left_wrist"].materializations == (
        lease.materialization,
    )


def test_direct_posix_store_uses_source_file_without_copying(tmp_path: Path) -> None:
    source_ref, source_store = _local_source(tmp_path)
    episode = _episode(source_ref)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=DirectPosixMediaFileStore(
            store_id="source-media",
            node_id="node-a",
        ),
    )

    lease = accessor.acquire(episode, "observation.images.left_wrist")

    assert lease.path == Path(source_ref.location.uri.removeprefix("file://"))
    assert lease.path.read_bytes() == b"compressed-video"
    assert lease.materialization.locator == source_ref.location.uri
    assert lease.materialization.node_id == "node-a"
    assert tuple(tmp_path.glob("cache*")) == ()


def test_direct_posix_store_rejects_object_storage(tmp_path: Path) -> None:
    remote_uri = "oss://dataset-bucket/data/video.mp4"
    transport = FakeOssTransport()
    transport.put_bytes(
        bucket="dataset-bucket",
        key="data/video.mp4",
        payload=b"compressed-video",
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    store = OssArtifactStore(
        "oss://dataset-bucket/data",
        transport=transport,
        write_prefixes=(),
    )
    location = store.parse_location(remote_uri, role=StorageRole.ARTIFACT)
    observed = store.stat(location)
    source_ref = ArtifactRef(
        location=location,
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        version=observed.version,
    )

    with pytest.raises(DataInvariantError, match="non-POSIX"):
        DirectPosixMediaFileStore(
            store_id="source-media",
            node_id="node-a",
        ).acquire(source_ref, source_store=store)


def test_local_cache_hit_does_not_require_the_source_to_remain_available(tmp_path: Path) -> None:
    source_ref, source_store = _local_source(tmp_path)
    episode = _episode(source_ref)
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=files,
    )
    first = accessor.acquire(episode, "observation.images.left_wrist")
    metadata = first.path.with_name(f"{first.path.name}.json")
    old_metadata = json.loads(metadata.read_text(encoding="utf-8"))
    old_metadata["schema_version"] = "1"
    metadata.write_text(json.dumps(old_metadata), encoding="utf-8")
    legacy_lock = files.root / "locks" / f"{first.path.stem}.lock"
    legacy_lock.parent.mkdir()
    legacy_lock.touch()
    Path(source_ref.location.uri.removeprefix("file://")).unlink()

    second = accessor.acquire(episode, "observation.images.left_wrist")

    assert second.path == first.path
    assert second.materialization == first.materialization
    assert second.path.read_bytes() == b"compressed-video"
    assert tuple(legacy_lock.parent.iterdir()) == (legacy_lock,)


def test_accessor_downloads_an_object_store_source_on_demand(tmp_path: Path) -> None:
    transport = FakeOssTransport()
    payload_path = tmp_path / "episode.mp4"
    payload_path.write_bytes(b"remote-compressed-video")
    transport.upload_file(
        bucket="dataset-bucket",
        key="dataset/videos/episode.mp4",
        local_path=payload_path,
        metadata={},
        forbid_overwrite=True,
    )
    source_store = OssArtifactStore(
        "oss://dataset-bucket/dataset",
        transport=transport,
        write_prefixes=(),
    )
    location = source_store.resolve("videos/episode.mp4", role=StorageRole.ARTIFACT)
    observed = source_store.stat(location)
    source_ref = ArtifactRef(
        location=location,
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        sha256=observed.sha256,
        version=observed.version,
    )
    episode = _episode(source_ref)
    accessor = MediaAccessor(
        sources=StoreSet({"dataset": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="worker-media",
            node_id="node-a",
        ),
    )

    lease = accessor.acquire(episode, "observation.images.left_wrist")

    assert lease.path.read_bytes() == b"remote-compressed-video"
    assert episode.media["observation.images.left_wrist"].source_ref == source_ref


def test_dataset_mirror_cache_reuses_exact_media_identity(tmp_path: Path) -> None:
    remote_uri = "oss://dataset-bucket/data/test-dataset"
    transport = FakeOssTransport()
    payload_path = tmp_path / "episode_000000.mp4"
    payload_path.write_bytes(b"remote-compressed-video")
    transport.upload_file(
        bucket="dataset-bucket",
        key="data/test-dataset/videos/chunk-000/camera/episode_000000.mp4",
        local_path=payload_path,
        metadata={},
        forbid_overwrite=True,
    )
    source_store = OssArtifactStore(
        remote_uri,
        transport=transport,
        write_prefixes=(),
    )
    location = source_store.resolve(
        "videos/chunk-000/camera/episode_000000.mp4",
        role=StorageRole.ARTIFACT,
    )
    observed = source_store.stat(location)
    source_ref = ArtifactRef(
        location=location,
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        sha256=observed.sha256,
        version=observed.version,
    )
    dataset_cache_root = tmp_path / "datasets" / "test-dataset"
    dataset_cache_root.mkdir(parents=True)
    episode = _episode(source_ref)
    files = DatasetMirrorMediaFileStore(
        {remote_uri: dataset_cache_root},
        store_id="dataset-cache",
        node_id="node-a",
    )
    accessor = MediaAccessor(
        sources=StoreSet({"dataset": source_store}),
        files=files,
    )

    lease = accessor.acquire(episode, "observation.images.left_wrist")

    expected = lease.path
    assert expected == dataset_cache_root / "videos/chunk-000/camera/episode_000000.mp4"
    assert expected.is_file() and not expected.is_symlink()
    assert lease.path.read_bytes() == b"remote-compressed-video"
    assert lease.materialization.locator == "videos/chunk-000/camera/episode_000000.mp4"
    assert not (dataset_cache_root / "roboflywheel/cache/cache_manifest.json").exists()
    assert not (dataset_cache_root / ".roboflywheel").exists()
    assert not lease.path.with_name("episode_000000.mp4.roboflywheel-cache.json").exists()
    assert episode.media["observation.images.left_wrist"].materializations == (
        lease.materialization,
    )

    transport.objects.clear()
    reused = accessor.acquire(episode, "observation.images.left_wrist")

    assert reused.path == expected
    assert reused.materialization == lease.materialization
    lease.release()
    reused.release()


def test_dataset_mirror_cache_rejects_media_outside_configured_datasets(
    tmp_path: Path,
) -> None:
    source_ref, source_store = _local_source(tmp_path)
    dataset_cache_root = tmp_path / "datasets" / "test-dataset"
    dataset_cache_root.mkdir(parents=True)
    files = DatasetMirrorMediaFileStore(
        {"oss://dataset-bucket/data/test-dataset": dataset_cache_root},
        store_id="dataset-cache",
        node_id="node-a",
    )

    with pytest.raises(DataInvariantError, match="does not belong"):
        files.acquire(source_ref, source_store=source_store)


def test_media_accessor_uses_episode_owned_manifestless_cache(tmp_path: Path) -> None:
    dataset_uri = "oss://dataset-bucket/data/test-dataset"
    transport = FakeOssTransport()
    payload = tmp_path / "episode_000000.mp4"
    payload.write_bytes(b"remote-compressed-video")
    transport.upload_file(
        bucket="dataset-bucket",
        key="data/test-dataset/videos/chunk-000/camera/episode_000000.mp4",
        local_path=payload,
        metadata={},
        forbid_overwrite=True,
    )
    source_store = OssArtifactStore(dataset_uri, transport=transport, write_prefixes=())
    location = source_store.resolve(
        "videos/chunk-000/camera/episode_000000.mp4", role=StorageRole.ARTIFACT
    )
    source_ref = ArtifactRef(
        location=location,
        kind="media",
        size_bytes=0,
        state=ArtifactState.PRESENT_UNVERIFIED,
    )
    mirror = tmp_path / "datasets" / "test-dataset"
    mirror.mkdir(parents=True)
    episode = _episode(source_ref)
    files = DatasetMirrorMediaFileStore(
        {dataset_uri: mirror},
        store_id="dataset-cache",
        node_id="node-a",
    )
    accessor = MediaAccessor(sources=StoreSet({"dataset": source_store}), files=files)
    with accessor.acquire(episode, "observation.images.left_wrist") as lease:
        assert lease.path.read_bytes() == b"remote-compressed-video"
    assert lease.path == mirror / "videos/chunk-000/camera/episode_000000.mp4"
    assert lease.path.is_file() and not lease.path.is_symlink()
    assert not (mirror / "roboflywheel/cache/cache_manifest.json").exists()


def test_accessor_leaves_missing_view_policy_to_the_operator(tmp_path: Path) -> None:
    source_ref, source_store = _local_source(tmp_path)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="worker-media",
            node_id="node-a",
        ),
    )

    with pytest.raises(EpisodeDataError, match="does not declare media key"):
        accessor.acquire(_episode(None), "observation.images.right_wrist")


def test_accessor_measures_a_declared_source_on_first_access(tmp_path: Path) -> None:
    source_ref, source_store = _declared_source(tmp_path)
    episode = _episode(source_ref)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="worker-media",
            node_id="node-a",
        ),
    )

    lease = accessor.acquire(episode, "observation.images.left_wrist")

    assert lease.path.read_bytes() == b"compressed-video"
    measured = episode.media["observation.images.left_wrist"].source_ref
    assert measured.size_bytes == len(b"compressed-video")
    assert measured.version is not None


def test_accessor_reports_a_missing_declared_source_as_episode_data(tmp_path: Path) -> None:
    source_ref, source_store = _declared_source(tmp_path, payload=None)
    episode = _episode(source_ref)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="worker-media",
            node_id="node-a",
        ),
    )

    with pytest.raises(EpisodeDataError, match="source does not exist") as excinfo:
        accessor.acquire(episode, "observation.images.left_wrist")

    message = str(excinfo.value)
    assert episode.episode_uid in message
    assert "observation.images.left_wrist" in message
    assert source_ref.location.uri in message


@pytest.mark.parametrize("direct", [False, True])
def test_first_measurement_binds_actual_shared_scope_and_keeps_it_frozen(tmp_path, direct):
    source_ref, _ = _declared_source(tmp_path)
    shared = PosixArtifactStore(tmp_path / "source", scope=StorageScope.CLUSTER_SHARED)
    episode = _episode(source_ref)
    files = (
        DirectPosixMediaFileStore(store_id="source-media", node_id="node-a")
        if direct
        else LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a")
    )
    accessor = MediaAccessor(sources=StoreSet({"source": shared}), files=files)
    with accessor.acquire(episode, "observation.images.left_wrist") as lease:
        assert lease.path.read_bytes() == b"compressed-video"
    measured = episode.media["observation.images.left_wrist"].source_ref
    assert measured.location.scope is StorageScope.CLUSTER_SHARED
    assert measured.location.uri == source_ref.location.uri
    assert measured.size_bytes == len(b"compressed-video") and measured.version is not None
    local = PosixArtifactStore(tmp_path / "source", scope=StorageScope.NODE_LOCAL)
    changed = MediaAccessor(
        sources=StoreSet({"source": local}),
        files=DirectPosixMediaFileStore(store_id="source-media", node_id="node-a"),
    )
    with pytest.raises(DataInvariantError, match="backend/scope differs"):
        changed.acquire(episode, "observation.images.left_wrist")
    assert episode.media["observation.images.left_wrist"].source_ref == measured


def test_materialization_rejects_a_source_without_stable_reuse_identity(tmp_path: Path) -> None:
    source_ref, source_store = _local_source(tmp_path)
    unstable = ArtifactRef(
        location=source_ref.location,
        kind="media",
        size_bytes=source_ref.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
    )
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )

    with pytest.raises(DataInvariantError, match="requires sha256 or version"):
        files.acquire(unstable, source_store=source_store)


def test_file_lease_cannot_cross_a_serialization_boundary(tmp_path: Path) -> None:
    source_ref, source_store = _local_source(tmp_path)
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )
    lease = files.acquire(source_ref, source_store=source_store)

    with pytest.raises(TypeError, match="must not be serialized"):
        pickle.dumps(lease)


def test_local_cache_concurrent_acquisition_publishes_without_lock_files(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    source_path = source_root / "episode.mp4"
    source_path.write_bytes(b"compressed-video")

    class ConcurrentSource(CountingPosixArtifactStore):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.barrier = threading.Barrier(4)

        def open_reader(
            self,
            location: StorageLocation,
            *,
            byte_range: ByteRange | None = None,
            expected_version: str | None = None,
        ) -> BinaryIO:
            self.barrier.wait(timeout=3)
            return super().open_reader(
                location,
                byte_range=byte_range,
                expected_version=expected_version,
            )

    source_store = ConcurrentSource(source_root)
    location = source_store.resolve("episode.mp4", role=StorageRole.ARTIFACT)
    observed = source_store.stat(location)
    source_ref = ArtifactRef(
        location=location,
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        version=observed.version,
    )
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        leases = tuple(
            pool.map(
                lambda _: files.acquire(source_ref, source_store=source_store),
                range(4),
            )
        )

    assert source_store.open_count == 4
    assert len({lease.path for lease in leases}) == 1
    assert all(lease.path.read_bytes() == b"compressed-video" for lease in leases)
    assert not (files.root / "locks").exists()
    assert not list(files.root.rglob("*.download"))


def test_local_cache_retries_after_media_publish_before_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.common.media import store as media_store

    source_ref, source_store = _local_source(tmp_path)
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )
    original = media_store._write_cache_metadata

    def interrupted(*args: object, **kwargs: object) -> None:
        raise OSError("interrupted after media publish")

    monkeypatch.setattr(media_store, "_write_cache_metadata", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        files.acquire(source_ref, source_store=source_store)
    monkeypatch.setattr(media_store, "_write_cache_metadata", original)

    target = next(files.root.rglob("*.mp4"))
    metadata = target.with_name(f"{target.name}.json")
    assert not metadata.exists()
    assert (
        media_store._load_cached_identity(target, metadata, source_fingerprint=target.stem) is None
    )
    assert target.read_bytes() == b"compressed-video"

    lease = files.acquire(source_ref, source_store=source_store)
    assert lease.path.read_bytes() == b"compressed-video"
    assert not (files.root / "locks").exists()
    assert not list(files.root.rglob("*.download"))


def test_cache_miss_rejects_a_changed_frozen_source(tmp_path: Path) -> None:
    source_ref, source_store = _local_source(tmp_path)
    source_path = Path(source_ref.location.uri.removeprefix("file://"))
    source_path.write_bytes(b"changed-video!!")
    stat = source_path.stat()
    os.utime(source_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )

    with pytest.raises(DataInvariantError, match="frozen ArtifactRef"):
        files.acquire(source_ref, source_store=source_store)


def test_cache_entry_with_a_truncated_payload_is_rematerialized(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source_ref, source_store = _local_source(tmp_path)
    files = LocalMediaFileStore(
        tmp_path / "cache",
        store_id="worker-media",
        node_id="node-a",
    )
    first = files.acquire(source_ref, source_store=source_store)
    first.path.write_bytes(b"trunc")

    with caplog.at_level(logging.WARNING, logger="recipe.common.media.store"):
        second = files.acquire(source_ref, source_store=source_store)

    assert second.path.read_bytes() == b"compressed-video"
    assert "media cache size mismatch" in caplog.text
