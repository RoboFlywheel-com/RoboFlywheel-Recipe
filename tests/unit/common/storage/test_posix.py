from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import cast

import pytest

from recipe.common.storage import (
    ArtifactConflictError,
    ControlRecordConflictError,
    InvalidStorageLocationError,
    ObjectStat,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    VerificationLevel,
    VerificationStatus,
)
from recipe.common.storage._io import compute_file_identity


@pytest.mark.parametrize("scope", [StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED])
def test_posix_mount_device_version_equivalence_is_scoped(
    tmp_path: Path, scope: StorageScope
) -> None:
    store = PosixArtifactStore(tmp_path, scope=scope)
    first = cast(os.stat_result, SimpleNamespace(st_dev=47, st_ino=11, st_size=5, st_mtime_ns=9))
    second = cast(os.stat_result, SimpleNamespace(st_dev=45, st_ino=11, st_size=5, st_mtime_ns=9))

    observed = ObjectStat(
        location=store.resolve("data", role=StorageRole.ARTIFACT),
        size_bytes=second.st_size,
        version=store._version(second),
    )
    assert store._version(first) == "2f:b:5:9"
    assert observed.version == "2d:b:5:9"
    assert observed.matches_version(store._version(first)) == (scope is StorageScope.CLUSTER_SHARED)


def test_posix_create_or_verify_never_overwrites_a_concurrent_winner(tmp_path: Path) -> None:
    store = PosixArtifactStore(
        tmp_path / "store",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"first-writer")
    second.write_bytes(b"second-writer")
    target = store.resolve("snapshot/shard.bin", role=StorageRole.SNAPSHOT)
    barrier = Barrier(2)

    def commit(path: Path) -> str:
        barrier.wait()
        ref = store.commit_file(path, target, compute_file_identity(path))
        return ref.sha256 or ""

    results: list[str] = []
    failures: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(commit, first), executor.submit(commit, second)]
        for future in futures:
            try:
                results.append(future.result())
            except BaseException as error:
                failures.append(error)

    assert len(results) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], ArtifactConflictError)
    assert Path(target.uri.removeprefix("file://")).read_bytes() in {
        b"first-writer",
        b"second-writer",
    }


def test_posix_store_rejects_escape_and_symlink_traversal(tmp_path: Path) -> None:
    root = tmp_path / "store"
    store = PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL, create=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(InvalidStorageLocationError, match="escapes configured root"):
        store.parse_location(
            (tmp_path / "outside.bin").resolve().as_uri(),
            role=StorageRole.ARTIFACT,
        )
    with pytest.raises((InvalidStorageLocationError, ValueError), match="canonical|symbolic"):
        store.stat(store.resolve("linked/object.bin", role=StorageRole.ARTIFACT))


def test_posix_control_record_cas_allows_exactly_one_concurrent_winner(
    tmp_path: Path,
) -> None:
    store = PosixArtifactStore(
        tmp_path / "store",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    target = store.resolve("catalog/current.json", role=StorageRole.RELEASE_CATALOG)
    baseline = store.write_control_record(target, b"baseline")
    barrier = Barrier(2)

    def replace(payload: bytes) -> tuple[bytes, str]:
        barrier.wait()
        return payload, store.write_control_record(
            target,
            payload,
            expected_version=baseline,
        )

    winners: list[tuple[bytes, str]] = []
    failures: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(replace, payload) for payload in (b"first", b"second")]
        for future in futures:
            try:
                winners.append(future.result())
            except BaseException as error:
                failures.append(error)

    assert len(winners) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], ControlRecordConflictError)
    observed = store.read_control_record(target)
    assert observed.payload == winners[0][0]
    assert observed.version == winners[0][1]


def test_posix_verification_reports_structured_conflict(tmp_path: Path) -> None:
    store = PosixArtifactStore(
        tmp_path / "store",
        scope=StorageScope.NODE_LOCAL,
        create=True,
    )
    source = tmp_path / "source.bin"
    source.write_bytes(b"original")
    target = store.resolve("objects/source.bin", role=StorageRole.ARTIFACT)
    ref = store.commit_file(source, target, compute_file_identity(source))
    Path(target.uri.removeprefix("file://")).write_bytes(b"modified")

    result = store.verify(ref, level=VerificationLevel.IDENTITY)

    assert result.valid is False
    assert result.status is VerificationStatus.CONFLICT


def test_compute_file_identity_raises_file_not_found_for_missing_source(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        compute_file_identity(tmp_path / "missing.bin")


@pytest.mark.parametrize("scope", [StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED])
def test_posix_client_device_change_preserves_only_shared_versions(tmp_path, scope):
    from dataclasses import replace

    from recipe.common.storage import StoragePreconditionFailedError, StoreSet
    from recipe.common.storage.artifacts import TrainingArtifacts
    from recipe.common.storage.download import download_frozen_artifact
    from recipe.common.storage.sources import ArtifactStoreDatasetSource

    store = PosixArtifactStore(tmp_path / "store", scope=scope, create=True)
    source = tmp_path / "source"
    source.write_bytes(b"original bytes")
    ref = store.commit_file(
        source, store.resolve("data", role=StorageRole.ARTIFACT), compute_file_identity(source)
    )
    assert ref.version is not None
    parts = ref.version.split(":")
    parts[0] = format(int(parts[0], 16) + 1, "x")
    producer_ref = replace(ref, version=":".join(parts))
    artifacts = TrainingArtifacts(StoreSet({"out": store}), "out", tmp_path / "scratch")
    original_ref = producer_ref.to_dict()
    if scope is StorageScope.NODE_LOCAL:
        assert not store.verify(producer_ref, level=VerificationLevel.CONTENT).valid
        with pytest.raises(StoragePreconditionFailedError):
            store.open_reader(ref.location, expected_version=producer_ref.version)
        with pytest.raises(ValueError, match="version"), artifacts.local_file(original_ref):
            pytest.fail("local device change accepted")
        with pytest.raises(StoragePreconditionFailedError):
            download_frozen_artifact(
                producer_ref,
                source_store=ArtifactStoreDatasetSource(store),
                target_path=tmp_path / "download",
            )
        return
    assert store.verify(producer_ref, level=VerificationLevel.CONTENT).valid
    with artifacts.local_file(original_ref) as path:
        assert path.read_bytes() == source.read_bytes()
    download_frozen_artifact(
        producer_ref,
        source_store=ArtifactStoreDatasetSource(store),
        target_path=tmp_path / "download",
    )
    assert (tmp_path / "download").read_bytes() == source.read_bytes()
    assert producer_ref.to_dict() == original_ref
    for field in (1, 2, 3):
        changed = list(parts)
        changed[field] = format(int(changed[field], 16) + 1, "x")
        bad = replace(producer_ref, version=":".join(changed))
        assert not store.verify(bad, level=VerificationLevel.CONTENT).valid
        with pytest.raises(StoragePreconditionFailedError):
            store.open_reader(ref.location, expected_version=bad.version)
    # Preserving metadata cannot hide changed bytes, even when device differs.
    import os

    target = tmp_path / "store/data"
    before = target.stat()
    target.write_bytes(b"modified bytes")
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert not store.verify(producer_ref, level=VerificationLevel.CONTENT).valid
    with pytest.raises(ValueError, match="content identity"), artifacts.local_file(original_ref):
        pytest.fail("modified shared artifact accepted")


@pytest.mark.parametrize("scope", [StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED])
def test_source_scope_drift_rejected_before_direct_media_or_download(tmp_path, scope):
    from dataclasses import replace

    from recipe.common.core.errors import DataInvariantError
    from recipe.common.media.store import DirectPosixMediaFileStore
    from recipe.common.storage import StoragePreconditionFailedError
    from recipe.common.storage.download import download_frozen_artifact
    from recipe.common.storage.sources import ArtifactStoreDatasetSource

    store = PosixArtifactStore(tmp_path / "store", scope=scope, create=True)
    path = tmp_path / "source"
    path.write_bytes(b"frozen source")
    ref = store.commit_file(
        path, store.resolve("data", role=StorageRole.ARTIFACT), compute_file_identity(path)
    )
    other_scope = (
        StorageScope.NODE_LOCAL
        if scope is StorageScope.CLUSTER_SHARED
        else StorageScope.CLUSTER_SHARED
    )
    historical = replace(ref, kind="media", location=replace(ref.location, scope=other_scope))
    media = DirectPosixMediaFileStore(store_id="test", node_id="test")
    with pytest.raises(DataInvariantError, match="backend/scope"):
        media.acquire(historical, source_store=store)
    target = tmp_path / "download"
    with pytest.raises(StoragePreconditionFailedError, match="backend/scope"):
        download_frozen_artifact(
            historical, source_store=ArtifactStoreDatasetSource(store), target_path=target
        )
    assert not target.exists()
