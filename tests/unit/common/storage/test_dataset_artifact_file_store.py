from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
)
from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.common.storage.errors import StoragePreconditionFailedError


def _reference(store: PosixArtifactStore, key: str) -> ArtifactRef:
    location = store.resolve(key, role=StorageRole.ARTIFACT)
    observed = store.stat(location)
    return ArtifactRef(
        location=location,
        kind="dataset_metadata" if key.startswith("meta/") else "parquet",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        version=observed.version,
    )


def test_original_path_hit_and_missing_file_redownload(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    key = "data/chunk-000/episode_000000.parquet"
    source_path = source_root / key
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"episode-zero")
    source_store = PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED)
    source = _reference(source_store, key)
    files = ManifestlessDatasetArtifactFileStore(
        {source_store.root_uri: tmp_path / "datasets" / "dataset"},
    )

    first = files.acquire(source, source_store=source_store)
    assert first.path == tmp_path / "datasets" / "dataset" / key
    assert first.path.read_bytes() == b"episode-zero"
    assert not first.hit
    assert files.acquire(source, source_store=source_store).hit

    first.path.unlink()
    first.path.with_name(first.path.name + ".complete.json").unlink()
    source_path.write_bytes(b"changed-source")
    with pytest.raises(StoragePreconditionFailedError):
        files.acquire(source, source_store=source_store)


def test_sequential_runs_replace_changed_version_and_retain_files(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    key = "meta/info.json"
    source_path = source_root / key
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"first")
    source_store = PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED)
    view = tmp_path / "datasets" / "dataset"

    first = ManifestlessDatasetArtifactFileStore({source_store.root_uri: view}).acquire(
        _reference(source_store, key), source_store=source_store
    )
    assert first.path.read_bytes() == b"first"

    source_path.write_bytes(b"later")
    second = ManifestlessDatasetArtifactFileStore({source_store.root_uri: view}).acquire(
        _reference(source_store, key), source_store=source_store
    )
    assert second.path == first.path
    assert second.path.read_bytes() == b"later"
    assert not (tmp_path / "cache" / "cache-v2").exists()
