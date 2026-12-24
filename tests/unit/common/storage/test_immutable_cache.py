from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.storage.cache.immutable import FrozenCacheObject, ImmutableCacheStore
from recipe.common.storage.cache.types import CacheError


def _source(version: str = "v1", *, episode: str = "episode-1") -> FrozenCacheObject:
    return FrozenCacheObject(
        dataset_uri="oss://bucket/dataset",
        relative_key=f"data/{episode}.parquet",
        source_identity=version,
        size_bytes=4,
    )


def _store(tmp_path: Path) -> ImmutableCacheStore:
    store = ImmutableCacheStore()
    store.bind_dataset_view("oss://bucket/dataset", tmp_path / "datasets" / "dataset")
    return store


def test_cache_keeps_completed_episodes_without_automatic_eviction(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _source(episode="episode-1")
    second = _source(episode="episode-2")

    assert not store.materialize(first, downloader=lambda writer: writer.write(b"data")).hit
    assert not store.materialize(second, downloader=lambda writer: writer.write(b"next")).hit

    assert store.load(first) is not None
    assert store.load(second) is not None
    assert store.object_path(first).read_bytes() == b"data"
    assert store.object_path(second).read_bytes() == b"next"


def test_changed_source_version_redownloads_at_original_path(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _source("v1")
    second = _source("v2")
    store.materialize(first, downloader=lambda writer: writer.write(b"data"))
    assert store.load(second) is None

    result = store.materialize(second, downloader=lambda writer: writer.write(b"next"))

    assert not result.hit
    assert result.path == store.object_path(first)
    assert result.path.read_bytes() == b"next"
    assert store.load(second) is not None
    assert store.load(first) is None


def test_same_dataset_name_from_another_source_is_not_a_cache_hit(tmp_path: Path) -> None:
    root = tmp_path / "cache" / "dataset"
    first = FrozenCacheObject("oss://bucket-a/input/dataset", "meta/info.json", "v1", 4)
    second = FrozenCacheObject("oss://bucket-b/input/dataset", "meta/info.json", "v1", 4)
    first_store = ImmutableCacheStore()
    first_store.bind_dataset_view(first.dataset_uri, root)
    first_store.materialize(first, downloader=lambda writer: writer.write(b"data"))

    second_store = ImmutableCacheStore()
    second_store.bind_dataset_view(second.dataset_uri, root)
    assert second_store.load(second) is None


def test_failed_download_does_not_publish_a_hit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    source = _source()

    with pytest.raises(CacheError, match="identity differs"):
        store.materialize(source, downloader=lambda writer: writer.write(b"short"))

    assert store.load(source) is None
    assert not store.object_path(source).exists()
    assert not tuple(store.object_path(source).parent.glob("*.complete.json"))


def test_missing_marker_is_a_cache_miss(tmp_path: Path) -> None:
    store = _store(tmp_path)
    source = _source()
    path = store.object_path(source)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"data")

    assert store.load(source) is None
    result = store.materialize(source, downloader=lambda writer: writer.write(b"data"))
    assert result.path == path
    assert store.load(source) is not None
