from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe.common.storage.cache.deletion import (
    delete_complete_file,
    delete_residual_partition,
    prune_empty_mirror_parents,
)
from recipe.common.storage.cache.types import CacheError


def test_exact_delete_requires_completion_marker_and_is_idempotent(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    data = root / "data" / "chunk-000" / "episode_000000.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"payload")
    relative = "data/chunk-000/episode_000000.parquet"

    assert delete_complete_file(root, relative) == (0, 0)
    assert data.exists()
    marker = data.with_name(f"{data.name}.complete.json")
    marker_bytes = json.dumps(
        {
            "schema_version": "4",
            "source_identity": "fixture",
            "relative_key": relative,
            "size_bytes": 7,
        }
    ).encode()
    marker.write_bytes(marker_bytes)
    assert delete_complete_file(root, relative) == (2, len(b"payload") + len(marker_bytes))
    assert delete_complete_file(root, relative) == (0, 0)
    assert not data.exists() and not marker.exists()


def test_delete_rejects_escape_and_symlink(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"safe")
    (root / "linked").symlink_to(outside)
    for relative in ("../outside", "/absolute", "linked", "x//y"):
        with pytest.raises(CacheError):
            delete_complete_file(root, relative)
    assert outside.read_bytes() == b"safe"


def test_residual_partition_keeps_unrelated_sibling(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    first = root / "data" / "chunk-000"
    second = root / "meta"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "episode.parquet").write_bytes(b"data")
    (second / "info.json").write_bytes(b"meta")

    assert delete_residual_partition(root, "data", concurrency=2) == (1, 4)
    assert not (root / "data").exists()
    assert (second / "info.json").read_bytes() == b"meta"


def test_prune_empty_mirror_parents_stops_at_sibling_and_cache_root(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    root = cache_root / "InternData-M1/simulated/agilex/1"
    sibling = cache_root / "InternData-M1/simulated/robotiq/1"
    root.mkdir(parents=True)
    sibling.mkdir(parents=True)
    root.rmdir()

    prune_empty_mirror_parents(root, cache_root)

    assert not root.parent.exists()
    assert sibling.is_dir()
    sibling.rmdir()
    prune_empty_mirror_parents(sibling, cache_root)
    assert cache_root.is_dir()
    assert not (cache_root / "InternData-M1").exists()
    with pytest.raises(CacheError, match="outside cache root"):
        prune_empty_mirror_parents(tmp_path / "outside", cache_root)


def test_peer_removes_marker_between_stat_and_read(tmp_path, monkeypatch):
    root = tmp_path / "mirror"
    root.mkdir()
    data = root / "episode.parquet"
    data.write_bytes(b"data")
    marker = root / "episode.parquet.complete.json"
    marker.write_text(
        json.dumps(
            {
                "schema_version": "4",
                "source_identity": "fixture",
                "relative_key": data.name,
                "size_bytes": 4,
            }
        )
    )
    original = Path.read_text
    deleted = []

    def read(path, *args, **kwargs):
        if path == marker and not deleted:
            deleted.append(True)
            deleted.append(delete_complete_file(root, data.name))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert delete_complete_file(root, data.name) == (0, 0)
    assert deleted[1][0] == 2
    assert not data.exists() and not marker.exists()


@pytest.mark.parametrize("error", [PermissionError("denied"), UnicodeError("bad")])
def test_marker_read_error_is_not_duplicate_deletion(tmp_path, monkeypatch, error):
    root = tmp_path / "mirror"
    root.mkdir()
    marker = root / "episode.complete.json"
    marker.write_text("{}")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(Path, "read_text", fail)
    with pytest.raises(CacheError, match="marker is invalid"):
        delete_complete_file(root, "episode")
    assert marker.exists()


@pytest.mark.parametrize("partition", [False, True])
def test_peer_removes_residual_directory_before_scandir(tmp_path, monkeypatch, partition):
    import os

    from recipe.common.storage.cache.deletion import delete_residual_root

    root = tmp_path / "mirror"
    target = root / "data" if partition else root
    target.mkdir(parents=True)
    scan = os.scandir

    def disappear(path):
        if Path(path) == target:
            target.rmdir()
        return scan(path)

    monkeypatch.setattr(os, "scandir", disappear)
    result = (
        delete_residual_partition(root, "data", concurrency=2)
        if partition
        else delete_residual_root(root, concurrency=2)
    )
    assert result == (0, 0)
    assert not target.exists()


def test_node_local_independent_copies_are_each_deleted(tmp_path):
    copies = [tmp_path / node / "cache" for node in ("ecs-worker-1", "ecs-worker-2")]
    for root in copies:
        root.mkdir(parents=True)
        (root / "episode").write_bytes(b"x")
        (root / "episode.complete.json").write_text(
            json.dumps(
                {
                    "schema_version": "4",
                    "source_identity": "fixture",
                    "relative_key": "episode",
                    "size_bytes": 1,
                }
            )
        )
    assert delete_complete_file(copies[0], "episode")[0] == 2
    assert (copies[1] / "episode").read_bytes() == b"x"
    assert delete_complete_file(copies[1], "episode")[0] == 2
