"""Manifest-free Dataset mirrors with complete-file publication."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from recipe.common.storage.cache.types import CacheError
from recipe.common.utils.filesystem import fsync_directory


@dataclass(frozen=True, slots=True)
class FrozenCacheObject:
    dataset_uri: str
    relative_key: str
    source_identity: str
    size_bytes: int
    expected_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.dataset_uri or not self.source_identity:
            raise ValueError("cache object requires Dataset and source identity")
        relative = PurePosixPath(self.relative_key)
        if (
            not self.relative_key
            or relative.is_absolute()
            or any(part in {"", ".", ".."} for part in self.relative_key.split("/"))
            or "\\" in self.relative_key
        ):
            raise ValueError("cache object relative_key is unsafe")
        if isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise ValueError("cache object size_bytes must be non-negative")
        if self.expected_sha256 is not None and (
            len(self.expected_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.expected_sha256)
        ):
            raise ValueError("cache object expected_sha256 must be lowercase SHA-256")

    @property
    def identity(self) -> str:
        payload = json.dumps(
            [
                self.dataset_uri,
                self.relative_key,
                self.source_identity,
                self.size_bytes,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class CompleteCacheObject:
    path: Path
    size_bytes: int
    sha256: str | None
    hit: bool


class ImmutableCacheStore:
    """Publish downloaded files at original Dataset paths without a shared manifest."""

    def __init__(self) -> None:
        self._bound_views: dict[str, Path] = {}

    def object_path(self, source: FrozenCacheObject) -> Path:
        view_root = self.dataset_view_root(source.dataset_uri)
        if view_root is None:
            raise CacheError("Dataset view root was not bound before cache access")
        path = view_root.joinpath(*PurePosixPath(source.relative_key).parts)
        self._check_view_containment(path, view_root)
        return path

    def bind_dataset_view(self, dataset_uri: str, view_root: Path) -> None:
        """Bind a Dataset URI to its configured mirror root for this store instance."""

        expected_root = view_root.expanduser().resolve(strict=False)
        if view_root.is_symlink():
            raise CacheError("Dataset mirror root must not be a symbolic link")
        existing = self._bound_views.get(dataset_uri)
        if existing is not None:
            if existing != expected_root:
                raise CacheError("Dataset view root changed for an existing cache identity")
            return
        self._bound_views[dataset_uri] = expected_root

    def dataset_view_root(self, dataset_uri: str) -> Path | None:
        return self._bound_views.get(dataset_uri)

    def load(self, source: FrozenCacheObject) -> CompleteCacheObject | None:
        path = self.object_path(source)
        marker = _marker_path(path)
        if marker.is_symlink():
            raise CacheError(f"cache completion marker is a symbolic link: {marker}")
        if not marker.is_file():
            return None
        if path.is_symlink():
            raise CacheError(f"cache object has a symbolic link: {path}")
        try:
            record = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise CacheError(f"cache completion marker is invalid: {marker}") from error
        if not isinstance(record, dict) or record.get("schema_version") != "4":
            raise CacheError(f"cache completion marker identity differs: {marker}")
        if record.get("source_identity") != source.identity:
            return None
        if record.get("size_bytes") != source.size_bytes:
            raise CacheError(f"cache completion marker identity differs: {marker}")
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size != source.size_bytes:
            raise CacheError(f"cache object size differs: {path}")
        return CompleteCacheObject(path, size, source.expected_sha256, hit=True)

    def materialize(
        self,
        source: FrozenCacheObject,
        *,
        downloader: Callable[[BinaryIO], None] | None = None,
        path_downloader: Callable[[Path], None] | None = None,
    ) -> CompleteCacheObject:
        """Publish a complete file at its original Dataset path."""

        if (downloader is None) == (path_downloader is None):
            raise ValueError("exactly one cache downloader must be provided")

        hit = self.load(source)
        if hit is not None:
            return hit
        path = self.object_path(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        view_root = self.dataset_view_root(source.dataset_uri)
        assert view_root is not None
        self._check_view_containment(path, view_root)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.download")
        marker_temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.marker")
        try:
            # A peer may have published after the first cache lookup.
            hit = self.load(source)
            if hit is not None:
                return hit
            if path_downloader is not None:
                path_downloader(temporary)
                with temporary.open("rb") as downloaded:
                    os.fsync(downloaded.fileno())
            else:
                assert downloader is not None
                with temporary.open("xb") as writer:
                    downloader(writer)
                    writer.flush()
                    os.fsync(writer.fileno())
            size = temporary.stat().st_size
            if size != source.size_bytes:
                raise CacheError(f"downloaded cache object identity differs: {path}")
            hit = self.load(source)
            if hit is not None:
                return hit
            if path.is_symlink():
                raise CacheError("Dataset path contains a symbolic link")
            if path.exists():
                os.replace(temporary, path)
            else:
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    if path.stat().st_size != size:
                        raise CacheError(
                            f"concurrent cache object has different size: {path}"
                        ) from None
            fsync_directory(path.parent)
            record = {
                "schema_version": "4",
                "source_identity": source.identity,
                "size_bytes": size,
                "relative_key": source.relative_key,
            }
            with marker_temp.open("xb") as writer:
                writer.write(json.dumps(record, sort_keys=True).encode("utf-8"))
                writer.flush()
                os.fsync(writer.fileno())
            os.replace(marker_temp, _marker_path(path))
            fsync_directory(path.parent)
            published = self.load(source)
            if published is None:
                raise CacheError(f"cache completion marker conflicts: {path}")
            return CompleteCacheObject(path, size, source.expected_sha256, hit=False)
        finally:
            temporary.unlink(missing_ok=True)
            marker_temp.unlink(missing_ok=True)

    def _check_view_containment(self, path: Path, view_root: Path) -> None:
        if not path.is_relative_to(view_root) or view_root.is_symlink():
            raise CacheError("Dataset object escapes its mirror root")
        current = path.parent
        while current != view_root.parent:
            if current.is_symlink():
                raise CacheError(f"Dataset object parent is a symbolic link: {current}")
            current = current.parent


def _marker_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.complete.json")
