"""POSIX media-file materialization behind a backend-neutral store contract."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import NoReturn, Protocol
from urllib.parse import unquote, urlsplit

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import (
    MaterializationRef,
    MaterializedFileIdentity,
    MediaMaterializationTier,
)
from recipe.common.storage import (
    ArtifactConflictError,
    ArtifactRef,
    StorageBackend,
    StorageRole,
    StorageScope,
)
from recipe.common.storage.cache.artifacts import _source_identity
from recipe.common.storage.cache.immutable import FrozenCacheObject, ImmutableCacheStore
from recipe.common.storage.models import ObjectStat
from recipe.common.storage.sources import DatasetSource
from recipe.common.utils.filesystem import fsync_directory as _fsync_directory

_CACHE_METADATA_SCHEMA_VERSION = "2"
_COPY_BUFFER_SIZE = 1024 * 1024
_SAFE_SUFFIX = re.compile(r"^\.[A-Za-z0-9]{1,10}$")
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FileLease:
    """Process-local handle to a currently usable compressed media file.

    This handle must not cross Ray or checkpoint bounds.
    """

    path: Path
    materialization: MaterializationRef
    # Half-open (left, top, right, bottom) rectangle before synthetic padding.
    video_content_box: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if not self.path.is_absolute():
            raise ValueError("FileLease path must be absolute")
        if not isinstance(self.materialization, MaterializationRef):
            raise TypeError("materialization must be a MaterializationRef")

    def __enter__(self) -> FileLease:
        return self

    def release(self) -> None:
        """Close the process-local use scope."""

    def __exit__(self, *_: object) -> None:
        self.release()

    def __reduce__(self) -> NoReturn:
        raise TypeError("FileLease is process-local and must not be serialized")


class MediaFileStore(Protocol):
    """Materialize one source ArtifactRef as a process-local file lease."""

    def acquire(self, source_ref: ArtifactRef, *, source_store: DatasetSource) -> FileLease:
        """Return a validated local file, downloading it on cache miss."""


class DatasetMirrorMediaFileStore:
    """Lazy direct media mirror that preserves each Dataset-relative path.

    Episode-rate media reads never enter the managed cache: its shared-manifest
    read-modify-write and cluster-wide lifecycle flock convoy worker tasks on
    shared NFS. Mirror files are addressed by their Dataset-relative path and published
    atomically, so hits are read directly and misses seed through a unique
    sibling temporary file plus atomic rename; concurrent seeders write
    identical validated bytes. The run/ownership metadata is retained only for
    interface stability with the original managed-store contract.
    """

    def __init__(
        self,
        dataset_roots: Mapping[str, str | Path],
        *,
        store_id: str,
        node_id: str,
    ) -> None:
        _validate_store_identity(store_id=store_id, node_id=node_id)
        if not isinstance(dataset_roots, Mapping) or not dataset_roots:
            raise ValueError("dataset_roots must be a non-empty mapping")

        routes: list[tuple[str, Path]] = []
        seen_roots: set[Path] = set()
        for dataset_uri, configured_root in dataset_roots.items():
            normalized_uri = _normalize_dataset_uri(dataset_uri)
            root = Path(configured_root).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise ValueError(f"dataset cache root is not a directory: {root}")
            if root in seen_roots:
                raise ValueError(f"dataset cache root is assigned more than once: {root}")
            seen_roots.add(root)
            routes.append((normalized_uri, root))

        self._routes = tuple(sorted(routes, key=lambda route: len(route[0]), reverse=True))
        self._store_id = store_id
        self._node_id = node_id
        self._immutable = ImmutableCacheStore()

    @property
    def dataset_roots(self) -> Mapping[str, Path]:
        return {dataset_uri: root for dataset_uri, root in self._routes}

    def acquire(
        self,
        source_ref: ArtifactRef,
        *,
        source_store: DatasetSource,
    ) -> FileLease:
        """Download one Episode-owned media object on miss."""

        _validate_media_acquisition(source_ref, source_store)
        dataset_uri, dataset_root, relative_path = self._resolve_target(source_ref.location.uri)
        self._immutable.bind_dataset_view(dataset_uri, dataset_root)
        source = source_store.parse_location(source_ref.location.uri, role=StorageRole.ARTIFACT)
        if source_ref.version is None and source_ref.sha256 is None:
            observed = source_store.stat(source)
            source_ref = replace(
                source_ref,
                size_bytes=observed.size_bytes,
                version=observed.version,
                sha256=observed.sha256,
            )
        frozen = FrozenCacheObject(
            dataset_uri=dataset_uri,
            relative_key=relative_path.as_posix(),
            source_identity=_source_identity(source_ref),
            size_bytes=source_ref.size_bytes,
            expected_sha256=source_ref.sha256,
        )

        def download_immutable(writer: object) -> None:
            observed = source_store.stat(source)
            _validate_frozen_source(source_ref, observed=observed)
            with source_store.open_reader(source, expected_version=source_ref.version) as reader:
                remaining = source_ref.size_bytes
                while chunk := reader.read(_COPY_BUFFER_SIZE):
                    if len(chunk) > remaining:
                        raise ArtifactConflictError(
                            f"media source exceeded frozen size: {source.uri}"
                        )
                    writer.write(chunk)  # type: ignore[attr-defined]
                    remaining -= len(chunk)
                if remaining:
                    raise ArtifactConflictError(
                        f"media source ended before frozen size: {source.uri}"
                    )

        complete = self._immutable.materialize(
            frozen,
            downloader=download_immutable,
        )
        materialization = MaterializationRef(
            tier=MediaMaterializationTier.LOCAL_FILE,
            store_id=self._store_id,
            locator=relative_path.as_posix(),
            identity=MaterializedFileIdentity(
                size_bytes=complete.size_bytes, sha256=complete.sha256
            ),
            node_id=self._node_id,
        )
        return FileLease(path=complete.path, materialization=materialization)

    def _resolve_target(self, source_uri: str) -> tuple[str, Path, PurePosixPath]:
        for dataset_uri, dataset_root in self._routes:
            relative_path = _relative_uri_path(source_uri, dataset_uri=dataset_uri)
            if relative_path is not None:
                return dataset_uri, dataset_root, relative_path
        raise DataInvariantError(
            f"media source URI does not belong to a configured dataset: {source_uri}"
        )


class DirectPosixMediaFileStore:
    """Use an existing local/NAS media file without creating a cache copy."""

    def __init__(self, *, store_id: str, node_id: str) -> None:
        _validate_store_identity(store_id=store_id, node_id=node_id)
        self._store_id = store_id
        self._node_id = node_id

    def acquire(
        self,
        source_ref: ArtifactRef,
        *,
        source_store: DatasetSource,
        episode_uid: str | None = None,
    ) -> FileLease:
        """Validate one POSIX source and lease its original path directly."""

        _validate_media_acquisition(source_ref, source_store)
        if source_store.backend is not StorageBackend.POSIX:
            raise DataInvariantError(
                "direct POSIX media access cannot read a non-POSIX source: "
                f"{source_ref.location.uri}"
            )
        source = source_store.parse_location(
            source_ref.location.uri,
            role=StorageRole.ARTIFACT,
        )
        observed = source_store.stat(source)
        _validate_frozen_source(source_ref, observed=observed)

        path = Path(unquote(urlsplit(source.uri).path))
        try:
            path = path.resolve(strict=True)
        except OSError as error:
            raise DataInvariantError(f"POSIX media source is unavailable: {source.uri}") from error
        if not path.is_file():
            raise DataInvariantError(f"POSIX media source is not a regular file: {source.uri}")

        observed_after = source_store.stat(source)
        if observed_after.version != observed.version:
            raise DataInvariantError(f"POSIX media source changed while reading: {source.uri}")
        _validate_frozen_source(
            source_ref,
            observed=replace(observed_after, size_bytes=path.stat().st_size),
        )
        identity = MaterializedFileIdentity(
            size_bytes=observed_after.size_bytes,
            sha256=source_ref.sha256 or observed_after.sha256,
        )

        shared = source_store.scope is StorageScope.CLUSTER_SHARED
        materialization = MaterializationRef(
            tier=(
                MediaMaterializationTier.SHARED_FILE
                if shared
                else MediaMaterializationTier.LOCAL_FILE
            ),
            store_id=self._store_id,
            locator=source.uri,
            identity=identity,
            node_id=None if shared else self._node_id,
        )
        return FileLease(path=path, materialization=materialization)


class LocalMediaFileStore:
    """Deterministic cache for compressed media artifacts."""

    def __init__(
        self,
        root: str | Path,
        *,
        store_id: str,
        node_id: str,
    ) -> None:
        _validate_store_identity(store_id=store_id, node_id=node_id)
        candidate = Path(root).expanduser()
        candidate.mkdir(parents=True, exist_ok=True)
        self._root = candidate.resolve(strict=True)
        if not self._root.is_dir():
            raise ValueError(f"media cache root is not a directory: {self._root}")
        self._store_id = store_id
        self._node_id = node_id
        (self._root / "objects").mkdir(exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def store_id(self) -> str:
        return self._store_id

    @property
    def node_id(self) -> str:
        return self._node_id

    def acquire(
        self,
        source_ref: ArtifactRef,
        *,
        source_store: DatasetSource,
        episode_uid: str | None = None,
    ) -> FileLease:
        """Return a cache hit or atomically publish an exact source object."""

        _validate_media_acquisition(source_ref, source_store)

        source_fingerprint = _source_fingerprint(source_ref)
        relative_path = _cache_relative_path(source_ref, source_fingerprint)
        target = self._root.joinpath(*relative_path.parts)
        metadata_path = target.with_name(f"{target.name}.json")
        identity = _load_cached_identity(
            target,
            metadata_path,
            source_fingerprint=source_fingerprint,
        )
        if identity is None:
            target.parent.mkdir(parents=True, exist_ok=True)
            identity = _load_cached_identity(
                target, metadata_path, source_fingerprint=source_fingerprint
            )
            if identity is None:
                identity = _download_media(
                    source_ref,
                    source_store=source_store,
                    target=target,
                )
                _write_cache_metadata(
                    metadata_path,
                    source_fingerprint=source_fingerprint,
                    identity=identity,
                )

        materialization = MaterializationRef(
            tier=MediaMaterializationTier.LOCAL_FILE,
            store_id=self._store_id,
            locator=relative_path.as_posix(),
            identity=identity,
            node_id=self._node_id,
        )
        return FileLease(path=target, materialization=materialization)


def _validate_store_identity(
    *,
    store_id: str,
    node_id: str,
) -> None:
    if not isinstance(store_id, str) or not store_id.strip():
        raise ValueError("store_id must be a non-empty string")
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError("node_id must be a non-empty string")


def _validate_media_acquisition(
    source_ref: ArtifactRef,
    source_store: DatasetSource,
) -> None:
    if not isinstance(source_ref, ArtifactRef):
        raise TypeError("source_ref must be an ArtifactRef")
    if not isinstance(source_store, DatasetSource):
        raise TypeError("source_store must be a DatasetSource")
    if source_ref.kind != "media":
        raise ValueError("media file stores only accept media ArtifactRefs")


def _normalize_dataset_uri(dataset_uri: str) -> str:
    if not isinstance(dataset_uri, str) or not dataset_uri.strip():
        raise ValueError("dataset URI must be a non-empty string")
    parsed = urlsplit(dataset_uri)
    if not parsed.scheme or parsed.query or parsed.fragment:
        raise ValueError(f"invalid dataset URI: {dataset_uri!r}")
    if not parsed.path or parsed.path == "/":
        raise ValueError(f"dataset URI must identify a path: {dataset_uri!r}")
    return dataset_uri.rstrip("/")


def _relative_uri_path(source_uri: str, *, dataset_uri: str) -> PurePosixPath | None:
    source = urlsplit(source_uri)
    dataset = urlsplit(dataset_uri)
    if (source.scheme, source.netloc) != (dataset.scheme, dataset.netloc):
        return None
    if source.query or source.fragment:
        raise DataInvariantError(f"media source URI cannot contain query or fragment: {source_uri}")
    prefix = dataset.path.rstrip("/")
    if not source.path.startswith(f"{prefix}/"):
        return None
    encoded_relative = source.path[len(prefix) + 1 :]
    parts: list[str] = []
    for encoded_part in encoded_relative.split("/"):
        part = unquote(encoded_part)
        if not part or part in {".", ".."} or "/" in part or "\\" in part or "\x00" in part:
            raise DataInvariantError(f"unsafe media source path: {source_uri}")
        parts.append(part)
    if not parts:
        raise DataInvariantError(f"media source URI has no dataset-relative path: {source_uri}")
    return PurePosixPath(*parts)


def _load_cached_identity(
    target: Path,
    metadata_path: Path,
    *,
    source_fingerprint: str,
) -> MaterializedFileIdentity | None:
    entry = _load_cached_entry(target, metadata_path, source_fingerprint=source_fingerprint)
    return entry[0] if entry is not None else None


def _load_cached_entry(
    target: Path,
    metadata_path: Path,
    *,
    source_fingerprint: str,
) -> tuple[MaterializedFileIdentity, Mapping[str, object]] | None:
    # A peer may still be publishing this entry; a miss must not delete its files.
    if not target.is_file() or not metadata_path.is_file():
        return None
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        identity = _identity_from_cache_metadata(
            raw,
            expected_source_fingerprint=source_fingerprint,
        )
        observed_size = target.stat().st_size
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        _LOGGER.warning("media cache metadata rejected path=%s", target, exc_info=True)
        return None
    if observed_size != identity.size_bytes:
        _LOGGER.warning(
            "media cache size mismatch path=%s observed_bytes=%d expected_bytes=%d",
            target,
            observed_size,
            identity.size_bytes,
        )
        return None
    return identity, raw


def _download_media(
    source_ref: ArtifactRef,
    *,
    source_store: DatasetSource,
    target: Path,
) -> MaterializedFileIdentity:
    source = source_store.parse_location(
        source_ref.location.uri,
        role=StorageRole.ARTIFACT,
    )
    observed = source_store.stat(source)
    _validate_frozen_source(source_ref, observed=observed)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".download",
            delete=False,
        ) as writer:
            temporary_path = Path(writer.name)
            size_bytes = 0
            with source_store.open_reader(source, expected_version=source_ref.version) as reader:
                while chunk := reader.read(_COPY_BUFFER_SIZE):
                    writer.write(chunk)
                    size_bytes += len(chunk)
            writer.flush()
            os.fsync(writer.fileno())

        identity = MaterializedFileIdentity(size_bytes=size_bytes, sha256=source_ref.sha256)
        if identity.size_bytes != source_ref.size_bytes:
            raise DataInvariantError(
                f"media source size changed while reading {source_ref.location.uri!r}"
            )
        os.replace(temporary_path, target)
        temporary_path = None
        _fsync_directory(target.parent)
        return identity
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _source_fingerprint(source_ref: ArtifactRef) -> str:
    if source_ref.sha256 is None and source_ref.version is None:
        raise DataInvariantError(
            "media ArtifactRef requires sha256 or version for deterministic cache reuse"
        )
    return canonical_digest(source_ref.to_dict())


def _cache_relative_path(source_ref: ArtifactRef, fingerprint: str) -> PurePosixPath:
    suffix = PurePosixPath(unquote(urlsplit(source_ref.location.uri).path)).suffix
    if _SAFE_SUFFIX.fullmatch(suffix) is None:
        suffix = ".bin"
    return PurePosixPath("objects", fingerprint[:2], fingerprint[2:4], f"{fingerprint}{suffix}")


def _validate_frozen_source(
    source_ref: ArtifactRef,
    *,
    observed: ObjectStat,
) -> None:
    if (
        observed.location.backend is not source_ref.location.backend
        or observed.location.scope is not source_ref.location.scope
    ):
        raise DataInvariantError("media source backend/scope differs from frozen ArtifactRef")
    if observed.size_bytes != source_ref.size_bytes:
        raise DataInvariantError(
            f"media source size no longer matches frozen ArtifactRef: {source_ref.location.uri}"
        )
    if source_ref.version is not None and not observed.matches_version(source_ref.version):
        raise DataInvariantError(
            f"media source version no longer matches frozen ArtifactRef: {source_ref.location.uri}"
        )
    if (
        source_ref.sha256 is not None
        and observed.sha256 is not None
        and observed.sha256 != source_ref.sha256
    ):
        raise DataInvariantError(
            f"media source checksum no longer matches frozen ArtifactRef: {source_ref.location.uri}"
        )


def _write_cache_metadata(
    path: Path,
    *,
    source_fingerprint: str,
    identity: MaterializedFileIdentity,
    video_content_box: tuple[int, int, int, int] | None = None,
) -> None:
    metadata: dict[str, object] = {
        "identity": {"size_bytes": identity.size_bytes, "sha256": identity.sha256},
        "schema_version": _CACHE_METADATA_SCHEMA_VERSION,
        "source_fingerprint": source_fingerprint,
    }
    if video_content_box is not None:
        metadata["video_content_box"] = video_content_box
    payload = (
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        + b"\n"
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as writer:
            temporary_path = Path(writer.name)
            writer.write(payload)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        _fsync_directory(path.parent)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _identity_from_cache_metadata(
    raw: object,
    *,
    expected_source_fingerprint: str,
) -> MaterializedFileIdentity:
    if not isinstance(raw, Mapping):
        raise ValueError("media cache metadata must be a mapping")
    if raw.get("schema_version") not in {"1", _CACHE_METADATA_SCHEMA_VERSION}:
        raise ValueError("unsupported media cache metadata schema")
    if raw.get("source_fingerprint") != expected_source_fingerprint:
        raise ValueError("media cache metadata belongs to a different source")
    identity = raw.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("media cache identity must be a mapping")
    size_bytes = identity.get("size_bytes")
    sha256 = identity.get("sha256")
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
        raise ValueError("media cache size_bytes must be an integer")
    if sha256 is not None and not isinstance(sha256, str):
        raise ValueError("media cache sha256 must be a string or null")
    return MaterializedFileIdentity(size_bytes=size_bytes, sha256=sha256)
