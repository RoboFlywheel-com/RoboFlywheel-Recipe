"""Collection-scoped Catalog generations persisted locally and published atomically."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from recipe.common.core.contracts import canonical_bytes
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactStore,
    ControlRecordConflictError,
    OutputKind,
    OutputRouter,
    ProducerIdentity,
    ResolvedCollectionTarget,
    StorageError,
    StorageNotFoundError,
    StorageRole,
    StoreCapability,
    StoreSet,
    UnsupportedStorageCapabilityError,
    VerificationLevel,
    join_uri,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.utils.filesystem import fsync_directory as _fsync_directory
from recipe.govern.governance.catalog.errors import CatalogPublicationError
from recipe.govern.governance.catalog.models import CatalogCollection
from recipe.govern.governance.catalog.projection import CatalogProjectionResult, CatalogShard
from recipe.govern.governance.schema import validate_governance_run_id

_LOGGER = logging.getLogger(__name__)


@contextmanager
def _timed_catalog_step(run_id: str, operation: str) -> Iterator[None]:
    started = time.monotonic()
    cpu_started = time.thread_time()
    try:
        yield
    except BaseException:
        _LOGGER.exception(
            "Catalog publication step failed run_id=%s operation=%s "
            "elapsed_seconds=%.3f cpu_seconds=%.3f",
            run_id,
            operation,
            time.monotonic() - started,
            time.thread_time() - cpu_started,
            extra={"event": "catalog.publication_step.failed", "operation": operation},
        )
        raise
    _LOGGER.info(
        "Catalog publication step completed run_id=%s operation=%s "
        "elapsed_seconds=%.3f cpu_seconds=%.3f",
        run_id,
        operation,
        time.monotonic() - started,
        time.thread_time() - cpu_started,
        extra={"event": "catalog.publication_step.completed", "operation": operation},
    )


_CATALOG_MANIFEST_SCHEMA_VERSION = "1"
_CATALOG_LATEST_SCHEMA_VERSION = "1"
_CATALOG_MANIFEST_FILENAME = "catalog_manifest.json"
_CATALOG_LATEST_FILENAME = "latest.json"
_MAX_CAS_ATTEMPTS = 4


@dataclass(frozen=True, slots=True)
class CatalogPublishedShard:
    """One Catalog shard published and verified at its exact generation key."""

    shard_index: int
    file_name: str
    artifact_ref: ArtifactRef
    row_count: int
    min_sort_key: tuple[int, int, str]
    max_sort_key: tuple[int, int, str]

    def __post_init__(self) -> None:
        if not isinstance(self.shard_index, int) or isinstance(self.shard_index, bool):
            raise TypeError("shard_index must be an integer")
        if self.shard_index < 0:
            raise ValueError("shard_index must be non-negative")
        if not isinstance(self.file_name, str) or not self.file_name.strip():
            raise ValueError("file_name must be non-empty")
        if not isinstance(self.artifact_ref, ArtifactRef):
            raise TypeError("artifact_ref must be an ArtifactRef")
        if not isinstance(self.row_count, int) or isinstance(self.row_count, bool):
            raise TypeError("row_count must be an integer")
        if self.row_count <= 0:
            raise ValueError("published Catalog shards must contain at least one row")
        _validate_sort_key(self.min_sort_key, "min_sort_key")
        _validate_sort_key(self.max_sort_key, "max_sort_key")
        if self.min_sort_key > self.max_sort_key:
            raise ValueError("min_sort_key must not be greater than max_sort_key")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_ref": self.artifact_ref.to_dict(),
            "file_name": self.file_name,
            "max_sort_key": list(self.max_sort_key),
            "min_sort_key": list(self.min_sort_key),
            "row_count": self.row_count,
            "shard_index": self.shard_index,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CatalogPublishedShard:
        expected = {
            "artifact_ref",
            "file_name",
            "max_sort_key",
            "min_sort_key",
            "row_count",
            "shard_index",
        }
        if set(raw) != expected:
            raise ValueError("invalid CatalogPublishedShard fields")
        artifact_ref = raw["artifact_ref"]
        file_name = raw["file_name"]
        if not isinstance(artifact_ref, Mapping):
            raise ValueError("Catalog shard artifact_ref must be a mapping")
        if not isinstance(file_name, str) or not file_name:
            raise ValueError("Catalog shard file_name must be non-empty")
        return cls(
            shard_index=_non_negative_int(raw, "shard_index"),
            file_name=file_name,
            artifact_ref=ArtifactRef.from_dict(artifact_ref),
            row_count=_positive_int(raw, "row_count"),
            min_sort_key=_sort_key_from_raw(raw.get("min_sort_key"), "min_sort_key"),
            max_sort_key=_sort_key_from_raw(raw.get("max_sort_key"), "max_sort_key"),
        )


@dataclass(frozen=True, slots=True)
class CatalogPublicationResult:
    """One input Collection's durable local Catalog and published generation."""

    collection_id: str
    collection_root_uri: str | None
    dataset_ids: tuple[str, ...]
    run_id: str
    generation_id: str
    local_catalog_uri: str
    catalog_uri: str
    latest_uri: str
    store_name: str
    schema_version: str
    query_profile_digest: str
    row_count: int
    manifest_ref: ArtifactRef
    shards: tuple[CatalogPublishedShard, ...]
    input_roots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_governance_run_id(self.run_id)
        for name in (
            "collection_id",
            "generation_id",
            "local_catalog_uri",
            "catalog_uri",
            "latest_uri",
            "store_name",
            "schema_version",
            "query_profile_digest",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        roots = self.input_roots or (
            () if self.collection_root_uri is None else (self.collection_root_uri,)
        )
        if not roots or roots != tuple(sorted(set(roots))):
            raise ValueError("Catalog publication input_roots must be unique and sorted")
        if (len(roots) == 1 and self.collection_root_uri != roots[0]) or (
            len(roots) > 1 and self.collection_root_uri is not None
        ):
            raise ValueError("Catalog publication root representation is invalid")
        if not isinstance(self.manifest_ref, ArtifactRef):
            raise TypeError("manifest_ref must be an ArtifactRef")
        if not isinstance(self.row_count, int) or isinstance(self.row_count, bool):
            raise TypeError("row_count must be an integer")
        if self.row_count < 0:
            raise ValueError("row_count must be non-negative")
        if any(not isinstance(shard, CatalogPublishedShard) for shard in self.shards):
            raise TypeError("shards must contain CatalogPublishedShard values")
        if tuple(shard.shard_index for shard in self.shards) != tuple(range(len(self.shards))):
            raise ValueError("Catalog shard indexes must be contiguous from zero")
        if sum(shard.row_count for shard in self.shards) != self.row_count:
            raise ValueError("Catalog shard row counts differ from row_count")
        if any(not isinstance(value, str) or not value.strip() for value in self.dataset_ids):
            raise ValueError("dataset_ids must contain non-empty strings")
        if len(self.dataset_ids) != len(set(self.dataset_ids)):
            raise ValueError("dataset_ids must be unique")

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "catalog_uri": self.catalog_uri,
            "collection_id": self.collection_id,
            "query_profile_digest": self.query_profile_digest,
            "dataset_ids": list(self.dataset_ids),
            "generation_id": self.generation_id,
            "latest_uri": self.latest_uri,
            "local_catalog_uri": self.local_catalog_uri,
            "manifest_ref": self.manifest_ref.to_dict(),
            "row_count": self.row_count,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "shards": [shard.to_dict() for shard in self.shards],
            "store_name": self.store_name,
        }
        if self.collection_root_uri is None:
            result["input_roots"] = list(self.input_roots)
        else:
            result["collection_root_uri"] = self.collection_root_uri
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CatalogPublicationResult:
        expected = {
            "catalog_uri",
            "collection_id",
            "query_profile_digest",
            "dataset_ids",
            "generation_id",
            "latest_uri",
            "local_catalog_uri",
            "manifest_ref",
            "row_count",
            "run_id",
            "schema_version",
            "shards",
            "store_name",
        }
        root_fields = {"collection_root_uri"} if "collection_root_uri" in raw else {"input_roots"}
        if set(raw) != expected | root_fields:
            raise ValueError("invalid CatalogPublicationResult fields")
        strings = {
            name: raw[name]
            for name in expected
            if name not in {"dataset_ids", "manifest_ref", "row_count", "shards"}
        }
        if any(not isinstance(value, str) or not value for value in strings.values()):
            raise ValueError("Catalog publication string fields must be non-empty")
        manifest_ref = raw["manifest_ref"]
        shards = raw["shards"]
        dataset_ids = raw["dataset_ids"]
        roots_raw = raw.get("input_roots", [])
        if not isinstance(roots_raw, list) or any(not isinstance(item, str) for item in roots_raw):
            raise ValueError("Catalog input_roots must be a list of strings")
        root_uri = raw.get("collection_root_uri")
        if root_uri is not None and (not isinstance(root_uri, str) or not root_uri):
            raise ValueError("Catalog collection_root_uri must be non-empty")
        if not isinstance(manifest_ref, Mapping):
            raise ValueError("Catalog manifest_ref must be a mapping")
        if not isinstance(shards, list) or any(not isinstance(item, Mapping) for item in shards):
            raise ValueError("Catalog publication shards must be a list of mappings")
        if not isinstance(dataset_ids, list) or any(
            not isinstance(item, str) for item in dataset_ids
        ):
            raise ValueError("Catalog dataset_ids must be a list of strings")
        return cls(
            collection_id=cast(str, strings["collection_id"]),
            collection_root_uri=root_uri,
            dataset_ids=tuple(dataset_ids),
            run_id=cast(str, strings["run_id"]),
            generation_id=cast(str, strings["generation_id"]),
            local_catalog_uri=cast(str, strings["local_catalog_uri"]),
            catalog_uri=cast(str, strings["catalog_uri"]),
            latest_uri=cast(str, strings["latest_uri"]),
            store_name=cast(str, strings["store_name"]),
            schema_version=cast(str, strings["schema_version"]),
            query_profile_digest=cast(str, strings["query_profile_digest"]),
            row_count=_non_negative_int(raw, "row_count"),
            manifest_ref=ArtifactRef.from_dict(manifest_ref),
            shards=tuple(CatalogPublishedShard.from_dict(item) for item in shards),
            input_roots=tuple(roots_raw),
        )


class CatalogPublisher:
    """Persist a Driver-local generation, then publish and CAS the latest pointer."""

    def __init__(
        self,
        stores: StoreSet,
        *,
        router: OutputRouter | None = None,
        target: ResolvedCollectionTarget | None = None,
        max_parallel_shard_uploads: int = 2,
    ) -> None:
        if not isinstance(stores, StoreSet):
            raise TypeError("stores must be a StoreSet")
        profile = stores.profile
        if profile is None or profile.catalog is None:
            raise CatalogPublicationError(
                "Catalog publication requires deployment storage.catalog local_root and max_bytes"
            )
        self._stores = stores
        self._router = router or OutputRouter(stores)
        if self._router.stores is not stores:
            raise ValueError("router must use the same StoreSet passed to CatalogPublisher")
        if target is not None:
            if target.binding.kind is not OutputKind.CATALOG:
                raise ValueError("target must be a Catalog output target")
            if stores.require(target.store_name) is not target.store:
                raise ValueError("target must resolve from the same StoreSet")
        self._target = target
        self._profile = profile.catalog
        if (
            not isinstance(max_parallel_shard_uploads, int)
            or isinstance(max_parallel_shard_uploads, bool)
            or max_parallel_shard_uploads <= 0
        ):
            raise ValueError("max_parallel_shard_uploads must be positive")
        self._max_parallel_shard_uploads = max_parallel_shard_uploads

    def publish(
        self,
        projection: CatalogProjectionResult,
        *,
        collection: CatalogCollection,
        staged_shards: Mapping[int, ArtifactRef] | None = None,
    ) -> CatalogPublicationResult:
        if not isinstance(projection, CatalogProjectionResult):
            raise TypeError("projection must be a CatalogProjectionResult")
        if not isinstance(collection, CatalogCollection):
            raise TypeError("collection must be a CatalogCollection")
        try:
            target = self._target or self._router.resolve_collection(
                item.dataset_uri for item in collection.datasets
            )
            target_roots = target.input_roots or (
                () if target.source_root_uri is None else (target.source_root_uri,)
            )
            if target_roots != collection.roots:
                raise CatalogPublicationError(
                    "Catalog Collection roots differ from the active storage deployment"
                )
            store_name, store = target.store_name, target.store
            run_uri = target.catalog_publish_run_uri(projection.run_id)
            generation_id = _generation_id(projection)
            generation_uri = join_uri(run_uri, f"generations/{generation_id}")
            local_run_root = target.catalog_local_run_root(
                self._profile.local_root, projection.run_id
            )
            local_generation_root = local_run_root / "generations" / generation_id
            manifest_bytes = _manifest_bytes(
                projection,
                collection=collection,
                generation_id=generation_id,
            )
            with _timed_catalog_step(projection.run_id, "retain_local"):
                local_shards = self._persist_local_generation(
                    projection,
                    local_generation_root=local_generation_root,
                    local_run_root=local_run_root,
                    manifest_bytes=manifest_bytes,
                )
            if staged_shards is not None and set(staged_shards) != {
                shard.shard_index for shard in local_shards
            }:
                raise CatalogPublicationError("staged Catalog shard coverage differs")

            def publish_shard(shard: CatalogShard) -> CatalogPublishedShard:
                return self._publish_shard(
                    store,
                    run_uri=run_uri,
                    generation_uri=generation_uri,
                    run_id=projection.run_id,
                    shard=shard,
                    staged_ref=(
                        None if staged_shards is None else staged_shards.get(shard.shard_index)
                    ),
                )

            with (
                _timed_catalog_step(projection.run_id, "shard_uploads"),
                ThreadPoolExecutor(
                    max_workers=min(self._max_parallel_shard_uploads, max(1, len(local_shards))),
                    thread_name_prefix="recipe-catalog-upload",
                ) as executor,
            ):
                futures = [
                    executor.submit(copy_context().run, publish_shard, shard)
                    for shard in local_shards
                ]
                published = tuple(future.result() for future in futures)
            manifest_path = local_generation_root / _CATALOG_MANIFEST_FILENAME
            with _timed_catalog_step(projection.run_id, "manifest_upload"):
                manifest_ref = self._publish_file(
                    store,
                    local_path=manifest_path,
                    target_uri=join_uri(generation_uri, _CATALOG_MANIFEST_FILENAME),
                    run_id=projection.run_id,
                    kind="governance-catalog-manifest",
                    immutable=True,
                )
            latest_uri = join_uri(run_uri, _CATALOG_LATEST_FILENAME)
            with _timed_catalog_step(projection.run_id, "latest_cas"):
                self._update_latest(
                    store,
                    latest_uri=latest_uri,
                    collection=collection,
                    run_id=projection.run_id,
                    generation_id=generation_id,
                )
            _atomic_write(
                local_run_root / _CATALOG_LATEST_FILENAME,
                _latest_bytes(
                    projection.run_id,
                    generation_id,
                    collection=collection if collection.root_uri is None else None,
                ),
            )
            if (
                staged_shards is not None
                and StoreCapability.EXACT_KEY_DELETE in store.output_capabilities
            ):
                for staged_ref in staged_shards.values():
                    try:
                        store.remove(staged_ref, reason="Catalog generation published")
                    except StorageError:
                        _LOGGER.warning(
                            "Catalog staging shard cleanup failed run_id=%s uri=%s",
                            projection.run_id,
                            staged_ref.location.uri,
                            extra={"event": "catalog.staging_cleanup.failed"},
                        )
            return CatalogPublicationResult(
                collection_id=collection.collection_id,
                collection_root_uri=collection.root_uri,
                dataset_ids=tuple(item.dataset_id for item in collection.datasets),
                run_id=projection.run_id,
                generation_id=generation_id,
                local_catalog_uri=local_run_root.resolve().as_uri(),
                catalog_uri=run_uri,
                latest_uri=latest_uri,
                store_name=store_name,
                schema_version=projection.schema_version,
                query_profile_digest=projection.query_profile_digest,
                row_count=projection.row_count,
                manifest_ref=manifest_ref,
                shards=published,
                input_roots=collection.roots if collection.root_uri is None else (),
            )
        except CatalogPublicationError:
            raise
        except (OSError, StorageError, TypeError, ValueError) as error:
            raise CatalogPublicationError(
                "Catalog publication failed "
                f"run_id={projection.run_id} collection_roots={collection.roots!r}: {error}"
            ) from error

    def stage_shard(
        self,
        shard: CatalogShard,
        *,
        collection: CatalogCollection,
        run_id: str,
    ) -> ArtifactRef:
        """Upload a verified shard before its content-derived generation is known."""

        target = self._target or self._router.resolve_collection(
            item.dataset_uri for item in collection.datasets
        )
        target_roots = target.input_roots or (
            () if target.source_root_uri is None else (target.source_root_uri,)
        )
        if target_roots != collection.roots:
            raise CatalogPublicationError("Catalog staging Collection roots differ")
        run_uri = target.catalog_publish_run_uri(run_id)
        with _timed_catalog_step(run_id, f"stage_shard_{shard.shard_index:05d}"):
            return self._publish_file(
                target.store,
                local_path=shard.path,
                target_uri=_staging_uri(run_uri, run_id, shard),
                run_id=run_id,
                kind="governance-catalog-shard",
                immutable=True,
                known_identity=ArtifactIdentity(shard.size_bytes, shard.sha256),
            )

    def _persist_local_generation(
        self,
        projection: CatalogProjectionResult,
        *,
        local_generation_root: Path,
        local_run_root: Path,
        manifest_bytes: bytes,
    ) -> tuple[CatalogShard, ...]:
        required = len(manifest_bytes) + len(_latest_bytes(projection.run_id, "0"))
        required += sum(shard.size_bytes for shard in projection.shards)
        existing = _tree_size(self._profile.local_root)
        replacing = _tree_size(local_generation_root)
        if existing - replacing + required > self._profile.max_bytes:
            raise CatalogPublicationError(
                "Catalog local hard quota exceeded; archive or delete old Catalog generations "
                f"before finalizing run_id={projection.run_id}"
            )
        local_generation_root.mkdir(parents=True, exist_ok=True)
        local_shards: list[CatalogShard] = []
        for shard in projection.shards:
            expected_name = _expected_shard_name(projection.run_id, shard)
            target = local_generation_root / expected_name
            _retain_verified_shard(
                shard.path,
                target,
                identity=ArtifactIdentity(shard.size_bytes, shard.sha256),
            )
            local_shards.append(
                CatalogShard(
                    shard_index=shard.shard_index,
                    file_name=shard.file_name,
                    path=target,
                    row_count=shard.row_count,
                    size_bytes=shard.size_bytes,
                    sha256=shard.sha256,
                    min_sort_key=shard.min_sort_key,
                    max_sort_key=shard.max_sort_key,
                )
            )
        _atomic_write(local_generation_root / _CATALOG_MANIFEST_FILENAME, manifest_bytes)
        return tuple(local_shards)

    @classmethod
    def _publish_shard(
        cls,
        store: ArtifactStore,
        *,
        run_uri: str,
        generation_uri: str,
        run_id: str,
        shard: CatalogShard,
        staged_ref: ArtifactRef | None = None,
    ) -> CatalogPublishedShard:
        expected_name = _expected_shard_name(run_id, shard)
        identity = ArtifactIdentity(shard.size_bytes, shard.sha256)
        target = store.parse_location(
            join_uri(generation_uri, expected_name), role=StorageRole.RELEASE_CATALOG
        )
        if staged_ref is None:
            artifact_ref = cls._publish_file(
                store,
                local_path=shard.path,
                target_uri=target.uri,
                run_id=run_id,
                kind="governance-catalog-shard",
                immutable=True,
                known_identity=identity,
            )
        else:
            staging = store.parse_location(
                _staging_uri(run_uri, run_id, shard), role=StorageRole.RELEASE_CATALOG
            )
            if (
                staged_ref.location != staging
                or staged_ref.identity != identity
                or not store.verify(staged_ref, level=VerificationLevel.IDENTITY).valid
            ):
                raise CatalogPublicationError("staged Catalog shard identity differs")
            try:
                artifact_ref = store.copy_committed(
                    staged_ref,
                    target,
                    identity,
                    kind="governance-catalog-shard",
                    producer=ProducerIdentity(run_id=run_id, stage_name="catalog_finalize"),
                )
            except UnsupportedStorageCapabilityError:
                artifact_ref = cls._publish_file(
                    store,
                    local_path=shard.path,
                    target_uri=target.uri,
                    run_id=run_id,
                    kind="governance-catalog-shard",
                    immutable=True,
                    known_identity=identity,
                )
        return CatalogPublishedShard(
            shard_index=shard.shard_index,
            file_name=shard.file_name,
            artifact_ref=artifact_ref,
            row_count=shard.row_count,
            min_sort_key=shard.min_sort_key,
            max_sort_key=shard.max_sort_key,
        )

    @staticmethod
    def _publish_file(
        store: ArtifactStore,
        *,
        local_path: Path,
        target_uri: str,
        run_id: str,
        kind: str,
        immutable: bool,
        known_identity: ArtifactIdentity | None = None,
    ) -> ArtifactRef:
        target = store.parse_location(target_uri, role=StorageRole.RELEASE_CATALOG)
        identity = known_identity or compute_file_identity(local_path)
        if known_identity is not None and local_path.stat().st_size != known_identity.size_bytes:
            raise CatalogPublicationError(
                f"local Catalog shard size differs before publication: {local_path}"
            )
        operation = store.commit_file if immutable else store.replace_file
        ref = operation(
            local_path,
            target,
            identity,
            kind=kind,
            producer=ProducerIdentity(run_id=run_id, stage_name="catalog_finalize"),
        )
        if ref.location != target or ref.identity != identity:
            raise CatalogPublicationError(
                f"published Catalog identity differs from local file: {target.uri}"
            )
        return ref

    @staticmethod
    def _update_latest(
        store: ArtifactStore,
        *,
        latest_uri: str,
        collection: CatalogCollection,
        run_id: str,
        generation_id: str,
    ) -> None:
        target = store.parse_location(latest_uri, role=StorageRole.RELEASE_CATALOG)
        payload = _latest_bytes(run_id, generation_id, collection=collection)
        for _ in range(_MAX_CAS_ATTEMPTS):
            version: str | None = None
            try:
                current = store.read_control_record(target)
            except StorageNotFoundError:
                pass
            else:
                version = current.version
                raw = _decode_mapping(current.payload, latest_uri)
                if raw.get("run_id") != run_id:
                    raise CatalogPublicationError("Catalog latest pointer belongs to another run")
                if raw.get("collection_id") != collection.collection_id:
                    raise CatalogPublicationError(
                        "Catalog latest pointer belongs to another Collection"
                    )
                if raw.get("generation_id") == generation_id:
                    return
            try:
                store.write_control_record(target, payload, expected_version=version)
                return
            except ControlRecordConflictError:
                continue
        raise CatalogPublicationError("Catalog latest pointer CAS failed repeatedly")


def _expected_shard_name(run_id: str, shard: CatalogShard) -> str:
    expected = f"catalog-{run_id}-{shard.shard_index:04d}.parquet"
    if shard.file_name != expected or shard.path.name != expected:
        raise CatalogPublicationError(
            "Catalog projection shard name differs from deterministic publication key: "
            f"expected={expected!r} actual={shard.file_name!r}"
        )
    return expected


def _staging_uri(run_uri: str, run_id: str, shard: CatalogShard) -> str:
    return join_uri(run_uri, f"staging/{shard.sha256}/{_expected_shard_name(run_id, shard)}")


def _generation_id(projection: CatalogProjectionResult) -> str:
    payload = {
        "query_profile_digest": projection.query_profile_digest,
        "row_count": projection.row_count,
        "run_id": projection.run_id,
        "schema_version": projection.schema_version,
        "shards": [
            {
                "file_name": shard.file_name,
                "row_count": shard.row_count,
                "sha256": shard.sha256,
                "size_bytes": shard.size_bytes,
            }
            for shard in projection.shards
        ],
    }
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()[:32]


def _manifest_bytes(
    projection: CatalogProjectionResult,
    *,
    collection: CatalogCollection,
    generation_id: str,
) -> bytes:
    document: dict[str, object] = {
        "query_profile": projection.query_profile.to_dict(),
        "query_profile_digest": projection.query_profile_digest,
        "collection_id": collection.collection_id,
        "datasets": [
            {"dataset_ordinal": index, **item.to_dict()}
            for index, item in enumerate(collection.datasets)
        ],
        "generation_id": generation_id,
        "row_count": projection.row_count,
        "run_id": projection.run_id,
        "schema_version": (
            _CATALOG_MANIFEST_SCHEMA_VERSION if collection.root_uri is not None else "2"
        ),
        "table_schema_version": projection.schema_version,
        "shards": [
            {
                "file_name": shard.file_name,
                "max_sort_key": list(shard.max_sort_key),
                "min_sort_key": list(shard.min_sort_key),
                "row_count": shard.row_count,
                "sha256": shard.sha256,
                "size_bytes": shard.size_bytes,
            }
            for shard in projection.shards
        ],
    }
    if collection.root_uri is None:
        document["input_roots"] = list(collection.roots)
    else:
        document["collection_root_uri"] = collection.root_uri
    return canonical_bytes(document) + b"\n"


def _latest_bytes(
    run_id: str,
    generation_id: str,
    *,
    collection: CatalogCollection | None = None,
) -> bytes:
    value: dict[str, object] = {
        "generation_id": generation_id,
        "run_id": run_id,
        "schema_version": (
            _CATALOG_LATEST_SCHEMA_VERSION
            if collection is None or collection.root_uri is not None
            else "2"
        ),
    }
    if collection is not None:
        value["collection_id"] = collection.collection_id
        if collection.root_uri is None:
            value["input_roots"] = list(collection.roots)
        else:
            value["collection_root_uri"] = collection.root_uri
    return canonical_bytes(value) + b"\n"


def _decode_mapping(payload: bytes, label: str) -> Mapping[str, object]:
    try:
        raw = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CatalogPublicationError(f"invalid Catalog control record {label}: {error}") from error
    if not isinstance(raw, Mapping):
        raise CatalogPublicationError(f"invalid Catalog control record {label}")
    return raw


def _atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as writer:
            temporary = Path(writer.name)
            with source.open("rb") as reader:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, target)
        _fsync_directory(target.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _retain_verified_shard(
    source: Path,
    target: Path,
    *,
    identity: ArtifactIdentity,
) -> None:
    """Move a verified shard into its durable local generation, copying only across devices."""

    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        if target.is_file() and compute_file_identity(target) == identity:
            return
        raise CatalogPublicationError(
            f"Catalog projection shard is unavailable and no verified local copy exists: {source}"
        )
    try:
        os.replace(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        _atomic_copy(source, target)
        if compute_file_identity(target) != identity:
            raise CatalogPublicationError(
                f"local Catalog shard verification failed: {target}"
            ) from error
        source.unlink()
    if target.stat().st_size != identity.size_bytes:
        raise CatalogPublicationError(f"local Catalog shard size differs after retain: {target}")
    _fsync_directory(target.parent)


def _atomic_write(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as writer:
            temporary = Path(writer.name)
            writer.write(payload)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, target)
        _fsync_directory(target.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _tree_size(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _validate_sort_key(value: tuple[int, int, str], name: str) -> None:
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or not isinstance(value[0], int)
        or isinstance(value[0], bool)
        or not isinstance(value[1], int)
        or isinstance(value[1], bool)
        or not isinstance(value[2], str)
    ):
        raise ValueError(f"{name} must be a (int, int, str) tuple")


def _sort_key_from_raw(raw: object, name: str) -> tuple[int, int, str]:
    if (
        not isinstance(raw, list)
        or len(raw) != 3
        or not isinstance(raw[0], int)
        or isinstance(raw[0], bool)
        or not isinstance(raw[1], int)
        or isinstance(raw[1], bool)
        or not isinstance(raw[2], str)
    ):
        raise ValueError(f"{name} must be a [int, int, str] list")
    return raw[0], raw[1], raw[2]


def _non_negative_int(raw: Mapping[str, object], name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(raw: Mapping[str, object], name: str) -> int:
    value = _non_negative_int(raw, name)
    if value == 0:
        raise ValueError(f"{name} must be a positive integer")
    return value
