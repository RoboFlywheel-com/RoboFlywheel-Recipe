"""Bounded exact-version preparation for remote LeRobot v2.1 metadata."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections import deque
from collections.abc import Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.fields import EpisodeFieldsRequest
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    OutputRouter,
    PrefixDiscoveryStore,
    StorageBackend,
    StorageLocation,
    StorageNotFoundError,
    StoragePreconditionFailedError,
    StorageRole,
    StoreSet,
    canonicalize_uri,
    join_uri,
    uri_contains,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.common.storage.sources import DatasetSource
from recipe.common.utils.filesystem import fsync_directory as _fsync_directory
from recipe.govern.stages.lerobot_format import (
    LeRobotV21Format,
    read_episode_parquet_columns,
    read_episode_task_indices,
)

if TYPE_CHECKING:
    from recipe.common.storage.registry import StorageProviderRegistry
    from recipe.deployment.configuration import FrozenDeploymentView

REMOTE_METADATA_SNAPSHOT_SCHEMA_VERSION = "4"
REMOTE_METADATA_SOURCE_SNAPSHOT_SCHEMA_VERSION = "5"
REMOTE_METADATA_REPORT_SCHEMA_VERSION = "6"
_COPY_BUFFER_SIZE = 1024 * 1024
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SkippedLeRobotDataset:
    dataset_uri: str
    input_root_uri: str
    missing_paths: tuple[str, ...]
    reason: str = "missing_required_metadata"
    unknown_tasks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.reason == "missing_required_metadata":
            if not self.missing_paths or self.unknown_tasks:
                raise ValueError("missing-metadata skip requires missing paths")
        elif self.reason == "unknown_task_reference":
            if self.missing_paths or not self.unknown_tasks:
                raise ValueError("unknown-task skip requires task names")
        else:
            raise ValueError("unsupported LeRobot Dataset skip reason")

    @property
    def detail(self) -> str:
        if self.reason == "missing_required_metadata":
            return "missing required metadata " + ", ".join(self.missing_paths)
        return "tasks absent from meta/tasks.jsonl: " + ", ".join(
            repr(task) for task in self.unknown_tasks
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "dataset_uri": self.dataset_uri,
            "input_root_uri": self.input_root_uri,
            "missing_paths": list(self.missing_paths),
            "reason": self.reason,
        }
        if self.unknown_tasks:
            result["unknown_tasks"] = list(self.unknown_tasks)
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SkippedLeRobotDataset:
        expected = {"dataset_uri", "input_root_uri", "missing_paths", "reason"}
        if raw.get("reason") == "unknown_task_reference":
            expected.add("unknown_tasks")
        if set(raw) != expected:
            raise ValueError("invalid skipped LeRobot Dataset fields")
        paths = raw["missing_paths"]
        unknown = raw.get("unknown_tasks", [])
        if (
            not isinstance(raw["dataset_uri"], str)
            or not isinstance(raw["input_root_uri"], str)
            or not isinstance(paths, list)
            or any(not isinstance(path, str) for path in paths)
            or not isinstance(unknown, list)
            or any(not isinstance(task, str) for task in unknown)
            or not isinstance(raw["reason"], str)
        ):
            raise ValueError("invalid skipped LeRobot Dataset values")
        return cls(
            raw["dataset_uri"],
            raw["input_root_uri"],
            tuple(paths),
            raw["reason"],
            tuple(unknown),
        )


@dataclass(frozen=True, slots=True)
class RemoteLeRobotDatasetMetadata:
    """Frozen three-file metadata closure plus its deterministic local mirror root."""

    dataset_uri: str
    cache_root: Path
    artifacts: tuple[ArtifactRef, ...]

    def __post_init__(self) -> None:
        canonical = canonicalize_uri(self.dataset_uri, backend=StorageBackend.OBJECT)
        if canonical != self.dataset_uri:
            raise ValueError("remote LeRobot Dataset URI must be canonical")
        object.__setattr__(self, "cache_root", self.cache_root.expanduser().resolve(strict=False))
        expected = tuple(
            join_uri(self.dataset_uri, relative.as_posix())
            for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS
        )
        observed = tuple(artifact.location.uri for artifact in self.artifacts)
        if observed != expected:
            raise ValueError("remote LeRobot metadata artifacts are incomplete or unordered")
        if any(artifact.version is None and artifact.sha256 is None for artifact in self.artifacts):
            raise ValueError("remote LeRobot metadata artifacts require an exact identity")

    @property
    def byte_count(self) -> int:
        return sum(artifact.size_bytes for artifact in self.artifacts)

    @property
    def source_identity(self) -> str:
        digest = hashlib.sha256()
        for artifact in self.artifacts:
            digest.update(_canonical_line(artifact.to_dict()))
        return digest.hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "cache_root": str(self.cache_root),
            "dataset_uri": self.dataset_uri,
            "source_identity": self.source_identity,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RemoteLeRobotDatasetMetadata:
        if set(raw) != {"artifacts", "cache_root", "dataset_uri", "source_identity"}:
            raise ValueError("invalid remote LeRobot Dataset metadata fields")
        dataset_uri = raw["dataset_uri"]
        cache_root = raw["cache_root"]
        artifacts_raw = raw["artifacts"]
        source_identity = raw["source_identity"]
        if not isinstance(dataset_uri, str) or not isinstance(cache_root, str):
            raise ValueError("remote LeRobot Dataset metadata paths must be strings")
        if not isinstance(artifacts_raw, list) or any(
            not isinstance(item, Mapping) for item in artifacts_raw
        ):
            raise ValueError("remote LeRobot metadata artifacts must be mappings")
        result = cls(
            dataset_uri=dataset_uri,
            cache_root=Path(cache_root),
            artifacts=tuple(ArtifactRef.from_dict(item) for item in artifacts_raw),
        )
        if source_identity != result.source_identity:
            raise ValueError("remote LeRobot Dataset metadata source identity differs")
        return result


@dataclass(frozen=True, slots=True)
class RemoteLeRobotMetadataSnapshot:
    """Deterministic Collection metadata closure used by PlanStore recovery."""

    datasets: tuple[RemoteLeRobotDatasetMetadata, ...]
    input_roots: tuple[str, ...]
    schema_version: str = REMOTE_METADATA_SNAPSHOT_SCHEMA_VERSION
    skipped_datasets: tuple[SkippedLeRobotDataset, ...] = ()
    skipped_input_roots: tuple[str, ...] = ()
    source_bindings: Mapping[str, Mapping[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version not in {"2", "3", "4", "5"}:
            raise ValueError("unsupported remote LeRobot metadata snapshot schema")
        roots = tuple(sorted({_canonical_object_uri(uri) for uri in self.input_roots}))
        if not roots or roots != self.input_roots:
            raise ValueError("remote LeRobot metadata input roots must be canonical")
        if self.schema_version == "5":
            if not self.source_bindings or any(
                root not in roots or not isinstance(binding, Mapping)
                for root, binding in self.source_bindings.items()
            ):
                raise ValueError("v5 remote metadata requires source bindings for input roots")
            normalized_bindings = {
                root: MappingProxyType(dict(binding))
                for root, binding in self.source_bindings.items()
            }
            object.__setattr__(self, "source_bindings", MappingProxyType(normalized_bindings))
        elif self.source_bindings:
            raise ValueError("legacy remote metadata cannot contain source bindings")
        for index, left in enumerate(roots):
            for right in roots[index + 1 :]:
                if uri_contains(left, right):
                    raise ValueError(f"remote LeRobot input roots overlap: {left!r} and {right!r}")
        ordered = tuple(sorted(self.datasets, key=lambda item: item.dataset_uri))
        if ordered != self.datasets:
            raise ValueError("remote LeRobot metadata datasets must be canonical")
        uris = tuple(item.dataset_uri for item in self.datasets)
        if len(uris) != len(set(uris)):
            raise ValueError("remote LeRobot metadata contains duplicate Datasets")
        if any(not any(uri_contains(root, uri) for root in roots) for uri in uris):
            raise ValueError("remote LeRobot Dataset is outside the input roots")
        if self.schema_version == "2":
            if self.skipped_datasets or self.skipped_input_roots:
                raise ValueError("v2 remote metadata cannot contain skipped inputs")
            for root in roots:
                if not any(uri_contains(root, uri) for uri in uris):
                    raise ValueError(f"remote LeRobot input root has no Dataset: {root!r}")
        else:
            ordered_skips = tuple(sorted(self.skipped_datasets, key=lambda item: item.dataset_uri))
            if ordered_skips != self.skipped_datasets or len(
                {item.dataset_uri for item in ordered_skips}
            ) != len(ordered_skips):
                raise ValueError("remote skipped LeRobot Datasets must be canonical and unique")
            required = {path.as_posix() for path in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS}
            for item in ordered_skips:
                if (
                    _canonical_object_uri(item.dataset_uri) != item.dataset_uri
                    or item.input_root_uri not in roots
                    or not uri_contains(item.input_root_uri, item.dataset_uri)
                    or item.dataset_uri in uris
                    or (
                        item.reason == "missing_required_metadata"
                        and (
                            tuple(sorted(set(item.missing_paths))) != item.missing_paths
                            or not set(item.missing_paths).issubset(required)
                        )
                    )
                    or (
                        item.reason == "unknown_task_reference"
                        and (
                            self.schema_version == "3"
                            or tuple(sorted(set(item.unknown_tasks))) != item.unknown_tasks
                        )
                    )
                ):
                    raise ValueError("invalid remote skipped LeRobot Dataset")
            expected_empty = tuple(
                root for root in roots if not any(uri_contains(root, uri) for uri in uris)
            )
            if self.skipped_input_roots != expected_empty:
                raise ValueError("remote skipped input roots differ from discovered Datasets")

    @property
    def byte_count(self) -> int:
        return sum(dataset.byte_count for dataset in self.datasets)

    @property
    def source_identity(self) -> str:
        digest = hashlib.sha256()
        digest.update(_canonical_line({"input_roots": list(self.input_roots)}))
        for dataset in self.datasets:
            digest.update(_canonical_line(dataset.to_dict()))
        if self.schema_version != "2":
            digest.update(
                _canonical_line(
                    {
                        "skipped_datasets": [item.to_dict() for item in self.skipped_datasets],
                        "skipped_input_roots": list(self.skipped_input_roots),
                    }
                )
            )
        if self.schema_version == "5":
            digest.update(
                _canonical_line(
                    {
                        "source_bindings": {
                            root: dict(binding) for root, binding in self.source_bindings.items()
                        }
                    }
                )
            )
        return digest.hexdigest()

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "byte_count": self.byte_count,
            "datasets": [dataset.to_dict() for dataset in self.datasets],
            "input_roots": list(self.input_roots),
            "schema_version": self.schema_version,
            "source_identity": self.source_identity,
        }
        if self.schema_version != "2":
            result["skipped_datasets"] = [item.to_dict() for item in self.skipped_datasets]
            result["skipped_input_roots"] = list(self.skipped_input_roots)
        if self.schema_version == "5":
            result["source_bindings"] = {
                root: dict(binding) for root, binding in self.source_bindings.items()
            }
        return result

    def write(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve(strict=False)
        write_json_object_atomic(target, self.to_dict())
        return target

    @classmethod
    def load(cls, path: str | Path) -> RemoteLeRobotMetadataSnapshot:
        target = Path(path).expanduser().resolve(strict=True)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DataInvariantError(
                f"cannot read remote LeRobot metadata snapshot {target}: {error}"
            ) from error
        if not isinstance(raw, Mapping):
            raise DataInvariantError("remote LeRobot metadata snapshot must be an object")
        try:
            schema_version = raw.get("schema_version")
            expected_fields = {
                "byte_count",
                "datasets",
                "input_roots",
                "schema_version",
                "source_identity",
            }
            if schema_version in {"3", "4", "5"}:
                expected_fields.update({"skipped_datasets", "skipped_input_roots"})
            if schema_version == "5":
                expected_fields.add("source_bindings")
            if set(raw) != expected_fields:
                raise ValueError("invalid remote LeRobot metadata snapshot fields")
            datasets_raw = raw["datasets"]
            roots_raw = raw["input_roots"]
            skipped_raw = raw.get("skipped_datasets", [])
            skipped_roots_raw = raw.get("skipped_input_roots", [])
            source_bindings_raw = raw.get("source_bindings", {})
            if not isinstance(datasets_raw, list) or any(
                not isinstance(item, Mapping) for item in datasets_raw
            ):
                raise ValueError("remote LeRobot metadata datasets must be mappings")
            if not isinstance(roots_raw, list) or any(
                not isinstance(item, str) for item in roots_raw
            ):
                raise ValueError("remote LeRobot metadata input roots must be strings")
            if not isinstance(skipped_raw, list) or any(
                not isinstance(item, Mapping) for item in skipped_raw
            ):
                raise ValueError("remote skipped LeRobot Datasets must be mappings")
            if not isinstance(skipped_roots_raw, list) or any(
                not isinstance(item, str) for item in skipped_roots_raw
            ):
                raise ValueError("remote skipped input roots must be strings")
            if not isinstance(source_bindings_raw, Mapping) or any(
                not isinstance(root, str) or not isinstance(binding, Mapping)
                for root, binding in source_bindings_raw.items()
            ):
                raise ValueError("remote source bindings must be named mappings")
            result = cls(
                datasets=tuple(
                    RemoteLeRobotDatasetMetadata.from_dict(item) for item in datasets_raw
                ),
                input_roots=tuple(roots_raw),
                schema_version=str(schema_version),
                skipped_datasets=tuple(
                    SkippedLeRobotDataset.from_dict(item) for item in skipped_raw
                ),
                skipped_input_roots=tuple(skipped_roots_raw),
                source_bindings=source_bindings_raw,
            )
            if raw["byte_count"] != result.byte_count:
                raise ValueError("remote LeRobot metadata byte count differs")
            if raw["source_identity"] != result.source_identity:
                raise ValueError("remote LeRobot metadata Collection identity differs")
        except (TypeError, ValueError) as error:
            raise DataInvariantError(
                f"invalid remote LeRobot metadata snapshot {target}: {error}"
            ) from error
        return result


@dataclass(frozen=True, slots=True)
class RemoteLeRobotPreparationReport:
    """Observed bounded remote discovery/materialization evidence."""

    input_root_count: int
    visited_prefix_count: int
    dataset_count: int
    metadata_file_count: int
    metadata_bytes: int
    max_workers: int
    max_active_preparations_observed: int
    request_attempts: int
    retry_attempts: int
    downloaded_bytes: int
    skipped_datasets: tuple[SkippedLeRobotDataset, ...] = ()
    skipped_input_roots: tuple[str, ...] = ()
    status: str = "completed"
    error_type: str | None = None
    message: str | None = None
    schema_version: str = REMOTE_METADATA_REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.status not in {"completed", "restored", "failed"}:
            raise ValueError("invalid remote metadata preparation status")
        if (self.status == "failed") != (self.error_type is not None):
            raise ValueError("failed remote metadata preparation requires error_type")
        if (self.status == "failed") != (self.message is not None):
            raise ValueError("failed remote metadata preparation requires message")

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_count": self.dataset_count,
            "downloaded_bytes": self.downloaded_bytes,
            "error_type": self.error_type,
            "input_root_count": self.input_root_count,
            "max_active_preparations_observed": self.max_active_preparations_observed,
            "max_workers": self.max_workers,
            "metadata_bytes": self.metadata_bytes,
            "metadata_file_count": self.metadata_file_count,
            "message": self.message,
            "request_attempts": self.request_attempts,
            "retry_attempts": self.retry_attempts,
            "schema_version": self.schema_version,
            "skipped_dataset_count": len(self.skipped_datasets),
            "skipped_datasets": [item.to_dict() for item in self.skipped_datasets],
            "skipped_input_root_count": len(self.skipped_input_roots),
            "skipped_input_roots": list(self.skipped_input_roots),
            "status": self.status,
            "visited_prefix_count": self.visited_prefix_count,
        }


class RemoteLeRobotMetadataPreparer:
    """Discover and materialize the required metadata with bounded Dataset parallelism."""

    def __init__(
        self,
        stores: StoreSet,
        router: OutputRouter,
        *,
        max_workers: int,
    ) -> None:
        if stores.profile is None or stores.profile.cache is None:
            raise ConfigurationError("remote LeRobot metadata requires storage.cache")
        if router.stores is not stores:
            raise ValueError("remote LeRobot metadata router must use the same StoreSet")
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers <= 0:
            raise ValueError("max_workers must be a positive integer")
        self._stores = stores
        self._router = router
        self._max_workers = max_workers

    def prepare(
        self,
        input_roots: Iterable[str],
        *,
        snapshot_path: str | Path,
        report_path: str | Path,
    ) -> RemoteLeRobotMetadataSnapshot:
        roots = tuple(sorted({_canonical_object_uri(uri) for uri in input_roots}))
        if not roots:
            raise ConfigurationError("remote LeRobot metadata requires input roots")
        for index, left in enumerate(roots):
            for right in roots[index + 1 :]:
                if uri_contains(left, right):
                    raise ConfigurationError(
                        f"remote LeRobot input roots overlap: {left!r} and {right!r}"
                    )
        before = self._budget_metrics()
        try:
            snapshot, visited, peak, status = self._prepare_resolved(
                roots,
                snapshot_path=snapshot_path,
            )
        except BaseException as error:
            after = self._budget_metrics()
            report = RemoteLeRobotPreparationReport(
                input_root_count=len(roots),
                visited_prefix_count=0,
                dataset_count=0,
                metadata_file_count=0,
                metadata_bytes=0,
                max_workers=self._max_workers,
                max_active_preparations_observed=0,
                request_attempts=after[0] - before[0],
                retry_attempts=after[1] - before[1],
                downloaded_bytes=after[2] - before[2],
                status="failed",
                error_type=type(error).__name__,
                message=str(error),
            )
            write_json_object_atomic(Path(report_path), report.to_dict())
            raise
        after = self._budget_metrics()
        report = RemoteLeRobotPreparationReport(
            input_root_count=len(roots),
            visited_prefix_count=visited,
            dataset_count=len(snapshot.datasets),
            metadata_file_count=sum(len(dataset.artifacts) for dataset in snapshot.datasets),
            metadata_bytes=snapshot.byte_count,
            max_workers=self._max_workers,
            max_active_preparations_observed=peak,
            request_attempts=after[0] - before[0],
            retry_attempts=after[1] - before[1],
            downloaded_bytes=after[2] - before[2],
            skipped_datasets=snapshot.skipped_datasets,
            skipped_input_roots=snapshot.skipped_input_roots,
            status=status,
        )
        write_json_object_atomic(Path(report_path), report.to_dict())
        for skipped in snapshot.skipped_datasets:
            _LOGGER.warning(
                "skipping LeRobot Dataset %s under %s: %s",
                skipped.dataset_uri,
                skipped.input_root_uri,
                skipped.detail,
                extra={
                    "event": "source.dataset_skipped",
                    "component": "lerobot_v21.discover",
                    "logical_stage_name": "lerobot_v21.discover",
                },
            )
        for root in snapshot.skipped_input_roots:
            _LOGGER.warning(
                "skipping LeRobot input root %s: no valid Dataset",
                root,
                extra={
                    "event": "source.input_root_skipped",
                    "component": "lerobot_v21.discover",
                    "logical_stage_name": "lerobot_v21.discover",
                },
            )
        _LOGGER.info(
            "LeRobot remote discovery completed datasets=%d "
            "skipped_datasets=%d skipped_input_roots=%d",
            len(snapshot.datasets),
            len(snapshot.skipped_datasets),
            len(snapshot.skipped_input_roots),
            extra={
                "event": "source.discovery_completed",
                "component": "lerobot_v21.discover",
                "logical_stage_name": "lerobot_v21.discover",
            },
        )
        return snapshot

    def _prepare_resolved(
        self,
        roots: tuple[str, ...],
        *,
        snapshot_path: str | Path,
    ) -> tuple[
        RemoteLeRobotMetadataSnapshot,
        int,
        int,
        str,
    ]:
        target = Path(snapshot_path).expanduser().resolve(strict=False)
        source_bindings = self._stores.source_bindings(roots)
        if target.is_file():
            snapshot = RemoteLeRobotMetadataSnapshot.load(target)
            if snapshot.input_roots != roots:
                raise DataInvariantError(
                    "remote LeRobot metadata snapshot input roots differ from the Recipe"
                )
            if dict(snapshot.source_bindings) != source_bindings:
                raise DataInvariantError("remote metadata source binding changed; start a new Run")
            for dataset in snapshot.datasets:
                cache_target = self._router.resolve_cache(dataset.dataset_uri)
                if cache_target is None or dataset.cache_root != cache_target.root:
                    raise DataInvariantError(
                        "remote metadata snapshot uses a different Dataset mirror layout; "
                        "start a new Run with the current cache layout"
                    )
            materialized, new_skips, peak = self._materialize(snapshot.datasets, roots=roots)
            if materialized != snapshot.datasets or new_skips:
                raise DataInvariantError(
                    "persisted remote LeRobot metadata checksum closure changed"
                )
            visited = 0
            status = "restored"
        else:
            discovered, skipped, visited, discovery_peak = self._discover(roots)
            materialized, metadata_skips, materialization_peak = self._materialize(
                discovered, roots=roots
            )
            peak = max(discovery_peak, materialization_peak)
            all_skips = tuple(
                sorted((*skipped, *metadata_skips), key=lambda item: item.dataset_uri)
            )
            skipped_roots = tuple(
                root
                for root in roots
                if not any(uri_contains(root, item.dataset_uri) for item in materialized)
            )
            snapshot = RemoteLeRobotMetadataSnapshot(
                materialized,
                input_roots=roots,
                schema_version=(
                    REMOTE_METADATA_SOURCE_SNAPSHOT_SCHEMA_VERSION
                    if source_bindings
                    else REMOTE_METADATA_SNAPSHOT_SCHEMA_VERSION
                ),
                skipped_datasets=all_skips,
                skipped_input_roots=skipped_roots,
                source_bindings=source_bindings,
            )
            snapshot.write(target)
            status = "completed"
        return snapshot, visited, peak, status

    def _materialize(
        self,
        datasets: tuple[RemoteLeRobotDatasetMetadata, ...],
        *,
        roots: tuple[str, ...],
    ) -> tuple[tuple[RemoteLeRobotDatasetMetadata, ...], tuple[SkippedLeRobotDataset, ...], int]:
        active = 0
        peak = 0
        lock = Lock()
        materialized: dict[str, RemoteLeRobotDatasetMetadata] = {}
        skipped: dict[str, SkippedLeRobotDataset] = {}

        def materialize(
            dataset: RemoteLeRobotDatasetMetadata,
        ) -> RemoteLeRobotDatasetMetadata | SkippedLeRobotDataset:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                files = ManifestlessDatasetArtifactFileStore(
                    {dataset.dataset_uri: dataset.cache_root},
                )
                _, source_store = self._stores.source_set.select_for_uri(dataset.dataset_uri)
                artifacts: list[ArtifactRef] = []
                for artifact in dataset.artifacts:
                    complete = files.acquire(
                        artifact,
                        source_store=source_store,
                    )
                    artifacts.append(
                        ArtifactRef(
                            location=artifact.location,
                            kind=artifact.kind,
                            size_bytes=artifact.size_bytes,
                            state=(
                                ArtifactState.VERIFIED
                                if complete.sha256 is not None
                                else ArtifactState.PRESENT_UNVERIFIED
                            ),
                            sha256=complete.sha256,
                            version=artifact.version,
                        )
                    )
                LeRobotV21Format(dataset.cache_root, dataset_uri=dataset.dataset_uri).validate(
                    require_data_files=False, keep_first_duplicate=True, allow_index_gaps=True
                )
                return RemoteLeRobotDatasetMetadata(
                    dataset_uri=dataset.dataset_uri,
                    cache_root=dataset.cache_root,
                    artifacts=tuple(artifacts),
                )
            finally:
                with lock:
                    active -= 1

        with ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="recipe-metadata",
        ) as executor:
            pending = iter(datasets)
            futures: set[Future[RemoteLeRobotDatasetMetadata | SkippedLeRobotDataset]] = set()

            def submit_next() -> bool:
                try:
                    dataset = next(pending)
                except StopIteration:
                    return False
                futures.add(executor.submit(materialize, dataset))
                return True

            while len(futures) < self._max_workers and submit_next():
                pass
            while futures:
                completed, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
                for future in completed:
                    futures.remove(future)
                    dataset = future.result()
                    if isinstance(dataset, SkippedLeRobotDataset):
                        skipped[dataset.dataset_uri] = dataset
                    else:
                        materialized[dataset.dataset_uri] = dataset
                while len(futures) < self._max_workers and submit_next():
                    pass
        if len(materialized) + len(skipped) != len(datasets):
            raise DataInvariantError("remote LeRobot metadata materialization is incomplete")
        return (
            tuple(
                materialized[dataset.dataset_uri]
                for dataset in datasets
                if dataset.dataset_uri in materialized
            ),
            tuple(skipped[uri] for uri in sorted(skipped)),
            peak,
        )

    def _discover(
        self,
        roots: tuple[str, ...],
    ) -> tuple[
        tuple[RemoteLeRobotDatasetMetadata, ...],
        tuple[SkippedLeRobotDataset, ...],
        int,
        int,
    ]:
        pending = deque(roots)
        visited: set[str] = set()
        datasets: dict[str, RemoteLeRobotDatasetMetadata] = {}
        skipped: dict[str, SkippedLeRobotDataset] = {}
        max_active = 0
        with ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="recipe-discovery",
        ) as executor:
            active: dict[
                Future[
                    tuple[
                        RemoteLeRobotDatasetMetadata | None,
                        tuple[str, ...],
                        tuple[str, ...],
                    ]
                ],
                str,
            ] = {}

            def submit_next() -> bool:
                while pending:
                    uri = pending.popleft()
                    if uri not in roots and uri.rsplit("/", 1)[-1].startswith("_orphans"):
                        continue
                    if uri in visited:
                        continue
                    if self._stores.is_discovery_excluded(uri):
                        continue
                    visited.add(uri)
                    active[executor.submit(self._inspect_prefix, uri)] = uri
                    return True
                return False

            while len(active) < self._max_workers and submit_next():
                pass
            max_active = max(max_active, len(active))
            while active:
                completed, _ = wait(tuple(active), return_when=FIRST_COMPLETED)
                for future in completed:
                    uri = active.pop(future)
                    dataset, children, missing_paths = future.result()
                    if dataset is not None:
                        datasets[dataset.dataset_uri] = dataset
                    if missing_paths:
                        input_root = next(root for root in roots if uri_contains(root, uri))
                        skipped[uri] = SkippedLeRobotDataset(uri, input_root, missing_paths)
                    pending.extend(children)
                while len(active) < self._max_workers and submit_next():
                    pass
                max_active = max(max_active, len(active))
        return (
            tuple(datasets[uri] for uri in sorted(datasets)),
            tuple(skipped[uri] for uri in sorted(skipped)),
            len(visited),
            max_active,
        )

    def _inspect_prefix(
        self,
        dataset_uri: str,
    ) -> tuple[RemoteLeRobotDatasetMetadata | None, tuple[str, ...], tuple[str, ...]]:
        _, store = self._stores.source_set.select_for_uri(dataset_uri)
        if store.backend is not StorageBackend.OBJECT:
            raise ConfigurationError(
                f"remote LeRobot discovery requires an object store: {dataset_uri}"
            )
        artifacts: list[ArtifactRef] = []
        missing_paths: list[str] = []
        for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS:
            location = store.parse_location(
                join_uri(dataset_uri, relative.as_posix()),
                role=StorageRole.ARTIFACT,
            )
            try:
                observed = store.stat(location)
            except StorageNotFoundError:
                missing_paths.append(relative.as_posix())
                continue
            artifacts.append(
                ArtifactRef(
                    location=observed.location,
                    kind="dataset_metadata",
                    size_bytes=observed.size_bytes,
                    state=ArtifactState.PRESENT_UNVERIFIED,
                    sha256=observed.sha256,
                    version=observed.version,
                )
            )
        if not missing_paths:
            target = self._router.resolve_cache(dataset_uri)
            if target is None:
                raise ConfigurationError(
                    f"remote LeRobot Dataset has no managed cache route: {dataset_uri}"
                )
            return (
                RemoteLeRobotDatasetMetadata(
                    dataset_uri=dataset_uri,
                    cache_root=target.root,
                    artifacts=tuple(artifacts),
                ),
                (),
                (),
            )
        if not isinstance(store, PrefixDiscoveryStore):
            raise ConfigurationError(
                f"remote LeRobot discovery requires prefix discovery: {dataset_uri}"
            )
        relative_prefix = dataset_uri.removeprefix(store.root_uri).strip("/")
        prefixes = store.list_child_prefixes(relative_prefix)
        meta_prefix = f"{relative_prefix}/meta" if relative_prefix else "meta"
        marker = meta_prefix in prefixes
        if not marker and not artifacts:
            for payload in ("data", "videos"):
                payload_prefix = f"{relative_prefix}/{payload}" if relative_prefix else payload
                if self._stores.is_discovery_excluded(join_uri(store.root_uri, payload_prefix)):
                    continue
                if payload_prefix in prefixes and any(
                    child.rsplit("/", 1)[-1].startswith("chunk-")
                    for child in store.list_child_prefixes(payload_prefix)
                ):
                    marker = True
                    break
        children = tuple(
            join_uri(store.root_uri, child)
            for child in prefixes
            if not (artifacts or marker)
            or child.rsplit("/", 1)[-1] not in {"meta", "data", "videos"}
        )
        return None, children, tuple(sorted(missing_paths)) if artifacts or marker else ()

    def _budget_metrics(self) -> tuple[int, int, int]:
        budget = self._stores.transfer_budget
        if budget is None:
            return 0, 0, 0
        snapshot = budget.snapshot()
        return snapshot.request_attempts, snapshot.retry_attempts, snapshot.downloaded_bytes


class RemoteEpisodeFieldsLoader:
    """Exact-object materialization for Driver fallback and lazy Worker fields."""

    def __init__(
        self,
        *,
        deployment: FrozenDeploymentView,
        dataset_uri: str,
        cache_root: Path,
        storage_registry: StorageProviderRegistry | None = None,
    ) -> None:
        self.deployment = deployment
        self.dataset_uri = dataset_uri
        self.cache_root = cache_root
        self.storage_registry = storage_registry
        self._stores: StoreSet | None = None
        self._files: ManifestlessDatasetArtifactFileStore | None = None

    def bind_runtime_storage(self, stores: StoreSet) -> None:
        """Reuse Driver transports during exceptional metadata-index resolution."""
        self._stores = stores
        self._files = ManifestlessDatasetArtifactFileStore({self.dataset_uri: self.cache_root})

    def _materialize_parquet(self, request: EpisodeFieldsRequest) -> Path:
        stores, files = self._runtime_dependencies()
        parquet_uri = join_uri(self.dataset_uri, request.data_key)
        _, source_store = stores.source_set.select_for_uri(parquet_uri)
        source = source_store.parse_location(parquet_uri, role=StorageRole.ARTIFACT)
        version: str | None
        if request.source_size_bytes is None or (
            request.source_version is None and request.source_sha256 is None
        ):
            observed = source_store.stat(source)
            size_bytes = observed.size_bytes
            sha256 = observed.sha256
            version = observed.version
        else:
            size_bytes = request.source_size_bytes
            sha256 = request.source_sha256
            version = request.source_version
        source_ref = ArtifactRef(
            location=source,
            kind="parquet",
            size_bytes=size_bytes,
            state=ArtifactState.PRESENT_UNVERIFIED,
            sha256=sha256,
            version=version,
        )
        complete = files.acquire(
            source_ref,
            source_store=source_store,
        )
        if request.source_sha256 is not None and (
            compute_file_identity(complete.path).sha256 != request.source_sha256
        ):
            raise StoragePreconditionFailedError(
                f"Parquet checksum differs for episode_uid={request.episode_uid}: {parquet_uri}"
            )
        return complete.path

    def load_task_indices(self, request: EpisodeFieldsRequest) -> tuple[int, ...] | None:
        return read_episode_task_indices(
            self._materialize_parquet(request), context=request.episode_uid
        )

    def load_fields(self, request: EpisodeFieldsRequest) -> Mapping[str, object]:
        data = read_episode_parquet_columns(
            self._materialize_parquet(request),
            columns=request.columns,
            context=request.episode_uid,
            expected_frame_count=request.expected_frame_count,
        )
        return {target: data.columns[source] for source, target in request.field_map.items()}

    def _runtime_dependencies(
        self,
    ) -> tuple[StoreSet, ManifestlessDatasetArtifactFileStore]:
        from recipe.deployment.worker import build_worker_stores

        stores = self._stores
        files = self._files
        if stores is None:
            if self.storage_registry is None:
                raise ConfigurationError("remote Reader Worker requires the Run storage registry")
            stores = build_worker_stores(self.deployment, storage_registry=self.storage_registry)
            if stores is None or stores.profile is None or stores.profile.cache is None:
                raise ConfigurationError(
                    "remote episode fields require Worker storage.cache configuration"
                )
            files = ManifestlessDatasetArtifactFileStore(
                {self.dataset_uri: self.cache_root},
            )
            self._stores = stores
            self._files = files
        assert files is not None
        return stores, files

    def __getstate__(
        self,
    ) -> tuple[
        FrozenDeploymentView,
        str,
        Path,
        StorageProviderRegistry | None,
    ]:
        return (
            self.deployment,
            self.dataset_uri,
            self.cache_root,
            self.storage_registry,
        )

    def __setstate__(
        self,
        state: tuple[
            FrozenDeploymentView,
            str,
            Path,
            StorageProviderRegistry | None,
        ],
    ) -> None:
        (
            self.deployment,
            self.dataset_uri,
            self.cache_root,
            self.storage_registry,
        ) = state
        self._stores = None
        self._files = None


class RemoteDatasetMetadataLoader:
    """Worker-local recovery of the Driver-frozen three-file metadata closure."""

    def __init__(
        self,
        *,
        deployment: FrozenDeploymentView,
        dataset: RemoteLeRobotDatasetMetadata,
        storage_registry: StorageProviderRegistry | None = None,
    ) -> None:
        self.deployment = deployment
        self.dataset = dataset
        self.storage_registry = storage_registry
        self._artifacts = {artifact.location.uri: artifact for artifact in dataset.artifacts}
        self._stores: StoreSet | None = None
        self._files: ManifestlessDatasetArtifactFileStore | None = None

    def materialize(self, relative_key: str) -> Path:
        """Return the frozen metadata object after validating its cache identity."""

        uri = join_uri(self.dataset.dataset_uri, relative_key)
        try:
            source_ref = self._artifacts[uri]
        except KeyError as error:
            raise DataInvariantError(
                f"remote metadata identity was not frozen during planning: {uri}"
            ) from error
        expected = self.dataset.cache_root.joinpath(*relative_key.split("/"))
        stores, files = self._runtime_dependencies()
        _, source_store = stores.source_set.select_for_uri(uri)
        complete = files.acquire(
            source_ref,
            source_store=source_store,
        )
        expected = self.dataset.cache_root.joinpath(*relative_key.split("/"))
        if complete.path != expected:
            raise DataInvariantError("remote metadata cache resolved outside its Dataset mirror")
        return complete.path

    def _runtime_dependencies(
        self,
    ) -> tuple[StoreSet, ManifestlessDatasetArtifactFileStore]:
        from recipe.deployment.worker import build_worker_stores

        stores = self._stores
        files = self._files
        if stores is None:
            if self.storage_registry is None:
                raise ConfigurationError("remote Reader Worker requires the Run storage registry")
            stores = build_worker_stores(self.deployment, storage_registry=self.storage_registry)
            if stores is None or stores.profile is None or stores.profile.cache is None:
                raise ConfigurationError(
                    "remote metadata requires Worker storage.cache configuration"
                )
            files = ManifestlessDatasetArtifactFileStore(
                {self.dataset.dataset_uri: self.dataset.cache_root},
            )
            self._stores = stores
            self._files = files
        assert files is not None
        return stores, files

    def __getstate__(
        self,
    ) -> tuple[
        FrozenDeploymentView,
        RemoteLeRobotDatasetMetadata,
        StorageProviderRegistry | None,
    ]:
        return (
            self.deployment,
            self.dataset,
            self.storage_registry,
        )

    def __setstate__(
        self,
        state: tuple[
            FrozenDeploymentView,
            RemoteLeRobotDatasetMetadata,
            StorageProviderRegistry | None,
        ],
    ) -> None:
        (
            self.deployment,
            self.dataset,
            self.storage_registry,
        ) = state
        self._artifacts = {artifact.location.uri: artifact for artifact in self.dataset.artifacts}
        self._stores = None
        self._files = None


def seed_exact_mirror_object(
    source_store: DatasetSource,
    source: StorageLocation,
    *,
    target: Path,
    expected_size_bytes: int,
    expected_sha256: str | None,
) -> None:
    """Download one immutable object atomically into an exact Dataset mirror path."""

    target.parent.mkdir(parents=True, exist_ok=True)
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
            digest = hashlib.sha256()
            size_bytes = 0
            with source_store.open_reader(source) as reader:
                while chunk := reader.read(_COPY_BUFFER_SIZE):
                    writer.write(chunk)
                    digest.update(chunk)
                    size_bytes += len(chunk)
            writer.flush()
            os.fsync(writer.fileno())

        if size_bytes != expected_size_bytes:
            raise DataInvariantError(
                f"episode object size changed while reading {source.uri!r}: "
                f"expected {expected_size_bytes} bytes, received {size_bytes}"
            )
        if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
            raise DataInvariantError(
                f"episode object checksum does not match its stat identity: {source.uri}"
            )
        os.replace(temporary_path, target)
        temporary_path = None
        _fsync_directory(target.parent)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _canonical_object_uri(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError("remote LeRobot input URI must be non-empty")
    try:
        return canonicalize_uri(value, backend=StorageBackend.OBJECT)
    except ValueError as error:
        raise ConfigurationError(f"invalid remote LeRobot input URI {value!r}") from error


def _canonical_line(value: Mapping[str, object]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode("utf-8")
