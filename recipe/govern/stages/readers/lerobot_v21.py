"""LeRobot v2.1 Reader and its S1a/S1b/S2 execution Stages."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.parse import unquote, urlsplit

from recipe.common.core.errors import ConfigurationError, ContractError, DataInvariantError
from recipe.common.core.fields import EpisodeFields, EpisodeFieldsLoader, EpisodeFieldsRequest
from recipe.common.core.models import DatasetManifest, Episode, EpisodeMedia, EpisodeRef
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import (
    CompositeStage,
    PipelineStart,
    Stage,
    StageDescription,
    StageRole,
    initialize_stage,
)
from recipe.common.core.tasks import (
    DEFAULT_MAX_EPISODES_PER_TASK,
    DatasetTask,
    DatasetTaskPlan,
    EpisodeRefTask,
    EpisodeTask,
    EpisodeTaskPackingConfig,
    iter_packed_episode_refs,
    pack_episode_refs,
)
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.status.input_data import InputDataSummary, InputRootDataSummary
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageBackend,
    StorageLocation,
    StoragePreconditionFailedError,
    StorageProviderRegistry,
    StorageRole,
    StorageScope,
    StoreSet,
    canonicalize_uri,
    join_uri,
    uri_contains,
)
from recipe.govern.stages.lerobot_format import (
    LeRobotV21Format,
    LeRobotV21Info,
    LocalEpisodeFieldsLoader,
)
from recipe.govern.stages.readers.lerobot_remote import (
    RemoteDatasetMetadataLoader,
    RemoteEpisodeFieldsLoader,
    RemoteLeRobotDatasetMetadata,
    RemoteLeRobotMetadataPreparer,
    RemoteLeRobotMetadataSnapshot,
    SkippedLeRobotDataset,
)

_LOGGER = logging.getLogger(__name__)


def _canonical_metadata_line(value: Mapping[str, object]) -> bytes:
    return (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


if TYPE_CHECKING:
    from recipe.common.storage import OutputRouter
    from recipe.deployment import FrozenDeploymentView
    from recipe.govern.governance.dataset_reports import DatasetStageReport


class EpisodeValidator(Protocol):
    """Validator contract applied after the unified Episode view is built."""

    def validate(self, episode: Episode) -> None:
        """Raise a contextual exception when an Episode is invalid."""


class LeRobotTaskPlanSource:
    """Replay deterministic Reader Tasks without assigning page identities."""

    def __init__(
        self,
        reader: LeRobotReader,
        dataset_task_processor: Callable[
            [
                Iterable[DatasetTask],
                tuple[Stage[DatasetTask, DatasetTask], ...],
                Callable[[DatasetTask], DatasetTask | None],
            ],
            Iterable[DatasetTask | None],
        ]
        | None = None,
        skip_report_path: str | Path | None = None,
    ) -> None:
        self._reader = reader
        manifests: list[DatasetManifest] = []
        infos: dict[str, LeRobotV21Info] = {}
        self._dataset_results: dict[str, dict[str, object]] = {}
        skipped: dict[str, dict[str, str]] = {}
        skip_lock = Lock()

        def record_skip(dataset_uri: str, stage: str, error_type: str, error: str) -> None:
            detail = sanitize_text(error, limit=1000)
            with skip_lock:
                skipped[dataset_uri] = {
                    "dataset_uri": dataset_uri,
                    "stage": stage,
                    "error_type": error_type,
                    "error": detail,
                }
            _LOGGER.warning(
                "skipping Dataset %s after %s: %s: %s",
                dataset_uri,
                stage,
                error_type,
                detail,
                extra={"event": "source.dataset_plan_skipped", "logical_stage_name": stage},
            )

        roots = tuple(
            dict.fromkeys(
                canonicalize_uri(path, backend=StorageBackend.OBJECT)
                if isinstance(path, str) and urlsplit(path).scheme not in {"", "file"}
                else _resolve_input_path(path).as_uri()
                for path in reader.paths
            )
        )
        self._discovered_manifests = reader.discover_datasets()
        for manifest in self._discovered_manifests:
            try:
                dataset_format = reader._format_for_manifest(manifest)
                info = dataset_format.load_effective_info()
            except DataInvariantError as error:
                record_skip(
                    manifest.dataset_uri,
                    reader.DATASET_PLAN_STAGE_NAME,
                    type(error).__name__,
                    str(error),
                )
                continue
            infos[manifest.dataset_id] = info
            self._dataset_results[manifest.dataset_id] = _source_metadata_results(
                dataset_format, info
            )
            manifests.append(
                replace(
                    manifest,
                    expected_episode_count=reader._expected_episode_count(manifest, info=info),
                )
            )
        if reader.dataset_stages and any(manifest.expected_episode_count for manifest in manifests):
            for stage in reader.dataset_stages:
                initialize_stage(stage)
            tasks = (
                DatasetTask(
                    manifest,
                    operator_results=self._dataset_results[manifest.dataset_id],
                    source_to_episode_fields=reader.source_to_episode_fields(manifest),
                )
                for manifest in manifests
            )

            def process(task: DatasetTask) -> DatasetTask | None:
                for stage in reader.dataset_stages:
                    started = monotonic()
                    _LOGGER.info(
                        "Dataset stage started dataset_uri=%s stage=%s",
                        task.manifest.dataset_uri,
                        stage.name,
                        extra={
                            "event": "source.dataset_stage_started",
                            "logical_stage_name": stage.name,
                        },
                    )
                    try:
                        processed = stage.process(task)
                    except DataInvariantError as error:
                        record_skip(
                            task.manifest.dataset_uri, stage.name, type(error).__name__, str(error)
                        )
                        return None
                    _LOGGER.info(
                        "Dataset stage completed dataset_uri=%s stage=%s elapsed_seconds=%.3f",
                        task.manifest.dataset_uri,
                        stage.name,
                        monotonic() - started,
                        extra={
                            "event": "source.dataset_stage_completed",
                            "logical_stage_name": stage.name,
                        },
                    )
                    if not isinstance(processed, DatasetTask):
                        raise ContractError(f"dataset Stage {stage.name!r} must return DatasetTask")
                    task = processed
                    status = task.operator_results.get("dataset_semantic_parsing_status")
                    if isinstance(status, Mapping) and status.get("success") is False:
                        error_type = status.get("error_type")
                        error_message = status.get("error")
                        if not isinstance(error_type, str) or not isinstance(error_message, str):
                            raise ContractError(
                                "dataset semantic parsing failure must include an error"
                            )
                        record_skip(
                            task.manifest.dataset_uri, stage.name, error_type, error_message
                        )
                        return None
                return task

            processed_tasks = (
                map(process, tasks)
                if dataset_task_processor is None
                else dataset_task_processor(tasks, reader.dataset_stages, process)
            )
            prepared: list[DatasetManifest] = []
            expected_ids = {manifest.dataset_id for manifest in manifests}
            seen_ids: set[str] = set()
            for task in processed_tasks:
                if task is None:
                    continue
                if not isinstance(task, DatasetTask):
                    raise ContractError("dataset task processor must return DatasetTask values")
                if task.dataset_id not in expected_ids or task.dataset_id in seen_ids:
                    raise ContractError(
                        "dataset task processor changed or duplicated Dataset identity"
                    )
                seen_ids.add(task.dataset_id)
                prepared.append(task.manifest)
                self._dataset_results[task.manifest.dataset_id] = task.operator_results
            skipped_ids = {
                manifest.dataset_id for manifest in manifests if manifest.dataset_uri in skipped
            }
            if seen_ids & skipped_ids or seen_ids | skipped_ids != expected_ids:
                raise ContractError("dataset task processor omitted a Dataset")
            manifests = prepared
        if skip_report_path is not None:
            write_json_object_atomic(
                Path(skip_report_path),
                {
                    "schema_version": "1",
                    "discovered_dataset_count": len(manifests) + len(skipped),
                    "accepted_dataset_count": len(manifests),
                    "skipped_dataset_count": len(skipped),
                    "skipped_datasets": [skipped[uri] for uri in sorted(skipped)],
                },
            )
        if not manifests:
            raise DataInvariantError("no valid Dataset remains after dataset-level checks")
        input_totals = {root: InputRootDataSummary(root) for root in roots}
        for manifest in manifests:
            info = infos[manifest.dataset_id]
            root = reader._dataset_input_roots[manifest.dataset_uri]
            previous = input_totals[root]
            duration = (
                info.total_frames / info.fps
                if info.total_frames is not None
                and info.fps is not None
                and math.isfinite(info.fps)
                and info.fps > 0
                else None
            )
            if duration is not None and not math.isfinite(duration):
                duration = None
            input_totals[root] = InputRootDataSummary(
                root,
                dataset_count=previous.dataset_count + 1,
                episode_count=previous.episode_count + info.total_episodes,
                known_duration_seconds=previous.known_duration_seconds + (duration or 0.0),
                unknown_duration_datasets=previous.unknown_duration_datasets + (duration is None),
            )
        self.input_data_summary = InputDataSummary(tuple(input_totals.values()))
        self._manifests = tuple(sorted(manifests, key=lambda item: item.dataset_id))

    @property
    def manifests(self) -> tuple[DatasetManifest, ...]:
        return self._manifests

    @property
    def required_metadata_bytes(self) -> int:
        """Return the exact size of the three metadata inputs frozen by this Reader."""

        return self._reader._required_metadata_bytes(self._discovered_manifests)

    @property
    def source_identity(self) -> str:
        """Bind the discovered metadata closure, including rejected Datasets."""

        return self._reader._required_metadata_source_identity(self._discovered_manifests)

    def dataset_operator_results(self, manifest: DatasetManifest) -> dict[str, object]:
        if manifest not in self._manifests:
            raise DataInvariantError("Dataset manifest changed after the Task plan was frozen")
        return deepcopy(self._dataset_results.get(manifest.dataset_id, {}))

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
        if manifest not in self._manifests:
            raise DataInvariantError("Dataset manifest changed after the Task plan was frozen")
        results = self._dataset_results.get(manifest.dataset_id, {})
        yield from self._reader.iter_dataset_tasks(manifest, dataset_operator_results=results)


@component(name="lerobot", kind=ComponentKind.READER)
class LeRobotReader(CompositeStage[PipelineStart, EpisodeTask]):
    """Logical Reader that decomposes into S1a, S1b, and S2 Stages.

    S1a freezes canonical dataset boundaries, S1b validates and packs stable
    EpisodeRef tasks, and S2 creates the source-format-independent Episode
    view. S1b resolves task indices from metadata, reading Parquet only for
    unmatched or ambiguous descriptions. S2 keeps fields and media lazy.
    """

    RESUME_STAGE_NAME = "lerobot_v21.read"
    DATASET_PLAN_STAGE_NAME = "lerobot_v21.dataset_plan"

    @classmethod
    def describe(
        cls,
        *,
        name: str,
        parameters: Mapping[str, Any],
        dataset_stages: tuple[StageDescription, ...] = (),
    ) -> tuple[StageDescription, ...]:
        return (
            *_DiscoverDatasetsStage.describe(name="lerobot_v21.discover", parameters={}),
            *dataset_stages,
            *_DatasetPlanStage.describe(name=cls.DATASET_PLAN_STAGE_NAME, parameters={}),
            *_ExpandDatasetPlanStage.describe(
                name="lerobot_v21.expand_dataset_plan", parameters={}
            ),
            *_ReadEpisodesStage.describe(name=cls.RESUME_STAGE_NAME, parameters={}),
        )

    @staticmethod
    def validate_configuration(
        paths: Iterable[str | Path],
        *,
        semantic_map: Mapping[str, str] | None = None,
        validators: Iterable[EpisodeValidator] = (),
        dataset_stages: Iterable[Stage[DatasetTask, DatasetTask]] = (),
        max_episodes_per_task: int = DEFAULT_MAX_EPISODES_PER_TASK,
        max_frames_per_task: int | None = None,
        allow_sparse_episode_indices: bool = False,
    ) -> tuple[
        tuple[str | Path, ...],
        dict[str, str],
        tuple[EpisodeValidator, ...],
        tuple[Stage[DatasetTask, DatasetTask], ...],
        EpisodeTaskPackingConfig,
    ]:
        if type(allow_sparse_episode_indices) is not bool:
            raise ConfigurationError("allow_sparse_episode_indices must be boolean")
        return LeRobotReader.validate_common_configuration(
            paths,
            semantic_map=semantic_map,
            validators=validators,
            dataset_stages=dataset_stages,
            max_episodes_per_task=max_episodes_per_task,
            max_frames_per_task=max_frames_per_task,
        )

    @staticmethod
    def validate_common_configuration(
        paths: Iterable[str | Path],
        *,
        semantic_map: Mapping[str, str] | None = None,
        validators: Iterable[EpisodeValidator] = (),
        dataset_stages: Iterable[Stage[DatasetTask, DatasetTask]] = (),
        max_episodes_per_task: int = DEFAULT_MAX_EPISODES_PER_TASK,
        max_frames_per_task: int | None = None,
    ) -> tuple[
        tuple[str | Path, ...],
        dict[str, str],
        tuple[EpisodeValidator, ...],
        tuple[Stage[DatasetTask, DatasetTask], ...],
        EpisodeTaskPackingConfig,
    ]:
        configured_paths = tuple(paths)
        if not configured_paths:
            raise ConfigurationError("LeRobotReader paths must not be empty")
        if any(isinstance(path, str) and not path.strip() for path in configured_paths):
            raise ConfigurationError("LeRobotReader paths must not contain empty values")

        configured_semantic_map = dict(semantic_map or {})
        if any(
            not source.strip() or not target.strip()
            for source, target in configured_semantic_map.items()
        ):
            raise ConfigurationError("semantic_map must contain non-empty source and target names")
        if len(set(configured_semantic_map.values())) != len(configured_semantic_map):
            raise ConfigurationError("semantic_map target names must be unique")
        configured_validators = tuple(validators)
        if any(
            not callable(getattr(validator, "validate", None))
            for validator in configured_validators
        ):
            raise ConfigurationError("every Reader validator must implement validate(episode)")
        configured_dataset_stages = tuple(dataset_stages)
        if any(
            not isinstance(stage, Stage) or stage.role is not StageRole.PROCESSOR
            for stage in configured_dataset_stages
        ):
            raise ConfigurationError("every Reader dataset stage must be a processor Stage")

        try:
            packing_config = EpisodeTaskPackingConfig(
                max_episodes_per_task=max_episodes_per_task,
                max_frames_per_task=max_frames_per_task,
            )
        except ValueError as error:
            raise ConfigurationError(str(error)) from error
        return (
            configured_paths,
            configured_semantic_map,
            configured_validators,
            configured_dataset_stages,
            packing_config,
        )

    def __init__(
        self,
        paths: Iterable[str | Path],
        *,
        semantic_map: Mapping[str, str] | None = None,
        validators: Iterable[EpisodeValidator] = (),
        dataset_stages: Iterable[Stage[DatasetTask, DatasetTask]] = (),
        max_episodes_per_task: int = DEFAULT_MAX_EPISODES_PER_TASK,
        max_frames_per_task: int | None = None,
        allow_sparse_episode_indices: bool = False,
    ) -> None:
        super().__init__(name="lerobot_v21_reader", role=StageRole.SOURCE)
        (
            self.paths,
            self.semantic_map,
            self.validators,
            self.dataset_stages,
            self.packing_config,
        ) = LeRobotReader.validate_configuration(
            paths=paths,
            semantic_map=semantic_map,
            validators=validators,
            dataset_stages=dataset_stages,
            max_episodes_per_task=max_episodes_per_task,
            max_frames_per_task=max_frames_per_task,
            allow_sparse_episode_indices=allow_sparse_episode_indices,
        )
        self.allow_sparse_episode_indices = allow_sparse_episode_indices
        self._remote_snapshot: RemoteLeRobotMetadataSnapshot | None = None
        self._remote_by_dataset_uri: dict[str, RemoteLeRobotDatasetMetadata] = {}
        self._remote_metadata_loaders: dict[str, RemoteDatasetMetadataLoader] = {}
        self._remote_fields_loaders: dict[str, RemoteEpisodeFieldsLoader] = {}
        self._driver_stores: StoreSet | None = None
        self._storage_registry: StorageProviderRegistry | None = None
        self._driver_router: OutputRouter | None = None
        self._frozen_deployment: FrozenDeploymentView | None = None
        self._discovery_report_path: Path | None = None
        self._local_skipped_datasets: tuple[SkippedLeRobotDataset, ...] = ()
        self._local_skipped_input_roots: tuple[str, ...] = ()
        self._dataset_input_roots: dict[str, str] = {}
        self._logged_discovery_warnings: set[str] = set()

    def configure_discovery_report(self, path: str | Path) -> None:
        """Bind the Run-local diagnostic copy of local discovery decisions."""

        self._discovery_report_path = Path(path)

    def decompose(self) -> tuple[Stage[object, object], ...]:
        """Expand the logical Reader into dataset planning and episode loading Stages."""

        return cast(
            tuple[Stage[object, object], ...],
            (
                _DiscoverDatasetsStage(self),
                *self.dataset_stages,
                _DatasetPlanStage(self),
                _ExpandDatasetPlanStage(),
                _ReadEpisodesStage(self),
            ),
        )

    @property
    def has_remote_inputs(self) -> bool:
        """Return whether Runtime must bind remote storage before discovery."""

        return bool(self._remote_input_uris())

    @property
    def prepared_remote_metadata(self) -> RemoteLeRobotMetadataSnapshot | None:
        """Return the active frozen remote source snapshot, if the Run has installed one."""
        return self._remote_snapshot

    def is_remote_dataset(self, dataset_uri: str) -> bool:
        """Whether this Dataset uses the prepared remote source and managed mirror."""

        return dataset_uri in self._remote_by_dataset_uri

    def resume_stage(self) -> Stage[EpisodeRefTask, EpisodeTask]:
        """Return a fresh S2 stage for RefSource-driven Pass 2 execution."""

        return _ReadEpisodesStage(self)

    def discover_datasets(self) -> tuple[DatasetManifest, ...]:
        """S1a: discover canonical, deduplicated local or prepared remote roots."""

        discovered_roots: set[Path] = set()
        dataset_input_roots: dict[str, str] = {}
        local_roots: set[Path] = set()
        for configured_path in self.paths:
            if isinstance(configured_path, str) and urlsplit(configured_path).scheme not in {
                "",
                "file",
            }:
                continue
            input_root = _resolve_input_path(configured_path)
            if not input_root.is_dir():
                raise ConfigurationError(f"LeRobotReader path is not a directory: {input_root}")
            local_roots.add(input_root)

        ordered_roots = tuple(sorted(local_roots))
        for index, left in enumerate(ordered_roots):
            for right in ordered_roots[index + 1 :]:
                if left in right.parents:
                    raise ConfigurationError(
                        f"LeRobotReader input roots overlap: {left} and {right}"
                    )
        local_skips: list[SkippedLeRobotDataset] = []
        skipped_roots: list[str] = []
        for input_root in ordered_roots:
            found, missing = _discover_dataset_roots(
                input_root,
                exclude=(
                    None
                    if self._driver_stores is None
                    else self._driver_stores.is_discovery_excluded
                ),
            )
            local_skips.extend(
                SkippedLeRobotDataset(
                    dataset_uri=candidate.as_uri(),
                    input_root_uri=input_root.as_uri(),
                    missing_paths=paths,
                )
                for candidate, paths in missing
            )
            for candidate in sorted(found):
                dataset_input_roots.setdefault(candidate.as_uri(), input_root.as_uri())
            if not found:
                skipped_roots.append(input_root.as_uri())
            discovered_roots.update(found)

        self._local_skipped_datasets = tuple(sorted(local_skips, key=lambda item: item.dataset_uri))
        self._local_skipped_input_roots = tuple(skipped_roots)
        for skipped in self._local_skipped_datasets:
            warning_key = f"dataset:{skipped.dataset_uri}"
            if warning_key in self._logged_discovery_warnings:
                continue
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
            self._logged_discovery_warnings.add(warning_key)
        for root in self._local_skipped_input_roots:
            warning_key = f"root:{root}"
            if warning_key in self._logged_discovery_warnings:
                continue
            _LOGGER.warning(
                "skipping LeRobot input root %s: no valid Dataset",
                root,
                extra={
                    "event": "source.input_root_skipped",
                    "component": "lerobot_v21.discover",
                    "logical_stage_name": "lerobot_v21.discover",
                },
            )
            self._logged_discovery_warnings.add(warning_key)
        if self._discovery_report_path is not None:
            write_json_object_atomic(
                self._discovery_report_path,
                {
                    "schema_version": "1",
                    "scope": "local",
                    "dataset_count": len(discovered_roots),
                    "skipped_dataset_count": len(self._local_skipped_datasets),
                    "skipped_datasets": [item.to_dict() for item in self._local_skipped_datasets],
                    "skipped_input_root_count": len(self._local_skipped_input_roots),
                    "skipped_input_roots": list(self._local_skipped_input_roots),
                },
            )

        manifests = [_manifest_for_root(root) for root in discovered_roots]
        if self._remote_snapshot is not None:
            for dataset in self._remote_snapshot.datasets:
                dataset_input_roots[dataset.dataset_uri] = next(
                    root
                    for root in self._remote_snapshot.input_roots
                    if uri_contains(root, dataset.dataset_uri)
                )
            manifests.extend(
                DatasetManifest(
                    format_name=LeRobotV21Format.FORMAT_NAME,
                    dataset_uri=dataset.dataset_uri,
                    episode_index_uri=join_uri(
                        dataset.dataset_uri,
                        LeRobotV21Format.EPISODES_PATH.as_posix(),
                    ),
                )
                for dataset in self._remote_snapshot.datasets
            )
        elif self._remote_input_uris():
            raise ConfigurationError(
                "remote LeRobot inputs require Runtime metadata preparation before discovery"
            )

        remote_skips = (
            0 if self._remote_snapshot is None else len(self._remote_snapshot.skipped_datasets)
        )
        remote_roots = (
            0 if self._remote_snapshot is None else len(self._remote_snapshot.skipped_input_roots)
        )
        _LOGGER.info(
            "LeRobot discovery completed datasets=%d skipped_datasets=%d skipped_input_roots=%d",
            len(manifests),
            len(self._local_skipped_datasets) + remote_skips,
            len(self._local_skipped_input_roots) + remote_roots,
            extra={
                "event": "source.discovery_completed",
                "component": "lerobot_v21.discover",
                "logical_stage_name": "lerobot_v21.discover",
            },
        )
        if not manifests:
            raise DataInvariantError(
                "no LeRobot v2.1 dataset roots were discovered across all input roots"
            )
        if self.allow_sparse_episode_indices:
            manifests = [replace(m, allow_sparse_episode_indices=True) for m in manifests]
        self._dataset_input_roots = dataset_input_roots
        return tuple(sorted(manifests, key=lambda manifest: manifest.dataset_uri))

    def configure_runtime_storage(
        self,
        *,
        stores: StoreSet,
        router: OutputRouter,
        deployment: FrozenDeploymentView,
    ) -> None:
        """Bind Deployment storage and discovery policy without changing the Recipe."""
        self._driver_stores = stores
        self._storage_registry = stores.registry
        self._driver_router = router
        self._frozen_deployment = deployment

    def prepare_remote_metadata(
        self,
        *,
        snapshot_path: str | Path,
        report_path: str | Path,
    ) -> RemoteLeRobotMetadataSnapshot | None:
        """Prepare exact remote metadata once and install its recovery snapshot."""

        remote_inputs = self._remote_input_uris()
        if not remote_inputs:
            return None
        if self._remote_snapshot is not None:
            self._remote_snapshot.write(snapshot_path)
            return self._remote_snapshot
        stores, router, deployment = self._remote_runtime_configuration()
        budget = stores.transfer_budget
        max_workers = 1 if budget is None else budget.profile.max_concurrent_requests
        snapshot = RemoteLeRobotMetadataPreparer(
            stores,
            router,
            max_workers=max_workers,
        ).prepare(
            remote_inputs,
            snapshot_path=snapshot_path,
            report_path=report_path,
        )
        self._install_remote_snapshot(snapshot, deployment=deployment)
        return snapshot

    def restore_remote_metadata(
        self,
        snapshot_path: str | Path,
        *,
        expected_source_identity: str,
    ) -> None:
        """Restore frozen remote identities without accepting a newer source version."""

        if not self._remote_input_uris():
            return
        _, _, deployment = self._remote_runtime_configuration()
        snapshot = RemoteLeRobotMetadataSnapshot.load(snapshot_path)
        self._install_remote_snapshot(snapshot, deployment=deployment)
        for skipped in snapshot.skipped_datasets:
            _LOGGER.warning(
                "skipping frozen LeRobot Dataset %s under %s: %s",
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
                "skipping frozen LeRobot input root %s: no valid Dataset",
                root,
                extra={
                    "event": "source.input_root_skipped",
                    "component": "lerobot_v21.discover",
                    "logical_stage_name": "lerobot_v21.discover",
                },
            )
        self.verify_discovery_source_identity(expected_source_identity)

    def verify_discovery_source_identity(self, expected_source_identity: str) -> None:
        """Check current local discovery against the frozen input closure."""

        manifests = self.discover_datasets()
        if self._required_metadata_source_identity(manifests) != expected_source_identity:
            raise DataInvariantError(
                "Reader discovery differs from the committed CollectionPlanSeal"
            )

    def restore_prepared_remote_metadata(
        self,
        snapshot_path: str | Path,
        *,
        report_path: str | Path,
    ) -> RemoteLeRobotMetadataSnapshot | None:
        """Restore and materialize exact metadata prepared earlier for the same run."""

        remote_inputs = self._remote_input_uris()
        if not remote_inputs:
            return None
        target = Path(snapshot_path).expanduser().resolve(strict=False)
        if not target.is_file():
            raise DataInvariantError(f"remote metadata recovery snapshot does not exist: {target}")
        self._remote_snapshot = None
        return self.prepare_remote_metadata(
            snapshot_path=target,
            report_path=report_path,
        )

    def enumerate_episode_refs(
        self,
        manifest: DatasetManifest,
        *,
        dataset_operator_results: Mapping[str, object] | None = None,
    ) -> tuple[EpisodeRef, ...]:
        """S1b: validate one manifest boundary and enumerate stable references."""

        return tuple(self.iter_episode_refs(manifest))

    def iter_episode_refs(
        self,
        manifest: DatasetManifest,
        *,
        metadata: LeRobotV21Format | None = None,
    ) -> Iterator[EpisodeRef]:
        """Stream stable references from the source or a metadata-only locator view.

        A supplied view needs only source coordinates and frame counts. Missing
        task indices stay unresolved so building locators never rereads Episode payloads.
        """

        dataset_format = metadata or self._format_for_manifest(manifest)
        descriptions = dataset_format.load_task_descriptions() if metadata is None else {}
        refs = dataset_format.iter_episode_refs(
            keep_first_duplicate=True, allow_index_gaps=True, task_descriptions=descriptions
        )
        for ordinal, ref in enumerate(refs):
            source_order = (
                ordinal if self.allow_sparse_episode_indices else ref.source_ref.source_order
            )
            if (
                ref.source_ref.dataset_uri != manifest.dataset_uri
                or source_order != ref.source_ref.source_order
            ):
                ref = EpisodeRef.from_source(
                    replace(
                        ref.source_ref, dataset_uri=manifest.dataset_uri, source_order=source_order
                    ),
                    frame_count=ref.frame_count,
                    task_names=ref.task_names,
                    task_indices=ref.task_indices,
                )
            if ref.task_indices is None and metadata is None:
                ref = self._resolve_unmatched_task_indices(ref, descriptions, dataset_format)
            yield ref

    def _resolve_unmatched_task_indices(
        self,
        ref: EpisodeRef,
        descriptions: Mapping[int, str],
        dataset_format: LeRobotV21Format,
    ) -> EpisodeRef:
        loader = self._remote_fields_loaders.get(ref.source_ref.dataset_uri)
        parquet_uri = join_uri(ref.source_ref.dataset_uri, cast(str, ref.source_ref.data_path))
        source_store = (
            self._runtime_stores().source_set.select_for_uri(parquet_uri)[1]
            if loader is not None
            else PosixArtifactStore(dataset_format.root, scope=StorageScope.NODE_LOCAL)
        )
        location = source_store.parse_location(parquet_uri, role=StorageRole.ARTIFACT)
        observed = source_store.stat(location)
        ref = replace(
            ref,
            source_ref=replace(
                ref.source_ref,
                data_version=observed.version,
                data_size_bytes=observed.size_bytes,
                data_sha256=observed.sha256,
            ),
        )
        request = EpisodeFieldsRequest(
            data_key=cast(str, ref.source_ref.data_path),
            columns=(),
            field_map={},
            expected_frame_count=ref.frame_count,
            episode_uid=ref.episode_uid,
            source_version=ref.source_ref.data_version,
            source_size_bytes=ref.source_ref.data_size_bytes,
            source_sha256=ref.source_ref.data_sha256,
        )
        indices = (
            loader.load_task_indices(request)
            if loader is not None
            else LocalEpisodeFieldsLoader(dataset_format.root).load_task_indices(request)
        )
        after = source_store.stat(location)
        if after.version != observed.version or after.size_bytes != observed.size_bytes:
            raise StoragePreconditionFailedError(
                f"task-index source changed during planning for episode_uid={ref.episode_uid}"
            )
        names = ref.task_names
        if indices is not None and all(index in descriptions for index in indices):
            names = tuple(
                dict.fromkeys(descriptions[index] for index in indices if descriptions[index])
            )
        _LOGGER.warning(
            "task metadata lookup from Parquet episode_uid=%s dataset_uri=%s task_indices=%s",
            ref.episode_uid,
            ref.source_ref.dataset_uri,
            indices,
        )
        return replace(ref, task_names=names, task_indices=indices)

    def _expected_episode_count(self, manifest: DatasetManifest, *, info: LeRobotV21Info) -> int:
        return info.total_episodes

    def _source_episode_index(self, ref: EpisodeRef, *, info: LeRobotV21Info) -> int:
        return int(ref.source_ref.episode_key)

    def iter_dataset_tasks(
        self,
        manifest: DatasetManifest,
        *,
        dataset_operator_results: Mapping[str, object] | None = None,
    ) -> Iterator[EpisodeRefTask]:
        """Stream deterministic Reader tasks for one completed manifest."""

        results = dict(dataset_operator_results or {})
        for task in iter_packed_episode_refs(
            self.iter_episode_refs(manifest),
            config=self.packing_config,
        ):
            yield replace(task, dataset_operator_results=results)

    def freeze_task_plan(
        self,
        *,
        dataset_task_processor: Callable[
            [
                Iterable[DatasetTask],
                tuple[Stage[DatasetTask, DatasetTask], ...],
                Callable[[DatasetTask], DatasetTask | None],
            ],
            Iterable[DatasetTask | None],
        ]
        | None = None,
        skip_report_path: str | Path | None = None,
    ) -> LeRobotTaskPlanSource:
        """Create the page-independent frozen Task source for a Run."""

        return LeRobotTaskPlanSource(self, dataset_task_processor, skip_report_path)

    def enumerate_dataset(
        self,
        manifest: DatasetManifest,
        *,
        dataset_operator_results: Mapping[str, object] | None = None,
    ) -> DatasetTaskPlan:
        """S1b: enumerate and deterministically pack one source dataset."""

        dataset_format = self._format_for_manifest(manifest)
        info = dataset_format.load_effective_info()
        results = _source_metadata_results(dataset_format, info)
        results.update(dataset_operator_results or {})
        refs = self.enumerate_episode_refs(
            manifest, dataset_operator_results=dataset_operator_results
        )
        completed_manifest = replace(manifest, expected_episode_count=len(refs))
        tasks = tuple(
            replace(task, dataset_operator_results=results)
            for task in pack_episode_refs(refs, config=self.packing_config)
        )
        return DatasetTaskPlan(
            manifest=completed_manifest,
            tasks=tasks,
            dataset_operator_results=results,
        )

    def build_task_plans(self) -> tuple[DatasetTaskPlan, ...]:
        """Run S1a and S1b while preserving one plan per source dataset."""

        return tuple(self.enumerate_dataset(manifest) for manifest in self.discover_datasets())

    def build_dataset_report(
        self, manifest: DatasetManifest, results: Mapping[str, Any]
    ) -> DatasetStageReport | None:
        """Build a source warning report from frozen facts, including on recovery."""
        from recipe.govern.governance.dataset_reports import DatasetStageReport

        source = results.get("lerobot_source_metadata")
        if not isinstance(source, Mapping):
            return None
        payload = {
            "schema_version": "source-metadata-issues/v1",
            "source_dataset_uri": manifest.dataset_uri,
            "source_metadata_uri": manifest.episode_index_uri,
            "severity": "warning",
            **dict(source),
        }
        return DatasetStageReport(
            "source-metadata-issues.json",
            payload,
            {
                key: source[key]
                for key in ("missing_index_count", "gap_range_count", "accepted_episode_count")
            },
        )

    def read_episode_task(self, task: EpisodeRefTask) -> EpisodeTask:
        """S2: build unified Episodes carrying lazy fields and media references."""

        first_ref = task.episode_refs[0]
        dataset_format = self._format_for_source(first_ref)
        info = dataset_format.load_info()
        field_map, media_map = _resolve_semantic_map(info, self.semantic_map)
        requested_columns = tuple(field_map)
        fields_loader = dataset_format.episode_fields_loader or LocalEpisodeFieldsLoader(
            dataset_format.root
        )
        episodes = tuple(
            self._read_episode(
                ref,
                dataset_format=dataset_format,
                info=info,
                field_map=field_map,
                media_map=media_map,
                requested_columns=requested_columns,
                dataset_operator_results=task.dataset_operator_results,
                fields_loader=fields_loader,
            )
            for ref in task.episode_refs
        )
        loaded = EpisodeTask.from_episodes(episodes)
        if loaded.task_id != task.task_id:
            raise DataInvariantError("S2 changed task identity while loading episode payloads")
        return loaded

    def source_to_episode_fields(self, manifest: DatasetManifest) -> dict[str, str]:
        info = self._format_for_manifest(manifest).load_info()
        field_map, _ = _resolve_semantic_map(info, self.semantic_map)
        return field_map

    def _read_episode(
        self,
        ref: EpisodeRef,
        *,
        dataset_format: LeRobotV21Format,
        info: LeRobotV21Info,
        field_map: Mapping[str, str],
        media_map: Mapping[str, str],
        requested_columns: tuple[str, ...],
        dataset_operator_results: Mapping[str, object],
        fields_loader: EpisodeFieldsLoader,
    ) -> Episode:
        try:
            episode_index = int(ref.source_ref.episode_key)
        except ValueError as error:
            raise DataInvariantError(
                f"LeRobot episode_key must be an integer: {ref.source_ref.episode_key!r}"
            ) from error
        if not self.allow_sparse_episode_indices and episode_index != ref.source_ref.source_order:
            raise DataInvariantError("LeRobot episode_key and source_order must match")

        source_episode_index = self._source_episode_index(ref, info=info)
        expected_data_path = dataset_format.episode_data_path(source_episode_index, info=info)
        expected_relative_path = expected_data_path.relative_to(dataset_format.root).as_posix()
        if ref.source_ref.data_path != expected_relative_path:
            raise DataInvariantError(
                f"EpisodeRef data_path does not match LeRobot metadata for {ref.episode_uid}"
            )

        request = EpisodeFieldsRequest(
            data_key=expected_relative_path,
            columns=requested_columns,
            field_map=field_map,
            expected_frame_count=ref.frame_count,
            episode_uid=ref.episode_uid,
            source_version=ref.source_ref.data_version,
            source_size_bytes=ref.source_ref.data_size_bytes,
            source_sha256=ref.source_ref.data_sha256,
        )
        task_names = ref.task_names
        fields = EpisodeFields.lazy(loader=fields_loader, request=request)
        field_metadata = {
            target: deepcopy(info.features[source]) for source, target in field_map.items()
        }
        media_metadata = {source: deepcopy(info.features[source]) for source in media_map}
        media: dict[str, EpisodeMedia] = {}
        # Preserve info.json view priority even when semantic_map uses another order.
        for source in info.features:
            if source not in media_map:
                continue
            media[source] = self._resolve_media(
                ref,
                dataset_format=dataset_format,
                info=info,
                video_key=source,
                episode_index=source_episode_index,
            )

        episode = Episode(
            ref=ref,
            fields=fields,
            media=media,
            metadata={
                "dataset_operator_results": deepcopy(dict(dataset_operator_results)),
                "field_metadata": field_metadata,
                "format_name": LeRobotV21Format.FORMAT_NAME,
                "fps": info.fps,
                "frame_count": ref.frame_count,
                "media_metadata": media_metadata,
                "source_to_episode_fields": {**field_map, **media_map},
                "task_description": "；".join(task_names),
                "task_names": ref.task_names,
                "task_indices": ref.task_indices,
            },
        )
        _record_dataset_governance(episode, dataset_operator_results, self.dataset_stages)
        for validator in self.validators:
            validator.validate(episode)
        return episode

    def _resolve_media(
        self,
        ref: EpisodeRef,
        *,
        dataset_format: LeRobotV21Format,
        info: LeRobotV21Info,
        video_key: str,
        episode_index: int,
    ) -> EpisodeMedia:
        if ref.source_ref.dataset_uri in self._remote_by_dataset_uri:
            relative_path = dataset_format.episode_video_path(
                video_key,
                episode_index,
                info=info,
            ).relative_to(dataset_format.root)
            media_uri = join_uri(
                ref.source_ref.dataset_uri,
                relative_path.as_posix(),
            )
            _, store = self._runtime_stores().source_set.select_for_uri(media_uri)
            source = store.parse_location(media_uri, role=StorageRole.ARTIFACT)
            frozen = next(
                (item for item in ref.source_ref.media_refs if item[0] == relative_path.as_posix()),
                None,
            )
            return EpisodeMedia(
                source_ref=ArtifactRef(
                    location=source,
                    kind="media",
                    size_bytes=0 if frozen is None else frozen[2],
                    state=ArtifactState.PRESENT_UNVERIFIED,
                    version=None if frozen is None else frozen[1],
                    sha256=None if frozen is None else frozen[3],
                )
            )
        video_path = dataset_format.episode_video_path(video_key, episode_index, info=info)
        relative_key = video_path.relative_to(dataset_format.root).as_posix()
        frozen = next((item for item in ref.source_ref.media_refs if item[0] == relative_key), None)
        # Media identity is deliberately unmeasured: files are statted lazily on
        # first MediaAccessor access, where a missing file fails only its Episode.
        location = StorageLocation(
            uri=video_path.resolve().as_uri(),
            backend=StorageBackend.POSIX,
            scope=StorageScope.NODE_LOCAL,
            role=StorageRole.ARTIFACT,
        )
        return EpisodeMedia(
            source_ref=ArtifactRef(
                location=location,
                kind="media",
                size_bytes=0 if frozen is None else frozen[2],
                state=ArtifactState.PRESENT_UNVERIFIED,
                version=None if frozen is None else frozen[1],
                sha256=None if frozen is None else frozen[3],
            )
        )

    def _format_for_manifest(self, manifest: DatasetManifest) -> LeRobotV21Format:
        if manifest.format_name != LeRobotV21Format.FORMAT_NAME:
            raise ConfigurationError(
                f"LeRobotReader cannot enumerate manifest format {manifest.format_name!r}"
            )

        remote = self._remote_by_dataset_uri.get(manifest.dataset_uri)
        if remote is not None:
            expected_index_uri = join_uri(
                manifest.dataset_uri,
                LeRobotV21Format.EPISODES_PATH.as_posix(),
            )
            if manifest.episode_index_uri != expected_index_uri:
                raise DataInvariantError(
                    "DatasetManifest episode_index_uri does not match remote Dataset root"
                )
            loader = self._remote_metadata_loaders[manifest.dataset_uri]
            if self._driver_stores is None:
                for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS:
                    loader.materialize(relative.as_posix())
            return LeRobotV21Format(
                remote.cache_root,
                dataset_uri=manifest.dataset_uri,
                allow_sparse_episode_indices=self.allow_sparse_episode_indices,
            )

        root = _path_from_file_uri(manifest.dataset_uri)
        try:
            canonical_root = root.resolve(strict=True)
        except OSError as error:
            raise DataInvariantError(
                f"dataset root is unavailable during enumeration: {root}"
            ) from error

        canonical_uri = canonical_root.as_uri()
        if canonical_uri != manifest.dataset_uri:
            raise DataInvariantError(
                "DatasetManifest dataset_uri must be a canonical local file URI"
            )
        expected_index_uri = canonical_root.joinpath(*LeRobotV21Format.EPISODES_PATH.parts).as_uri()
        if manifest.episode_index_uri != expected_index_uri:
            raise DataInvariantError(
                "DatasetManifest episode_index_uri does not match the LeRobot dataset root"
            )
        if not LeRobotV21Format.is_dataset_root(canonical_root):
            raise DataInvariantError(
                f"dataset root no longer has the required LeRobot v2.1 structure: {canonical_root}"
            )
        return LeRobotV21Format(
            canonical_root, allow_sparse_episode_indices=self.allow_sparse_episode_indices
        )

    def _format_for_source(self, ref: EpisodeRef) -> LeRobotV21Format:
        source = ref.source_ref
        if source.format_name != LeRobotV21Format.FORMAT_NAME:
            raise ConfigurationError(
                f"LeRobotReader cannot load source format {source.format_name!r}"
            )
        remote = self._remote_by_dataset_uri.get(source.dataset_uri)
        if remote is not None:
            loader = self._remote_metadata_loaders[source.dataset_uri]
            if self._driver_stores is None:
                loader.materialize(LeRobotV21Format.INFO_PATH.as_posix())
            return LeRobotV21Format(
                remote.cache_root,
                allow_sparse_episode_indices=self.allow_sparse_episode_indices,
                episode_fields_loader=self._remote_fields_loaders[source.dataset_uri],
            )

        root = _path_from_file_uri(source.dataset_uri)
        try:
            canonical_root = root.resolve(strict=True)
        except OSError as error:
            raise DataInvariantError(f"dataset root is unavailable during S2: {root}") from error
        if canonical_root.as_uri() != source.dataset_uri:
            raise DataInvariantError("SourceRef dataset_uri must be a canonical local file URI")
        return LeRobotV21Format(
            canonical_root, allow_sparse_episode_indices=self.allow_sparse_episode_indices
        )

    def _required_metadata_bytes(self, manifests: Iterable[DatasetManifest]) -> int:
        total = 0
        for manifest in manifests:
            remote = self._remote_by_dataset_uri.get(manifest.dataset_uri)
            if remote is not None:
                total += remote.byte_count
                continue
            root = self._format_for_manifest(manifest).root
            total += sum(
                root.joinpath(*relative.parts).stat().st_size
                for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS
            )
        return total

    def _required_metadata_source_identity(
        self,
        manifests: Iterable[DatasetManifest],
    ) -> str:
        digest = hashlib.sha256()
        digest.update(_canonical_metadata_line({"task_resolution": "metadata-reverse-index/v1"}))
        if self._remote_snapshot is not None and self._remote_snapshot.schema_version != "2":
            digest.update(
                _canonical_metadata_line(
                    {"remote_snapshot_identity": self._remote_snapshot.source_identity}
                )
            )
        if self._local_skipped_datasets or self._local_skipped_input_roots:
            digest.update(
                _canonical_metadata_line(
                    {
                        "local_skipped_datasets": [
                            item.to_dict() for item in self._local_skipped_datasets
                        ],
                        "local_skipped_input_roots": list(self._local_skipped_input_roots),
                    }
                )
            )
        for manifest in sorted(manifests, key=lambda item: item.dataset_id):
            remote = self._remote_by_dataset_uri.get(manifest.dataset_uri)
            if remote is not None:
                payload = {
                    "dataset_id": manifest.dataset_id,
                    "source_identity": remote.source_identity,
                }
                digest.update(
                    (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode(
                        "utf-8"
                    )
                )
                continue
            root = self._format_for_manifest(manifest).root
            for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS:
                path = root.joinpath(*relative.parts)
                with path.open("rb") as stream:
                    info = os.fstat(stream.fileno())
                payload = {
                    "dataset_id": manifest.dataset_id,
                    "path": relative.as_posix(),
                    "version": (
                        f"{info.st_dev:x}:{info.st_ino:x}:{info.st_size:x}:{info.st_mtime_ns:x}"
                    ),
                }
                digest.update(
                    (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode(
                        "utf-8"
                    )
                )
        return digest.hexdigest()

    def _remote_input_uris(self) -> tuple[str, ...]:
        remote: list[str] = []
        for path in self.paths:
            if not isinstance(path, str):
                continue
            scheme = urlsplit(path).scheme
            if scheme in {"", "file"}:
                continue
            remote.append(path)
        return tuple(remote)

    def _remote_runtime_configuration(
        self,
    ) -> tuple[StoreSet, OutputRouter, FrozenDeploymentView]:
        if (
            self._driver_stores is None
            or self._driver_router is None
            or self._frozen_deployment is None
        ):
            raise ConfigurationError("remote LeRobot Reader has no Runtime storage binding")
        return (
            self._driver_stores,
            self._driver_router,
            self._frozen_deployment,
        )

    def _install_remote_snapshot(
        self,
        snapshot: RemoteLeRobotMetadataSnapshot,
        *,
        deployment: FrozenDeploymentView,
    ) -> None:
        if self._driver_stores is not None and dict(snapshot.source_bindings) != (
            self._driver_stores.source_bindings(snapshot.input_roots)
        ):
            raise DataInvariantError("remote metadata source binding changed; start a new Run")
        if self._driver_router is not None:
            for dataset in snapshot.datasets:
                target = self._driver_router.resolve_cache(dataset.dataset_uri)
                if target is None or dataset.cache_root != target.root:
                    raise DataInvariantError(
                        "remote metadata snapshot uses a different Dataset mirror layout; "
                        "start a new Run with the current cache layout"
                    )
        self._remote_snapshot = snapshot
        self._remote_by_dataset_uri = {
            dataset.dataset_uri: dataset for dataset in snapshot.datasets
        }
        self._remote_metadata_loaders = {
            dataset.dataset_uri: RemoteDatasetMetadataLoader(
                deployment=deployment,
                dataset=dataset,
                storage_registry=self._storage_registry,
            )
            for dataset in snapshot.datasets
        }
        self._remote_fields_loaders = {
            dataset.dataset_uri: RemoteEpisodeFieldsLoader(
                deployment=deployment,
                dataset_uri=dataset.dataset_uri,
                cache_root=dataset.cache_root,
                storage_registry=self._storage_registry,
            )
            for dataset in snapshot.datasets
        }
        if self._driver_stores is not None:
            for loader in self._remote_fields_loaders.values():
                loader.bind_runtime_storage(self._driver_stores)

    def _runtime_stores(self) -> StoreSet:
        stores = self._driver_stores
        if stores is None:
            if self._frozen_deployment is None:
                raise ConfigurationError("remote LeRobot Reader has no frozen Deployment")
            if self._storage_registry is None:
                raise ConfigurationError("remote Reader Worker requires the Run storage registry")
            from recipe.deployment import build_worker_stores

            stores = build_worker_stores(
                self._frozen_deployment, storage_registry=self._storage_registry
            )
            if stores is None:
                raise ConfigurationError("remote LeRobot Reader requires Worker stores")
            self._driver_stores = stores
        return stores

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state["_driver_stores"] = None
        state["_driver_router"] = None
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._driver_stores = None
        self._driver_router = None


class _DiscoverDatasetsStage(Stage[PipelineStart, DatasetTask]):
    def __init__(self, reader: LeRobotReader) -> None:
        super().__init__(name="lerobot_v21.discover", role=StageRole.SOURCE)
        self._reader = reader

    def process(self, task: PipelineStart) -> tuple[DatasetTask, ...]:
        return tuple(
            DatasetTask(
                manifest,
                source_to_episode_fields=self._reader.source_to_episode_fields(manifest),
            )
            for manifest in self._reader.discover_datasets()
        )


class _DatasetPlanStage(Stage[DatasetTask, DatasetTaskPlan]):
    def __init__(self, reader: LeRobotReader) -> None:
        super().__init__(name=LeRobotReader.DATASET_PLAN_STAGE_NAME, role=StageRole.PROCESSOR)
        self._reader = reader

    def process(self, task: DatasetTask) -> DatasetTaskPlan:
        return self._reader.enumerate_dataset(
            task.manifest,
            dataset_operator_results=task.operator_results,
        )


class _ExpandDatasetPlanStage(Stage[DatasetTaskPlan, EpisodeRefTask]):
    def __init__(self) -> None:
        super().__init__(name="lerobot_v21.expand_dataset_plan", role=StageRole.PROCESSOR)

    def process(self, task: DatasetTaskPlan) -> tuple[EpisodeRefTask, ...]:
        return task.tasks


class _ReadEpisodesStage(Stage[EpisodeRefTask, EpisodeTask]):
    def __init__(self, reader: LeRobotReader) -> None:
        super().__init__(name=LeRobotReader.RESUME_STAGE_NAME, role=StageRole.PROCESSOR)
        self._reader = reader

    def process(self, task: EpisodeRefTask) -> EpisodeTask:
        return self._reader.read_episode_task(task)


def _resolve_semantic_map(
    info: LeRobotV21Info,
    configured: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    available = info.features
    effective = dict(configured) if configured else {name: name for name in available}
    missing = sorted(set(effective) - set(available))
    if missing:
        raise DataInvariantError(
            f"semantic_map references fields absent from LeRobot metadata: {', '.join(missing)}"
        )

    field_map: dict[str, str] = {}
    media_map: dict[str, str] = {}
    for source, target in effective.items():
        feature = available[source]
        if not isinstance(feature, Mapping):
            raise DataInvariantError(f"LeRobot feature {source!r} must be a metadata object")
        if feature.get("dtype") == "video":
            # Media keys remain source-native. Operators may interpret their meaning,
            # but the framework does not normalize camera/view names.
            media_map[source] = source
        else:
            field_map[source] = target
    return field_map, media_map


def _manifest_for_root(root: Path) -> DatasetManifest:
    dataset_uri = root.as_uri()
    episode_index_uri = root.joinpath(*LeRobotV21Format.EPISODES_PATH.parts).as_uri()
    return DatasetManifest(
        format_name=LeRobotV21Format.FORMAT_NAME,
        dataset_uri=dataset_uri,
        episode_index_uri=episode_index_uri,
    )


def _source_metadata_results(
    dataset_format: LeRobotV21Format, info: LeRobotV21Info
) -> dict[str, Any]:
    gaps = dataset_format.source_index_gaps
    if not gaps:
        return {}
    declared = dataset_format.load_info()
    return {
        "lerobot_source_metadata": {
            "missing_index_count": sum(end - start for start, end, _ in gaps),
            "gap_range_count": len(gaps),
            "gap_ranges": [
                {"start": start, "end_exclusive": end, "following_line": line}
                for start, end, line in gaps
            ],
            "declared_episode_count": declared.total_episodes,
            "accepted_episode_count": info.total_episodes,
            "declared_frame_count": declared.total_frames,
            "accepted_frame_count": info.total_frames,
        }
    }


def _resolve_input_path(configured_path: str | Path) -> Path:
    path = (
        configured_path
        if isinstance(configured_path, Path)
        else _path_from_local_input(configured_path)
    )
    try:
        return path.expanduser().resolve(strict=True)
    except OSError as error:
        raise ConfigurationError(f"LeRobotReader path does not exist: {path}") from error


def _record_dataset_governance(
    episode: Episode,
    results: Mapping[str, object],
    stages: tuple[Stage[DatasetTask, DatasetTask], ...] = (),
) -> None:
    stage_names = {stage.name.rsplit(".", 1)[-1]: stage.name for stage in stages}
    format_result = results.get("dataset_format_validation")
    if isinstance(format_result, Mapping):
        stage_name = stage_names.get("dataset_format_validation", "dataset_format_validation")
        episode.add_tag("dataset_format_valid", stage_name=stage_name)
        issues = format_result.get("issues", [])
        counts = format_result.get("counts", {})
        episode.record_attribute(
            "dataset_format_issue_count",
            len(issues) if isinstance(issues, list) else 0,
            stage_name=stage_name,
        )
        if isinstance(counts, Mapping):
            for source, target in (
                ("episodes", "dataset_episode_count"),
                ("tasks", "dataset_task_count"),
                ("video_keys", "dataset_video_stream_count"),
            ):
                value = counts.get(source)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    episode.record_attribute(target, value, stage_name=stage_name)

    semantics = results.get("dataset_semantic_parsing")
    semantic_status = results.get("dataset_semantic_parsing_status")
    if isinstance(semantic_status, Mapping) and semantic_status.get("success") is False:
        stage_name = stage_names.get("dataset_semantic_parsing", "dataset_semantic_parsing")
        error_type = semantic_status.get("error_type")
        error = semantic_status.get("error")
        if not isinstance(error_type, str) or not isinstance(error, str):
            raise ContractError("dataset semantic parsing failure must include an error")
        episode.record_skipped(stage_name, f"{error_type}: {error}")
    if isinstance(semantics, Mapping):
        stage_name = stage_names.get("dataset_semantic_parsing", "dataset_semantic_parsing")
        episode.add_tag("dataset_semantics_available", stage_name=stage_name)
        episode.record_attribute(
            "dataset_semantic_group_count",
            sum(bool(value) for value in semantics.values()),
            stage_name=stage_name,
        )

    statistics = results.get("action_trajectory_statistics")
    if isinstance(statistics, Mapping):
        stage_name = stage_names.get("action_trajectory_statistics", "action_trajectory_statistics")
        episode.add_tag("dataset_action_statistics_available", stage_name=stage_name)
        for source, target in (
            ("num_episodes_used", "dataset_action_statistics_episode_count"),
            ("num_frames_used", "dataset_action_statistics_frame_count"),
        ):
            value = statistics.get(source)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                episode.record_attribute(target, value, stage_name=stage_name)

    calibration = results.get("fk_calibrator")
    if isinstance(calibration, Mapping):
        stage_name = stage_names.get("fk_calibrator", "fk_calibrator")
        episode.add_tag("fk_calibration_available", stage_name=stage_name)
        if calibration.get("converged") is True:
            episode.add_tag("fk_calibration_converged", stage_name=stage_name)
        for source, target in (
            ("num_episodes_used", "fk_calibration_episode_count"),
            ("num_frames_used", "fk_calibration_frame_count"),
        ):
            value = calibration.get(source)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                episode.record_attribute(target, value, stage_name=stage_name)


def _path_from_local_input(value: str) -> Path:
    parsed = urlsplit(value)
    if not parsed.scheme:
        return Path(value)
    if parsed.scheme != "file":
        raise ConfigurationError(
            f"LeRobotReader currently supports only local paths, got scheme {parsed.scheme!r}"
        )
    if parsed.netloc not in ("", "localhost"):
        raise ConfigurationError("remote file URI authorities are not supported")
    if not parsed.path:
        raise ConfigurationError("local file URI must contain a path")
    if parsed.query or parsed.fragment:
        raise ConfigurationError("local file URI must not contain a query or fragment")
    return Path(unquote(parsed.path))


def _path_from_file_uri(uri: str) -> Path:
    parsed = urlsplit(uri)
    if parsed.scheme != "file":
        raise ConfigurationError(f"expected a local file URI, got {uri!r}")
    if parsed.netloc not in ("", "localhost"):
        raise ConfigurationError("remote file URI authorities are not supported")
    if not parsed.path:
        raise ConfigurationError("local file URI must contain a path")
    if parsed.query or parsed.fragment:
        raise ConfigurationError("local file URI must not contain a query or fragment")
    return Path(unquote(parsed.path))


def _discover_dataset_roots(
    input_root: Path,
    *,
    exclude: Callable[[str], bool] | None = None,
) -> tuple[set[Path], tuple[tuple[Path, tuple[str, ...]], ...]]:
    discovered: set[Path] = set()
    skipped: list[tuple[Path, tuple[str, ...]]] = []
    visited: set[Path] = set()
    pending = [input_root]

    while pending:
        candidate = pending.pop()
        if candidate != input_root and candidate.name.startswith("_orphans"):
            continue
        try:
            canonical = candidate.resolve(strict=True)
        except OSError as error:
            raise DataInvariantError(f"failed to resolve discovery path: {candidate}") from error
        if canonical in visited:
            continue
        if exclude is not None and exclude(canonical.as_uri()):
            continue
        visited.add(canonical)

        if LeRobotV21Format.is_dataset_root(canonical):
            discovered.add(canonical)
            continue

        missing = tuple(
            sorted(
                relative.as_posix()
                for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS
                if not canonical.joinpath(*relative.parts).is_file()
            )
        )
        candidate_marker = (canonical / "meta").exists() or any(
            child.is_dir()
            for payload in ("data", "videos")
            for child in (canonical / payload).glob("chunk-*")
        )
        if candidate_marker:
            skipped.append((canonical, missing))

        try:
            child_directories = sorted(
                (
                    child
                    for child in canonical.iterdir()
                    if child.is_dir()
                    and (not candidate_marker or child.name not in {"meta", "data", "videos"})
                ),
                key=lambda child: child.name,
                reverse=True,
            )
        except OSError as error:
            raise DataInvariantError(f"failed to list discovery path: {canonical}") from error
        pending.extend(child_directories)

    return discovered, tuple(skipped)
