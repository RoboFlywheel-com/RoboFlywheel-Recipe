"""Format-owned complete Dataset materialization and framework-owned publication."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import socket
import stat
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast
from urllib.parse import unquote, urlsplit

from recipe.common.core.contracts import canonical_bytes
from recipe.common.core.dataset_outputs import (
    DatasetOutputDescriptor,
    DatasetOutputFallback,
    DatasetOutputFallbackKind,
    DatasetOutputKind,
    DatasetOutputValue,
    DatasetSourcePassthrough,
    DatasetWriteMode,
    DerivedArtifactProducer,
    DerivedArtifactRecord,
    EpisodePublicationResult,
)
from recipe.common.core.errors import ContractError, DataInvariantError
from recipe.common.core.models import DatasetManifest, Episode, EpisodeRef
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ProducerIdentity,
    ResolvedOutputTarget,
    StorageNotFoundError,
    StorageRole,
    VerificationLevel,
)
from recipe.common.storage._io import compute_file_identity
from recipe.govern.stages.lerobot_format import LeRobotV21Format, LeRobotV21Info

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FrozenStageOutput:
    stage_name: str
    implementation: str
    implementation_digest: str
    descriptor: DatasetOutputDescriptor

    @classmethod
    def create(
        cls,
        *,
        stage_name: str,
        implementation: str,
        descriptor: DatasetOutputDescriptor,
    ) -> FrozenStageOutput:
        payload = f"{stage_name}\0{implementation}".encode()
        return cls(
            stage_name=stage_name,
            implementation=implementation,
            implementation_digest=hashlib.sha256(payload).hexdigest(),
            descriptor=descriptor,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "descriptor": self.descriptor.to_dict(),
            "implementation": self.implementation,
            "implementation_digest": self.implementation_digest,
            "stage_name": self.stage_name,
        }


@dataclass(frozen=True, slots=True)
class MaterializationEpisodePlan:
    episode_uid: str
    episode_index: int
    frame_count: int
    data_key: PurePosixPath
    video_keys: tuple[tuple[str, PurePosixPath], ...]
    source_episode_index: int | None = None
    source_data_key: PurePosixPath | None = None
    source_video_keys: tuple[tuple[str, PurePosixPath], ...] = ()
    global_index_start: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "data_key": self.data_key.as_posix(),
            "episode_index": self.episode_index,
            "episode_uid": self.episode_uid,
            "frame_count": self.frame_count,
            "global_index_start": self.global_index_start,
            "source_data_key": (
                None if self.source_data_key is None else self.source_data_key.as_posix()
            ),
            "source_episode_index": self.source_episode_index,
            "source_video_keys": {name: path.as_posix() for name, path in self.source_video_keys},
            "video_keys": {name: path.as_posix() for name, path in self.video_keys},
        }


@dataclass(frozen=True, slots=True)
class DatasetMaterializationPlan:
    format_name: str
    dataset_id: str
    dataset_uri: str
    source_snapshot: str
    target_info: Mapping[str, Any]
    episodes: tuple[MaterializationEpisodePlan, ...]
    outputs: tuple[FrozenStageOutput, ...]
    early_metadata: tuple[tuple[PurePosixPath, bytes], ...]
    discovery_metadata: tuple[tuple[PurePosixPath, bytes], ...]
    fingerprint: str

    @classmethod
    def create(
        cls,
        *,
        format_name: str,
        dataset_id: str,
        dataset_uri: str,
        source_snapshot: str,
        target_info: Mapping[str, Any],
        episodes: tuple[MaterializationEpisodePlan, ...],
        outputs: tuple[FrozenStageOutput, ...],
        early_metadata: tuple[tuple[PurePosixPath, bytes], ...],
        discovery_metadata: tuple[tuple[PurePosixPath, bytes], ...],
    ) -> DatasetMaterializationPlan:
        payload = {
            "dataset_id": dataset_id,
            "dataset_uri": dataset_uri,
            "episodes": [item.to_dict() for item in episodes],
            "format_name": format_name,
            "metadata": [
                [path.as_posix(), hashlib.sha256(data).hexdigest()]
                for path, data in (*early_metadata, *discovery_metadata)
            ],
            "outputs": [item.to_dict() for item in outputs],
            "source_snapshot": source_snapshot,
            "target_info": target_info,
        }
        fingerprint = hashlib.sha256(canonical_bytes(payload)).hexdigest()
        return cls(
            format_name,
            dataset_id,
            dataset_uri,
            source_snapshot,
            target_info,
            episodes,
            outputs,
            early_metadata,
            discovery_metadata,
            fingerprint,
        )


class DatasetMaterializationFormat(ABC):
    """Minimum target-format boundary; Store and execution concerns stay outside."""

    @abstractmethod
    def prepare(
        self,
        *,
        manifest: DatasetManifest,
        episode_refs: Iterable[EpisodeRef],
        outputs: tuple[FrozenStageOutput, ...],
    ) -> DatasetMaterializationPlan: ...

    @abstractmethod
    def materialize_episode(
        self,
        plan: DatasetMaterializationPlan,
        episode: MaterializationEpisodePlan,
        outputs: tuple[DatasetOutputValue, ...],
        destination: Path,
        *,
        required_paths: frozenset[PurePosixPath],
    ) -> tuple[Path, ...]: ...

    def verify_metadata(self, plan: DatasetMaterializationPlan, root: Path) -> None:
        """Validate discovery metadata without requiring Driver-local payload files."""

        del plan, root

    def worker_episode_plan(
        self, plan: DatasetMaterializationPlan, episode: Episode, *, source_info: object
    ) -> MaterializationEpisodePlan:
        """Recreate one Episode's frozen paths without broadcasting all Episode plans."""

        raise ContractError(f"{type(self).__name__} does not support Worker materialization")

    def worker_complete_episode_plan(
        self,
        episode_plan: MaterializationEpisodePlan,
        *,
        source_root: Path,
        source_info: object,
    ) -> MaterializationEpisodePlan:
        del source_root, source_info
        return episode_plan

    def worker_for_source_root(self, source_root: Path) -> DatasetMaterializationFormat:
        del source_root
        return self


class LeRobotV21MaterializationFormat(DatasetMaterializationFormat):
    """Complete, topology-preserving LeRobot v2.1 target implementation."""

    _STRUCTURAL_SOURCE_KEYS = frozenset(
        {"episode_index", "frame_index", "index", "task_index", "timestamp"}
    )

    def __init__(
        self,
        source_root: str | Path,
        *,
        source_passthrough: DatasetSourcePassthrough = DatasetSourcePassthrough.NONE,
    ) -> None:
        if not isinstance(source_passthrough, DatasetSourcePassthrough):
            raise TypeError("source_passthrough must be a DatasetSourcePassthrough")
        self.source_root = Path(source_root).resolve()
        self.source = LeRobotV21Format(self.source_root)
        self.source_passthrough = source_passthrough

    def worker_episode_plan(
        self, plan: DatasetMaterializationPlan, episode: Episode, *, source_info: object
    ) -> MaterializationEpisodePlan:
        if not isinstance(source_info, LeRobotV21Info):
            raise DataInvariantError("Worker LeRobot source info is missing")
        index = episode.source_ref.source_order
        if self.source.allow_sparse_episode_indices:
            index = int(episode.source_ref.episode_key)
            source_index = index
        else:
            source_index = index % source_info.total_episodes
        paths = LeRobotV21Format(Path("."))
        source_data = PurePosixPath(paths.episode_data_path(source_index, info=source_info))
        if episode.source_ref.data_path != source_data.as_posix():
            raise DataInvariantError("Worker LeRobot source data path conflicts with frozen format")
        features = plan.target_info.get("features")
        if not isinstance(features, dict):
            raise DataInvariantError("frozen Dataset features are invalid")
        video_keys = tuple(
            sorted(
                key
                for key, schema in features.items()
                if isinstance(schema, dict) and schema.get("dtype") == "video"
            )
        )
        frame_count = episode.ref.frame_count
        if frame_count is None:
            raise DataInvariantError("Dataset Sink requires a frozen frame_count")
        return MaterializationEpisodePlan(
            episode_uid=episode.episode_uid,
            episode_index=index,
            frame_count=frame_count,
            data_key=PurePosixPath(paths.episode_data_path(index, info=source_info)),
            video_keys=tuple(
                (key, PurePosixPath(paths.episode_video_path(key, index, info=source_info)))
                for key in video_keys
            ),
            source_episode_index=source_index,
            source_data_key=source_data,
            source_video_keys=tuple(
                (key, PurePosixPath(paths.episode_video_path(key, source_index, info=source_info)))
                for key in video_keys
            ),
        )

    def worker_complete_episode_plan(
        self,
        episode_plan: MaterializationEpisodePlan,
        *,
        source_root: Path,
        source_info: object,
    ) -> MaterializationEpisodePlan:
        if not isinstance(source_info, LeRobotV21Info):
            raise DataInvariantError("Worker LeRobot source info is missing")
        source_index = episode_plan.source_episode_index
        source_data = episode_plan.source_data_key
        if source_index is None or source_data is None:
            raise DataInvariantError("Worker LeRobot source Episode plan is incomplete")
        if self.source.allow_sparse_episode_indices:
            # Preserve the source parquet's global frame indices, including gaps.
            return episode_plan
        import pyarrow.parquet as pq

        values = pq.read_table(source_root / source_data, columns=["index"])["index"].to_pylist()
        if not values or not isinstance(values[0], int):
            raise DataInvariantError("source Parquet has no global frame index")
        if source_info.total_frames is None and episode_plan.episode_index != source_index:
            raise DataInvariantError("synthetic source requires total_frames")
        return replace(
            episode_plan,
            global_index_start=values[0]
            + (episode_plan.episode_index // source_info.total_episodes)
            * (source_info.total_frames or 0),
        )

    def worker_for_source_root(self, source_root: Path) -> DatasetMaterializationFormat:
        return LeRobotV21MaterializationFormat(
            source_root, source_passthrough=self.source_passthrough
        )

    def prepare(
        self,
        *,
        manifest: DatasetManifest,
        episode_refs: Iterable[EpisodeRef],
        outputs: tuple[FrozenStageOutput, ...],
    ) -> DatasetMaterializationPlan:
        if manifest.format_name != LeRobotV21Format.FORMAT_NAME:
            raise ContractError("LeRobot materialization requires a LeRobot v2.1 source")
        self.source = LeRobotV21Format(
            self.source_root, allow_sparse_episode_indices=manifest.allow_sparse_episode_indices
        )
        source_info = self.source.load_effective_info()
        info_document = self.source.load_info_document()
        source_info_digest = hashlib.sha256(canonical_bytes(info_document)).hexdigest()
        source_features = dict(source_info.features)
        features = (
            dict(source_features)
            if self.source_passthrough is DatasetSourcePassthrough.ALL
            else {
                key: schema
                for key, schema in source_features.items()
                if key in self._STRUCTURAL_SOURCE_KEYS
            }
        )
        owners: dict[str, str] = {}
        resolved_outputs: list[FrozenStageOutput] = []
        rewrites_source_fields = False
        for output in outputs:
            descriptor = _resolve_lerobot_descriptor(output.descriptor, source_features)
            descriptor = _resolve_lerobot_fallback(descriptor, source_features)
            _validate_lerobot_descriptor(descriptor)
            previous = owners.setdefault(descriptor.key, output.stage_name)
            if previous != output.stage_name:
                raise ContractError(
                    f"duplicate final Dataset output key {descriptor.key!r}: "
                    f"{previous!r}, {output.stage_name!r}"
                )
            existing = source_features.get(descriptor.key)
            if descriptor.write_mode is DatasetWriteMode.ADD:
                if existing is not None:
                    raise ContractError(
                        f"Dataset output {descriptor.key!r} uses add but source feature exists"
                    )
            elif descriptor.write_mode is DatasetWriteMode.REPLACE:
                if existing is None:
                    raise ContractError(
                        f"Dataset output {descriptor.key!r} uses replace but "
                        "source feature is absent"
                    )
                if _normalized_schema(existing) != _normalized_schema(descriptor.schema):
                    raise ContractError(
                        f"Dataset output {descriptor.key!r} replacement schema is incompatible"
                    )
            else:
                if descriptor.key in self._STRUCTURAL_SOURCE_KEYS or (
                    isinstance(existing, Mapping) and existing.get("dtype") == "video"
                ):
                    raise ContractError(
                        f"Dataset output {descriptor.key!r} cannot upsert "
                        "a structural or media field"
                    )
                rewrites_source_fields |= existing is not None
            features[descriptor.key] = dict(descriptor.schema)
            resolved_outputs.append(replace(output, descriptor=descriptor))

        info_document["features"] = features
        refs = tuple(episode_refs)
        if len(refs) != manifest.expected_episode_count:
            raise DataInvariantError("materialization Episode coverage differs from manifest")
        if tuple(ref.source_ref.source_order for ref in refs) != tuple(range(len(refs))):
            raise ContractError(
                "topology-changing or non-contiguous Episode outputs are unsupported"
            )
        video_keys = tuple(
            sorted(
                key
                for key, schema in features.items()
                if isinstance(schema, Mapping) and schema.get("dtype") == "video"
            )
        )
        info_document["total_videos"] = len(refs) * len(video_keys)
        info_document["total_episodes"] = len(refs)
        info_document["total_frames"] = sum(ref.frame_count or 0 for ref in refs)
        info_document["total_chunks"] = (
            len(refs) + source_info.chunks_size - 1
        ) // source_info.chunks_size
        if manifest.allow_sparse_episode_indices:
            info_document["total_chunks"] = len(
                {int(ref.source_ref.episode_key) // source_info.chunks_size for ref in refs}
            )
        physical_data_keys = (
            {}
            if manifest.allow_sparse_episode_indices
            else {
                self.source.episode_data_path(index, info=source_info)
                .relative_to(self.source_root)
                .as_posix(): index
                for index in range(source_info.total_episodes)
            }
        )
        episode_plans: list[MaterializationEpisodePlan] = []
        global_index_start = 0
        for ref in refs:
            if ref.frame_count is None:
                raise DataInvariantError(
                    f"materialization requires frame_count for Episode {ref.episode_uid}"
                )
            index = ref.source_ref.source_order
            source_data_key = ref.source_ref.data_path
            source_index: int | None
            if manifest.allow_sparse_episode_indices:
                index = ref.source_ref.source_episode_index
                source_index = index
                expected_data_key = (
                    self.source.episode_data_path(source_index, info=source_info)
                    .relative_to(self.source_root)
                    .as_posix()
                )
                if source_data_key != expected_data_key:
                    source_index = None
            else:
                source_index = physical_data_keys.get(source_data_key or "")
            if source_index is None or source_data_key is None:
                raise DataInvariantError(
                    f"Episode {ref.episode_uid} has no frozen physical source data path"
                )
            data_key = self.source.episode_data_path(index, info=source_info).relative_to(
                self.source_root
            )
            paths = tuple(
                (
                    key,
                    self.source.episode_video_path(key, index, info=source_info).relative_to(
                        self.source_root
                    ),
                )
                for key in video_keys
            )
            episode_plans.append(
                MaterializationEpisodePlan(
                    ref.episode_uid,
                    index,
                    ref.frame_count,
                    PurePosixPath(data_key.as_posix()),
                    tuple((key, PurePosixPath(path.as_posix())) for key, path in paths),
                    source_episode_index=source_index,
                    source_data_key=PurePosixPath(source_data_key),
                    source_video_keys=tuple(
                        (
                            key,
                            PurePosixPath(
                                self.source.episode_video_path(key, source_index, info=source_info)
                                .relative_to(self.source_root)
                                .as_posix()
                            ),
                        )
                        for key in video_keys
                    ),
                    global_index_start=None
                    if manifest.allow_sparse_episode_indices
                    else global_index_start,
                )
            )
            global_index_start += ref.frame_count

        inventory = dict(_source_metadata_inventory(self.source_root))
        if (
            hashlib.sha256(
                canonical_bytes(json.loads(inventory[LeRobotV21Format.INFO_PATH]))
            ).hexdigest()
            != source_info_digest
        ):
            raise DataInvariantError("source info.json changed while freezing materialization")
        synthetic = any(item.source_episode_index != item.episode_index for item in episode_plans)
        episode_lines = inventory[LeRobotV21Format.EPISODES_PATH].splitlines()
        duplicates = sum(bool(line.strip()) for line in episode_lines) != source_info.total_episodes
        if synthetic or duplicates:
            source_episodes: dict[int, dict[str, Any]] = {}
            for line in episode_lines:
                if line.strip():
                    record = json.loads(line)
                    source_episodes.setdefault(record["episode_index"], record)
            rebuilt_episodes = []
            for item in episode_plans:
                assert item.source_episode_index is not None
                record = dict(source_episodes[item.source_episode_index])
                record["episode_index"] = item.episode_index
                record["length"] = item.frame_count
                rebuilt_episodes.append(canonical_bytes(record) + b"\n")
            episodes = b"".join(rebuilt_episodes)
            if synthetic:
                info_document["splits"] = {"train": f"0:{len(refs)}"}
        else:
            episodes = inventory[LeRobotV21Format.EPISODES_PATH]
        tasks = inventory[LeRobotV21Format.TASKS_PATH]
        generated = {
            LeRobotV21Format.INFO_PATH,
            LeRobotV21Format.EPISODES_PATH,
            LeRobotV21Format.TASKS_PATH,
        }
        # Synthetic indices invalidate source per-Episode statistics.
        if synthetic:
            generated.add(LeRobotV21Format.EPISODE_STATS_PATH)
        if rewrites_source_fields:
            # These describe the original feature schema or values.
            generated.update(
                {
                    LeRobotV21Format.SCHEMA_PATH,
                    LeRobotV21Format.EPISODE_STATS_PATH,
                    PurePosixPath("meta/stats.json"),
                }
            )
        early = tuple(
            (path, payload) for path, payload in sorted(inventory.items()) if path not in generated
        )
        discovery = (
            (LeRobotV21Format.EPISODES_PATH, episodes),
            (LeRobotV21Format.TASKS_PATH, tasks),
            (LeRobotV21Format.INFO_PATH, canonical_bytes(info_document) + b"\n"),
        )
        source_snapshot = _metadata_snapshot(inventory)
        return DatasetMaterializationPlan.create(
            format_name=LeRobotV21Format.FORMAT_NAME,
            dataset_id=manifest.dataset_id,
            dataset_uri=manifest.dataset_uri,
            source_snapshot=source_snapshot,
            target_info=info_document,
            episodes=tuple(episode_plans),
            outputs=tuple(resolved_outputs),
            early_metadata=early,
            discovery_metadata=discovery,
        )

    def materialize_episode(
        self,
        plan: DatasetMaterializationPlan,
        episode: MaterializationEpisodePlan,
        outputs: tuple[DatasetOutputValue, ...],
        destination: Path,
        *,
        required_paths: frozenset[PurePosixPath],
    ) -> tuple[Path, ...]:
        descriptor_by_key = {item.descriptor.key: item.descriptor for item in plan.outputs}
        output_by_key = {item.key: item for item in outputs}
        unexpected = sorted(set(output_by_key) - set(descriptor_by_key))
        if unexpected:
            raise DataInvariantError(
                f"Episode {episode.episode_uid} has undeclared Dataset output keys: {unexpected}"
            )
        missing = sorted(
            key
            for key, descriptor in descriptor_by_key.items()
            if descriptor.required and key not in output_by_key
        )
        if missing:
            raise DataInvariantError(
                f"Episode {episode.episode_uid} is missing required Dataset outputs: {missing}"
            )
        destination.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        if episode.data_key in required_paths:
            data_source = self.source_root.joinpath(
                *(episode.source_data_key or episode.data_key).parts
            )
            data_target = destination.joinpath(*episode.data_key.parts)
            data_target.parent.mkdir(parents=True, exist_ok=True)
            _materialize_parquet(
                data_source,
                data_target,
                frame_count=episode.frame_count,
                outputs=tuple(
                    item
                    for item in outputs
                    if descriptor_by_key[item.key].kind is DatasetOutputKind.NON_MEDIA
                ),
                descriptors=descriptor_by_key,
                target_features=cast(Mapping[str, object], plan.target_info["features"]),
                context=episode.episode_uid,
                episode_index=episode.episode_index,
                global_index_start=episode.global_index_start,
            )
            written.append(data_target)
        source_video_keys = dict(episode.source_video_keys)
        for video_key, relative in episode.video_keys:
            if relative not in required_paths:
                continue
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            runtime = output_by_key.get(video_key)
            if runtime is None:
                source = self.source_root.joinpath(
                    *source_video_keys.get(video_key, relative).parts
                )
                if not source.is_file():
                    raise DataInvariantError(
                        f"source video is missing for Episode {episode.episode_uid}, "
                        f"key {video_key!r}: {source}"
                    )
                shutil.copyfile(source, target)
            elif runtime.media_path is not None:
                source = Path(runtime.media_path)
                if not source.is_file():
                    raise DataInvariantError(
                        f"Stage media output is missing for Episode {episode.episode_uid}, "
                        f"key {video_key!r}: {source}"
                    )
                shutil.copyfile(source, target)
            elif runtime.artifact_ref is not None:
                location = runtime.artifact_ref.location
                if location.backend.value != "posix":
                    raise DataInvariantError(
                        "object-backed Stage media requires framework staging before format write"
                    )
                source = Path(unquote(urlsplit(location.uri).path))
                shutil.copyfile(source, target)
            else:
                raise DataInvariantError(
                    f"non-media runtime output supplied for video key {video_key!r}"
                )
            written.append(target)
        return tuple(written)

    def verify_metadata(self, plan: DatasetMaterializationPlan, root: Path) -> None:
        if not plan.discovery_metadata or plan.discovery_metadata[-1][0] != PurePosixPath(
            "meta/info.json"
        ):
            raise DataInvariantError("LeRobot discovery metadata must commit info.json last")
        target = LeRobotV21Format(
            root, allow_sparse_episode_indices=self.source.allow_sparse_episode_indices
        )
        info = target.load_info()
        refs = tuple(target.iter_episode_refs())
        if len(refs) != len(plan.episodes) or info.total_episodes != len(plan.episodes):
            raise DataInvariantError("target metadata Episode coverage differs from plan")
        if info.total_frames != sum(item.frame_count for item in plan.episodes):
            raise DataInvariantError("target metadata frame count differs from plan")
        for expected, observed in zip(plan.episodes, refs, strict=True):
            if (
                observed.source_ref.source_order != expected.episode_index
                or observed.frame_count != expected.frame_count
            ):
                raise DataInvariantError("target metadata Episode topology differs from plan")


@dataclass(frozen=True, slots=True)
class DatasetFallbackRecord:
    episode_uid: str
    output_key: str
    stage_name: str
    kind: Literal["constant", "source"]
    source_key: str | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.episode_uid, "episode_uid"),
            (self.output_key, "output_key"),
            (self.stage_name, "stage_name"),
        ):
            if not value.strip():
                raise ValueError(f"Dataset fallback {name} must not be empty")
        if self.kind not in {"constant", "source"}:
            raise ValueError("invalid Dataset fallback kind")
        if self.kind == "source":
            if self.source_key is None or not self.source_key.strip():
                raise ValueError("source Dataset fallback requires source_key")
        elif self.source_key is not None:
            raise ValueError("constant Dataset fallback must not declare source_key")

    def to_dict(self) -> dict[str, object]:
        return {
            "episode_uid": self.episode_uid,
            "kind": self.kind,
            "output_key": self.output_key,
            "source_key": self.source_key,
            "stage_name": self.stage_name,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetFallbackRecord:
        if set(raw) != {"episode_uid", "kind", "output_key", "source_key", "stage_name"}:
            raise ValueError("invalid DatasetFallbackRecord fields")
        kind = raw["kind"]
        source_key = raw["source_key"]
        if kind not in {"constant", "source"}:
            raise ValueError("invalid Dataset fallback kind")
        if source_key is not None and not isinstance(source_key, str):
            raise ValueError("Dataset fallback source_key must be a string or null")
        return cls(
            episode_uid=_required_string(raw, "episode_uid"),
            output_key=_required_string(raw, "output_key"),
            stage_name=_required_string(raw, "stage_name"),
            kind=cast(Literal["constant", "source"], kind),
            source_key=source_key,
        )


@dataclass(frozen=True, slots=True)
class DatasetPublicationSummary:
    dataset_id: str
    source_dataset_uri: str
    dataset_root_uri: str
    declared_episode_count: int
    successful_episode_count: int
    failed_episode_count: int
    required_artifact_count: int
    verified_artifact_count: int
    metadata_committed: bool
    dataset_status: Literal["complete", "partial", "failed"]
    processing_successful_episode_count: int = 0
    processing_failed_episode_count: int = 0
    coverage_status: Literal["full", "partial", "none"] = "full"
    fallback_episode_count: int = 0
    fallback_records: tuple[DatasetFallbackRecord, ...] = ()
    artifact_refs: tuple[ArtifactRef, ...] = ()
    failures: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_refs": [item.to_dict() for item in self.artifact_refs],
            "dataset_id": self.dataset_id,
            "dataset_root_uri": self.dataset_root_uri,
            "dataset_status": self.dataset_status,
            "coverage_status": self.coverage_status,
            "declared_episode_count": self.declared_episode_count,
            "failed_episode_count": self.failed_episode_count,
            "failures": [
                {"episode_uid": uid, "message": message} for uid, message in self.failures
            ],
            "metadata_committed": self.metadata_committed,
            "processing_failed_episode_count": self.processing_failed_episode_count,
            "processing_successful_episode_count": self.processing_successful_episode_count,
            "fallback_episode_count": self.fallback_episode_count,
            "fallback_records": [item.to_dict() for item in self.fallback_records],
            "required_artifact_count": self.required_artifact_count,
            "source_dataset_uri": self.source_dataset_uri,
            "successful_episode_count": self.successful_episode_count,
            "verified_artifact_count": self.verified_artifact_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetPublicationSummary:
        legacy = {
            "artifact_refs",
            "dataset_id",
            "dataset_root_uri",
            "dataset_status",
            "declared_episode_count",
            "failed_episode_count",
            "failures",
            "metadata_committed",
            "required_artifact_count",
            "source_dataset_uri",
            "successful_episode_count",
            "verified_artifact_count",
        }
        current = {
            *legacy,
            "coverage_status",
            "fallback_episode_count",
            "fallback_records",
            "processing_failed_episode_count",
            "processing_successful_episode_count",
        }
        if set(raw) not in (legacy, current):
            raise ValueError("invalid DatasetPublicationSummary fields")
        refs = raw["artifact_refs"]
        failures = raw["failures"]
        if not isinstance(refs, list) or any(not isinstance(item, Mapping) for item in refs):
            raise ValueError("Dataset publication artifact_refs must be mappings")
        if not isinstance(failures, list) or any(
            not isinstance(item, Mapping) for item in failures
        ):
            raise ValueError("Dataset publication failures must be mappings")
        status = raw["dataset_status"]
        if status not in {"complete", "partial", "failed"}:
            raise ValueError("invalid Dataset publication status")
        metadata_committed = raw["metadata_committed"]
        if not isinstance(metadata_committed, bool):
            raise ValueError("metadata_committed must be a boolean")
        processing_failed = (
            _non_negative(raw, "processing_failed_episode_count")
            if "processing_failed_episode_count" in raw
            else 0
        )
        processing_successful = (
            _non_negative(raw, "processing_successful_episode_count")
            if "processing_successful_episode_count" in raw
            else _non_negative(raw, "successful_episode_count")
        )
        coverage = raw.get("coverage_status", "full")
        if coverage not in {"full", "partial", "none"}:
            raise ValueError("invalid Dataset processing coverage status")
        fallback_records_raw = raw.get("fallback_records", [])
        if not isinstance(fallback_records_raw, list) or any(
            not isinstance(item, Mapping) for item in fallback_records_raw
        ):
            raise ValueError("Dataset fallback_records must be mappings")
        return cls(
            dataset_id=_required_string(raw, "dataset_id"),
            source_dataset_uri=_required_string(raw, "source_dataset_uri"),
            dataset_root_uri=_required_string(raw, "dataset_root_uri"),
            declared_episode_count=_non_negative(raw, "declared_episode_count"),
            successful_episode_count=_non_negative(raw, "successful_episode_count"),
            failed_episode_count=_non_negative(raw, "failed_episode_count"),
            required_artifact_count=_non_negative(raw, "required_artifact_count"),
            verified_artifact_count=_non_negative(raw, "verified_artifact_count"),
            metadata_committed=metadata_committed,
            dataset_status=cast(Literal["complete", "partial", "failed"], status),
            processing_successful_episode_count=processing_successful,
            processing_failed_episode_count=processing_failed,
            coverage_status=cast(Literal["full", "partial", "none"], coverage),
            fallback_episode_count=(
                _non_negative(raw, "fallback_episode_count")
                if "fallback_episode_count" in raw
                else 0
            ),
            fallback_records=tuple(
                DatasetFallbackRecord.from_dict(item) for item in fallback_records_raw
            ),
            artifact_refs=tuple(ArtifactRef.from_dict(item) for item in refs),
            failures=tuple(
                (_required_string(item, "episode_uid"), _required_string(item, "message"))
                for item in failures
            ),
        )


@dataclass(frozen=True, slots=True)
class DatasetPublicationResult:
    summary: DatasetPublicationSummary
    derived_artifacts: tuple[tuple[str, DerivedArtifactRecord], ...] = ()


class DatasetPublisher:
    """Verify Worker receipts and publish Dataset metadata on Driver."""

    def __init__(
        self,
        *,
        scratch_root: str | Path,
        run_id: str,
    ) -> None:
        self.scratch_root = Path(scratch_root).resolve()
        self.run_id = run_id

    def finalize_worker_result(
        self,
        *,
        format: DatasetMaterializationFormat,
        plan: DatasetMaterializationPlan,
        target: ResolvedOutputTarget,
        publication_for_episode: Callable[[str], EpisodePublicationResult],
        episode_outputs: Mapping[str, tuple[DatasetOutputValue, ...]],
        processing_failed_episode_uids: Collection[str] = frozenset(),
    ) -> DatasetPublicationResult:
        """Verify Worker payload receipts, then publish Dataset metadata on Driver."""

        root = self.scratch_root / "dataset-materialization" / self.run_id / plan.dataset_id
        root.mkdir(parents=True, exist_ok=True)
        spool = _load_spool(root / "result-spool.json", plan)
        records = cast(dict[str, object], spool["records"])
        payload_paths = {
            path.as_posix()
            for episode in plan.episodes
            for path in (episode.data_key, *(relative for _, relative in episode.video_keys))
        }
        if any(path in payload_paths for path in records):
            raise DataInvariantError(
                "unfinished Driver Dataset publication cannot migrate to Worker Sink in one run_id"
            )
        refs: dict[str, ArtifactRef] = {}
        failures: list[tuple[str, str]] = []
        for episode in plan.episodes:
            result = publication_for_episode(episode.episode_uid)
            expected = tuple(
                sorted(
                    (
                        episode.data_key.as_posix(),
                        *(path.as_posix() for _, path in episode.video_keys),
                    )
                )
            )
            if (
                result.run_id != self.run_id
                or result.dataset_id != plan.dataset_id
                or result.dataset_uri != plan.dataset_uri
                or result.episode_uid != episode.episode_uid
                or result.plan_fingerprint != plan.fingerprint
                or result.expected_paths != expected
            ):
                raise DataInvariantError(
                    f"Episode publication result conflicts with frozen plan: {episode.episode_uid}"
                )
            for relative, ref in result.artifact_refs:
                location = target.store.resolve(
                    _target_key(target, PurePosixPath(relative)).as_posix(),
                    role=StorageRole.ARTIFACT,
                )
                if (
                    ref.location != location
                    or ref.producer is None
                    or ref.producer.run_id != self.run_id
                ):
                    raise DataInvariantError(
                        "Episode publication ArtifactRef conflicts: "
                        f"{episode.episode_uid} {relative}"
                    )
                if not target.store.verify(ref, level=VerificationLevel.IDENTITY).valid:
                    raise DataInvariantError(
                        f"Episode publication ArtifactRef is no longer valid: {relative}"
                    )
                if relative in refs:
                    raise DataInvariantError(f"duplicate Dataset payload key: {relative}")
                refs[relative] = ref
            if result.status == "failed":
                failures.append((episode.episode_uid, result.error or "publication failed"))
        if not failures and set(refs) != payload_paths:
            raise DataInvariantError("Worker Dataset payload coverage differs from plan")
        metadata_committed = False
        if not failures:
            format.verify_metadata(plan, _stage_discovery_metadata(root, plan.discovery_metadata))
            for metadata_relative, payload in (*plan.early_metadata, *plan.discovery_metadata):
                refs[metadata_relative.as_posix()] = self._commit_metadata(
                    target=target,
                    relative=metadata_relative,
                    payload=payload,
                    root=root,
                    spool=spool,
                )
            metadata_committed = True
        verified = sum(
            target.store.verify(ref, level=VerificationLevel.IDENTITY).valid
            for ref in refs.values()
        )
        required = len(payload_paths) + len(plan.early_metadata) + len(plan.discovery_metadata)
        successful = len(plan.episodes) - len(failures)
        status: Literal["complete", "partial", "failed"] = (
            "complete"
            if metadata_committed and verified == required
            else "partial"
            if successful
            else "failed"
        )
        processing_failed = len(processing_failed_episode_uids)
        fallback_records = tuple(
            sorted(
                (
                    DatasetFallbackRecord(
                        episode_uid=uid,
                        output_key=output.key,
                        stage_name=output.stage_name,
                        kind=output.fallback.kind.value,
                        source_key=(
                            output.fallback.source_keys[0]
                            if output.fallback.kind is DatasetOutputFallbackKind.SOURCE
                            else None
                        ),
                    )
                    for uid, outputs in episode_outputs.items()
                    for output in outputs
                    if output.fallback is not None
                ),
                key=lambda item: (item.episode_uid, item.output_key),
            )
        )
        summary = DatasetPublicationSummary(
            dataset_id=plan.dataset_id,
            source_dataset_uri=plan.dataset_uri,
            dataset_root_uri=target.root_uri,
            declared_episode_count=len(plan.episodes),
            successful_episode_count=successful,
            failed_episode_count=len(failures),
            required_artifact_count=required,
            verified_artifact_count=verified,
            metadata_committed=metadata_committed,
            dataset_status=status,
            processing_successful_episode_count=len(plan.episodes) - processing_failed,
            processing_failed_episode_count=processing_failed,
            coverage_status=(
                "full"
                if processing_failed == 0
                else "none"
                if processing_failed == len(plan.episodes)
                else "partial"
            ),
            fallback_episode_count=len({item.episode_uid for item in fallback_records}),
            fallback_records=fallback_records,
            artifact_refs=tuple(refs[key] for key in sorted(refs)),
            failures=tuple(failures),
        )
        return DatasetPublicationResult(
            summary,
            self._derived_artifact_records(
                plan=plan,
                episode_outputs=episode_outputs,
                refs=refs,
                failed_episode_uids={uid for uid, _ in failures},
            ),
        )

    def _commit_metadata(
        self,
        *,
        target: ResolvedOutputTarget,
        relative: PurePosixPath,
        payload: bytes,
        root: Path,
        spool: dict[str, object],
    ) -> ArtifactRef:
        records = cast(dict[str, object], spool["records"])
        location = target.store.resolve(
            _target_key(target, relative).as_posix(), role=StorageRole.ARTIFACT
        )
        existing = records.get(relative.as_posix())
        if isinstance(existing, Mapping):
            ref = ArtifactRef.from_dict(cast(Mapping[str, object], existing["artifact_ref"]))
            if (
                ref.location != location
                or ref.producer is None
                or ref.producer.run_id != self.run_id
                or ref.identity is None
            ):
                raise DataInvariantError(
                    f"Dataset metadata spool identity conflicts: {relative.as_posix()}"
                )
            if target.store.verify(ref, level=VerificationLevel.IDENTITY).valid:
                return ref
        path = root.joinpath(*relative.parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        identity = compute_file_identity(path)
        producer = ProducerIdentity(
            run_id=self.run_id,
            stage_name="dataset_finalizer",
            task_id=relative.as_posix(),
        )
        try:
            observed = target.store.stat(location)
        except StorageNotFoundError:
            ref = target.store.commit_file(
                path, location, identity, kind="dataset_file", producer=producer
            )
        else:
            if observed.size_bytes == identity.size_bytes and observed.sha256 == identity.sha256:
                ref = ArtifactRef(
                    location=location,
                    kind="dataset_file",
                    size_bytes=identity.size_bytes,
                    state=ArtifactState.VERIFIED,
                    sha256=identity.sha256,
                    version=observed.version,
                    producer=producer,
                )
            else:
                ref = target.store.replace_file(
                    path, location, identity, kind="dataset_file", producer=producer
                )
        if not target.store.verify(ref, level=VerificationLevel.IDENTITY).valid:
            raise DataInvariantError(
                f"Dataset metadata identity verification failed: {relative.as_posix()}"
            )
        logger.info(
            "dataset metadata committed run_id=%s stage=dataset_finalizer uri=%s "
            "size_bytes=%d driver_host=%s driver_pid=%d",
            self.run_id,
            ref.location.uri,
            ref.size_bytes,
            socket.gethostname(),
            os.getpid(),
        )
        records[relative.as_posix()] = {"artifact_ref": ref.to_dict()}
        _write_spool(spool)
        return ref

    def _derived_artifact_records(
        self,
        *,
        plan: DatasetMaterializationPlan,
        episode_outputs: Mapping[str, tuple[DatasetOutputValue, ...]],
        refs: Mapping[str, ArtifactRef],
        failed_episode_uids: set[str],
    ) -> tuple[tuple[str, DerivedArtifactRecord], ...]:
        # Non-media values were validated when materialized. Loading their arrays
        # again cannot produce a media lineage record.
        if not any(output.descriptor.kind is DatasetOutputKind.MEDIA for output in plan.outputs):
            return ()
        frozen_by_key = {item.descriptor.key: item for item in plan.outputs}
        records: list[tuple[str, DerivedArtifactRecord]] = []
        for episode in plan.episodes:
            if episode.episode_uid in failed_episode_uids:
                continue
            media_paths = dict(episode.video_keys)
            for output in episode_outputs.get(episode.episode_uid, ()):
                frozen = frozen_by_key[output.key]
                if frozen.descriptor.kind is not DatasetOutputKind.MEDIA:
                    continue
                relative = media_paths[output.key]
                artifact_ref = refs.get(relative.as_posix())
                if artifact_ref is None:
                    raise DataInvariantError(
                        f"committed Stage media is missing from Dataset result: {output.key!r}"
                    )
                source_refs = (
                    ()
                    if output.artifact_ref is None
                    or output.artifact_ref.identity is None
                    or output.artifact_ref.location == artifact_ref.location
                    else (output.artifact_ref,)
                )
                records.append(
                    (
                        episode.episode_uid,
                        DerivedArtifactRecord(
                            dataset_identity=plan.dataset_id,
                            output_key=output.key,
                            producer_run_id=self.run_id,
                            producer=DerivedArtifactProducer(
                                stage_name=frozen.stage_name,
                                implementation_digest=frozen.implementation_digest,
                            ),
                            source_refs=source_refs,
                            artifact_ref=artifact_ref,
                        ),
                    )
                )
        return tuple(sorted(records, key=lambda item: (item[0], item[1].output_key)))


def _materialize_parquet(
    source: Path,
    target: Path,
    *,
    frame_count: int,
    outputs: tuple[DatasetOutputValue, ...],
    descriptors: Mapping[str, DatasetOutputDescriptor],
    target_features: Mapping[str, object],
    context: str,
    episode_index: int | None = None,
    global_index_start: int | None = None,
) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        raise RuntimeError("LeRobot materialization requires pyarrow") from error
    try:
        table = pq.read_table(source)
    except (OSError, pa.ArrowException) as error:
        raise DataInvariantError(
            f"failed to read source Parquet for {context}: {source}"
        ) from error
    if table.num_rows != frame_count:
        raise DataInvariantError(f"source Parquet frame count differs for {context}")
    for name, value in (
        ("episode_index", episode_index),
        ("index", global_index_start),
    ):
        if value is None:
            continue
        if name not in table.column_names:
            raise DataInvariantError(f"source Parquet is missing {name!r} for {context}")
        column = table.column(name)
        expected = (
            [value] * frame_count
            if name == "episode_index"
            else list(range(value, value + frame_count))
        )
        table = table.set_column(
            table.column_names.index(name),
            name,
            pa.array(expected, type=column.type),
        )
    for output in sorted(outputs, key=lambda item: item.key):
        descriptor = descriptors[output.key]
        if output.value is None:
            raise DataInvariantError(f"non-media output {output.key!r} has no value for {context}")
        values = output.value
        if not isinstance(values, list) or len(values) != frame_count:
            raise DataInvariantError(
                f"Dataset output {output.key!r} has wrong frame cardinality for {context}: "
                f"expected {frame_count}"
            )
        try:
            array = pa.array(values, type=_arrow_type(descriptor.schema))
        except (TypeError, ValueError, pa.ArrowException) as error:
            raise DataInvariantError(
                f"Dataset output {output.key!r} has wrong schema/type for {context}"
            ) from error
        if output.key in table.column_names:
            index = table.column_names.index(output.key)
            table = table.set_column(index, output.key, array)
        else:
            table = table.append_column(output.key, array)
    projected = [
        key
        for key, schema in target_features.items()
        if isinstance(schema, Mapping) and schema.get("dtype") != "video"
    ]
    missing = sorted(set(projected) - set(table.column_names))
    if missing:
        raise DataInvariantError(f"target Dataset fields are missing for {context}: {missing}")
    table = table.select(projected)
    pq.write_table(table, target, compression="zstd")


def _arrow_type(schema: Mapping[str, Any]) -> Any:
    import pyarrow as pa

    dtype = schema.get("dtype")
    primitives = {
        "bool": pa.bool_(),
        "float32": pa.float32(),
        "float64": pa.float64(),
        "int32": pa.int32(),
        "int64": pa.int64(),
        "string": pa.string(),
    }
    try:
        value = primitives[cast(str, dtype)]
    except KeyError as error:
        raise DataInvariantError(f"unsupported LeRobot output dtype: {dtype!r}") from error
    shape = schema.get("shape", [1])
    # LeRobot scalar topology columns have no component names. A named single
    # component is still a vector (e.g. one-dimensional action_transform).
    if shape in (None, []) or (shape == [1] and not schema.get("names")):
        return value
    if not isinstance(shape, list) or any(
        not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in shape
    ):
        raise DataInvariantError("LeRobot output shape must contain positive integers")
    for size in reversed(shape):
        value = pa.list_(value, size)
    return value


def _validate_lerobot_descriptor(descriptor: DatasetOutputDescriptor) -> None:
    if descriptor.key in {"episode_index", "frame_index", "index", "task_index"}:
        raise ContractError(
            f"Dataset output {descriptor.key!r} would change frozen Dataset topology"
        )
    if descriptor.kind is DatasetOutputKind.NON_MEDIA:
        _arrow_type(descriptor.schema)
        return
    shape = descriptor.schema.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in shape)
    ):
        raise ContractError(
            f"LeRobot video output {descriptor.key!r} requires a positive [H, W, C] shape"
        )
    if not isinstance(descriptor.schema.get("video_info"), Mapping):
        raise ContractError(f"LeRobot video output {descriptor.key!r} requires video_info metadata")


def _resolve_lerobot_descriptor(
    descriptor: DatasetOutputDescriptor,
    source_features: Mapping[str, object],
) -> DatasetOutputDescriptor:
    candidates = descriptor.schema.get("source_feature_candidates")
    if candidates is None:
        return descriptor
    if descriptor.kind is not DatasetOutputKind.MEDIA:
        raise ContractError("source_feature_candidates is valid only for media outputs")
    if descriptor.write_mode is not DatasetWriteMode.ADD:
        raise ContractError("source_feature_candidates requires write_mode='add'")
    if set(descriptor.schema) != {"dtype", "source_feature_candidates"}:
        raise ContractError(
            "source-derived media schema may contain only dtype and source_feature_candidates"
        )
    if (
        not isinstance(candidates, list)
        or not candidates
        or any(not isinstance(item, str) or not item for item in candidates)
        or len(candidates) != len(set(candidates))
    ):
        raise ContractError("source_feature_candidates must be unique non-empty strings")
    matched = [key for key in candidates if key in source_features]
    if len(matched) != 1:
        raise ContractError(
            f"Dataset output {descriptor.key!r} requires exactly one matching source feature; "
            f"matched {matched}"
        )
    source_schema = source_features[matched[0]]
    if not isinstance(source_schema, Mapping) or source_schema.get("dtype") != "video":
        raise ContractError(
            f"Dataset output {descriptor.key!r} source feature {matched[0]!r} is not video"
        )
    return replace(descriptor, schema=_normalize_lerobot_video_schema(source_schema))


def _normalize_lerobot_video_schema(schema: object) -> dict[str, object]:
    # Older exports carry video metadata under "info"; the published v2.1 schema
    # uses "video_info", so translate instead of leaking the legacy key.
    if not isinstance(schema, Mapping):
        return {}
    normalized = dict(schema)
    legacy_info = normalized.pop("info", None)
    if "video_info" not in normalized and isinstance(legacy_info, Mapping):
        normalized["video_info"] = dict(legacy_info)
    return normalized


def _resolve_lerobot_fallback(
    descriptor: DatasetOutputDescriptor,
    source_features: Mapping[str, object],
) -> DatasetOutputDescriptor:
    fallback = descriptor.fallback
    if fallback is None or fallback.kind is DatasetOutputFallbackKind.CONSTANT:
        return descriptor
    source_key = next((key for key in fallback.source_keys if key in source_features), None)
    if source_key is None:
        raise ContractError(
            f"Dataset output {descriptor.key!r} fallback has no matching source feature"
        )
    source_schema = _normalize_lerobot_video_schema(source_features[source_key])
    if _normalized_schema(source_schema) != _normalized_schema(descriptor.schema):
        raise ContractError(
            f"Dataset output {descriptor.key!r} fallback source {source_key!r} "
            "has an incompatible schema"
        )
    return replace(descriptor, fallback=DatasetOutputFallback.source(source_key))


def _normalized_schema(value: object) -> object:
    if isinstance(value, Mapping):
        value = dict(value)
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


_MAX_SOURCE_METADATA_BYTES = 256 * 1024 * 1024


def _source_metadata_inventory(root: Path) -> tuple[tuple[PurePosixPath, bytes], ...]:
    meta_root = root / "meta"
    if meta_root.is_symlink() or not meta_root.is_dir():
        raise DataInvariantError("source meta/ must be a regular directory")
    inventory: list[tuple[PurePosixPath, bytes]] = []
    total_bytes = 0
    pending = [meta_root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                relative = PurePosixPath(Path(entry.path).relative_to(root).as_posix())
                if "\\" in entry.name or entry.name in {".", ".."}:
                    raise DataInvariantError(f"source metadata has unsafe path: {relative}")
                mode = entry.stat(follow_symlinks=False).st_mode
                if relative.parts[:2] == ("meta", "roboflywheel"):
                    if not stat.S_ISDIR(mode):
                        raise DataInvariantError(
                            "source meta/roboflywheel must be a regular directory"
                        )
                    continue
                if stat.S_ISDIR(mode):
                    pending.append(Path(entry.path))
                    continue
                if not stat.S_ISREG(mode):
                    raise DataInvariantError(f"source metadata must be a regular file: {relative}")
                if entry.stat(follow_symlinks=False).st_size > _MAX_SOURCE_METADATA_BYTES:
                    raise DataInvariantError(f"source metadata exceeds size bound: {relative}")
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                with os.fdopen(os.open(entry.path, flags), "rb") as source:
                    before = os.fstat(source.fileno())
                    if not stat.S_ISREG(before.st_mode):
                        raise DataInvariantError(
                            f"source metadata must be a regular file: {relative}"
                        )
                    payload = source.read(_MAX_SOURCE_METADATA_BYTES - total_bytes + 1)
                    after = os.fstat(source.fileno())
                if (
                    len(payload) + total_bytes > _MAX_SOURCE_METADATA_BYTES
                    or before.st_size != len(payload)
                    or (before.st_size, before.st_mtime_ns, before.st_ino)
                    != (after.st_size, after.st_mtime_ns, after.st_ino)
                ):
                    raise DataInvariantError(f"source metadata changed while freezing: {relative}")
                inventory.append((relative, payload))
                total_bytes += len(payload)
    return tuple(sorted(inventory))


def _metadata_snapshot(inventory: Mapping[PurePosixPath, bytes]) -> str:
    digest = hashlib.sha256()
    for relative, payload in sorted(inventory.items()):
        digest.update(relative.as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(payload).digest())
        digest.update(b"\0")
    return digest.hexdigest()


def _target_key(target: ResolvedOutputTarget, relative: PurePosixPath) -> PurePosixPath:
    return relative if target.relative_key == PurePosixPath(".") else target.relative_key / relative


def _load_spool(path: Path, plan: DatasetMaterializationPlan) -> dict[str, object]:
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise DataInvariantError(f"Dataset result spool is corrupt: {path}") from error
        if not isinstance(raw, dict) or set(raw) != {
            "plan_fingerprint",
            "records",
            "schema_version",
        }:
            raise DataInvariantError("Dataset result spool is corrupt")
        if raw.get("schema_version") != "1":
            raise DataInvariantError("Dataset result spool schema version is unsupported")
        if raw.get("plan_fingerprint") != plan.fingerprint:
            raise DataInvariantError("Dataset result spool plan identity conflicts")
        records = raw.get("records")
        if not isinstance(records, dict):
            raise DataInvariantError("Dataset result spool records are corrupt")
        expected_paths = {
            relative.as_posix()
            for episode in plan.episodes
            for relative in (
                episode.data_key,
                *(path for _, path in episode.video_keys),
            )
        }
        expected_paths.update(
            relative.as_posix() for relative, _ in (*plan.early_metadata, *plan.discovery_metadata)
        )
        for key, record in records.items():
            if (
                not isinstance(key, str)
                or key not in expected_paths
                or not isinstance(record, Mapping)
                or set(record) != {"artifact_ref"}
                or not isinstance(record.get("artifact_ref"), Mapping)
            ):
                raise DataInvariantError("Dataset result spool records are corrupt")
            try:
                ref = ArtifactRef.from_dict(cast(Mapping[str, object], record["artifact_ref"]))
            except (TypeError, ValueError) as error:
                raise DataInvariantError("Dataset result spool ArtifactRef is corrupt") from error
            if ref.identity is None or ref.state is ArtifactState.PRESENT_UNVERIFIED:
                raise DataInvariantError("Dataset result spool ArtifactRef has weak identity")
        raw["_path"] = str(path)
        return raw
    return {
        "_path": str(path),
        "plan_fingerprint": plan.fingerprint,
        "records": {},
        "schema_version": "1",
    }


def _write_spool(spool: Mapping[str, object]) -> None:
    path = Path(cast(str, spool["_path"]))
    payload = {key: value for key, value in spool.items() if key != "_path"}
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(canonical_bytes(payload) + b"\n")
    os.replace(temporary, path)


def _stage_discovery_metadata(root: Path, metadata: Iterable[tuple[PurePosixPath, bytes]]) -> Path:
    for relative, payload in metadata:
        path = root.joinpath(*relative.parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return root


def _required_string(raw: Mapping[str, object], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _non_negative(raw: Mapping[str, object], name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


__all__ = [
    "DatasetFallbackRecord",
    "DatasetMaterializationFormat",
    "DatasetMaterializationPlan",
    "DatasetPublicationResult",
    "DatasetPublicationSummary",
    "DatasetPublisher",
    "FrozenStageOutput",
    "LeRobotV21MaterializationFormat",
    "MaterializationEpisodePlan",
]
