"""Version-two Task-stream plan with physical segments outside logical identity."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Any, Protocol, cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.observability.status.input_data import InputDataSummary
from recipe.common.utils.filesystem import fsync_directory

_LOGGER = logging.getLogger(__name__)
_PLAN_PROGRESS_INTERVAL_SECONDS = 30.0

TASK_PLAN_SCHEMA_VERSION = "3"
_COLLECTION_NAME = "collection.v3.seal.json"


class TaskPlanInput(Protocol):
    @property
    def manifests(self) -> tuple[DatasetManifest, ...]: ...

    @property
    def source_identity(self) -> str | None: ...

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]: ...


@dataclass(frozen=True, slots=True)
class TaskSegment:
    dataset_id: str
    path: str
    task_count: int
    episode_count: int
    byte_count: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "path": self.path,
            "task_count": self.task_count,
            "episode_count": self.episode_count,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TaskSegment:
        return cls(
            dataset_id=_str(raw, "dataset_id"),
            path=_relative_path(raw, "path"),
            task_count=_int(raw, "task_count", minimum=1),
            episode_count=_int(raw, "episode_count", minimum=1),
            byte_count=_int(raw, "byte_count", minimum=1),
            sha256=_digest(raw, "sha256"),
        )


@dataclass(frozen=True, slots=True)
class DatasetTaskSeal:
    manifest: DatasetManifest
    segments: tuple[TaskSegment, ...]
    task_count: int
    episode_count: int
    record_digest: str
    dataset_operator_results: dict[str, Any]
    plan_fingerprint: str

    def to_dict(self) -> dict[str, object]:
        value = {
            "schema_version": TASK_PLAN_SCHEMA_VERSION,
            "manifest": self.manifest.to_dict(),
            "segments": [segment.to_dict() for segment in self.segments],
            "task_count": self.task_count,
            "episode_count": self.episode_count,
            "record_digest": self.record_digest,
            "plan_fingerprint": self.plan_fingerprint,
        }
        if self.dataset_operator_results:
            value["dataset_operator_results"] = self.dataset_operator_results
        return value

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetTaskSeal:
        _schema(raw)
        manifest = _manifest_from_dict(_mapping(raw, "manifest"))
        segments = tuple(TaskSegment.from_dict(item) for item in _mapping_list(raw, "segments"))
        task_count = _int(raw, "task_count", minimum=0)
        episode_count = _int(raw, "episode_count", minimum=0)
        record_digest = _digest(raw, "record_digest")
        dataset_operator_results = _json_mapping(
            raw.get("dataset_operator_results", {}), "dataset_operator_results"
        )
        fingerprint = _digest(raw, "plan_fingerprint")
        if any(segment.dataset_id != manifest.dataset_id for segment in segments):
            raise DataInvariantError("Task plan segment Dataset identity differs")
        if task_count != sum(segment.task_count for segment in segments):
            raise DataInvariantError("Task plan Task count differs from segments")
        if episode_count != sum(segment.episode_count for segment in segments):
            raise DataInvariantError("Task plan Episode count differs from segments")
        if episode_count != manifest.expected_episode_count:
            raise DataInvariantError("Task plan Episode count differs from manifest")
        if fingerprint != _dataset_fingerprint(
            manifest, record_digest, task_count, dataset_operator_results
        ):
            raise DataInvariantError("Task plan Dataset fingerprint differs")
        if any(
            segment.path != f"segments/{manifest.dataset_id}/{index:08d}.jsonl"
            for index, segment in enumerate(segments)
        ):
            raise DataInvariantError("Task plan segment paths are not canonical")
        return cls(
            manifest,
            segments,
            task_count,
            episode_count,
            record_digest,
            dataset_operator_results,
            fingerprint,
        )


@dataclass(frozen=True, slots=True)
class CollectionTaskSeal:
    datasets: tuple[DatasetTaskSeal, ...]
    source_identity: str | None
    task_count: int
    episode_count: int
    plan_fingerprint: str
    input_data_summary: InputDataSummary | None = None

    def to_dict(self) -> dict[str, object]:
        value: dict[str, object] = {
            "schema_version": TASK_PLAN_SCHEMA_VERSION,
            "datasets": [
                {
                    "dataset_id": item.manifest.dataset_id,
                    "path": f"datasets/{item.manifest.dataset_id}.v3.seal.json",
                    "sha256": _hash(_line(item.to_dict())),
                    "plan_fingerprint": item.plan_fingerprint,
                }
                for item in self.datasets
            ],
            "source_identity": self.source_identity,
            "task_count": self.task_count,
            "episode_count": self.episode_count,
            "plan_fingerprint": self.plan_fingerprint,
        }
        if self.input_data_summary is not None:
            value["input_data"] = self.input_data_summary.to_dict()
        return value


class TaskPlanSource:
    """Replay validated Task records without depending on segment boundaries."""

    def __init__(
        self,
        collection: CollectionTaskSeal,
        payloads: Mapping[str, bytes] | None,
        root: Path | None,
    ) -> None:
        self.collection = collection
        self._payloads = payloads
        self._root = root
        self._full_plan_fingerprint = collection.plan_fingerprint
        self._validated = False
        self._validated_segments: dict[str, tuple[int, int, int, int]] = {}
        self._validated_payloads: dict[str, int] = {}
        self._dataset_ordinals = {
            item.manifest.dataset_id: ordinal for ordinal, item in enumerate(collection.datasets)
        }

    @property
    def persisted_root(self) -> Path | None:
        """Original sealed plan location; memory-only sources have no durable path."""
        return self._root

    @property
    def full_plan_fingerprint(self) -> str:
        """Identity of the original collection, retained by nested Dataset views."""
        return self._full_plan_fingerprint

    @property
    def manifests(self) -> tuple[DatasetManifest, ...]:
        return tuple(item.manifest for item in self.collection.datasets)

    @property
    def dataset_ordinals(self) -> Mapping[str, int]:
        """Stable original Dataset positions, independent of a selected view."""
        return dict(self._dataset_ordinals)

    def select_dataset(self, dataset_id: str) -> TaskPlanSource:
        """View one frozen Dataset without copying records or depending on other Datasets."""
        return self.select_datasets((dataset_id,))

    def select_datasets(self, dataset_ids: Iterable[str]) -> TaskPlanSource:
        """Select frozen Datasets, retaining original ordinals and shared plan segments."""
        if isinstance(dataset_ids, (str, bytes)):
            raise TypeError("dataset_ids must be an iterable of Dataset identifiers")
        requested = tuple(dataset_ids)
        if any(not isinstance(value, str) or not value for value in requested):
            raise ValueError("dataset_ids must contain non-empty strings")
        wanted = set(requested)
        if len(wanted) != len(requested):
            raise ValueError("dataset_ids must not contain duplicates")
        available = {seal.manifest.dataset_id for seal in self.collection.datasets}
        missing = wanted - available
        if missing:
            raise DataInvariantError(f"Task plan has no Dataset {sorted(missing)!r}")
        selected = tuple(
            seal for seal in self.collection.datasets if seal.manifest.dataset_id in wanted
        )
        source_identity = (
            selected[0].plan_fingerprint
            if len(selected) == 1
            else _collection_fingerprint(selected, None)
        )
        collection = CollectionTaskSeal(
            datasets=selected,
            source_identity=source_identity,
            task_count=sum(seal.task_count for seal in selected),
            episode_count=sum(seal.episode_count for seal in selected),
            plan_fingerprint=_collection_fingerprint(selected, source_identity),
        )
        result = TaskPlanSource(collection, self._payloads, self._root)
        result._full_plan_fingerprint = self._full_plan_fingerprint
        result._dataset_ordinals = self._dataset_ordinals
        result._validated = self._validated
        result._validated_segments = self._validated_segments
        result._validated_payloads = self._validated_payloads
        return result

    @property
    def source_identity(self) -> str | None:
        return self.collection.source_identity

    @property
    def input_data_summary(self) -> InputDataSummary | None:
        return self.collection.input_data_summary

    def dataset_operator_results(self, manifest: DatasetManifest) -> dict[str, Any]:
        seal = self._dataset_seal(manifest)
        return _json_mapping(seal.dataset_operator_results, "dataset_operator_results")

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
        if not self._validated:
            self.validate()
        yield from self._iter_dataset_tasks(manifest, verify_full=False)

    def _iter_dataset_tasks(
        self, manifest: DatasetManifest, *, verify_full: bool
    ) -> Iterator[EpisodeRefTask]:
        seal = self._dataset_seal(manifest)
        record_digest = hashlib.sha256()
        task_count = 0
        episode_count = 0
        last_order = -1
        for segment in seal.segments:
            payload = self._load_segment(segment)
            segment_tasks = 0
            segment_episodes = 0
            for line in payload.splitlines(keepends=True):
                try:
                    task = replace(
                        _task_from_dict(_parse_mapping(line), manifest),
                        dataset_operator_results=seal.dataset_operator_results,
                    )
                except (TypeError, ValueError) as error:
                    raise DataInvariantError(
                        f"invalid Task plan record: {segment.path}: {error}"
                    ) from error
                if verify_full and _line(task_to_dict(task, manifest=manifest)) != line:
                    raise DataInvariantError(f"Task plan record is not canonical: {segment.path}")
                for ref in task.episode_refs:
                    if (ref.source_ref.format_name, ref.source_ref.dataset_uri) != (
                        manifest.format_name,
                        manifest.dataset_uri,
                    ):
                        raise DataInvariantError("Task plan record crosses Dataset boundary")
                    if ref.source_ref.source_order <= last_order:
                        raise DataInvariantError("Task plan source_order is not strictly ascending")
                    last_order = ref.source_ref.source_order
                if verify_full:
                    record_digest.update(line)
                segment_tasks += 1
                segment_episodes += len(task.episode_refs)
                yield task
            if (segment_tasks, segment_episodes) != (
                segment.task_count,
                segment.episode_count,
            ):
                raise DataInvariantError("Task plan segment counts differ")
            task_count += segment_tasks
            episode_count += segment_episodes
        if verify_full and (task_count, episode_count, record_digest.hexdigest()) != (
            seal.task_count,
            seal.episode_count,
            seal.record_digest,
        ):
            raise DataInvariantError("Task plan Dataset record digest or counts differ")

    def _dataset_seal(self, manifest: DatasetManifest) -> DatasetTaskSeal:
        datasets = self.collection.datasets
        low = 0
        high = len(datasets)
        while low < high:
            middle = (low + high) // 2
            if datasets[middle].manifest.dataset_id < manifest.dataset_id:
                low = middle + 1
            else:
                high = middle
        if low == len(datasets) or datasets[low].manifest != manifest:
            raise DataInvariantError("Task plan Dataset manifest differs")
        return datasets[low]

    def validate(self) -> None:
        if self._validated:
            return
        for manifest in self.manifests:
            for _ in self._iter_dataset_tasks(manifest, verify_full=True):
                pass
        self._validated = True

    def verify_integrity(self) -> None:
        """Verify unchanged sealed records without rebuilding every EpisodeRef.

        Preparation already checked record semantics. Recovery checks every
        segment and Dataset digest before reusing those immutable facts; Tasks
        that are actually loaded still pass the normal deserializer checks.
        """
        for seal in self.collection.datasets:
            digest = hashlib.sha256()
            task_count = episode_count = 0
            for segment in seal.segments:
                payload = self._load_segment(segment)
                digest.update(payload)
                records = payload.splitlines()
                if len(records) != segment.task_count:
                    raise DataInvariantError("Task plan segment counts differ")
                count = 0
                for line in records:
                    raw = _parse_mapping(line)
                    refs = raw.get("episode_refs")
                    if not isinstance(refs, list) or not refs:
                        raise DataInvariantError("Task plan episode_refs must be a nonempty list")
                    count += len(refs)
                if count != segment.episode_count:
                    raise DataInvariantError("Task plan segment counts differ")
                task_count += len(records)
                episode_count += count
            if (task_count, episode_count, digest.hexdigest()) != (
                seal.task_count,
                seal.episode_count,
                seal.record_digest,
            ):
                raise DataInvariantError("Task plan Dataset record digest or counts differ")
        self._validated = True

    def iter_task_locations(
        self, manifest: DatasetManifest
    ) -> Iterator[tuple[str, str, int, int, int]]:
        """Yield compact offsets into the existing validated plan, not Task copies."""
        if not self._validated:
            self.validate()
        for segment in self._dataset_seal(manifest).segments:
            offset = 0
            for line in self._load_segment(segment).splitlines(keepends=True):
                raw = _parse_mapping(line)
                refs = raw.get("episode_refs")
                if not isinstance(refs, list) or not refs:
                    raise DataInvariantError("Task plan episode_refs must be a nonempty list")
                yield _str(raw, "task_id"), segment.path, offset, len(line), len(refs)
                offset += len(line)

    def load_task_at(
        self, manifest: DatasetManifest, *, path: str, offset: int, length: int
    ) -> EpisodeRefTask:
        seal = self._dataset_seal(manifest)
        try:
            index = int(path.rsplit("/", 1)[-1].removesuffix(".jsonl"))
        except ValueError as error:
            raise DataInvariantError("Task plan location is invalid") from error
        if index < 0 or index >= len(seal.segments) or seal.segments[index].path != path:
            raise DataInvariantError("Task plan location is outside Dataset seal")
        segment = seal.segments[index]
        if offset < 0 or length <= 0 or offset + length > segment.byte_count:
            raise DataInvariantError("Task plan record location is out of bounds")
        if self._payloads is not None:
            line = self._load_segment(segment)[offset : offset + length]
        else:
            assert self._root is not None
            file = self._root / segment.path
            stat = file.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
            if self._validated_segments.get(segment.path) != identity:
                self._load_segment(segment)
            with file.open("rb") as stream:
                stream.seek(offset)
                line = stream.read(length)
            if len(line) != length:
                raise DataInvariantError("Task plan record location is truncated")
        return replace(
            _task_from_dict(_parse_mapping(line), manifest),
            dataset_operator_results=seal.dataset_operator_results,
        )

    def _load_segment(self, segment: TaskSegment) -> bytes:
        if self._payloads is not None:
            payload = self._payloads[segment.path]
            if len(payload) != segment.byte_count or (
                self._validated_payloads.get(segment.path) != id(payload)
                and _hash(payload) != segment.sha256
            ):
                raise DataInvariantError(f"Task plan segment checksum differs: {segment.path}")
            self._validated_payloads[segment.path] = id(payload)
        else:
            assert self._root is not None
            path = self._root / segment.path
            payload = path.read_bytes()
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
            if len(payload) != segment.byte_count or (
                self._validated_segments.get(segment.path) != identity
                and _hash(payload) != segment.sha256
            ):
                raise DataInvariantError(f"Task plan segment checksum differs: {segment.path}")
            self._validated_segments[segment.path] = identity
        return payload


@dataclass(frozen=True, slots=True)
class TaskPlanPreparation:
    source: TaskPlanSource
    mode: str
    actual_plan_bytes: int
    peak_in_memory_plan_bytes: int


class TaskPlanStore:
    """Write Task records with Dataset and Collection seals published last."""

    def __init__(self, root: str | Path, *, segment_max_bytes: int = 4 * 1024 * 1024) -> None:
        if not isinstance(segment_max_bytes, int) or segment_max_bytes <= 0:
            raise ValueError("segment_max_bytes must be positive")
        self.root = Path(root).expanduser().resolve(strict=False)
        self.segment_max_bytes = segment_max_bytes

    def prepare(
        self,
        source: TaskPlanInput,
        *,
        memory_budget_bytes: int,
        force_spill: bool = False,
        persist: bool = False,
    ) -> TaskPlanPreparation:
        if not isinstance(memory_budget_bytes, int) or memory_budget_bytes < 0:
            raise ValueError("memory_budget_bytes must be non-negative")
        self._reject_old_format()
        if (self.root / _COLLECTION_NAME).exists():
            raise DataInvariantError("Task plan v3 is already committed; open it for recovery")
        manifests = tuple(sorted(source.manifests, key=lambda item: item.dataset_id))
        if any(
            manifests[index - 1].dataset_id == manifests[index].dataset_id
            for index in range(1, len(manifests))
        ):
            raise DataInvariantError("Task plan has duplicate Dataset identities")
        payloads: dict[str, bytes] = {}
        seals: list[DatasetTaskSeal] = []
        actual_bytes = 0
        buffered_bytes = 0
        peak_bytes = 0
        spilling = force_spill

        def store_segment(segment: TaskSegment, payload: bytes) -> None:
            nonlocal buffered_bytes, peak_bytes, spilling
            if (
                memory_budget_bytes
                and not spilling
                and buffered_bytes + len(payload) > memory_budget_bytes
            ):
                spilling = True
                for path, prior in payloads.items():
                    if not persist:
                        _write(self.root / path, prior)
                payloads.clear()
                buffered_bytes = 0
            if spilling or persist:
                _write(self.root / segment.path, payload)
            if not spilling:
                payloads[segment.path] = payload
                buffered_bytes += len(payload)
                peak_bytes = max(peak_bytes, buffered_bytes)

        for manifest in manifests:
            started = last_log = monotonic()
            _LOGGER.info(
                "Task planning started dataset_uri=%s expected_episodes=%s",
                manifest.dataset_uri,
                manifest.expected_episode_count,
                extra={"event": "source.task_plan_started", "logical_stage_name": "task_plan"},
            )
            if manifest.expected_episode_count is None:
                raise DataInvariantError("Task plan requires completed Dataset manifests")
            record_digest = hashlib.sha256()
            segments: list[TaskSegment] = []
            part = bytearray()
            part_tasks = 0
            part_episodes = 0
            task_count = 0
            episode_count = 0
            last_order = -1
            load_results = getattr(source, "dataset_operator_results", None)
            dataset_operator_results = (
                _json_mapping(load_results(manifest), "dataset_operator_results")
                if callable(load_results)
                else None
            )
            observed_task_results: dict[str, Any] | None = None

            def flush() -> None:
                nonlocal part, part_tasks, part_episodes, actual_bytes
                if not part:
                    return
                payload = bytes(part)
                relative = f"segments/{manifest.dataset_id}/{len(segments):08d}.jsonl"  # noqa: B023
                segment = TaskSegment(
                    manifest.dataset_id,  # noqa: B023
                    relative,
                    part_tasks,
                    part_episodes,
                    len(payload),
                    _hash(payload),
                )
                store_segment(segment, payload)
                segments.append(segment)  # noqa: B023
                actual_bytes += len(payload)
                part = bytearray()
                part_tasks = 0
                part_episodes = 0

            for task in source.iter_dataset_tasks(manifest):
                if not isinstance(task, EpisodeRefTask):
                    raise DataInvariantError("Task plan input must contain EpisodeRefTask")
                task_results = _json_mapping(
                    task.dataset_operator_results, "dataset_operator_results"
                )
                if observed_task_results is None:
                    observed_task_results = task_results
                elif task_results != observed_task_results:
                    raise DataInvariantError(
                        "Task plan Dataset operator results differ between Tasks"
                    )
                for ref in task.episode_refs:
                    if (ref.source_ref.format_name, ref.source_ref.dataset_uri) != (
                        manifest.format_name,
                        manifest.dataset_uri,
                    ) or ref.source_ref.source_order <= last_order:
                        raise DataInvariantError("Task plan input crosses Dataset or source order")
                    last_order = ref.source_ref.source_order
                line = _line(task_to_dict(task, manifest=manifest))
                if part and len(part) + len(line) > self.segment_max_bytes:
                    flush()
                part.extend(line)
                part_tasks += 1
                part_episodes += len(task.episode_refs)
                task_count += 1
                episode_count += len(task.episode_refs)
                record_digest.update(line)
                now = monotonic()
                if now - last_log >= _PLAN_PROGRESS_INTERVAL_SECONDS:
                    _LOGGER.info(
                        "Task planning progress dataset_uri=%s tasks=%s episodes=%s "
                        "expected_episodes=%s elapsed_seconds=%.3f",
                        manifest.dataset_uri,
                        task_count,
                        episode_count,
                        manifest.expected_episode_count,
                        now - started,
                        extra={
                            "event": "source.task_plan_progress",
                            "logical_stage_name": "task_plan",
                        },
                    )
                    last_log = now
                peak_bytes = max(peak_bytes, buffered_bytes + len(part))
                if len(part) >= self.segment_max_bytes:
                    flush()
            flush()
            if episode_count != manifest.expected_episode_count:
                raise DataInvariantError("Task plan Episode count differs from manifest")
            if dataset_operator_results is None:
                dataset_operator_results = observed_task_results or {}
            elif observed_task_results not in (None, {}, dataset_operator_results):
                raise DataInvariantError(
                    "Task plan Dataset operator results differ from Task records"
                )
            _LOGGER.info(
                "Task planning completed dataset_uri=%s tasks=%s episodes=%s elapsed_seconds=%.3f",
                manifest.dataset_uri,
                task_count,
                episode_count,
                monotonic() - started,
                extra={"event": "source.task_plan_completed", "logical_stage_name": "task_plan"},
            )
            digest = record_digest.hexdigest()
            seals.append(
                DatasetTaskSeal(
                    manifest,
                    tuple(segments),
                    task_count,
                    episode_count,
                    digest,
                    dataset_operator_results,
                    _dataset_fingerprint(manifest, digest, task_count, dataset_operator_results),
                )
            )
        source_identity = source.source_identity
        if source_identity is not None and not _is_digest(source_identity):
            raise DataInvariantError("Task plan source identity must be SHA-256")
        ordered = tuple(seals)
        input_data_summary = getattr(source, "input_data_summary", None)
        if input_data_summary is not None and not isinstance(input_data_summary, InputDataSummary):
            raise DataInvariantError("Task plan input data summary is invalid")
        collection = CollectionTaskSeal(
            ordered,
            source_identity,
            sum(item.task_count for item in ordered),
            sum(item.episode_count for item in ordered),
            _collection_fingerprint(ordered, source_identity),
            input_data_summary,
        )
        result = TaskPlanSource(
            collection, None if spilling else payloads, self.root if spilling or persist else None
        )
        result.validate()
        if spilling or persist:
            for seal in ordered:
                _write(
                    self.root / f"datasets/{seal.manifest.dataset_id}.v3.seal.json",
                    _line(seal.to_dict()),
                )
            _write(self.root / _COLLECTION_NAME, _line(collection.to_dict()))
        return TaskPlanPreparation(
            result, "spill" if spilling else "memory", actual_bytes, peak_bytes
        )

    def open_source(self, *, validate_records: bool = True) -> TaskPlanSource:
        self._reject_old_format()
        collection_path = self.root / _COLLECTION_NAME
        if not collection_path.exists():
            raise DataInvariantError("Task plan v3 Collection seal is missing")
        raw = _parse_mapping(collection_path.read_bytes())
        _schema(raw)
        refs = _mapping_list(raw, "datasets")
        seals: list[DatasetTaskSeal] = []
        for ref in refs:
            path = _relative_path(ref, "path")
            if path != f"datasets/{_str(ref, 'dataset_id')}.v3.seal.json":
                raise DataInvariantError("Task plan Dataset seal path is not canonical")
            payload = (self.root / path).read_bytes()
            if _hash(payload) != _digest(ref, "sha256"):
                raise DataInvariantError(f"Task plan Dataset seal checksum differs: {path}")
            seal = DatasetTaskSeal.from_dict(_parse_mapping(payload))
            if seal.manifest.dataset_id != _str(ref, "dataset_id") or (
                seal.plan_fingerprint != _digest(ref, "plan_fingerprint")
            ):
                raise DataInvariantError("Task plan Dataset seal reference differs")
            seals.append(seal)
        ordered = tuple(sorted(seals, key=lambda item: item.manifest.dataset_id))
        if tuple(seals) != ordered:
            raise DataInvariantError("Task plan Collection Dataset order differs")
        source_identity = raw.get("source_identity")
        if source_identity is not None and (
            not isinstance(source_identity, str) or not _is_digest(source_identity)
        ):
            raise DataInvariantError("Task plan source identity is invalid")
        collection = CollectionTaskSeal(
            ordered,
            source_identity,
            _int(raw, "task_count", minimum=0),
            _int(raw, "episode_count", minimum=0),
            _digest(raw, "plan_fingerprint"),
            InputDataSummary.from_dict(_mapping(raw, "input_data"))
            if "input_data" in raw
            else None,
        )
        if collection.to_dict() != raw or collection.plan_fingerprint != _collection_fingerprint(
            ordered, source_identity
        ):
            raise DataInvariantError("Task plan Collection seal differs")
        result = TaskPlanSource(collection, None, self.root)
        if validate_records:
            result.validate()
        else:
            result.verify_integrity()
        return result

    def _reject_old_format(self) -> None:
        old_datasets = self.root / "datasets"
        if (
            (self.root / "collection-seal.json").exists()
            or (self.root / "collection.v2.seal.json").exists()
            or (self.root / "pages").exists()
            or any(
                not path.name.endswith(".v3.seal.json") for path in old_datasets.glob("*.seal.json")
            )
        ):
            raise DataInvariantError("old page PlanStore or v2 Task plan cannot be resumed as v3")


def _dataset_fingerprint(
    manifest: DatasetManifest,
    record_digest: str,
    task_count: int,
    dataset_operator_results: Mapping[str, object] | None = None,
) -> str:
    value: dict[str, object] = {
        "schema_version": TASK_PLAN_SCHEMA_VERSION,
        "manifest": manifest.to_dict(),
        "record_digest": record_digest,
        "task_count": task_count,
    }
    if dataset_operator_results:
        value["dataset_operator_results"] = dict(dataset_operator_results)
    return _hash(_line(value))


def _collection_fingerprint(
    datasets: tuple[DatasetTaskSeal, ...], source_identity: str | None
) -> str:
    return _hash(
        _line(
            {
                "schema_version": TASK_PLAN_SCHEMA_VERSION,
                "source_identity": source_identity,
                "datasets": [item.plan_fingerprint for item in datasets],
            }
        )
    )


def task_to_dict(
    task: EpisodeRefTask, *, manifest: DatasetManifest | None = None
) -> dict[str, object]:
    def source_dict(ref: EpisodeRef) -> dict[str, object]:
        source = ref.source_ref.to_plan_dict()
        if manifest is not None:
            if (source["format_name"], source["dataset_uri"]) != (
                manifest.format_name,
                manifest.dataset_uri,
            ):
                raise DataInvariantError("Task plan record crosses Dataset boundary")
            del source["format_name"]
            del source["dataset_uri"]
        return source

    return {
        "episode_refs": [
            {
                "episode_uid": ref.episode_uid,
                "frame_count": ref.frame_count,
                "source_ref": source_dict(ref),
                "task_names": list(ref.task_names),
                **(
                    {"task_indices": list(ref.task_indices)} if ref.task_indices is not None else {}
                ),
            }
            for ref in task.episode_refs
        ],
        "task_id": task.task_id,
    }


def _task_from_dict(raw: Mapping[str, object], manifest: DatasetManifest) -> EpisodeRefTask:
    values = raw.get("episode_refs")
    if not isinstance(values, list):
        raise DataInvariantError("Task plan episode_refs must be a list")
    refs: list[EpisodeRef] = []
    for value in values:
        if not isinstance(value, dict):
            raise DataInvariantError("Task plan episode_ref must be an object")
        source_raw = _mapping(value, "source_ref")
        if "format_name" in source_raw or "dataset_uri" in source_raw:
            raise DataInvariantError("Task plan record repeats Dataset descriptor fields")
        media_values = source_raw.get("media_refs", [])
        if not isinstance(media_values, list):
            raise DataInvariantError("Task plan source media_refs must be a list")
        media_refs: list[tuple[str, str, int, str | None]] = []
        for media_value in media_values:
            if not isinstance(media_value, dict):
                raise DataInvariantError("Task plan media_ref must be an object")
            media_refs.append(
                (
                    _str(media_value, "path"),
                    _str(media_value, "version"),
                    _int(media_value, "size_bytes", minimum=0),
                    _optional_str(media_value, "sha256"),
                )
            )
        source = SourceRef(
            format_name=manifest.format_name,
            dataset_uri=manifest.dataset_uri,
            episode_key=_str(source_raw, "episode_key"),
            source_order=_int(source_raw, "source_order", minimum=0),
            data_path=_optional_str(source_raw, "data_path"),
            data_version=_optional_str(source_raw, "data_version"),
            data_size_bytes=_optional_int(source_raw, "data_size_bytes"),
            data_sha256=_optional_str(source_raw, "data_sha256"),
            media_refs=tuple(media_refs),
        )
        task_names = value.get("task_names")
        if not isinstance(task_names, list) or any(
            not isinstance(name, str) for name in task_names
        ):
            raise DataInvariantError("Task plan task_names must be a list of strings")
        indices = value.get("task_indices")
        if indices is not None and (
            not isinstance(indices, list)
            or any(type(index) is not int or index < 0 for index in indices)
            or len(indices) != len(set(indices))
        ):
            raise DataInvariantError("Task plan task_indices must be unique non-negative integers")
        ref = EpisodeRef(
            episode_uid=_str(value, "episode_uid"),
            source_ref=source,
            frame_count=_optional_int(value, "frame_count"),
            task_names=tuple(cast(list[str], task_names)),
            task_indices=None if indices is None else tuple(cast(list[int], indices)),
        )
        expected_uid = EpisodeRef.from_source(
            source,
            frame_count=ref.frame_count,
            task_names=ref.task_names,
        ).episode_uid
        if ref.episode_uid != expected_uid:
            raise DataInvariantError("Task plan episode_uid differs from source identity")
        refs.append(ref)
    task = EpisodeRefTask.from_refs(refs)
    if task.task_id != _str(raw, "task_id"):
        raise DataInvariantError("Task plan task_id differs from Episode references")
    return task


def _manifest_from_dict(raw: Mapping[str, object]) -> DatasetManifest:
    manifest = DatasetManifest(
        format_name=_str(raw, "format_name"),
        dataset_uri=_str(raw, "dataset_uri"),
        episode_index_uri=_str(raw, "episode_index_uri"),
        schema_version=_str(raw, "schema_version"),
        expected_episode_count=_optional_int(raw, "expected_episode_count"),
        allow_sparse_episode_indices=cast(bool, raw.get("allow_sparse_episode_indices", False)),
    )
    if manifest.dataset_id != _str(raw, "dataset_id"):
        raise DataInvariantError("Task plan dataset_id differs from Dataset manifest")
    return manifest


def _line(value: object) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    ).encode("utf-8")


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_digest(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _parse_mapping(payload: bytes) -> Mapping[str, object]:
    try:
        raw = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DataInvariantError(f"invalid Task plan JSON: {error}") from error
    if not isinstance(raw, dict):
        raise DataInvariantError("Task plan JSON must be an object")
    return raw


def _schema(raw: Mapping[str, object]) -> None:
    if raw.get("schema_version") != TASK_PLAN_SCHEMA_VERSION:
        raise DataInvariantError("Task plan requires schema version 2")


def _mapping(raw: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise DataInvariantError(f"Task plan {key} must be an object")
    return value


def _mapping_list(raw: Mapping[str, object], key: str) -> tuple[Mapping[str, object], ...]:
    value = raw.get(key)
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise DataInvariantError(f"Task plan {key} must be a list of objects")
    return tuple(value)


def _json_mapping(value: object, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) or not key for key in value):
        raise DataInvariantError(f"Task plan {field_name} must be an object")
    try:
        return cast(
            dict[str, Any],
            json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)),
        )
    except (TypeError, ValueError) as error:
        raise DataInvariantError(
            f"Task plan {field_name} must contain JSON-compatible values"
        ) from error


def _str(raw: Mapping[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise DataInvariantError(f"Task plan {key} must be a non-empty string")
    return value


def _optional_str(raw: Mapping[str, object], key: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise DataInvariantError(f"Task plan {key} must be a non-empty string or null")
    return value


def _relative_path(raw: Mapping[str, object], key: str) -> str:
    value = _str(raw, key)
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise DataInvariantError(f"Task plan {key} must be a relative canonical path")
    return value


def _int(raw: Mapping[str, object], key: str, *, minimum: int) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise DataInvariantError(f"Task plan {key} must be >= {minimum}")
    return value


def _optional_int(raw: Mapping[str, object], key: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DataInvariantError(f"Task plan {key} must be non-negative or null")
    return value


def _digest(raw: Mapping[str, object], key: str) -> str:
    value = _str(raw, key)
    if not _is_digest(value):
        raise DataInvariantError(f"Task plan {key} must be SHA-256")
    return value


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fsync_directory(path.parent)
