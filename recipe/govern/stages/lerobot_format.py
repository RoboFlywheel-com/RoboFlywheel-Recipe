"""Minimal LeRobot v2.1 layout operations.

This module intentionally handles format mechanics only. Reader, Writer, and
execution concerns remain in their own layers and may reuse this class.
"""

from __future__ import annotations

import json
import logging
from bisect import bisect_right
from collections import deque
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from recipe.common.core.errors import (
    ConfigurationError,
    DataInvariantError,
    EpisodeDataError,
    UnsupportedFormatVersionError,
)
from recipe.common.core.fields import EpisodeFieldsLoader, EpisodeFieldsRequest
from recipe.common.core.models import EpisodeRef, SourceRef
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StoragePreconditionFailedError,
    StorageRole,
    StorageScope,
    VerificationLevel,
)

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LeRobotV21Info:
    """The subset of ``meta/info.json`` required by current framework code."""

    codebase_version: str
    total_episodes: int
    total_frames: int | None
    chunks_size: int
    data_path: str
    video_path: str | None
    fps: float | None
    features: Mapping[str, Any]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.chunks_size, int)
            or isinstance(self.chunks_size, bool)
            or self.chunks_size <= 0
        ):
            raise ValueError("chunks_size must be a positive integer")


@dataclass(frozen=True, slots=True)
class LeRobotV21EpisodeData:
    """Projected non-media columns and physical row count for one episode."""

    columns: Mapping[str, list[Any]]
    frame_count: int


def read_episode_parquet_columns(
    path: Path,
    *,
    columns: tuple[str, ...],
    context: str,
    expected_frame_count: int | None = None,
) -> LeRobotV21EpisodeData:
    """Read projected Parquet columns, optionally checking the physical row count.

    ``context`` carries the episode_uid so deferred-load failures stay
    attributable to the episode that triggered them (ADR 0028).
    """

    if not path.is_file():
        raise EpisodeDataError(f"episode data file does not exist for {context}: {path}")
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "reading LeRobot episode Parquet requires the 'lerobot' extra "
            "(pip install 'roboflywheel-recipe[lerobot]')"
        ) from error

    try:
        if columns:
            table = parquet.read_table(path, columns=list(columns))
            projected = {name: table.column(name).to_pylist() for name in columns}
            frame_count = table.num_rows
        else:
            projected = {}
            frame_count = parquet.read_metadata(path).num_rows
    except MemoryError:
        raise
    except arrow.ArrowException as error:
        raise EpisodeDataError(
            f"failed to read episode Parquet columns {columns!r} for {context}: {path}"
        ) from error
    except OSError as error:
        raise DataInvariantError(
            f"failed to read episode Parquet columns {columns!r} for {context}: {path}"
        ) from error
    if expected_frame_count is not None and frame_count != expected_frame_count:
        raise EpisodeDataError(
            f"episode frame count mismatch for {context}: "
            f"index declares {expected_frame_count}, Parquet contains {frame_count}"
        )
    return LeRobotV21EpisodeData(columns=projected, frame_count=frame_count)


def read_episode_task_indices(path: Path, *, context: str) -> tuple[int, ...] | None:
    """Read only task_index; absence or an unknown/null index permits metadata fallback."""
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "reading LeRobot task_index requires the 'lerobot' extra"
        ) from error
    try:
        with parquet.ParquetFile(path) as source:
            if "task_index" not in source.schema_arrow.names:
                return None
            values = source.read(columns=["task_index"]).column("task_index").to_pylist()
    except (OSError, arrow.ArrowException) as error:
        raise DataInvariantError(f"failed to read task_index for {context}: {path}") from error
    if not values or any(type(value) is not int or value < 0 for value in values):
        return None
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True, slots=True)
class LocalEpisodeFieldsLoader:
    """Shared per-dataset loader that defers local Parquet reads to first access."""

    dataset_root: Path

    def _validate_source(self, request: EpisodeFieldsRequest, path: Path) -> None:
        if (
            request.source_version is None
            and request.source_size_bytes is None
            and request.source_sha256 is None
        ):
            return
        store = PosixArtifactStore(self.dataset_root, scope=StorageScope.NODE_LOCAL)
        location = store.parse_location(path.resolve().as_uri(), role=StorageRole.ARTIFACT)
        size = request.source_size_bytes
        if size is None:
            size = store.stat(location).size_bytes
        result = store.verify(
            ArtifactRef(
                location=location,
                kind="parquet",
                size_bytes=size,
                state=ArtifactState.PRESENT_UNVERIFIED,
                version=request.source_version,
                sha256=request.source_sha256,
            ),
            level=VerificationLevel.CONTENT
            if request.source_sha256 is not None
            else VerificationLevel.EXISTENCE,
        )
        if not result.valid:
            raise StoragePreconditionFailedError(
                f"Parquet source changed for episode_uid={request.episode_uid}: "
                f"{path}: {result.message}"
            )

    def load_task_indices(self, request: EpisodeFieldsRequest) -> tuple[int, ...] | None:
        path = self.dataset_root.joinpath(*PurePosixPath(request.data_key).parts)
        self._validate_source(request, path)
        indices = read_episode_task_indices(path, context=request.episode_uid)
        self._validate_source(request, path)
        return indices

    def load_fields(self, request: EpisodeFieldsRequest) -> Mapping[str, Any]:
        data_path = self.dataset_root.joinpath(*PurePosixPath(request.data_key).parts)
        self._validate_source(request, data_path)
        data = read_episode_parquet_columns(
            data_path,
            columns=request.columns,
            context=request.episode_uid,
            expected_frame_count=request.expected_frame_count,
        )
        self._validate_source(request, data_path)
        return {target: data.columns[source] for source, target in request.field_map.items()}


class LeRobotV21Format:
    """Recognize and navigate a local LeRobot v2.1 dataset.

    The first implementation is deliberately small: it reads JSON/JSONL
    metadata, enumerates episodes, validates basic invariants, and resolves
    payload paths. Parquet decoding, media decoding, object storage, and
    writing are added only when their Reader/Writer contracts are defined.
    """

    FORMAT_NAME = "lerobot_v21"
    CODEBASE_VERSION = "v2.1"
    INFO_PATH = PurePosixPath("meta/info.json")
    SCHEMA_PATH = PurePosixPath("meta/schema.json")
    EPISODES_PATH = PurePosixPath("meta/episodes.jsonl")
    TASKS_PATH = PurePosixPath("meta/tasks.jsonl")
    EPISODE_STATS_PATH = PurePosixPath("meta/episodes_stats.jsonl")
    REQUIRED_DISCOVERY_PATHS = (INFO_PATH, EPISODES_PATH, TASKS_PATH)

    def __init__(
        self,
        root: str | Path,
        *,
        episode_fields_loader: EpisodeFieldsLoader | None = None,
        dataset_uri: str | None = None,
        allow_sparse_episode_indices: bool = False,
    ) -> None:
        self.root = Path(root)
        self.allow_sparse_episode_indices = allow_sparse_episode_indices
        self._episode_fields_loader = episode_fields_loader
        self._dataset_uri = dataset_uri or self.root.resolve().as_uri()
        self._effective_info: LeRobotV21Info | None = None
        self._source_index_gaps: tuple[tuple[int, int, int], ...] = ()

    @property
    def source_index_gaps(self) -> tuple[tuple[int, int, int], ...]:
        """Missing [start, end) ranges and following JSONL line from the last full scan."""

        return self._source_index_gaps

    @property
    def episode_fields_loader(self) -> EpisodeFieldsLoader | None:
        """Shared lazy fields source for this dataset; null means local reads."""

        return self._episode_fields_loader

    @classmethod
    def is_dataset_root(cls, root: str | Path) -> bool:
        """Return whether a directory has the required v2.1 metadata shape.

        Discovery deliberately checks only paths. Metadata content and the
        declared format version are validated during episode enumeration.
        """

        candidate = Path(root)
        return candidate.is_dir() and all(
            candidate.joinpath(*relative_path.parts).is_file()
            for relative_path in cls.REQUIRED_DISCOVERY_PATHS
        )

    def load_info(self) -> LeRobotV21Info:
        """Load and validate the currently required dataset-level metadata."""

        return self._parse_info(self._load_json_object(self.INFO_PATH))

    def load_info_document(self) -> dict[str, Any]:
        """Return validated ``meta/info.json`` content for format-preserving writes."""

        raw = self._load_json_object(self.INFO_PATH)
        self._parse_info(raw)
        return raw

    def load_effective_info(self) -> LeRobotV21Info:
        """Validate source metadata and count first occurrences without reading payloads."""

        info = self.load_info()
        self.load_task_descriptions()
        for _ in self._iter_validated_episode_records(
            info, keep_first_duplicate=True, allow_index_gaps=True
        ):
            pass
        assert self._effective_info is not None
        return self._effective_info

    def _parse_info(self, raw: Mapping[str, Any]) -> LeRobotV21Info:
        codebase_version = self._require_string(raw, "codebase_version")
        if codebase_version not in ("v2.0", self.CODEBASE_VERSION):
            raise UnsupportedFormatVersionError(
                f"expected LeRobot {self.CODEBASE_VERSION} or compatible v2.0, "
                f"got {codebase_version!r}"
            )

        total_episodes = self._require_integer(raw, "total_episodes", minimum=0)
        total_frames = (
            self._require_integer(raw, "total_frames", minimum=0) if "total_frames" in raw else None
        )
        chunks_size = self._require_integer(raw, "chunks_size", minimum=1)
        data_path = self._require_string(raw, "data_path")

        raw_video_path = raw.get("video_path")
        if raw_video_path is not None and not isinstance(raw_video_path, str):
            raise DataInvariantError("meta/info.json field 'video_path' must be a string or null")

        raw_fps = raw.get("fps")
        if raw_fps is not None and (
            not isinstance(raw_fps, (int, float)) or isinstance(raw_fps, bool) or raw_fps <= 0
        ):
            raise DataInvariantError("meta/info.json field 'fps' must be a positive number")

        raw_features = raw.get("features", {})
        if not isinstance(raw_features, dict):
            raise DataInvariantError("meta/info.json field 'features' must be an object")

        return LeRobotV21Info(
            codebase_version=codebase_version,
            total_episodes=total_episodes,
            total_frames=total_frames,
            chunks_size=chunks_size,
            data_path=data_path,
            video_path=raw_video_path,
            fps=float(raw_fps) if raw_fps is not None else None,
            features=raw_features,
        )

    def iter_episode_metadata(self) -> Iterator[dict[str, Any]]:
        """Yield episode index records from ``meta/episodes.jsonl``."""

        yield from self._iter_jsonl_objects(self.EPISODES_PATH)

    def iter_task_metadata(self) -> Iterator[dict[str, Any]]:
        """Yield task records from ``meta/tasks.jsonl``."""

        yield from self._iter_jsonl_objects(self.TASKS_PATH)

    def iter_episode_stats(self) -> Iterator[dict[str, Any]]:
        """Yield per-episode stats when the optional metadata file exists."""

        path = self._path(self.EPISODE_STATS_PATH)
        if not path.exists():
            return
        yield from self._iter_jsonl_objects(self.EPISODE_STATS_PATH)

    def episode_data_path(self, episode_index: int, *, info: LeRobotV21Info | None = None) -> Path:
        """Resolve the parquet path for an episode without opening it."""

        dataset_info = info or self.load_info()
        return self._render_episode_path(
            dataset_info.data_path,
            episode_index=episode_index,
            chunks_size=dataset_info.chunks_size,
        )

    def episode_video_path(
        self,
        video_key: str,
        episode_index: int,
        *,
        info: LeRobotV21Info | None = None,
    ) -> Path:
        """Resolve one episode video path without decoding media."""

        if not video_key.strip():
            raise ValueError("video_key must not be empty")
        dataset_info = info or self.load_info()
        if dataset_info.video_path is None:
            raise DataInvariantError("meta/info.json does not define 'video_path'")
        return self._render_episode_path(
            dataset_info.video_path,
            episode_index=episode_index,
            chunks_size=dataset_info.chunks_size,
            video_key=video_key,
        )

    def read_episode_columns(
        self,
        episode_index: int,
        *,
        columns: tuple[str, ...],
        info: LeRobotV21Info | None = None,
    ) -> LeRobotV21EpisodeData:
        """Read projected Parquet columns without loading or decoding media."""

        return read_episode_parquet_columns(
            self.episode_data_path(episode_index, info=info),
            columns=columns,
            context=f"episode_index={episode_index}",
        )

    def iter_episode_refs(
        self,
        *,
        keep_first_duplicate: bool = False,
        allow_index_gaps: bool = False,
        task_descriptions: Mapping[int, str] | None = None,
        episode_indices: Collection[int] | None = None,
    ) -> Iterator[EpisodeRef]:
        """Stream validated lightweight references in source order.

        Episode validation streams; the task-name lookup is Dataset-sized. Consumers that
        require a completely frozen source boundary must exhaust the iterator
        before publishing the resulting plan. Selection limits reference construction;
        all metadata and path invariants are still checked when the iterator is exhausted.
        """

        selected = None
        if episode_indices is not None:
            if (
                isinstance(episode_indices, (str, bytes, bytearray))
                or not isinstance(episode_indices, Collection)
                or any(type(index) is not int or index < 0 for index in episode_indices)
            ):
                raise ValueError("episode_indices must contain unique non-negative integers")
            selected = frozenset(episode_indices)
            if len(selected) != len(episode_indices):
                raise ValueError("episode_indices must contain unique non-negative integers")
        if not isinstance(allow_index_gaps, bool):
            raise TypeError("allow_index_gaps must be a boolean")
        info = self.load_info()
        remaining = set(selected or ())
        descriptions = (
            self.load_task_descriptions() if task_descriptions is None else task_descriptions
        )
        indices_by_name: dict[str, int | None] = {}
        for index, name in descriptions.items():
            indices_by_name[name] = None if name in indices_by_name else index
        dataset_uri = self._dataset_uri
        for (
            episode_index,
            frame_count,
            episode_tasks,
            lookup_names,
        ) in self._iter_validated_episode_records(
            info,
            keep_first_duplicate=keep_first_duplicate,
            allow_index_gaps=allow_index_gaps,
        ):
            relative_data_path = self._render_episode_relative_path(
                info.data_path, episode_index=episode_index, chunks_size=info.chunks_size
            )
            if not relative_data_path.as_posix().strip():
                raise ValueError("data_path must be a non-empty string")
            if selected is not None and episode_index not in selected:
                continue
            remaining.discard(episode_index)
            matched = tuple(indices_by_name.get(name) for name in lookup_names)
            task_indices = (
                tuple(dict.fromkeys(index for index in matched if index is not None))
                if all(index is not None for index in matched)
                else None
            )
            source_ref = SourceRef(
                format_name=self.FORMAT_NAME,
                dataset_uri=dataset_uri,
                episode_key=str(episode_index),
                source_order=episode_index,
                data_path=relative_data_path.as_posix(),
            )
            yield EpisodeRef.from_source(
                source_ref,
                frame_count=frame_count,
                task_names=episode_tasks,
                task_indices=task_indices,
            )
        if remaining:
            raise DataInvariantError(
                f"selected episode indices absent from metadata: {sorted(remaining)[:3]}"
            )

    def _iter_validated_episode_records(
        self,
        info: LeRobotV21Info,
        *,
        keep_first_duplicate: bool,
        allow_index_gaps: bool = False,
    ) -> Iterator[tuple[int, int | None, tuple[str, ...], tuple[str, ...]]]:
        self._effective_info = None
        self._source_index_gaps = ()
        allow_index_gaps = allow_index_gaps or self.allow_sparse_episode_indices
        count = frame_total = duplicate_count = 0
        previous_index = -1
        gaps: list[tuple[int, int, int]] = []
        lengths_known = True
        examples: deque[tuple[int, int, int | None]] = deque(maxlen=3)
        for line_number, record in self._iter_jsonl_records(self.EPISODES_PATH):
            try:
                episode_index = self._require_integer(record, "episode_index", minimum=0)
                frame_count = self._optional_integer(record, "length", minimum=0)
                episode_tasks = self._episode_task_names(record)
                if keep_first_duplicate and episode_index <= previous_index:
                    gap = bisect_right(gaps, episode_index, key=lambda item: item[0]) - 1
                    if gap >= 0 and episode_index < gaps[gap][1]:
                        raise DataInvariantError(
                            "first occurrences of episode_index must be strictly increasing"
                        )
                    duplicate_count += 1
                    examples.append((episode_index, line_number, frame_count))
                    continue
                if not allow_index_gaps and episode_index != count:
                    raise DataInvariantError(
                        "meta/episodes.jsonl episode_index values must be contiguous and start at 0"
                    )
                if episode_index <= previous_index:
                    raise DataInvariantError(
                        "first occurrences of episode_index must be strictly increasing"
                    )
                if episode_index > previous_index + 1:
                    gaps.append((previous_index + 1, episode_index, line_number))
            except DataInvariantError as error:
                raise DataInvariantError(
                    f"{self._dataset_uri}/meta/episodes.jsonl at line {line_number}: {error}"
                ) from error
            count += 1
            previous_index = episode_index
            frame_total += frame_count or 0
            lengths_known = lengths_known and frame_count is not None
            lookup_names = tuple(dict.fromkeys(item.strip() for item in record["tasks"]))
            yield episode_index, frame_count, episode_tasks, lookup_names
        if duplicate_count:
            self._effective_info = replace(
                info,
                total_episodes=count,
                total_frames=frame_total if lengths_known else None,
            )
            first_lengths: dict[int, int | None] = {}
            sampled_indexes = {index for index, _, _ in examples}
            for record in self.iter_episode_metadata():
                index = record["episode_index"]
                if index in sampled_indexes:
                    first_lengths.setdefault(index, record.get("length"))
                    if len(first_lengths) == len(sampled_indexes):
                        break
            samples = [
                {
                    "episode_index": index,
                    "ignored_line": line,
                    "kept_length": first_lengths[index],
                    "ignored_length": length,
                }
                for index, line, length in examples
            ]
            _LOGGER.warning(
                "duplicate Episode indexes in %s/meta/episodes.jsonl: keeping first record; "
                "ignored_records=%d declared_episodes=%d effective_episodes=%d "
                "declared_frames=%s effective_frames=%s last_duplicate_examples=%s",
                self._dataset_uri,
                duplicate_count,
                info.total_episodes,
                count,
                info.total_frames,
                self._effective_info.total_frames,
                samples,
                extra={
                    "event": "source.duplicate_episode_indexes",
                    "dataset_uri": self._dataset_uri,
                },
            )
            self._record_source_index_gaps(gaps, count)
            return
        if count != info.total_episodes:
            raise DataInvariantError(
                "episode count mismatch: "
                f"info.json declares {info.total_episodes}, episodes.jsonl contains {count}"
            )
        if info.total_frames is not None and frame_total != info.total_frames:
            raise DataInvariantError(
                f"info.json total_frames={info.total_frames}, but episode lengths sum to "
                f"{frame_total}"
            )
        self._effective_info = info
        self._record_source_index_gaps(gaps, count)

    def _record_source_index_gaps(
        self, gaps: list[tuple[int, int, int]], episode_count: int
    ) -> None:
        self._source_index_gaps = tuple(gaps)
        if gaps:
            _LOGGER.warning(
                "sparse Episode indexes dataset_uri=%s accepted_episodes=%d "
                "missing_index_count=%d gap_range_count=%d gap_samples=%s",
                self._dataset_uri,
                episode_count,
                sum(end - start for start, end, _ in gaps),
                len(gaps),
                gaps[:3],
                extra={"event": "source.sparse_episode_indexes", "dataset_uri": self._dataset_uri},
            )

    def enumerate_episode_refs(self) -> tuple[EpisodeRef, ...]:
        """Build deterministic lightweight references in source order."""

        return tuple(self.iter_episode_refs())

    def validate(
        self,
        *,
        require_data_files: bool = False,
        keep_first_duplicate: bool = False,
        allow_index_gaps: bool = False,
    ) -> None:
        """Validate metadata invariants and optionally parquet file presence."""
        if not isinstance(allow_index_gaps, bool):
            raise TypeError("allow_index_gaps must be a boolean")
        info = self.load_info()
        self.load_task_descriptions()
        missing: list[Path] = []
        missing_count = 0
        for episode_index, _, _, _ in self._iter_validated_episode_records(
            info, keep_first_duplicate=keep_first_duplicate, allow_index_gaps=allow_index_gaps
        ):
            relative_path = self._render_episode_relative_path(
                info.data_path, episode_index=episode_index, chunks_size=info.chunks_size
            )
            if not relative_path.as_posix().strip():
                raise ValueError("data_path must be a non-empty string")
            if not require_data_files:
                continue
            path = self.root.joinpath(*relative_path.parts)
            if not path.is_file():
                missing_count += 1
                if len(missing) < 3:
                    missing.append(path)
        if missing:
            relative = ", ".join(path.relative_to(self.root).as_posix() for path in missing)
            suffix = " ..." if missing_count > len(missing) else ""
            raise DataInvariantError(f"missing episode data files: {relative}{suffix}")

    @staticmethod
    def _episode_task_names(record: Mapping[str, Any]) -> tuple[str, ...]:
        raw_tasks = record.get("tasks")
        if not isinstance(raw_tasks, list) or any(not isinstance(task, str) for task in raw_tasks):
            raise DataInvariantError("meta/episodes.jsonl field 'tasks' must be a list of strings")
        # Empty-string tasks encode no instruction.
        episode_tasks = tuple(
            dict.fromkeys(task for task in (item.strip() for item in raw_tasks) if task)
        )
        return episode_tasks

    def load_task_descriptions(self) -> dict[int, str]:
        """Load descriptions keyed by their declared task_index, allowing missing indices."""
        tasks: dict[int, str] = {}
        for record in self.iter_task_metadata():
            task_index = self._require_integer(record, "task_index", minimum=0)
            if task_index in tasks:
                raise DataInvariantError("meta/tasks.jsonl contains duplicate task_index values")
            task = record.get("task")
            if not isinstance(task, str):
                raise DataInvariantError("meta/tasks.jsonl field 'task' must be a string")
            tasks[task_index] = task.strip()
        return tasks

    def _render_episode_path(
        self,
        template: str,
        *,
        episode_index: int,
        chunks_size: int,
        video_key: str | None = None,
    ) -> Path:
        relative = self._render_episode_relative_path(
            template, episode_index=episode_index, chunks_size=chunks_size, video_key=video_key
        )
        return self.root.joinpath(*relative.parts)

    def _render_episode_relative_path(
        self,
        template: str,
        *,
        episode_index: int,
        chunks_size: int,
        video_key: str | None = None,
    ) -> PurePosixPath:
        if episode_index < 0:
            raise ValueError("episode_index must be non-negative")
        values = {
            "episode_chunk": episode_index // chunks_size,
            "episode_index": episode_index,
            "video_key": video_key,
            "camera_key": video_key,
        }
        try:
            rendered = template.format_map(values)
        except (KeyError, ValueError) as error:
            raise DataInvariantError(
                f"invalid LeRobot path template {template!r}: {error}"
            ) from error
        relative_path = PurePosixPath(rendered)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise DataInvariantError(
                f"LeRobot path template escaped the dataset root: {rendered!r}"
            )
        return relative_path

    def _load_json_object(self, relative_path: PurePosixPath) -> dict[str, Any]:
        path = self._path(relative_path)
        try:
            with path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
        except FileNotFoundError as error:
            raise DataInvariantError(
                f"required LeRobot metadata file is missing: {path}"
            ) from error
        except json.JSONDecodeError as error:
            raise DataInvariantError(f"invalid JSON in {path}: {error}") from error
        except OSError as error:
            raise DataInvariantError(
                f"failed to read LeRobot metadata file: {path}: {error}"
            ) from error
        if not isinstance(value, dict):
            raise DataInvariantError(f"expected a JSON object in {path}")
        return value

    def _iter_jsonl_objects(self, relative_path: PurePosixPath) -> Iterator[dict[str, Any]]:
        for _, value in self._iter_jsonl_records(relative_path):
            yield value

    def _iter_jsonl_records(
        self, relative_path: PurePosixPath
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        path = self._path(relative_path)
        try:
            with path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise DataInvariantError(
                            f"invalid JSON in {path} at line {line_number}: {error}"
                        ) from error
                    if not isinstance(value, dict):
                        raise DataInvariantError(
                            f"expected a JSON object in {path} at line {line_number}"
                        )
                    yield line_number, value
        except FileNotFoundError as error:
            raise DataInvariantError(
                f"required LeRobot metadata file is missing: {path}"
            ) from error
        except OSError as error:
            raise DataInvariantError(
                f"failed to read LeRobot metadata file: {path}: {error}"
            ) from error

    def _path(self, relative_path: PurePosixPath) -> Path:
        return self.root.joinpath(*relative_path.parts)

    @staticmethod
    def _require_string(record: Mapping[str, Any], key: str) -> str:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise DataInvariantError(f"field {key!r} must be a non-empty string")
        return value

    @staticmethod
    def _require_integer(record: Mapping[str, Any], key: str, *, minimum: int) -> int:
        value = record.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise DataInvariantError(f"field {key!r} must be an integer >= {minimum}")
        return value

    @classmethod
    def _optional_integer(cls, record: Mapping[str, Any], key: str, *, minimum: int) -> int | None:
        if key not in record:
            return None
        return cls._require_integer(record, key, minimum=minimum)
