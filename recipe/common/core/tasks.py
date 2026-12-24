"""Task containers and deterministic packing for complete episodes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, cast

from recipe.common.core.dataset_outputs import EpisodePublicationResult
from recipe.common.core.errors import DataInvariantError, FailureAction, FailureCategory
from recipe.common.core.models import DatasetManifest, Episode, EpisodeRef, SourceRef

# TODO: Tune this temporary MVP default with representative dataset and scheduler benchmarks.
DEFAULT_MAX_EPISODES_PER_TASK = 100


@dataclass(frozen=True, slots=True)
class FailedTask:
    """Serializable task-level failure retained in the execution stream.

    ``episode_uids`` identifies the Episodes affected by the failed task
    attempt. It does not claim that each listed Episode was individually
    executed or confirmed failed.
    """

    task_id: str
    stage_name: str
    episode_uids: tuple[str, ...]
    category: FailureCategory
    action: FailureAction
    error_type: str
    message: str
    attempts: int
    run_id: str | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("task_id", self.task_id),
            ("stage_name", self.stage_name),
            ("error_type", self.error_type),
            ("message", self.message),
        ):
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty")
        if any(not uid.strip() for uid in self.episode_uids):
            raise ValueError("episode_uids must contain only non-empty strings")
        if len(self.episode_uids) != len(set(self.episode_uids)):
            raise ValueError("episode_uids must not contain duplicates")
        _require_positive_integer(self.attempts, "attempts")
        if self.run_id is not None and not self.run_id.strip():
            raise ValueError("run_id must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "attempts": self.attempts,
            "category": self.category.value,
            "episode_uids": list(self.episode_uids),
            "error_type": self.error_type,
            "message": self.message,
            "run_id": self.run_id,
            "stage_name": self.stage_name,
            "task_id": self.task_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> FailedTask:
        try:
            episode_uids = raw["episode_uids"]
            if not isinstance(episode_uids, list) or any(
                not isinstance(uid, str) for uid in episode_uids
            ):
                raise ValueError("episode_uids must be a list of strings")
            return cls(
                task_id=_require_string(raw["task_id"], "task_id"),
                stage_name=_require_string(raw["stage_name"], "stage_name"),
                episode_uids=tuple(episode_uids),
                category=FailureCategory(raw["category"]),
                action=FailureAction(raw["action"]),
                error_type=_require_string(raw["error_type"], "error_type"),
                message=_require_string(raw["message"], "message"),
                attempts=_require_integer(raw["attempts"], "attempts"),
                run_id=_optional_string(raw.get("run_id"), "run_id"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid FailedTask payload: {error}") from error


@dataclass(frozen=True, slots=True)
class SkippedTask:
    """Serializable result for an explicitly allowed task-level skip."""

    task_id: str
    stage_name: str
    episode_uids: tuple[str, ...]
    reason: str
    run_id: str | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("task_id", self.task_id),
            ("stage_name", self.stage_name),
            ("reason", self.reason),
        ):
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty")
        if any(not uid.strip() for uid in self.episode_uids):
            raise ValueError("episode_uids must contain only non-empty strings")
        if len(self.episode_uids) != len(set(self.episode_uids)):
            raise ValueError("episode_uids must not contain duplicates")
        if self.run_id is not None and not self.run_id.strip():
            raise ValueError("run_id must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "episode_uids": list(self.episode_uids),
            "reason": self.reason,
            "run_id": self.run_id,
            "stage_name": self.stage_name,
            "task_id": self.task_id,
        }


@dataclass(frozen=True, slots=True)
class EpisodeTaskPackingConfig:
    """Limits used to pack episode references before payload loading.

    ``max_frames_per_task`` is optional because some formats may not expose a
    frame count during metadata enumeration. When the limit is configured,
    however, every input reference must provide ``frame_count`` so the bound
    can be enforced deterministically.
    """

    max_episodes_per_task: int = DEFAULT_MAX_EPISODES_PER_TASK
    max_frames_per_task: int | None = None

    def __post_init__(self) -> None:
        _require_positive_integer(self.max_episodes_per_task, "max_episodes_per_task")
        if self.max_frames_per_task is not None:
            _require_positive_integer(self.max_frames_per_task, "max_frames_per_task")


@dataclass(frozen=True, slots=True)
class EpisodeRefTask:
    """An ordered pre-read batch of episode references."""

    episode_refs: tuple[EpisodeRef, ...]
    dataset_operator_results: dict[str, Any] = field(default_factory=dict)
    task_id: str = field(init=False)

    def __post_init__(self) -> None:
        _validate_task_refs(self.episode_refs, task_type="EpisodeRefTask")
        object.__setattr__(
            self,
            "dataset_operator_results",
            _copy_json_mapping(
                self.dataset_operator_results,
                "dataset_operator_results",
            ),
        )
        object.__setattr__(self, "task_id", _derive_task_id(self.episode_refs))

    @classmethod
    def from_refs(
        cls,
        episode_refs: Iterable[EpisodeRef],
        *,
        dataset_operator_results: dict[str, Any] | None = None,
    ) -> EpisodeRefTask:
        return cls(
            episode_refs=tuple(episode_refs),
            dataset_operator_results=dataset_operator_results or {},
        )


@dataclass(slots=True)
class EpisodeTask:
    """An ordered post-read batch of complete episodes."""

    episodes: tuple[Episode, ...]
    publication_results: tuple[EpisodePublicationResult, ...] = ()
    task_id: str = field(init=False)

    def __post_init__(self) -> None:
        refs = tuple(episode.ref for episode in self.episodes)
        _validate_task_refs(refs, task_type="EpisodeTask")
        episode_uids = {episode.episode_uid for episode in self.episodes}
        result_uids = [item.episode_uid for item in self.publication_results]
        if len(result_uids) != len(set(result_uids)) or any(
            uid not in episode_uids for uid in result_uids
        ):
            raise DataInvariantError("Episode publication results must belong to Task Episodes")
        self.task_id = _derive_task_id(refs)

    @classmethod
    def from_episodes(cls, episodes: Iterable[Episode]) -> EpisodeTask:
        return cls(episodes=tuple(episodes))


@dataclass(frozen=True, slots=True)
class DatasetTask:
    """One dataset boundary and its accumulated dataset-level results."""

    manifest: DatasetManifest
    operator_results: dict[str, Any] = field(default_factory=dict)
    source_to_episode_fields: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "operator_results",
            _copy_json_mapping(self.operator_results, "operator_results"),
        )
        if any(
            not isinstance(source, str) or not source or not isinstance(target, str) or not target
            for source, target in self.source_to_episode_fields.items()
        ):
            raise ValueError(
                "source_to_episode_fields must map non-empty strings to non-empty strings"
            )
        object.__setattr__(self, "source_to_episode_fields", dict(self.source_to_episode_fields))

    @property
    def dataset_id(self) -> str:
        return self.manifest.dataset_id

    def with_operator_result(self, name: str, result: dict[str, Any]) -> DatasetTask:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("operator result name must be a non-empty string")
        if not isinstance(result, dict):
            raise TypeError("operator result must be a mapping")
        updated = deepcopy(self.operator_results)
        updated[name] = deepcopy(result)
        return DatasetTask(
            manifest=self.manifest,
            operator_results=updated,
            source_to_episode_fields=self.source_to_episode_fields,
        )


@dataclass(frozen=True, slots=True)
class DatasetTaskPlan:
    """The frozen S1b task list for exactly one discovered dataset."""

    manifest: DatasetManifest
    tasks: tuple[EpisodeRefTask, ...]
    dataset_operator_results: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dataset_operator_results",
            _copy_json_mapping(
                self.dataset_operator_results,
                "dataset_operator_results",
            ),
        )
        expected_count = self.manifest.expected_episode_count
        if expected_count is None:
            raise DataInvariantError("a DatasetTaskPlan requires manifest.expected_episode_count")

        refs = self.episode_refs
        if len(refs) != expected_count:
            raise DataInvariantError(
                "dataset task plan episode count mismatch: "
                f"manifest expects {expected_count}, tasks contain {len(refs)}"
            )

        expected_dataset = (self.manifest.format_name, self.manifest.dataset_uri)
        mismatched = [
            ref.episode_uid
            for ref in refs
            if _source_dataset_key(ref.source_ref) != expected_dataset
        ]
        if mismatched:
            raise DataInvariantError(
                "dataset task plan contains episodes outside its manifest boundary"
            )

        episode_uids = [ref.episode_uid for ref in refs]
        if len(episode_uids) != len(set(episode_uids)):
            raise DataInvariantError("dataset task plan must not contain duplicate episodes")

        source_orders = [ref.source_ref.source_order for ref in refs]
        if source_orders != sorted(source_orders) or len(source_orders) != len(set(source_orders)):
            raise DataInvariantError(
                "dataset task plan episodes must have unique ascending source_order values"
            )

    @property
    def episode_refs(self) -> tuple[EpisodeRef, ...]:
        """Flatten task references in deterministic source order."""

        return tuple(ref for task in self.tasks for ref in task.episode_refs)


def _copy_json_mapping(value: object, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not key.strip() for key in value
    ):
        raise ValueError(f"{field_name} must map non-empty strings to JSON-compatible values")
    try:
        copied = json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must contain JSON-compatible values") from error
    return cast(dict[str, Any], copied)


def pack_episode_refs(
    episode_refs: Iterable[EpisodeRef],
    *,
    config: EpisodeTaskPackingConfig | None = None,
) -> tuple[EpisodeRefTask, ...]:
    """Pack one dataset's episode references into deterministic pre-read tasks.

    Input order does not affect the result: references are ordered by
    ``source_order`` before packing. Runtime worker count and memory are
    deliberately absent from this interface.
    """

    effective_config = config or EpisodeTaskPackingConfig()
    refs = tuple(episode_refs)
    if not refs:
        return ()

    _validate_packable_refs(refs, max_frames_per_task=effective_config.max_frames_per_task)
    ordered_refs = sorted(refs, key=lambda ref: ref.source_ref.source_order)

    tasks: list[EpisodeRefTask] = []
    current_refs: list[EpisodeRef] = []
    current_frames = 0

    for ref in ordered_refs:
        frame_count = ref.frame_count or 0
        exceeds_episode_limit = len(current_refs) >= effective_config.max_episodes_per_task
        exceeds_frame_limit = (
            effective_config.max_frames_per_task is not None
            and bool(current_refs)
            and current_frames + frame_count > effective_config.max_frames_per_task
        )
        if exceeds_episode_limit or exceeds_frame_limit:
            tasks.append(EpisodeRefTask.from_refs(current_refs))
            current_refs = []
            current_frames = 0

        current_refs.append(ref)
        current_frames += frame_count

        if (
            effective_config.max_frames_per_task is not None
            and frame_count > effective_config.max_frames_per_task
        ):
            tasks.append(EpisodeRefTask.from_refs(current_refs))
            current_refs = []
            current_frames = 0

    if current_refs:
        tasks.append(EpisodeRefTask.from_refs(current_refs))

    return tuple(tasks)


def iter_packed_episode_refs(
    episode_refs: Iterable[EpisodeRef],
    *,
    config: EpisodeTaskPackingConfig | None = None,
) -> Iterator[EpisodeRefTask]:
    """Pack already source-ordered references without materializing a dataset.

    Unlike :func:`pack_episode_refs`, this streaming variant deliberately does
    not sort its input. It rejects non-increasing ``source_order`` values so a
    Reader cannot silently produce a different task topology while resuming a
    frozen plan.
    """

    effective_config = config or EpisodeTaskPackingConfig()
    current_refs: list[EpisodeRef] = []
    current_frames = 0
    previous_source_order: int | None = None
    dataset_key: tuple[str, str] | None = None

    for ref in episode_refs:
        if not isinstance(ref, EpisodeRef):
            raise TypeError("episode_refs must contain EpisodeRef values")
        current_dataset_key = _source_dataset_key(ref.source_ref)
        if dataset_key is None:
            dataset_key = current_dataset_key
        elif current_dataset_key != dataset_key:
            raise DataInvariantError(
                "streaming episode packing input must belong to exactly one source dataset"
            )
        source_order = ref.source_ref.source_order
        if previous_source_order is not None and source_order <= previous_source_order:
            raise DataInvariantError(
                "streaming episode packing input must have strictly ascending source_order values"
            )
        previous_source_order = source_order
        if effective_config.max_frames_per_task is not None and ref.frame_count is None:
            raise DataInvariantError(
                "max_frames_per_task requires frame_count for every episode; "
                f"missing for {ref.episode_uid}"
            )

        frame_count = ref.frame_count or 0
        exceeds_episode_limit = len(current_refs) >= effective_config.max_episodes_per_task
        exceeds_frame_limit = (
            effective_config.max_frames_per_task is not None
            and bool(current_refs)
            and current_frames + frame_count > effective_config.max_frames_per_task
        )
        if exceeds_episode_limit or exceeds_frame_limit:
            yield EpisodeRefTask.from_refs(current_refs)
            current_refs = []
            current_frames = 0

        current_refs.append(ref)
        current_frames += frame_count
        if (
            effective_config.max_frames_per_task is not None
            and frame_count > effective_config.max_frames_per_task
        ):
            yield EpisodeRefTask.from_refs(current_refs)
            current_refs = []
            current_frames = 0

    if current_refs:
        yield EpisodeRefTask.from_refs(current_refs)


def _validate_packable_refs(refs: Sequence[EpisodeRef], *, max_frames_per_task: int | None) -> None:
    _validate_task_refs(refs, task_type="episode packing input")

    source_orders = [ref.source_ref.source_order for ref in refs]
    if len(source_orders) != len(set(source_orders)):
        raise DataInvariantError(
            "episode packing input must not contain duplicate source_order values"
        )

    if max_frames_per_task is not None:
        missing_frame_counts = [ref.episode_uid for ref in refs if ref.frame_count is None]
        if missing_frame_counts:
            sample = ", ".join(missing_frame_counts[:3])
            suffix = " ..." if len(missing_frame_counts) > 3 else ""
            raise DataInvariantError(
                "max_frames_per_task requires frame_count for every episode; "
                f"missing for {sample}{suffix}"
            )


def _validate_task_refs(refs: Sequence[EpisodeRef], *, task_type: str) -> None:
    if not refs:
        raise DataInvariantError(f"an {task_type} must contain at least one episode")

    episode_uids = [ref.episode_uid for ref in refs]
    if len(episode_uids) != len(set(episode_uids)):
        raise DataInvariantError(f"an {task_type} must not contain duplicate episodes")

    source_datasets = {_source_dataset_key(ref.source_ref) for ref in refs}
    if len(source_datasets) != 1:
        raise DataInvariantError(
            f"an {task_type} must contain episodes from exactly one source dataset"
        )


def _source_dataset_key(source_ref: SourceRef) -> tuple[str, str]:
    return source_ref.format_name, source_ref.dataset_uri


def _derive_task_id(refs: Sequence[EpisodeRef]) -> str:
    episode_uids = [ref.episode_uid for ref in refs]
    payload = json.dumps(episode_uids, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"task_{digest[:32]}"


def _require_positive_integer(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_string(value, field_name)


def _require_integer(value: object, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer")
    return value
