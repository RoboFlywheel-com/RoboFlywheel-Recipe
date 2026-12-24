"""Immutable dataset-level aggregation contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, cast

from recipe.common.core.errors import ContractError
from recipe.common.core.models import (
    DatasetManifest,
    Episode,
    EpisodeActivity,
    GovernanceOutcome,
    SourceRef,
)


@dataclass(frozen=True, slots=True)
class AggregateEpisodeRecord:
    """JSON-compatible episode facts consumed by dataset aggregation stages."""

    episode_uid: str
    source_ref: SourceRef
    activity: EpisodeActivity
    terminal_outcome: GovernanceOutcome
    frame_count: int
    fps: float
    task_description: str
    source_to_episode_fields: Mapping[str, str]
    operator_results: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_uid", _string(self.episode_uid, "episode_uid"))
        if not isinstance(self.source_ref, SourceRef):
            raise ContractError("source_ref must be a SourceRef")
        if not isinstance(self.activity, EpisodeActivity):
            raise ContractError("activity must be an EpisodeActivity")
        if not isinstance(self.terminal_outcome, GovernanceOutcome):
            raise ContractError("terminal_outcome must be a GovernanceOutcome")
        object.__setattr__(self, "frame_count", _non_negative_int(self.frame_count, "frame_count"))
        object.__setattr__(self, "fps", _positive_finite_float(self.fps, "fps"))
        object.__setattr__(
            self, "task_description", _optional_string(self.task_description, "task_description")
        )
        object.__setattr__(
            self,
            "source_to_episode_fields",
            _string_mapping(self.source_to_episode_fields, "source_to_episode_fields"),
        )
        object.__setattr__(
            self, "operator_results", _json_mapping(self.operator_results, "operator_results")
        )

    @classmethod
    def from_episode(
        cls, episode: Episode, *, operator_results: Mapping[str, Any] | None = None
    ) -> AggregateEpisodeRecord:
        if not isinstance(episode, Episode):
            raise ContractError("episode must be an Episode")
        metadata = episode.metadata
        return cls(
            episode_uid=episode.episode_uid,
            source_ref=episode.source_ref,
            activity=episode.activity,
            terminal_outcome=episode.terminal_outcome,
            frame_count=_non_negative_int(metadata.get("frame_count"), "frame_count"),
            fps=_positive_finite_float(metadata.get("fps"), "fps"),
            task_description=_optional_string(metadata.get("task_description"), "task_description"),
            source_to_episode_fields=_string_mapping(
                metadata.get("source_to_episode_fields", {}), "source_to_episode_fields"
            ),
            operator_results=_mapping(
                (
                    metadata.get("operator_results", {})
                    if operator_results is None
                    else operator_results
                ),
                "operator_results",
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "activity": self.activity.value,
            "episode_uid": self.episode_uid,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "operator_results": _thaw_json(self.operator_results),
            "source_ref": self.source_ref.to_dict(),
            "source_to_episode_fields": dict(self.source_to_episode_fields),
            "task_description": self.task_description,
            "terminal_outcome": self.terminal_outcome.value,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> AggregateEpisodeRecord:
        document = _mapping(raw, "aggregate episode record")
        source = _mapping(document.get("source_ref"), "source_ref")
        try:
            activity = EpisodeActivity(document.get("activity"))
            terminal_outcome = GovernanceOutcome(document.get("terminal_outcome"))
            source_ref = SourceRef(
                format_name=_string(source.get("format_name"), "source_ref.format_name"),
                dataset_uri=_string(source.get("dataset_uri"), "source_ref.dataset_uri"),
                episode_key=_string(source.get("episode_key"), "source_ref.episode_key"),
                source_order=_non_negative_int(
                    source.get("source_order"), "source_ref.source_order"
                ),
                data_path=_optional_non_empty_string(
                    source.get("data_path"), "source_ref.data_path"
                ),
            )
        except (TypeError, ValueError) as error:
            raise ContractError(f"invalid aggregate episode record: {error}") from error
        return cls(
            episode_uid=_string(document.get("episode_uid"), "episode_uid"),
            source_ref=source_ref,
            activity=activity,
            terminal_outcome=terminal_outcome,
            frame_count=_non_negative_int(document.get("frame_count"), "frame_count"),
            fps=_positive_finite_float(document.get("fps"), "fps"),
            task_description=_optional_string(document.get("task_description"), "task_description"),
            source_to_episode_fields=_string_mapping(
                document.get("source_to_episode_fields"), "source_to_episode_fields"
            ),
            operator_results=_mapping(document.get("operator_results"), "operator_results"),
        )


@dataclass(frozen=True, slots=True)
class DatasetAggregateTask:
    """One manifest boundary and its deterministically ordered episode facts."""

    manifest: DatasetManifest
    episodes: tuple[AggregateEpisodeRecord, ...]
    operator_results: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, DatasetManifest):
            raise ContractError("manifest must be a DatasetManifest")
        if not isinstance(self.episodes, tuple) or any(
            not isinstance(record, AggregateEpisodeRecord) for record in self.episodes
        ):
            raise ContractError("episodes must be a tuple of AggregateEpisodeRecord values")
        expected_dataset = (self.manifest.format_name, self.manifest.dataset_uri)
        if any(
            (record.source_ref.format_name, record.source_ref.dataset_uri) != expected_dataset
            for record in self.episodes
        ):
            raise ContractError("aggregate task episodes must belong to the manifest boundary")
        episode_uids = [record.episode_uid for record in self.episodes]
        source_orders = [record.source_ref.source_order for record in self.episodes]
        if len(episode_uids) != len(set(episode_uids)):
            raise ContractError("aggregate task episodes must have unique episode_uids")
        if len(source_orders) != len(set(source_orders)):
            raise ContractError("aggregate task episodes must have unique source_order values")
        object.__setattr__(
            self,
            "episodes",
            tuple(sorted(self.episodes, key=lambda record: record.source_ref.source_order)),
        )
        object.__setattr__(
            self, "operator_results", _json_mapping(self.operator_results, "operator_results")
        )

    @property
    def task_id(self) -> str:
        return self.manifest.dataset_id

    def with_operator_result(self, name: str, result: Mapping[str, Any]) -> DatasetAggregateTask:
        if not isinstance(name, str) or not name.strip() or name in self.operator_results:
            raise ContractError(f"duplicate or empty dataset operator result: {name!r}")
        updated = cast(dict[str, Any], _thaw_json(self.operator_results))
        updated[name] = _thaw_json(_json_mapping(result, name))
        return replace(self, operator_results=updated)


def _mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ContractError(f"{field_name} must be a mapping with string keys")
    return cast(Mapping[str, object], value)


def _string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field_name} must be a non-empty string")
    return value


def _optional_string(value: object, field_name: str) -> str:
    if value is None or value == "":
        return ""
    return _string(value, field_name)


def _optional_non_empty_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _string(value, field_name)


def _string_mapping(value: object, field_name: str) -> Mapping[str, str]:
    mapping = _mapping(value, field_name)
    if any(not key.strip() for key in mapping):
        raise ContractError(f"{field_name} must have non-empty string keys")
    return MappingProxyType(
        {key: _string(item, f"{field_name}.{key}") for key, item in mapping.items()}
    )


def _non_negative_int(value: object, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ContractError(f"{field_name} must be a non-negative integer")
    return value


def _positive_finite_float(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ContractError(f"{field_name} must be a positive finite number")
    return float(value)


def _json_mapping(value: object, field_name: str) -> Mapping[str, Any]:
    mapping = _mapping(value, field_name)
    if any(not key.strip() for key in mapping):
        raise ContractError(f"{field_name} must have non-empty string keys")
    try:
        copied = json.loads(
            json.dumps(_thaw_json(mapping), ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as error:
        raise ContractError(f"{field_name} must contain JSON-compatible values") from error
    return cast(Mapping[str, Any], _freeze_json(copied))


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value
