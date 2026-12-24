"""Derivation output contracts used before annotation materialization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.models import Episode
from recipe.govern.governance.annotation.schema import EpisodeAnnotation


def _require_non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _copy_json_mapping(value: Mapping[str, object], field_name: str) -> dict[str, Any]:
    try:
        copied = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must contain JSON-compatible values") from error
    if not isinstance(copied, dict):  # pragma: no cover
        raise ValueError(f"{field_name} must be a mapping")
    return cast(dict[str, Any], copied)


@dataclass(frozen=True, slots=True)
class DerivationProducer:
    """Stable producer identity persisted with every derived annotation row."""

    name: str
    version: str
    parameters_sha256: str

    def __post_init__(self) -> None:
        _require_non_empty_string(self.name, "producer name")
        _require_non_empty_string(self.version, "producer version")
        if (
            not isinstance(self.parameters_sha256, str)
            or len(self.parameters_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.parameters_sha256)
        ):
            raise ValueError("parameters_sha256 must be a lowercase SHA-256 hex digest")

    @classmethod
    def from_parameters(
        cls,
        *,
        name: str,
        version: str,
        parameters: Mapping[str, object],
    ) -> DerivationProducer:
        normalized = _copy_json_mapping(parameters, "producer parameters")
        return cls(
            name=name,
            version=version,
            parameters_sha256=canonical_digest(normalized),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "parameters_sha256": self.parameters_sha256,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DerivationProducer:
        if not isinstance(raw, Mapping):
            raise ValueError("producer must be a mapping")
        expected = {"name", "parameters_sha256", "version"}
        missing = sorted(expected - set(raw))
        unknown = sorted(set(raw) - expected)
        if missing or unknown:
            raise ValueError(f"invalid producer fields: missing={missing}, unknown={unknown}")
        return cls(
            name=_require_non_empty_string(raw["name"], "producer name"),
            version=_require_non_empty_string(raw["version"], "producer version"),
            parameters_sha256=cast(str, raw["parameters_sha256"]),
        )


@dataclass(frozen=True, slots=True)
class EpisodeViewRef:
    """A normalized half-open sample window relative to one parent Episode."""

    parent_episode_uid: str
    sample_start: int
    sample_end: int

    def __post_init__(self) -> None:
        _require_non_empty_string(self.parent_episode_uid, "parent_episode_uid")
        for name, value in (("sample_start", self.sample_start), ("sample_end", self.sample_end)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.sample_end <= self.sample_start:
            raise ValueError("sample_end must be greater than sample_start")

    def to_dict(self) -> dict[str, object]:
        return {
            "parent_episode_uid": self.parent_episode_uid,
            "sample_end": self.sample_end,
            "sample_start": self.sample_start,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EpisodeViewRef:
        _require_exact_fields(
            raw,
            {"parent_episode_uid", "sample_end", "sample_start"},
            "view_ref",
        )
        return cls(
            parent_episode_uid=_require_non_empty_string(
                raw["parent_episode_uid"], "parent_episode_uid"
            ),
            sample_start=_require_non_negative_integer(raw["sample_start"], "sample_start"),
            sample_end=_require_non_negative_integer(raw["sample_end"], "sample_end"),
        )


@dataclass(frozen=True, slots=True)
class DerivedEpisodeSpec:
    """Stable business derivation description persisted as annotation rows."""

    child_key: str
    order: int
    view_ref: EpisodeViewRef | None
    field_patch: Mapping[str, object]
    metadata_patch: Mapping[str, object]
    media_patch: Mapping[str, object]

    def __post_init__(self) -> None:
        _require_non_empty_string(self.child_key, "child_key")
        if not isinstance(self.order, int) or isinstance(self.order, bool) or self.order < 0:
            raise ValueError("order must be a non-negative integer")
        if self.view_ref is not None and not isinstance(self.view_ref, EpisodeViewRef):
            raise TypeError("view_ref must be an EpisodeViewRef or null")
        field_patch = _copy_json_mapping(self.field_patch, "field_patch")
        metadata_patch = _copy_json_mapping(self.metadata_patch, "metadata_patch")
        media_patch = _copy_json_mapping(self.media_patch, "media_patch")
        if media_patch:
            raise ValueError("media_patch is reserved and must be empty")
        object.__setattr__(self, "field_patch", field_patch)
        object.__setattr__(self, "metadata_patch", metadata_patch)
        object.__setattr__(self, "media_patch", media_patch)

    @property
    def payload(self) -> dict[str, object]:
        """Return the canonical payload persisted outside fixed columns."""

        return {
            "field_patch": deepcopy(dict(self.field_patch)),
            "metadata_patch": deepcopy(dict(self.metadata_patch)),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "child_key": self.child_key,
            "field_patch": deepcopy(dict(self.field_patch)),
            "media_patch": deepcopy(dict(self.media_patch)),
            "metadata_patch": deepcopy(dict(self.metadata_patch)),
            "order": self.order,
            "view_ref": self.view_ref.to_dict() if self.view_ref is not None else None,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DerivedEpisodeSpec:
        _require_exact_fields(
            raw,
            {
                "child_key",
                "field_patch",
                "media_patch",
                "metadata_patch",
                "order",
                "view_ref",
            },
            "derived episode spec",
        )
        view_ref_raw = raw["view_ref"]
        if view_ref_raw is not None and not isinstance(view_ref_raw, Mapping):
            raise ValueError("view_ref must be a mapping or null")
        return cls(
            child_key=_require_non_empty_string(raw["child_key"], "child_key"),
            order=_require_non_negative_integer(raw["order"], "order"),
            view_ref=(None if view_ref_raw is None else EpisodeViewRef.from_dict(view_ref_raw)),
            field_patch=_require_mapping(raw["field_patch"], "field_patch"),
            metadata_patch=_require_mapping(raw["metadata_patch"], "metadata_patch"),
            media_patch=_require_mapping(raw["media_patch"], "media_patch"),
        )


@dataclass(frozen=True, slots=True)
class DerivationResult:
    """All-or-empty annotation output for one parent Episode."""

    children: tuple[DerivedEpisodeSpec, ...]
    empty_reason: str | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(child, DerivedEpisodeSpec) for child in self.children):
            raise TypeError("children must contain DerivedEpisodeSpec values")
        keys = [child.child_key for child in self.children]
        if len(keys) != len(set(keys)):
            raise ValueError("child_key must be unique within one parent Episode")
        if self.children:
            if self.empty_reason is not None:
                raise ValueError("empty_reason must be null when derived children exist")
        else:
            _require_non_empty_string(self.empty_reason, "empty_reason")

    @classmethod
    def from_annotation(
        cls,
        parent: Episode,
        annotation: EpisodeAnnotation,
        *,
        empty_reason: str | None = None,
    ) -> DerivationResult:
        """Normalize the compact track/segment document into stable derivation specs."""

        if not isinstance(parent, Episode):
            raise TypeError("parent must be an Episode")
        if not isinstance(annotation, EpisodeAnnotation):
            raise TypeError("annotation must be an EpisodeAnnotation")
        if annotation.episode_index != parent.source_ref.source_episode_index:
            raise ValueError("annotation episode_index does not match parent source episode index")
        if parent.ref.frame_count is not None and annotation.num_frames != parent.ref.frame_count:
            raise ValueError("annotation num_frames does not match parent frame_count")

        children: list[DerivedEpisodeSpec] = []
        for track in annotation.tracks:
            for segment in track.segments:
                children.append(
                    DerivedEpisodeSpec(
                        child_key=segment.child_key(
                            track_name=track.name,
                            track_kind=track.kind,
                        ),
                        order=len(children),
                        view_ref=EpisodeViewRef(
                            parent_episode_uid=parent.episode_uid,
                            sample_start=segment.start,
                            sample_end=segment.sample_end_exclusive,
                        ),
                        field_patch={},
                        metadata_patch={
                            "annotation": {
                                "fps": annotation.fps,
                                "label": dict(segment.label),
                                "num_frames": annotation.num_frames,
                                "source_range": {
                                    "end": segment.end,
                                    "start": segment.start,
                                },
                                "time_ref": annotation.time_ref.to_dict(),
                                "track": {
                                    "kind": track.kind,
                                    "name": track.name,
                                },
                            }
                        },
                        media_patch={},
                    )
                )
        return cls(children=tuple(children), empty_reason=empty_reason)

    def to_dict(self) -> dict[str, object]:
        return {
            "children": [child.to_dict() for child in self.children],
            "empty_reason": self.empty_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DerivationResult:
        _require_exact_fields(raw, {"children", "empty_reason"}, "derivation result")
        children = raw["children"]
        empty_reason = raw["empty_reason"]
        if not isinstance(children, list) or any(
            not isinstance(child, Mapping) for child in children
        ):
            raise ValueError("derivation result children must be a list of mappings")
        if empty_reason is not None and not isinstance(empty_reason, str):
            raise ValueError("empty_reason must be a string or null")
        return cls(
            children=tuple(DerivedEpisodeSpec.from_dict(child) for child in children),
            empty_reason=empty_reason,
        )


@dataclass(frozen=True, slots=True)
class EpisodeDerivation:
    """One parent-scoped result carried beside, never inside, the Episode model."""

    parent_episode_uid: str
    parent_episode_index: int
    dataset_uri: str
    producer: DerivationProducer
    result: DerivationResult

    def __post_init__(self) -> None:
        _require_non_empty_string(self.parent_episode_uid, "parent_episode_uid")
        _require_non_empty_string(self.dataset_uri, "dataset_uri")
        if (
            not isinstance(self.parent_episode_index, int)
            or isinstance(self.parent_episode_index, bool)
            or self.parent_episode_index < 0
        ):
            raise ValueError("parent_episode_index must be a non-negative integer")
        if not isinstance(self.producer, DerivationProducer):
            raise TypeError("producer must be a DerivationProducer")
        if not isinstance(self.result, DerivationResult):
            raise TypeError("result must be a DerivationResult")
        mismatched = [
            child.child_key
            for child in self.result.children
            if child.view_ref is not None
            and child.view_ref.parent_episode_uid != self.parent_episode_uid
        ]
        if mismatched:
            raise ValueError("derived view_ref parent_episode_uid does not match its parent")

    @property
    def annotation_row_count(self) -> int:
        """Count persisted rows, including the required zero-child explanation row."""

        return len(self.result.children) if self.result.children else 1

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_uri": self.dataset_uri,
            "parent_episode_index": self.parent_episode_index,
            "parent_episode_uid": self.parent_episode_uid,
            "producer": self.producer.to_dict(),
            "result": self.result.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EpisodeDerivation:
        _require_exact_fields(
            raw,
            {
                "dataset_uri",
                "parent_episode_index",
                "parent_episode_uid",
                "producer",
                "result",
            },
            "episode derivation",
        )
        producer = raw["producer"]
        result = raw["result"]
        if not isinstance(producer, Mapping) or not isinstance(result, Mapping):
            raise ValueError("producer and result must be mappings")
        return cls(
            parent_episode_uid=_require_non_empty_string(
                raw["parent_episode_uid"], "parent_episode_uid"
            ),
            parent_episode_index=_require_non_negative_integer(
                raw["parent_episode_index"], "parent_episode_index"
            ),
            dataset_uri=_require_non_empty_string(raw["dataset_uri"], "dataset_uri"),
            producer=DerivationProducer.from_dict(producer),
            result=DerivationResult.from_dict(result),
        )


def _require_exact_fields(raw: Mapping[str, object], expected: set[str], field_name: str) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing or unknown:
        raise ValueError(f"invalid {field_name} fields: missing={missing}, unknown={unknown}")


def _require_non_negative_integer(value: object, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return value
