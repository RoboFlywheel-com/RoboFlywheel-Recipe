"""Structured frame-based annotation input models."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from recipe.common.core.contracts import canonical_text
from recipe.common.core.contracts import digest as canonical_digest


def _require_non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_integer(value: object, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_exact_fields(
    raw: Mapping[str, object],
    *,
    required: set[str],
    optional: set[str] | None = None,
    model_name: str,
) -> None:
    optional = optional or set()
    missing = sorted(required - set(raw))
    unknown = sorted(set(raw) - required - optional)
    if not missing and not unknown:
        return
    details: list[str] = []
    if missing:
        details.append(f"missing fields: {', '.join(missing)}")
    if unknown:
        details.append(f"unknown fields: {', '.join(unknown)}")
    raise ValueError(f"invalid {model_name}: " + "; ".join(details))


@dataclass(frozen=True, slots=True)
class AnnotationTimeRef:
    """Time-coordinate declaration for one annotation document."""

    type: str = "frame"

    def __post_init__(self) -> None:
        if self.type != "frame":
            raise ValueError("annotation time_ref.type must be 'frame'")

    def to_dict(self) -> dict[str, str]:
        return {"type": self.type}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> AnnotationTimeRef:
        if not isinstance(raw, Mapping):
            raise ValueError("annotation time_ref must be a mapping")
        _require_exact_fields(raw, required={"type"}, model_name="annotation time_ref")
        return cls(type=_require_non_empty_string(raw["type"], "time_ref.type"))


@dataclass(frozen=True, slots=True)
class AnnotationSegment:
    """One inclusive frame range and its multilingual label.

    ``start`` and ``end`` follow the compact human-facing annotation example and
    are both inclusive. Framework derivation rows normalize ``end`` to an
    exclusive ``sample_end`` so later media-window handling remains unambiguous.
    """

    label: Mapping[str, str | None]
    start: int
    end: int
    key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, Mapping) or not self.label:
            raise ValueError("annotation segment label must be a non-empty mapping")
        normalized_label: dict[str, str | None] = {}
        for language, value in self.label.items():
            normalized_language = _require_non_empty_string(language, "annotation label key")
            if value is not None:
                value = _require_non_empty_string(value, f"annotation label {language!r}")
            normalized_label[normalized_language] = value
        if all(value is None for value in normalized_label.values()):
            raise ValueError("annotation segment label must contain at least one non-null value")
        start = _require_non_negative_integer(self.start, "annotation segment start")
        end = _require_non_negative_integer(self.end, "annotation segment end")
        if end < start:
            raise ValueError("annotation segment end must be greater than or equal to start")
        if self.key is not None:
            _require_non_empty_string(self.key, "annotation segment key")
        object.__setattr__(self, "label", dict(sorted(normalized_label.items())))

    @property
    def sample_end_exclusive(self) -> int:
        """Return the normalized half-open range end used by framework rows."""

        return self.end + 1

    def child_key(self, *, track_name: str, track_kind: str) -> str:
        """Return the explicit key or a deterministic content-derived fallback."""

        if self.key is not None:
            return self.key
        identity = {
            "end": self.end,
            "kind": track_kind,
            "label": dict(self.label),
            "start": self.start,
            "track": track_name,
        }
        return f"{track_name}:{canonical_digest(identity)[:24]}"

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "end": self.end,
            "label": dict(self.label),
            "start": self.start,
        }
        if self.key is not None:
            result["key"] = self.key
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> AnnotationSegment:
        if not isinstance(raw, Mapping):
            raise ValueError("annotation segment must be a mapping")
        _require_exact_fields(
            raw,
            required={"label", "start", "end"},
            optional={"key"},
            model_name="annotation segment",
        )
        label = raw["label"]
        if not isinstance(label, Mapping):
            raise ValueError("annotation segment label must be a mapping")
        raw_key = raw.get("key")
        if raw_key is not None and not isinstance(raw_key, str):
            raise ValueError("annotation segment key must be a string or null")
        return cls(
            label=cast(Mapping[str, str | None], label),
            start=_require_non_negative_integer(raw["start"], "annotation segment start"),
            end=_require_non_negative_integer(raw["end"], "annotation segment end"),
            key=raw_key,
        )


@dataclass(frozen=True, slots=True)
class AnnotationTrack:
    """One named collection of homogeneous annotation segments."""

    name: str
    kind: str
    segments: tuple[AnnotationSegment, ...]

    def __post_init__(self) -> None:
        _require_non_empty_string(self.name, "annotation track name")
        if self.kind != "segment":
            raise ValueError("annotation track kind must be 'segment'")
        if any(not isinstance(segment, AnnotationSegment) for segment in self.segments):
            raise TypeError("annotation track segments must contain AnnotationSegment values")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "name": self.name,
            "segments": [segment.to_dict() for segment in self.segments],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> AnnotationTrack:
        if not isinstance(raw, Mapping):
            raise ValueError("annotation track must be a mapping")
        _require_exact_fields(
            raw,
            required={"name", "kind", "segments"},
            model_name="annotation track",
        )
        segments = raw["segments"]
        if not isinstance(segments, list) or any(
            not isinstance(item, Mapping) for item in segments
        ):
            raise ValueError("annotation track segments must be a list of mappings")
        return cls(
            name=_require_non_empty_string(raw["name"], "annotation track name"),
            kind=_require_non_empty_string(raw["kind"], "annotation track kind"),
            segments=tuple(AnnotationSegment.from_dict(item) for item in segments),
        )


@dataclass(frozen=True, slots=True)
class EpisodeAnnotation:
    """A compact structured annotation document for one source Episode."""

    episode_index: int
    fps: int | float
    num_frames: int
    time_ref: AnnotationTimeRef = field(default_factory=AnnotationTimeRef)
    tracks: tuple[AnnotationTrack, ...] = ()

    def __post_init__(self) -> None:
        episode_index = _require_non_negative_integer(self.episode_index, "episode_index")
        num_frames = _require_non_negative_integer(self.num_frames, "num_frames")
        if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)):
            raise ValueError("fps must be a positive finite number")
        fps = float(self.fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        normalized_fps: int | float = int(fps) if fps.is_integer() else fps
        if not isinstance(self.time_ref, AnnotationTimeRef):
            raise TypeError("time_ref must be an AnnotationTimeRef")
        if any(not isinstance(track, AnnotationTrack) for track in self.tracks):
            raise TypeError("tracks must contain AnnotationTrack values")
        names = [track.name for track in self.tracks]
        if len(names) != len(set(names)):
            raise ValueError("annotation track names must be unique within an episode")
        for track in self.tracks:
            for segment in track.segments:
                if segment.end >= num_frames:
                    raise ValueError(
                        "annotation segment end must be smaller than num_frames "
                        f"(track={track.name!r}, end={segment.end}, num_frames={num_frames})"
                    )
        object.__setattr__(self, "episode_index", episode_index)
        object.__setattr__(self, "fps", normalized_fps)
        object.__setattr__(self, "num_frames", num_frames)

    @property
    def segment_count(self) -> int:
        return sum(len(track.segments) for track in self.tracks)

    def to_dict(self) -> dict[str, object]:
        return {
            "episode_index": self.episode_index,
            "fps": self.fps,
            "num_frames": self.num_frames,
            "time_ref": self.time_ref.to_dict(),
            "tracks": [track.to_dict() for track in self.tracks],
        }

    def to_json(self) -> str:
        """Serialize deterministically without escaping multilingual labels."""

        return canonical_text(self.to_dict())

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EpisodeAnnotation:
        if not isinstance(raw, Mapping):
            raise ValueError("episode annotation must be a mapping")
        _require_exact_fields(
            raw,
            required={"episode_index", "fps", "num_frames", "time_ref", "tracks"},
            model_name="episode annotation",
        )
        time_ref = raw["time_ref"]
        tracks = raw["tracks"]
        if not isinstance(time_ref, Mapping):
            raise ValueError("annotation time_ref must be a mapping")
        if not isinstance(tracks, list) or any(not isinstance(item, Mapping) for item in tracks):
            raise ValueError("annotation tracks must be a list of mappings")
        return cls(
            episode_index=_require_non_negative_integer(raw["episode_index"], "episode_index"),
            fps=cast(int | float, raw["fps"]),
            num_frames=_require_non_negative_integer(raw["num_frames"], "num_frames"),
            time_ref=AnnotationTimeRef.from_dict(time_ref),
            tracks=tuple(AnnotationTrack.from_dict(item) for item in tracks),
        )

    @classmethod
    def from_json(cls, payload: str) -> EpisodeAnnotation:
        try:
            raw = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ValueError("episode annotation must be valid JSON") from error
        if not isinstance(raw, Mapping):
            raise ValueError("episode annotation JSON must contain an object")
        return cls.from_dict(raw)
