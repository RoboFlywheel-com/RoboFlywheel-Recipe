"""Read-side helpers for episode-level and frame-scoped annotation rows.

The annotation sidecar carries three tracks produced by VLM operators:

* ``subtask`` -- ``kind="segment"`` rows whose ``sample_start``/``sample_end``
  ranges partition the episode.
* ``caption`` -- one ``kind="episode"`` row covering the whole video.
* ``tagging`` -- one ``kind="episode"`` row carrying taxonomy tags.

Querying with a frame selects the subtask segment containing that frame;
querying without a frame selects the whole-video caption. Tagging is selected
explicitly with ``track="tagging"``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from recipe.govern.governance.annotation.errors import AnnotationSchemaError
from recipe.govern.governance.annotation.materialization import AnnotationRow

_SUBTASK_TRACK = "subtask"
_CAPTION_TRACK = "caption"
_TAGGING_TRACK = "tagging"


@dataclass(frozen=True, slots=True)
class AnnotationMatch:
    """One selected annotation row with its decoded track metadata."""

    row: AnnotationRow
    track_kind: str
    track_name: str
    metadata: Mapping[str, Any]
    label: Mapping[str, Any]
    tags: Mapping[str, Any]


def annotation_track(row: AnnotationRow) -> tuple[str, str] | None:
    """Return ``(kind, name)`` for a derived row, or null for explanation rows."""

    annotation = _annotation_metadata(row)
    if annotation is None:
        return None
    track = annotation.get("track")
    if not isinstance(track, Mapping):
        return None
    kind = track.get("kind")
    name = track.get("name")
    if not isinstance(kind, str) or not isinstance(name, str):
        return None
    return kind, name


def query_episode_annotations(
    rows: Iterable[AnnotationRow],
    *,
    parent_episode_uid: str,
    frame: int | None = None,
    track: str | None = None,
) -> tuple[AnnotationMatch, ...]:
    """Select annotation rows for one parent Episode.

    Args:
        rows: Annotation rows, typically from ``iter_annotation_file``.
        parent_episode_uid: Parent Episode to select.
        frame: Source frame number. When provided, only segment rows whose
            half-open ``[sample_start, sample_end)`` range contains the frame
            match; the default track is then ``subtask``.
        track: Explicit track name. When omitted, a frame query defaults to
            ``subtask`` and a whole-episode query defaults to ``caption``.
            Use ``"tagging"`` for taxonomy tags.

    Returns:
        Matching rows in file order. A frame inside no subtask segment, or a
        missing track, yields an empty tuple.
    """

    if not isinstance(parent_episode_uid, str) or not parent_episode_uid.strip():
        raise ValueError("parent_episode_uid must be a non-empty string")
    if frame is not None and (not isinstance(frame, int) or isinstance(frame, bool) or frame < 0):
        raise ValueError("frame must be a non-negative integer or null")
    if track is not None and (not isinstance(track, str) or not track.strip()):
        raise ValueError("track must be a non-empty string or null")
    selected_track = (
        track if track is not None else (_SUBTASK_TRACK if frame is not None else _CAPTION_TRACK)
    )

    matches: list[AnnotationMatch] = []
    for row in rows:
        if not isinstance(row, AnnotationRow):
            raise AnnotationSchemaError("rows must contain AnnotationRow values")
        if row.parent_episode_uid != parent_episode_uid or row.empty_reason is not None:
            continue
        annotation = _annotation_metadata(row)
        track_info = annotation_track(row)
        if annotation is None or track_info is None:
            continue
        kind, name = track_info
        if name != selected_track:
            continue
        if frame is not None and not _covers_frame(row, frame):
            continue
        label = annotation.get("label")
        tags = annotation.get("tags")
        matches.append(
            AnnotationMatch(
                row=row,
                track_kind=kind,
                track_name=name,
                metadata=annotation,
                label=dict(label) if isinstance(label, Mapping) else {},
                tags=dict(tags) if isinstance(tags, Mapping) else {},
            )
        )
    return tuple(matches)


def query_caption(
    rows: Iterable[AnnotationRow], *, parent_episode_uid: str
) -> AnnotationMatch | None:
    """Return the whole-video caption row for one parent Episode."""

    matches = query_episode_annotations(
        rows, parent_episode_uid=parent_episode_uid, track=_CAPTION_TRACK
    )
    return matches[0] if matches else None


def query_tagging(
    rows: Iterable[AnnotationRow], *, parent_episode_uid: str
) -> AnnotationMatch | None:
    """Return the taxonomy tagging row for one parent Episode."""

    matches = query_episode_annotations(
        rows, parent_episode_uid=parent_episode_uid, track=_TAGGING_TRACK
    )
    return matches[0] if matches else None


def query_segment(
    rows: Iterable[AnnotationRow], *, parent_episode_uid: str, frame: int
) -> AnnotationMatch | None:
    """Return the subtask segment containing one source frame."""

    matches = query_episode_annotations(
        rows,
        parent_episode_uid=parent_episode_uid,
        frame=frame,
        track=_SUBTASK_TRACK,
    )
    return matches[0] if matches else None


def _covers_frame(row: AnnotationRow, frame: int) -> bool:
    start = row.sample_start
    end = row.sample_end
    return start is not None and end is not None and start <= frame < end


def _annotation_metadata(row: AnnotationRow) -> Mapping[str, Any] | None:
    metadata_patch = row.payload.get("metadata_patch")
    if not isinstance(metadata_patch, Mapping):
        return None
    annotation = metadata_patch.get("annotation")
    if not isinstance(annotation, Mapping):
        return None
    track = annotation.get("track")
    if not isinstance(track, Mapping):
        return None
    if not isinstance(track.get("kind"), str) or not isinstance(track.get("name"), str):
        return None
    return annotation
