"""Read validated dataset semantic metadata inside Episode operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import EpisodeDataError
from recipe.govern.stages.semantic_mapping import motion_indices

_RESULT_KEY = "dataset_semantic_parsing"
_VIDEO_VIEW_FIELDS = ("main_video_view", "wrist_video_view", "other_video_view")


def dataset_semantics(episode: Episode) -> Mapping[str, Any] | None:
    results = episode.metadata.get("dataset_operator_results")
    if results is None:
        return None
    if not isinstance(results, Mapping):
        raise EpisodeDataError("dataset_operator_results must be a mapping")
    semantics = results.get(_RESULT_KEY)
    if semantics is None:
        return None
    if not isinstance(semantics, Mapping):
        raise EpisodeDataError(f"{_RESULT_KEY} result must be a mapping")
    return semantics


def resolve_source_name(episode: Episode, source_name: str) -> str:
    mapping = episode.metadata.get("source_to_episode_fields", {})
    if not isinstance(mapping, Mapping):
        raise EpisodeDataError("source_to_episode_fields must be a mapping")
    resolved = mapping.get(source_name, source_name)
    if not isinstance(resolved, str) or not resolved:
        raise EpisodeDataError("source_to_episode_fields values must be non-empty strings")
    return resolved


def semantic_groups(episode: Episode, name: str) -> tuple[Mapping[str, Any], ...]:
    semantics = dataset_semantics(episode)
    if semantics is None or name not in semantics:
        return ()
    value = semantics[name]
    if isinstance(value, Mapping):
        return (value,)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(item, Mapping) for item in value)
    ):
        raise EpisodeDataError(f"dataset semantic field {name!r} must contain objects")
    return tuple(value)


def semantic_indices(
    episode: Episode,
    *,
    role: str,
    field: str,
) -> tuple[int, ...] | None:
    semantics = dataset_semantics(episode)
    if semantics is None:
        return None
    mapping = episode.metadata.get("source_to_episode_fields", {})
    if not isinstance(mapping, Mapping):
        raise EpisodeDataError("source_to_episode_fields must be a mapping")
    try:
        return motion_indices(semantics, role=role, field=field, source_to_field=mapping)
    except ValueError as error:
        raise EpisodeDataError(str(error)) from error


def _video_views(episode: Episode) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    semantics = dataset_semantics(episode)
    if semantics is None:
        return ()
    views = []
    for field in _VIDEO_VIEW_FIELDS:
        for view in semantic_groups(episode, field):
            key = view.get("key_name")
            if not isinstance(key, str) or not key:
                raise EpisodeDataError(f"dataset semantic field {field!r} has invalid key_name")
            views.append((field, {**view, "key_name": resolve_source_name(episode, key)}))
    return tuple(views)


def semantic_streams(episode: Episode, role: str) -> tuple[str, ...]:
    if role not in ("main", "fisheye"):
        raise ValueError(f"unsupported semantic video role {role!r}")
    views = _video_views(episode)
    return tuple(
        dict.fromkeys(
            view["key_name"]
            for field, view in views
            if (field == "main_video_view" if role == "main" else view.get("distort") == "fisheye")
            and view["key_name"] in episode.media
        )
    )


def semantic_camera_roles(episode: Episode, stream: str) -> tuple[str, ...]:
    views = [(field, view) for field, view in _video_views(episode) if view["key_name"] == stream]
    return tuple(
        role
        for role, applies in (
            ("main", any(field == "main_video_view" for field, _ in views)),
            ("depth", any(view.get("type") == "depth" for _, view in views)),
            ("fisheye", any(view.get("distort") == "fisheye" for _, view in views)),
            ("tactile", any(view.get("type") == "tactile" for _, view in views)),
        )
        if applies
    )
