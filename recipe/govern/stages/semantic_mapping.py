"""Shared interpretation of validated dataset semantic selections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import EpisodeDataError

_MOTION_GROUPS = ("arm_joint", "ee_pose")


@dataclass(frozen=True, slots=True)
class MotionSide:
    """One robot side's motion components, keyed by source column name."""

    side: Any
    components: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class MotionSelection:
    """The semantic group and its per-side motion components for a Dataset."""

    group_name: str
    sides: tuple[MotionSide, ...]


def flat_indices(entry: Mapping[str, Any]) -> tuple[int, ...]:
    """Expand one validated semantic entry into row-major element indices."""

    shape = _shape(entry.get("shape"))
    index = entry.get("col_arr_idx")
    if isinstance(index, int) and not isinstance(index, bool) and shape == (1,) and index == 0:
        return (0,)
    slices: tuple[tuple[int, int], ...]
    if len(shape) == 1:
        slices = (_slice(index, shape[0]),)
    else:
        if not isinstance(index, Sequence) or isinstance(index, (str, bytes)):
            raise ValueError("semantic col_arr_idx must contain one slice per shape axis")
        if len(index) != len(shape):
            raise ValueError("semantic col_arr_idx dimensionality does not match shape")
        slices = tuple(_slice(axis, size) for axis, size in zip(index, shape, strict=True))
    return tuple(
        sum(coordinate * prod(shape[axis + 1 :]) for axis, coordinate in enumerate(point))
        for point in product(*(range(start, stop) for start, stop in slices))
    )


def motion_indices(
    semantics: Mapping[str, Any],
    *,
    role: str,
    field: str,
    source_to_field: Mapping[str, str] | None = None,
) -> tuple[int, ...] | None:
    """Select arm-joint dimensions, falling back to end-effector pose."""

    mapping = source_to_field or {}
    for name in _MOTION_GROUPS:
        selected: list[int] = []
        for group in _groups(semantics.get(name, []), name):
            for entry in _entries(group, role):
                source = entry.get("col_name")
                if not isinstance(source, str) or not source:
                    raise ValueError("dataset semantic column entry is missing col_name")
                if mapping.get(source, source) == field:
                    selected.extend(flat_indices(entry))
        if selected:
            return tuple(dict.fromkeys(selected))
    return None


def motion_sides(
    semantics: Mapping[str, Any],
    *,
    role: str = "action",
) -> MotionSelection | None:
    """Select arm-joint sides, falling back to end-effector pose.

    Unlike :func:`motion_indices`, components keep their source ``col_name``
    instead of an Episode field, so Dataset stages can read the Parquet columns
    a split ``action.*`` schema actually stores. Group and side order follow the
    validated semantics, which semantic parsing already normalizes left to right.
    """

    for name in _MOTION_GROUPS:
        sides: list[MotionSide] = []
        for group in _groups(semantics.get(name, []), name):
            components = _source_components(group, role)
            if components:
                sides.append(MotionSide(side=group.get("side"), components=components))
        if sides:
            return MotionSelection(group_name=name, sides=tuple(sides))
    return None


def _source_components(
    group: Mapping[str, Any],
    role: str,
) -> tuple[tuple[str, int], ...]:
    components: list[tuple[str, int]] = []
    for entry in _entries(group, role):
        source = entry.get("col_name")
        if not isinstance(source, str) or not source:
            raise ValueError("dataset semantic column entry is missing col_name")
        components.extend((source, index) for index in flat_indices(entry))
    return tuple(components)


def semantic_components(
    episode: Episode,
    group: Mapping[str, Any],
    role: str,
) -> tuple[tuple[str, int], ...]:
    """Resolve a group's entries to Episode fields and flattened indices."""

    mapping = episode.metadata.get("source_to_episode_fields", {})
    if not isinstance(mapping, Mapping):
        raise EpisodeDataError("source_to_episode_fields must be a mapping")
    components: list[tuple[str, int]] = []
    try:
        entries = _entries(group, role)
    except ValueError as error:
        raise EpisodeDataError(str(error)) from error
    for entry in entries:
        source = entry.get("col_name")
        if not isinstance(source, str) or not source:
            raise EpisodeDataError("dataset semantic column entry is missing col_name")
        field = mapping.get(source, source)
        if not isinstance(field, str) or not field:
            raise EpisodeDataError("source_to_episode_fields values must be non-empty strings")
        try:
            components.extend((field, index) for index in flat_indices(entry))
        except ValueError as error:
            raise EpisodeDataError(str(error)) from error
    return tuple(components)


def _shape(value: object) -> tuple[int, ...]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not value
        or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in value)
    ):
        raise ValueError("semantic shape must be a non-empty sequence of positive integers")
    return tuple(value)


def _slice(value: object, size: int) -> tuple[int, int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in value)
    ):
        raise ValueError("semantic col_arr_idx must be a [start, stop] slice")
    start, stop = value
    if not 0 <= start < stop <= size:
        raise ValueError("semantic col_arr_idx is outside shape")
    return start, stop


def _groups(value: object, name: str) -> tuple[Mapping[str, Any], ...]:
    if isinstance(value, Mapping):
        return (value,)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(item, Mapping) for item in value)
    ):
        raise ValueError(f"dataset semantic field {name!r} must contain objects")
    return tuple(value)


def _entries(group: Mapping[str, Any], role: str) -> tuple[Mapping[str, Any], ...]:
    value = group.get(role, [])
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(entry, Mapping) for entry in value)
    ):
        raise ValueError(f"dataset semantic field {role!r} must contain objects")
    entries: list[Mapping[str, Any]] = []
    for pair in value:
        if "pair_id" not in pair:
            raise ValueError("dataset semantic pair_id is required")
        pair_id = pair.get("pair_id")
        if pair_id is not None and (not isinstance(pair_id, str) or not pair_id):
            raise ValueError("dataset semantic pair_id must be a non-empty string")
        data = pair.get("data")
        if (
            not isinstance(data, Sequence)
            or isinstance(data, (str, bytes))
            or any(not isinstance(entry, Mapping) for entry in data)
        ):
            raise ValueError("dataset semantic pair data must contain column objects")
        entries.extend(data)
    return tuple(entries)
