"""Schema-preserving Recipe overrides shared by application adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError


def apply_overrides(
    document: Mapping[str, Any],
    overrides: Sequence[str],
) -> dict[str, Any]:
    """Apply ``key=value`` updates without creating new schema paths."""

    updated = deepcopy(dict(document))
    for override in overrides:
        path, value = parse_override(override)
        _set_existing_path(updated, path, value)
    return updated


def parse_override(override: str) -> tuple[tuple[str, ...], Any]:
    """Parse one dotted path and YAML scalar/collection value."""

    if not isinstance(override, str) or "=" not in override:
        raise ConfigurationError("--set values must use key=value syntax")
    raw_path, raw_value = override.split("=", 1)
    path = tuple(part.strip() for part in raw_path.split("."))
    if not path or any(not part for part in path):
        raise ConfigurationError("--set paths must contain non-empty dot-separated segments")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as error:
        raise ConfigurationError(f"invalid YAML value for --set {raw_path!r}: {error}") from error
    return path, value


def _set_existing_path(document: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current: Any = document
    traversed: list[str] = []
    for segment in path[:-1]:
        traversed.append(segment)
        current = _get_child(current, segment, full_path=".".join(path), traversed=traversed)

    final = path[-1]
    if isinstance(current, dict):
        if final not in current:
            raise ConfigurationError(f"unknown --set path: {'.'.join(path)}")
        current[final] = value
        return
    if isinstance(current, list):
        index = _parse_list_index(final, path)
        if index >= len(current):
            raise ConfigurationError(f"unknown --set path: {'.'.join(path)}")
        current[index] = value
        return
    raise ConfigurationError(f"--set path does not address a schema field: {'.'.join(path)}")


def _get_child(
    current: Any,
    segment: str,
    *,
    full_path: str,
    traversed: list[str],
) -> Any:
    if isinstance(current, dict):
        if segment not in current:
            raise ConfigurationError(f"unknown --set path: {full_path}")
        return current[segment]
    if isinstance(current, list):
        index = _parse_list_index(segment, tuple(traversed))
        if index >= len(current):
            raise ConfigurationError(f"unknown --set path: {full_path}")
        return current[index]
    raise ConfigurationError(f"--set path does not address a schema field: {full_path}")


def _parse_list_index(segment: str, path: tuple[str, ...]) -> int:
    try:
        index = int(segment)
    except ValueError as error:
        raise ConfigurationError(
            f"--set list path segment must be a non-negative index: {'.'.join(path)}"
        ) from error
    if index < 0 or str(index) != segment:
        raise ConfigurationError(
            f"--set list path segment must be a non-negative index: {'.'.join(path)}"
        )
    return index


__all__ = ["apply_overrides", "parse_override"]
