"""Explicit field semantics in Govern data descriptions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from recipe.common.core.contracts import finite, mapping, sequence, text
from recipe.common.core.errors import ConfigurationError


def components(value: object) -> list[dict[str, str]]:
    result = []
    for item in sequence(value, "components"):
        spec = mapping(item, "component", keys={"name", "unit"})
        result.append({k: text(spec.get(k), f"component.{k}") for k in ("name", "unit")})
    if len({x["name"] for x in result}) != len(result):
        raise ConfigurationError("component names must be unique")
    return result


def vector(value: object, width: int, label: str) -> list[float]:
    result = [finite(x, label) for x in sequence(value, label)]
    if len(result) != width:
        raise ConfigurationError(f"{label} dimension {len(result)} != {width}")
    return result


def native_components(field: str, feature: Mapping[str, Any]) -> list[dict[str, str]]:
    """Preserve LeRobot vector names; grouped single-axis names are also valid v2.1."""
    width = math.prod(feature["shape"])
    names = feature.get("names")
    if isinstance(names, Mapping) and len(names) == 1:
        names = next(iter(names.values()))
    if (
        not isinstance(names, (list, tuple))
        or len(names) != width
        or not all(isinstance(n, str) for n in names)
    ):
        names = [f"{field}[{i}]" for i in range(width)]
    return [{"name": n, "unit": "unspecified"} for n in names]
