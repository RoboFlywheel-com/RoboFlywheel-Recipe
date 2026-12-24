"""Canonical identities and explicit field semantics shared by producers/consumers."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from recipe.common.core.errors import ConfigurationError


def canonical_text(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_bytes(value: object) -> bytes:
    return canonical_text(value).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def mapping(value: object, label: str, *, keys: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise ConfigurationError(f"{label} must be a string-keyed mapping")
    result = dict(value)
    if keys is not None and set(result) - keys:
        raise ConfigurationError(f"{label}: unknown fields {sorted(set(result) - keys)}")
    return result


def sequence(value: object, label: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ConfigurationError(f"{label} must be a nonempty sequence")
    return list(value)


def text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ConfigurationError(f"{label} must be a nonempty trimmed string")
    return value


def finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{label} must be a finite number")
    return float(value)
