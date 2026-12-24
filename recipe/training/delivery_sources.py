"""Source coverage shared by Training receipts and their portable readers."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

_EMPTY_FIELDS = ("source_id", "weight", "episode_count", "selection_digest", "govern_digest")
_EMPTY_SELECTION = hashlib.sha256(b"").hexdigest()


def empty_source_record(source: Mapping[str, Any]) -> dict[str, Any]:
    """Retain the Mix evidence for an empty selection without any library references."""
    return {key: source[key] for key in _EMPTY_FIELDS}


def validate_delivery_sources(
    receipt: Mapping[str, Any], *, mix_sources: Sequence[Mapping[str, Any]] | None = None
) -> None:
    active = receipt["sources"]
    empty = receipt.get("empty_sources", [])
    if not isinstance(empty, list) or not active:
        raise ValueError("invalid training delivery source lists")
    for entry in empty:
        if (
            not isinstance(entry, dict)
            or entry.keys() != set(_EMPTY_FIELDS)
            or not isinstance(entry["source_id"], str)
            or entry["weight"] not in ("0", "-0")
            or type(entry["episode_count"]) is not int
            or entry["episode_count"] != 0
            or entry["selection_digest"] != _EMPTY_SELECTION
            or not isinstance(entry["govern_digest"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["govern_digest"])
        ):
            raise ValueError("invalid empty training source")
    source_ids = [s["source_id"] for s in active] + [s["source_id"] for s in empty]
    if len(source_ids) != len(set(source_ids)) or set(source_ids) != set(
        receipt["config"]["bindings"]
    ):
        raise ValueError("training sample source bindings differ from config")
    if mix_sources is not None and empty != [
        empty_source_record(s) for s in mix_sources if s["episode_count"] == 0
    ]:
        raise ValueError("empty training sources differ from committed Mix")
