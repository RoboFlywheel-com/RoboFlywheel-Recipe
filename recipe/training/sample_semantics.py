"""Final sample field semantics, shared by statistics and encoded libraries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from recipe.common.core.contracts import digest
from recipe.govern.contracts import components


def sample_field_semantics(
    dataset: Mapping[str, Any],
    binding: Mapping[str, Any],
    role: str,
    *,
    action_horizon: int | None = None,
) -> dict[str, Any]:
    field = binding[role]
    source = dataset["fields"].get(field)
    if not source:
        raise ValueError(f"{role}: bound field is missing: {field}")
    encoding: dict[str, Any] = {"delta": None}
    delta = binding.get("action_delta") if role == "action" else None
    if delta is not None:
        state = dataset["fields"][binding["state"]]
        for ai, si in zip(delta["action_indices"], delta["state_indices"], strict=True):
            if ai >= len(source["components"]) or si >= len(state["components"]):
                raise ValueError("sample delta component out of range")
            if source["components"][ai]["unit"] != state["components"][si]["unit"]:
                raise ValueError("sample delta component units differ")
        encoding = {
            "delta": dict(delta),
            "reference_field": binding["state"],
            "reference_components": components(state["components"]),
            "reference_transform": state.get("transform_digest", "native"),
        }
        if delta["reference"] == "window_start_state":
            if type(action_horizon) is not int or action_horizon <= 0:
                raise ValueError("window_start_state requires a positive action_horizon")
            encoding["action_horizon"] = action_horizon
    return {
        "field": field,
        "components": components(source["components"]),
        "encoding": encoding,
        "transform_digests": [
            digest(
                {"field_transform": source.get("transform_digest", "native"), "encoding": encoding}
            )
        ],
    }
