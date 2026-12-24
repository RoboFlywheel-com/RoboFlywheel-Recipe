"""Static sample contracts; importing this module never starts Ray or performs I/O."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from recipe.common.core.contracts import mapping, sequence, text
from recipe.common.core.errors import ConfigurationError

RFW_FORMAT = "aligned_pretrain_pad256_jpeg90_h50_v1"
RFW_POSE = "absolute_base_tcp_m_wxyz_gripper_0open_1closed"


@dataclass(frozen=True, slots=True)
class TrainingSampleSpec:
    use: str
    format: str
    image_size: int
    action_horizon: int
    jpeg_quality: int
    bindings: Mapping[str, Mapping[str, Any]]
    trace: Mapping[str, Any] | None = None

    @classmethod
    def from_dict(cls, raw: object) -> TrainingSampleSpec:
        spec = mapping(
            raw,
            "training_samples",
            keys={
                "use",
                "format",
                "image_size",
                "action_horizon",
                "jpeg_quality",
                "bindings",
                "trace",
            },
        )
        use = text(spec.get("use"), "training_samples.use")
        rfw = spec.get("format") == RFW_FORMAT
        if not rfw and spec.get("format") != "evo1_pickle_v1":
            raise ConfigurationError(
                f"training_samples.format must be evo1_pickle_v1 or {RFW_FORMAT}"
            )
        if rfw:
            fixed = {"image_size": 256, "action_horizon": 50, "jpeg_quality": 90}
            for key, expected in fixed.items():
                if spec.get(key, expected) != expected:
                    raise ConfigurationError(f"{RFW_FORMAT} fixes {key}={expected}")
            spec = {**fixed, **spec}
        for key in ("image_size", "action_horizon", "jpeg_quality"):
            if type(spec.get(key)) is not int or spec[key] <= 0:
                raise ConfigurationError(f"training_samples.{key} must be a positive integer")
        if spec["jpeg_quality"] > 100:
            raise ConfigurationError("training_samples.jpeg_quality must be <= 100")
        trace = spec.get("trace")
        if trace is not None:
            trace = mapping(trace, "training.trace", keys={"op"})
            if trace.get("op") != "track4world_trace":
                raise ConfigurationError("training.trace.op must be track4world_trace")
        bindings = {}
        for source, value in mapping(spec.get("bindings"), "training_samples.bindings").items():
            item = mapping(
                value,
                source,
                keys={
                    "state",
                    "action",
                    "views",
                    "dataset_key",
                    "action_space",
                    "view_aliases",
                    "action_delta",
                    "trace_view",
                }
                | (
                    {"pose_contract", "arm_key", "target_version", "text_source", "text_field"}
                    if rfw
                    else set()
                ),
            )
            for key in ("state", "action"):
                item[key] = text(item.get(key), f"{source}.{key}")
            views = [text(v, "view") for v in sequence(item.get("views"), "views")]
            if len(views) > 3 or len(set(views)) != len(views):
                raise ConfigurationError("sample views must contain 1 to 3 unique keys")
            dataset_key = text(item.get("dataset_key", source), "dataset_key")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset_key):
                raise ConfigurationError("dataset_key must be a safe single name")
            action_space = item.get("action_space", "unspecified")
            if action_space not in ("eef", "joint", "unspecified"):
                raise ConfigurationError("action_space must be eef, joint or unspecified")
            default_aliases = {v: v for v in views}
            if rfw:
                if item.get("pose_contract") != RFW_POSE or action_space not in (
                    "eef",
                    "unspecified",
                ):
                    raise ConfigurationError(f"RFW requires declared pose_contract {RFW_POSE}")
                if len(views) != 2 or item.get("action_delta") is not None:
                    raise ConfigurationError(
                        "RFW requires ordered main/wrist views and absolute actions"
                    )
                action_space = "eef"
                default_aliases = dict(zip(views, ("image_1", "image_2"), strict=True))
                if item.get("view_aliases", default_aliases) != default_aliases:
                    raise ConfigurationError(
                        "RFW view aliases must be image_1 (main), image_2 (wrist)"
                    )
                for field in ("target_version", "arm_key"):
                    item[field] = text(item.get(field), field)
                if item.get("text_source") not in ("episodes", "parquet"):
                    raise ConfigurationError("RFW requires text_source episodes or parquet")
                if item["text_source"] == "parquet":
                    item["text_field"] = text(item.get("text_field"), "text_field")
                elif "text_field" in item:
                    raise ConfigurationError("text_field requires parquet text_source")
                if trace and item.get("trace_view") != views[0]:
                    raise ConfigurationError("RFW trace_view must select the main camera")
            aliases = mapping(item.get("view_aliases", default_aliases), "view_aliases")
            if set(aliases) != set(views) or len(set(aliases.values())) != len(views):
                raise ConfigurationError("view_aliases must map every view to a unique name")
            aliases = {v: text(aliases[v], "view alias") for v in views}
            delta = item.get("action_delta")
            if delta is not None:
                delta = mapping(
                    delta, "action_delta", keys={"reference", "action_indices", "state_indices"}
                )
                if delta.get("reference") not in ("same_frame_state", "window_start_state"):
                    raise ConfigurationError(
                        "action_delta reference must be same_frame_state or window_start_state"
                    )
                for role in ("state", "action"):
                    indices = sequence(delta.get(role + "_indices"), role + "_indices")
                    if any(type(i) is not int or i < 0 for i in indices) or len(
                        set(indices)
                    ) != len(indices):
                        raise ConfigurationError("action_delta indices invalid or out of range")
                    delta[role + "_indices"] = indices
                if len(delta["state_indices"]) != len(delta["action_indices"]):
                    raise ConfigurationError("action_delta index lengths differ")
            if trace is not None:
                trace_view = text(item.get("trace_view"), f"{source}.trace_view")
                if trace_view not in views:
                    raise ConfigurationError("trace_view must be one of the training views")
                item["trace_view"] = trace_view
            elif "trace_view" in item:
                raise ConfigurationError("trace_view requires training.trace")
            bindings[source] = {
                **item,
                "views": views,
                "dataset_key": dataset_key,
                "action_space": action_space,
                "view_aliases": aliases,
                "action_delta": delta,
            }
        if not bindings:
            raise ConfigurationError("training_samples.bindings must not be empty")
        if len({b["dataset_key"] for b in bindings.values()}) != len(bindings):
            raise ConfigurationError("training_samples dataset_key must be unique")
        return cls(
            use,
            spec["format"],
            spec["image_size"],
            spec["action_horizon"],
            spec["jpeg_quality"],
            bindings,
            trace,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "use": self.use,
            **({"trace": dict(self.trace)} if self.trace is not None else {}),
            **self.encoding_dict(),
            "bindings": {key: dict(value) for key, value in self.bindings.items()},
        }

    def encoding_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "image_size": self.image_size,
            "action_horizon": self.action_horizon,
            "jpeg_quality": self.jpeg_quality,
            "bindings": {
                key: {field: item for field, item in value.items() if field != "trace_view"}
                for key, value in self.bindings.items()
            },
        }
