"""Explicit, frozen bindings for the optional Track4World worker runtime."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core.contracts import mapping, text

IDENTITY_KEYS = (
    "source_commit",
    "checkpoint_revision",
    "da3_revision",
    "source_sha256",
    "weights_sha256",
    "da3_config_sha256",
    "da3_weights_sha256",
    "convnext_weights_sha256",
)


@dataclass(frozen=True)
class Track4WorldRuntime:
    repository_root: str
    checkpoint_path: str
    hf_home: str
    torch_home: str
    identity: Mapping[str, str]

    @classmethod
    def from_dict(cls, raw: object) -> Track4WorldRuntime:
        value = mapping(
            raw,
            "deployment.track4world",
            keys={
                "repository_root",
                "checkpoint_path",
                "hf_home",
                "torch_home",
                "identity",
            },
        )
        paths = {}
        for name in ("repository_root", "checkpoint_path", "hf_home", "torch_home"):
            path = text(value.get(name), f"track4world.{name}")
            if not Path(path).is_absolute():
                raise ValueError(f"track4world.{name} must be an absolute worker path")
            paths[name] = path
        identity = mapping(value.get("identity"), "track4world.identity", keys=set(IDENTITY_KEYS))
        for name in IDENTITY_KEYS:
            length = 64 if name.endswith("sha256") else 40
            if not isinstance(identity.get(name), str) or not re.fullmatch(
                "[0-9a-f]{" + str(length) + "}", identity[name]
            ):
                raise ValueError(f"track4world.identity.{name} must be a full hex digest")
        return cls(**paths, identity=dict(identity))

    def to_dict(self) -> dict[str, Any]:
        return {
            "repository_root": self.repository_root,
            "checkpoint_path": self.checkpoint_path,
            "hf_home": self.hf_home,
            "torch_home": self.torch_home,
            "identity": dict(self.identity),
        }
