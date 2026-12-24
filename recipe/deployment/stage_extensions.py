"""Author file submissions and effective content references for trusted Stages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.errors import ConfigurationError
from recipe.stage_extensions import StageExtensionFile


@dataclass(frozen=True, slots=True)
class StageExtensionsConfig:
    files: tuple[StageExtensionFile, ...] = ()
    bundles: tuple[Mapping[str, object], ...] = ()

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, object], *, effective: bool = False
    ) -> StageExtensionsConfig:
        key = "bundles" if effective else "files"
        if (
            set(raw) != {"contract_version", key}
            or type(raw.get("contract_version")) is not int
            or raw["contract_version"] != 1
        ):
            raise ConfigurationError(
                f"runtime.stage_extensions requires contract_version: 1 and {key}"
            )
        values = raw[key]
        if not isinstance(values, list) or not values:
            raise ConfigurationError(f"runtime.stage_extensions.{key} must be a non-empty list")
        if effective:
            if any(not isinstance(value, Mapping) for value in values):
                raise ConfigurationError("stage extension bundle references must be mappings")
            return cls(bundles=tuple(dict(value) for value in values))
        files = []
        for value in values:
            if (
                not isinstance(value, Mapping)
                or set(value) - {"path", "sha256"}
                or not isinstance(value.get("path"), str)
                or not value["path"].strip()
            ):
                raise ConfigurationError("stage extension file requires path and optional sha256")
            sha = value.get("sha256")
            if sha is not None and (
                not isinstance(sha, str)
                or len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)
            ):
                raise ConfigurationError(
                    "stage extension sha256 must be 64 lowercase hex characters"
                )
            files.append(StageExtensionFile(Path(value["path"]), sha))
        return cls(files=tuple(files))

    def to_dict(self, *, effective: bool = False) -> dict[str, object]:
        if effective:
            return {"contract_version": 1, "bundles": [dict(ref) for ref in self.bundles]}
        return {
            "contract_version": 1,
            "files": [
                {
                    "path": str(item.path),
                    **({"sha256": item.sha256} if item.sha256 is not None else {}),
                }
                for item in self.files
            ],
        }
