"""Actual serialized source-Task boundary and internally bound Ray spill path."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from recipe.common.core.errors import ConfigurationError, ContractError

DEFAULT_MAX_SERIALIZED_TASK_MIB = 256


@dataclass(frozen=True, slots=True)
class ExecutionMemoryProfile:
    max_serialized_task_bytes: int = DEFAULT_MAX_SERIALIZED_TASK_MIB * 1024 * 1024
    ray_spill_directory: Path | None = None

    def __post_init__(self) -> None:
        value = self.max_serialized_task_bytes
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigurationError("max_serialized_task_bytes must be a positive integer")
        if self.ray_spill_directory is not None:
            path = Path(self.ray_spill_directory).expanduser()
            if not path.is_absolute():
                raise ConfigurationError("internally bound ray_spill_directory must be absolute")
            object.__setattr__(self, "ray_spill_directory", path.resolve(strict=False))

    def validate_serialized_task(self, payload: bytes, *, task_id: str, run_id: str | None) -> None:
        if len(payload) > self.max_serialized_task_bytes:
            raise ContractError(
                f"serialized source Task exceeds limit: run_id={run_id} task_id={task_id} "
                f"task_bytes={len(payload)} limit_bytes={self.max_serialized_task_bytes}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_serialized_task_bytes": self.max_serialized_task_bytes,
            "ray_spill_directory": None
            if self.ray_spill_directory is None
            else str(self.ray_spill_directory),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ExecutionMemoryProfile:
        if set(raw) - {"max_serialized_task_bytes", "ray_spill_directory"}:
            raise ConfigurationError("effective memory contains retired or unknown fields")
        spill = raw.get("ray_spill_directory")
        if spill is not None and not isinstance(spill, str):
            raise ConfigurationError("ray_spill_directory must be a string or null")
        return cls(
            max_serialized_task_bytes=cast(
                int,
                raw.get("max_serialized_task_bytes", DEFAULT_MAX_SERIALIZED_TASK_MIB * 1024 * 1024),
            ),
            ray_spill_directory=None if spill is None else Path(spill),
        )
