"""Deployment-owned placement and bounded I/O for multi-pass Task state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.errors import ConfigurationError

MULTIPASS_STORAGE_ENVIRONMENT = {
    "local_root": "EC_MULTIPASS_LOCAL_ROOT",
    "nas_root": "EC_MULTIPASS_NAS_ROOT",
    "local_max_bytes": "EC_MULTIPASS_LOCAL_MAX_BYTES",
    "reserve_free_bytes": "EC_MULTIPASS_RESERVE_FREE_BYTES",
    "read_batch_rows": "EC_MULTIPASS_READ_BATCH_ROWS",
}


def validate_multipass_schedule(value: object) -> str:
    """Validate the cross-Dataset scheduling boundary before execution starts."""
    if not isinstance(value, str) or value not in ("dataset", "all_pass1"):
        raise ConfigurationError("runtime.multipass_schedule must be dataset or all_pass1")
    return value


@dataclass(frozen=True, slots=True)
class MultiPassStorageConfig:
    """Physical policy consumed only by the multi-pass Driver state owner."""

    local_root: Path | None = None
    nas_root: Path | None = None
    local_max_bytes: int | None = None
    reserve_free_bytes: int = 0
    read_batch_rows: int | None = None

    def __post_init__(self) -> None:
        for name in ("local_root", "nas_root"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, (str, Path)) or "://" in str(value) or "\0" in str(value):
                raise ConfigurationError(
                    f"runtime.multipass_state.{name} must be an absolute POSIX path"
                )
            path = Path(value)
            if not path.is_absolute():
                raise ConfigurationError(
                    f"runtime.multipass_state.{name} must be an absolute POSIX path"
                )
            object.__setattr__(self, name, path.resolve(strict=False))
        for name in ("local_max_bytes", "reserve_free_bytes", "read_batch_rows"):
            value = getattr(self, name)
            if name in {"local_max_bytes", "read_batch_rows"} and value is None:
                continue
            minimum = 0 if name == "reserve_free_bytes" else 1
            if type(value) is not int or value < minimum:
                qualifier = "non-negative" if minimum == 0 else "positive"
                raise ConfigurationError(
                    f"runtime.multipass_state.{name} must be a {qualifier} integer"
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "local_root": None if self.local_root is None else str(self.local_root),
            "nas_root": None if self.nas_root is None else str(self.nas_root),
            "local_max_bytes": self.local_max_bytes,
            "reserve_free_bytes": self.reserve_free_bytes,
            "read_batch_rows": self.read_batch_rows,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MultiPassStorageConfig:
        if not isinstance(raw, Mapping) or any(not isinstance(key, str) for key in raw):
            raise ConfigurationError("runtime.multipass_state must be a mapping with string keys")
        unknown = set(raw) - set(MULTIPASS_STORAGE_ENVIRONMENT)
        if unknown:
            raise ConfigurationError(
                "runtime.multipass_state has unknown fields: " + ", ".join(sorted(unknown))
            )
        return cls(**dict(raw))  # type: ignore[arg-type]

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> MultiPassStorageConfig:
        values: dict[str, object] = {}
        for field, name in MULTIPASS_STORAGE_ENVIRONMENT.items():
            if name not in environment:
                continue
            value = environment[name]
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{name} must not be empty")
            if field.endswith("root"):
                values[field] = value
            else:
                try:
                    values[field] = int(value)
                except ValueError as error:
                    raise ConfigurationError(f"{name} must be an integer") from error
        return cls.from_dict(values)
