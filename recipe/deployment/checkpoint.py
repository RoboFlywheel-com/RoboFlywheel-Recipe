"""Checkpoint configuration shared by Deployment and Govern runtime compilation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from recipe.common.checkpoint._paths import normalize_local_checkpoint_path
from recipe.common.checkpoint.limits import DEFAULT_LMDB_MAP_SIZE
from recipe.common.core.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    path: Path | None = None
    lmdb_map_size_bytes: int = DEFAULT_LMDB_MAP_SIZE
    result_protocol: str = "result-shard/v1"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.lmdb_map_size_bytes, int)
            or isinstance(self.lmdb_map_size_bytes, bool)
            or self.lmdb_map_size_bytes <= 0
        ):
            raise ValueError("lmdb_map_size_bytes must be a positive integer")
        if self.result_protocol != "result-shard/v1":
            raise ValueError("checkpoint result_protocol must be result-shard/v1")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> CheckpointConfig:
        """Compile explicitly supplied checkpoint environment settings."""

        return compile_checkpoint_config(environment)

    @property
    def enabled(self) -> bool:
        return self.path is not None


def validate_retired_runtime_environment(environment: Mapping[str, str]) -> None:
    """Reject removed policy knobs before either environment or frozen-plan binding."""
    retired = {
        "EC_CHECKPOINT_SNAPSHOT_URI",
        "EC_CHECKPOINT_SNAPSHOT_INTERVAL_SECONDS",
        "EC_CHECKPOINT_ACTOR_RESOURCE",
        "EC_CHECKPOINT_HEAD_IP",
        "EC_CHECKPOINT_RESULT_PROTOCOL",
    } & set(environment)
    if retired:
        raise ConfigurationError(f"retired checkpoint environment configuration: {sorted(retired)}")
    if "EC_CHECKPOINT_LMDB_MAP_SIZE_BYTES" in environment:
        raise ConfigurationError(
            "EC_CHECKPOINT_LMDB_MAP_SIZE_BYTES is retired; use runtime.checkpoint_lmdb_map_size_mib"
        )
    retired_evidence = {
        key
        for key in environment
        if key.startswith("EC_EVIDENCE_")
        and key not in {"EC_EVIDENCE_ENABLED", "EC_EVIDENCE_SAMPLE_SECONDS"}
    }
    if retired_evidence:
        raise ConfigurationError(f"retired Evidence settings: {sorted(retired_evidence)}")


def compile_checkpoint_config(
    environment: Mapping[str, str],
    *,
    path_override: str | Path | None = None,
) -> CheckpointConfig:
    raw_path: str | Path | None = path_override
    if raw_path is None:
        raw_path = environment.get("EC_CHECKPOINT_DIR")
    if isinstance(raw_path, str) and not raw_path.strip():
        raise ConfigurationError("EC_CHECKPOINT_DIR must not be empty")
    validate_retired_runtime_environment(environment)
    try:
        return CheckpointConfig(
            path=None if raw_path is None else normalize_local_checkpoint_path(raw_path),
            lmdb_map_size_bytes=DEFAULT_LMDB_MAP_SIZE,
        )
    except ValueError as error:
        raise ConfigurationError(str(error)) from error
