"""Canonical manifest models for sharded Governance publication."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from recipe.common.core.contracts import canonical_text
from recipe.govern.governance.errors import GovernanceSchemaError
from recipe.govern.governance.schema import GovernanceFormat, validate_governance_run_id

GOVERNANCE_SHARD_MANIFEST_SCHEMA_VERSION = "2"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class GovernancePart:
    path: str
    row_count: int
    size_bytes: int
    sha256: str
    min_episode_index: int
    max_episode_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise GovernanceSchemaError("Governance shard part path must be non-empty")
        _require_int(self.row_count, name="row_count", minimum=1)
        _require_int(self.size_bytes, name="size_bytes", minimum=1)
        _require_int(self.min_episode_index, name="min_episode_index", minimum=0)
        _require_int(self.max_episode_index, name="max_episode_index", minimum=0)
        if self.min_episode_index > self.max_episode_index:
            raise GovernanceSchemaError(
                "Governance shard part min_episode_index exceeds max_episode_index"
            )
        if not isinstance(self.sha256, str) or _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise GovernanceSchemaError(
                "Governance shard part sha256 must be 64 lowercase hexadecimal characters"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_episode_index": self.max_episode_index,
            "min_episode_index": self.min_episode_index,
            "path": self.path,
            "row_count": self.row_count,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class GovernanceShardManifest:
    dataset_id: str
    run_id: str
    storage_format: GovernanceFormat
    row_count_total: int
    parts: tuple[GovernancePart, ...]
    commit_digest: str
    schema_version: str = GOVERNANCE_SHARD_MANIFEST_SCHEMA_VERSION

    @classmethod
    def create(
        cls,
        *,
        dataset_id: str,
        run_id: str,
        storage_format: GovernanceFormat,
        row_count_total: int,
        parts: tuple[GovernancePart, ...],
    ) -> GovernanceShardManifest:
        body = _manifest_body(
            dataset_id=dataset_id,
            run_id=run_id,
            storage_format=storage_format,
            row_count_total=row_count_total,
            parts=parts,
        )
        digest = hashlib.sha256(canonical_text(body).encode("utf-8")).hexdigest()
        return cls(dataset_id, run_id, storage_format, row_count_total, parts, digest)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise GovernanceSchemaError("Governance shard manifest dataset_id must be non-empty")
        try:
            validate_governance_run_id(self.run_id)
        except GovernanceSchemaError:
            raise
        except (TypeError, ValueError) as error:
            raise GovernanceSchemaError("invalid Governance shard manifest run_id") from error
        if not isinstance(self.storage_format, GovernanceFormat):
            raise GovernanceSchemaError("invalid Governance shard manifest format")
        _require_int(self.row_count_total, name="row_count_total", minimum=1)
        if not isinstance(self.parts, tuple) or not self.parts:
            raise GovernanceSchemaError("Governance shard manifest parts must be non-empty")
        if any(not isinstance(part, GovernancePart) for part in self.parts):
            raise GovernanceSchemaError("Governance shard manifest contains an invalid part")
        if self.schema_version != GOVERNANCE_SHARD_MANIFEST_SCHEMA_VERSION:
            raise GovernanceSchemaError(
                f"unsupported Governance shard manifest schema_version {self.schema_version!r}"
            )
        if (
            not isinstance(self.commit_digest, str)
            or _SHA256_PATTERN.fullmatch(self.commit_digest) is None
        ):
            raise GovernanceSchemaError(
                "Governance shard manifest commit_digest must be 64 lowercase "
                "hexadecimal characters"
            )
        if self.row_count_total != sum(part.row_count for part in self.parts):
            raise GovernanceSchemaError("Governance shard manifest row count is inconsistent")
        expected = hashlib.sha256(
            canonical_text(
                _manifest_body(
                    dataset_id=self.dataset_id,
                    run_id=self.run_id,
                    storage_format=self.storage_format,
                    row_count_total=self.row_count_total,
                    parts=self.parts,
                )
            ).encode("utf-8")
        ).hexdigest()
        if self.commit_digest != expected:
            raise GovernanceSchemaError("Governance shard manifest commit digest is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            **_manifest_body(
                dataset_id=self.dataset_id,
                run_id=self.run_id,
                storage_format=self.storage_format,
                row_count_total=self.row_count_total,
                parts=self.parts,
            ),
            "commit_digest": self.commit_digest,
        }

    def to_bytes(self) -> bytes:
        return (canonical_text(self.to_dict()) + "\n").encode("utf-8")

    @classmethod
    def from_bytes(cls, payload: bytes) -> GovernanceShardManifest:
        try:
            raw = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GovernanceSchemaError("invalid Governance shard manifest JSON") from error
        expected = {
            "commit_digest",
            "dataset_id",
            "format",
            "parts",
            "row_count_total",
            "run_id",
            "schema_version",
        }
        if not isinstance(raw, dict) or set(raw) != expected:
            raise GovernanceSchemaError("invalid Governance shard manifest fields")
        dataset_id = _require_string(raw["dataset_id"], name="dataset_id")
        run_id = _require_string(raw["run_id"], name="run_id")
        storage_format_raw = _require_string(raw["format"], name="format")
        commit_digest = _require_string(raw["commit_digest"], name="commit_digest")
        schema_version = _require_string(raw["schema_version"], name="schema_version")
        row_count_total = _require_int(raw["row_count_total"], name="row_count_total", minimum=1)
        parts_raw = raw["parts"]
        if not isinstance(parts_raw, list) or not parts_raw:
            raise GovernanceSchemaError("Governance shard manifest parts must be a non-empty list")
        parts = []
        for item in parts_raw:
            if not isinstance(item, dict) or set(item) != {
                "max_episode_index",
                "min_episode_index",
                "path",
                "row_count",
                "sha256",
                "size_bytes",
            }:
                raise GovernanceSchemaError("invalid Governance shard part fields")
            parts.append(
                GovernancePart(
                    path=_require_string(item["path"], name="part.path"),
                    row_count=_require_int(item["row_count"], name="part.row_count", minimum=1),
                    size_bytes=_require_int(item["size_bytes"], name="part.size_bytes", minimum=1),
                    sha256=_require_string(item["sha256"], name="part.sha256"),
                    min_episode_index=_require_int(
                        item["min_episode_index"], name="part.min_episode_index", minimum=0
                    ),
                    max_episode_index=_require_int(
                        item["max_episode_index"], name="part.max_episode_index", minimum=0
                    ),
                )
            )
        try:
            storage_format = GovernanceFormat(storage_format_raw)
        except ValueError as error:
            raise GovernanceSchemaError("invalid Governance shard manifest format") from error
        return cls(
            dataset_id=dataset_id,
            run_id=run_id,
            storage_format=storage_format,
            row_count_total=row_count_total,
            parts=tuple(parts),
            commit_digest=commit_digest,
            schema_version=schema_version,
        )


def _manifest_body(
    *,
    dataset_id: str,
    run_id: str,
    storage_format: GovernanceFormat,
    row_count_total: int,
    parts: tuple[GovernancePart, ...],
) -> dict[str, object]:
    return {
        "dataset_id": dataset_id,
        "format": storage_format.value,
        "parts": [part.to_dict() for part in parts],
        "row_count_total": row_count_total,
        "run_id": run_id,
        "schema_version": GOVERNANCE_SHARD_MANIFEST_SCHEMA_VERSION,
    }


def _require_string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GovernanceSchemaError(f"Governance shard manifest {name} must be non-empty")
    return value


def _require_int(value: object, *, name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise GovernanceSchemaError(
            f"Governance shard manifest {name} must be a {qualifier} integer"
        )
    return value
