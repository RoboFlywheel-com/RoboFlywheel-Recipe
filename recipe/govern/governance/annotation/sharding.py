"""Canonical manifest contract for sharded annotation Parquet publications."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from recipe.common.core.contracts import canonical_text
from recipe.govern.governance.annotation.errors import AnnotationSchemaError
from recipe.govern.governance.annotation.materialization import (
    ANNOTATION_SCHEMA_VERSION,
    AnnotationFormat,
    validate_annotation_run_id,
)

ANNOTATION_SHARD_MANIFEST_SCHEMA_VERSION = "2"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class AnnotationPart:
    path: str
    row_count: int
    size_bytes: int
    sha256: str
    min_episode_index: int
    max_episode_index: int

    def __post_init__(self) -> None:
        _require_string(self.path, "part.path")
        _require_int(self.row_count, "part.row_count", minimum=1)
        _require_int(self.size_bytes, "part.size_bytes", minimum=1)
        _require_digest(self.sha256, "part.sha256")
        _require_int(self.min_episode_index, "part.min_episode_index", minimum=0)
        _require_int(self.max_episode_index, "part.max_episode_index", minimum=0)
        if self.min_episode_index > self.max_episode_index:
            raise AnnotationSchemaError(
                "annotation shard part min_episode_index exceeds max_episode_index"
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
class AnnotationShardManifest:
    dataset_id: str
    run_id: str
    row_count_total: int
    parts: tuple[AnnotationPart, ...]
    commit_digest: str
    storage_format: AnnotationFormat = AnnotationFormat.PARQUET
    annotation_schema_version: str = ANNOTATION_SCHEMA_VERSION
    schema_version: str = ANNOTATION_SHARD_MANIFEST_SCHEMA_VERSION

    @classmethod
    def create(
        cls,
        *,
        dataset_id: str,
        run_id: str,
        row_count_total: int,
        parts: tuple[AnnotationPart, ...],
    ) -> AnnotationShardManifest:
        body = _manifest_body(
            dataset_id=dataset_id,
            run_id=run_id,
            row_count_total=row_count_total,
            parts=parts,
        )
        return cls(
            dataset_id=dataset_id,
            run_id=run_id,
            row_count_total=row_count_total,
            parts=parts,
            commit_digest=hashlib.sha256(canonical_text(body).encode("utf-8")).hexdigest(),
        )

    def __post_init__(self) -> None:
        _require_string(self.dataset_id, "dataset_id")
        validate_annotation_run_id(self.run_id)
        _require_int(self.row_count_total, "row_count_total", minimum=1)
        _require_digest(self.commit_digest, "commit_digest")
        if self.storage_format is not AnnotationFormat.PARQUET:
            raise AnnotationSchemaError("annotation shard manifest format must be parquet")
        if self.annotation_schema_version != ANNOTATION_SCHEMA_VERSION:
            raise AnnotationSchemaError("unsupported annotation row schema version")
        if self.schema_version != ANNOTATION_SHARD_MANIFEST_SCHEMA_VERSION:
            raise AnnotationSchemaError("unsupported annotation shard manifest schema version")
        if not self.parts or any(not isinstance(part, AnnotationPart) for part in self.parts):
            raise AnnotationSchemaError("annotation shard manifest requires non-empty parts")
        if sum(part.row_count for part in self.parts) != self.row_count_total:
            raise AnnotationSchemaError("annotation shard manifest row counts do not reconcile")
        expected_paths = [
            f"meta/roboflywheel/annotations/{self.run_id}/part-{index:05d}.parquet"
            for index in range(len(self.parts))
        ]
        if [part.path for part in self.parts] != expected_paths:
            raise AnnotationSchemaError("annotation shard part paths are not canonical")
        for previous, current in zip(self.parts, self.parts[1:], strict=False):
            if previous.max_episode_index > current.min_episode_index:
                raise AnnotationSchemaError("annotation shard part episode ranges are not ordered")
        expected = hashlib.sha256(
            canonical_text(
                _manifest_body(
                    dataset_id=self.dataset_id,
                    run_id=self.run_id,
                    row_count_total=self.row_count_total,
                    parts=self.parts,
                )
            ).encode("utf-8")
        ).hexdigest()
        if self.commit_digest != expected:
            raise AnnotationSchemaError(
                "annotation shard manifest commit_digest differs from content"
            )

    def to_dict(self) -> dict[str, object]:
        body = _manifest_body(
            dataset_id=self.dataset_id,
            run_id=self.run_id,
            row_count_total=self.row_count_total,
            parts=self.parts,
        )
        return {**body, "commit_digest": self.commit_digest}

    def to_bytes(self) -> bytes:
        return (canonical_text(self.to_dict()) + "\n").encode("utf-8")

    @classmethod
    def from_bytes(cls, payload: bytes) -> AnnotationShardManifest:
        try:
            raw = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AnnotationSchemaError("invalid annotation shard manifest JSON") from error
        expected = {
            "annotation_schema_version",
            "commit_digest",
            "dataset_id",
            "format",
            "parts",
            "row_count_total",
            "run_id",
            "schema_version",
        }
        if not isinstance(raw, dict) or set(raw) != expected:
            raise AnnotationSchemaError("invalid annotation shard manifest fields")
        parts_raw = raw["parts"]
        if not isinstance(parts_raw, list) or not parts_raw:
            raise AnnotationSchemaError("annotation shard manifest parts must be a non-empty list")
        parts: list[AnnotationPart] = []
        for item in parts_raw:
            if not isinstance(item, dict) or set(item) != {
                "max_episode_index",
                "min_episode_index",
                "path",
                "row_count",
                "sha256",
                "size_bytes",
            }:
                raise AnnotationSchemaError("invalid annotation shard part fields")
            parts.append(
                AnnotationPart(
                    path=_require_string(item["path"], "part.path"),
                    row_count=_require_int(item["row_count"], "part.row_count", minimum=1),
                    size_bytes=_require_int(item["size_bytes"], "part.size_bytes", minimum=1),
                    sha256=_require_digest(item["sha256"], "part.sha256"),
                    min_episode_index=_require_int(
                        item["min_episode_index"], "part.min_episode_index", minimum=0
                    ),
                    max_episode_index=_require_int(
                        item["max_episode_index"], "part.max_episode_index", minimum=0
                    ),
                )
            )
        format_raw = _require_string(raw["format"], "format")
        try:
            storage_format = AnnotationFormat(format_raw)
        except ValueError as error:
            raise AnnotationSchemaError("invalid annotation shard manifest format") from error
        return cls(
            dataset_id=_require_string(raw["dataset_id"], "dataset_id"),
            run_id=_require_string(raw["run_id"], "run_id"),
            row_count_total=_require_int(raw["row_count_total"], "row_count_total", minimum=1),
            parts=tuple(parts),
            commit_digest=_require_digest(raw["commit_digest"], "commit_digest"),
            storage_format=storage_format,
            annotation_schema_version=_require_string(
                raw["annotation_schema_version"], "annotation_schema_version"
            ),
            schema_version=_require_string(raw["schema_version"], "schema_version"),
        )


def _manifest_body(
    *,
    dataset_id: str,
    run_id: str,
    row_count_total: int,
    parts: tuple[AnnotationPart, ...],
) -> dict[str, object]:
    return {
        "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "format": AnnotationFormat.PARQUET.value,
        "parts": [part.to_dict() for part in parts],
        "row_count_total": row_count_total,
        "run_id": run_id,
        "schema_version": ANNOTATION_SHARD_MANIFEST_SCHEMA_VERSION,
    }


def _require_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnnotationSchemaError(f"annotation shard manifest {name} must be non-empty")
    return value


def _require_int(value: object, name: str, *, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise AnnotationSchemaError(
            f"annotation shard manifest {name} must be a {qualifier} integer"
        )
    return value


def _require_digest(value: object, name: str) -> str:
    value = _require_string(value, name)
    if _SHA256_RE.fullmatch(value) is None:
        raise AnnotationSchemaError(
            f"annotation shard manifest {name} must be a lowercase SHA-256 digest"
        )
    return value
