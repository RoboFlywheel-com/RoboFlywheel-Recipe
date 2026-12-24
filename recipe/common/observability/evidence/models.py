"""Versioned integrity contracts for bounded Run evidence bundles."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath
from typing import cast

EVIDENCE_BUNDLE_SCHEMA_VERSION = "run-evidence-bundle/v1"
EVIDENCE_ARTIFACT_SCHEMA_VERSION = "evidence-artifact/v1"
MAX_EVIDENCE_FILES = 256
MAX_EVIDENCE_COUNTERS = 64
MAX_EVIDENCE_MISSING_ITEMS = 64

_SHA256_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")


class EvidenceCompleteness(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"


@dataclass(frozen=True, slots=True)
class EvidenceArtifact:
    path: str
    size_bytes: int
    checksum: str
    schema_version: str

    def __post_init__(self) -> None:
        _validate_relative_path(self.path)
        _require_non_negative_integer(self.size_bytes, "size_bytes")
        if not _SHA256_PATTERN.fullmatch(self.checksum):
            raise ValueError("checksum must be a lowercase sha256 digest")
        _require_non_empty_string(self.schema_version, "schema_version")

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EvidenceArtifact:
        _reject_unknown(
            raw,
            {"path", "size_bytes", "checksum", "schema_version"},
            "evidence artifact",
        )
        return cls(
            path=_required_string(raw, "path"),
            size_bytes=_required_integer(raw, "size_bytes"),
            checksum=_required_string(raw, "checksum"),
            schema_version=_required_string(raw, "schema_version"),
        )


@dataclass(frozen=True, slots=True)
class EvidenceBundleManifest:
    run_id: str
    created_at: str
    completeness: EvidenceCompleteness
    files: tuple[EvidenceArtifact, ...]
    last_trusted_at: str | None
    sample_count: int = 0
    dropped_records: int = 0
    truncated_fields: int = 0
    missing: tuple[str, ...] = ()
    schema_version: str = EVIDENCE_BUNDLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EVIDENCE_BUNDLE_SCHEMA_VERSION:
            raise ValueError(f"unsupported evidence bundle schema: {self.schema_version!r}")
        _require_non_empty_string(self.run_id, "run_id")
        _parse_timestamp(self.created_at, "created_at")
        if not isinstance(self.completeness, EvidenceCompleteness):
            raise TypeError("completeness must be an EvidenceCompleteness")
        if not self.files:
            raise ValueError("files must not be empty")
        if len(self.files) > MAX_EVIDENCE_FILES:
            raise ValueError(f"files exceeds limit {MAX_EVIDENCE_FILES}")
        if any(not isinstance(item, EvidenceArtifact) for item in self.files):
            raise TypeError("files must contain EvidenceArtifact values")
        paths = [item.path for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("evidence artifact paths must be unique")
        if "bundle-manifest.json" in paths:
            raise ValueError("bundle manifest cannot include itself")
        if self.last_trusted_at is not None:
            _parse_timestamp(self.last_trusted_at, "last_trusted_at")
        for field_name, value in (
            ("sample_count", self.sample_count),
            ("dropped_records", self.dropped_records),
            ("truncated_fields", self.truncated_fields),
        ):
            _require_non_negative_integer(value, field_name)
        _validate_string_tuple(self.missing, "missing", MAX_EVIDENCE_MISSING_ITEMS)
        if self.completeness is EvidenceCompleteness.COMPLETE and self.missing:
            raise ValueError("complete evidence bundles cannot declare missing items")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "completeness": self.completeness.value,
            "files": [item.to_dict() for item in self.files],
            "last_trusted_at": self.last_trusted_at,
            "sample_count": self.sample_count,
            "dropped_records": self.dropped_records,
            "truncated_fields": self.truncated_fields,
            "missing": list(self.missing),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EvidenceBundleManifest:
        _reject_unknown(
            raw,
            {
                "schema_version",
                "run_id",
                "created_at",
                "completeness",
                "files",
                "last_trusted_at",
                "sample_count",
                "dropped_records",
                "truncated_fields",
                "missing",
            },
            "evidence bundle manifest",
        )
        files = raw.get("files")
        if not isinstance(files, list) or any(not isinstance(item, Mapping) for item in files):
            raise TypeError("files must be a list of objects")
        try:
            completeness = EvidenceCompleteness(_required_string(raw, "completeness"))
        except ValueError as error:
            raise ValueError("evidence completeness is not supported") from error
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            run_id=_required_string(raw, "run_id"),
            created_at=_required_string(raw, "created_at"),
            completeness=completeness,
            files=tuple(
                EvidenceArtifact.from_dict(cast(Mapping[str, object], item)) for item in files
            ),
            last_trusted_at=_optional_string(raw.get("last_trusted_at"), "last_trusted_at"),
            sample_count=_required_integer(raw, "sample_count"),
            dropped_records=_required_integer(raw, "dropped_records"),
            truncated_fields=_required_integer(raw, "truncated_fields"),
            missing=_string_tuple(raw.get("missing"), "missing"),
        )


def _validate_relative_path(value: str) -> None:
    _require_non_empty_string(value, "path")
    if "\\" in value:
        raise ValueError("evidence artifact path must be a relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("evidence artifact path must be a relative POSIX path")


def _validate_string_tuple(values: tuple[str, ...], field_name: str, maximum: int) -> None:
    if len(values) > maximum:
        raise ValueError(f"{field_name} exceeds limit {maximum}")
    for value in values:
        _require_non_empty_string(value, field_name)
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must not contain duplicates")


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{field_name} must be a list of strings")
    return tuple(cast(list[str], value))


def _required_string(raw: Mapping[str, object], field_name: str) -> str:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    _require_non_empty_string(value, field_name)
    return value


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string or null")
    _require_non_empty_string(value, field_name)
    return value


def _required_integer(raw: Mapping[str, object], field_name: str) -> int:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _require_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_non_negative_integer(value: object, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")


def _parse_timestamp(value: str, field_name: str) -> datetime:
    _require_non_empty_string(value, field_name)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field_name} must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return parsed


def _reject_unknown(raw: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")
