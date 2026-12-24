"""Versioned log source and range contracts for deterministic diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import cast

LOG_MANIFEST_SCHEMA_VERSION = "log-manifest/v1"
LOG_POINTER_SCHEMA_VERSION = "log-pointer/v1"


class LogAvailability(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class LogPointer:
    """A bounded reference to one local or backend-managed log range."""

    source: str
    format: str
    path_or_backend: str
    availability: LogAvailability
    node_id: str | None = None
    worker_id: str | None = None
    actor_id: str | None = None
    process_id: int | None = None
    timestamp_start: str | None = None
    timestamp_end: str | None = None
    sequence_start: int | None = None
    sequence_end: int | None = None
    byte_start: int | None = None
    byte_end: int | None = None
    checksum: str | None = None
    query: tuple[tuple[str, str], ...] = ()
    unavailable_reason: str | None = None
    truncated: bool = False
    rotation_index: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("source", self.source),
            ("format", self.format),
            ("path_or_backend", self.path_or_backend),
        ):
            _require_non_empty_string(value, name)
        if not isinstance(self.availability, LogAvailability):
            raise TypeError("availability must be a LogAvailability")
        optional_text_fields: tuple[tuple[str, str | None], ...] = (
            ("node_id", self.node_id),
            ("worker_id", self.worker_id),
            ("actor_id", self.actor_id),
            ("checksum", self.checksum),
            ("unavailable_reason", self.unavailable_reason),
        )
        for text_name, text_value in optional_text_fields:
            _optional_string(text_value, text_name)
        optional_integer_fields: tuple[tuple[str, int | None], ...] = (
            ("process_id", self.process_id),
            ("sequence_start", self.sequence_start),
            ("sequence_end", self.sequence_end),
            ("byte_start", self.byte_start),
            ("byte_end", self.byte_end),
            ("rotation_index", self.rotation_index),
        )
        for integer_name, integer_value in optional_integer_fields:
            _optional_non_negative_integer(integer_value, integer_name)
        _optional_timestamp(self.timestamp_start, "timestamp_start")
        _optional_timestamp(self.timestamp_end, "timestamp_end")
        _validate_range(self.timestamp_start, self.timestamp_end, "timestamp")
        _validate_range(self.sequence_start, self.sequence_end, "sequence")
        _validate_range(self.byte_start, self.byte_end, "byte")
        if (
            self.timestamp_start is not None
            and self.timestamp_end is not None
            and _parse_timestamp(self.timestamp_start) > _parse_timestamp(self.timestamp_end)
        ):
            raise ValueError("timestamp_start must not exceed timestamp_end")
        if (
            self.sequence_start is not None
            and self.sequence_end is not None
            and self.sequence_start > self.sequence_end
        ):
            raise ValueError("sequence_start must not exceed sequence_end")
        if (
            self.byte_start is not None
            and self.byte_end is not None
            and self.byte_start > self.byte_end
        ):
            raise ValueError("byte_start must not exceed byte_end")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a boolean")
        if self.availability is LogAvailability.UNAVAILABLE:
            if self.unavailable_reason is None:
                raise ValueError("unavailable_reason is required when a log is unavailable")
            if any(
                value is not None
                for value in (
                    self.timestamp_start,
                    self.timestamp_end,
                    self.sequence_start,
                    self.sequence_end,
                    self.byte_start,
                    self.byte_end,
                    self.checksum,
                )
            ):
                raise ValueError("unavailable log pointers must not claim observed ranges")
        elif self.unavailable_reason is not None:
            raise ValueError("unavailable_reason requires availability=unavailable")
        keys = [key for key, _ in self.query]
        if any(not isinstance(item, tuple) or len(item) != 2 for item in self.query):
            raise TypeError("query must contain key/value pairs")
        for key, value in self.query:
            _require_non_empty_string(key, "query key")
            _require_non_empty_string(value, "query value")
        if len(keys) != len(set(keys)):
            raise ValueError("query keys must be unique")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": LOG_POINTER_SCHEMA_VERSION,
            "source": self.source,
            "format": self.format,
            "path_or_backend": self.path_or_backend,
            "node_id": self.node_id,
            "worker_id": self.worker_id,
            "actor_id": self.actor_id,
            "process_id": self.process_id,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "sequence_start": self.sequence_start,
            "sequence_end": self.sequence_end,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "checksum": self.checksum,
            "query": dict(self.query),
            "availability": self.availability.value,
            "unavailable_reason": self.unavailable_reason,
            "truncated": self.truncated,
            "rotation_index": self.rotation_index,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LogPointer:
        _reject_unknown(raw, _LOG_POINTER_FIELDS, "log pointer")
        if raw.get("schema_version") != LOG_POINTER_SCHEMA_VERSION:
            raise ValueError("unsupported log pointer schema_version")
        query_raw = raw.get("query")
        if not isinstance(query_raw, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in query_raw.items()
        ):
            raise ValueError("query must be an object of string values")
        try:
            availability = LogAvailability(_required_string(raw, "availability"))
        except ValueError as error:
            raise ValueError("availability is not supported") from error
        return cls(
            source=_required_string(raw, "source"),
            format=_required_string(raw, "format"),
            path_or_backend=_required_string(raw, "path_or_backend"),
            availability=availability,
            node_id=_optional_string(raw.get("node_id"), "node_id"),
            worker_id=_optional_string(raw.get("worker_id"), "worker_id"),
            actor_id=_optional_string(raw.get("actor_id"), "actor_id"),
            process_id=_optional_integer(raw.get("process_id"), "process_id"),
            timestamp_start=_optional_string(raw.get("timestamp_start"), "timestamp_start"),
            timestamp_end=_optional_string(raw.get("timestamp_end"), "timestamp_end"),
            sequence_start=_optional_integer(raw.get("sequence_start"), "sequence_start"),
            sequence_end=_optional_integer(raw.get("sequence_end"), "sequence_end"),
            byte_start=_optional_integer(raw.get("byte_start"), "byte_start"),
            byte_end=_optional_integer(raw.get("byte_end"), "byte_end"),
            checksum=_optional_string(raw.get("checksum"), "checksum"),
            query=tuple(sorted(cast(Mapping[str, str], query_raw).items())),
            unavailable_reason=_optional_string(
                raw.get("unavailable_reason"), "unavailable_reason"
            ),
            truncated=_required_bool(raw, "truncated"),
            rotation_index=_optional_integer(raw.get("rotation_index"), "rotation_index"),
        )


@dataclass(frozen=True, slots=True)
class LogManifest:
    """Inventory of bounded log sources available for one Run."""

    run_id: str
    generated_at: str
    sources: tuple[LogPointer, ...]
    logging_degraded: bool = False
    dropped_records: int = 0
    schema_version: str = LOG_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != LOG_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported log manifest schema: {self.schema_version!r}")
        _require_non_empty_string(self.run_id, "run_id")
        _parse_timestamp(self.generated_at)
        if any(not isinstance(source, LogPointer) for source in self.sources):
            raise TypeError("sources must contain only LogPointer values")
        if not isinstance(self.logging_degraded, bool):
            raise TypeError("logging_degraded must be a boolean")
        _require_non_negative_integer(self.dropped_records, "dropped_records")
        if self.logging_degraded != (self.dropped_records > 0):
            raise ValueError("logging_degraded must match dropped_records")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "generated_at": self.generated_at,
            "logging_degraded": self.logging_degraded,
            "dropped_records": self.dropped_records,
            "sources": [source.to_dict() for source in self.sources],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LogManifest:
        _reject_unknown(raw, _LOG_MANIFEST_FIELDS, "log manifest")
        sources_raw = raw.get("sources")
        if not isinstance(sources_raw, list) or any(
            not isinstance(source, Mapping) for source in sources_raw
        ):
            raise ValueError("sources must be a list of objects")
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            run_id=_required_string(raw, "run_id"),
            generated_at=_required_string(raw, "generated_at"),
            logging_degraded=_required_bool(raw, "logging_degraded"),
            dropped_records=_required_integer(raw, "dropped_records"),
            sources=tuple(
                LogPointer.from_dict(cast(Mapping[str, object], item)) for item in sources_raw
            ),
        )


_LOG_POINTER_FIELDS = {
    "schema_version",
    "source",
    "format",
    "path_or_backend",
    "node_id",
    "worker_id",
    "actor_id",
    "process_id",
    "timestamp_start",
    "timestamp_end",
    "sequence_start",
    "sequence_end",
    "byte_start",
    "byte_end",
    "checksum",
    "query",
    "availability",
    "unavailable_reason",
    "truncated",
    "rotation_index",
}
_LOG_MANIFEST_FIELDS = {
    "schema_version",
    "run_id",
    "generated_at",
    "logging_degraded",
    "dropped_records",
    "sources",
}


def _validate_range(start: object | None, end: object | None, name: str) -> None:
    if (start is None) != (end is None):
        raise ValueError(f"{name}_start and {name}_end must be both present or both null")


def _parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("timestamp must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed


def _optional_timestamp(value: str | None, field_name: str) -> None:
    if value is not None:
        try:
            _parse_timestamp(value)
        except ValueError as error:
            raise ValueError(f"{field_name} must be a timezone-aware ISO-8601 timestamp") from error


def _reject_unknown(raw: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")


def _required_string(raw: Mapping[str, object], field_name: str) -> str:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    _require_non_empty_string(value, field_name)
    return cast(str, value)


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    _require_non_empty_string(value, field_name)
    return cast(str, value)


def _require_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _required_integer(raw: Mapping[str, object], field_name: str) -> int:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _optional_integer(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer or null")
    return value


def _require_non_negative_integer(value: object, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative")


def _optional_non_negative_integer(value: int | None, field_name: str) -> None:
    if value is not None:
        _require_non_negative_integer(value, field_name)


def _required_bool(raw: Mapping[str, object], field_name: str) -> bool:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean")
    return value
