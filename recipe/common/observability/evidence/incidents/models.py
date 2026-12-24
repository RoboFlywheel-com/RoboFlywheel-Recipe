"""Versioned Incident metadata spanning content, load, time, and topology."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import cast

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.logging.manifest import LogPointer

INCIDENT_SCHEMA_VERSION = "run-incident/v1"
MAX_INCIDENT_EPISODES = 64
MAX_INCIDENT_IDENTIFIERS = 64
MAX_INCIDENT_LOG_POINTERS = 16
MAX_INCIDENT_MISSING = 32
_SHA256_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")
_DYNAMIC_TOKEN_PATTERNS = (
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f-]{27,}\b", re.IGNORECASE),
    re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE),
    re.compile(r"\bpid[=: ]+\d+\b", re.IGNORECASE),
    re.compile(r"\b\d{4}-\d{2}-\d{2}[tT ][0-9:.+\-zZ]+"),
    re.compile(r"\b(?:episode|task|worker)[_-]?[a-z0-9-]{8,}\b", re.IGNORECASE),
)


class IncidentSeverity(str, Enum):
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class FailureSignature:
    category: str
    exception_type: str
    stage_name: str
    action: str
    normalized_message_digest: str
    value: str

    def __post_init__(self) -> None:
        for name, value in (
            ("category", self.category),
            ("exception_type", self.exception_type),
            ("stage_name", self.stage_name),
            ("action", self.action),
        ):
            _text(value, name)
        _digest(self.normalized_message_digest, "normalized_message_digest")
        _digest(self.value, "value")

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "exception_type": self.exception_type,
            "stage_name": self.stage_name,
            "action": self.action,
            "normalized_message_digest": self.normalized_message_digest,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FailureSignature:
        _exact(
            raw,
            {
                "category",
                "exception_type",
                "stage_name",
                "action",
                "normalized_message_digest",
                "value",
            },
            "failure signature",
        )
        return cls(**{name: _required_string(raw, name) for name in raw})


@dataclass(frozen=True, slots=True)
class EpisodeEvidence:
    episode_uid: str
    dataset_id: str
    source_ref: tuple[tuple[str, str | int | None], ...]
    input_bytes: int | None = None
    frame_count: int | None = None
    duration_seconds: float | None = None
    artifact_checksum: str | None = None

    def __post_init__(self) -> None:
        _text(self.episode_uid, "episode_uid")
        _text(self.dataset_id, "dataset_id")
        if not self.source_ref:
            raise ValueError("source_ref must not be empty")
        keys = [key for key, _ in self.source_ref]
        if len(keys) != len(set(keys)):
            raise ValueError("source_ref keys must be unique")
        for key, value in self.source_ref:
            _text(key, "source_ref key")
            if value is not None and not isinstance(value, (str, int)):
                raise TypeError("source_ref values must be strings, integers, or null")
        for name in ("input_bytes", "frame_count"):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        if self.duration_seconds is not None and self.duration_seconds < 0:
            raise ValueError("duration_seconds must be non-negative")
        if self.artifact_checksum is not None:
            _digest(self.artifact_checksum, "artifact_checksum")

    def to_dict(self) -> dict[str, object]:
        return {
            "episode_uid": self.episode_uid,
            "dataset_id": self.dataset_id,
            "source_ref": dict(self.source_ref),
            "input_bytes": self.input_bytes,
            "frame_count": self.frame_count,
            "duration_seconds": self.duration_seconds,
            "artifact_checksum": self.artifact_checksum,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EpisodeEvidence:
        fields = {
            "episode_uid",
            "dataset_id",
            "source_ref",
            "input_bytes",
            "frame_count",
            "duration_seconds",
            "artifact_checksum",
        }
        _exact(raw, fields, "episode evidence")
        source_ref = raw["source_ref"]
        if not isinstance(source_ref, Mapping):
            raise TypeError("source_ref must be an object")
        pairs: list[tuple[str, str | int | None]] = []
        for key, value in source_ref.items():
            if not isinstance(key, str):
                raise TypeError("source_ref keys must be strings")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int))):
                raise TypeError("source_ref values must be strings, integers, or null")
            pairs.append((key, cast(str | int | None, value)))
        return cls(
            episode_uid=_required_string(raw, "episode_uid"),
            dataset_id=_required_string(raw, "dataset_id"),
            source_ref=tuple(sorted(pairs)),
            input_bytes=_optional_integer(raw["input_bytes"], "input_bytes"),
            frame_count=_optional_integer(raw["frame_count"], "frame_count"),
            duration_seconds=_optional_number(raw["duration_seconds"], "duration_seconds"),
            artifact_checksum=_optional_string(raw["artifact_checksum"], "artifact_checksum"),
        )


@dataclass(frozen=True, slots=True)
class LoadEvidence:
    batch_size: int | None
    parallelism: int | None
    in_flight: int | None
    flow_generation: int | None
    execution_condition_digest: str | None
    actor_pool_size: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "parallelism",
            "in_flight",
            "flow_generation",
            "actor_pool_size",
        ):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        if self.execution_condition_digest is not None:
            _digest(self.execution_condition_digest, "execution_condition_digest")

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_size": self.batch_size,
            "parallelism": self.parallelism,
            "in_flight": self.in_flight,
            "flow_generation": self.flow_generation,
            "execution_condition_digest": self.execution_condition_digest,
            "actor_pool_size": self.actor_pool_size,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LoadEvidence:
        fields = {
            "batch_size",
            "parallelism",
            "in_flight",
            "flow_generation",
            "execution_condition_digest",
            "actor_pool_size",
        }
        _exact(raw, fields, "load evidence")
        return cls(
            batch_size=_optional_integer(raw["batch_size"], "batch_size"),
            parallelism=_optional_integer(raw["parallelism"], "parallelism"),
            in_flight=_optional_integer(raw["in_flight"], "in_flight"),
            flow_generation=_optional_integer(raw["flow_generation"], "flow_generation"),
            execution_condition_digest=_optional_string(
                raw["execution_condition_digest"], "execution_condition_digest"
            ),
            actor_pool_size=_optional_integer(raw["actor_pool_size"], "actor_pool_size"),
        )


@dataclass(frozen=True, slots=True)
class TopologyEvidence:
    node_ids: tuple[str, ...] = ()
    worker_ids: tuple[str, ...] = ()
    actor_ids: tuple[str, ...] = ()
    changes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("node_ids", "worker_ids", "actor_ids", "changes"):
            _bounded_strings(getattr(self, name), name, MAX_INCIDENT_IDENTIFIERS)

    def to_dict(self) -> dict[str, object]:
        return {
            "node_ids": list(self.node_ids),
            "worker_ids": list(self.worker_ids),
            "actor_ids": list(self.actor_ids),
            "changes": list(self.changes),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TopologyEvidence:
        fields = {"node_ids", "worker_ids", "actor_ids", "changes"}
        _exact(raw, fields, "topology evidence")
        return cls(
            node_ids=_string_tuple(raw["node_ids"], "node_ids"),
            worker_ids=_string_tuple(raw["worker_ids"], "worker_ids"),
            actor_ids=_string_tuple(raw["actor_ids"], "actor_ids"),
            changes=_string_tuple(raw["changes"], "changes"),
        )


@dataclass(frozen=True, slots=True)
class IncidentRecord:
    incident_id: str
    run_id: str
    trigger: str
    severity: IncidentSeverity
    failure_signature: FailureSignature
    first_seen_at: str
    last_seen_at: str
    occurrence_count: int
    stage_name: str | None
    task_id: str | None
    attempt: int | None
    exception_type: str
    message: str
    action: str
    load: LoadEvidence
    topology: TopologyEvidence
    episode_samples: tuple[EpisodeEvidence, ...] = ()
    log_pointers: tuple[LogPointer, ...] = ()
    missing: tuple[str, ...] = ()
    schema_version: str = INCIDENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != INCIDENT_SCHEMA_VERSION:
            raise ValueError(f"unsupported incident schema: {self.schema_version!r}")
        for name, value in (
            ("incident_id", self.incident_id),
            ("run_id", self.run_id),
            ("trigger", self.trigger),
            ("exception_type", self.exception_type),
            ("message", self.message),
            ("action", self.action),
        ):
            _text(value, name)
        if not isinstance(self.severity, IncidentSeverity):
            raise TypeError("severity must be an IncidentSeverity")
        if not isinstance(self.failure_signature, FailureSignature):
            raise TypeError("failure_signature must be a FailureSignature")
        _timestamp(self.first_seen_at, "first_seen_at")
        _timestamp(self.last_seen_at, "last_seen_at")
        if _parse_timestamp(self.first_seen_at) > _parse_timestamp(self.last_seen_at):
            raise ValueError("first_seen_at must not exceed last_seen_at")
        _positive_int(self.occurrence_count, "occurrence_count")
        _optional_text(self.stage_name, "stage_name")
        _optional_text(self.task_id, "task_id")
        if self.attempt is not None:
            _non_negative_int(self.attempt, "attempt")
        if len(self.episode_samples) > MAX_INCIDENT_EPISODES:
            raise ValueError(f"episode_samples exceeds limit {MAX_INCIDENT_EPISODES}")
        if any(not isinstance(item, EpisodeEvidence) for item in self.episode_samples):
            raise TypeError("episode_samples must contain EpisodeEvidence values")
        if len(self.log_pointers) > MAX_INCIDENT_LOG_POINTERS:
            raise ValueError(f"log_pointers exceeds limit {MAX_INCIDENT_LOG_POINTERS}")
        if any(not isinstance(item, LogPointer) for item in self.log_pointers):
            raise TypeError("log_pointers must contain LogPointer values")
        _bounded_strings(self.missing, "missing", MAX_INCIDENT_MISSING)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "incident_id": self.incident_id,
            "run_id": self.run_id,
            "trigger": self.trigger,
            "severity": self.severity.value,
            "failure_signature": self.failure_signature.to_dict(),
            "first_seen_at": self.first_seen_at,
            "last_seen_at": self.last_seen_at,
            "occurrence_count": self.occurrence_count,
            "stage_name": self.stage_name,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "exception_type": self.exception_type,
            "message": self.message,
            "action": self.action,
            "load": self.load.to_dict(),
            "topology": self.topology.to_dict(),
            "episode_samples": [item.to_dict() for item in self.episode_samples],
            "log_pointers": [item.to_dict() for item in self.log_pointers],
            "missing": list(self.missing),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> IncidentRecord:
        fields = {
            "schema_version",
            "incident_id",
            "run_id",
            "trigger",
            "severity",
            "failure_signature",
            "first_seen_at",
            "last_seen_at",
            "occurrence_count",
            "stage_name",
            "task_id",
            "attempt",
            "exception_type",
            "message",
            "action",
            "load",
            "topology",
            "episode_samples",
            "log_pointers",
            "missing",
        }
        _exact(raw, fields, "incident")
        signature = _mapping(raw["failure_signature"], "failure_signature")
        load = _mapping(raw["load"], "load")
        topology = _mapping(raw["topology"], "topology")
        episodes = _mapping_list(raw["episode_samples"], "episode_samples")
        pointers = _mapping_list(raw["log_pointers"], "log_pointers")
        try:
            severity = IncidentSeverity(_required_string(raw, "severity"))
        except ValueError as error:
            raise ValueError("incident severity is not supported") from error
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            incident_id=_required_string(raw, "incident_id"),
            run_id=_required_string(raw, "run_id"),
            trigger=_required_string(raw, "trigger"),
            severity=severity,
            failure_signature=FailureSignature.from_dict(signature),
            first_seen_at=_required_string(raw, "first_seen_at"),
            last_seen_at=_required_string(raw, "last_seen_at"),
            occurrence_count=_required_integer(raw, "occurrence_count"),
            stage_name=_optional_string(raw["stage_name"], "stage_name"),
            task_id=_optional_string(raw["task_id"], "task_id"),
            attempt=_optional_integer(raw["attempt"], "attempt"),
            exception_type=_required_string(raw, "exception_type"),
            message=_required_string(raw, "message"),
            action=_required_string(raw, "action"),
            load=LoadEvidence.from_dict(load),
            topology=TopologyEvidence.from_dict(topology),
            episode_samples=tuple(EpisodeEvidence.from_dict(item) for item in episodes),
            log_pointers=tuple(LogPointer.from_dict(item) for item in pointers),
            missing=_string_tuple(raw["missing"], "missing"),
        )


def build_failure_signature(
    *, category: str, exception_type: str, stage_name: str, action: str, message: str
) -> FailureSignature:
    normalized_message = normalize_failure_message(message)
    message_digest = _json_digest(normalized_message)
    value = _json_digest(
        {
            "category": category,
            "exception_type": exception_type,
            "stage_name": stage_name,
            "action": action,
            "normalized_message_digest": message_digest,
        }
    )
    return FailureSignature(
        category=sanitize_text(category, limit=128),
        exception_type=sanitize_text(exception_type, limit=512),
        stage_name=sanitize_text(stage_name, limit=512),
        action=sanitize_text(action, limit=128),
        normalized_message_digest=message_digest,
        value=value,
    )


def normalize_failure_message(message: str) -> str:
    normalized = sanitize_text(message, limit=4096, preserve_line_breaks=True).lower()
    for pattern in _DYNAMIC_TOKEN_PATTERNS:
        normalized = pattern.sub("<dynamic>", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _json_digest(value: object) -> str:
    return "sha256:" + canonical_digest(value)


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > 4096:
        raise ValueError(f"{name} exceeds limit 4096")


def _optional_text(value: object, name: str) -> None:
    if value is not None:
        _text(value, name)


def _digest(value: object, name: str) -> None:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase sha256 digest")


def _non_negative_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _positive_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _bounded_strings(values: tuple[str, ...], name: str, maximum: int) -> None:
    if len(values) > maximum:
        raise ValueError(f"{name} exceeds limit {maximum}")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not contain duplicates")
    for value in values:
        _text(value, name)


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _timestamp(value: str, name: str) -> None:
    _text(value, name)
    try:
        parsed = _parse_timestamp(value)
    except ValueError as error:
        raise ValueError(f"{name} must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")


def _exact(raw: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(raw) - allowed)
    missing = sorted(allowed - set(raw))
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(missing)}")


def _required_string(raw: Mapping[str, object], name: str) -> str:
    value = raw[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return cast(Mapping[str, object], value)


def _mapping_list(value: object, name: str) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return tuple(_mapping(item, name) for item in value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{name} must be a list of strings")
    return tuple(cast(list[str], value))


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value


def _required_integer(raw: Mapping[str, object], name: str) -> int:
    value = raw[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _optional_integer(value: object, name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or null")
    return value


def _optional_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number or null")
    return float(value)
