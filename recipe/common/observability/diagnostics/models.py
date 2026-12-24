"""Versioned contracts for bounded deterministic diagnostic slices."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import cast

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.observability.logging.manifest import LogPointer

DIAGNOSTIC_SLICE_SCHEMA_VERSION = "diagnostic-slice/v1"
MAX_DIAGNOSTIC_REFERENCES = 64
MAX_DIAGNOSTIC_LOG_POINTERS = 16
MAX_DIAGNOSTIC_CODE_POINTERS = 64
MAX_DIAGNOSTIC_SCOPE_VALUES = 64
MAX_DIAGNOSTIC_EPISODE_SAMPLES = 16
MAX_DIAGNOSTIC_QUERIES = 16


class DiagnosticCompleteness(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


class CodePointerRole(str, Enum):
    SYMPTOM_FRAME = "symptom_frame"
    FIRST_PROJECT_FRAME = "first_project_frame"
    EXCEPTION_CHAIN_FRAME = "exception_chain_frame"
    EVENT_OWNER = "event_owner"


@dataclass(frozen=True, slots=True)
class DiagnosticReference:
    """Verifiable reference to one selected status, error, event, or evidence input."""

    reference_id: str
    source: str
    locator: str
    checksum: str | None = None
    identity: str | None = None
    selector: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for field_name, value in (
            ("reference_id", self.reference_id),
            ("source", self.source),
            ("locator", self.locator),
        ):
            _require_non_empty_string(value, field_name)
        _optional_string(self.checksum, "checksum")
        _optional_string(self.identity, "identity")
        if self.checksum is None and self.identity is None:
            raise ValueError("diagnostic reference requires checksum or stable identity")
        _validate_pairs(self.selector, "selector")

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_id": self.reference_id,
            "source": self.source,
            "locator": self.locator,
            "checksum": self.checksum,
            "identity": self.identity,
            "selector": dict(self.selector),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiagnosticReference:
        _reject_unknown(
            raw,
            {"reference_id", "source", "locator", "checksum", "identity", "selector"},
            "diagnostic reference",
        )
        return cls(
            reference_id=_required_string(raw, "reference_id"),
            source=_required_string(raw, "source"),
            locator=_required_string(raw, "locator"),
            checksum=_optional_string(raw.get("checksum"), "checksum"),
            identity=_optional_string(raw.get("identity"), "identity"),
            selector=_string_pairs(raw.get("selector"), "selector"),
        )


@dataclass(frozen=True, slots=True)
class DiagnosticScope:
    stages: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    attempts: tuple[int, ...] = ()
    nodes: tuple[str, ...] = ()
    workers: tuple[str, ...] = ()
    episode_count: int = 0
    episode_uid_sample: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name, values in (
            ("stages", self.stages),
            ("tasks", self.tasks),
            ("nodes", self.nodes),
            ("workers", self.workers),
        ):
            _validate_bounded_strings(values, field_name, MAX_DIAGNOSTIC_SCOPE_VALUES)
        if len(self.attempts) > MAX_DIAGNOSTIC_SCOPE_VALUES:
            raise ValueError(f"attempts exceeds limit {MAX_DIAGNOSTIC_SCOPE_VALUES}")
        if any(not _is_non_negative_integer(value) for value in self.attempts):
            raise ValueError("attempts must contain non-negative integers")
        if len(set(self.attempts)) != len(self.attempts):
            raise ValueError("attempts must not contain duplicates")
        _require_non_negative_integer(self.episode_count, "episode_count")
        _validate_bounded_strings(
            self.episode_uid_sample,
            "episode_uid_sample",
            MAX_DIAGNOSTIC_EPISODE_SAMPLES,
        )
        if len(self.episode_uid_sample) > self.episode_count:
            raise ValueError("episode_uid_sample cannot exceed episode_count")

    def to_dict(self) -> dict[str, object]:
        return {
            "stages": list(self.stages),
            "tasks": list(self.tasks),
            "attempts": list(self.attempts),
            "nodes": list(self.nodes),
            "workers": list(self.workers),
            "episode_count": self.episode_count,
            "episode_uid_sample": list(self.episode_uid_sample),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiagnosticScope:
        _reject_unknown(
            raw,
            {
                "stages",
                "tasks",
                "attempts",
                "nodes",
                "workers",
                "episode_count",
                "episode_uid_sample",
            },
            "diagnostic scope",
        )
        return cls(
            stages=_string_tuple(raw.get("stages"), "stages"),
            tasks=_string_tuple(raw.get("tasks"), "tasks"),
            attempts=_integer_tuple(raw.get("attempts"), "attempts"),
            nodes=_string_tuple(raw.get("nodes"), "nodes"),
            workers=_string_tuple(raw.get("workers"), "workers"),
            episode_count=_required_integer(raw, "episode_count"),
            episode_uid_sample=_string_tuple(raw.get("episode_uid_sample"), "episode_uid_sample"),
        )


@dataclass(frozen=True, slots=True)
class DiagnosticTimeWindow:
    start: str
    end: str
    basis: str
    clock_uncertainty: float

    def __post_init__(self) -> None:
        start = _parse_timestamp(self.start, "start")
        end = _parse_timestamp(self.end, "end")
        if start > end:
            raise ValueError("time window start must not exceed end")
        _require_non_empty_string(self.basis, "basis")
        if (
            not isinstance(self.clock_uncertainty, (int, float))
            or isinstance(self.clock_uncertainty, bool)
            or not math.isfinite(self.clock_uncertainty)
            or self.clock_uncertainty < 0
        ):
            raise ValueError("clock_uncertainty must be a finite non-negative number of seconds")

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "basis": self.basis,
            "clock_uncertainty": self.clock_uncertainty,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiagnosticTimeWindow:
        _reject_unknown(raw, {"start", "end", "basis", "clock_uncertainty"}, "time window")
        uncertainty = raw.get("clock_uncertainty")
        if not isinstance(uncertainty, (int, float)) or isinstance(uncertainty, bool):
            raise TypeError("clock_uncertainty must be a number")
        return cls(
            start=_required_string(raw, "start"),
            end=_required_string(raw, "end"),
            basis=_required_string(raw, "basis"),
            clock_uncertainty=float(uncertainty),
        )


@dataclass(frozen=True, slots=True)
class CodePointer:
    role: CodePointerRole
    source_file: str
    source_function: str
    source_line: int
    project_code: bool
    code_identity: str | None = None
    reference_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.role, CodePointerRole):
            raise TypeError("role must be a CodePointerRole")
        _require_non_empty_string(self.source_file, "source_file")
        _require_non_empty_string(self.source_function, "source_function")
        _require_positive_integer(self.source_line, "source_line")
        if not isinstance(self.project_code, bool):
            raise TypeError("project_code must be a boolean")
        _optional_string(self.code_identity, "code_identity")
        _validate_bounded_strings(
            self.reference_ids,
            "reference_ids",
            MAX_DIAGNOSTIC_REFERENCES,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "source_file": self.source_file,
            "source_function": self.source_function,
            "source_line": self.source_line,
            "project_code": self.project_code,
            "code_identity": self.code_identity,
            "reference_ids": list(self.reference_ids),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CodePointer:
        _reject_unknown(
            raw,
            {
                "role",
                "source_file",
                "source_function",
                "source_line",
                "project_code",
                "code_identity",
                "reference_ids",
            },
            "code pointer",
        )
        try:
            role = CodePointerRole(_required_string(raw, "role"))
        except ValueError as error:
            raise ValueError("code pointer role is not supported") from error
        return cls(
            role=role,
            source_file=_required_string(raw, "source_file"),
            source_function=_required_string(raw, "source_function"),
            source_line=_required_integer(raw, "source_line"),
            project_code=_required_bool(raw, "project_code"),
            code_identity=_optional_string(raw.get("code_identity"), "code_identity"),
            reference_ids=_string_tuple(raw.get("reference_ids"), "reference_ids"),
        )


@dataclass(frozen=True, slots=True)
class DiagnosticSliceManifest:
    run_id: str
    generated_at: str
    selection_reason: str
    scope: DiagnosticScope
    time_window: DiagnosticTimeWindow
    completeness: DiagnosticCompleteness
    incident_id: str | None = None
    failure_signatures: tuple[str, ...] = ()
    status_refs: tuple[DiagnosticReference, ...] = ()
    error_refs: tuple[DiagnosticReference, ...] = ()
    event_refs: tuple[DiagnosticReference, ...] = ()
    evidence_refs: tuple[DiagnosticReference, ...] = ()
    log_pointers: tuple[LogPointer, ...] = ()
    code_identity: DiagnosticReference | None = None
    code_pointers: tuple[CodePointer, ...] = ()
    missing_sources: tuple[str, ...] = ()
    truncation_counts: tuple[tuple[str, int], ...] = ()
    recommended_queries: tuple[str, ...] = ()
    schema_version: str = DIAGNOSTIC_SLICE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != DIAGNOSTIC_SLICE_SCHEMA_VERSION:
            raise ValueError(f"unsupported diagnostic slice schema: {self.schema_version!r}")
        _require_non_empty_string(self.run_id, "run_id")
        _parse_timestamp(self.generated_at, "generated_at")
        _require_non_empty_string(self.selection_reason, "selection_reason")
        if not isinstance(self.scope, DiagnosticScope):
            raise TypeError("scope must be a DiagnosticScope")
        if not isinstance(self.time_window, DiagnosticTimeWindow):
            raise TypeError("time_window must be a DiagnosticTimeWindow")
        if not isinstance(self.completeness, DiagnosticCompleteness):
            raise TypeError("completeness must be a DiagnosticCompleteness")
        _optional_string(self.incident_id, "incident_id")
        _validate_bounded_strings(
            self.failure_signatures,
            "failure_signatures",
            MAX_DIAGNOSTIC_SCOPE_VALUES,
        )
        references = self.status_refs + self.error_refs + self.event_refs + self.evidence_refs
        if len(references) > MAX_DIAGNOSTIC_REFERENCES:
            raise ValueError(f"diagnostic references exceed limit {MAX_DIAGNOSTIC_REFERENCES}")
        if any(not isinstance(item, DiagnosticReference) for item in references):
            raise TypeError("diagnostic refs must contain only DiagnosticReference values")
        if self.code_identity is not None and not isinstance(
            self.code_identity, DiagnosticReference
        ):
            raise TypeError("code_identity must be a DiagnosticReference or null")
        reference_ids = [item.reference_id for item in references]
        if self.code_identity is not None:
            reference_ids.append(self.code_identity.reference_id)
        if len(reference_ids) != len(set(reference_ids)):
            raise ValueError("diagnostic reference IDs must be unique")
        if len(self.log_pointers) > MAX_DIAGNOSTIC_LOG_POINTERS:
            raise ValueError(f"log_pointers exceeds limit {MAX_DIAGNOSTIC_LOG_POINTERS}")
        if any(not isinstance(item, LogPointer) for item in self.log_pointers):
            raise TypeError("log_pointers must contain only LogPointer values")
        if len(self.code_pointers) > MAX_DIAGNOSTIC_CODE_POINTERS:
            raise ValueError(f"code_pointers exceeds limit {MAX_DIAGNOSTIC_CODE_POINTERS}")
        if any(not isinstance(item, CodePointer) for item in self.code_pointers):
            raise TypeError("code_pointers must contain only CodePointer values")
        known_reference_ids = set(reference_ids)
        dangling = sorted(
            {
                reference_id
                for pointer in self.code_pointers
                for reference_id in pointer.reference_ids
                if reference_id not in known_reference_ids
            }
        )
        if dangling:
            raise ValueError(f"code pointers contain unknown reference IDs: {', '.join(dangling)}")
        _validate_bounded_strings(
            self.missing_sources,
            "missing_sources",
            MAX_DIAGNOSTIC_REFERENCES,
        )
        _validate_count_pairs(self.truncation_counts, "truncation_counts")
        _validate_bounded_strings(
            self.recommended_queries,
            "recommended_queries",
            MAX_DIAGNOSTIC_QUERIES,
        )
        if self.completeness is DiagnosticCompleteness.COMPLETE and self.missing_sources:
            raise ValueError("complete diagnostic slices cannot declare missing_sources")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "generated_at": self.generated_at,
            "incident_id": self.incident_id,
            "failure_signatures": list(self.failure_signatures),
            "selection_reason": self.selection_reason,
            "scope": self.scope.to_dict(),
            "time_window": self.time_window.to_dict(),
            "status_refs": [item.to_dict() for item in self.status_refs],
            "error_refs": [item.to_dict() for item in self.error_refs],
            "event_refs": [item.to_dict() for item in self.event_refs],
            "evidence_refs": [item.to_dict() for item in self.evidence_refs],
            "log_pointers": [item.to_dict() for item in self.log_pointers],
            "code_identity": self.code_identity.to_dict() if self.code_identity else None,
            "code_pointers": [item.to_dict() for item in self.code_pointers],
            "completeness": self.completeness.value,
            "missing_sources": list(self.missing_sources),
            "truncation_counts": dict(self.truncation_counts),
            "recommended_queries": list(self.recommended_queries),
        }

    def content_digest(self) -> str:
        return f"sha256:{canonical_digest(self.to_dict())}"

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiagnosticSliceManifest:
        _reject_unknown(raw, _DIAGNOSTIC_SLICE_FIELDS, "diagnostic slice manifest")
        scope_raw = _required_mapping(raw, "scope")
        time_window_raw = _required_mapping(raw, "time_window")
        code_identity_raw = raw.get("code_identity")
        if code_identity_raw is not None and not isinstance(code_identity_raw, Mapping):
            raise TypeError("code_identity must be an object or null")
        try:
            completeness = DiagnosticCompleteness(_required_string(raw, "completeness"))
        except ValueError as error:
            raise ValueError("diagnostic completeness is not supported") from error
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            run_id=_required_string(raw, "run_id"),
            generated_at=_required_string(raw, "generated_at"),
            incident_id=_optional_string(raw.get("incident_id"), "incident_id"),
            failure_signatures=_string_tuple(raw.get("failure_signatures"), "failure_signatures"),
            selection_reason=_required_string(raw, "selection_reason"),
            scope=DiagnosticScope.from_dict(scope_raw),
            time_window=DiagnosticTimeWindow.from_dict(time_window_raw),
            status_refs=_reference_tuple(raw.get("status_refs"), "status_refs"),
            error_refs=_reference_tuple(raw.get("error_refs"), "error_refs"),
            event_refs=_reference_tuple(raw.get("event_refs"), "event_refs"),
            evidence_refs=_reference_tuple(raw.get("evidence_refs"), "evidence_refs"),
            log_pointers=_log_pointer_tuple(raw.get("log_pointers")),
            code_identity=(
                DiagnosticReference.from_dict(cast(Mapping[str, object], code_identity_raw))
                if code_identity_raw is not None
                else None
            ),
            code_pointers=_code_pointer_tuple(raw.get("code_pointers")),
            completeness=completeness,
            missing_sources=_string_tuple(raw.get("missing_sources"), "missing_sources"),
            truncation_counts=_count_pairs(raw.get("truncation_counts"), "truncation_counts"),
            recommended_queries=_string_tuple(
                raw.get("recommended_queries"), "recommended_queries"
            ),
        )


_DIAGNOSTIC_SLICE_FIELDS = {
    "schema_version",
    "run_id",
    "generated_at",
    "incident_id",
    "failure_signatures",
    "selection_reason",
    "scope",
    "time_window",
    "status_refs",
    "error_refs",
    "event_refs",
    "evidence_refs",
    "log_pointers",
    "code_identity",
    "code_pointers",
    "completeness",
    "missing_sources",
    "truncation_counts",
    "recommended_queries",
}


def _reference_tuple(value: object, field_name: str) -> tuple[DiagnosticReference, ...]:
    values = _mapping_list(value, field_name)
    return tuple(DiagnosticReference.from_dict(item) for item in values)


def _log_pointer_tuple(value: object) -> tuple[LogPointer, ...]:
    values = _mapping_list(value, "log_pointers")
    return tuple(LogPointer.from_dict(item) for item in values)


def _code_pointer_tuple(value: object) -> tuple[CodePointer, ...]:
    values = _mapping_list(value, "code_pointers")
    return tuple(CodePointer.from_dict(item) for item in values)


def _mapping_list(value: object, field_name: str) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list) or any(not isinstance(item, Mapping) for item in value):
        raise TypeError(f"{field_name} must be a list of objects")
    return tuple(cast(Mapping[str, object], item) for item in value)


def _required_mapping(raw: Mapping[str, object], field_name: str) -> Mapping[str, object]:
    value = raw.get(field_name)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be an object")
    return cast(Mapping[str, object], value)


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{field_name} must be a list of strings")
    return tuple(cast(list[str], value))


def _integer_tuple(value: object, field_name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise TypeError(f"{field_name} must be a list of integers")
    return tuple(cast(list[int], value))


def _string_pairs(value: object, field_name: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()
    ):
        raise TypeError(f"{field_name} must be an object of string values")
    return tuple(sorted(cast(Mapping[str, str], value).items()))


def _count_pairs(value: object, field_name: str) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) or not isinstance(item, int) or isinstance(item, bool) or item < 0
        for key, item in value.items()
    ):
        raise TypeError(f"{field_name} must be an object of non-negative integer values")
    return tuple(sorted(cast(Mapping[str, int], value).items()))


def _validate_pairs(values: tuple[tuple[str, str], ...], field_name: str) -> None:
    if any(not isinstance(item, tuple) or len(item) != 2 for item in values):
        raise TypeError(f"{field_name} must contain key/value pairs")
    keys: list[str] = []
    for key, value in values:
        _require_non_empty_string(key, f"{field_name} key")
        _require_non_empty_string(value, f"{field_name} value")
        keys.append(key)
    if len(keys) != len(set(keys)):
        raise ValueError(f"{field_name} keys must be unique")


def _validate_count_pairs(values: tuple[tuple[str, int], ...], field_name: str) -> None:
    keys: list[str] = []
    for item in values:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError(f"{field_name} must contain key/value pairs")
        key, value = item
        _require_non_empty_string(key, f"{field_name} key")
        _require_non_negative_integer(value, f"{field_name} value")
        keys.append(key)
    if len(keys) != len(set(keys)):
        raise ValueError(f"{field_name} keys must be unique")


def _validate_bounded_strings(values: tuple[str, ...], field_name: str, limit: int) -> None:
    if len(values) > limit:
        raise ValueError(f"{field_name} exceeds limit {limit}")
    for value in values:
        _require_non_empty_string(value, field_name)
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must not contain duplicates")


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


def _required_integer(raw: Mapping[str, object], field_name: str) -> int:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _required_bool(raw: Mapping[str, object], field_name: str) -> bool:
    if field_name not in raw:
        raise ValueError(f"{field_name} is required")
    value = raw[field_name]
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean")
    return value


def _require_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _is_non_negative_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _require_non_negative_integer(value: object, field_name: str) -> None:
    if not _is_non_negative_integer(value):
        raise ValueError(f"{field_name} must be a non-negative integer")


def _require_positive_integer(value: object, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
