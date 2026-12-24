"""Versioned advisory diagnosis report contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import cast

from recipe.common.observability.diagnostics.models import CodePointer

DIAGNOSIS_REPORT_SCHEMA_VERSION = "diagnosis-report/v1"
MAX_DIAGNOSIS_SUMMARY_CHARS = 16 * 1024
MAX_DIAGNOSIS_STATEMENT_CHARS = 8 * 1024
MAX_DIAGNOSIS_HYPOTHESES = 16
MAX_DIAGNOSIS_REFERENCES = 64
MAX_DIAGNOSIS_LIST_ITEMS = 32


class DiagnosisStatus(str, Enum):
    ADVISORY = "advisory"


@dataclass(frozen=True, slots=True)
class LocatedFailurePoint:
    symptom_location: CodePointer | None
    candidate_origin_locations: tuple[CodePointer, ...] = ()
    stage_name: str | None = None
    task_id: str | None = None
    attempt: int | None = None
    worker_id: str | None = None

    def __post_init__(self) -> None:
        if self.symptom_location is not None and not isinstance(self.symptom_location, CodePointer):
            raise TypeError("symptom_location must be a CodePointer or null")
        if len(self.candidate_origin_locations) > MAX_DIAGNOSIS_LIST_ITEMS:
            raise ValueError(f"candidate_origin_locations exceeds limit {MAX_DIAGNOSIS_LIST_ITEMS}")
        if any(not isinstance(pointer, CodePointer) for pointer in self.candidate_origin_locations):
            raise TypeError("candidate_origin_locations must contain CodePointer values")
        for field_name, value in (
            ("stage_name", self.stage_name),
            ("task_id", self.task_id),
            ("worker_id", self.worker_id),
        ):
            _optional_string(value, field_name)
        if self.attempt is not None:
            _require_non_negative_integer(self.attempt, "attempt")
        if (
            self.symptom_location is None
            and not self.candidate_origin_locations
            and self.stage_name is None
            and self.task_id is None
            and self.attempt is None
            and self.worker_id is None
        ):
            raise ValueError("located_failure_point must identify at least one location")

    def to_dict(self) -> dict[str, object]:
        return {
            "symptom_location": (
                self.symptom_location.to_dict() if self.symptom_location else None
            ),
            "candidate_origin_locations": [
                pointer.to_dict() for pointer in self.candidate_origin_locations
            ],
            "stage_name": self.stage_name,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "worker_id": self.worker_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LocatedFailurePoint:
        _reject_unknown(
            raw,
            {
                "symptom_location",
                "candidate_origin_locations",
                "stage_name",
                "task_id",
                "attempt",
                "worker_id",
            },
            "located failure point",
        )
        symptom_raw = raw.get("symptom_location")
        if symptom_raw is not None and not isinstance(symptom_raw, Mapping):
            raise TypeError("symptom_location must be an object or null")
        candidates_raw = raw.get("candidate_origin_locations")
        if not isinstance(candidates_raw, list) or any(
            not isinstance(item, Mapping) for item in candidates_raw
        ):
            raise TypeError("candidate_origin_locations must be a list of objects")
        return cls(
            symptom_location=(
                CodePointer.from_dict(cast(Mapping[str, object], symptom_raw))
                if symptom_raw is not None
                else None
            ),
            candidate_origin_locations=tuple(
                CodePointer.from_dict(cast(Mapping[str, object], item)) for item in candidates_raw
            ),
            stage_name=_optional_string(raw.get("stage_name"), "stage_name"),
            task_id=_optional_string(raw.get("task_id"), "task_id"),
            attempt=_optional_integer(raw.get("attempt"), "attempt"),
            worker_id=_optional_string(raw.get("worker_id"), "worker_id"),
        )


@dataclass(frozen=True, slots=True)
class DiagnosisHypothesis:
    statement: str
    confidence: float
    evidence_refs: tuple[str, ...]
    counter_evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_bounded_string(
            self.statement,
            "statement",
            maximum=MAX_DIAGNOSIS_STATEMENT_CHARS,
        )
        if (
            not isinstance(self.confidence, (int, float))
            or isinstance(self.confidence, bool)
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence must be a finite number between 0 and 1")
        _validate_string_tuple(
            self.evidence_refs,
            "evidence_refs",
            maximum=MAX_DIAGNOSIS_REFERENCES,
        )
        if not self.evidence_refs:
            raise ValueError("each diagnosis hypothesis requires at least one evidence_ref")
        _validate_string_tuple(
            self.counter_evidence_refs,
            "counter_evidence_refs",
            maximum=MAX_DIAGNOSIS_REFERENCES,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "statement": self.statement,
            "confidence": self.confidence,
            "evidence_refs": list(self.evidence_refs),
            "counter_evidence_refs": list(self.counter_evidence_refs),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiagnosisHypothesis:
        _reject_unknown(
            raw,
            {"statement", "confidence", "evidence_refs", "counter_evidence_refs"},
            "diagnosis hypothesis",
        )
        confidence = raw.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise TypeError("confidence must be a number")
        return cls(
            statement=_required_string(raw, "statement"),
            confidence=float(confidence),
            evidence_refs=_string_tuple(raw.get("evidence_refs"), "evidence_refs"),
            counter_evidence_refs=_string_tuple(
                raw.get("counter_evidence_refs"), "counter_evidence_refs"
            ),
        )


@dataclass(frozen=True, slots=True)
class DiagnosisReport:
    diagnosis_id: str
    run_id: str
    created_at: str
    diagnostic_slice_digest: str
    summary: str
    located_failure_point: LocatedFailurePoint
    ranked_hypotheses: tuple[DiagnosisHypothesis, ...]
    missing_evidence: tuple[str, ...]
    recommended_next_steps: tuple[str, ...]
    agent_identity: str
    model_identity: str
    tool_version: str
    runtime_code_identity: str
    incident_id: str | None = None
    authoritative: bool = False
    status: DiagnosisStatus = DiagnosisStatus.ADVISORY
    schema_version: str = DIAGNOSIS_REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != DIAGNOSIS_REPORT_SCHEMA_VERSION:
            raise ValueError(f"unsupported diagnosis report schema: {self.schema_version!r}")
        for field_name, value in (
            ("diagnosis_id", self.diagnosis_id),
            ("run_id", self.run_id),
            ("diagnostic_slice_digest", self.diagnostic_slice_digest),
            ("agent_identity", self.agent_identity),
            ("model_identity", self.model_identity),
            ("tool_version", self.tool_version),
            ("runtime_code_identity", self.runtime_code_identity),
        ):
            _require_non_empty_string(value, field_name)
        _parse_timestamp(self.created_at, "created_at")
        _optional_string(self.incident_id, "incident_id")
        _require_bounded_string(
            self.summary,
            "summary",
            maximum=MAX_DIAGNOSIS_SUMMARY_CHARS,
        )
        if not isinstance(self.located_failure_point, LocatedFailurePoint):
            raise TypeError("located_failure_point must be a LocatedFailurePoint")
        if not self.ranked_hypotheses:
            raise ValueError("ranked_hypotheses must not be empty")
        if len(self.ranked_hypotheses) > MAX_DIAGNOSIS_HYPOTHESES:
            raise ValueError(f"ranked_hypotheses exceeds limit {MAX_DIAGNOSIS_HYPOTHESES}")
        if any(
            not isinstance(hypothesis, DiagnosisHypothesis) for hypothesis in self.ranked_hypotheses
        ):
            raise TypeError("ranked_hypotheses must contain DiagnosisHypothesis values")
        _validate_string_tuple(
            self.missing_evidence,
            "missing_evidence",
            maximum=MAX_DIAGNOSIS_LIST_ITEMS,
        )
        _validate_string_tuple(
            self.recommended_next_steps,
            "recommended_next_steps",
            maximum=MAX_DIAGNOSIS_LIST_ITEMS,
        )
        if not isinstance(self.authoritative, bool):
            raise TypeError("authoritative must be a boolean")
        if self.authoritative:
            raise ValueError("diagnosis reports must remain non-authoritative")
        if self.status is not DiagnosisStatus.ADVISORY:
            raise ValueError("diagnosis report status must be advisory")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "diagnosis_id": self.diagnosis_id,
            "run_id": self.run_id,
            "incident_id": self.incident_id,
            "created_at": self.created_at,
            "diagnostic_slice_digest": self.diagnostic_slice_digest,
            "summary": self.summary,
            "located_failure_point": self.located_failure_point.to_dict(),
            "ranked_hypotheses": [hypothesis.to_dict() for hypothesis in self.ranked_hypotheses],
            "missing_evidence": list(self.missing_evidence),
            "recommended_next_steps": list(self.recommended_next_steps),
            "agent_identity": self.agent_identity,
            "model_identity": self.model_identity,
            "tool_version": self.tool_version,
            "runtime_code_identity": self.runtime_code_identity,
            "authoritative": self.authoritative,
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiagnosisReport:
        _reject_unknown(raw, _DIAGNOSIS_REPORT_FIELDS, "diagnosis report")
        location_raw = raw.get("located_failure_point")
        if not isinstance(location_raw, Mapping):
            raise TypeError("located_failure_point must be an object")
        hypotheses_raw = raw.get("ranked_hypotheses")
        if not isinstance(hypotheses_raw, list) or any(
            not isinstance(item, Mapping) for item in hypotheses_raw
        ):
            raise TypeError("ranked_hypotheses must be a list of objects")
        try:
            status = DiagnosisStatus(_required_string(raw, "status"))
        except ValueError as error:
            raise ValueError("diagnosis status is not supported") from error
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            diagnosis_id=_required_string(raw, "diagnosis_id"),
            run_id=_required_string(raw, "run_id"),
            incident_id=_optional_string(raw.get("incident_id"), "incident_id"),
            created_at=_required_string(raw, "created_at"),
            diagnostic_slice_digest=_required_string(raw, "diagnostic_slice_digest"),
            summary=_required_string(raw, "summary"),
            located_failure_point=LocatedFailurePoint.from_dict(
                cast(Mapping[str, object], location_raw)
            ),
            ranked_hypotheses=tuple(
                DiagnosisHypothesis.from_dict(cast(Mapping[str, object], item))
                for item in hypotheses_raw
            ),
            missing_evidence=_string_tuple(raw.get("missing_evidence"), "missing_evidence"),
            recommended_next_steps=_string_tuple(
                raw.get("recommended_next_steps"), "recommended_next_steps"
            ),
            agent_identity=_required_string(raw, "agent_identity"),
            model_identity=_required_string(raw, "model_identity"),
            tool_version=_required_string(raw, "tool_version"),
            runtime_code_identity=_required_string(raw, "runtime_code_identity"),
            authoritative=_required_bool(raw, "authoritative"),
            status=status,
        )


_DIAGNOSIS_REPORT_FIELDS = {
    "schema_version",
    "diagnosis_id",
    "run_id",
    "incident_id",
    "created_at",
    "diagnostic_slice_digest",
    "summary",
    "located_failure_point",
    "ranked_hypotheses",
    "missing_evidence",
    "recommended_next_steps",
    "agent_identity",
    "model_identity",
    "tool_version",
    "runtime_code_identity",
    "authoritative",
    "status",
}


def _validate_string_tuple(values: tuple[str, ...], field_name: str, *, maximum: int) -> None:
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


def _optional_integer(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    _require_non_negative_integer(value, field_name)
    return cast(int, value)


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


def _require_bounded_string(value: object, field_name: str, *, maximum: int) -> None:
    _require_non_empty_string(value, field_name)
    if len(cast(str, value)) > maximum:
        raise ValueError(f"{field_name} exceeds character limit {maximum}")


def _require_non_negative_integer(value: object, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
