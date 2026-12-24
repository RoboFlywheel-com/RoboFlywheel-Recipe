"""Shared correlation and failure identity contracts for diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from recipe.common.core.errors import FailureAction, FailureCategory


@dataclass(frozen=True, slots=True)
class CorrelationContext:
    """Portable identifiers used to correlate one Run's diagnostic records."""

    run_id: str
    stage_name: str | None = None
    segment_name: str | None = None
    task_id: str | None = None
    attempt: int | None = None
    flow_generation: int | None = None
    node_id: str | None = None
    worker_id: str | None = None
    actor_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.run_id, "run_id")
        for field_name, value in (
            ("stage_name", self.stage_name),
            ("segment_name", self.segment_name),
            ("task_id", self.task_id),
            ("node_id", self.node_id),
            ("worker_id", self.worker_id),
            ("actor_id", self.actor_id),
        ):
            if value is not None:
                _require_non_empty_string(value, field_name)
        if self.attempt is not None:
            _require_integer(self.attempt, "attempt")
            if self.attempt <= 0:
                raise ValueError("attempt must be a positive integer or null")
        if self.flow_generation is not None:
            _require_integer(self.flow_generation, "flow_generation")
            if self.flow_generation < 0:
                raise ValueError("flow_generation must be a non-negative integer or null")

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "stage_name": self.stage_name,
            "segment_name": self.segment_name,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "flow_generation": self.flow_generation,
            "node_id": self.node_id,
            "worker_id": self.worker_id,
            "actor_id": self.actor_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CorrelationContext:
        _reject_unknown_fields(
            raw,
            {
                "run_id",
                "stage_name",
                "segment_name",
                "task_id",
                "attempt",
                "flow_generation",
                "node_id",
                "worker_id",
                "actor_id",
            },
            "correlation context",
        )
        return cls(
            run_id=_required_string(raw, "run_id"),
            stage_name=_optional_string(raw.get("stage_name"), "stage_name"),
            segment_name=_optional_string(raw.get("segment_name"), "segment_name"),
            task_id=_optional_string(raw.get("task_id"), "task_id"),
            attempt=_optional_integer(raw.get("attempt"), "attempt"),
            flow_generation=_optional_integer(
                raw.get("flow_generation"),
                "flow_generation",
            ),
            node_id=_optional_string(raw.get("node_id"), "node_id"),
            worker_id=_optional_string(raw.get("worker_id"), "worker_id"),
            actor_id=_optional_string(raw.get("actor_id"), "actor_id"),
        )


@dataclass(frozen=True, slots=True)
class FailureIdentity:
    """Stable machine-readable identity for one classified failure."""

    failure_category: FailureCategory
    error_type: str
    failure_signature: str
    failure_action: FailureAction

    def __post_init__(self) -> None:
        if not isinstance(self.failure_category, FailureCategory):
            raise TypeError("failure_category must be a FailureCategory")
        _require_non_empty_string(self.error_type, "error_type")
        _require_non_empty_string(self.failure_signature, "failure_signature")
        if not isinstance(self.failure_action, FailureAction):
            raise TypeError("failure_action must be a FailureAction")

    def to_dict(self) -> dict[str, str]:
        return {
            "failure_category": self.failure_category.value,
            "error_type": self.error_type,
            "failure_signature": self.failure_signature,
            "failure_action": self.failure_action.value,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FailureIdentity:
        _reject_unknown_fields(
            raw,
            {
                "failure_category",
                "error_type",
                "failure_signature",
                "failure_action",
            },
            "failure identity",
        )
        try:
            category = FailureCategory(_required_string(raw, "failure_category"))
        except ValueError as error:
            raise ValueError("failure_category is not supported") from error
        try:
            action = FailureAction(_required_string(raw, "failure_action"))
        except ValueError as error:
            raise ValueError("failure_action is not supported") from error
        return cls(
            failure_category=category,
            error_type=_required_string(raw, "error_type"),
            failure_signature=_required_string(raw, "failure_signature"),
            failure_action=action,
        )


def _reject_unknown_fields(
    raw: Mapping[str, object],
    allowed: set[str],
    contract_name: str,
) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{contract_name} contains unknown fields: {', '.join(unknown)}")


def _required_string(raw: Mapping[str, object], field_name: str) -> str:
    try:
        value = raw[field_name]
    except KeyError as error:
        raise ValueError(f"{field_name} is required") from error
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
    _require_integer(value, field_name)
    return cast(int, value)


def _require_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _require_integer(value: object, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
