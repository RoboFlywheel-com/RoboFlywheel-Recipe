"""Frozen scalar conditions and per-Episode execution decisions."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

from recipe.common.core.errors import ConfigurationError, ContractError
from recipe.common.core.models import Episode, GovernanceOutcome


@dataclass(frozen=True, slots=True)
class StageCondition:
    stage: str
    kind: str
    key: str
    minimum: int | float
    maximum: int | float
    include_min: bool = True
    include_max: bool = True

    def __post_init__(self) -> None:
        if any(
            not isinstance(v, str) or not v.strip() or v != v.strip()
            for v in (self.stage, self.key)
        ):
            raise ConfigurationError("when.field stage/key must be non-empty trimmed strings")
        if not isinstance(self.kind, str) or self.kind not in {"score", "attribute"}:
            raise ConfigurationError("when.field.kind must be score or numeric attribute")
        for value in (self.minimum, self.maximum):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ConfigurationError("when.range bounds must be finite numbers")
        if not isinstance(self.include_min, bool) or not isinstance(self.include_max, bool):
            raise ConfigurationError("when.range include_min/include_max must be booleans")
        if self.minimum > self.maximum or (
            self.minimum == self.maximum and not (self.include_min and self.include_max)
        ):
            raise ConfigurationError("when.range must not be reversed or empty")

    @classmethod
    def from_dict(cls, raw: object) -> StageCondition:
        if not isinstance(raw, Mapping) or set(raw) != {"field", "range"}:
            raise ConfigurationError("when must contain exactly field and range")
        field, interval = raw["field"], raw["range"]
        if not isinstance(field, Mapping) or set(field) != {"stage", "kind", "key"}:
            raise ConfigurationError("when.field must contain exactly stage, kind and key")
        if (
            not isinstance(interval, Mapping)
            or not {"min", "max"}.issubset(interval)
            or set(interval) - {"min", "max", "include_min", "include_max"}
        ):
            raise ConfigurationError(
                "when.range requires min/max and optional include_min/include_max"
            )
        return cls(
            field["stage"],
            field["kind"],
            field["key"],
            interval["min"],
            interval["max"],
            interval.get("include_min", True),
            interval.get("include_max", True),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "field": {"stage": self.stage, "kind": self.kind, "key": self.key},
            "range": {
                "min": self.minimum,
                "max": self.maximum,
                "include_min": self.include_min,
                "include_max": self.include_max,
            },
        }


def decision_message(reason_code: str, **facts: object) -> str:
    return json.dumps(
        {"version": 1, "reason_code": reason_code, **facts},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True, slots=True)
class StageExecutionRule:
    requires: tuple[str, ...] = ()
    when: StageCondition | None = None
    on_false: str = "skip_remaining"

    def evaluate(self, episode: Episode, stage_name: str) -> tuple[bool, str | None]:
        """Record skips, returning whether to invoke business logic and missing-input evidence."""
        if not episode.is_active:
            if (
                episode.skip_remaining_stage is not None
                and episode.terminal_outcome is GovernanceOutcome.SKIPPED
            ):
                episode.record_skipped(
                    stage_name,
                    decision_message(
                        "remaining_skipped", trigger_stage=episode.skip_remaining_stage
                    ),
                )
                return False, None
            return True, None
        outcomes = {record.stage_name: record.outcome for record in episode.governance}
        for upstream in self.requires:
            outcome = outcomes.get(upstream)
            if outcome is GovernanceOutcome.SKIPPED:
                episode.record_skipped(
                    stage_name, decision_message("upstream_skipped", upstream_stage=upstream)
                )
                return False, None
            if outcome is not GovernanceOutcome.PASSED:
                raise ContractError(
                    f"stage={stage_name} episode_uid={episode.episode_uid}: "
                    f"required Stage {upstream!r} has no successful outcome"
                )
        condition = self.when
        if condition is None:
            return True, None
        values = episode.scores if condition.kind == "score" else episode.attributes
        matches = [
            item.value
            for item in values
            if item.stage_name == condition.stage and item.name == condition.key
        ]
        if len(matches) > 1:
            raise ContractError(
                f"stage={stage_name}: ambiguous conditional value {condition.key!r}"
            )
        facts = {"input_stage": condition.stage, "kind": condition.kind, "key": condition.key}
        if not matches or matches[0] is None:
            return True, decision_message("condition_input_missing", action="run", **facts)
        value = matches[0]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ContractError(
                f"stage={stage_name} episode_uid={episode.episode_uid}: "
                "conditional input must be a finite number"
            )
        lower = value >= condition.minimum if condition.include_min else value > condition.minimum
        upper = value <= condition.maximum if condition.include_max else value < condition.maximum
        if lower and upper:
            return True, None
        message = decision_message(
            "condition_not_met",
            action=self.on_false,
            value=value,
            **facts,
            min=condition.minimum,
            max=condition.maximum,
            include_min=condition.include_min,
            include_max=condition.include_max,
        )
        if self.on_false == "skip_remaining":
            episode.mark_remaining_skipped(stage_name, message)
        else:
            episode.record_skipped(stage_name, message)
        return False, None
