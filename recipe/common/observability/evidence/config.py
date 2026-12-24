"""Runtime-owned, bounded configuration for optional Run evidence collection."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

EC_EVIDENCE_ENABLED = "EC_EVIDENCE_ENABLED"
EC_EVIDENCE_SAMPLE_SECONDS = "EC_EVIDENCE_SAMPLE_SECONDS"
EC_EVIDENCE_POST_WINDOW_SECONDS = "EC_EVIDENCE_POST_WINDOW_SECONDS"
EC_EVIDENCE_RING_SLOTS = "EC_EVIDENCE_RING_SLOTS"
EC_EVIDENCE_SLOT_BYTES = "EC_EVIDENCE_SLOT_BYTES"
EC_EVIDENCE_MAX_INCIDENTS = "EC_EVIDENCE_MAX_INCIDENTS"
EC_EVIDENCE_EPISODE_SAMPLES = "EC_EVIDENCE_EPISODE_SAMPLES"

_HARD_MAX_SAMPLE_SECONDS = 300.0
_HARD_MAX_POST_WINDOW_SECONDS = 600.0
_HARD_MAX_RING_SLOTS = 120
_HARD_MAX_SLOT_BYTES = 2 * 1024 * 1024
_HARD_MAX_INCIDENTS = 32
_HARD_MAX_EPISODE_SAMPLES = 64


class EvidenceConfigurationError(ValueError):
    """Raised when an ``EC_EVIDENCE_*`` environment value violates its contract."""


@dataclass(frozen=True, slots=True)
class EvidenceConfig:
    enabled: bool = True
    sample_interval_seconds: float = 30.0
    post_event_window_seconds: float = 60.0
    ring_slots: int = 20
    slot_bytes: int = 256 * 1024
    max_incidents: int = 16
    max_episode_samples: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        _bounded_positive_number(
            self.sample_interval_seconds,
            "sample_interval_seconds",
            _HARD_MAX_SAMPLE_SECONDS,
        )
        _bounded_non_negative_number(
            self.post_event_window_seconds,
            "post_event_window_seconds",
            _HARD_MAX_POST_WINDOW_SECONDS,
        )
        _bounded_positive_int(self.ring_slots, "ring_slots", _HARD_MAX_RING_SLOTS)
        _bounded_positive_int(self.slot_bytes, "slot_bytes", _HARD_MAX_SLOT_BYTES)
        _bounded_positive_int(self.max_incidents, "max_incidents", _HARD_MAX_INCIDENTS)
        _bounded_positive_int(
            self.max_episode_samples,
            "max_episode_samples",
            _HARD_MAX_EPISODE_SAMPLES,
        )

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> EvidenceConfig:
        retired = {
            EC_EVIDENCE_POST_WINDOW_SECONDS,
            EC_EVIDENCE_RING_SLOTS,
            EC_EVIDENCE_SLOT_BYTES,
            EC_EVIDENCE_MAX_INCIDENTS,
            EC_EVIDENCE_EPISODE_SAMPLES,
            "EC_EVIDENCE_MAX_BYTES",
        } & set(environment)
        if retired:
            raise EvidenceConfigurationError(f"retired Evidence settings: {sorted(retired)}")
        try:
            return cls(
                enabled=_parse_bool(environment.get(EC_EVIDENCE_ENABLED, "1")),
                sample_interval_seconds=_parse_float(
                    environment.get(EC_EVIDENCE_SAMPLE_SECONDS, "30.0"),
                    EC_EVIDENCE_SAMPLE_SECONDS,
                ),
            )
        except (TypeError, ValueError) as error:
            raise EvidenceConfigurationError(str(error)) from error


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{EC_EVIDENCE_ENABLED} must be a boolean")


def _parse_float(value: str, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _bounded_positive_number(value: object, name: str, maximum: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value <= 0
        or value > maximum
    ):
        raise ValueError(f"{name} must be > 0 and <= {maximum:g}")


def _bounded_non_negative_number(value: object, name: str, maximum: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < 0
        or value > maximum
    ):
        raise ValueError(f"{name} must be >= 0 and <= {maximum:g}")


def _bounded_positive_int(value: object, name: str, maximum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value > maximum:
        raise ValueError(f"{name} must be > 0 and <= {maximum}")
