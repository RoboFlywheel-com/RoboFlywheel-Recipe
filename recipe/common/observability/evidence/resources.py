"""Bounded resource samples and sticky aggregate evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.evidence.run_models import ResourceHighWatermark

RESOURCE_SAMPLE_SCHEMA_VERSION = "resource-sample/v1"
MAX_RESOURCE_METRICS = 64
MAX_RESOURCE_COUNTERS = 64
MAX_UNAVAILABLE_RESOURCES = 32
MAX_EXIT_REASONS = 32

RESOURCE_EVIDENCE_UNITS: dict[str, str] = {
    "process_rss_bytes": "bytes",
    "process_max_rss_bytes": "bytes",
    "process_cpu_seconds_total": "seconds",
    "cgroup_memory_current_bytes": "bytes",
    "cgroup_memory_peak_bytes": "bytes",
    "cgroup_memory_limit_bytes": "bytes",
    "cgroup_cpu_usage_seconds_total": "seconds",
    "cgroup_cpu_user_seconds_total": "seconds",
    "cgroup_cpu_system_seconds_total": "seconds",
    "cgroup_cpu_throttled_seconds_total": "seconds",
    "run_disk_used_bytes": "bytes",
    "run_disk_free_bytes": "bytes",
    "rss_bytes": "bytes",
    "object_store_bytes": "bytes",
    "gpu_memory_used_bytes": "bytes",
    "gpu_memory_total_bytes": "bytes",
    "gpu_utilization_ratio": "ratio",
    "ray_object_store_used_bytes": "bytes",
    "ray_object_store_available_bytes": "bytes",
    "ray_object_store_capacity_bytes": "bytes",
}
_RESOURCE_UNITS = frozenset(
    {"count", "ratio", "seconds", "bytes", "cores", "gpus", "percent", "resource"}
)


@dataclass(frozen=True, slots=True)
class ResourceSample:
    captured_at: str
    metrics: tuple[tuple[str, float], ...] = ()
    counters: tuple[tuple[str, int], ...] = ()
    unavailable: tuple[tuple[str, str], ...] = ()
    exit_reasons: tuple[str, ...] = ()
    schema_version: str = RESOURCE_SAMPLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RESOURCE_SAMPLE_SCHEMA_VERSION:
            raise ValueError(f"unsupported resource sample schema: {self.schema_version!r}")
        _timestamp(self.captured_at)
        _number_pairs(self.metrics, "metrics", MAX_RESOURCE_METRICS)
        _counter_pairs(self.counters, "counters", MAX_RESOURCE_COUNTERS)
        _text_pairs(self.unavailable, "unavailable", MAX_UNAVAILABLE_RESOURCES)
        if len(self.exit_reasons) > MAX_EXIT_REASONS:
            raise ValueError(f"exit_reasons exceeds limit {MAX_EXIT_REASONS}")
        if len(self.exit_reasons) != len(set(self.exit_reasons)):
            raise ValueError("exit_reasons must not contain duplicates")
        for reason in self.exit_reasons:
            _text(reason, "exit_reason")

    @classmethod
    def create(
        cls,
        *,
        captured_at: str,
        metrics: Mapping[str, int | float] | None = None,
        counters: Mapping[str, int] | None = None,
        unavailable: Mapping[str, str] | None = None,
        exit_reasons: tuple[str, ...] = (),
    ) -> ResourceSample:
        return cls(
            captured_at=captured_at,
            metrics=tuple(sorted((name, float(value)) for name, value in (metrics or {}).items())),
            counters=tuple(sorted((name, value) for name, value in (counters or {}).items())),
            unavailable=tuple(
                sorted(
                    (
                        sanitize_text(name, limit=128),
                        sanitize_text(reason, limit=512),
                    )
                    for name, reason in (unavailable or {}).items()
                )
            ),
            exit_reasons=tuple(sanitize_text(reason, limit=512) for reason in exit_reasons),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "captured_at": self.captured_at,
            "metrics": dict(self.metrics),
            "counters": dict(self.counters),
            "unavailable": dict(self.unavailable),
            "exit_reasons": list(self.exit_reasons),
        }


@dataclass(frozen=True, slots=True)
class ResourceAggregate:
    sample_count: int
    high_watermarks: tuple[ResourceHighWatermark, ...]
    counters: tuple[tuple[str, int], ...]
    unavailable: tuple[tuple[str, str], ...]
    exit_reasons: tuple[str, ...]
    last_trusted_at: str | None


class ResourceAccumulator:
    def __init__(self) -> None:
        self._sample_count = 0
        self._high_watermarks: dict[str, float] = {}
        self._units: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        self._unavailable: dict[str, str] = {}
        self._exit_reasons: list[str] = []
        self._last_trusted_at: str | None = None

    def observe(
        self,
        sample: ResourceSample,
        *,
        metric_units: Mapping[str, str] | None = None,
    ) -> None:
        units = dict(RESOURCE_EVIDENCE_UNITS)
        units.update(metric_units or {})
        self._sample_count += 1
        for name, value in sample.metrics:
            unit = units.get(name)
            if unit not in _RESOURCE_UNITS:
                self._unavailable[f"unit:{name}"] = "resource metric unit unavailable"
                continue
            previous = self._high_watermarks.get(name)
            if previous is None or value > previous:
                self._high_watermarks[name] = value
            self._units[name] = sanitize_text(unit, limit=64)
        for name, value in sample.counters:
            self._counters[name] = max(value, self._counters.get(name, 0))
        self._unavailable.update(sample.unavailable)
        for reason in sample.exit_reasons:
            if reason not in self._exit_reasons and len(self._exit_reasons) < MAX_EXIT_REASONS:
                self._exit_reasons.append(reason)
        self._last_trusted_at = sample.captured_at

    def snapshot(self) -> ResourceAggregate:
        return ResourceAggregate(
            sample_count=self._sample_count,
            high_watermarks=tuple(
                ResourceHighWatermark(name, value, self._units[name])
                for name, value in sorted(self._high_watermarks.items())
            ),
            counters=tuple(sorted(self._counters.items())),
            unavailable=tuple(sorted(self._unavailable.items())),
            exit_reasons=tuple(self._exit_reasons),
            last_trusted_at=self._last_trusted_at,
        )


def _number_pairs(values: tuple[tuple[str, float], ...], name: str, maximum: int) -> None:
    _bounded_pairs(values, name, maximum)
    for key, value in values:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name}.{key} must be a finite non-negative number")


def _counter_pairs(values: tuple[tuple[str, int], ...], name: str, maximum: int) -> None:
    _bounded_pairs(values, name, maximum)
    for key, value in values:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name}.{key} must be a non-negative integer")


def _text_pairs(values: tuple[tuple[str, str], ...], name: str, maximum: int) -> None:
    _bounded_pairs(values, name, maximum)
    for key, value in values:
        _text(value, f"{name}.{key}")


def _bounded_pairs(values: tuple[tuple[str, object], ...], name: str, maximum: int) -> None:
    if len(values) > maximum:
        raise ValueError(f"{name} exceeds limit {maximum}")
    keys = [key for key, _ in values]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{name} keys must be unique")
    for key in keys:
        _text(key, f"{name} key")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > 2048:
        raise ValueError(f"{name} exceeds limit 2048")


def _timestamp(value: str) -> None:
    _text(value, "captured_at")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("captured_at must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError("captured_at must be timezone-aware")
