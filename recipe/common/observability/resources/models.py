"""Immutable contracts for backend-neutral resource observations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Final

from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.metrics.models import MetricQuality, MetricUnit

RESOURCE_OBSERVATION_SCHEMA_VERSION = "resource-observation/v1"
RESOURCE_SAMPLE_SCHEMA_VERSION = "resource-observation-sample/v1"
RESOURCE_PROVIDER_API_VERSION = "resource-provider/v1"
RESOURCE_SAMPLING_API_VERSION = "resource-sampling-session/v1"
MAX_RESOURCE_OBSERVATIONS = 256
MAX_RESOURCE_TEXT = 256
MAX_UNAVAILABLE_REASON = 512
_METRIC_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*\Z")


class ResourceMetricKind(str, Enum):
    GAUGE = "gauge"
    COUNTER = "counter"


class ResourceScope(str, Enum):
    OBSERVER = "observer"
    NODE = "node"
    DEVICE = "device"
    PHYSICAL_GROUP = "physical_group"


@dataclass(frozen=True, slots=True)
class ResourceMetricDescriptor:
    canonical_name: str
    kind: ResourceMetricKind
    unit: MetricUnit
    high_watermark: bool


def _descriptor(
    name: str,
    kind: ResourceMetricKind,
    unit: MetricUnit,
    *,
    high_watermark: bool = True,
) -> ResourceMetricDescriptor:
    return ResourceMetricDescriptor(name, kind, unit, high_watermark)


RESOURCE_METRIC_CATALOG: Final = MappingProxyType(
    {
        item.canonical_name: item
        for item in (
            _descriptor("process.rss_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("process.max_rss_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor(
                "process.cpu_seconds_total", ResourceMetricKind.COUNTER, MetricUnit.SECONDS
            ),
            _descriptor("cgroup.memory.current_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("cgroup.memory.peak_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("cgroup.memory.limit_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("cgroup.memory.high_total", ResourceMetricKind.COUNTER, MetricUnit.COUNT),
            _descriptor("cgroup.memory.max_total", ResourceMetricKind.COUNTER, MetricUnit.COUNT),
            _descriptor("cgroup.memory.oom_total", ResourceMetricKind.COUNTER, MetricUnit.COUNT),
            _descriptor(
                "cgroup.memory.oom_kill_total", ResourceMetricKind.COUNTER, MetricUnit.COUNT
            ),
            _descriptor(
                "cgroup.cpu.usage_seconds_total", ResourceMetricKind.COUNTER, MetricUnit.SECONDS
            ),
            _descriptor(
                "cgroup.cpu.user_seconds_total", ResourceMetricKind.COUNTER, MetricUnit.SECONDS
            ),
            _descriptor(
                "cgroup.cpu.system_seconds_total", ResourceMetricKind.COUNTER, MetricUnit.SECONDS
            ),
            _descriptor("cgroup.cpu.periods_total", ResourceMetricKind.COUNTER, MetricUnit.COUNT),
            _descriptor(
                "cgroup.cpu.throttled_periods_total", ResourceMetricKind.COUNTER, MetricUnit.COUNT
            ),
            _descriptor(
                "cgroup.cpu.throttled_seconds_total", ResourceMetricKind.COUNTER, MetricUnit.SECONDS
            ),
            _descriptor("gpu.memory.used_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("gpu.memory.total_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("gpu.utilization_ratio", ResourceMetricKind.GAUGE, MetricUnit.RATIO),
            _descriptor(
                "ray.cluster.cpu.capacity_cores", ResourceMetricKind.GAUGE, MetricUnit.CORES
            ),
            _descriptor(
                "ray.cluster.cpu.available_cores", ResourceMetricKind.GAUGE, MetricUnit.CORES
            ),
            _descriptor("ray.cluster.gpu.capacity", ResourceMetricKind.GAUGE, MetricUnit.GPUS),
            _descriptor("ray.cluster.gpu.available", ResourceMetricKind.GAUGE, MetricUnit.GPUS),
            _descriptor(
                "ray.cluster.memory.capacity_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES
            ),
            _descriptor(
                "ray.cluster.memory.available_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES
            ),
            _descriptor(
                "ray.object_store.capacity_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES
            ),
            _descriptor(
                "ray.object_store.available_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES
            ),
            _descriptor("ray.object_store.used_bytes", ResourceMetricKind.GAUGE, MetricUnit.BYTES),
            _descriptor("ray.spill_bytes_total", ResourceMetricKind.COUNTER, MetricUnit.BYTES),
            _descriptor("ray.restore_bytes_total", ResourceMetricKind.COUNTER, MetricUnit.BYTES),
        )
    }
)


@dataclass(frozen=True, slots=True)
class ExclusiveProcessOwnership:
    """Proof that a sampled process/device is exclusively owned by one physical group."""

    physical_group: str

    def __post_init__(self) -> None:
        _text(self.physical_group, "physical_group")


@dataclass(frozen=True, slots=True)
class ResourceObservation:
    """One measured value or one explicit unavailability fact, never both."""

    metric_name: str
    kind: ResourceMetricKind
    unit: MetricUnit
    observed_at: str
    scope: ResourceScope
    source: str
    quality: MetricQuality
    value: int | float | None = None
    unavailable_reason: str | None = None
    subject: str | None = None
    physical_group: str | None = None
    counter_reset_id: str | None = None
    schema_version: str = RESOURCE_OBSERVATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RESOURCE_OBSERVATION_SCHEMA_VERSION:
            raise ValueError(f"unsupported resource observation schema: {self.schema_version!r}")
        descriptor = RESOURCE_METRIC_CATALOG.get(self.metric_name)
        if descriptor is None or not _METRIC_NAME.fullmatch(self.metric_name):
            raise ValueError(f"unknown resource metric: {self.metric_name!r}")
        if self.kind is not descriptor.kind or self.unit is not descriptor.unit:
            raise ValueError("resource observation kind/unit does not match the resource catalog")
        _timestamp(self.observed_at)
        _text(self.source, "source")
        _optional_text(self.subject, "subject")
        _optional_text(self.physical_group, "physical_group")
        _optional_text(self.counter_reset_id, "counter_reset_id")
        if (self.value is None) == (self.unavailable_reason is None):
            raise ValueError("exactly one of value or unavailable_reason is required")
        if self.value is not None:
            if not isinstance(self.value, (int, float)) or isinstance(self.value, bool):
                raise TypeError("resource value must be numeric")
            if not math.isfinite(float(self.value)) or self.value < 0:
                raise ValueError("resource value must be finite and non-negative")
            if self.unit is MetricUnit.COUNT and not isinstance(self.value, int):
                raise TypeError("count resource values must be integers")
            if self.unit is MetricUnit.RATIO and not 0 <= self.value <= 1:
                raise ValueError("ratio resource values must be between zero and one")
        else:
            assert self.unavailable_reason is not None
            cleaned = sanitize_text(self.unavailable_reason, limit=MAX_UNAVAILABLE_REASON)
            if not cleaned:
                raise ValueError("unavailable_reason must be non-empty")
            object.__setattr__(self, "unavailable_reason", cleaned)
        if self.scope is ResourceScope.PHYSICAL_GROUP:
            if self.physical_group is None:
                raise ValueError("physical-group observations require physical_group")
        elif self.physical_group is not None:
            raise ValueError("physical_group requires physical-group scope")
        if self.kind is ResourceMetricKind.GAUGE and self.counter_reset_id is not None:
            raise ValueError("counter_reset_id is only valid for counters")

    @property
    def available(self) -> bool:
        return self.value is not None


@dataclass(frozen=True, slots=True)
class ResourceObservationSample:
    observed_at: str
    observations: tuple[ResourceObservation, ...]
    schema_version: str = RESOURCE_SAMPLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RESOURCE_SAMPLE_SCHEMA_VERSION:
            raise ValueError(f"unsupported resource sample schema: {self.schema_version!r}")
        _timestamp(self.observed_at)
        if len(self.observations) > MAX_RESOURCE_OBSERVATIONS:
            raise ValueError(f"resource observations exceed limit {MAX_RESOURCE_OBSERVATIONS}")
        identities: set[tuple[object, ...]] = set()
        for observation in self.observations:
            if not isinstance(observation, ResourceObservation):
                raise TypeError("observations must contain ResourceObservation values")
            identity = (
                observation.metric_name,
                observation.scope,
                observation.source,
                observation.subject,
                observation.physical_group,
            )
            if identity in identities:
                raise ValueError(f"duplicate resource observation identity: {identity!r}")
            identities.add(identity)


def observation(
    metric_name: str,
    *,
    observed_at: str,
    source: str,
    scope: ResourceScope,
    value: int | float | None = None,
    unavailable_reason: str | None = None,
    quality: MetricQuality = MetricQuality.OBSERVED,
    subject: str | None = None,
    physical_group: str | None = None,
    counter_reset_id: str | None = None,
) -> ResourceObservation:
    descriptor = RESOURCE_METRIC_CATALOG[metric_name]
    return ResourceObservation(
        metric_name=metric_name,
        kind=descriptor.kind,
        unit=descriptor.unit,
        observed_at=observed_at,
        scope=scope,
        source=source,
        quality=quality,
        value=value,
        unavailable_reason=unavailable_reason,
        subject=subject,
        physical_group=physical_group,
        counter_reset_id=counter_reset_id,
    )


def resolve_scope(
    ownership: ExclusiveProcessOwnership | None,
    *,
    default: ResourceScope,
) -> tuple[ResourceScope, str | None]:
    if ownership is None:
        return default, None
    return ResourceScope.PHYSICAL_GROUP, ownership.physical_group


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > MAX_RESOURCE_TEXT:
        raise ValueError(f"{name} exceeds limit {MAX_RESOURCE_TEXT}")


def _optional_text(value: str | None, name: str) -> None:
    if value is not None:
        _text(value, name)


def _timestamp(value: str) -> None:
    _text(value, "observed_at")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("observed_at must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError("observed_at must be timezone-aware")
