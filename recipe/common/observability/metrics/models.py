"""Immutable backend-neutral metric contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

METRIC_OBSERVATION_SCHEMA_VERSION = "metric-observation/v1"
MAX_METRIC_LABEL_VALUE_LENGTH = 128


class MetricKind(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class MetricUnit(str, Enum):
    COUNT = "count"
    RATIO = "ratio"
    SECONDS = "seconds"
    BYTES = "bytes"
    CORES = "cores"
    GPUS = "gpus"
    PERCENT = "percent"
    RESOURCE = "resource"


class MetricScope(str, Enum):
    RUN = "run"
    LOGICAL_STAGE = "logical_stage"
    PHYSICAL_GROUP = "physical_group"
    NODE = "node"
    OBSERVER = "observer"


class MetricAggregation(str, Enum):
    SUM = "sum"
    LATEST = "latest"
    HISTOGRAM = "histogram"


class MetricQuality(str, Enum):
    DECLARED = "declared"
    ALLOCATED = "allocated"
    OBSERVED = "observed"
    ESTIMATED = "estimated"


@dataclass(frozen=True, slots=True)
class MetricDescriptor:
    """One closed metric definition from the stable catalog."""

    canonical_name: str
    prometheus_name: str
    kind: MetricKind
    base_unit: MetricUnit
    scope: MetricScope
    allowed_labels: tuple[str, ...]
    aggregation: MetricAggregation
    description: str


@dataclass(frozen=True, slots=True)
class RecordingRuleDescriptor:
    """Prometheus query metadata; recording rules are never writable observations."""

    name: str
    expression: str
    allowed_labels: tuple[str, ...]
    description: str


@dataclass(frozen=True, slots=True)
class MetricObservation:
    """A typed metric sample that must be validated by its catalog before export."""

    metric_name: str
    kind: MetricKind
    unit: MetricUnit
    value: int | float
    observed_at: str
    monotonic_ns: int
    scope: MetricScope
    labels: tuple[tuple[str, str], ...]
    schema_version: str = METRIC_OBSERVATION_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class MetricSeriesSnapshot:
    """Immutable bounded aggregate for one metric/label identity."""

    metric_name: str
    prometheus_name: str
    kind: MetricKind
    unit: MetricUnit
    scope: MetricScope
    labels: tuple[tuple[str, str], ...]
    value: int | float | None
    count: int | None
    sum: int | float | None
    minimum: int | float | None
    maximum: int | float | None
    last_observed_at: str
    last_monotonic_ns: int


@dataclass(frozen=True, slots=True)
class MetricSinkHealth:
    """Structured, bounded health state for a best-effort metrics sink."""

    sink: str
    closed: bool
    degraded: bool
    accepted_observations: int
    rejected_observations: int
    overflow_rejections: int
    closed_rejections: int
    export_errors: int
    first_error_type: str | None
    last_error_type: str | None


@dataclass(frozen=True, slots=True)
class InMemoryMetricSnapshot:
    series: tuple[MetricSeriesSnapshot, ...]
    health: MetricSinkHealth
