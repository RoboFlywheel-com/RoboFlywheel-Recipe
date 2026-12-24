"""Closed metric catalog and observation validation."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType

from recipe.common.observability.metrics.models import (
    MAX_METRIC_LABEL_VALUE_LENGTH,
    METRIC_OBSERVATION_SCHEMA_VERSION,
    MetricAggregation,
    MetricDescriptor,
    MetricKind,
    MetricObservation,
    MetricQuality,
    MetricScope,
    MetricUnit,
    RecordingRuleDescriptor,
)

_CANONICAL_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*\Z")
_PROMETHEUS_NAME_PATTERN = re.compile(r"roboflywheel_[a-z][a-z0-9_]*\Z")
_RECORDING_RULE_PATTERN = re.compile(r"roboflywheel:[a-z][a-z0-9_:]*\Z")
_LABEL_PATTERN = re.compile(r"[a-z][a-z0-9_]*\Z")

ALLOWED_METRIC_LABELS = frozenset(
    {
        "action",
        "category",
        "component",
        "health",
        "outcome",
        "physical_group",
        "quality",
        "reason",
        "resource",
        "run_id",
        "scope",
        "segment",
        "sink",
        "stage",
        "state",
    }
)

FORBIDDEN_METRIC_LABELS = frozenset(
    {
        "actor",
        "actor_id",
        "attempt",
        "checksum",
        "dataset",
        "dataset_id",
        "episode",
        "episode_uid",
        "error",
        "error_message",
        "error_signature",
        "error_type",
        "failure_signature",
        "message",
        "node_id",
        "path",
        "pid",
        "process_id",
        "signature",
        "task",
        "task_id",
        "uri",
        "user",
        "user_id",
        "user_value",
        "worker",
        "worker_id",
    }
)

_RUN_ID_SCOPES = frozenset({MetricScope.RUN, MetricScope.LOGICAL_STAGE, MetricScope.PHYSICAL_GROUP})
_EXPECTED_AGGREGATION = {
    MetricKind.COUNTER: MetricAggregation.SUM,
    MetricKind.GAUGE: MetricAggregation.LATEST,
    MetricKind.HISTOGRAM: MetricAggregation.HISTOGRAM,
}


@dataclass(frozen=True, slots=True)
class MetricCatalog:
    """An immutable, deterministic registry of writable metrics and query rules."""

    descriptors: tuple[MetricDescriptor, ...]
    recording_rules: tuple[RecordingRuleDescriptor, ...] = ()
    _by_canonical_name: Mapping[str, MetricDescriptor] = field(init=False, repr=False)
    _by_prometheus_name: Mapping[str, MetricDescriptor] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        canonical: dict[str, MetricDescriptor] = {}
        prometheus: dict[str, MetricDescriptor] = {}
        for descriptor in self.descriptors:
            _validate_descriptor(descriptor)
            if descriptor.canonical_name in canonical:
                raise ValueError(f"duplicate canonical metric name: {descriptor.canonical_name}")
            if descriptor.prometheus_name in prometheus:
                raise ValueError(f"duplicate Prometheus metric name: {descriptor.prometheus_name}")
            canonical[descriptor.canonical_name] = descriptor
            prometheus[descriptor.prometheus_name] = descriptor

        rule_names: set[str] = set()
        for rule in self.recording_rules:
            _validate_recording_rule(rule)
            if rule.name in rule_names or rule.name in prometheus:
                raise ValueError(f"duplicate Prometheus metric or rule name: {rule.name}")
            rule_names.add(rule.name)

        ordered = tuple(sorted(self.descriptors, key=lambda item: item.canonical_name))
        rules = tuple(sorted(self.recording_rules, key=lambda item: item.name))
        object.__setattr__(self, "descriptors", ordered)
        object.__setattr__(self, "recording_rules", rules)
        object.__setattr__(self, "_by_canonical_name", MappingProxyType(canonical))
        object.__setattr__(self, "_by_prometheus_name", MappingProxyType(prometheus))

    def __iter__(self) -> Iterator[MetricDescriptor]:
        return iter(self.descriptors)

    def __len__(self) -> int:
        return len(self.descriptors)

    def get(self, canonical_name: str) -> MetricDescriptor:
        try:
            return self._by_canonical_name[canonical_name]
        except KeyError as error:
            raise KeyError(f"unknown metric: {canonical_name!r}") from error

    def get_by_prometheus_name(self, prometheus_name: str) -> MetricDescriptor:
        try:
            return self._by_prometheus_name[prometheus_name]
        except KeyError as error:
            raise KeyError(f"unknown Prometheus metric: {prometheus_name!r}") from error

    def create_observation(
        self,
        metric_name: str,
        value: int | float,
        *,
        observed_at: str | None = None,
        monotonic_ns: int,
        labels: Mapping[str, str],
        scope: MetricScope | None = None,
    ) -> MetricObservation:
        descriptor = self.get(metric_name)
        provided_labels = dict(labels)
        observation = MetricObservation(
            metric_name=descriptor.canonical_name,
            kind=descriptor.kind,
            unit=descriptor.base_unit,
            value=value,
            observed_at=observed_at or datetime.now(timezone.utc).isoformat(),
            monotonic_ns=monotonic_ns,
            scope=scope or descriptor.scope,
            labels=tuple(
                (label, provided_labels[label])
                for label in descriptor.allowed_labels
                if label in provided_labels
            )
            + tuple(
                (label, provided_labels[label])
                for label in sorted(provided_labels.keys() - set(descriptor.allowed_labels))
            ),
        )
        self.validate_observation(observation)
        return observation

    def validate_observation(self, observation: MetricObservation) -> MetricDescriptor:
        if not isinstance(observation, MetricObservation):
            raise TypeError("observation must be a MetricObservation")
        if observation.schema_version != METRIC_OBSERVATION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported metric observation schema: {observation.schema_version!r}"
            )
        descriptor = self.get(observation.metric_name)
        if observation.kind is not descriptor.kind:
            raise ValueError("observation kind does not match the Metric Catalog")
        if observation.unit is not descriptor.base_unit:
            raise ValueError("observation unit does not match the Metric Catalog")
        if observation.scope is not descriptor.scope:
            raise ValueError("observation scope does not match the Metric Catalog")
        _validate_value(observation.value, descriptor)
        _validate_timestamp(observation.observed_at)
        if (
            not isinstance(observation.monotonic_ns, int)
            or isinstance(observation.monotonic_ns, bool)
            or observation.monotonic_ns < 0
        ):
            raise ValueError("monotonic_ns must be a non-negative integer")
        _validate_observation_labels(observation.labels, descriptor)
        return descriptor

    def normalized_labels(self, observation: MetricObservation) -> tuple[tuple[str, str], ...]:
        descriptor = self.validate_observation(observation)
        values = dict(observation.labels)
        return tuple((label, values[label]) for label in descriptor.allowed_labels)


def _validate_descriptor(descriptor: MetricDescriptor) -> None:
    if not isinstance(descriptor, MetricDescriptor):
        raise TypeError("catalog descriptors must be MetricDescriptor values")
    if not _CANONICAL_NAME_PATTERN.fullmatch(descriptor.canonical_name):
        raise ValueError(f"invalid canonical metric name: {descriptor.canonical_name!r}")
    if not _PROMETHEUS_NAME_PATTERN.fullmatch(descriptor.prometheus_name):
        raise ValueError(f"invalid Prometheus metric name: {descriptor.prometheus_name!r}")
    if not isinstance(descriptor.kind, MetricKind):
        raise ValueError("unsupported metric kind")
    if not isinstance(descriptor.base_unit, MetricUnit):
        raise ValueError("unsupported metric base unit")
    if not isinstance(descriptor.scope, MetricScope):
        raise ValueError("unsupported metric scope")
    if not isinstance(descriptor.aggregation, MetricAggregation):
        raise ValueError("unsupported metric aggregation")
    if descriptor.aggregation is not _EXPECTED_AGGREGATION[descriptor.kind]:
        raise ValueError(
            f"aggregation {descriptor.aggregation.value!r} is invalid for {descriptor.kind.value}"
        )
    _validate_prometheus_suffix(descriptor)
    _validate_labels(descriptor.allowed_labels, descriptor.scope)
    _require_text(descriptor.description, "description", maximum=512)


def _validate_prometheus_suffix(descriptor: MetricDescriptor) -> None:
    name = descriptor.prometheus_name
    base_name = name.removesuffix("_total")
    if descriptor.kind is MetricKind.COUNTER and not name.endswith("_total"):
        raise ValueError("counter Prometheus names must end in _total")
    if descriptor.kind is not MetricKind.COUNTER and name.endswith("_total"):
        raise ValueError("only counter Prometheus names may end in _total")
    if descriptor.kind is MetricKind.HISTOGRAM:
        if name.endswith(("_bucket", "_sum", "_count")):
            raise ValueError("histogram names must not include generated sample suffixes")
        if descriptor.base_unit not in {MetricUnit.SECONDS, MetricUnit.BYTES}:
            raise ValueError("histograms must use seconds or bytes as their base unit")
    if descriptor.kind is MetricKind.COUNTER and descriptor.base_unit not in {
        MetricUnit.COUNT,
        MetricUnit.SECONDS,
        MetricUnit.BYTES,
    }:
        raise ValueError("counters must use count, seconds, or bytes as their base unit")
    if descriptor.base_unit is MetricUnit.RESOURCE and descriptor.kind is not MetricKind.GAUGE:
        raise ValueError("resource quantities must be gauges")
    suffixes = {
        MetricUnit.SECONDS: "_seconds",
        MetricUnit.BYTES: "_bytes",
        MetricUnit.RATIO: "_ratio",
        MetricUnit.CORES: "_cores",
        MetricUnit.GPUS: "_gpus",
        MetricUnit.PERCENT: "_percent",
    }
    actual_suffix_unit = next(
        (unit for unit, suffix in suffixes.items() if base_name.endswith(suffix)),
        None,
    )
    if actual_suffix_unit is not None and actual_suffix_unit is not descriptor.base_unit:
        raise ValueError(
            f"Prometheus name suffix implies {actual_suffix_unit.value!r}, not "
            f"{descriptor.base_unit.value!r}"
        )
    expected_suffix = suffixes.get(descriptor.base_unit)
    if expected_suffix is not None and not base_name.endswith(expected_suffix):
        raise ValueError(
            f"Prometheus name for unit {descriptor.base_unit.value!r} must end in "
            f"{expected_suffix!r}"
        )


def _validate_labels(labels: tuple[str, ...], scope: MetricScope) -> None:
    if not isinstance(labels, tuple):
        raise TypeError("allowed_labels must be a tuple")
    if len(labels) != len(set(labels)):
        raise ValueError("allowed_labels must not contain duplicates")
    for label in labels:
        if not isinstance(label, str) or not _LABEL_PATTERN.fullmatch(label):
            raise ValueError(f"invalid metric label: {label!r}")
        if label in FORBIDDEN_METRIC_LABELS:
            raise ValueError(f"forbidden metric label: {label!r}")
        if label not in ALLOWED_METRIC_LABELS:
            raise ValueError(f"metric label is not in the closed allowlist: {label!r}")
    if "run_id" in labels and scope not in _RUN_ID_SCOPES:
        raise ValueError(f"run_id is not allowed for {scope.value} metrics")
    if "stage" in labels and scope is not MetricScope.LOGICAL_STAGE:
        raise ValueError("stage label is only allowed for logical-stage metrics")
    if "physical_group" in labels and scope not in {
        MetricScope.LOGICAL_STAGE,
        MetricScope.PHYSICAL_GROUP,
    }:
        raise ValueError("physical_group label is only allowed for stage/group metrics")


def _validate_recording_rule(rule: RecordingRuleDescriptor) -> None:
    if not isinstance(rule, RecordingRuleDescriptor):
        raise TypeError("recording rules must be RecordingRuleDescriptor values")
    if not _RECORDING_RULE_PATTERN.fullmatch(rule.name):
        raise ValueError(f"invalid recording rule name: {rule.name!r}")
    _require_text(rule.expression, "recording rule expression", maximum=1024)
    _validate_labels(rule.allowed_labels, MetricScope.LOGICAL_STAGE)
    _require_text(rule.description, "recording rule description", maximum=512)


def _validate_value(value: int | float, descriptor: MetricDescriptor) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("metric value must be an integer or float")
    if not math.isfinite(float(value)):
        raise ValueError("metric value must be finite")
    if descriptor.kind in {MetricKind.COUNTER, MetricKind.HISTOGRAM} and value < 0:
        raise ValueError(f"{descriptor.kind.value} observations must be non-negative")
    if descriptor.base_unit is MetricUnit.COUNT and not isinstance(value, int):
        raise TypeError("count metric values must be integers")
    if descriptor.base_unit is MetricUnit.RATIO and not 0 <= value <= 1:
        raise ValueError("ratio metric values must be between 0 and 1")


def _validate_observation_labels(
    labels: tuple[tuple[str, str], ...], descriptor: MetricDescriptor
) -> None:
    if not isinstance(labels, tuple):
        raise TypeError("observation labels must be a tuple")
    keys: list[str] = []
    for item in labels:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("observation labels must contain key/value tuples")
        key, value = item
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("metric label keys and values must be strings")
        _require_text(value, f"label {key!r}", maximum=MAX_METRIC_LABEL_VALUE_LENGTH)
        keys.append(key)
        if key == "quality" and value not in {item.value for item in MetricQuality}:
            raise ValueError(f"unsupported metric quality: {value!r}")
    if len(keys) != len(set(keys)):
        raise ValueError("observation labels must not contain duplicates")
    if set(keys) != set(descriptor.allowed_labels):
        missing = sorted(set(descriptor.allowed_labels) - set(keys))
        unknown = sorted(set(keys) - set(descriptor.allowed_labels))
        raise ValueError(
            f"metric labels do not match catalog; missing={missing}, unknown={unknown}"
        )


def _validate_timestamp(value: str) -> None:
    _require_text(value, "observed_at", maximum=64)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("observed_at must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError("observed_at must be timezone-aware")


def _require_text(value: object, name: str, *, maximum: int) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > maximum:
        raise ValueError(f"{name} exceeds limit {maximum}")


def _descriptor(
    canonical_name: str,
    prometheus_name: str,
    kind: MetricKind,
    base_unit: MetricUnit,
    scope: MetricScope,
    labels: tuple[str, ...],
    description: str,
) -> MetricDescriptor:
    aggregation = {
        MetricKind.COUNTER: MetricAggregation.SUM,
        MetricKind.GAUGE: MetricAggregation.LATEST,
        MetricKind.HISTOGRAM: MetricAggregation.HISTOGRAM,
    }[kind]
    return MetricDescriptor(
        canonical_name=canonical_name,
        prometheus_name=prometheus_name,
        kind=kind,
        base_unit=base_unit,
        scope=scope,
        allowed_labels=labels,
        aggregation=aggregation,
        description=description,
    )


_RESOURCE_METRICS = (
    ("process.rss_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("process.max_rss_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("process.cpu_seconds_total", MetricKind.COUNTER, MetricUnit.SECONDS),
    ("cgroup.memory.current_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("cgroup.memory.peak_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("cgroup.memory.limit_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("cgroup.memory.high_total", MetricKind.COUNTER, MetricUnit.COUNT),
    ("cgroup.memory.max_total", MetricKind.COUNTER, MetricUnit.COUNT),
    ("cgroup.memory.oom_total", MetricKind.COUNTER, MetricUnit.COUNT),
    ("cgroup.memory.oom_kill_total", MetricKind.COUNTER, MetricUnit.COUNT),
    ("cgroup.cpu.usage_seconds_total", MetricKind.COUNTER, MetricUnit.SECONDS),
    ("cgroup.cpu.user_seconds_total", MetricKind.COUNTER, MetricUnit.SECONDS),
    ("cgroup.cpu.system_seconds_total", MetricKind.COUNTER, MetricUnit.SECONDS),
    ("cgroup.cpu.periods_total", MetricKind.COUNTER, MetricUnit.COUNT),
    ("cgroup.cpu.throttled_periods_total", MetricKind.COUNTER, MetricUnit.COUNT),
    ("cgroup.cpu.throttled_seconds_total", MetricKind.COUNTER, MetricUnit.SECONDS),
    ("gpu.memory.used_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("gpu.memory.total_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("gpu.utilization_ratio", MetricKind.GAUGE, MetricUnit.RATIO),
    ("ray.cluster.cpu.capacity_cores", MetricKind.GAUGE, MetricUnit.CORES),
    ("ray.cluster.cpu.available_cores", MetricKind.GAUGE, MetricUnit.CORES),
    ("ray.cluster.gpu.capacity", MetricKind.GAUGE, MetricUnit.GPUS),
    ("ray.cluster.gpu.available", MetricKind.GAUGE, MetricUnit.GPUS),
    ("ray.cluster.memory.capacity_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("ray.cluster.memory.available_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("ray.object_store.capacity_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("ray.object_store.available_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("ray.object_store.used_bytes", MetricKind.GAUGE, MetricUnit.BYTES),
    ("ray.spill_bytes_total", MetricKind.COUNTER, MetricUnit.BYTES),
    ("ray.restore_bytes_total", MetricKind.COUNTER, MetricUnit.BYTES),
)


def _resource_prometheus_name(canonical_name: str, unit: MetricUnit) -> str:
    suffix = "_gpus" if unit is MetricUnit.GPUS and not canonical_name.endswith("gpus") else ""
    return "roboflywheel_" + canonical_name.replace(".", "_") + suffix


DEFAULT_METRIC_CATALOG = MetricCatalog(
    descriptors=(
        _descriptor(
            "run.info",
            "roboflywheel_run_info",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.RUN,
            ("run_id", "outcome", "health"),
            "Current run metadata; the observed value is one.",
        ),
        _descriptor(
            "run.episodes",
            "roboflywheel_run_episodes",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.RUN,
            ("run_id", "state"),
            "Current Episode accounting partition by bounded state.",
        ),
        _descriptor(
            "run.completion_ratio",
            "roboflywheel_run_completion_ratio",
            MetricKind.GAUGE,
            MetricUnit.RATIO,
            MetricScope.RUN,
            ("run_id",),
            "Current run completion ratio from zero through one.",
        ),
        _descriptor(
            "run.last_progress_age_seconds",
            "roboflywheel_run_last_progress_age_seconds",
            MetricKind.GAUGE,
            MetricUnit.SECONDS,
            MetricScope.RUN,
            ("run_id",),
            "Elapsed time since the last authoritative progress update.",
        ),
        _descriptor(
            "stage.input_episodes_total",
            "roboflywheel_stage_input_episodes_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group"),
            "Episodes that actually entered a logical Stage.",
        ),
        _descriptor(
            "stage.output_episodes_total",
            "roboflywheel_stage_output_episodes_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group", "outcome"),
            "Terminal logical Stage outputs by bounded outcome.",
        ),
        _descriptor(
            "stage.batches_total",
            "roboflywheel_stage_batches_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group", "outcome"),
            "Completed logical Stage batches by bounded outcome.",
        ),
        _descriptor(
            "stage.attempts_total",
            "roboflywheel_stage_attempts_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group", "outcome"),
            "Execution attempts, which are distinct from Episode completion.",
        ),
        _descriptor(
            "stage.retries_total",
            "roboflywheel_stage_retries_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group", "category"),
            "Logical Stage retries by bounded failure category.",
        ),
        _descriptor(
            "stage.attempt.service_duration_seconds",
            "roboflywheel_stage_attempt_duration_seconds",
            MetricKind.HISTOGRAM,
            MetricUnit.SECONDS,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group", "outcome"),
            "Service time for one child Stage execution attempt.",
        ),
        _descriptor(
            "stage.batch.elapsed_seconds",
            "roboflywheel_stage_batch_duration_seconds",
            MetricKind.HISTOGRAM,
            MetricUnit.SECONDS,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group", "outcome"),
            "Elapsed time for a StageAdapter batch, including framework overhead.",
        ),
        _descriptor(
            "stage.active_wall_time_seconds",
            "roboflywheel_stage_active_wall_time_seconds",
            MetricKind.GAUGE,
            MetricUnit.SECONDS,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "physical_group"),
            "Logical Stage active wall span; overlapping Stages are not additive.",
        ),
        _descriptor(
            "physical_group.parallelism",
            "roboflywheel_physical_group_parallelism",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "physical_group"),
            "Current effective parallelism for a physical execution group.",
        ),
        _descriptor(
            "physical_group.in_flight",
            "roboflywheel_physical_group_in_flight",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "physical_group"),
            "Current in-flight work for a physical execution group.",
        ),
        _descriptor(
            "physical_group.workers",
            "roboflywheel_physical_group_workers",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "physical_group", "state"),
            "Physical execution workers by bounded lifecycle state.",
        ),
        _descriptor(
            "physical_group.resource_wait_seconds_total",
            "roboflywheel_physical_group_resource_wait_seconds_total",
            MetricKind.COUNTER,
            MetricUnit.SECONDS,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "physical_group", "reason"),
            "Completed resource-admission wait time by bounded reason.",
        ),
        _descriptor(
            "physical_group.backpressure_seconds_total",
            "roboflywheel_physical_group_backpressure_seconds_total",
            MetricKind.COUNTER,
            MetricUnit.SECONDS,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "physical_group", "reason"),
            "Completed backpressure intervals by bounded reason.",
        ),
        _descriptor(
            "stage.resource.requested",
            "roboflywheel_resource_requested",
            MetricKind.GAUGE,
            MetricUnit.RESOURCE,
            MetricScope.LOGICAL_STAGE,
            ("run_id", "stage", "resource", "quality"),
            "Declared logical Stage resource quantity; resource selects its typed unit.",
        ),
        _descriptor(
            "physical_group.resource.allocated",
            "roboflywheel_resource_allocated",
            MetricKind.GAUGE,
            MetricUnit.RESOURCE,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "physical_group", "resource", "quality"),
            "Allocated physical-group resource quantity; resource selects its typed unit.",
        ),
        _descriptor(
            "observability.dropped_records_total",
            "roboflywheel_observability_dropped_records_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.OBSERVER,
            ("sink", "reason"),
            "Observability records rejected or dropped without changing pipeline results.",
        ),
        _descriptor(
            "observability.export_errors_total",
            "roboflywheel_observability_export_errors_total",
            MetricKind.COUNTER,
            MetricUnit.COUNT,
            MetricScope.OBSERVER,
            ("sink",),
            "Sink or exporter failures isolated from pipeline control flow.",
        ),
        _descriptor(
            "observability.metric_available",
            "roboflywheel_observability_metric_available",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.RUN,
            ("run_id", "resource", "scope", "component", "quality"),
            "One when a typed resource fact is available and zero when explicitly unavailable.",
        ),
        _descriptor(
            "observability.physical_group_metric_available",
            "roboflywheel_observability_physical_group_metric_available",
            MetricKind.GAUGE,
            MetricUnit.COUNT,
            MetricScope.PHYSICAL_GROUP,
            ("run_id", "resource", "physical_group", "component", "quality"),
            "Availability of an exclusively owned physical-group resource fact.",
        ),
        *tuple(
            _descriptor(
                canonical_name,
                _resource_prometheus_name(canonical_name, unit),
                kind,
                unit,
                MetricScope.RUN,
                ("run_id", "scope", "component", "quality"),
                "Typed resource observation sampled once by the Runtime-owned session.",
            )
            for canonical_name, kind, unit in _RESOURCE_METRICS
        ),
        *tuple(
            _descriptor(
                f"physical_group.{canonical_name}",
                "roboflywheel_physical_group_"
                + _resource_prometheus_name(canonical_name, unit).removeprefix("roboflywheel_"),
                kind,
                unit,
                MetricScope.PHYSICAL_GROUP,
                ("run_id", "physical_group", "component", "quality"),
                "Exclusively owned physical-group resource observation.",
            )
            for canonical_name, kind, unit in _RESOURCE_METRICS
        ),
    ),
    recording_rules=(
        RecordingRuleDescriptor(
            name="roboflywheel:stage_input_episodes_per_second:rate",
            expression="rate(roboflywheel_stage_input_episodes_total[window])",
            allowed_labels=("run_id", "stage", "physical_group"),
            description="Input Episode throughput derived from the monotonic counter.",
        ),
        RecordingRuleDescriptor(
            name="roboflywheel:stage_output_episodes_per_second:rate",
            expression="rate(roboflywheel_stage_output_episodes_total[window])",
            allowed_labels=("run_id", "stage", "physical_group", "outcome"),
            description="Output Episode throughput derived from the monotonic counter.",
        ),
    ),
)
