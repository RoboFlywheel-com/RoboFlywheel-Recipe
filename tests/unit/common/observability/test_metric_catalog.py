from __future__ import annotations

import math
from dataclasses import replace

import pytest

from recipe.common.observability.metrics import (
    ALLOWED_METRIC_LABELS,
    DEFAULT_METRIC_CATALOG,
    FORBIDDEN_METRIC_LABELS,
    MAX_METRIC_LABEL_VALUE_LENGTH,
    MetricAggregation,
    MetricCatalog,
    MetricDescriptor,
    MetricKind,
    MetricObservation,
    MetricScope,
    MetricUnit,
)

EXPECTED_PROMETHEUS_METRICS = {
    "roboflywheel_run_info",
    "roboflywheel_run_episodes",
    "roboflywheel_run_completion_ratio",
    "roboflywheel_run_last_progress_age_seconds",
    "roboflywheel_stage_input_episodes_total",
    "roboflywheel_stage_output_episodes_total",
    "roboflywheel_stage_batches_total",
    "roboflywheel_stage_attempts_total",
    "roboflywheel_stage_retries_total",
    "roboflywheel_stage_attempt_duration_seconds",
    "roboflywheel_stage_batch_duration_seconds",
    "roboflywheel_stage_active_wall_time_seconds",
    "roboflywheel_physical_group_parallelism",
    "roboflywheel_physical_group_in_flight",
    "roboflywheel_physical_group_workers",
    "roboflywheel_physical_group_resource_wait_seconds_total",
    "roboflywheel_physical_group_backpressure_seconds_total",
    "roboflywheel_resource_requested",
    "roboflywheel_resource_allocated",
    "roboflywheel_observability_dropped_records_total",
    "roboflywheel_observability_export_errors_total",
    "roboflywheel_observability_metric_available",
    "roboflywheel_process_rss_bytes",
    "roboflywheel_process_max_rss_bytes",
    "roboflywheel_process_cpu_seconds_total",
    "roboflywheel_cgroup_memory_current_bytes",
    "roboflywheel_cgroup_memory_peak_bytes",
    "roboflywheel_cgroup_memory_limit_bytes",
    "roboflywheel_cgroup_memory_high_total",
    "roboflywheel_cgroup_memory_max_total",
    "roboflywheel_cgroup_memory_oom_total",
    "roboflywheel_cgroup_memory_oom_kill_total",
    "roboflywheel_cgroup_cpu_usage_seconds_total",
    "roboflywheel_cgroup_cpu_user_seconds_total",
    "roboflywheel_cgroup_cpu_system_seconds_total",
    "roboflywheel_cgroup_cpu_periods_total",
    "roboflywheel_cgroup_cpu_throttled_periods_total",
    "roboflywheel_cgroup_cpu_throttled_seconds_total",
    "roboflywheel_gpu_memory_used_bytes",
    "roboflywheel_gpu_memory_total_bytes",
    "roboflywheel_gpu_utilization_ratio",
    "roboflywheel_ray_cluster_cpu_capacity_cores",
    "roboflywheel_ray_cluster_cpu_available_cores",
    "roboflywheel_ray_cluster_gpu_capacity_gpus",
    "roboflywheel_ray_cluster_gpu_available_gpus",
    "roboflywheel_ray_cluster_memory_capacity_bytes",
    "roboflywheel_ray_cluster_memory_available_bytes",
    "roboflywheel_ray_object_store_capacity_bytes",
    "roboflywheel_ray_object_store_available_bytes",
    "roboflywheel_ray_object_store_used_bytes",
    "roboflywheel_ray_spill_bytes_total",
    "roboflywheel_ray_restore_bytes_total",
}
EXPECTED_PROMETHEUS_METRICS.add("roboflywheel_observability_physical_group_metric_available")
EXPECTED_PROMETHEUS_METRICS.update(
    "roboflywheel_physical_group_" + name.removeprefix("roboflywheel_")
    for name in tuple(EXPECTED_PROMETHEUS_METRICS)
    if name.startswith(
        (
            "roboflywheel_process_",
            "roboflywheel_cgroup_",
            "roboflywheel_gpu_",
            "roboflywheel_ray_",
        )
    )
)

EXPECTED_RECORDING_RULES = {
    "roboflywheel:stage_input_episodes_per_second:rate",
    "roboflywheel:stage_output_episodes_per_second:rate",
}


def _stage_input(*, value: int = 1, monotonic_ns: int = 1) -> MetricObservation:
    return DEFAULT_METRIC_CATALOG.create_observation(
        "stage.input_episodes_total",
        value,
        observed_at="2026-09-20T00:00:00+00:00",
        monotonic_ns=monotonic_ns,
        labels={"run_id": "run-1", "stage": "decode", "physical_group": "fusion[a+b]"},
    )


def test_default_metric_catalog_exactly_enumerates_first_batch() -> None:
    assert {item.prometheus_name for item in DEFAULT_METRIC_CATALOG} == (
        EXPECTED_PROMETHEUS_METRICS
    )
    assert {item.name for item in DEFAULT_METRIC_CATALOG.recording_rules} == (
        EXPECTED_RECORDING_RULES
    )
    assert tuple(item.canonical_name for item in DEFAULT_METRIC_CATALOG) == tuple(
        sorted(item.canonical_name for item in DEFAULT_METRIC_CATALOG)
    )

    for descriptor in DEFAULT_METRIC_CATALOG:
        assert DEFAULT_METRIC_CATALOG.get(descriptor.canonical_name) is descriptor
        assert (
            DEFAULT_METRIC_CATALOG.get_by_prometheus_name(descriptor.prometheus_name) is descriptor
        )
        assert descriptor.description
        assert descriptor.allowed_labels


def test_recording_rules_are_metadata_and_cannot_be_observed() -> None:
    with pytest.raises(KeyError, match="unknown metric"):
        DEFAULT_METRIC_CATALOG.create_observation(
            "roboflywheel:stage_input_episodes_per_second:rate",
            1.0,
            monotonic_ns=1,
            labels={},
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"prometheus_name": "custom_metric"}, "invalid Prometheus"),
        ({"prometheus_name": "roboflywheel_stage_input_episodes"}, "must end in _total"),
        ({"base_unit": MetricUnit.SECONDS}, "must end in '_seconds'"),
        ({"prometheus_name": "roboflywheel_stage_input_seconds_total"}, "implies 'seconds'"),
        (
            {"kind": MetricKind.GAUGE, "aggregation": MetricAggregation.LATEST},
            "only counter",
        ),
        ({"aggregation": MetricAggregation.LATEST}, "invalid for counter"),
        ({"scope": "pipeline"}, "unsupported metric scope"),
        ({"allowed_labels": ("episode_uid",)}, "forbidden metric label"),
        ({"allowed_labels": ("customer_value",)}, "closed allowlist"),
        ({"allowed_labels": ("run_id", "run_id")}, "duplicates"),
    ],
)
def test_catalog_rejects_invalid_descriptor_contracts(
    change: dict[str, object], message: str
) -> None:
    descriptor = DEFAULT_METRIC_CATALOG.get("stage.input_episodes_total")
    with pytest.raises((TypeError, ValueError), match=message):
        MetricCatalog((replace(descriptor, **change),))


def test_catalog_rejects_duplicate_names_and_invalid_histogram_suffixes() -> None:
    descriptor = DEFAULT_METRIC_CATALOG.get("stage.batch.elapsed_seconds")
    with pytest.raises(ValueError, match="duplicate canonical"):
        MetricCatalog((descriptor, descriptor))

    duplicate_prometheus = replace(
        DEFAULT_METRIC_CATALOG.get("run.info"),
        canonical_name="run.second_info",
        prometheus_name="roboflywheel_run_episodes",
    )
    with pytest.raises(ValueError, match="duplicate Prometheus"):
        MetricCatalog((DEFAULT_METRIC_CATALOG.get("run.episodes"), duplicate_prometheus))

    with pytest.raises(ValueError, match="generated sample suffixes"):
        MetricCatalog((replace(descriptor, prometheus_name="roboflywheel_stage_time_bucket"),))
    with pytest.raises(ValueError, match="seconds or bytes"):
        MetricCatalog((replace(descriptor, base_unit=MetricUnit.COUNT),))


def test_catalog_closes_label_identity_space() -> None:
    assert {"episode_uid", "task_id", "attempt", "worker_id", "actor_id"} <= (
        FORBIDDEN_METRIC_LABELS
    )
    assert {"node_id", "pid", "error_message", "path", "uri", "checksum"} <= (
        FORBIDDEN_METRIC_LABELS
    )
    assert FORBIDDEN_METRIC_LABELS.isdisjoint(ALLOWED_METRIC_LABELS)

    observer = DEFAULT_METRIC_CATALOG.get("observability.export_errors_total")
    with pytest.raises(ValueError, match="run_id is not allowed"):
        MetricCatalog((replace(observer, allowed_labels=("run_id", "sink")),))


def test_observation_is_typed_normalized_and_catalog_validated() -> None:
    observation = DEFAULT_METRIC_CATALOG.create_observation(
        "stage.output_episodes_total",
        3,
        observed_at="2026-09-20T08:00:00+08:00",
        monotonic_ns=42,
        labels={
            "outcome": "success",
            "physical_group": "fusion[a+b]",
            "stage": "a",
            "run_id": "run-1",
        },
    )

    assert observation.kind is MetricKind.COUNTER
    assert observation.unit is MetricUnit.COUNT
    assert observation.scope is MetricScope.LOGICAL_STAGE
    assert observation.labels == (
        ("run_id", "run-1"),
        ("stage", "a"),
        ("physical_group", "fusion[a+b]"),
        ("outcome", "success"),
    )
    assert DEFAULT_METRIC_CATALOG.validate_observation(observation).canonical_name == (
        "stage.output_episodes_total"
    )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_observation_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        DEFAULT_METRIC_CATALOG.create_observation(
            "stage.attempt.service_duration_seconds",
            value,
            monotonic_ns=1,
            labels={
                "run_id": "run-1",
                "stage": "a",
                "physical_group": "a",
                "outcome": "success",
            },
        )


@pytest.mark.parametrize(
    ("metric_name", "value", "message"),
    [
        ("stage.input_episodes_total", -1, "counter observations"),
        ("stage.attempt.service_duration_seconds", -0.1, "histogram observations"),
        ("run.episodes", 1.5, "count metric values"),
        ("run.completion_ratio", 1.1, "between 0 and 1"),
    ],
)
def test_observation_rejects_invalid_value_semantics(
    metric_name: str, value: int | float, message: str
) -> None:
    descriptor = DEFAULT_METRIC_CATALOG.get(metric_name)
    labels = {label: "value" for label in descriptor.allowed_labels}
    with pytest.raises((TypeError, ValueError), match=message):
        DEFAULT_METRIC_CATALOG.create_observation(
            metric_name,
            value,
            monotonic_ns=1,
            labels=labels,
        )


def test_observation_rejects_unknown_missing_duplicate_and_long_labels() -> None:
    with pytest.raises(ValueError, match="missing=.*physical_group"):
        DEFAULT_METRIC_CATALOG.create_observation(
            "stage.input_episodes_total",
            1,
            monotonic_ns=1,
            labels={"run_id": "run-1", "stage": "a"},
        )
    with pytest.raises(ValueError, match="unknown=.*task_id"):
        DEFAULT_METRIC_CATALOG.create_observation(
            "stage.input_episodes_total",
            1,
            monotonic_ns=1,
            labels={
                "run_id": "run-1",
                "stage": "a",
                "physical_group": "a",
                "task_id": "task-1",
            },
        )

    valid = _stage_input()
    with pytest.raises(ValueError, match="duplicates"):
        DEFAULT_METRIC_CATALOG.validate_observation(
            replace(valid, labels=valid.labels + (("stage", "again"),))
        )
    with pytest.raises(ValueError, match=f"limit {MAX_METRIC_LABEL_VALUE_LENGTH}"):
        DEFAULT_METRIC_CATALOG.validate_observation(
            replace(
                valid,
                labels=(
                    ("run_id", "x" * (MAX_METRIC_LABEL_VALUE_LENGTH + 1)),
                    ("stage", "a"),
                    ("physical_group", "a"),
                ),
            )
        )


def test_observation_rejects_invalid_quality_time_scope_kind_and_unit() -> None:
    quality = DEFAULT_METRIC_CATALOG.create_observation(
        "stage.resource.requested",
        2.0,
        monotonic_ns=1,
        labels={
            "run_id": "run-1",
            "stage": "a",
            "resource": "cpu",
            "quality": "declared",
        },
    )
    quality_labels = dict(quality.labels)
    quality_labels["quality"] = "actual"
    with pytest.raises(ValueError, match="unsupported metric quality"):
        DEFAULT_METRIC_CATALOG.validate_observation(
            replace(quality, labels=tuple(quality_labels.items()))
        )

    valid = _stage_input()
    invalid_observations = (
        (replace(valid, observed_at="not-a-time"), "ISO-8601"),
        (replace(valid, monotonic_ns=-1), "non-negative integer"),
        (replace(valid, monotonic_ns=1.5), "non-negative integer"),
        (replace(valid, scope=MetricScope.RUN), "scope does not match"),
        (replace(valid, kind=MetricKind.GAUGE), "kind does not match"),
        (replace(valid, unit=MetricUnit.SECONDS), "unit does not match"),
    )
    for observation, message in invalid_observations:
        with pytest.raises(ValueError, match=message):
            DEFAULT_METRIC_CATALOG.validate_observation(observation)


def test_unknown_metrics_fail_before_export() -> None:
    valid = _stage_input()
    with pytest.raises(KeyError, match="unknown metric"):
        DEFAULT_METRIC_CATALOG.validate_observation(
            replace(valid, metric_name="stage.user_defined_total")
        )


def test_descriptor_fields_are_immutable() -> None:
    descriptor: MetricDescriptor = DEFAULT_METRIC_CATALOG.get("run.info")
    with pytest.raises(AttributeError):
        descriptor.canonical_name = "changed"  # type: ignore[misc]
