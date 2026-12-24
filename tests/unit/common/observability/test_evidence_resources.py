from __future__ import annotations

import pytest

from recipe.common.observability.evidence.resources import ResourceAccumulator, ResourceSample


def test_resource_accumulator_keeps_peak_and_sticky_counters() -> None:
    accumulator = ResourceAccumulator()
    accumulator.observe(
        ResourceSample.create(
            captured_at="2026-09-09T00:00:00Z",
            metrics={"rss_bytes": 200, "object_store_bytes": 50},
            counters={"oom_kill": 1, "spill_bytes": 100},
            exit_reasons=("worker_exit_137",),
        ),
        metric_units={"rss_bytes": "bytes", "object_store_bytes": "bytes"},
    )
    accumulator.observe(
        ResourceSample.create(
            captured_at="2026-09-09T00:00:30Z",
            metrics={"rss_bytes": 100, "object_store_bytes": 80},
            counters={"oom_kill": 0, "spill_bytes": 300},
            unavailable={"gpu": "NVML unavailable"},
        ),
        metric_units={"rss_bytes": "bytes", "object_store_bytes": "bytes"},
    )

    aggregate = accumulator.snapshot()
    assert dict((item.metric, item.value) for item in aggregate.high_watermarks) == {
        "object_store_bytes": 80,
        "rss_bytes": 200,
    }
    assert dict(aggregate.counters) == {"oom_kill": 1, "spill_bytes": 300}
    assert aggregate.exit_reasons == ("worker_exit_137",)
    assert aggregate.last_trusted_at == "2026-09-09T00:00:30Z"


def test_resource_sample_sanitizes_unavailable_reason() -> None:
    sample = ResourceSample.create(
        captured_at="2026-09-09T00:00:00Z",
        unavailable={"ray": "token=super-secret"},
    )

    assert "super-secret" not in dict(sample.unavailable)["ray"]


def test_resource_sample_rejects_negative_cumulative_counter() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        ResourceSample.create(captured_at="2026-09-09T00:00:00Z", counters={"oom_kill": -1})


def test_resource_accumulator_uses_stable_units_and_never_defaults_to_count() -> None:
    accumulator = ResourceAccumulator()
    accumulator.observe(
        ResourceSample.create(
            captured_at="2026-09-09T00:00:00Z",
            metrics={
                "process_rss_bytes": 1024,
                "process_cpu_seconds_total": 2.5,
                "gpu_utilization_ratio": 0.5,
                "unknown_measure": 9,
            },
        )
    )

    aggregate = accumulator.snapshot()
    units = {item.metric: item.unit for item in aggregate.high_watermarks}
    assert units == {
        "gpu_utilization_ratio": "ratio",
        "process_cpu_seconds_total": "seconds",
        "process_rss_bytes": "bytes",
    }
    assert dict(aggregate.unavailable)["unit:unknown_measure"] == (
        "resource metric unit unavailable"
    )
