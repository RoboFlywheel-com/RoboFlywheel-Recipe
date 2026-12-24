from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace

import pytest

from recipe.common.observability.metrics import (
    DEFAULT_METRIC_CATALOG,
    FanoutMetricSink,
    InMemoryMetricSink,
    MetricObservation,
    MetricSinkHealth,
    NullMetricSink,
)


def _observation(
    metric_name: str,
    value: int | float,
    *,
    monotonic_ns: int,
    labels: dict[str, str],
) -> MetricObservation:
    return DEFAULT_METRIC_CATALOG.create_observation(
        metric_name,
        value,
        observed_at=f"2026-09-20T00:00:{monotonic_ns % 60:02d}+00:00",
        monotonic_ns=monotonic_ns,
        labels=labels,
    )


def _stage_labels(**extra: str) -> dict[str, str]:
    return {"run_id": "run-1", "stage": "decode", "physical_group": "fusion[a+b]", **extra}


def test_in_memory_sink_aggregates_counter_latest_gauge_and_histogram() -> None:
    sink = InMemoryMetricSink(series_limit=8)
    assert sink.record(
        _observation("stage.input_episodes_total", 2, monotonic_ns=1, labels=_stage_labels())
    )
    assert sink.record(
        _observation("stage.input_episodes_total", 3, monotonic_ns=2, labels=_stage_labels())
    )
    assert sink.record(
        _observation("stage.active_wall_time_seconds", 4.0, monotonic_ns=4, labels=_stage_labels())
    )
    assert sink.record(
        _observation("stage.active_wall_time_seconds", 99.0, monotonic_ns=3, labels=_stage_labels())
    )
    for index, value in enumerate((0.25, 0.75, 0.5), start=5):
        assert sink.record(
            _observation(
                "stage.attempt.service_duration_seconds",
                value,
                monotonic_ns=index,
                labels=_stage_labels(outcome="success"),
            )
        )

    snapshot = sink.snapshot()
    assert [item.metric_name for item in snapshot.series] == sorted(
        item.metric_name for item in snapshot.series
    )
    by_name = {item.metric_name: item for item in snapshot.series}
    assert by_name["stage.input_episodes_total"].value == 5
    assert by_name["stage.active_wall_time_seconds"].value == 4.0
    histogram = by_name["stage.attempt.service_duration_seconds"]
    assert histogram.value is None
    assert histogram.count == 3
    assert histogram.sum == 1.5
    assert histogram.minimum == 0.25
    assert histogram.maximum == 0.75
    assert not hasattr(histogram, "samples")
    assert snapshot.health.accepted_observations == 7


def test_snapshots_are_immutable_copies() -> None:
    sink = InMemoryMetricSink(series_limit=1)
    observation = _observation(
        "stage.input_episodes_total", 1, monotonic_ns=1, labels=_stage_labels()
    )
    sink.record(observation)
    first = sink.snapshot()
    sink.record(replace(observation, monotonic_ns=2))
    second = sink.snapshot()

    assert first.series[0].value == 1
    assert second.series[0].value == 2
    with pytest.raises(FrozenInstanceError):
        first.series[0].value = 100  # type: ignore[misc]


def test_series_limit_rejects_overflow_without_evicting_or_merging() -> None:
    sink = InMemoryMetricSink(series_limit=1)
    first = _observation("stage.input_episodes_total", 1, monotonic_ns=1, labels=_stage_labels())
    overflow = _observation(
        "stage.input_episodes_total",
        1,
        monotonic_ns=2,
        labels={"run_id": "run-2", "stage": "decode", "physical_group": "decode"},
    )

    assert sink.record(first)
    assert not sink.record(overflow)
    assert sink.record(replace(first, monotonic_ns=3))
    snapshot = sink.snapshot()
    assert len(snapshot.series) == 1
    assert snapshot.series[0].value == 2
    assert snapshot.health.rejected_observations == 1
    assert snapshot.health.overflow_rejections == 1
    assert snapshot.health.degraded


@pytest.mark.parametrize("series_limit", [0, -1, 1.5, True])
def test_series_limit_must_be_a_positive_integer(series_limit: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        InMemoryMetricSink(series_limit=series_limit)  # type: ignore[arg-type]


def test_close_is_idempotent_and_record_after_close_is_visible() -> None:
    sink = InMemoryMetricSink(series_limit=1)
    sink.close()
    sink.close()

    assert not sink.record(
        _observation("stage.input_episodes_total", 1, monotonic_ns=1, labels=_stage_labels())
    )
    assert sink.health.closed
    assert sink.health.closed_rejections == 1
    assert sink.health.rejected_observations == 1

    null = NullMetricSink()
    null.close()
    null.close()
    assert not null.record(
        _observation("stage.input_episodes_total", 1, monotonic_ns=1, labels=_stage_labels())
    )
    assert null.health.closed_rejections == 1


class _ExplodingSink:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def health(self) -> MetricSinkHealth:
        return MetricSinkHealth(
            sink="exploding",
            closed=False,
            degraded=True,
            accepted_observations=0,
            rejected_observations=self.calls,
            overflow_rejections=0,
            closed_rejections=0,
            export_errors=self.calls,
            first_error_type="OSError" if self.calls else None,
            last_error_type="OSError" if self.calls else None,
        )

    def record(self, observation: MetricObservation) -> bool:
        del observation
        self.calls += 1
        raise OSError("export failed")

    def close(self) -> None:
        raise OSError("close failed")


def test_fanout_isolates_sink_failures_and_exposes_health() -> None:
    broken = _ExplodingSink()
    memory = InMemoryMetricSink(series_limit=2)
    fanout = FanoutMetricSink((broken, memory))
    observation = _observation(
        "stage.input_episodes_total", 1, monotonic_ns=1, labels=_stage_labels()
    )

    assert fanout.record(observation)
    assert memory.snapshot().series[0].value == 1
    assert fanout.health.export_errors == 1
    assert fanout.health.rejected_observations == 1
    assert fanout.health.degraded

    fanout.close()
    fanout.close()
    assert fanout.health.export_errors == 2
    assert fanout.health.closed


def test_invalid_observation_fails_before_fanout_reaches_children() -> None:
    broken = _ExplodingSink()
    memory = InMemoryMetricSink(series_limit=2)
    fanout = FanoutMetricSink((broken, memory))
    valid = _observation("stage.input_episodes_total", 1, monotonic_ns=1, labels=_stage_labels())

    with pytest.raises(ValueError, match="non-negative"):
        fanout.record(replace(valid, value=-1))
    assert broken.calls == 0
    assert memory.snapshot().series == ()
    assert fanout.health.export_errors == 0


def test_concurrent_recording_has_exact_totals_and_stable_cardinality() -> None:
    sink = InMemoryMetricSink(series_limit=1)

    def record_batch(offset: int) -> None:
        for index in range(1_000):
            accepted = sink.record(
                _observation(
                    "stage.input_episodes_total",
                    1,
                    monotonic_ns=offset + index,
                    labels=_stage_labels(),
                )
            )
            assert accepted

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(record_batch, (index * 1_000 for index in range(8))))

    snapshot = sink.snapshot()
    assert len(snapshot.series) == 1
    assert snapshot.series[0].value == 8_000
    assert snapshot.health.accepted_observations == 8_000
    assert snapshot.health.rejected_observations == 0


def test_metrics_core_and_null_sink_import_without_optional_backends() -> None:
    script = """
import importlib.abc
import sys

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'prometheus_client', 'ray', 'pynvml', 'oss2'}:
            raise ImportError(f'blocked optional backend: {fullname}')
        return None

sys.meta_path.insert(0, BlockOptional())
from recipe.common.observability.metrics import DEFAULT_METRIC_CATALOG, NullMetricSink
sink = NullMetricSink()
observation = DEFAULT_METRIC_CATALOG.create_observation(
    'observability.export_errors_total',
    1,
    monotonic_ns=1,
    labels={'sink': 'test'},
)
assert sink.record(observation)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
