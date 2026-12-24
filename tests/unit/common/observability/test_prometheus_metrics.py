from __future__ import annotations

import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import Counter
from prometheus_client.parser import text_string_to_metric_families

from recipe.common.observability.metrics import DEFAULT_METRIC_CATALOG
from recipe.common.observability.metrics.config import MetricsConfig, PrometheusConfig
from recipe.common.observability.metrics.models import (
    MetricKind,
    MetricObservation,
    MetricScope,
    MetricUnit,
)
from recipe.common.observability.metrics.prometheus import (
    PROMETHEUS_DEVELOPMENT_BUCKETS_V1,
    PrometheusMetricController,
)


class _Clock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _controller(
    *,
    port: int | None = None,
    clock: _Clock | None = None,
    ttl: float = 300.0,
    max_terminal_runs: int = 1,
) -> PrometheusMetricController:
    return PrometheusMetricController(
        MetricsConfig(
            enabled=True,
            prometheus=PrometheusConfig(
                port=_free_port() if port is None else port,
                terminal_ttl_seconds=ttl,
                max_terminal_runs=max_terminal_runs,
            ),
        ),
        monotonic=clock or _Clock(),
    )


def _observation(
    metric_name: str,
    value: int | float,
    labels: dict[str, str],
    *,
    monotonic_ns: int = 1,
) -> MetricObservation:
    return DEFAULT_METRIC_CATALOG.create_observation(
        metric_name,
        value,
        observed_at="2026-09-20T00:00:00+00:00",
        monotonic_ns=monotonic_ns,
        labels=labels,
    )


def _scrape(controller: PrometheusMetricController) -> str:
    assert controller.endpoint is not None
    with urllib.request.urlopen(controller.endpoint, timeout=2) as response:
        assert response.status == 200
        return response.read().decode("utf-8")


def _sample_map(payload: str) -> dict[str, list[Any]]:
    return {
        family.name: family.samples
        for family in text_string_to_metric_families(payload)
        if family.samples
    }


def test_disabled_and_core_imports_do_not_load_prometheus_or_start_threads() -> None:
    repository = Path(__file__).parents[4]
    script = """
import importlib.abc
import sys
import threading

class BlockPrometheus(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'prometheus_client' or fullname.startswith('prometheus_client.'):
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, BlockPrometheus())
before = {thread.ident for thread in threading.enumerate()}
from recipe.common.observability.metrics.config import MetricsConfig
from recipe.common.observability.metrics.prometheus import PrometheusMetricController
controller = PrometheusMetricController(MetricsConfig())
assert controller.start() is False
assert controller.endpoint is None
assert before == {thread.ident for thread in threading.enumerate()}
assert not any(name.startswith('prometheus_client') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_enabled_missing_extra_degrades_without_port_or_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.common.observability.metrics import prometheus

    port = _free_port()
    before = {thread.ident for thread in threading.enumerate()}
    controller = _controller(port=port)

    def missing() -> None:
        raise ModuleNotFoundError("prometheus_client")

    monkeypatch.setattr(prometheus, "_load_prometheus_api", missing)

    assert controller.start() is False
    assert controller.health.degraded is True
    assert controller.health.export_errors == 1
    assert before == {thread.ident for thread in threading.enumerate()}
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


def test_http_exposition_maps_catalog_with_exact_labels_and_histogram_buckets() -> None:
    global_metric_name = "test_global_registry_isolation_total"
    Counter(global_metric_name, "must not leak").inc()
    controller = _controller()
    assert controller.start() is True
    assert controller.start() is True
    assert controller.register_run("run-1") is True
    try:
        assert controller.record(
            _observation(
                "stage.input_episodes_total",
                3,
                {"run_id": "run-1", "stage": "decode", "physical_group": "fusion-1"},
            )
        )
        assert controller.record(
            _observation(
                "run.completion_ratio",
                0.5,
                {"run_id": "run-1"},
            )
        )
        histogram_labels = {
            "run_id": "run-1",
            "stage": "decode",
            "physical_group": "fusion-1",
            "outcome": "success",
        }
        assert controller.record(
            _observation("stage.attempt.service_duration_seconds", 0.01, histogram_labels)
        )
        assert controller.record(
            _observation(
                "stage.attempt.service_duration_seconds",
                0.2,
                histogram_labels,
                monotonic_ns=2,
            )
        )

        payload = _scrape(controller)
        samples = _sample_map(payload)

        counter = samples["roboflywheel_stage_input_episodes"]
        assert [sample.name for sample in counter] == ["roboflywheel_stage_input_episodes_total"]
        assert controller._collector is not None
        collected = {family.name: family for family in controller._collector.collect()}
        assert tuple(collected["roboflywheel_stage_input_episodes"].samples[0].labels) == (
            "run_id",
            "stage",
            "physical_group",
        )
        assert counter[0].value == 3
        gauge = samples["roboflywheel_run_completion_ratio"]
        assert gauge[0].value == 0.5
        histogram = samples["roboflywheel_stage_attempt_duration_seconds"]
        bucket_samples = [sample for sample in histogram if sample.name.endswith("_bucket")]
        assert len(bucket_samples) == len(PROMETHEUS_DEVELOPMENT_BUCKETS_V1) + 1
        assert bucket_samples[-1].labels["le"] == "+Inf"
        assert bucket_samples[-1].value == 2
        assert next(sample for sample in histogram if sample.name.endswith("_count")).value == 2
        assert next(
            sample for sample in histogram if sample.name.endswith("_sum")
        ).value == pytest.approx(0.21)
        assert global_metric_name not in payload
        assert "roboflywheel:stage_input_episodes_per_second:rate" not in payload
        assert "_created" not in payload
    finally:
        controller.close()
        controller.close()

    assert controller.health.closed is True


@pytest.mark.parametrize(
    "observation",
    [
        MetricObservation(
            metric_name="stage.input_episodes_total",
            kind=MetricKind.COUNTER,
            unit=MetricUnit.COUNT,
            value=1,
            observed_at="2026-09-20T00:00:00+00:00",
            monotonic_ns=1,
            scope=MetricScope.LOGICAL_STAGE,
            labels=(("run_id", "run-1"), ("stage", "s"), ("worker_id", "w")),
        ),
        MetricObservation(
            metric_name="stage.input_episodes_total",
            kind=MetricKind.COUNTER,
            unit=MetricUnit.COUNT,
            value=1,
            observed_at="2026-09-20T00:00:00+00:00",
            monotonic_ns=1,
            scope=MetricScope.LOGICAL_STAGE,
            labels=(
                ("run_id", "run-1"),
                ("stage", "s" * 129),
                ("physical_group", "g"),
            ),
        ),
    ],
)
def test_invalid_high_cardinality_or_overlong_labels_are_rejected_before_export(
    observation: MetricObservation,
) -> None:
    controller = _controller()
    assert controller.start()
    assert controller.register_run("run-1")
    try:
        assert controller.record(observation) is False
        assert controller.health.rejected_observations == 1
        assert "roboflywheel_stage_input_episodes_total{" not in _scrape(controller)
    finally:
        controller.close()


def test_terminal_ttl_and_max_terminal_run_evict_every_run_series() -> None:
    clock = _Clock()
    controller = _controller(clock=clock, ttl=10.0, max_terminal_runs=1)
    assert controller.start()
    try:
        assert controller.register_run("run-1")
        assert controller.record(
            _observation(
                "run.episodes",
                1,
                {"run_id": "run-1", "state": "processed"},
            )
        )
        assert controller.mark_run_terminal("run-1")
        clock.value += 1
        assert controller.register_run("run-2")
        assert controller.register_run("run-1") is False
        assert controller.record(
            _observation(
                "run.episodes",
                2,
                {"run_id": "run-2", "state": "processed"},
            )
        )
        assert "run-1" in _scrape(controller)
        assert controller.mark_run_terminal("run-2")
        retained = _scrape(controller)
        assert "run-1" not in retained
        assert "run-2" in retained

        clock.value += 10
        expired = _scrape(controller)
        assert "run-2" not in expired
    finally:
        controller.close()


def test_zero_terminal_retention_removes_series_immediately() -> None:
    controller = _controller(max_terminal_runs=0)
    assert controller.start()
    assert controller.register_run("run-1")
    assert controller.record(_observation("run.completion_ratio", 1.0, {"run_id": "run-1"}))

    assert controller.mark_run_terminal("run-1") is False
    assert "run-1" not in _scrape(controller)
    controller.close()


def test_new_controller_resets_counter_instead_of_merging_runs() -> None:
    first = _controller()
    assert first.start() and first.register_run("run-1")
    observation = _observation(
        "stage.input_episodes_total",
        2,
        {"run_id": "run-1", "stage": "s", "physical_group": "g"},
    )
    assert first.record(observation)
    assert " 2.0" in _scrape(first)
    first.close()

    second = _controller()
    assert second.start() and second.register_run("run-1")
    assert second.record(
        _observation(
            "stage.input_episodes_total",
            1,
            {"run_id": "run-1", "stage": "s", "physical_group": "g"},
        )
    )
    try:
        samples = _sample_map(_scrape(second))["roboflywheel_stage_input_episodes"]
        assert samples[0].value == 1
    finally:
        second.close()


def test_bind_collection_and_close_failures_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        controller = _controller(port=int(occupied.getsockname()[1]))
        assert controller.start() is False
        assert controller.health.export_errors == 1

    controller = _controller()
    assert controller.start()

    class FailingCollector:
        def collect(self) -> Iterator[object]:
            raise RuntimeError("synthetic collection failure")
            yield

    assert controller._registry is not None
    controller._registry.register(FailingCollector())
    assert controller.endpoint is not None
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(controller.endpoint, timeout=2)
    assert caught.value.code == 500
    assert controller.health.export_errors == 1

    class FailingServer:
        def shutdown(self) -> None:
            raise RuntimeError("synthetic close failure")

        def server_close(self) -> None:
            raise RuntimeError("synthetic close failure")

    real_server = controller._server
    real_thread = controller._thread
    assert real_server is not None
    real_server.shutdown()
    real_server.server_close()
    assert real_thread is not None
    real_thread.join(timeout=2)
    controller._server = FailingServer()
    controller._thread = None

    controller.close()
    controller.close()
    assert controller.health.export_errors == 3
