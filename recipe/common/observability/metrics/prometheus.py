"""Optional, failure-isolated Prometheus development exporter."""

from __future__ import annotations

import importlib
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol, cast
from wsgiref.simple_server import WSGIRequestHandler, make_server

from recipe.common.observability.metrics.catalog import DEFAULT_METRIC_CATALOG, MetricCatalog
from recipe.common.observability.metrics.config import MetricsConfig
from recipe.common.observability.metrics.models import (
    MetricDescriptor,
    MetricKind,
    MetricObservation,
    MetricSinkHealth,
)

PROMETHEUS_DEVELOPMENT_BUCKETS_V1 = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)

_LOGGER = logging.getLogger(__name__)


class _Server(Protocol):
    def serve_forever(self) -> None: ...

    def shutdown(self) -> None: ...

    def server_close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _PrometheusApi:
    collector_registry: Callable[[], Any]
    counter_family: Callable[..., Any]
    gauge_family: Callable[..., Any]
    histogram_family: Callable[..., Any]
    make_wsgi_app: Callable[..., Any]


@dataclass(slots=True)
class _HealthState:
    accepted: int = 0
    rejected: int = 0
    overflow: int = 0
    closed_rejections: int = 0
    export_errors: int = 0
    first_error_type: str | None = None
    last_error_type: str | None = None

    def record_export_error(self, error: BaseException) -> None:
        error_type = type(error).__name__
        self.export_errors += 1
        if self.first_error_type is None:
            self.first_error_type = error_type
        self.last_error_type = error_type

    def snapshot(self, *, closed: bool) -> MetricSinkHealth:
        return MetricSinkHealth(
            sink="prometheus",
            closed=closed,
            degraded=self.rejected > 0 or self.export_errors > 0,
            accepted_observations=self.accepted,
            rejected_observations=self.rejected,
            overflow_rejections=self.overflow,
            closed_rejections=self.closed_rejections,
            export_errors=self.export_errors,
            first_error_type=self.first_error_type,
            last_error_type=self.last_error_type,
        )


@dataclass(slots=True)
class _RunState:
    terminal_at: float | None = None


@dataclass(slots=True)
class _SeriesState:
    descriptor: MetricDescriptor
    labels: tuple[tuple[str, str], ...]
    value: float = 0.0
    count: int = 0
    bucket_counts: list[int] | None = None
    last_monotonic_ns: int = -1

    @classmethod
    def create(
        cls,
        descriptor: MetricDescriptor,
        labels: tuple[tuple[str, str], ...],
    ) -> _SeriesState:
        buckets = (
            [0 for _ in PROMETHEUS_DEVELOPMENT_BUCKETS_V1]
            if descriptor.kind is MetricKind.HISTOGRAM
            else None
        )
        return cls(descriptor=descriptor, labels=labels, bucket_counts=buckets)

    def observe(self, observation: MetricObservation) -> None:
        numeric_value = float(observation.value)
        if self.descriptor.kind is MetricKind.COUNTER:
            self.value += numeric_value
        elif self.descriptor.kind is MetricKind.GAUGE:
            if observation.monotonic_ns >= self.last_monotonic_ns:
                self.value = numeric_value
        else:
            assert self.bucket_counts is not None
            self.count += 1
            self.value += numeric_value
            for index, boundary in enumerate(PROMETHEUS_DEVELOPMENT_BUCKETS_V1):
                if numeric_value <= boundary:
                    self.bucket_counts[index] += 1
        if observation.monotonic_ns >= self.last_monotonic_ns:
            self.last_monotonic_ns = observation.monotonic_ns

    def snapshot(self) -> _SeriesState:
        return _SeriesState(
            descriptor=self.descriptor,
            labels=self.labels,
            value=self.value,
            count=self.count,
            bucket_counts=(None if self.bucket_counts is None else list(self.bucket_counts)),
            last_monotonic_ns=self.last_monotonic_ns,
        )


class _CatalogCollector:
    def __init__(self, owner: PrometheusMetricController, api: _PrometheusApi) -> None:
        self._owner = owner
        self._api = api

    def collect(self) -> Iterator[Any]:
        descriptors, series = self._owner._snapshot_for_collection()
        for descriptor in descriptors:
            states = series.get(descriptor.canonical_name, ())
            label_names = list(descriptor.allowed_labels)
            if descriptor.kind is MetricKind.COUNTER:
                family = self._api.counter_family(
                    descriptor.prometheus_name,
                    descriptor.description,
                    labels=label_names,
                )
                for state in states:
                    family.add_metric(_label_values(state.labels), state.value)
            elif descriptor.kind is MetricKind.GAUGE:
                family = self._api.gauge_family(
                    descriptor.prometheus_name,
                    descriptor.description,
                    labels=label_names,
                )
                for state in states:
                    family.add_metric(_label_values(state.labels), state.value)
            else:
                family = self._api.histogram_family(
                    descriptor.prometheus_name,
                    descriptor.description,
                    labels=label_names,
                )
                for state in states:
                    assert state.bucket_counts is not None
                    buckets = [
                        (_format_bucket(boundary), count)
                        for boundary, count in zip(
                            PROMETHEUS_DEVELOPMENT_BUCKETS_V1,
                            state.bucket_counts,
                            strict=True,
                        )
                    ]
                    buckets.append(("+Inf", state.count))
                    family.add_metric(
                        _label_values(state.labels),
                        buckets=buckets,
                        sum_value=state.value,
                    )
            yield family


class _QuietRequestHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


class PrometheusMetricController:
    """One-Run-at-a-time development sink with bounded terminal series retention."""

    def __init__(
        self,
        config: MetricsConfig,
        *,
        catalog: MetricCatalog = DEFAULT_METRIC_CATALOG,
        monotonic: Callable[[], float] = time.monotonic,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        if not isinstance(config, MetricsConfig):
            raise TypeError("config must be a MetricsConfig")
        self._config = config
        self._catalog = catalog
        self._monotonic = monotonic
        self._logger = logger
        self._lock = threading.RLock()
        self._health = _HealthState()
        self._runs: OrderedDict[str, _RunState] = OrderedDict()
        self._series: dict[tuple[str, tuple[tuple[str, str], ...]], _SeriesState] = {}
        self._series_by_run: dict[str, set[tuple[str, tuple[tuple[str, str], ...]]]] = {}
        self._registry: Any | None = None
        self._collector: _CatalogCollector | None = None
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False

    @property
    def health(self) -> MetricSinkHealth:
        with self._lock:
            return self._health.snapshot(closed=self._closed)

    @property
    def started(self) -> bool:
        with self._lock:
            return self._started

    @property
    def endpoint(self) -> str | None:
        with self._lock:
            if not self._started:
                return None
            prometheus = self._config.prometheus
            return f"http://{prometheus.bind_host}:{prometheus.port}/metrics"

    def start(self) -> bool:
        with self._lock:
            if not self._config.enabled or self._closed:
                return False
            if self._started:
                return True
            server: _Server | None = None
            try:
                api = _load_prometheus_api()
                registry = api.collector_registry()
                collector = _CatalogCollector(self, api)
                registry.register(collector)
                prometheus_app = api.make_wsgi_app(registry=registry)
                safe_app = self._safe_wsgi_app(prometheus_app)
                server = make_server(
                    self._config.prometheus.bind_host,
                    self._config.prometheus.port,
                    safe_app,
                    handler_class=_QuietRequestHandler,
                )
                thread = threading.Thread(
                    target=server.serve_forever,
                    name="roboflywheel-prometheus-exporter",
                    daemon=True,
                )
                thread.start()
            except Exception as error:
                if server is not None:
                    try:
                        server.server_close()
                    except Exception as close_error:
                        self._record_export_error("start_cleanup", close_error)
                self._record_export_error("start", error)
                return False
            self._registry = registry
            self._collector = collector
            self._server = server
            self._thread = thread
            self._started = True
            return True

    def register_run(self, run_id: str) -> bool:
        try:
            _validate_run_id(run_id)
            with self._lock:
                if not self._config.enabled or self._closed:
                    return False
                self._prune_locked(self._monotonic())
                current = self._runs.get(run_id)
                if current is not None:
                    if current.terminal_at is not None and any(
                        other_run_id != run_id and state.terminal_at is None
                        for other_run_id, state in self._runs.items()
                    ):
                        raise RuntimeError("a different active Run is already registered")
                    current.terminal_at = None
                    self._runs.move_to_end(run_id)
                    return True
                if any(state.terminal_at is None for state in self._runs.values()):
                    raise RuntimeError("a different active Run is already registered")
                self._runs[run_id] = _RunState()
                self._series_by_run.setdefault(run_id, set())
                return True
        except Exception as error:
            self._record_rejection("register_run", error)
            return False

    def mark_run_terminal(self, run_id: str) -> bool:
        try:
            _validate_run_id(run_id)
            with self._lock:
                state = self._runs.get(run_id)
                if state is None:
                    raise KeyError("Run is not registered")
                if state.terminal_at is None:
                    state.terminal_at = self._monotonic()
                self._runs.move_to_end(run_id)
                self._prune_locked(self._monotonic())
                return run_id in self._runs
        except Exception as error:
            self._record_rejection("mark_run_terminal", error)
            return False

    def prune(self) -> None:
        with self._lock:
            self._prune_locked(self._monotonic())

    def record(self, observation: MetricObservation) -> bool:
        try:
            descriptor = self._catalog.validate_observation(observation)
            labels = self._catalog.normalized_labels(observation)
            with self._lock:
                if self._closed:
                    self._health.rejected += 1
                    self._health.closed_rejections += 1
                    return False
                if not self._config.enabled or not self._started:
                    raise RuntimeError("Prometheus exporter is not started")
                self._prune_locked(self._monotonic())
                run_id = _run_id_from_labels(labels)
                if run_id is not None:
                    run = self._runs.get(run_id)
                    if run is None or run.terminal_at is not None:
                        raise RuntimeError("metric observation does not belong to the active Run")
                identity = (observation.metric_name, labels)
                state = self._series.get(identity)
                if state is None:
                    state = _SeriesState.create(descriptor, labels)
                    self._series[identity] = state
                    if run_id is not None:
                        self._series_by_run.setdefault(run_id, set()).add(identity)
                state.observe(observation)
                self._health.accepted += 1
                return True
        except Exception as error:
            self._record_rejection("record", error)
            return False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._started = False
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None
        if server is not None:
            try:
                server.shutdown()
            except Exception as error:
                self._record_export_error("shutdown", error)
            try:
                server.server_close()
            except Exception as error:
                self._record_export_error("server_close", error)
        if thread is not None:
            try:
                thread.join(timeout=5.0)
                if thread.is_alive():
                    raise TimeoutError("Prometheus exporter thread did not stop")
            except Exception as error:
                self._record_export_error("thread_join", error)

    def _safe_wsgi_app(self, app: Callable[..., Any]) -> Callable[..., list[bytes]]:
        def safe_app(
            environ: dict[str, object],
            start_response: Callable[..., Any],
        ) -> list[bytes]:
            try:
                self.prune()
                return cast(list[bytes], app(environ, start_response))
            except Exception as error:
                self._record_export_error("scrape", error)
                body = b"metrics collection failed\n"
                start_response(
                    "500 Internal Server Error",
                    [
                        ("Content-Type", "text/plain; charset=utf-8"),
                        ("Content-Length", str(len(body))),
                    ],
                )
                return [body]

        return safe_app

    def _snapshot_for_collection(
        self,
    ) -> tuple[tuple[MetricDescriptor, ...], dict[str, tuple[_SeriesState, ...]]]:
        with self._lock:
            self._prune_locked(self._monotonic())
            grouped: dict[str, list[_SeriesState]] = {}
            for identity, state in sorted(self._series.items(), key=lambda item: item[0]):
                grouped.setdefault(identity[0], []).append(state.snapshot())
            return (
                self._catalog.descriptors,
                {name: tuple(states) for name, states in grouped.items()},
            )

    def _prune_locked(self, now: float) -> None:
        ttl = self._config.prometheus.terminal_ttl_seconds
        expired = [
            run_id
            for run_id, state in self._runs.items()
            if state.terminal_at is not None and now - state.terminal_at >= ttl
        ]
        for run_id in expired:
            self._remove_run_locked(run_id)

        terminal = [
            (run_id, state.terminal_at)
            for run_id, state in self._runs.items()
            if state.terminal_at is not None
        ]
        terminal.sort(key=lambda item: (item[1], item[0]))
        excess = len(terminal) - self._config.prometheus.max_terminal_runs
        for run_id, _ in terminal[: max(0, excess)]:
            self._remove_run_locked(run_id)

    def _remove_run_locked(self, run_id: str) -> None:
        for identity in self._series_by_run.pop(run_id, set()):
            self._series.pop(identity, None)
        self._runs.pop(run_id, None)

    def _record_rejection(self, operation: str, error: BaseException) -> None:
        with self._lock:
            self._health.rejected += 1
        self._log_degraded(operation, error)

    def _record_export_error(self, operation: str, error: BaseException) -> None:
        with self._lock:
            self._health.record_export_error(error)
        self._log_degraded(operation, error)

    def _log_degraded(self, operation: str, error: BaseException) -> None:
        self._logger.warning(
            "Prometheus metrics degraded",
            extra={
                "event": "observability.metrics.degraded",
                "component": "prometheus",
                "operation": operation,
                "error_type": type(error).__name__,
            },
        )


def _load_prometheus_api() -> _PrometheusApi:
    try:
        registry_module = importlib.import_module("prometheus_client.registry")
        metrics_module = importlib.import_module("prometheus_client.metrics_core")
        exposition_module = importlib.import_module("prometheus_client.exposition")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Prometheus metrics require the 'metrics' optional dependency"
        ) from error
    return _PrometheusApi(
        collector_registry=registry_module.CollectorRegistry,
        counter_family=metrics_module.CounterMetricFamily,
        gauge_family=metrics_module.GaugeMetricFamily,
        histogram_family=metrics_module.HistogramMetricFamily,
        make_wsgi_app=exposition_module.make_wsgi_app,
    )


def _validate_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if len(run_id) > 128:
        raise ValueError("run_id exceeds the metric label value limit")


def _run_id_from_labels(labels: tuple[tuple[str, str], ...]) -> str | None:
    return next((value for name, value in labels if name == "run_id"), None)


def _label_values(labels: tuple[tuple[str, str], ...]) -> list[str]:
    return [value for _, value in labels]


def _format_bucket(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("histogram bucket must be finite")
    return f"{value:g}"
