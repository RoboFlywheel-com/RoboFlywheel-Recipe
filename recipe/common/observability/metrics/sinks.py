"""Failure-isolated bounded sinks for typed metric observations."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Protocol

from recipe.common.observability.metrics.catalog import DEFAULT_METRIC_CATALOG, MetricCatalog
from recipe.common.observability.metrics.models import (
    InMemoryMetricSnapshot,
    MetricKind,
    MetricObservation,
    MetricScope,
    MetricSeriesSnapshot,
    MetricSinkHealth,
    MetricUnit,
)


class MetricSink(Protocol):
    @property
    def health(self) -> MetricSinkHealth: ...

    def record(self, observation: MetricObservation) -> bool: ...

    def close(self) -> None: ...


@dataclass(slots=True)
class _HealthState:
    accepted: int = 0
    rejected: int = 0
    overflow: int = 0
    closed_rejections: int = 0
    export_errors: int = 0
    first_error_type: str | None = None
    last_error_type: str | None = None

    def record_error(self, error: BaseException) -> None:
        error_type = type(error).__name__
        self.export_errors += 1
        if self.first_error_type is None:
            self.first_error_type = error_type
        self.last_error_type = error_type

    def snapshot(self, sink: str, *, closed: bool) -> MetricSinkHealth:
        return MetricSinkHealth(
            sink=sink,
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


class NullMetricSink:
    """Validated no-op sink for disabled metrics paths."""

    def __init__(self, catalog: MetricCatalog = DEFAULT_METRIC_CATALOG) -> None:
        self._catalog = catalog
        self._lock = RLock()
        self._closed = False
        self._health = _HealthState()

    @property
    def health(self) -> MetricSinkHealth:
        with self._lock:
            return self._health.snapshot("null", closed=self._closed)

    def record(self, observation: MetricObservation) -> bool:
        self._catalog.validate_observation(observation)
        with self._lock:
            if self._closed:
                self._health.rejected += 1
                self._health.closed_rejections += 1
                return False
            self._health.accepted += 1
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True


@dataclass(slots=True)
class _SeriesState:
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

    @classmethod
    def from_observation(
        cls,
        observation: MetricObservation,
        *,
        prometheus_name: str,
        labels: tuple[tuple[str, str], ...],
    ) -> _SeriesState:
        if observation.kind is MetricKind.HISTOGRAM:
            return cls(
                metric_name=observation.metric_name,
                prometheus_name=prometheus_name,
                kind=observation.kind,
                unit=observation.unit,
                scope=observation.scope,
                labels=labels,
                value=None,
                count=1,
                sum=observation.value,
                minimum=observation.value,
                maximum=observation.value,
                last_observed_at=observation.observed_at,
                last_monotonic_ns=observation.monotonic_ns,
            )
        return cls(
            metric_name=observation.metric_name,
            prometheus_name=prometheus_name,
            kind=observation.kind,
            unit=observation.unit,
            scope=observation.scope,
            labels=labels,
            value=observation.value,
            count=None,
            sum=None,
            minimum=None,
            maximum=None,
            last_observed_at=observation.observed_at,
            last_monotonic_ns=observation.monotonic_ns,
        )

    def observe(self, observation: MetricObservation) -> None:
        if self.kind is MetricKind.COUNTER:
            assert self.value is not None
            self.value += observation.value
        elif self.kind is MetricKind.GAUGE:
            if observation.monotonic_ns >= self.last_monotonic_ns:
                self.value = observation.value
        else:
            assert self.count is not None
            assert self.sum is not None
            assert self.minimum is not None
            assert self.maximum is not None
            self.count += 1
            self.sum += observation.value
            self.minimum = min(self.minimum, observation.value)
            self.maximum = max(self.maximum, observation.value)
        if observation.monotonic_ns >= self.last_monotonic_ns:
            self.last_observed_at = observation.observed_at
            self.last_monotonic_ns = observation.monotonic_ns

    def snapshot(self) -> MetricSeriesSnapshot:
        return MetricSeriesSnapshot(
            metric_name=self.metric_name,
            prometheus_name=self.prometheus_name,
            kind=self.kind,
            unit=self.unit,
            scope=self.scope,
            labels=self.labels,
            value=self.value,
            count=self.count,
            sum=self.sum,
            minimum=self.minimum,
            maximum=self.maximum,
            last_observed_at=self.last_observed_at,
            last_monotonic_ns=self.last_monotonic_ns,
        )


class InMemoryMetricSink:
    """Thread-safe fixed-cardinality aggregation without retaining raw samples."""

    def __init__(
        self,
        *,
        series_limit: int,
        catalog: MetricCatalog = DEFAULT_METRIC_CATALOG,
    ) -> None:
        if not isinstance(series_limit, int) or isinstance(series_limit, bool) or series_limit <= 0:
            raise ValueError("series_limit must be a positive integer")
        self._catalog = catalog
        self._series_limit = series_limit
        self._series: dict[tuple[str, tuple[tuple[str, str], ...]], _SeriesState] = {}
        self._lock = RLock()
        self._closed = False
        self._health = _HealthState()

    @property
    def health(self) -> MetricSinkHealth:
        with self._lock:
            return self._health.snapshot("memory", closed=self._closed)

    @property
    def series_limit(self) -> int:
        return self._series_limit

    def record(self, observation: MetricObservation) -> bool:
        descriptor = self._catalog.validate_observation(observation)
        labels = self._catalog.normalized_labels(observation)
        identity = (observation.metric_name, labels)
        with self._lock:
            if self._closed:
                self._health.rejected += 1
                self._health.closed_rejections += 1
                return False
            state = self._series.get(identity)
            if state is None:
                if len(self._series) >= self._series_limit:
                    self._health.rejected += 1
                    self._health.overflow += 1
                    return False
                state = _SeriesState.from_observation(
                    observation,
                    prometheus_name=descriptor.prometheus_name,
                    labels=labels,
                )
                self._series[identity] = state
            else:
                state.observe(observation)
            self._health.accepted += 1
            return True

    def snapshot(self) -> InMemoryMetricSnapshot:
        with self._lock:
            series = tuple(
                state.snapshot()
                for _, state in sorted(self._series.items(), key=lambda item: item[0])
            )
            return InMemoryMetricSnapshot(
                series=series,
                health=self._health.snapshot("memory", closed=self._closed),
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True


class FanoutMetricSink:
    """Validate once, isolate child sink failures, and continue deterministic fan-out."""

    def __init__(
        self,
        sinks: tuple[MetricSink, ...],
        *,
        catalog: MetricCatalog = DEFAULT_METRIC_CATALOG,
    ) -> None:
        if not sinks:
            raise ValueError("fan-out requires at least one sink")
        self._catalog = catalog
        self._sinks = sinks
        self._lock = RLock()
        self._closed = False
        self._health = _HealthState()

    @property
    def health(self) -> MetricSinkHealth:
        with self._lock:
            return self._health.snapshot("fanout", closed=self._closed)

    @property
    def child_health(self) -> tuple[MetricSinkHealth, ...]:
        with self._lock:
            return tuple(sink.health for sink in self._sinks)

    def record(self, observation: MetricObservation) -> bool:
        self._catalog.validate_observation(observation)
        with self._lock:
            if self._closed:
                self._health.rejected += 1
                self._health.closed_rejections += 1
                return False
            accepted = False
            rejected = False
            for sink in self._sinks:
                try:
                    child_accepted = sink.record(observation)
                except Exception as error:
                    self._health.record_error(error)
                    rejected = True
                    continue
                accepted = child_accepted or accepted
                rejected = rejected or not child_accepted
            if accepted:
                self._health.accepted += 1
            if rejected or not accepted:
                self._health.rejected += 1
            return accepted

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for sink in self._sinks:
                try:
                    sink.close()
                except Exception as error:
                    self._health.record_error(error)
