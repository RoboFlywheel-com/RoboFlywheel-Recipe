"""Project shared typed resource samples into the closed Metric Catalog."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recipe.common.observability.resources import ResourceObservation, ResourceObservationSample

from recipe.common.observability.metrics.catalog import DEFAULT_METRIC_CATALOG, MetricCatalog
from recipe.common.observability.metrics.sinks import MetricSink


@dataclass(slots=True)
class ResourceMetricProjector:
    """Convert absolute provider counters to per-controller counter increments."""

    run_id: str
    sink: MetricSink
    catalog: MetricCatalog = DEFAULT_METRIC_CATALOG
    _counter_values: dict[tuple[str, ...], float] = field(default_factory=dict)

    def consume(self, sample: ResourceObservationSample) -> None:
        monotonic_ns = time.monotonic_ns()
        for item in sample.observations:
            self._emit_availability(item, monotonic_ns=monotonic_ns)
            if item.value is None:
                continue
            physical_group = item.physical_group
            metric_name = item.metric_name
            labels = {
                "run_id": self.run_id,
                "component": item.source,
                "quality": item.quality.value,
            }
            if physical_group is None:
                labels["scope"] = item.scope.value
            else:
                metric_name = f"physical_group.{metric_name}"
                labels["physical_group"] = physical_group
            value: int | float = item.value
            if getattr(item.kind, "value", None) == "counter":
                identity = (
                    item.metric_name,
                    item.scope.value,
                    item.source,
                    item.subject or "",
                    physical_group or "",
                    item.counter_reset_id or "",
                )
                previous = self._counter_values.get(identity)
                self._counter_values[identity] = float(value)
                value = value if previous is None or value < previous else float(value) - previous
            self.sink.record(
                self.catalog.create_observation(
                    metric_name,
                    value,
                    observed_at=item.observed_at,
                    monotonic_ns=monotonic_ns,
                    labels=labels,
                )
            )

    def _emit_availability(self, item: ResourceObservation, *, monotonic_ns: int) -> None:
        physical_group = item.physical_group
        metric_name = "observability.metric_available"
        labels = {
            "run_id": self.run_id,
            "resource": item.metric_name,
            "component": item.source,
            "quality": item.quality.value,
        }
        if physical_group is None:
            labels["scope"] = item.scope.value
        else:
            metric_name = "observability.physical_group_metric_available"
            labels["physical_group"] = physical_group
        self.sink.record(
            self.catalog.create_observation(
                metric_name,
                1 if item.available else 0,
                observed_at=item.observed_at,
                monotonic_ns=monotonic_ns,
                labels=labels,
            )
        )


__all__ = ["ResourceMetricProjector"]
