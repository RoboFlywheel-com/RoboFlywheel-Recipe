"""Runtime-owned coordination for Evidence, metrics, and shared resource sampling."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from recipe.common.observability.metrics import (
    FanoutMetricSink,
    MetricSink,
    ResourceMetricProjector,
    StageMetricSnapshot,
)
from recipe.common.observability.metrics.config import MetricsConfig
from recipe.common.observability.metrics.prometheus import PrometheusMetricController
from recipe.common.observability.resources import (
    CgroupV2ResourceProvider,
    EvidenceResourceConsumer,
    MetricsResourceConsumer,
    NvmlResourceProvider,
    ProcessResourceProvider,
    ResourceObservationSample,
    ResourceSampleConsumer,
    ResourceSamplingSession,
)
from recipe.executor.observability.ray import RayMetricsResourceProvider
from recipe.govern.observability.evidence.runtime import RuntimeEvidenceSession

_LOGGER = logging.getLogger(__name__)


class _Executor(Protocol):
    collect_stage_metrics: bool
    metric_sink: MetricSink | None
    stage_metric_consumer: Callable[[StageMetricSnapshot], None] | None


class _RuntimeRayProvider:
    name = "ray_metrics"

    def __init__(self, discovery_path: Callable[[], Path]) -> None:
        self._discovery_path = discovery_path

    def sample(self) -> ResourceObservationSample:
        return RayMetricsResourceProvider(self._discovery_path()).sample()

    def close(self) -> None:
        return None


class RuntimeObservabilitySession:
    """Own one Run's shared sampling and backend-neutral Executor wiring."""

    def __init__(
        self,
        *,
        run_id: str,
        metrics_config: MetricsConfig,
        evidence: RuntimeEvidenceSession,
        executor: _Executor,
        ray_discovery_path: Callable[[], Path],
        stage_timing_consumer: Callable[[StageMetricSnapshot], None] | None = None,
        prometheus_controller: PrometheusMetricController | None = None,
        resource_session_factory: Callable[..., ResourceSamplingSession] = ResourceSamplingSession,
    ) -> None:
        self.run_id = run_id
        self.metrics_config = metrics_config
        self.evidence = evidence
        self.executor = executor
        self._stage_timing_consumer = stage_timing_consumer
        self._started = False
        self._closed = False
        self._prometheus = prometheus_controller
        self._owns_prometheus = prometheus_controller is None
        self._executor_metrics_capable = all(
            hasattr(executor, name)
            for name in ("collect_stage_metrics", "metric_sink", "stage_metric_consumer")
        )
        self._prior_collect = getattr(executor, "collect_stage_metrics", False)
        self._prior_sink = getattr(executor, "metric_sink", None)
        self._prior_consumer = getattr(executor, "stage_metric_consumer", None)

        if metrics_config.enabled and self._prometheus is None:
            try:
                self._prometheus = PrometheusMetricController(metrics_config)
            except Exception:
                self._prometheus = None
                self._log_degraded("metrics_setup")
        metric_sink: MetricSink | None = self._prior_sink
        if self._prometheus is not None:
            metric_sink = (
                self._prometheus
                if metric_sink is None
                else FanoutMetricSink((metric_sink, self._prometheus))
            )
        if self._executor_metrics_capable:
            try:
                executor.metric_sink = metric_sink
                executor.collect_stage_metrics = (
                    self._prior_collect
                    or evidence.enabled
                    or metrics_config.enabled
                    or stage_timing_consumer is not None
                )
                executor.stage_metric_consumer = self._consume_stage_snapshot
            except Exception:
                try:
                    executor.collect_stage_metrics = self._prior_collect
                    executor.metric_sink = self._prior_sink
                    executor.stage_metric_consumer = self._prior_consumer
                except Exception:
                    self._log_degraded("executor_restore")
                self._executor_metrics_capable = False
                self._log_degraded("executor_wiring")

        consumers: list[ResourceSampleConsumer] = []
        if evidence.enabled and evidence.recorder is not None:
            consumers.append(EvidenceResourceConsumer(evidence.recorder.consume_resource_sample))
        if self._prometheus is not None:
            projector = ResourceMetricProjector(run_id, self._prometheus)
            consumers.append(MetricsResourceConsumer(projector.consume))
        try:
            self._resource_session = (
                resource_session_factory(
                    (
                        ProcessResourceProvider(),
                        CgroupV2ResourceProvider(),
                        NvmlResourceProvider(),
                        _RuntimeRayProvider(ray_discovery_path),
                    ),
                    tuple(consumers),
                    interval_seconds=evidence.recorder.config.sample_interval_seconds
                    if evidence.recorder is not None
                    else 30.0,
                )
                if consumers
                else None
            )
        except Exception:
            self._resource_session = None
            self._log_degraded("resource_setup")
        if evidence.enabled:
            evidence.add_start_hook(self.start)

    @property
    def prometheus_controller(self) -> PrometheusMetricController | None:
        return self._prometheus

    @property
    def resource_session(self) -> ResourceSamplingSession | None:
        return self._resource_session

    def start(self) -> None:
        if self._started or self._closed:
            return
        self._started = True
        if self._prometheus is not None:
            try:
                started = self._prometheus.start()
                if started and self._prometheus.register_run(self.run_id):
                    self._record_run_info(outcome="active", health="healthy")
            except Exception:
                self._log_degraded("metrics_start")
        if self._resource_session is not None:
            try:
                self._resource_session.start()
            except Exception:
                self._log_degraded("resource_start")

    def mark_terminal(self) -> None:
        if self._prometheus is not None:
            self._record_run_info(outcome="terminal", health="healthy")
            self._prometheus.mark_run_terminal(self.run_id)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._resource_session is not None:
            try:
                self._resource_session.close()
            except Exception:
                self._log_degraded("resource_close")
        try:
            self.mark_terminal()
        except Exception:
            self._log_degraded("terminal_transition")
        if self._executor_metrics_capable:
            try:
                self.executor.collect_stage_metrics = self._prior_collect
                self.executor.metric_sink = self._prior_sink
                self.executor.stage_metric_consumer = self._prior_consumer
            except Exception:
                self._log_degraded("executor_restore")

    def shutdown(self) -> None:
        self.close()
        if self._owns_prometheus and self._prometheus is not None:
            try:
                self._prometheus.close()
            except Exception:
                self._log_degraded("exporter_close")

    def _consume_stage_snapshot(self, snapshot: StageMetricSnapshot) -> None:
        prior = self._prior_consumer
        if prior is not None:
            try:
                prior(snapshot)
            except Exception:
                self._log_degraded("caller_stage_consumer")
        try:
            self.evidence.record_stage_metrics(snapshot)
        except Exception:
            self._log_degraded("evidence_stage_projection")
        if self._stage_timing_consumer is not None:
            try:
                self._stage_timing_consumer(snapshot)
            except Exception:
                self._log_degraded("status_stage_projection")

    def _log_degraded(self, operation: str) -> None:
        _LOGGER.warning(
            "Runtime observability degraded",
            extra={
                "event": "observability.runtime.degraded",
                "component": "runtime_observability",
                "run_id": self.run_id,
                "operation": operation,
            },
            exc_info=True,
        )

    def _record_run_info(self, *, outcome: str, health: str) -> None:
        assert self._prometheus is not None
        try:
            from recipe.common.observability.metrics import DEFAULT_METRIC_CATALOG

            self._prometheus.record(
                DEFAULT_METRIC_CATALOG.create_observation(
                    "run.info",
                    1,
                    monotonic_ns=time.monotonic_ns(),
                    labels={"run_id": self.run_id, "outcome": outcome, "health": health},
                )
            )
        except Exception:
            self._log_degraded("run_info")


__all__ = ["RuntimeObservabilitySession"]
