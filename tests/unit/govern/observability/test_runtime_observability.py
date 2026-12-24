from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from recipe.common.observability.metrics import InMemoryMetricSink, MetricQuality
from recipe.common.observability.metrics.config import MetricsConfig
from recipe.common.observability.metrics.resources import ResourceMetricProjector
from recipe.common.observability.resources import ResourceObservationSample, ResourceScope
from recipe.common.observability.resources.models import observation
from recipe.govern.observability.metrics.runtime import RuntimeObservabilitySession


class _Executor:
    collect_stage_metrics = False
    metric_sink = None
    stage_metric_consumer = None


class _Evidence:
    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self.samples = []
        self.snapshots = []
        self.hook = None
        self.recorder = (
            SimpleNamespace(
                config=SimpleNamespace(sample_interval_seconds=30.0),
                consume_resource_sample=self.samples.append,
            )
            if enabled
            else None
        )

    def add_start_hook(self, callback):  # type: ignore[no-untyped-def]
        self.hook = callback

    def record_stage_metrics(self, snapshot):  # type: ignore[no-untyped-def]
        self.snapshots.append(snapshot)


class _ResourceSession:
    def __init__(self, providers, consumers, *, interval_seconds):  # type: ignore[no-untyped-def]
        self.providers = providers
        self.consumers = consumers
        self.interval_seconds = interval_seconds
        self.starts = 0
        self.closes = 0

    def start(self) -> bool:
        self.starts += 1
        return True

    def close(self) -> None:
        self.closes += 1


class _Prometheus:
    def __init__(self) -> None:
        self.starts = 0
        self.registered = []
        self.terminal = []
        self.observations = []
        self.closed = 0

    def start(self) -> bool:
        self.starts += 1
        return True

    def register_run(self, run_id: str) -> bool:
        self.registered.append(run_id)
        return True

    def mark_run_terminal(self, run_id: str) -> bool:
        self.terminal.append(run_id)
        return True

    def record(self, observation):  # type: ignore[no-untyped-def]
        self.observations.append(observation)
        return True

    def close(self) -> None:
        self.closed += 1


def test_disabled_runtime_session_has_no_sampler_or_prometheus() -> None:
    executor = _Executor()
    evidence = _Evidence(enabled=False)
    created = []

    session = RuntimeObservabilitySession(
        run_id="run-off",
        metrics_config=MetricsConfig(),
        evidence=evidence,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        resource_session_factory=lambda *args, **kwargs: created.append((args, kwargs)),  # type: ignore[arg-type,return-value]
    )

    session.start()
    session.close()
    assert created == []
    assert session.prometheus_controller is None
    assert executor.collect_stage_metrics is False


def test_status_timing_consumer_enables_only_bounded_stage_collection() -> None:
    executor = _Executor()
    evidence = _Evidence(enabled=False)
    snapshots = []
    created = []
    session = RuntimeObservabilitySession(
        run_id="run-status-timing",
        metrics_config=MetricsConfig(),
        evidence=evidence,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        stage_timing_consumer=snapshots.append,
        resource_session_factory=lambda *args, **kwargs: created.append((args, kwargs)),  # type: ignore[arg-type,return-value]
    )

    assert executor.collect_stage_metrics is True
    assert executor.stage_metric_consumer is not None
    marker = object()
    executor.stage_metric_consumer(marker)  # type: ignore[arg-type]
    assert snapshots == [marker]
    assert evidence.snapshots == [marker]
    assert created == []
    assert session.prometheus_controller is None
    assert session.resource_session is None
    session.close()
    assert executor.collect_stage_metrics is False


def test_disabled_session_preserves_legacy_executor_without_metric_hooks() -> None:
    class _LegacyExecutor:
        pass

    executor = _LegacyExecutor()
    session = RuntimeObservabilitySession(
        run_id="run-legacy",
        metrics_config=MetricsConfig(),
        evidence=_Evidence(enabled=False),  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
    )

    session.start()
    session.close()
    assert not hasattr(executor, "collect_stage_metrics")
    assert not hasattr(executor, "metric_sink")
    assert not hasattr(executor, "stage_metric_consumer")


def test_evidence_only_starts_one_sampler_and_closes_idempotently() -> None:
    executor = _Executor()
    evidence = _Evidence(enabled=True)
    created: list[_ResourceSession] = []

    def factory(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = _ResourceSession(*args, **kwargs)
        created.append(result)
        return result

    session = RuntimeObservabilitySession(
        run_id="run-evidence",
        metrics_config=MetricsConfig(),
        evidence=evidence,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        resource_session_factory=factory,  # type: ignore[arg-type]
    )

    assert len(created) == 1
    assert created[0].starts == 0
    assert evidence.hook is not None
    evidence.hook()
    evidence.hook()
    assert created[0].starts == 1
    assert executor.collect_stage_metrics is True

    marker = object()
    assert executor.stage_metric_consumer is not None
    executor.stage_metric_consumer(marker)  # type: ignore[arg-type]
    assert evidence.snapshots == [marker]
    session.close()
    session.close()
    assert created[0].closes == 1
    assert executor.collect_stage_metrics is False


def test_evidence_and_metrics_share_one_sampler() -> None:
    executor = _Executor()
    evidence = _Evidence(enabled=True)
    prometheus = _Prometheus()
    created: list[_ResourceSession] = []

    def factory(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = _ResourceSession(*args, **kwargs)
        created.append(result)
        return result

    session = RuntimeObservabilitySession(
        run_id="run-combined",
        metrics_config=MetricsConfig(enabled=True),
        evidence=evidence,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        prometheus_controller=prometheus,  # type: ignore[arg-type]
        resource_session_factory=factory,  # type: ignore[arg-type]
    )

    assert len(created) == 1
    assert len(created[0].consumers) == 2
    assert evidence.hook is not None
    evidence.hook()
    assert created[0].starts == 1
    assert prometheus.starts == 1
    session.close()
    assert created[0].closes == 1


def test_observability_start_failures_are_bounded() -> None:
    class _BrokenPrometheus(_Prometheus):
        def start(self) -> bool:
            raise RuntimeError("exporter unavailable")

        def mark_run_terminal(self, run_id: str) -> bool:
            raise RuntimeError("terminal unavailable")

    class _BrokenResourceSession(_ResourceSession):
        def start(self) -> bool:
            raise RuntimeError("sampler unavailable")

        def close(self) -> None:
            raise RuntimeError("sampler close failed")

    executor = _Executor()
    evidence = _Evidence(enabled=False)
    session = RuntimeObservabilitySession(
        run_id="run-degraded",
        metrics_config=MetricsConfig(enabled=True),
        evidence=evidence,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        prometheus_controller=_BrokenPrometheus(),  # type: ignore[arg-type]
        resource_session_factory=_BrokenResourceSession,  # type: ignore[arg-type]
    )

    session.start()
    session.close()
    assert executor.collect_stage_metrics is False


def test_resource_session_setup_failure_is_bounded() -> None:
    def broken_factory(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("sampler construction failed")

    executor = _Executor()
    session = RuntimeObservabilitySession(
        run_id="run-setup-degraded",
        metrics_config=MetricsConfig(),
        evidence=_Evidence(enabled=True),  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        resource_session_factory=broken_factory,
    )

    assert session.resource_session is None
    session.start()
    session.close()


def test_metrics_only_starts_one_exporter_and_sampler_and_marks_terminal() -> None:
    executor = _Executor()
    evidence = _Evidence(enabled=False)
    prometheus = _Prometheus()
    created: list[_ResourceSession] = []

    def factory(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = _ResourceSession(*args, **kwargs)
        created.append(result)
        return result

    session = RuntimeObservabilitySession(
        run_id="run-metrics",
        metrics_config=MetricsConfig(enabled=True),
        evidence=evidence,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        ray_discovery_path=lambda: Path("/missing"),
        prometheus_controller=prometheus,  # type: ignore[arg-type]
        resource_session_factory=factory,  # type: ignore[arg-type]
    )

    assert len(created) == 1
    assert len(created[0].consumers) == 1
    session.start()
    session.start()
    assert prometheus.starts == 1
    assert prometheus.registered == ["run-metrics"]
    assert created[0].starts == 1
    session.close()
    session.close()
    assert prometheus.terminal == ["run-metrics"]
    assert created[0].closes == 1
    assert {item.metric_name for item in prometheus.observations} == {"run.info"}


def test_resource_projector_preserves_scope_source_quality_and_counter_resets() -> None:
    sink = InMemoryMetricSink(series_limit=32)
    projector = ResourceMetricProjector("run-1", sink)
    first = ResourceObservationSample(
        "2026-09-20T00:00:00Z",
        (
            observation(
                "process.cpu_seconds_total",
                observed_at="2026-09-20T00:00:00Z",
                source="getrusage",
                scope=ResourceScope.OBSERVER,
                value=10.0,
                quality=MetricQuality.OBSERVED,
                counter_reset_id="process-1",
            ),
            observation(
                "gpu.utilization_ratio",
                observed_at="2026-09-20T00:00:00Z",
                source="nvml",
                scope=ResourceScope.DEVICE,
                unavailable_reason="missing_library",
            ),
        ),
    )
    second = ResourceObservationSample(
        "2026-09-20T00:00:01Z",
        (
            observation(
                "process.cpu_seconds_total",
                observed_at="2026-09-20T00:00:01Z",
                source="getrusage",
                scope=ResourceScope.OBSERVER,
                value=15.0,
                quality=MetricQuality.OBSERVED,
                counter_reset_id="process-1",
            ),
        ),
    )

    projector.consume(first)
    projector.consume(second)
    projector.consume(
        ResourceObservationSample(
            "2026-09-20T00:00:02Z",
            tuple(
                observation(
                    "process.rss_bytes",
                    observed_at="2026-09-20T00:00:02Z",
                    source="procfs",
                    scope=ResourceScope.PHYSICAL_GROUP,
                    value=value,
                    physical_group=physical_group,
                )
                for physical_group, value in (("fusion[a+b]", 32), ("actor[c]", 64))
            ),
        )
    )
    series = sink.snapshot().series
    cpu = next(item for item in series if item.metric_name == "process.cpu_seconds_total")
    assert cpu.value == 15.0
    assert dict(cpu.labels) == {
        "run_id": "run-1",
        "scope": "observer",
        "component": "getrusage",
        "quality": "observed",
    }
    unavailable = next(
        item
        for item in series
        if item.metric_name == "observability.metric_available"
        and dict(item.labels)["resource"] == "gpu.utilization_ratio"
    )
    assert unavailable.value == 0
    physical_rss = [
        item for item in series if item.metric_name == "physical_group.process.rss_bytes"
    ]
    assert {dict(item.labels)["physical_group"] for item in physical_rss} == {
        "fusion[a+b]",
        "actor[c]",
    }
    assert {item.value for item in physical_rss} == {32, 64}
    assert all("stage" not in dict(item.labels) for item in physical_rss)
