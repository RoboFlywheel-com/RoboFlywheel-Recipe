from __future__ import annotations

import json
import threading
import time
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.common.observability.metrics import MetricQuality, MetricUnit
from recipe.common.observability.resources import (
    CallbackResourceConsumer,
    CgroupV2ResourceProvider,
    ExclusiveProcessOwnership,
    NvmlResourceProvider,
    ProcessResourceProvider,
    ResourceMetricKind,
    ResourceObservation,
    ResourceObservationSample,
    ResourceSamplingSession,
    ResourceScope,
)
from recipe.executor.observability.ray import RayMetricsResourceProvider

NOW = "2026-09-20T00:00:00Z"


def _values(sample: ResourceObservationSample) -> dict[str, int | float | None]:
    return {item.metric_name: item.value for item in sample.observations}


def _reasons(sample: ResourceObservationSample) -> dict[str, str | None]:
    return {item.metric_name: item.unavailable_reason for item in sample.observations}


def test_resource_contract_is_immutable_typed_and_never_uses_zero_for_unavailable() -> None:
    item = ResourceObservation(
        metric_name="process.rss_bytes",
        kind=ResourceMetricKind.GAUGE,
        unit=MetricUnit.BYTES,
        observed_at=NOW,
        scope=ResourceScope.OBSERVER,
        source="procfs",
        quality=MetricQuality.OBSERVED,
        unavailable_reason="permission denied",
    )
    assert item.value is None
    assert not item.available
    with pytest.raises(FrozenInstanceError):
        item.value = 0  # type: ignore[misc]
    with pytest.raises(ValueError, match="exactly one"):
        ResourceObservation(
            metric_name="process.rss_bytes",
            kind=ResourceMetricKind.GAUGE,
            unit=MetricUnit.BYTES,
            observed_at=NOW,
            scope=ResourceScope.OBSERVER,
            source="procfs",
            quality=MetricQuality.OBSERVED,
            value=0,
            unavailable_reason="unknown",
        )


def test_process_and_cgroup_providers_report_base_units_and_cpu_conversion(
    tmp_path: Path,
) -> None:
    statm = tmp_path / "statm"
    statm.write_text("100 7 0 0 0 0 0\n", encoding="ascii")
    process = ProcessResourceProvider(
        proc_statm_path=statm,
        page_size=4096,
        platform_name="Linux",
        getrusage=lambda _: SimpleNamespace(ru_maxrss=12, ru_utime=1.25, ru_stime=0.75),
        clock=lambda: NOW,
    ).sample()
    assert _values(process) == {
        "process.rss_bytes": 7 * 4096,
        "process.max_rss_bytes": 12 * 1024,
        "process.cpu_seconds_total": 2.0,
    }

    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.current").write_text("100\n", encoding="ascii")
    (cgroup / "memory.peak").write_text("200\n", encoding="ascii")
    (cgroup / "memory.max").write_text("500\n", encoding="ascii")
    (cgroup / "memory.events").write_text("high 2\nmax 3\noom 1\noom_kill 1\n", encoding="ascii")
    (cgroup / "cpu.stat").write_text(
        "usage_usec 2500000\nuser_usec 1500000\nsystem_usec 1000000\n"
        "nr_periods 10\nnr_throttled 4\nthrottled_usec 125000\n",
        encoding="ascii",
    )
    sampled = CgroupV2ResourceProvider(cgroup, clock=lambda: NOW).sample()
    values = _values(sampled)
    assert values["cgroup.cpu.usage_seconds_total"] == 2.5
    assert values["cgroup.cpu.user_seconds_total"] == 1.5
    assert values["cgroup.cpu.system_seconds_total"] == 1.0
    assert values["cgroup.cpu.throttled_seconds_total"] == 0.125
    assert values["cgroup.cpu.throttled_periods_total"] == 4
    assert values["cgroup.memory.oom_kill_total"] == 1


def test_process_ownership_only_projects_to_physical_group(tmp_path: Path) -> None:
    statm = tmp_path / "statm"
    statm.write_text("1 1\n", encoding="ascii")
    sampled = ProcessResourceProvider(
        proc_statm_path=statm,
        page_size=1,
        ownership=ExclusiveProcessOwnership("fusion[a+b]"),
        getrusage=lambda _: SimpleNamespace(ru_maxrss=1, ru_utime=0, ru_stime=0),
        platform_name="Darwin",
        clock=lambda: NOW,
    ).sample()
    assert {item.scope for item in sampled.observations} == {ResourceScope.PHYSICAL_GROUP}
    assert {item.physical_group for item in sampled.observations} == {"fusion[a+b]"}


def test_missing_process_and_cgroup_facts_are_unavailable_not_zero(tmp_path: Path) -> None:
    process = ProcessResourceProvider(
        proc_statm_path=tmp_path / "missing",
        getrusage=lambda _: (_ for _ in ()).throw(OSError("denied")),
        clock=lambda: NOW,
    ).sample()
    assert all(item.value is None for item in process.observations)

    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text("max\n", encoding="ascii")
    sampled = CgroupV2ResourceProvider(cgroup, clock=lambda: NOW).sample()
    assert _values(sampled)["cgroup.memory.limit_bytes"] is None
    assert "unlimited" in _reasons(sampled)["cgroup.memory.limit_bytes"]


class _Provider:
    name = "ok"

    def __init__(self) -> None:
        self.calls = 0
        self.closes = 0

    def sample(self) -> ResourceObservationSample:
        self.calls += 1
        return ProcessResourceProvider(
            proc_statm_path=Path("/missing"),
            getrusage=lambda _: SimpleNamespace(ru_maxrss=1, ru_utime=0, ru_stime=0),
            platform_name="Darwin",
            clock=lambda: NOW,
        ).sample()

    def close(self) -> None:
        self.closes += 1


class _BrokenProvider:
    name = "broken"

    def sample(self) -> ResourceObservationSample:
        raise RuntimeError("provider failed")

    def close(self) -> None:
        return None


def test_sampling_session_polls_once_and_fans_same_sample_to_two_consumers() -> None:
    provider = _Provider()
    evidence: list[ResourceObservationSample] = []
    metrics: list[ResourceObservationSample] = []
    session = ResourceSamplingSession(
        (provider,),
        (
            CallbackResourceConsumer("evidence", evidence.append),
            CallbackResourceConsumer("metrics", metrics.append),
        ),
        interval_seconds=60,
        clock=lambda: NOW,
    )
    sampled = session.sample_now()
    assert provider.calls == 1
    assert evidence == [sampled]
    assert metrics == [sampled]
    assert evidence[0] is metrics[0]
    session.close()
    session.close()
    assert provider.closes == 1


def test_sampling_session_disabled_and_failures_are_isolated_and_visible() -> None:
    provider = _Provider()
    disabled = ResourceSamplingSession(
        (provider,),
        (CallbackResourceConsumer("off", lambda _: None, enabled=False),),
        interval_seconds=1,
    )
    assert not disabled.start()
    assert disabled.sample_now() is None
    assert provider.calls == 0

    delivered: list[ResourceObservationSample] = []

    def broken_consumer(_: ResourceObservationSample) -> None:
        raise OSError("consumer failed")

    session = ResourceSamplingSession(
        (_BrokenProvider(), provider),
        (
            CallbackResourceConsumer("broken-consumer", broken_consumer),
            CallbackResourceConsumer("healthy", delivered.append),
        ),
        interval_seconds=0.01,
        clock=lambda: NOW,
    )
    session.sample_now()
    assert delivered
    health = session.health
    assert dict((item.name, item.failures) for item in health.provider_health)["broken"] == 1
    assert (
        dict((item.name, item.failures) for item in health.consumer_health)["broken-consumer"] == 1
    )

    assert session.start()
    assert session.start()
    deadline = time.monotonic() + 1
    while session.health.polls < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    session.stop()
    session.stop()
    assert not session.health.running


def test_sampling_session_does_not_restart_while_stopped_poll_is_still_alive() -> None:
    entered = threading.Event()
    release = threading.Event()
    threads: list[int] = []

    class SlowProvider(_Provider):
        name = "slow"

        def sample(self) -> ResourceObservationSample:
            threads.append(threading.get_ident())
            entered.set()
            release.wait(timeout=5)
            return ResourceObservationSample(NOW, ())

    session = ResourceSamplingSession(
        (SlowProvider(),),
        (CallbackResourceConsumer("consumer", lambda _: None),),
        interval_seconds=0.01,
        clock=lambda: NOW,
    )
    assert session.start()
    assert entered.wait(timeout=1)
    session.stop()
    assert session.start()
    release.set()
    deadline = time.monotonic() + 1
    while session.health.running and time.monotonic() < deadline:
        time.sleep(0.005)
    session.stop()
    session.close()
    assert len(set(threads)) == 1


def test_sampling_session_isolates_duplicate_provider_observation_identities() -> None:
    delivered: list[ResourceObservationSample] = []
    session = ResourceSamplingSession(
        (_Provider(), type("DuplicateProvider", (_Provider,), {"name": "duplicate"})()),
        (CallbackResourceConsumer("consumer", delivered.append),),
        interval_seconds=1,
        clock=lambda: NOW,
    )
    sampled = session.sample_now()
    assert sampled is not None
    assert delivered == [sampled]
    assert len(sampled.observations) == 3
    health = {item.name: item for item in session.health.provider_health}
    assert health["ok"].failures == 0
    assert health["duplicate"].failures == 3
    assert health["duplicate"].last_error_type == "ValueError"
    session.close()


class _FakeNvml:
    def __init__(self, count: int = 2) -> None:
        self.count = count
        self.inits = 0
        self.shutdowns = 0

    def nvmlInit(self) -> None:
        self.inits += 1

    def nvmlShutdown(self) -> None:
        self.shutdowns += 1

    def nvmlDeviceGetCount(self) -> int:
        return self.count

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        return index

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(used=100 + handle, total=1000 + handle)

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(gpu=25 + handle)


class NVMLError_NoPermission(RuntimeError):
    pass


def test_nvml_provider_is_lazy_multi_device_and_lifecycle_is_idempotent() -> None:
    module = _FakeNvml()
    loads = 0

    def load():  # type: ignore[no-untyped-def]
        nonlocal loads
        loads += 1
        return module

    provider = NvmlResourceProvider(module_loader=load, clock=lambda: NOW)
    assert loads == 0
    first = provider.sample()
    second = provider.sample()
    assert loads == 1
    assert module.inits == 1
    assert len(first.observations) == 6
    assert {item.subject for item in first.observations} == {"gpu:0", "gpu:1"}
    assert _values(second)["gpu.utilization_ratio"] == 0.26
    provider.close()
    provider.close()
    assert module.shutdowns == 1


@pytest.mark.parametrize(
    ("loader", "reason"),
    [
        (lambda: (_ for _ in ()).throw(ModuleNotFoundError("pynvml")), "missing_library"),
        (lambda: _FakeNvml(0), "no_device"),
    ],
)
def test_nvml_unavailable_paths_do_not_emit_false_zero(loader, reason: str) -> None:  # type: ignore[no-untyped-def]
    sampled = NvmlResourceProvider(module_loader=loader, clock=lambda: NOW).sample()
    assert all(item.value is None for item in sampled.observations)
    assert {item.unavailable_reason for item in sampled.observations} == {reason}


def test_nvml_permission_and_api_failures_are_bounded_unavailable() -> None:
    permission = _FakeNvml()
    permission.nvmlInit = lambda: (_ for _ in ()).throw(NVMLError_NoPermission())  # type: ignore[method-assign]
    unavailable = NvmlResourceProvider(module_loader=lambda: permission, clock=lambda: NOW).sample()
    assert {item.unavailable_reason for item in unavailable.observations} == {"permission_denied"}

    broken = _FakeNvml(1)
    broken.nvmlDeviceGetMemoryInfo = lambda _: (_ for _ in ()).throw(RuntimeError())  # type: ignore[method-assign]
    unavailable = NvmlResourceProvider(module_loader=lambda: broken, clock=lambda: NOW).sample()
    assert all(item.value is None for item in unavailable.observations)
    assert all(
        item.unavailable_reason == "api_failure:RuntimeError" for item in unavailable.observations
    )


def test_ray_provider_uses_certified_metrics_and_does_not_infer_actual_use(
    tmp_path: Path,
) -> None:
    discovery = tmp_path / "prom_metrics_service_discovery.json"
    discovery.write_text(json.dumps([{"targets": ["127.0.0.1:9999"]}]), encoding="utf-8")
    exposition = """
ray_resources{Name="CPU",State="AVAILABLE",Version="2.58.0"} 6
ray_resources{Name="CPU",State="USED",Version="2.58.0"} 2
ray_resources{Name="GPU",State="AVAILABLE",Version="2.58.0"} 1
ray_resources{Name="GPU",State="USED",Version="2.58.0"} 1
ray_resources{Name="memory",State="AVAILABLE",Version="2.58.0"} 100
ray_resources{Name="memory",State="USED",Version="2.58.0"} 20
ray_resources{Name="object_store_memory",State="AVAILABLE",Version="2.58.0"} 700
ray_resources{Name="object_store_memory",State="USED",Version="2.58.0"} 300
ray_object_store_memory{Location="MMAP_SHM",Version="2.58.0"} 200
ray_object_store_memory{Location="MMAP_DISK",Version="2.58.0"} 50
ray_spill_manager_objects_bytes{State="Spilled",SessionName="s1",Version="2.58.0"} 123
ray_spill_manager_objects_bytes{State="Restored",SessionName="s1",Version="2.58.0"} 23
"""
    sampled = RayMetricsResourceProvider(
        discovery,
        fetch_exposition=lambda _: exposition,
        clock=lambda: NOW,
    ).sample()
    values = _values(sampled)
    assert values["ray.cluster.cpu.capacity_cores"] == 8
    assert values["ray.cluster.cpu.available_cores"] == 6
    assert values["ray.object_store.capacity_bytes"] == 1000
    assert values["ray.object_store.available_bytes"] == 750
    assert values["ray.object_store.used_bytes"] == 250
    assert values["ray.spill_bytes_total"] == 123
    assert values["ray.restore_bytes_total"] == 23


@pytest.mark.parametrize(
    "exposition",
    [
        'ray_resources{Name="CPU",State="AVAILABLE",Version="2.59.0"} 1\n',
        "this is not prometheus exposition\n",
    ],
)
def test_ray_version_drift_and_malformed_sources_are_unavailable(
    tmp_path: Path, exposition: str
) -> None:
    discovery = tmp_path / "prom_metrics_service_discovery.json"
    discovery.write_text(json.dumps([{"targets": ["target"]}]), encoding="utf-8")
    sampled = RayMetricsResourceProvider(
        discovery,
        fetch_exposition=lambda _: exposition,
        clock=lambda: NOW,
    ).sample()
    assert all(item.value is None for item in sampled.observations)
    assert all(item.unavailable_reason for item in sampled.observations)


def test_ray_missing_discovery_is_unavailable_without_importing_ray(tmp_path: Path) -> None:
    sampled = RayMetricsResourceProvider(tmp_path / "missing", clock=lambda: NOW).sample()
    assert all(item.value is None for item in sampled.observations)
