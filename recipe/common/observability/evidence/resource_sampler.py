"""Compatibility wrapper over the backend-aware local resource providers."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from recipe.common.observability.evidence.resources import ResourceSample
from recipe.common.observability.resources import CgroupV2ResourceProvider, ProcessResourceProvider
from recipe.common.observability.resources.models import ResourceMetricKind

_DEFAULT_PROC_STATM = Path("/proc/self/statm")
_DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
_LEGACY_NAMES = {
    "process.rss_bytes": "process_rss_bytes",
    "process.max_rss_bytes": "process_max_rss_bytes",
    "process.cpu_seconds_total": "process_cpu_seconds_total",
    "cgroup.memory.current_bytes": "cgroup_memory_current_bytes",
    "cgroup.memory.peak_bytes": "cgroup_memory_peak_bytes",
    "cgroup.memory.limit_bytes": "cgroup_memory_limit_bytes",
    "cgroup.memory.high_total": "cgroup_memory_high",
    "cgroup.memory.max_total": "cgroup_memory_max",
    "cgroup.memory.oom_total": "cgroup_memory_oom",
    "cgroup.memory.oom_kill_total": "cgroup_memory_oom_kill",
    "cgroup.cpu.usage_seconds_total": "cgroup_cpu_usage_seconds_total",
    "cgroup.cpu.user_seconds_total": "cgroup_cpu_user_seconds_total",
    "cgroup.cpu.system_seconds_total": "cgroup_cpu_system_seconds_total",
    "cgroup.cpu.periods_total": "cgroup_cpu_periods_total",
    "cgroup.cpu.throttled_periods_total": "cgroup_cpu_throttled_periods_total",
    "cgroup.cpu.throttled_seconds_total": "cgroup_cpu_throttled_seconds_total",
}


def sample_local_resources(
    run_directory: Path,
    *,
    proc_statm_path: Path = _DEFAULT_PROC_STATM,
    cgroup_root: Path = _DEFAULT_CGROUP_ROOT,
) -> ResourceSample:
    """Collect the legacy Evidence sample without importing optional backends."""

    metrics: dict[str, int | float] = {}
    counters: dict[str, int] = {}
    unavailable: dict[str, str] = {
        "gpu": "NVML sampler not configured",
        "ray_object_store": "Ray metrics sampler not configured",
    }
    exit_reasons: list[str] = []

    for provider in (
        ProcessResourceProvider(proc_statm_path=proc_statm_path),
        CgroupV2ResourceProvider(cgroup_root),
    ):
        sampled = provider.sample()
        for item in sampled.observations:
            legacy_name = _LEGACY_NAMES[item.metric_name]
            if item.value is None:
                assert item.unavailable_reason is not None
                unavailable[legacy_name] = item.unavailable_reason
            elif item.kind is ResourceMetricKind.COUNTER and item.unit.value == "count":
                counters[legacy_name] = int(item.value)
            else:
                metrics[legacy_name] = item.value
        provider.close()
    if counters.get("cgroup_memory_oom_kill", 0) > 0:
        exit_reasons.append("cgroup_oom_kill_observed")
    if not any(name.startswith("cgroup_memory_") for name in (*metrics, *counters)):
        unavailable["cgroup_memory"] = "cgroup v2 memory metrics unavailable"
    if "cgroup_memory_limit_bytes" not in metrics:
        unavailable["cgroup_memory_limit"] = "cgroup memory limit is unlimited or unavailable"

    try:
        usage = shutil.disk_usage(run_directory)
    except OSError as error:
        unavailable["run_disk"] = f"disk usage unavailable: {type(error).__name__}"
    else:
        metrics["run_disk_used_bytes"] = usage.used
        metrics["run_disk_free_bytes"] = usage.free

    return ResourceSample.create(
        captured_at=_utc_now(),
        metrics=metrics,
        counters=counters,
        unavailable=unavailable,
        exit_reasons=tuple(exit_reasons),
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
