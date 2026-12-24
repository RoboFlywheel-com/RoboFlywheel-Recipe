"""Driver CPU capacity constrained by process affinity and cgroup ancestors."""

from __future__ import annotations

import math
import os
import sys

from recipe.executor.memory_pressure import cgroup_resource_directories


def available_cpu_count() -> int:
    """Return a usable thread width, including fractional container CPU quotas."""
    process_count = getattr(os, "process_cpu_count", os.cpu_count)()
    capacities = [float(process_count or 1)]
    if hasattr(os, "sched_getaffinity"):
        capacities.append(float(len(os.sched_getaffinity(0))))
    if sys.platform == "linux":
        for directory, version in cgroup_resource_directories("cpu"):
            if version == 2:
                path = directory / "cpu.max"
                if not path.is_file():
                    continue
                quota, period = path.read_text().split()
                if quota != "max":
                    capacities.append(int(quota) / int(period))
            else:
                quota_path = directory / "cpu.cfs_quota_us"
                period_path = directory / "cpu.cfs_period_us"
                if not quota_path.is_file() or not period_path.is_file():
                    continue
                quota_value = int(quota_path.read_text())
                if quota_value > 0:
                    capacities.append(quota_value / int(period_path.read_text()))
    return max(1, math.ceil(min(capacities)))
