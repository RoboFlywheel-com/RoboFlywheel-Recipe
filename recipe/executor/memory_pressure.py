"""Host/cgroup headroom for new work; existing completion leases keep progressing."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class MemoryHeadroom:
    limit_bytes: int
    available_bytes: int

    @property
    def margin_bytes(self) -> int:
        return self.limit_bytes // 5

    @property
    def pressured(self) -> bool:
        return self.available_bytes < self.margin_bytes


def cgroup_memory_directories(
    membership: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
) -> list[tuple[Path, int]]:
    return cgroup_resource_directories("memory", membership, mounts)


def cgroup_resource_directories(
    controller: str,
    membership: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
) -> list[tuple[Path, int]]:
    """Resolve the process cgroup and every visible ancestor constraint."""
    if not membership.is_file() or not mounts.is_file():
        return []
    groups = {}
    for line in membership.read_text().splitlines():
        _, controllers, location = line.split(":", 2)
        if not controllers or controller in controllers.split(","):
            groups[2 if not controllers else 1] = PurePosixPath(location)
    result = []
    for line in mounts.read_text().splitlines():
        fields, filesystem = line.split(" - ", 1)
        kind, _, options = filesystem.split()[:3]
        version = 2 if kind == "cgroup2" else 1
        if kind not in {"cgroup", "cgroup2"} or version not in groups:
            continue
        if version == 1 and controller not in options.split(","):
            continue
        values = fields.split()
        root, mount = PurePosixPath(values[3]), Path(values[4])
        group_location = groups[version]
        if not group_location.is_relative_to(root):
            continue
        directory = mount / group_location.relative_to(root)
        while directory.is_relative_to(mount):
            result.append((directory, version))
            if directory == mount:
                break
            directory = directory.parent
    return result


def default_result_processing_budget_bytes() -> int:
    """Share usable physical memory between Driver processing and producer work."""
    memory = read_memory_headroom()
    return max(1, ((memory.limit_bytes - memory.margin_bytes) // 2) // (1024**2) * (1024**2))


def read_memory_headroom() -> MemoryHeadroom:
    total = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    if sys.platform == "linux":
        entries = {
            key: int(value.split()[0]) * 1024
            for key, value in (
                line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
            )
        }
        available = entries["MemAvailable"]
        for directory, version in cgroup_memory_directories():
            limit_path = directory / ("memory.max" if version == 2 else "memory.limit_in_bytes")
            used_path = directory / ("memory.current" if version == 2 else "memory.usage_in_bytes")
            if limit_path.is_file() and used_path.is_file():
                raw = limit_path.read_text().strip()
                if raw != "max":
                    limit, used = int(raw), int(used_path.read_text().strip())
                    total = min(total, limit)
                    stat_path = directory / "memory.stat"
                    inactive_file = 0
                    if stat_path.is_file():
                        stats = dict(line.split() for line in stat_path.read_text().splitlines())
                        key = "inactive_file" if version == 2 else "total_inactive_file"
                        inactive_file = max(0, int(stats.get(key, "0")))
                    # Inactive file pages are reclaimable; anonymous and active pages still count.
                    working_set = max(0, used - inactive_file)
                    available = min(available, max(0, limit - working_set))
    elif sys.platform == "darwin":
        # The kernel counts reclaimable file-backed pages across all VM queues.
        raw = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_level"], text=True
        )
        try:
            available_percent = int(raw)
        except ValueError as error:
            raise RuntimeError("invalid Darwin available memory percentage") from error
        if not 0 <= available_percent <= 100:
            raise RuntimeError("invalid Darwin available memory percentage")
        available = total * available_percent // 100
    else:
        raise RuntimeError("bounded result execution requires host memory headroom support")
    return MemoryHeadroom(total, available)


class MemoryPressureGate:
    sample_interval_seconds = 1.0

    def __init__(self) -> None:
        self.latest = read_memory_headroom()
        self._sampled = time.monotonic()
        self.wait_samples = 0

    def pressured(self) -> bool:
        if time.monotonic() - self._sampled >= self.sample_interval_seconds:
            self.latest = read_memory_headroom()
            self._sampled = time.monotonic()
            self.wait_samples += int(self.latest.pressured)
        return self.latest.pressured

    def validate_budget(self, budget_bytes: int) -> None:
        if budget_bytes > self.latest.limit_bytes - self.latest.margin_bytes:
            raise ValueError(
                "result processing memory budget exceeds effective host/cgroup "
                "capacity after the 20% safety margin"
            )
