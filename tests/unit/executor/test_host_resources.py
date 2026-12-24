from pathlib import Path

import pytest

from recipe.executor import host_resources as host
from recipe.executor.memory_pressure import cgroup_resource_directories


@pytest.mark.parametrize("version", [1, 2])
def test_cpu_width_respects_process_and_all_container_ancestors(tmp_path, monkeypatch, version):
    child = tmp_path / "job"
    child.mkdir()
    monkeypatch.setattr(host.sys, "platform", "linux")
    monkeypatch.setattr(host.os, "process_cpu_count", lambda: 12, raising=False)
    monkeypatch.setattr(host.os, "sched_getaffinity", lambda _: set(range(4)), raising=False)
    monkeypatch.setattr(
        host, "cgroup_resource_directories", lambda _: [(child, version), (tmp_path, version)]
    )
    if version == 2:
        (child / "cpu.max").write_text("300000 100000")
        (tmp_path / "cpu.max").write_text("150000 100000")
    else:
        for path, quota in ((child, 300000), (tmp_path, 150000)):
            (path / "cpu.cfs_quota_us").write_text(str(quota))
            (path / "cpu.cfs_period_us").write_text("100000")
    assert host.available_cpu_count() == 2


def test_cpu_v1_mount_selection_is_independent_of_memory_controller(tmp_path: Path):
    membership, mounts = tmp_path / "cgroup", tmp_path / "mountinfo"
    membership.write_text("2:cpu,cpuacct:/tenant/job\n3:memory:/other\n")
    mounts.write_text(f"1 0 0:1 /tenant {tmp_path} rw - cgroup cgroup rw,cpu,cpuacct\n")
    assert cgroup_resource_directories("cpu", membership, mounts) == [
        (tmp_path / "job", 1),
        (tmp_path, 1),
    ]


def test_cpu_width_falls_back_without_optional_platform_apis(monkeypatch):
    monkeypatch.setattr(host.sys, "platform", "darwin")
    monkeypatch.delattr(host.os, "process_cpu_count", raising=False)
    monkeypatch.delattr(host.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(host.os, "cpu_count", lambda: None)
    assert host.available_cpu_count() == 1
