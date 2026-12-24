from pathlib import Path

import pytest

from recipe.executor import memory_pressure as memory


@pytest.fixture
def linux_memory(tmp_path, monkeypatch):
    host = {"available": 64 * 1024**3}
    directories = []
    original = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return f"MemTotal: 134217728 kB\nMemAvailable: {host['available'] // 1024} kB\n"
        return original(path, *args, **kwargs)

    def group(version, limit, used, stats=None):
        directory = tmp_path / str(len(directories))
        directory.mkdir()
        (directory / ("memory.max" if version == 2 else "memory.limit_in_bytes")).write_text(
            str(limit)
        )
        (directory / ("memory.current" if version == 2 else "memory.usage_in_bytes")).write_text(
            str(used)
        )
        if stats is not None:
            (directory / "memory.stat").write_text(stats)
        directories.append((directory, version))
        return directory

    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(
        memory.os, "sysconf", lambda key: 4096 if key == "SC_PAGE_SIZE" else 33554432
    )
    monkeypatch.setattr(memory, "cgroup_memory_directories", lambda: directories)
    monkeypatch.setattr(Path, "read_text", read)
    return group, host


@pytest.mark.parametrize("version,key", [(1, "total_inactive_file"), (2, "inactive_file")])
def test_inactive_file_cache_does_not_block_source_admission(linux_memory, version, key):
    from recipe.govern.pipeline.result_handoff import ResultHandoff

    group, _ = linux_memory
    group(version, 25769803776, 23533424640, f"{key} 11444637696\n")
    gate = memory.MemoryPressureGate()
    assert gate.latest.available_bytes == 13681016832
    assert not gate.pressured()
    with pytest.raises(ValueError, match="20% safety margin"):
        gate.validate_budget(gate.latest.limit_bytes)
    inbox = ResultHandoff(
        budget_bytes=10307502080, run_id="cached-source", pressured=gate.pressured
    )
    try:
        assert inbox.can_admit()
        assert inbox.snapshot()["control_capacity_waiting"] == []
    finally:
        inbox.close()


def test_inactive_cache_does_not_hide_parent_or_host_pressure(linux_memory):
    group, host = linux_memory
    group(2, 24 * 1024**3, 22 * 1024**3, f"inactive_file {12 * 1024**3}\n")
    parent = group(2, 32 * 1024**3, 31 * 1024**3, "inactive_file 0\n")
    observed = memory.read_memory_headroom()
    assert observed.limit_bytes == 24 * 1024**3
    assert observed.available_bytes == 1024**3
    assert observed.pressured
    (parent / "memory.stat").write_text(f"inactive_file {20 * 1024**3}\n")
    host["available"] = 2 * 1024**3
    assert memory.read_memory_headroom().available_bytes == host["available"]
    assert memory.read_memory_headroom().pressured


@pytest.mark.parametrize("stats", [None, "", "inactive_file 18000\ncache 18000\n"])
def test_v1_missing_hierarchical_stat_remains_conservative(linux_memory, stats):
    group, _ = linux_memory
    group(1, 20000, 18000, stats)
    observed = memory.read_memory_headroom()
    assert observed.available_bytes == 2000
    assert observed.pressured


@pytest.mark.parametrize("inactive,expected", [(-5000, 2000), (30000, 20000)])
def test_inactive_file_accounting_is_bounded(linux_memory, inactive, expected):
    group, _ = linux_memory
    group(2, 20000, 18000, f"inactive_file {inactive}\n")
    assert memory.read_memory_headroom().available_bytes == expected


def test_invalid_stat_is_reported_instead_of_disabling_protection(linux_memory):
    group, _ = linux_memory
    group(2, 20000, 18000, "inactive_file invalid\n")
    with pytest.raises(ValueError, match="invalid"):
        memory.read_memory_headroom()


def test_real_pressure_blocks_new_sources_but_allows_completion_and_resampling(
    linux_memory, monkeypatch
):
    from recipe.govern.pipeline.result_handoff import ResultHandoff, ResultReference

    group, _ = linux_memory
    directory = group(2, 24 * 1024**3, 8 * 1024**3, "inactive_file 0\n")
    now = [0.0]
    monkeypatch.setattr(memory.time, "monotonic", lambda: now[0])
    gate = memory.MemoryPressureGate()
    inbox = ResultHandoff(budget_bytes=1024**2, run_id="pressure-cycle", pressured=gate.pressured)
    try:
        assert inbox.can_admit()
        assert inbox.task_payload_admitted("first", 1, "dataset", 1)
        (directory / "memory.current").write_text(str(23 * 1024**3))
        now[0] += 2
        assert not inbox.can_admit()
        assert inbox.try_acquire(65536)
        assert inbox.try_receive(ResultReference("first", "dataset", None, live=object()))
        inbox.completed(inbox.take(), 1)
        inbox.release(65536)
        assert inbox.snapshot()["total_reserved_bytes"] == 0
        assert not inbox.can_admit()
        (directory / "memory.current").write_text(str(8 * 1024**3))
        now[0] += 2
        assert inbox.can_admit()
        assert inbox.task_payload_admitted("next", 1, "dataset", 1)
    finally:
        inbox.close()


def test_cgroup_mount_root_and_ancestor_limits(tmp_path, monkeypatch):
    mount = tmp_path / "memory"
    child = mount / "job"
    child.mkdir(parents=True)
    membership, mounts = tmp_path / "cgroup", tmp_path / "mountinfo"
    membership.write_text("0::/tenant/job\n")
    mounts.write_text(f"1 0 0:1 /tenant {mount} rw - cgroup2 cgroup rw\n")
    directories = memory.cgroup_memory_directories(membership, mounts)
    assert directories == [(child, 2), (mount, 2)]
    (child / "memory.max").write_text("100000")
    (child / "memory.current").write_text("1000")
    (mount / "memory.max").write_text("80000")
    (mount / "memory.current").write_text("70000")
    monkeypatch.setattr(memory, "cgroup_memory_directories", lambda: directories)
    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory.os, "sysconf", lambda _: 1024)
    original = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return "MemTotal: 1024 kB\nMemAvailable: 512 kB\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    observed = memory.read_memory_headroom()
    assert observed.limit_bytes == 80000
    assert observed.available_bytes == 10000
    assert observed.pressured


def test_cgroup_v1_resolves_only_memory_controller(tmp_path):
    membership, mounts = tmp_path / "cgroup", tmp_path / "mountinfo"
    membership.write_text("2:cpu:/ignored\n3:memory:/a/b\n")
    mounts.write_text(f"1 0 0:1 / {tmp_path} rw - cgroup cgroup rw,memory\n")
    assert memory.cgroup_memory_directories(membership, mounts) == [
        (tmp_path / "a/b", 1),
        (tmp_path / "a", 1),
        (tmp_path, 1),
    ]


@pytest.mark.parametrize(
    ("available_percent", "pressured"),
    [(40, False), (20, False), (19, True)],
)
def test_darwin_uses_the_kernel_available_memory_percentage(
    monkeypatch, available_percent, pressured
):
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory.os, "sysconf", lambda _: 1024)

    def check_output(command, *, text):
        if command == ["/usr/bin/vm_stat"]:
            return (
                "Mach Virtual Memory Statistics: (page size of 1024 bytes)\n"
                "Pages free: 10.\nPages inactive: 100.\nPages speculative: 0.\n"
            )
        assert command == ["/usr/sbin/sysctl", "-n", "kern.memorystatus_level"]
        assert text
        return f"{available_percent}\n"

    monkeypatch.setattr(memory.subprocess, "check_output", check_output)
    observed = memory.read_memory_headroom()
    assert observed.available_bytes == 1024**2 * available_percent // 100
    assert observed.pressured == pressured


def test_darwin_rejects_invalid_kernel_memory_percentage(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory.subprocess, "check_output", lambda *a, **kw: "101\n")

    with pytest.raises(RuntimeError, match="Darwin available memory percentage"):
        memory.read_memory_headroom()
