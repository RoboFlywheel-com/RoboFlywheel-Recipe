from __future__ import annotations

import os
from pathlib import Path

from recipe.common.observability.evidence.resource_sampler import sample_local_resources


def test_local_resource_sampler_reads_proc_cgroup_and_sticky_oom(tmp_path: Path) -> None:
    proc_statm = tmp_path / "proc-statm"
    proc_statm.write_text("100 7 0 0 0 0 0\n", encoding="ascii")
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.current").write_text("1000\n", encoding="ascii")
    (cgroup / "memory.peak").write_text("2000\n", encoding="ascii")
    (cgroup / "memory.max").write_text("4096\n", encoding="ascii")
    (cgroup / "memory.events").write_text(
        "low 0\nhigh 2\nmax 3\noom 1\noom_kill 1\n", encoding="ascii"
    )

    sample = sample_local_resources(
        tmp_path,
        proc_statm_path=proc_statm,
        cgroup_root=cgroup,
    )

    metrics = dict(sample.metrics)
    counters = dict(sample.counters)
    assert metrics["process_rss_bytes"] == 7 * os.sysconf("SC_PAGE_SIZE")
    assert metrics["cgroup_memory_current_bytes"] == 1000
    assert metrics["cgroup_memory_peak_bytes"] == 2000
    assert metrics["cgroup_memory_limit_bytes"] == 4096
    assert metrics["run_disk_free_bytes"] > 0
    assert counters["cgroup_memory_oom_kill"] == 1
    assert sample.exit_reasons == ("cgroup_oom_kill_observed",)
    assert "gpu" in dict(sample.unavailable)
    assert "ray_object_store" in dict(sample.unavailable)


def test_local_resource_sampler_reports_unavailable_cgroup_without_failing(
    tmp_path: Path,
) -> None:
    sample = sample_local_resources(
        tmp_path,
        proc_statm_path=tmp_path / "missing-statm",
        cgroup_root=tmp_path / "missing-cgroup",
    )

    assert "process_max_rss_bytes" in dict(sample.metrics)
    assert dict(sample.unavailable)["cgroup_memory"] == "cgroup v2 memory metrics unavailable"
