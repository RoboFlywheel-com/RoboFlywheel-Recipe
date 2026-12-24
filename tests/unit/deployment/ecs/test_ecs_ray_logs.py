from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from tests.ecs_deployment_fakes import valid_ecs_dict

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.logging.index import build_driver_log_manifest, write_log_manifest
from recipe.common.observability.logging.manifest import LogAvailability
from recipe.common.observability.logging.setup import OperationalLoggingHealth
from recipe.deployment.ecs import EcsDeploymentConfig
from recipe.deployment.ecs.cluster_launcher import ClusterIdentity
from recipe.deployment.ecs.logs import collect_ecs_ray_logs


def _driver_line() -> str:
    return (
        json.dumps(
            {
                "sequence": 1,
                "observed_at": "2026-09-13T01:00:00.000Z",
                "run_id": "run-1",
            }
        )
        + "\n"
    )


def test_collect_ecs_ray_logs_uses_strict_ssh_and_indexes_each_node(tmp_path: Path) -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    identity = ClusterIdentity("0123456789ab", "roboflywheel-0123456789ab", "container")
    paths = resolve_run_control_paths("run-1", run_root=tmp_path / "runs")
    paths.driver_log_file.parent.mkdir(parents=True)
    paths.driver_log_file.write_text(_driver_line(), encoding="utf-8")
    initial = build_driver_log_manifest(
        run_id="run-1",
        driver_log_file=paths.driver_log_file,
        health=OperationalLoggingHealth(False, 0, None),
    )
    write_log_manifest(paths.log_manifest_file, initial)
    commands: list[tuple[str, ...]] = []

    def runner(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 45.0
        commands.append(command)
        assert command[:3] == ("ssh", "-o", "BatchMode=yes")
        assert "IdentitiesOnly=yes" in command
        assert "StrictHostKeyChecking=yes" in command
        assert command[command.index("-i") + 1] == config.ssh.private_key_path
        remote = shlex.split(command[-1])
        assert remote[:3] == ["docker", "exec", identity.container_name]
        assert remote[3:5] == ["python", "-c"]
        target = Path(remote[7])
        node_name = remote[8]
        node_ip = remote[9]
        assert command[-2] == f"{config.ssh.user}@{node_ip}"
        target.mkdir(parents=True)
        (target / "worker-abc123-job-4567.out").write_text(node_name, encoding="utf-8")
        (target / "raylet.err").write_text("raylet", encoding="utf-8")
        (target / "dashboard_agent.log").write_text("dashboard", encoding="utf-8")
        payload = {
            "node_name": node_name,
            "node_ip": node_ip,
            "file_count": 3,
            "byte_count": len(node_name) + len("rayletdashboard"),
            "selection_truncated": False,
            "files": [
                {
                    "name": "worker-abc123-job-4567.out",
                    "truncated": node_name == "worker-1",
                },
                {"name": "raylet.err", "truncated": False},
                {"name": "dashboard_agent.log", "truncated": False},
            ],
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    result = collect_ecs_ray_logs(
        config,
        identity,
        paths,
        run_id="run-1",
        runner=runner,
    )

    assert result.succeeded
    assert len(commands) == 3
    assert [node.node_name for node in result.nodes] == ["head", "worker-1", "worker-2"]
    assert len({node.directory for node in result.nodes}) == 3
    manifest = json.loads(paths.log_manifest_file.read_text(encoding="utf-8"))
    ray_sources = [source for source in manifest["sources"] if source["source"].startswith("ray")]
    assert len(ray_sources) == 9
    assert {source["node_id"] for source in ray_sources} == {
        config.nodes.head_ip,
        *config.nodes.worker_ips,
    }
    assert {source["source"] for source in ray_sources} == {
        "ray.worker",
        "ray.raylet",
        "ray.dashboard_agent",
    }
    worker_one = next(
        source
        for source in ray_sources
        if source["source"] == "ray.worker" and source["node_id"] == config.nodes.worker_ips[0]
    )
    assert worker_one["truncated"] is True
    assert worker_one["path_or_backend"].startswith("logs/ray/nodes/worker-1-")


def test_collection_failure_is_best_effort_and_manifest_records_unavailable_node(
    tmp_path: Path,
) -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    identity = ClusterIdentity("0123456789ab", "roboflywheel-0123456789ab", "container")
    paths = resolve_run_control_paths("run-1", run_root=tmp_path / "runs")
    paths.driver_log_file.parent.mkdir(parents=True)
    paths.driver_log_file.write_text(_driver_line(), encoding="utf-8")

    def runner(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        node_ip = command[-2].split("@", maxsplit=1)[1]
        if node_ip == config.nodes.worker_ips[0]:
            return subprocess.CompletedProcess(command, 125, "", "container is not running")
        remote = shlex.split(command[-1])
        target = Path(remote[7])
        target.mkdir(parents=True)
        (target / "raylet.out").write_text("ok", encoding="utf-8")
        payload = {
            "file_count": 1,
            "byte_count": 2,
            "selection_truncated": False,
            "files": [{"name": "raylet.out", "truncated": False}],
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    result = collect_ecs_ray_logs(
        config,
        identity,
        paths,
        run_id="run-1",
        runner=runner,
    )

    assert not result.succeeded
    assert result.manifest_updated
    failed = result.nodes[1]
    assert failed.error_type == "command_failed"
    assert "container is not running" in (failed.detail or "")
    manifest = json.loads(paths.log_manifest_file.read_text(encoding="utf-8"))
    unavailable = [
        source for source in manifest["sources"] if source["node_id"] == config.nodes.worker_ips[0]
    ]
    assert len(unavailable) == 1
    assert unavailable[0]["availability"] == LogAvailability.UNAVAILABLE.value
    assert unavailable[0]["source"] == "ray"


def test_remote_collection_script_copies_bounded_tail_and_ignores_other_files(
    tmp_path: Path,
) -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    identity = ClusterIdentity("0123456789ab", "roboflywheel-0123456789ab", "container")
    paths = resolve_run_control_paths("run-1", run_root=tmp_path / "runs")
    captured: dict[str, tuple[str, ...]] = {}

    def runner(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        captured["remote"] = tuple(shlex.split(command[-1]))
        return subprocess.CompletedProcess(command, 1, "", "stop")

    collect_ecs_ray_logs(config, identity, paths, run_id="run-1", runner=runner)
    remote = captured["remote"]
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    (source / "worker-abc-job-1234.out").write_bytes(b"0123456789")
    (source / "ignored.log").write_text("ignored", encoding="utf-8")
    command = [
        sys.executable,
        "-c",
        remote[5],
        str(source),
        str(target),
        "worker-1",
        "10.20.0.11",
        json.dumps(["worker-*.out"]),
        "4",
        "4",
        "4",
        "collection.json",
    ]

    completed = subprocess.run(command, capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    assert (target / "worker-abc-job-1234.out").read_bytes() == b"6789"
    assert not (target / "ignored.log").exists()
    metadata = json.loads((target / "collection.json").read_text(encoding="utf-8"))
    assert metadata["files"][0]["source_byte_start"] == 6
    assert metadata["files"][0]["truncated"] is True
