from __future__ import annotations

import subprocess
from collections.abc import Callable
from copy import deepcopy

import pytest
from tests.ecs_deployment_fakes import generic_ecs_dict, valid_ecs_dict

from recipe.deployment.ecs import (
    EcsCheckScope,
    EcsDeploymentConfig,
    EcsNodeRole,
    EcsPreflightError,
    EcsPreflightFailureKind,
    build_ecs_preflight_plan,
    execute_ecs_preflight,
    require_ecs_preflight,
)


class RecordingRunner:
    def __init__(
        self,
        outcome: Callable[[tuple[str, ...], float], subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.commands: list[tuple[tuple[str, ...], float]] = []
        self._outcome = outcome or self._success

    def __call__(
        self, command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append((command, timeout_seconds))
        return self._outcome(command, timeout_seconds)

    @staticmethod
    def _success(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


@pytest.mark.parametrize("worker_count", [1, 2, 3])
def test_generic_preflight_plan_supports_variable_worker_counts(worker_count: int) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=worker_count))

    plan = build_ecs_preflight_plan(config)

    targets = {check.target for check in plan}
    assert len(targets) == worker_count + 1
    assert {target.private_ip for target in targets} == {
        "10.20.0.10",
        *(f"10.20.0.{index}" for index in range(11, 11 + worker_count)),
    }
    assert all(check.scope is EcsCheckScope.GENERIC for check in plan)
    assert not any(check.check_id.startswith("gpu.") for check in plan)
    assert not any(check.check_id.startswith("profile.") for check in plan)
    checks_per_target = {
        target.name: sum(check.target == target for check in plan) for target in targets
    }
    assert checks_per_target == {
        "head": 21,
        **{f"worker-{index}": 17 for index in range(1, worker_count + 1)},
    }


def test_preflight_requires_launcher_tools_on_hosts_and_in_the_runtime_image() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    plan = build_ecs_preflight_plan(config)

    for target_name in ("head", "worker-1"):
        checks = {check.check_id: check for check in plan if check.target.name == target_name}
        assert checks["host.rsync"].remote_command == "command -v rsync >/dev/null"
        assert "--entrypoint /bin/sh" in checks["image.rsync"].remote_command
        assert "command -v rsync" in checks["image.rsync"].remote_command
        if target_name == "head":
            assert "--entrypoint /bin/sh" in checks["image.ssh_client"].remote_command
            assert "command -v ssh" in checks["image.ssh_client"].remote_command
        else:
            assert "image.ssh_client" not in checks
        assert "${HOME:-}" in checks["image.runtime_home"].remote_command
        assert 'test -w "$HOME"' in checks["image.runtime_home"].remote_command
        bootstrap = checks["container.launcher_bootstrap"].remote_command
        assert "docker run --name" in bootstrap
        assert "docker exec -i" in bootstrap
        assert "ray_bootstrap_preflight" in bootstrap
        assert "--network=host" not in bootstrap
        assert bootstrap.count("--net=host") == 1
        assert "--entrypoint" not in bootstrap


def test_preflight_checks_model_key_file_on_every_node_without_reading_value() -> None:
    raw = valid_ecs_dict()
    raw["mounts"]["model_api_key_host_path"] = "/etc/example/model-api-key"
    raw["mounts"]["model_api_key_container_path"] = "/run/secrets/model-api-key"
    plan = build_ecs_preflight_plan(EcsDeploymentConfig.from_dict(raw))

    checks = [check for check in plan if check.check_id == "secret.model_api_key_permissions"]
    assert {check.target.name for check in checks} == {"head", "worker-1", "worker-2"}
    assert all("/etc/example/model-api-key" in check.remote_command for check in checks)
    assert all("cat " not in check.remote_command for check in checks)
    mounts = [check for check in plan if check.check_id == "container.mount_access"]
    assert mounts
    assert all("/run/secrets/model-api-key,readonly" in check.remote_command for check in mounts)


def test_generic_gpu_checks_follow_declared_node_resources() -> None:
    raw = generic_ecs_dict(worker_count=3)
    ray = deepcopy(raw["ray"])
    assert isinstance(ray, dict)
    ray["head_gpus"] = 2
    ray["worker_gpus"] = 4
    raw["ray"] = ray
    config = EcsDeploymentConfig.from_dict(raw)

    plan = build_ecs_preflight_plan(config)
    gpu_checks = [check for check in plan if check.check_id.startswith("gpu.")]

    assert len(gpu_checks) == 2 * 4
    assert {check.target.name for check in gpu_checks} == {
        "head",
        "worker-1",
        "worker-2",
        "worker-3",
    }
    assert any('test "$count" -ge 2' in check.remote_command for check in gpu_checks)
    assert any('test "$count" -ge 4' in check.remote_command for check in gpu_checks)


def test_preflight_uses_non_interactive_ssh_for_head_itself_and_every_worker() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=3))
    runner = RecordingRunner()

    report = execute_ecs_preflight(config, runner=runner, connect_timeout_seconds=7)

    assert report.passed
    assert len(report.nodes) == 4
    assert report.check_count == len(runner.commands)
    destinations = {command[-2] for command, _ in runner.commands}
    assert destinations == {
        "clusterops@10.20.0.10",
        "clusterops@10.20.0.11",
        "clusterops@10.20.0.12",
        "clusterops@10.20.0.13",
    }
    for command, _ in runner.commands:
        assert command[:3] == ("ssh", "-o", "BatchMode=yes")
        assert "ConnectTimeout=7" in command
        assert "StrictHostKeyChecking=yes" in command
        assert command[-1]


def test_preflight_plan_uses_role_specific_local_mounts_and_immutable_identity() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    plan = build_ecs_preflight_plan(config)
    by_key = {(check.target.name, check.check_id): check for check in plan}

    assert "/data/head/checkpoints" in by_key[("head", "filesystem.local_access")].remote_command
    assert "/data/head/catalogs" in by_key[("head", "filesystem.catalog_access")].remote_command
    assert "/data/worker" in by_key[("worker-1", "filesystem.local_access")].remote_command
    software_command = by_key[("head", "image.software_identity")].remote_command
    assert "3.12" in software_command
    assert "2.58.0" in software_command
    assert "0.1.0.dev0" in software_command
    assert config.image.reference in by_key[("head", "image.digest")].remote_command
    local_fs_command = by_key[("head", "filesystem.local_filesystem")].remote_command
    different_device_command = by_key[("head", "filesystem.local_not_nas")].remote_command
    catalog_fs_command = by_key[("head", "filesystem.catalog_filesystem")].remote_command
    catalog_device_command = by_key[("head", "filesystem.catalog_not_nas")].remote_command
    assert "findmnt -T" in local_fs_command
    for remote_filesystem in (
        "nfs",
        "nfs4",
        "cifs",
        "smb2",
        "smb3",
        "ceph",
        "glusterfs",
        "lustre",
        "fuse.*",
        "fuseblk",
    ):
        assert remote_filesystem in local_fs_command
        assert remote_filesystem in different_device_command
        assert remote_filesystem in catalog_fs_command
        assert remote_filesystem in catalog_device_command
    mount_command = by_key[("head", "container.mount_access")].remote_command
    assert "/data/head/checkpoints" in mount_command
    assert "/data/head/catalogs" in mount_command


def test_preflight_accepts_preloaded_local_image_id_without_pull() -> None:
    raw = generic_ecs_dict()
    raw["image"] = {
        "reference": "sha256:" + "b" * 64,
        "pull_before_run": False,
    }
    config = EcsDeploymentConfig.from_dict(raw)

    plan = build_ecs_preflight_plan(config)
    head_checks = {check.check_id: check for check in plan if check.target.name == "head"}

    assert "image.pull" not in head_checks
    assert "{{.Id}}" in head_checks["image.digest"].remote_command
    assert config.image.reference in head_checks["image.digest"].remote_command


def test_preflight_rejects_symlinked_secret_files() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    plan = build_ecs_preflight_plan(config)
    secret_check = next(
        check
        for check in plan
        if check.target.name == "head" and check.check_id == "secret.file_permissions"
    )

    assert "test ! -L /etc/example/credentials.toml" in secret_check.remote_command


def test_preflight_aggregates_failures_across_nodes_and_checks() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=2))

    def fail_selected(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        remote = command[-1]
        if remote == "docker info >/dev/null" or "find /etc/example/credentials.toml" in remote:
            return subprocess.CompletedProcess(
                command, 17, stdout="", stderr="qualification failed"
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    runner = RecordingRunner(fail_selected)
    report = execute_ecs_preflight(config, runner=runner)

    assert not report.passed
    assert report.check_count == 55
    assert len(report.failures) == 6
    assert {failure.target.name for failure in report.failures} == {
        "head",
        "worker-1",
        "worker-2",
    }
    assert {failure.check_id for failure in report.failures} == {
        "docker.daemon",
        "secret.file_permissions",
    }
    assert all(
        failure.failure_kind is EcsPreflightFailureKind.COMMAND_FAILED
        for failure in report.failures
    )
    assert len(runner.commands) == report.check_count


def test_preflight_classifies_missing_ssh_and_timeout_without_losing_report() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    calls = 0

    def exceptional_runner(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise FileNotFoundError("ssh")
        if calls == 2:
            raise subprocess.TimeoutExpired(command, timeout_seconds, stderr="timed out")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    report = execute_ecs_preflight(config, runner=exceptional_runner)

    assert [failure.failure_kind for failure in report.failures] == [
        EcsPreflightFailureKind.EXECUTABLE_MISSING,
        EcsPreflightFailureKind.TIMEOUT,
    ]
    assert report.check_count == 38


def test_preflight_failure_details_are_bounded_and_redact_common_secrets() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def leaking_runner(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        return subprocess.CompletedProcess(
            command,
            1,
            stdout=(
                "access_key_secret=very-secret-value AUTHTOKEN=auth-secret "
                "api_key=api-secret MYTOKEN:token-secret " + "x" * 2000
            ),
            stderr="password=hunter2 https://user:registry-secret@example.invalid/v2/",
        )

    report = execute_ecs_preflight(config, runner=leaking_runner)
    details = "\n".join(failure.detail or "" for failure in report.failures)

    assert "very-secret-value" not in details
    assert "hunter2" not in details
    assert "registry-secret" not in details
    assert "auth-secret" not in details
    assert "api-secret" not in details
    assert "token-secret" not in details
    assert "AUTHTOKEN=<redacted>" in details
    assert "api_key=<redacted>" in details
    assert "MYTOKEN=<redacted>" in details
    assert "<redacted>" in details
    assert all(len(failure.detail or "") <= 1000 for failure in report.failures)


def test_require_preflight_raises_structured_error_after_full_execution() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def failing_runner(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="no")

    runner = RecordingRunner(failing_runner)
    with pytest.raises(EcsPreflightError, match="38 of 38") as captured:
        require_ecs_preflight(config, runner=runner)

    assert captured.value.report.check_count == 38
    assert len(runner.commands) == 38


def test_plan_and_report_never_embed_secret_file_contents() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    plan_text = "\n".join(check.remote_command for check in build_ecs_preflight_plan(config))

    assert "credentials.toml" in plan_text
    assert "access_key_secret=" not in plan_text
    assert "registry_password=" not in plan_text
    assert not any("cat " in check.remote_command for check in build_ecs_preflight_plan(config))
    assert all(
        check.target.role in {EcsNodeRole.HEAD, EcsNodeRole.WORKER}
        for check in build_ecs_preflight_plan(config)
    )
