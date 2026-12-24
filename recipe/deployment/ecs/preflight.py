"""Host and image qualification for static ECS Ray clusters."""

from __future__ import annotations

import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

from recipe.deployment.ecs._redaction import sanitize_output as _sanitize_output
from recipe.deployment.ecs.cluster_launcher import generate_cluster_launcher_config
from recipe.deployment.ecs.config import EcsDeploymentConfig, EcsImageConfig
from recipe.deployment.ecs.errors import EcsPreflightError
from recipe.deployment.ecs.mounts import build_bind_mounts

CommandRunner: TypeAlias = Callable[[tuple[str, ...], float], subprocess.CompletedProcess[str]]

_REMOTE_FILESYSTEM_PATTERN = "nfs|nfs4|cifs|smb2|smb3|ceph|glusterfs|lustre|fuse.*|fuseblk"


class EcsNodeRole(str, Enum):
    """Static role assigned to one ECS host."""

    HEAD = "head"
    WORKER = "worker"


class EcsCheckScope(str, Enum):
    """Layer that contributed one qualification check."""

    GENERIC = "generic"
    PROFILE = "profile"


class EcsPreflightFailureKind(str, Enum):
    """Stable failure categories for automation and diagnostics."""

    COMMAND_FAILED = "command_failed"
    EXECUTABLE_MISSING = "executable_missing"
    OS_ERROR = "os_error"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class EcsNodeTarget:
    """One immutable ECS target in the configured static cluster."""

    role: EcsNodeRole
    private_ip: str
    worker_index: int | None = None

    @property
    def name(self) -> str:
        """Return the stable role-oriented node name used in reports."""

        if self.role is EcsNodeRole.HEAD:
            return "head"
        assert self.worker_index is not None
        return f"worker-{self.worker_index}"


@dataclass(frozen=True, slots=True)
class EcsPreflightCheck:
    """One secret-free command to execute on a target through SSH."""

    check_id: str
    target: EcsNodeTarget
    remote_command: str
    timeout_seconds: float
    scope: EcsCheckScope = EcsCheckScope.GENERIC


@dataclass(frozen=True, slots=True)
class EcsCheckResult:
    """Sanitized outcome for one preflight check."""

    check_id: str
    target: EcsNodeTarget
    scope: EcsCheckScope
    passed: bool
    duration_seconds: float
    returncode: int | None = None
    failure_kind: EcsPreflightFailureKind | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class EcsNodePreflightResult:
    """All qualification outcomes for one configured ECS host."""

    target: EcsNodeTarget
    checks: tuple[EcsCheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass(frozen=True, slots=True)
class EcsPreflightReport:
    """Aggregate, secret-safe qualification report for the static cluster."""

    nodes: tuple[EcsNodePreflightResult, ...]

    @property
    def passed(self) -> bool:
        return all(node.passed for node in self.nodes)

    @property
    def check_count(self) -> int:
        return sum(len(node.checks) for node in self.nodes)

    @property
    def failures(self) -> tuple[EcsCheckResult, ...]:
        return tuple(check for node in self.nodes for check in node.checks if not check.passed)


def build_ecs_preflight_plan(config: EcsDeploymentConfig) -> tuple[EcsPreflightCheck, ...]:
    """Build a deterministic, secret-free plan without contacting any ECS host."""

    if not isinstance(config, EcsDeploymentConfig):
        raise TypeError("config must be an EcsDeploymentConfig")
    checks: list[EcsPreflightCheck] = []
    launcher_document = generate_cluster_launcher_config(config, token="000000000000").document
    docker_config = launcher_document["docker"]
    for target in _targets(config):
        local_paths = (
            (
                config.mounts.head_checkpoint_root,
                config.mounts.head_catalog_root,
            )
            if target.role is EcsNodeRole.HEAD
            else (config.mounts.worker_data_root,)
        )
        local_path = local_paths[0]
        if target.role is EcsNodeRole.HEAD and config.mounts.nas_root is None:
            local_paths = (*local_paths, *config.shared_paths.all_paths)
        declared_gpus = (
            config.ray.head_gpus if target.role is EcsNodeRole.HEAD else config.ray.worker_gpus
        )
        checks.extend(
            (
                _check("ssh.non_interactive", target, "true"),
                _check(
                    "host.linux_architecture",
                    target,
                    _host_identity_command(config.software.architecture),
                ),
                _check("docker.daemon", target, "docker info >/dev/null"),
                _check("host.rsync", target, "command -v rsync >/dev/null"),
                *(
                    ()
                    if config.mounts.nas_root is None
                    else (
                        _check(
                            "filesystem.nas_access",
                            target,
                            _directory_access_command(config.mounts.nas_root),
                        ),
                    )
                ),
                _check(
                    "filesystem.local_access",
                    target,
                    _directory_access_command(local_path),
                ),
                *(
                    ()
                    if config.mounts.nas_root is None
                    else (
                        _check(
                            "filesystem.local_not_nas",
                            target,
                            _different_device_command(config.mounts.nas_root, local_path),
                        ),
                    )
                ),
                _check(
                    "filesystem.local_filesystem",
                    target,
                    _local_filesystem_command(local_path),
                ),
                _check(
                    "secret.file_permissions",
                    target,
                    _secret_permissions_command(config.mounts.credentials_host_path),
                ),
                _check(
                    "secret.writable_mount_isolation",
                    target,
                    _mount_secret_isolation_command(config, target.role),
                ),
            )
        )
        if target.role is EcsNodeRole.HEAD:
            catalog_path = config.mounts.head_catalog_root
            checks.extend(
                (
                    _check(
                        "filesystem.catalog_access",
                        target,
                        _directory_access_command(catalog_path),
                    ),
                    *(
                        ()
                        if config.mounts.nas_root is None
                        else (
                            _check(
                                "filesystem.catalog_not_nas",
                                target,
                                _different_device_command(config.mounts.nas_root, catalog_path),
                            ),
                        )
                    ),
                    _check(
                        "filesystem.catalog_filesystem",
                        target,
                        _local_filesystem_command(catalog_path),
                    ),
                )
            )
        if config.mounts.model_api_key_host_path is not None:
            checks.append(
                _check(
                    "secret.model_api_key_permissions",
                    target,
                    _secret_permissions_command(config.mounts.model_api_key_host_path),
                )
            )
        if config.image.pull_before_run:
            checks.append(
                _check(
                    "image.pull",
                    target,
                    f"docker pull --quiet {_quote(config.image.reference)} >/dev/null",
                    timeout_seconds=600.0,
                )
            )
        checks.extend(
            (
                _check(
                    "image.digest",
                    target,
                    _image_identity_command(config.image),
                ),
                _check(
                    "image.software_identity",
                    target,
                    _software_identity_command(config),
                    timeout_seconds=120.0,
                ),
                _check(
                    "image.rsync",
                    target,
                    _container_executable_command(config.image.reference, "rsync"),
                    timeout_seconds=120.0,
                ),
                _check(
                    "image.runtime_home",
                    target,
                    _container_runtime_home_command(config.image.reference),
                    timeout_seconds=120.0,
                ),
                _check(
                    "container.mount_access",
                    target,
                    _container_mount_command(config, local_paths, role=target.role),
                    timeout_seconds=120.0,
                ),
                _check(
                    "container.launcher_bootstrap",
                    target,
                    _container_launcher_bootstrap_command(
                        config.image.reference,
                        _launcher_run_options(docker_config, target.role),
                    ),
                    timeout_seconds=120.0,
                ),
            )
        )
        if target.role is EcsNodeRole.HEAD:
            checks.append(
                _check(
                    "image.ssh_client",
                    target,
                    _container_executable_command(config.image.reference, "ssh"),
                    timeout_seconds=120.0,
                )
            )
        if declared_gpus:
            checks.extend(
                (
                    _check(
                        "gpu.host_driver",
                        target,
                        _gpu_count_command(declared_gpus),
                    ),
                    _check(
                        "gpu.container_runtime",
                        target,
                        _container_gpu_count_command(config.image.reference, declared_gpus),
                        timeout_seconds=120.0,
                    ),
                )
            )
        if config.profile_policy is not None:
            checks.extend(config.profile_policy.checks(config, target))
    return tuple(checks)


def execute_ecs_preflight(
    config: EcsDeploymentConfig,
    *,
    runner: CommandRunner | None = None,
    connect_timeout_seconds: int = 10,
) -> EcsPreflightReport:
    """Execute every planned check and aggregate failures across all nodes."""

    if not isinstance(connect_timeout_seconds, int) or isinstance(connect_timeout_seconds, bool):
        raise TypeError("connect_timeout_seconds must be an integer")
    if connect_timeout_seconds <= 0:
        raise ValueError("connect_timeout_seconds must be positive")
    selected_runner = _default_runner if runner is None else runner
    grouped: dict[EcsNodeTarget, list[EcsCheckResult]] = {target: [] for target in _targets(config)}
    for check in build_ecs_preflight_plan(config):
        command = _ssh_command(config, check, connect_timeout_seconds=connect_timeout_seconds)
        started = time.monotonic()
        try:
            completed = selected_runner(command, check.timeout_seconds)
        except FileNotFoundError:
            result = _failed_result(
                check,
                started=started,
                kind=EcsPreflightFailureKind.EXECUTABLE_MISSING,
                detail="local ssh executable is unavailable",
            )
        except subprocess.TimeoutExpired as error:
            output = _combined_output(error.stdout, error.stderr)
            result = _failed_result(
                check,
                started=started,
                kind=EcsPreflightFailureKind.TIMEOUT,
                detail=_with_output(
                    f"check exceeded {check.timeout_seconds:g} seconds",
                    output,
                ),
            )
        except OSError as error:
            result = _failed_result(
                check,
                started=started,
                kind=EcsPreflightFailureKind.OS_ERROR,
                detail=f"could not execute local ssh client: {type(error).__name__}",
            )
        else:
            if completed.returncode == 0:
                result = EcsCheckResult(
                    check_id=check.check_id,
                    target=check.target,
                    scope=check.scope,
                    passed=True,
                    duration_seconds=time.monotonic() - started,
                    returncode=0,
                )
            else:
                output = _combined_output(completed.stdout, completed.stderr)
                result = _failed_result(
                    check,
                    started=started,
                    kind=EcsPreflightFailureKind.COMMAND_FAILED,
                    returncode=completed.returncode,
                    detail=_with_output(
                        f"remote check exited with status {completed.returncode}",
                        output,
                    ),
                )
        grouped[check.target].append(result)
    return EcsPreflightReport(
        nodes=tuple(
            EcsNodePreflightResult(target=target, checks=tuple(grouped[target]))
            for target in _targets(config)
        )
    )


def require_ecs_preflight(
    config: EcsDeploymentConfig,
    *,
    runner: CommandRunner | None = None,
    connect_timeout_seconds: int = 10,
) -> EcsPreflightReport:
    """Run qualification and raise a structured error before ``ray up`` on failure."""

    report = execute_ecs_preflight(
        config,
        runner=runner,
        connect_timeout_seconds=connect_timeout_seconds,
    )
    if not report.passed:
        raise EcsPreflightError(report)
    return report


def _targets(config: EcsDeploymentConfig) -> tuple[EcsNodeTarget, ...]:
    return (
        EcsNodeTarget(EcsNodeRole.HEAD, config.nodes.head_ip),
        *(
            EcsNodeTarget(EcsNodeRole.WORKER, address, worker_index=index)
            for index, address in enumerate(config.nodes.worker_ips, start=1)
        ),
    )


def _check(
    check_id: str,
    target: EcsNodeTarget,
    remote_command: str,
    *,
    timeout_seconds: float = 30.0,
    scope: EcsCheckScope = EcsCheckScope.GENERIC,
) -> EcsPreflightCheck:
    return EcsPreflightCheck(
        check_id=check_id,
        target=target,
        remote_command=remote_command,
        timeout_seconds=timeout_seconds,
        scope=scope,
    )


def _host_identity_command(architecture: str) -> str:
    return (
        'test "$(uname -s)" = Linux && test -r /etc/os-release && '
        f'test "$(uname -m)" = {_quote(architecture)}'
    )


def _local_filesystem_command(path: str) -> str:
    quoted = _quote(path)
    return (
        f"fstype=$(findmnt -T {quoted} -n -o FSTYPE) && "
        'case "$fstype" in '
        f"{_REMOTE_FILESYSTEM_PATTERN}) exit 1 ;; "
        '*) test -n "$fstype" ;; esac'
    )


def _directory_access_command(path: str) -> str:
    quoted = _quote(path)
    return f"test -d {quoted} && test -r {quoted} && test -w {quoted}"


def _different_device_command(first: str, second: str) -> str:
    quoted_second = _quote(second)
    return (
        f'test "$(stat -c %d {_quote(first)})" != "$(stat -c %d {quoted_second})" && '
        f"fstype=$(stat -f -c %T {quoted_second}) && "
        f'case "$fstype" in {_REMOTE_FILESYSTEM_PATTERN}) exit 1 ;; '
        '*) test -n "$fstype" ;; esac'
    )


def _secret_permissions_command(path: str) -> str:
    quoted = _quote(path)
    return (
        f"test -f {quoted} && test ! -L {quoted} && test -r {quoted} && "
        f'test -z "$(find {quoted} -maxdepth 0 -perm /077 -print)"'
    )


def _image_identity_command(image: EcsImageConfig) -> str:
    quoted = _quote(image.reference)
    if image.is_local_image_id:
        docker_format = _quote("{{.Id}}")
        return (
            f"docker image inspect --format {docker_format} {quoted} | "
            f"grep -Fx -- {quoted} >/dev/null"
        )
    docker_format = _quote("{{range .RepoDigests}}{{println .}}{{end}}")
    return (
        f"docker image inspect --format {docker_format} {quoted} | grep -Fx -- {quoted} >/dev/null"
    )


def _software_identity_command(config: EcsDeploymentConfig) -> str:
    expected = (
        config.software.python_version,
        config.software.ray_version,
        config.software.recipe_version,
    )
    script = (
        "import importlib.metadata as m,sys; "
        "actual=(f'{sys.version_info.major}.{sys.version_info.minor}',"
        "m.version('ray'),m.version('roboflywheel-recipe')); "
        f"expected={expected!r}; "
        "raise SystemExit(0 if actual == expected else "
        "f'container software mismatch: expected={expected!r}, actual={actual!r}')"
    )
    return (
        "docker run --rm --pull=never --network=none --entrypoint python "
        f"{_quote(config.image.reference)} -c {_quote(script)}"
    )


def _container_executable_command(reference: str, executable: str) -> str:
    return shlex.join(
        (
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--entrypoint",
            "/bin/sh",
            reference,
            "-ceu",
            f"command -v {_quote(executable)} >/dev/null",
        )
    )


def _container_runtime_home_command(reference: str) -> str:
    return shlex.join(
        (
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--entrypoint",
            "/bin/sh",
            reference,
            "-ceu",
            'test -n "${HOME:-}" && test -d "$HOME" && test -w "$HOME"',
        )
    )


def _mount_secret_isolation_command(config: EcsDeploymentConfig, role: EcsNodeRole) -> str:
    mounts = build_bind_mounts(config, "head" if role is EcsNodeRole.HEAD else "worker")
    secrets = (config.mounts.credentials_host_path, config.mounts.model_api_key_host_path)
    checks = []
    for bind in mounts:
        if bind.readonly:
            continue
        for secret in secrets:
            if secret is not None:
                checks.append(
                    f"secret=$(readlink -f -- {_quote(secret)}) && "
                    f"root=$(readlink -f -- {_quote(bind.source)}) && "
                    'test -n "$secret" && test -n "$root" && test "$root" != / && '
                    'case "$secret" in "$root"|"$root"/*) exit 1 ;; esac'
                )
    return " && ".join(checks) or "true"


def _container_mount_command(
    config: EcsDeploymentConfig,
    local_paths: tuple[str, ...],
    *,
    role: EcsNodeRole,
) -> str:
    mounts = config.mounts
    mount_arguments = [
        arg
        for bind in build_bind_mounts(config, "head" if role is EcsNodeRole.HEAD else "worker")
        for arg in ("--mount", bind.specification)
    ]
    path_checks = (
        []
        if mounts.nas_root is None
        else [
            f"test -d {_quote(mounts.nas_root)}",
            f"test -r {_quote(mounts.nas_root)}",
            f"test -w {_quote(mounts.nas_root)}",
        ]
    )
    for local_path in local_paths:
        path_checks.extend(
            (
                f"test -d {_quote(local_path)}",
                f"test -r {_quote(local_path)}",
                f"test -w {_quote(local_path)}",
            )
        )
    path_checks.extend(
        (
            f"test -f {_quote(mounts.credentials_container_path)}",
            f"test -r {_quote(mounts.credentials_container_path)}",
        )
    )
    if mounts.model_api_key_container_path is not None:
        path_checks.extend(
            (
                f"test -f {_quote(mounts.model_api_key_container_path)}",
                f"test -r {_quote(mounts.model_api_key_container_path)}",
            )
        )
    script = " && ".join(path_checks)
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--entrypoint",
        "/bin/sh",
        *tuple(mount_arguments),
        config.image.reference,
        "-ceu",
        script,
    ]
    return shlex.join(command)


def _launcher_run_options(docker_config: object, role: EcsNodeRole) -> tuple[str, ...]:
    if not isinstance(docker_config, dict):
        raise TypeError("generated launcher docker config must be a mapping")
    common = docker_config.get("run_options")
    role_specific = docker_config.get(f"{role.value}_run_options")
    if not isinstance(common, list) or not all(isinstance(item, str) for item in common):
        raise TypeError("generated launcher run_options must contain strings")
    if not isinstance(role_specific, list) or not all(
        isinstance(item, str) for item in role_specific
    ):
        raise TypeError("generated launcher role run options must contain strings")
    return tuple((*common, *role_specific))


def _container_launcher_bootstrap_command(reference: str, run_options: tuple[str, ...]) -> str:
    options = " ".join(shlex.quote(option) for option in run_options)
    image = shlex.quote(reference)
    script = f"""
name=roboflywheel-preflight-$$
source=$(mktemp)
cleanup() {{
  docker rm -f "$name" >/dev/null 2>&1 || true
  rm -f "$source"
}}
trap cleanup EXIT HUP INT TERM
printf 'roboflywheel-preflight\\n' >"$source"
docker run --name "$name" -d -it {options} --net=host {image} bash >/dev/null
if ! docker inspect --format '{{{{.State.Running}}}}' "$name" | grep -qx true; then
  docker logs "$name" >&2 || true
  exit 1
fi
home=$(docker exec "$name" printenv HOME)
case "$home" in
  /*) ;;
  *) printf 'invalid container HOME: %s\\n' "$home" >&2; exit 1 ;;
esac
rsync -e 'docker exec -i' -az "$source" "$name:$home/ray_bootstrap_preflight"
docker exec "$name" test -r "$home/ray_bootstrap_preflight"
""".strip()
    return shlex.join(("sh", "-ceu", script))


def _gpu_count_command(expected_count: int) -> str:
    return (
        "count=$(nvidia-smi --query-gpu=name --format=csv,noheader "
        "| sed '/^[[:space:]]*$/d' | wc -l); "
        f'test "$count" -ge {expected_count}'
    )


def _container_gpu_count_command(reference: str, expected_count: int) -> str:
    command = shlex.join(
        (
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--gpus",
            "all",
            "--entrypoint",
            "nvidia-smi",
            reference,
            "--query-gpu=name",
            "--format=csv,noheader",
        )
    )
    return (
        f"count=$({command} | sed '/^[[:space:]]*$/d' | wc -l); "
        f'test "$count" -ge {expected_count}'
    )


def _ssh_command(
    config: EcsDeploymentConfig,
    check: EcsPreflightCheck,
    *,
    connect_timeout_seconds: int,
) -> tuple[str, ...]:
    return (
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        f"ConnectTimeout={connect_timeout_seconds}",
        "-o",
        "StrictHostKeyChecking=yes",
        "-i",
        config.ssh.private_key_path,
        f"{config.ssh.user}@{check.target.private_ip}",
        check.remote_command,
    )


def _default_runner(
    command: tuple[str, ...], timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_seconds,
    )


def _failed_result(
    check: EcsPreflightCheck,
    *,
    started: float,
    kind: EcsPreflightFailureKind,
    detail: str,
    returncode: int | None = None,
) -> EcsCheckResult:
    return EcsCheckResult(
        check_id=check.check_id,
        target=check.target,
        scope=check.scope,
        passed=False,
        duration_seconds=time.monotonic() - started,
        returncode=returncode,
        failure_kind=kind,
        detail=_sanitize_output(detail),
    )


def _combined_output(stdout: object, stderr: object) -> str:
    values = []
    for value in (stderr, stdout):
        if isinstance(value, bytes):
            values.append(value.decode("utf-8", errors="replace"))
        elif isinstance(value, str):
            values.append(value)
    return "\n".join(item for item in values if item.strip())


def _with_output(message: str, output: str) -> str:
    sanitized = _sanitize_output(output)
    return message if not sanitized else f"{message}: {sanitized}"


def _quote(value: str) -> str:
    return shlex.quote(value)
