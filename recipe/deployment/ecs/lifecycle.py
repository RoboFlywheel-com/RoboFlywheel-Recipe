"""Per-job Ray Cluster Launcher lifecycle for static ECS deployments."""

from __future__ import annotations

import math
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import FrameType
from typing import Any, Protocol, TextIO, TypeAlias

import yaml  # type: ignore[import-untyped]

from recipe.deployment.ecs._redaction import contains_secret_argument as _contains_secret_argument
from recipe.deployment.ecs._redaction import sanitize_output as _sanitize_output
from recipe.deployment.ecs.cluster_launcher import (
    ClusterIdentity,
    GeneratedClusterLauncherConfig,
    generate_cluster_launcher_config,
)
from recipe.deployment.ecs.config import EcsDeploymentConfig
from recipe.deployment.ecs.errors import (
    EcsLifecycleError,
    EcsLifecycleSignalError,
    EcsPreflightError,
)
from recipe.deployment.ecs.preflight import CommandRunner as PreflightCommandRunner
from recipe.deployment.ecs.preflight import EcsPreflightReport, require_ecs_preflight

LifecycleCommandRunner: TypeAlias = Callable[
    [tuple[str, ...], float | None], subprocess.CompletedProcess[str]
]
EcsLifecycleProgressCallback: TypeAlias = Callable[
    [ClusterIdentity, "EcsLifecyclePhase", "EcsLifecyclePhaseResult | None"], None
]


class EcsLifecyclePhase(str, Enum):
    """Stable phases in one per-job ECS cluster lifecycle."""

    PREFLIGHT = "preflight"
    WRITE_CONFIG = "write_config"
    UP = "up"
    VERIFY = "verify"
    EXEC = "exec"
    DOWN = "down"


class EcsLifecycleFailureKind(str, Enum):
    """Stable failure categories for lifecycle diagnostics."""

    COMMAND_FAILED = "command_failed"
    EXECUTABLE_MISSING = "executable_missing"
    OS_ERROR = "os_error"
    STEP_FAILED = "step_failed"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class EcsLifecycleTimeouts:
    """Timeouts for local Ray CLI processes; ``exec=None`` permits long jobs."""

    up_seconds: float = 900.0
    verify_seconds: float = 120.0
    exec_seconds: float | None = None
    down_seconds: float = 300.0

    def __post_init__(self) -> None:
        for field_name in ("up_seconds", "verify_seconds", "down_seconds"):
            _require_positive_timeout(getattr(self, field_name), field_name)
        if self.exec_seconds is not None:
            _require_positive_timeout(self.exec_seconds, "exec_seconds")


@dataclass(frozen=True, slots=True)
class EcsLifecyclePhaseResult:
    """Secret-safe outcome for one lifecycle phase."""

    phase: EcsLifecyclePhase
    returncode: int | None
    duration_seconds: float
    failure_kind: EcsLifecycleFailureKind | None = None
    detail: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0 and self.failure_kind is None


@dataclass(frozen=True, slots=True)
class EcsJobResult:
    """Complete lifecycle outcome, including independent app and cleanup statuses."""

    identity: ClusterIdentity
    phase_results: tuple[EcsLifecyclePhaseResult, ...]
    application_returncode: int | None
    cleanup_returncode: int | None
    preflight_report: EcsPreflightReport | None = None
    interrupted_signal: int | None = None
    retained_cluster_config_path: Path | None = None

    @property
    def cleanup_succeeded(self) -> bool:
        return self.cleanup_returncode == 0

    @property
    def succeeded(self) -> bool:
        return (
            self.interrupted_signal is None
            and self.application_returncode == 0
            and self.cleanup_succeeded
            and all(result.succeeded for result in self.phase_results)
        )


@dataclass(frozen=True, slots=True)
class EcsClusterVerificationContext:
    """Inputs exposed to the cluster verifier without transferring lifecycle ownership."""

    deployment: EcsDeploymentConfig
    launcher: GeneratedClusterLauncherConfig
    cluster_config_path: Path
    command_runner: LifecycleCommandRunner
    timeout_seconds: float

    def run_in_head(self, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        """Run one strictly quoted verification command in the Head container."""

        normalized = _normalize_command(command, field="verification command")
        return self.command_runner(
            _ray_exec_command(self.cluster_config_path, normalized),
            self.timeout_seconds,
        )


class EcsClusterVerifier(Protocol):
    """Injected cluster verification step run after ``ray up`` and before the job."""

    def __call__(
        self, context: EcsClusterVerificationContext
    ) -> subprocess.CompletedProcess[str] | None: ...


def run_ecs_job(
    config: EcsDeploymentConfig,
    application_command: Sequence[str],
    *,
    verifier: EcsClusterVerifier,
    preflight_runner: PreflightCommandRunner | None = None,
    command_runner: LifecycleCommandRunner | None = None,
    token: str | None = None,
    timeouts: EcsLifecycleTimeouts | None = None,
    launcher_directory: Path | None = None,
    install_signal_handlers: bool = True,
    progress_callback: EcsLifecycleProgressCallback | None = None,
) -> EcsJobResult:
    """Run one isolated ``up -> verify -> exec -> down`` lifecycle.

    Application failures are returned through ``application_returncode``. Deployment,
    verification, cleanup, and signal failures raise a structured lifecycle error whose
    ``result`` preserves both the application and cleanup statuses.
    """

    if not isinstance(config, EcsDeploymentConfig):
        raise TypeError("config must be an EcsDeploymentConfig")
    if not callable(verifier):
        raise TypeError("verifier must be callable")
    if preflight_runner is not None and not callable(preflight_runner):
        raise TypeError("preflight_runner must be callable or None")
    if command_runner is not None and not callable(command_runner):
        raise TypeError("command_runner must be callable or None")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")
    if launcher_directory is not None and not isinstance(launcher_directory, Path):
        raise TypeError("launcher_directory must be a Path or None")
    if not isinstance(install_signal_handlers, bool):
        raise TypeError("install_signal_handlers must be a boolean")
    normalized_application = _normalize_command(application_command, field="application_command")
    _reject_secret_arguments(normalized_application)
    selected_runner = _default_runner if command_runner is None else command_runner
    selected_timeouts = EcsLifecycleTimeouts() if timeouts is None else timeouts
    if not isinstance(selected_timeouts, EcsLifecycleTimeouts):
        raise TypeError("timeouts must be an EcsLifecycleTimeouts")

    launcher = generate_cluster_launcher_config(config, token=token)
    phase_results: list[EcsLifecyclePhaseResult] = []
    preflight_report: EcsPreflightReport | None = None
    application_returncode: int | None = None
    cleanup_returncode: int | None = None
    interrupted_signal: int | None = None
    config_path: Path | None = None
    scratch_directory: Path | None = None
    up_attempted = False
    failure_phase: EcsLifecyclePhase | None = None
    active_phase = EcsLifecyclePhase.PREFLIGHT
    active_phase_started = time.monotonic()

    def phase_started(phase: EcsLifecyclePhase) -> None:
        _emit_lifecycle_progress(phase, result=None)
        _notify_lifecycle_progress(progress_callback, launcher.identity, phase, None)

    def phase_completed(result: EcsLifecyclePhaseResult) -> None:
        phase_results.append(result)
        _emit_lifecycle_progress(result.phase, result=result)
        _notify_lifecycle_progress(progress_callback, launcher.identity, result.phase, result)

    phase_started(EcsLifecyclePhase.PREFLIGHT)
    started = time.monotonic()
    try:
        preflight_report = require_ecs_preflight(config, runner=preflight_runner)
    except EcsPreflightError as error:
        preflight_report = error.report
        phase_completed(
            _failed_step_result(
                EcsLifecyclePhase.PREFLIGHT,
                started=started,
                detail=str(error),
            )
        )
        result = _job_result(
            launcher.identity,
            phase_results,
            application_returncode,
            cleanup_returncode,
            preflight_report,
            interrupted_signal,
        )
        raise EcsLifecycleError(EcsLifecyclePhase.PREFLIGHT, result) from error
    except KeyboardInterrupt as error:
        phase_completed(
            _failed_step_result(
                EcsLifecyclePhase.PREFLIGHT,
                started=started,
                detail="preflight interrupted by SIGINT",
            )
        )
        result = _job_result(
            launcher.identity,
            phase_results,
            application_returncode,
            cleanup_returncode,
            preflight_report,
            signal.SIGINT,
        )
        raise EcsLifecycleSignalError(signal.SIGINT, result) from error
    except Exception as error:
        phase_completed(
            _failed_step_result(
                EcsLifecyclePhase.PREFLIGHT,
                started=started,
                detail=f"preflight raised {type(error).__name__}",
            )
        )
        result = _job_result(
            launcher.identity,
            phase_results,
            application_returncode,
            cleanup_returncode,
            preflight_report,
            interrupted_signal,
        )
        raise EcsLifecycleError(EcsLifecyclePhase.PREFLIGHT, result) from error
    else:
        phase_completed(_successful_step_result(EcsLifecyclePhase.PREFLIGHT, started))

    phase_started(EcsLifecyclePhase.WRITE_CONFIG)
    started = time.monotonic()
    try:
        config_path, scratch_directory = _write_launcher_config(
            launcher,
            launcher_directory=launcher_directory,
        )
    except OSError as error:
        phase_completed(
            _failed_step_result(
                EcsLifecyclePhase.WRITE_CONFIG,
                started=started,
                detail=f"could not write launcher config: {type(error).__name__}",
                kind=EcsLifecycleFailureKind.OS_ERROR,
            )
        )
        result = _job_result(
            launcher.identity,
            phase_results,
            application_returncode,
            cleanup_returncode,
            preflight_report,
            interrupted_signal,
        )
        raise EcsLifecycleError(EcsLifecyclePhase.WRITE_CONFIG, result) from error
    else:
        phase_completed(_successful_step_result(EcsLifecyclePhase.WRITE_CONFIG, started))

    try:
        with _SignalHandlers(enabled=install_signal_handlers) as signal_handlers:

            def perform_cleanup() -> None:
                nonlocal cleanup_returncode
                signal_handlers.begin_cleanup()
                phase_started(EcsLifecyclePhase.DOWN)
                down_result = cleanup_ecs_cluster(
                    config_path,
                    launcher.identity,
                    runner=selected_runner,
                    timeout_seconds=selected_timeouts.down_seconds,
                )
                phase_completed(down_result)
                cleanup_returncode = down_result.returncode

            try:
                try:
                    up_attempted = True
                    active_phase = EcsLifecyclePhase.UP
                    active_phase_started = time.monotonic()
                    phase_started(EcsLifecyclePhase.UP)
                    up_result = _execute_command_phase(
                        EcsLifecyclePhase.UP,
                        _ray_up_command(config_path),
                        selected_runner,
                        selected_timeouts.up_seconds,
                    )
                    phase_completed(up_result)
                    if not up_result.succeeded:
                        failure_phase = EcsLifecyclePhase.UP
                    else:
                        active_phase = EcsLifecyclePhase.VERIFY
                        active_phase_started = time.monotonic()
                        phase_started(EcsLifecyclePhase.VERIFY)
                        verify_result = _execute_verifier(
                            EcsClusterVerificationContext(
                                deployment=config,
                                launcher=launcher,
                                cluster_config_path=config_path,
                                command_runner=selected_runner,
                                timeout_seconds=selected_timeouts.verify_seconds,
                            ),
                            verifier,
                        )
                        phase_completed(verify_result)
                        if not verify_result.succeeded:
                            failure_phase = EcsLifecyclePhase.VERIFY
                        else:
                            active_phase = EcsLifecyclePhase.EXEC
                            active_phase_started = time.monotonic()
                            phase_started(EcsLifecyclePhase.EXEC)
                            exec_result = _execute_command_phase(
                                EcsLifecyclePhase.EXEC,
                                _ray_exec_command(config_path, normalized_application),
                                selected_runner,
                                selected_timeouts.exec_seconds,
                            )
                            phase_completed(exec_result)
                            application_returncode = exec_result.returncode
                            if exec_result.returncode is None:
                                failure_phase = EcsLifecyclePhase.EXEC
                except _ReceivedSignal as error:
                    interrupted_signal = error.signum
                    phase_completed(
                        _failed_step_result(
                            active_phase,
                            started=active_phase_started,
                            detail=f"phase interrupted by signal {error.signum}",
                        )
                    )
                except KeyboardInterrupt:
                    interrupted_signal = signal.SIGINT
                    phase_completed(
                        _failed_step_result(
                            active_phase,
                            started=active_phase_started,
                            detail="phase interrupted by SIGINT",
                        )
                    )
                finally:
                    if up_attempted:
                        perform_cleanup()
            except _ReceivedSignal as error:
                interrupted_signal = error.signum
                phase_completed(
                    _failed_step_result(
                        active_phase,
                        started=active_phase_started,
                        detail=f"phase interrupted by signal {error.signum}",
                    )
                )
                if up_attempted and cleanup_returncode is None:
                    perform_cleanup()
            if interrupted_signal is None:
                interrupted_signal = signal_handlers.received_signal
    finally:
        retain_config = up_attempted and cleanup_returncode != 0
        if not retain_config:
            _remove_launcher_config(config_path, scratch_directory=scratch_directory)

    retained_path = config_path if retain_config else None
    result = _job_result(
        launcher.identity,
        phase_results,
        application_returncode,
        cleanup_returncode,
        preflight_report,
        interrupted_signal,
        retained_path,
    )
    if interrupted_signal is not None:
        raise EcsLifecycleSignalError(interrupted_signal, result)
    if failure_phase is not None:
        raise EcsLifecycleError(failure_phase, result)
    if cleanup_returncode != 0:
        raise EcsLifecycleError(EcsLifecyclePhase.DOWN, result)
    return result


def cleanup_ecs_cluster(
    cluster_config_path: Path,
    identity: ClusterIdentity,
    *,
    runner: LifecycleCommandRunner | None = None,
    timeout_seconds: float = 300.0,
) -> EcsLifecyclePhaseResult:
    """Best-effort idempotent cleanup restricted to one exact persisted identity."""

    if not isinstance(cluster_config_path, Path):
        raise TypeError("cluster_config_path must be a Path")
    if not isinstance(identity, ClusterIdentity):
        raise TypeError("identity must be a ClusterIdentity")
    _require_positive_timeout(timeout_seconds, "timeout_seconds")
    selected_runner = _default_runner if runner is None else runner
    started = time.monotonic()
    try:
        _require_exact_launcher_identity(cluster_config_path, identity)
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as error:
        return _failed_step_result(
            EcsLifecyclePhase.DOWN,
            started=started,
            detail=f"refused cleanup because exact launcher identity could not be verified: "
            f"{type(error).__name__}",
            kind=EcsLifecycleFailureKind.STEP_FAILED,
        )
    return _execute_command_phase(
        EcsLifecyclePhase.DOWN,
        _ray_down_command(cluster_config_path),
        selected_runner,
        timeout_seconds,
    )


def _execute_verifier(
    context: EcsClusterVerificationContext,
    verifier: EcsClusterVerifier,
) -> EcsLifecyclePhaseResult:
    started = time.monotonic()
    try:
        completed = verifier(context)
    except FileNotFoundError:
        return _failed_step_result(
            EcsLifecyclePhase.VERIFY,
            started=started,
            detail="verification executable is unavailable",
            kind=EcsLifecycleFailureKind.EXECUTABLE_MISSING,
        )
    except subprocess.TimeoutExpired as error:
        return _failed_step_result(
            EcsLifecyclePhase.VERIFY,
            started=started,
            detail=_with_output(
                f"verification exceeded {context.timeout_seconds:g} seconds",
                _combined_output(error.stdout, error.stderr),
            ),
            kind=EcsLifecycleFailureKind.TIMEOUT,
        )
    except OSError as error:
        return _failed_step_result(
            EcsLifecyclePhase.VERIFY,
            started=started,
            detail=f"could not execute verification: {type(error).__name__}",
            kind=EcsLifecycleFailureKind.OS_ERROR,
        )
    except Exception as error:
        return _failed_step_result(
            EcsLifecyclePhase.VERIFY,
            started=started,
            detail=f"verification step raised {type(error).__name__}",
            kind=EcsLifecycleFailureKind.STEP_FAILED,
        )
    if completed is None:
        return _successful_step_result(EcsLifecyclePhase.VERIFY, started)
    return _completed_process_result(EcsLifecyclePhase.VERIFY, completed, started=started)


def _execute_command_phase(
    phase: EcsLifecyclePhase,
    command: tuple[str, ...],
    runner: LifecycleCommandRunner,
    timeout_seconds: float | None,
) -> EcsLifecyclePhaseResult:
    started = time.monotonic()
    try:
        completed = runner(command, timeout_seconds)
        return _completed_process_result(phase, completed, started=started)
    except FileNotFoundError:
        return _failed_step_result(
            phase,
            started=started,
            detail="local ray executable is unavailable",
            kind=EcsLifecycleFailureKind.EXECUTABLE_MISSING,
        )
    except subprocess.TimeoutExpired as error:
        limit = "configured timeout" if timeout_seconds is None else f"{timeout_seconds:g} seconds"
        return _failed_step_result(
            phase,
            started=started,
            detail=_with_output(
                f"phase exceeded {limit}",
                _combined_output(error.stdout, error.stderr),
            ),
            kind=EcsLifecycleFailureKind.TIMEOUT,
        )
    except OSError as error:
        return _failed_step_result(
            phase,
            started=started,
            detail=f"could not execute local ray CLI: {type(error).__name__}",
            kind=EcsLifecycleFailureKind.OS_ERROR,
        )
    except Exception as error:
        return _failed_step_result(
            phase,
            started=started,
            detail=f"lifecycle runner raised {type(error).__name__}",
            kind=EcsLifecycleFailureKind.STEP_FAILED,
        )


def _completed_process_result(
    phase: EcsLifecyclePhase,
    completed: subprocess.CompletedProcess[str],
    *,
    started: float,
) -> EcsLifecyclePhaseResult:
    if completed.returncode == 0:
        return EcsLifecyclePhaseResult(
            phase=phase,
            returncode=0,
            duration_seconds=time.monotonic() - started,
        )
    return EcsLifecyclePhaseResult(
        phase=phase,
        returncode=completed.returncode,
        duration_seconds=time.monotonic() - started,
        failure_kind=EcsLifecycleFailureKind.COMMAND_FAILED,
        detail=_with_output(
            f"phase exited with status {completed.returncode}",
            _combined_output(completed.stdout, completed.stderr),
        ),
    )


def _write_launcher_config(
    launcher: GeneratedClusterLauncherConfig,
    *,
    launcher_directory: Path | None,
) -> tuple[Path, Path | None]:
    scratch_directory: Path | None = None
    if launcher_directory is None:
        directory = Path(tempfile.mkdtemp(prefix=f"recipe-ecs-{launcher.identity.cluster_name}-"))
        scratch_directory = directory
    else:
        if not isinstance(launcher_directory, Path):
            raise TypeError("launcher_directory must be a Path or None")
        directory = launcher_directory
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if stat.S_IMODE(directory.stat().st_mode) & 0o077:
            raise OSError("launcher_directory must not be accessible by group or others")
    path = directory / f"{launcher.identity.cluster_name}.yaml"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(launcher.to_yaml())
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, scratch_directory


def _remove_launcher_config(path: Path | None, *, scratch_directory: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)
    if scratch_directory is not None:
        shutil.rmtree(scratch_directory, ignore_errors=True)


def _require_exact_launcher_identity(path: Path, identity: ClusterIdentity) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("launcher config must contain a mapping")
    docker = document.get("docker")
    if not isinstance(docker, dict):
        raise ValueError("launcher config must contain docker settings")
    if document.get("cluster_name") != identity.cluster_name:
        raise ValueError("cluster identity mismatch")
    if docker.get("container_name") != identity.container_name:
        raise ValueError("container identity mismatch")


def _ray_up_command(path: Path) -> tuple[str, ...]:
    return (
        "ray",
        "up",
        "--yes",
        "--no-config-cache",
        "--disable-usage-stats",
        "--verbose",
        "--log-style=record",
        "--log-color=false",
        str(path),
    )


def _ray_exec_command(path: Path, command: tuple[str, ...]) -> tuple[str, ...]:
    return (
        "ray",
        "exec",
        "--run-env=docker",
        "--no-config-cache",
        "--disable-usage-stats",
        "--log-style=record",
        "--log-color=false",
        str(path),
        shlex.join(command),
    )


def _ray_down_command(path: Path) -> tuple[str, ...]:
    return (
        "ray",
        "down",
        "--yes",
        "--log-style=record",
        "--log-color=false",
        str(path),
    )


def _normalize_command(command: Sequence[str], *, field: str) -> tuple[str, ...]:
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
        raise TypeError(f"{field} must be a sequence of strings")
    normalized = tuple(command)
    if not normalized:
        raise ValueError(f"{field} must not be empty")
    for argument in normalized:
        if not isinstance(argument, str):
            raise TypeError(f"{field} must contain only strings")
        if not argument or "\x00" in argument:
            raise ValueError(f"{field} arguments must be non-empty and contain no NUL bytes")
    return normalized


def _reject_secret_arguments(command: tuple[str, ...]) -> None:
    for argument in command:
        if _contains_secret_argument(argument):
            raise ValueError(
                "application_command must not contain secret-bearing arguments; use a mounted "
                "credential file"
            )


def _successful_step_result(phase: EcsLifecyclePhase, started: float) -> EcsLifecyclePhaseResult:
    return EcsLifecyclePhaseResult(
        phase=phase,
        returncode=0,
        duration_seconds=time.monotonic() - started,
    )


def _failed_step_result(
    phase: EcsLifecyclePhase,
    *,
    started: float,
    detail: str,
    kind: EcsLifecycleFailureKind = EcsLifecycleFailureKind.STEP_FAILED,
) -> EcsLifecyclePhaseResult:
    return EcsLifecyclePhaseResult(
        phase=phase,
        returncode=None,
        duration_seconds=time.monotonic() - started,
        failure_kind=kind,
        detail=_sanitize_output(detail),
    )


def _job_result(
    identity: ClusterIdentity,
    phase_results: list[EcsLifecyclePhaseResult],
    application_returncode: int | None,
    cleanup_returncode: int | None,
    preflight_report: EcsPreflightReport | None,
    interrupted_signal: int | None,
    retained_cluster_config_path: Path | None = None,
) -> EcsJobResult:
    return EcsJobResult(
        identity=identity,
        phase_results=tuple(phase_results),
        application_returncode=application_returncode,
        cleanup_returncode=cleanup_returncode,
        preflight_report=preflight_report,
        interrupted_signal=interrupted_signal,
        retained_cluster_config_path=retained_cluster_config_path,
    )


def _default_runner(
    command: tuple[str, ...], timeout_seconds: float | None
) -> subprocess.CompletedProcess[str]:
    resolved_command = _resolve_local_command(command)
    environment = None
    if command[:2] == ("ray", "up"):
        # Ray 2.58 autoscaler v2 counts the local-provider Head toward a shared
        # node type's worker minimum, so a fixed N-worker cluster starts only N-1.
        environment = os.environ.copy()
        environment["RAY_UP_enable_autoscaler_v2"] = "0"
    process = subprocess.Popen(  # noqa: S603
        resolved_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
        env=environment,
    )
    if process.stdout is None or process.stderr is None:  # pragma: no cover - PIPE contract.
        _terminate_process_group(process)
        raise RuntimeError("subprocess output pipes were not created")

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    output_threads = (
        threading.Thread(
            target=_forward_process_stream,
            args=(process.stdout, sys.stdout, stdout_chunks),
            name="ecs-lifecycle-stdout",
            daemon=True,
        ),
        threading.Thread(
            target=_forward_process_stream,
            args=(process.stderr, sys.stderr, stderr_chunks),
            name="ecs-lifecycle-stderr",
            daemon=True,
        ),
    )
    for thread in output_threads:
        thread.start()

    try:
        returncode = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as error:
        _terminate_process_group(process)
        _join_output_threads(output_threads)
        raise subprocess.TimeoutExpired(
            resolved_command,
            error.timeout,
            output="".join(stdout_chunks),
            stderr="".join(stderr_chunks),
        ) from error
    except (_ReceivedSignal, KeyboardInterrupt):
        _terminate_process_group(process)
        _join_output_threads(output_threads)
        raise
    _join_output_threads(output_threads)
    return subprocess.CompletedProcess(
        resolved_command,
        returncode,
        "".join(stdout_chunks),
        "".join(stderr_chunks),
    )


def _forward_process_stream(source: TextIO, target: TextIO, captured: list[str]) -> None:
    try:
        while chunk := source.readline():
            captured.append(chunk)
            live_output = _sanitize_live_output(chunk)
            try:
                target.write(live_output)
                target.flush()
            except (OSError, ValueError):
                # Terminal forwarding is best-effort; captured output still feeds evidence.
                pass
    finally:
        source.close()


def _sanitize_live_output(value: str) -> str:
    suffix = "\n" if value.endswith("\n") else ""
    sanitized = _sanitize_output(value, max_length=8000)
    return sanitized + suffix if sanitized else suffix


def _join_output_threads(threads: tuple[threading.Thread, ...]) -> None:
    for thread in threads:
        thread.join()


def _emit_lifecycle_progress(
    phase: EcsLifecyclePhase, *, result: EcsLifecyclePhaseResult | None
) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if result is None:
        message = f"ecs_lifecycle_progress timestamp={timestamp} phase={phase.value} state=started"
    else:
        returncode = "none" if result.returncode is None else str(result.returncode)
        message = (
            f"ecs_lifecycle_progress timestamp={timestamp} phase={phase.value} state=completed "
            f"returncode={returncode} duration_seconds={result.duration_seconds:.3f}"
        )
    print(message, file=sys.stderr, flush=True)


def _notify_lifecycle_progress(
    callback: EcsLifecycleProgressCallback | None,
    identity: ClusterIdentity,
    phase: EcsLifecyclePhase,
    result: EcsLifecyclePhaseResult | None,
) -> None:
    if callback is None:
        return
    try:
        callback(identity, phase, result)
    except Exception as error:
        print(
            "ecs_lifecycle_progress_warning "
            f"phase={phase.value} callback_error={type(error).__name__}",
            file=sys.stderr,
            flush=True,
        )


def _resolve_local_command(command: tuple[str, ...]) -> tuple[str, ...]:
    if command[0] != "ray":
        return command
    candidate = Path(sys.executable).with_name("ray")
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return (str(candidate), *command[1:])
    found = shutil.which("ray")
    return command if found is None else (found, *command[1:])


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait()


def _combined_output(stdout: object, stderr: object) -> str:
    values: list[str] = []
    for label, value in (("stdout", stdout), ("stderr", stderr)):
        if isinstance(value, bytes):
            decoded = value.decode("utf-8", errors="replace")
        elif isinstance(value, str):
            decoded = value
        else:
            continue
        if decoded.strip():
            values.append(f"{label}: {decoded}")
    return "\n".join(values)


def _with_output(message: str, output: str) -> str:
    sanitized = _sanitize_output(output, max_length=8000)
    return message if not sanitized else f"{message}: {sanitized}"


def _require_positive_timeout(value: object, field: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be finite and positive")


class _ReceivedSignal(BaseException):
    def __init__(self, signum: int) -> None:
        self.signum = signum
        super().__init__(f"received signal {signum}")


class _SignalHandlers:
    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self.received_signal: int | None = None
        self._defer_interrupts = False
        self._previous: dict[int, Callable[[int, FrameType | None], Any] | int | None] = {}

    def __enter__(self) -> _SignalHandlers:
        if self.enabled:
            for signum in (signal.SIGINT, signal.SIGTERM):
                try:
                    self._previous[signum] = signal.getsignal(signum)
                    signal.signal(signum, self._handle)
                except ValueError as error:
                    self._restore()
                    raise RuntimeError(
                        "ECS lifecycle signal handlers must be installed from the main thread"
                    ) from error
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        del exc_type, exc_value, traceback
        self._restore()

    def begin_cleanup(self) -> None:
        """Record later signals without interrupting the exact-identity cleanup command."""

        self._defer_interrupts = True

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        del frame
        self.received_signal = signum
        if not self._defer_interrupts:
            self._defer_interrupts = True
            raise _ReceivedSignal(signum)

    def _restore(self) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()
