from __future__ import annotations

import io
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from tests.ecs_deployment_fakes import generic_ecs_dict, valid_ecs_dict

from recipe.deployment.ecs import (
    ClusterIdentity,
    EcsClusterVerificationContext,
    EcsDeploymentConfig,
    EcsJobResult,
    EcsLifecycleError,
    EcsLifecycleFailureKind,
    EcsLifecyclePhase,
    EcsLifecycleSignalError,
    cleanup_ecs_cluster,
    generate_cluster_launcher_config,
    run_ecs_job,
)

_TOKEN = "0123456789ab"


class LifecycleRunner:
    def __init__(
        self,
        response: Callable[[tuple[str, ...], float | None, int], subprocess.CompletedProcess[str]]
        | None = None,
        *,
        events: list[str] | None = None,
    ) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.paths: list[Path] = []
        self.modes: list[int] = []
        self._response = response
        self._events = events

    def __call__(
        self, command: tuple[str, ...], timeout_seconds: float | None
    ) -> subprocess.CompletedProcess[str]:
        index = len(self.commands)
        self.commands.append(command)
        path = _config_path(command)
        self.paths.append(path)
        self.modes.append(stat.S_IMODE(path.stat().st_mode))
        if self._events is not None:
            if command[1] == "exec" and command[-1].startswith("recipe-verify"):
                self._events.append("verify")
            elif command[1] == "exec":
                self._events.append("exec")
            else:
                self._events.append(command[1])
        if self._response is not None:
            return self._response(command, timeout_seconds, index)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def _passing_preflight(
    command: tuple[str, ...], timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    del timeout_seconds
    return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def _verifier(
    context: EcsClusterVerificationContext,
) -> subprocess.CompletedProcess[str]:
    return context.run_in_head(("recipe-verify", "cluster"))


def _config_path(command: tuple[str, ...]) -> Path:
    if command[1] == "exec":
        return Path(command[-2])
    return Path(command[-1])


def _phases(result: EcsJobResult) -> list[EcsLifecyclePhase]:
    return [item.phase for item in result.phase_results]


@pytest.mark.parametrize("worker_count", [1, 2, 3])
def test_lifecycle_runs_generic_worker_counts_in_strict_order(
    tmp_path: Path, worker_count: int
) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=worker_count))
    events: list[str] = ["preflight"]
    runner = LifecycleRunner(events=events)
    launcher_dir = tmp_path / "launcher"

    result = run_ecs_job(
        config,
        ("recipe-run", "--config", "/mnt/shared/job recipe.yaml"),
        verifier=_verifier,
        preflight_runner=_passing_preflight,
        command_runner=runner,
        token=_TOKEN,
        launcher_directory=launcher_dir,
        install_signal_handlers=False,
    )

    assert events == ["preflight", "up", "verify", "exec", "down"]
    assert _phases(result) == [
        EcsLifecyclePhase.PREFLIGHT,
        EcsLifecyclePhase.WRITE_CONFIG,
        EcsLifecyclePhase.UP,
        EcsLifecyclePhase.VERIFY,
        EcsLifecyclePhase.EXEC,
        EcsLifecyclePhase.DOWN,
    ]
    assert result.succeeded
    assert result.application_returncode == 0
    assert result.cleanup_returncode == 0
    assert all(mode == 0o600 for mode in runner.modes)
    assert len(set(runner.paths)) == 1
    assert not runner.paths[0].exists()
    assert "--verbose" in runner.commands[0]
    assert runner.commands[2][-1] == "recipe-run --config '/mnt/shared/job recipe.yaml'"


def test_gpu_configuration_uses_the_same_generic_lifecycle() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    runner = LifecycleRunner()

    result = run_ecs_job(
        config,
        ("recipe-run", "--config", "/mnt/shared/recipe.yaml"),
        verifier=_verifier,
        preflight_runner=_passing_preflight,
        command_runner=runner,
        token=_TOKEN,
        install_signal_handlers=False,
    )

    assert result.identity.cluster_name == "example-0123456789ab"
    assert [command[1] for command in runner.commands] == ["up", "exec", "exec", "down"]


def test_preflight_failure_never_starts_or_stops_ray() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    lifecycle_runner = LifecycleRunner()

    def failing_preflight(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        return subprocess.CompletedProcess(command, 12, stdout="", stderr="not qualified")

    with pytest.raises(EcsLifecycleError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=failing_preflight,
            command_runner=lifecycle_runner,
            token=_TOKEN,
            install_signal_handlers=False,
        )

    assert captured.value.phase is EcsLifecyclePhase.PREFLIGHT
    assert captured.value.result.preflight_report is not None
    assert not captured.value.result.preflight_report.passed
    assert lifecycle_runner.commands == []


def test_up_failure_attempts_exact_identity_cleanup_without_verify_or_exec() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    verifier_called = False

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds, index
        return subprocess.CompletedProcess(
            command,
            19 if command[1] == "up" else 0,
            stdout="",
            stderr="up failed",
        )

    runner = LifecycleRunner(response)

    def verifier(context: EcsClusterVerificationContext) -> None:
        nonlocal verifier_called
        del context
        verifier_called = True

    with pytest.raises(EcsLifecycleError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=verifier,
            preflight_runner=_passing_preflight,
            command_runner=runner,
            token=_TOKEN,
            install_signal_handlers=False,
        )

    assert captured.value.phase is EcsLifecyclePhase.UP
    assert not verifier_called
    assert [command[1] for command in runner.commands] == ["up", "down"]
    assert len(set(runner.paths)) == 1
    assert captured.value.result.cleanup_returncode == 0


def test_verify_failure_skips_application_and_runs_cleanup() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    runner = LifecycleRunner()

    def failing_verifier(
        context: EcsClusterVerificationContext,
    ) -> subprocess.CompletedProcess[str]:
        command = ("recipe-verify", "cluster")
        del context
        return subprocess.CompletedProcess(command, 23, stdout="", stderr="member mismatch")

    with pytest.raises(EcsLifecycleError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=failing_verifier,
            preflight_runner=_passing_preflight,
            command_runner=runner,
            token=_TOKEN,
            install_signal_handlers=False,
        )

    assert captured.value.phase is EcsLifecyclePhase.VERIFY
    assert [command[1] for command in runner.commands] == ["up", "down"]
    assert captured.value.result.application_returncode is None
    assert captured.value.result.cleanup_returncode == 0


def test_application_failure_is_returned_after_successful_cleanup() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds, index
        is_application = command[1] == "exec" and command[-1].startswith("recipe-run")
        return subprocess.CompletedProcess(
            command,
            37 if is_application else 0,
            stdout="",
            stderr="application failed" if is_application else "",
        )

    runner = LifecycleRunner(response)
    result = run_ecs_job(
        config,
        ("recipe-run", "recipe.yaml"),
        verifier=_verifier,
        preflight_runner=_passing_preflight,
        command_runner=runner,
        token=_TOKEN,
        install_signal_handlers=False,
    )

    assert result.application_returncode == 37
    assert result.cleanup_returncode == 0
    assert not result.succeeded
    assert _phases(result)[-2:] == [EcsLifecyclePhase.EXEC, EcsLifecyclePhase.DOWN]


def test_cleanup_failure_never_overwrites_application_returncode(tmp_path: Path) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds, index
        if command[1] == "down":
            return subprocess.CompletedProcess(command, 41, stdout="", stderr="down failed")
        if command[1] == "exec" and command[-1].startswith("recipe-run"):
            return subprocess.CompletedProcess(command, 37, stdout="", stderr="app failed")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with pytest.raises(EcsLifecycleError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=LifecycleRunner(response),
            token=_TOKEN,
            launcher_directory=tmp_path,
            install_signal_handlers=False,
        )

    assert captured.value.phase is EcsLifecyclePhase.DOWN
    assert captured.value.result.application_returncode == 37
    assert captured.value.result.cleanup_returncode == 41
    retained = captured.value.result.retained_cluster_config_path
    assert retained is not None
    assert retained.exists()
    assert stat.S_IMODE(retained.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("exception", "kind"),
    [
        (FileNotFoundError("ray"), EcsLifecycleFailureKind.EXECUTABLE_MISSING),
        (
            subprocess.TimeoutExpired(("ray", "up"), 1, stderr="token=do-not-leak"),
            EcsLifecycleFailureKind.TIMEOUT,
        ),
        (OSError("cannot spawn"), EcsLifecycleFailureKind.OS_ERROR),
        (RuntimeError("runner bug"), EcsLifecycleFailureKind.STEP_FAILED),
    ],
)
def test_runner_exceptions_are_structured_and_still_attempt_cleanup(
    exception: BaseException, kind: EcsLifecycleFailureKind
) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        if index == 0:
            raise exception
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    runner = LifecycleRunner(response)
    with pytest.raises(EcsLifecycleError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=runner,
            token=_TOKEN,
            install_signal_handlers=False,
        )

    up = next(
        item for item in captured.value.result.phase_results if item.phase is EcsLifecyclePhase.UP
    )
    assert up.failure_kind is kind
    assert "do-not-leak" not in (up.detail or "")
    assert [command[1] for command in runner.commands] == ["up", "down"]


def test_cleanup_runner_exception_is_structured_and_retains_launcher_config(
    tmp_path: Path,
) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds, index
        if command[1] == "down":
            raise RuntimeError("runner bug")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with pytest.raises(EcsLifecycleError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=LifecycleRunner(response),
            token=_TOKEN,
            launcher_directory=tmp_path,
            install_signal_handlers=False,
        )

    assert captured.value.phase is EcsLifecyclePhase.DOWN
    down = captured.value.result.phase_results[-1]
    assert down.phase is EcsLifecyclePhase.DOWN
    assert down.failure_kind is EcsLifecycleFailureKind.STEP_FAILED
    assert down.returncode is None
    assert "RuntimeError" in (down.detail or "")
    retained = captured.value.result.retained_cluster_config_path
    assert retained is not None
    assert retained.exists()
    assert stat.S_IMODE(retained.stat().st_mode) == 0o600


def test_keyboard_interrupt_runs_cleanup_and_reports_standard_exit_code() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds, index
        if command[1] == "exec" and command[-1].startswith("recipe-run"):
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    runner = LifecycleRunner(response)
    with pytest.raises(EcsLifecycleSignalError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=runner,
            token=_TOKEN,
            install_signal_handlers=False,
        )

    assert captured.value.signum == signal.SIGINT
    assert captured.value.exit_code == 130
    assert captured.value.phase is EcsLifecyclePhase.EXEC
    assert captured.value.result.cleanup_returncode == 0
    assert [command[1] for command in runner.commands][-1] == "down"


def test_sigterm_handler_requests_cleanup_and_restores_previous_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    previous: dict[int, Callable[[int, FrameType | None], Any] | int | None] = {
        signal.SIGINT: signal.SIG_IGN,
        signal.SIGTERM: signal.SIG_DFL,
    }
    installed = dict(previous)

    def fake_getsignal(signum: int) -> Callable[[int, FrameType | None], Any] | int | None:
        return previous[signum]

    def fake_signal(
        signum: int, handler: Callable[[int, FrameType | None], Any] | int | None
    ) -> Callable[[int, FrameType | None], Any] | int | None:
        old = installed[signum]
        installed[signum] = handler
        return old

    monkeypatch.setattr(signal, "getsignal", fake_getsignal)
    monkeypatch.setattr(signal, "signal", fake_signal)

    def response(
        command: tuple[str, ...], timeout_seconds: float | None, index: int
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds, index
        if command[1] == "exec" and command[-1].startswith("recipe-run"):
            handler = installed[signal.SIGTERM]
            assert callable(handler)
            handler(signal.SIGTERM, None)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    runner = LifecycleRunner(response)
    with pytest.raises(EcsLifecycleSignalError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=runner,
            token=_TOKEN,
        )

    assert captured.value.signum == signal.SIGTERM
    assert captured.value.exit_code == 143
    assert captured.value.result.cleanup_returncode == 0
    assert installed == previous


def test_exact_identity_cleanup_is_repeatable_and_refuses_mismatch(tmp_path: Path) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    launcher = generate_cluster_launcher_config(config, token=_TOKEN)
    path = tmp_path / "cluster.yaml"
    path.write_text(launcher.to_yaml(), encoding="utf-8")
    os.chmod(path, 0o600)
    runner = LifecycleRunner()

    first = cleanup_ecs_cluster(path, launcher.identity, runner=runner)
    second = cleanup_ecs_cluster(path, launcher.identity, runner=runner)
    mismatch = ClusterIdentity(
        token="abcdefabcdef",
        cluster_name="example-abcdefabcdef",
        container_name="example-abcdefabcdef-ray",
    )
    refused = cleanup_ecs_cluster(path, mismatch, runner=runner)

    assert first.succeeded and second.succeeded
    assert [command[1] for command in runner.commands] == ["down", "down"]
    assert refused.failure_kind is EcsLifecycleFailureKind.STEP_FAILED
    assert "exact launcher identity" in (refused.detail or "")


def test_application_command_allows_access_key_credential_mode_literal() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    runner = LifecycleRunner()

    result = run_ecs_job(
        config,
        ("recipe-run", "--credential-mode", "access-key"),
        verifier=_verifier,
        preflight_runner=_passing_preflight,
        command_runner=runner,
        token=_TOKEN,
        install_signal_handlers=False,
    )

    assert result.succeeded
    assert runner.commands[2][-1].endswith("--credential-mode access-key")


@pytest.mark.parametrize(
    "application_command",
    [
        ("recipe-run", "--access-key", "must-not-appear"),
        ("recipe-run", "--access-key-secret=must-not-appear"),
    ],
)
def test_application_command_rejects_secret_arguments_before_preflight(
    application_command: tuple[str, ...],
) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    preflight_called = False

    def preflight(
        command: tuple[str, ...], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        nonlocal preflight_called
        del timeout_seconds
        preflight_called = True
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with pytest.raises(ValueError, match="secret-bearing"):
        run_ecs_job(
            config,
            application_command,
            verifier=_verifier,
            preflight_runner=preflight,
            command_runner=LifecycleRunner(),
            token=_TOKEN,
            install_signal_handlers=False,
        )

    assert not preflight_called


@pytest.mark.parametrize(
    "argument",
    ["AUTHTOKEN=secret", "api_key=secret", "MYTOKEN:secret"],
)
def test_application_command_rejects_additional_secret_key_shapes(argument: str) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    with pytest.raises(ValueError, match="secret-bearing"):
        run_ecs_job(
            config,
            ("recipe-run", argument),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=LifecycleRunner(),
            token=_TOKEN,
            install_signal_handlers=False,
        )


def test_failure_output_redacts_additional_secret_key_shapes() -> None:
    from recipe.deployment.ecs.lifecycle import _sanitize_output

    sanitized = _sanitize_output(
        "AUTHTOKEN=alpha api_key=bravo prefix MYTOKEN:charlie ordinary-tokenizer=value"
    )

    assert "alpha" not in sanitized
    assert "bravo" not in sanitized
    assert "charlie" not in sanitized
    assert "AUTHTOKEN=<redacted>" in sanitized
    assert "api_key=<redacted>" in sanitized
    assert "MYTOKEN=<redacted>" in sanitized
    assert "ordinary-tokenizer=value" in sanitized


def test_failure_output_keeps_redacted_head_and_diagnostic_tail_when_truncated() -> None:
    from recipe.deployment.ecs.lifecycle import _sanitize_output

    final_error = "Error: docker pull failed because the image manifest is unavailable"
    sanitized = _sanitize_output(
        "ray up token=secret " + ("progress " * 200) + final_error,
        max_length=180,
    )

    assert len(sanitized) <= 180
    assert sanitized.startswith("ray up token=<redacted>")
    assert "...<truncated>..." in sanitized
    assert sanitized.endswith(final_error)
    assert "secret" not in sanitized


def test_failure_output_keeps_remote_error_before_ray_traceback() -> None:
    from recipe.deployment.ecs.lifecycle import _sanitize_output

    remote_error = "docker: Error response from daemon: invalid mount config"
    sanitized = _sanitize_output(
        "cluster setup "
        + ("routine info " * 120)
        + remote_error
        + " New status: update-failed !!! Full traceback: Traceback "
        + ("stack frame " * 120)
        + "Error message: SSH command failed. !!!",
        max_length=500,
    )

    assert len(sanitized) <= 500
    assert sanitized.startswith("cluster setup")
    assert remote_error in sanitized
    assert sanitized.endswith("Error message: SSH command failed. !!!")
    assert sanitized.count("...<truncated>...") == 2


def test_command_failure_evidence_retains_extended_diagnostic_output() -> None:
    from recipe.deployment.ecs.lifecycle import _completed_process_result

    remote_error = "docker: Error response from daemon: invalid mount config"
    completed = subprocess.CompletedProcess(
        ("ray", "up"),
        1,
        stdout="routine output " * 300,
        stderr=(
            "startup "
            + ("remote progress " * 180)
            + remote_error
            + " Full traceback: "
            + ("stack frame " * 250)
            + "Error message: SSH command failed. !!!"
        ),
    )

    result = _completed_process_result(
        EcsLifecyclePhase.UP,
        completed,
        started=time.monotonic(),
    )

    assert result.detail is not None
    assert 1000 < len(result.detail) <= len("phase exited with status 1: ") + 8000
    assert remote_error in result.detail
    assert result.detail.endswith("Error message: SSH command failed. !!!")


def test_signal_during_cleanup_transition_is_wrapped_after_exact_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.deployment.ecs import lifecycle as lifecycle_module

    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    original = lifecycle_module._SignalHandlers.begin_cleanup
    attempts = 0

    def interrupt_once(self) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            self.received_signal = signal.SIGTERM
            self._defer_interrupts = True
            raise lifecycle_module._ReceivedSignal(signal.SIGTERM)
        original(self)

    monkeypatch.setattr(lifecycle_module._SignalHandlers, "begin_cleanup", interrupt_once)
    runner = LifecycleRunner()

    with pytest.raises(EcsLifecycleSignalError) as captured:
        run_ecs_job(
            config,
            ("recipe-run", "recipe.yaml"),
            verifier=_verifier,
            preflight_runner=_passing_preflight,
            command_runner=runner,
            token=_TOKEN,
            install_signal_handlers=False,
        )

    assert captured.value.signum == signal.SIGTERM
    assert captured.value.result.cleanup_returncode == 0
    assert [command[1] for command in runner.commands][-1] == "down"


def test_lifecycle_reports_started_and_completed_progress_for_every_phase() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    observed: list[tuple[str, str, int | None]] = []

    def record(identity, phase, result):  # type: ignore[no-untyped-def]
        assert identity.token == _TOKEN
        observed.append(
            (
                phase.value,
                "started" if result is None else "completed",
                None if result is None else result.returncode,
            )
        )

    result = run_ecs_job(
        config,
        ("recipe-run", "recipe.yaml"),
        verifier=_verifier,
        preflight_runner=_passing_preflight,
        command_runner=LifecycleRunner(),
        token=_TOKEN,
        install_signal_handlers=False,
        progress_callback=record,
    )

    assert result.succeeded
    assert observed == [
        ("preflight", "started", None),
        ("preflight", "completed", 0),
        ("write_config", "started", None),
        ("write_config", "completed", 0),
        ("up", "started", None),
        ("up", "completed", 0),
        ("verify", "started", None),
        ("verify", "completed", 0),
        ("exec", "started", None),
        ("exec", "completed", 0),
        ("down", "started", None),
        ("down", "completed", 0),
    ]


def test_default_runner_streams_redacted_output_before_process_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.deployment.ecs import lifecycle as lifecycle_module

    class ObservedStream(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.written = threading.Event()

        def write(self, value: str) -> int:
            result = super().write(value)
            self.written.set()
            return result

    observed = ObservedStream()
    monkeypatch.setattr(lifecycle_module.sys, "stdout", observed)
    completed: list[subprocess.CompletedProcess[str]] = []

    thread = threading.Thread(
        target=lambda: completed.append(
            lifecycle_module._default_runner(
                (
                    sys.executable,
                    "-u",
                    "-c",
                    "import time; print('token=secret-value', flush=True); "
                    "time.sleep(0.4); print('finished', flush=True)",
                ),
                2.0,
            )
        )
    )
    thread.start()

    assert observed.written.wait(1.0)
    assert thread.is_alive()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert "token=<redacted>" in observed.getvalue()
    assert "secret-value" not in observed.getvalue()
    assert completed[0].stdout == "token=secret-value\nfinished\n"


def test_default_runner_resolves_ray_cli_beside_active_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.deployment.ecs import lifecycle as lifecycle_module

    bin_directory = tmp_path / "venv" / "bin"
    bin_directory.mkdir(parents=True)
    python = bin_directory / "python"
    ray = bin_directory / "ray"
    python.touch()
    ray.touch(mode=0o755)
    monkeypatch.setattr(lifecycle_module.sys, "executable", str(python))
    monkeypatch.setattr(lifecycle_module.shutil, "which", lambda name: None)

    resolved = lifecycle_module._resolve_local_command(("ray", "up", "cluster.yaml"))

    assert resolved == (str(ray), "up", "cluster.yaml")


def test_default_runner_terminates_process_group_and_kills_after_grace_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.deployment.ecs import lifecycle as lifecycle_module

    class FakeProcess:
        pid = 4321
        returncode = -signal.SIGKILL

        def __init__(self) -> None:
            self.wait_calls = 0
            self.stdout = io.StringIO("captured stdout\n")
            self.stderr = io.StringIO("captured stderr\n")

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise lifecycle_module._ReceivedSignal(signal.SIGTERM)
            if self.wait_calls == 2:
                raise subprocess.TimeoutExpired(("ray", "up"), timeout)
            return -signal.SIGKILL

    process = FakeProcess()
    popen_kwargs: dict[str, object] = {}
    sent: list[tuple[int, int]] = []
    monkeypatch.setenv("RAY_UP_enable_autoscaler_v2", "1")

    def fake_popen(command: tuple[str, ...], **kwargs: object) -> FakeProcess:
        assert command == ("ray", "up")
        popen_kwargs.update(kwargs)
        return process

    monkeypatch.setattr(lifecycle_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(lifecycle_module, "_resolve_local_command", lambda command: command)
    monkeypatch.setattr(lifecycle_module.os, "killpg", lambda pid, sig: sent.append((pid, sig)))

    with pytest.raises(lifecycle_module._ReceivedSignal):
        lifecycle_module._default_runner(("ray", "up"), 10.0)

    assert popen_kwargs["start_new_session"] is True
    assert popen_kwargs["stdout"] is subprocess.PIPE
    assert popen_kwargs["stderr"] is subprocess.PIPE
    assert popen_kwargs["bufsize"] == 1
    environment = popen_kwargs["env"]
    assert isinstance(environment, dict)
    assert environment["RAY_UP_enable_autoscaler_v2"] == "0"
    assert sent == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]
    assert process.wait_calls == 3
