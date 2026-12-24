"""Ray cluster lifecycle boundary for local and externally managed clusters."""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Protocol, TextIO

try:
    import ray
except ImportError as error:  # pragma: no cover - exercised only without the optional extra
    raise ImportError(
        "Ray execution requires the 'ray' extra: pip install 'roboflywheel-recipe[ray]'"
    ) from error

from recipe.common.core.errors import (
    ConfigurationError,
    ContractError,
    ExecutionContext,
    ExecutionError,
)

_RAY_SESSION_SOCKET_SUFFIX_BYTES = 64
_LOGGER = logging.getLogger(__name__)


@contextmanager
def _timed_close_step(operation: str) -> Iterator[None]:
    started = time.monotonic()
    _LOGGER.info(
        "cluster close step started operation=%s",
        operation,
        extra={
            "event": "cluster.close_step.started",
            "component": "executor",
            "operation": operation,
        },
    )
    try:
        yield
    except BaseException:
        _LOGGER.exception(
            "cluster close step failed operation=%s elapsed_seconds=%.3f",
            operation,
            time.monotonic() - started,
            extra={
                "event": "cluster.close_step.failed",
                "component": "executor",
                "operation": operation,
            },
        )
        raise
    _LOGGER.info(
        "cluster close step completed operation=%s elapsed_seconds=%.3f",
        operation,
        time.monotonic() - started,
        extra={
            "event": "cluster.close_step.completed",
            "component": "executor",
            "operation": operation,
        },
    )


def _af_unix_socket_path_limit() -> int | None:
    """Return the platform AF_UNIX path limit enforced by Ray, or None on Windows."""

    if sys.platform == "win32":
        return None
    return 103 if sys.platform == "darwin" else 107


class ClusterContext(Protocol):
    """Context boundary used by segment runners to acquire an initialized cluster."""

    def __enter__(self) -> object:
        """Acquire an initialized execution cluster."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release or retain the cluster according to the context implementation."""


class RetainedClusterContext:
    """Start one ClusterClient lazily and retain it across nested execution phases."""

    def __init__(
        self,
        client: ClusterClient,
        *,
        on_started: Callable[[], None] | None = None,
    ) -> None:
        self.client = client
        self._on_started = on_started
        self._qualified = False

    def __enter__(self) -> ClusterClient:
        if self.client.state is ClusterState.NEW:
            self.client.start()
        elif self.client.state is ClusterState.CLOSED:
            raise ContractError("cluster client was closed before all segments completed")
        if not self._qualified and self._on_started is not None:
            self._on_started()
            self._qualified = True
        return self.client

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback


class ClusterState(str, Enum):
    """Observable lifecycle state of one ClusterClient instance."""

    NEW = "new"
    CONNECTED = "connected"
    CLOSED = "closed"


@dataclass(slots=True)
class ClusterClient:
    """Connect to ``RAY_ADDRESS`` or own a dedicated local Ray subprocess."""

    startup_timeout_seconds: float = 30.0
    shutdown_timeout_seconds: float = 10.0
    num_cpus: int | None = None
    environment: Mapping[str, str] | None = field(default=None, repr=False)
    ray_temp_dir: str | Path | None = None
    object_store_memory_bytes: int | None = None
    object_spilling_directory: str | Path | None = None
    before_close: tuple[Callable[[], None], ...] = field(default=(), repr=False)

    state: ClusterState = field(init=False, default=ClusterState.NEW)
    address: str | None = field(init=False, default=None)
    manages_cluster: bool = field(init=False, default=False)
    process: subprocess.Popen[str] | None = field(init=False, default=None, repr=False)
    _log_handle: TextIO | None = field(init=False, default=None, repr=False)
    _owns_temp_dir: bool = field(init=False, default=False, repr=False)
    _temp_dir_symlink: Path | None = field(init=False, default=None, repr=False)
    _atexit_registered: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        if self.startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be positive")
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("shutdown_timeout_seconds must be positive")
        if self.num_cpus is not None and (
            not isinstance(self.num_cpus, int)
            or isinstance(self.num_cpus, bool)
            or self.num_cpus <= 0
        ):
            raise ValueError("num_cpus must be a positive integer or null")
        if self.object_store_memory_bytes is not None and (
            not isinstance(self.object_store_memory_bytes, int)
            or isinstance(self.object_store_memory_bytes, bool)
            or self.object_store_memory_bytes <= 0
        ):
            raise ValueError("object_store_memory_bytes must be a positive integer or null")
        if self.object_spilling_directory is not None:
            spill = Path(self.object_spilling_directory).expanduser()
            if not spill.is_absolute():
                raise ValueError("object_spilling_directory must be an absolute path or null")
            self.object_spilling_directory = spill.resolve(strict=False)

    @property
    def uses_external_cluster(self) -> bool:
        """Return the adapter-resolved backend selection without starting Ray."""

        configured = getattr(self, "environment", None)
        environment = configured if configured is not None else os.environ
        return bool(environment.get("RAY_ADDRESS", "").strip())

    def start(self) -> str:
        """Initialize the Ray driver and return the connected GCS address."""

        if self.state is not ClusterState.NEW:
            raise ContractError(f"ClusterClient.start() is invalid in state {self.state.value!r}")
        if ray.is_initialized():
            raise ContractError("Ray is already initialized before ClusterClient.start()")

        environment = self.environment if self.environment is not None else os.environ
        external_address = environment.get("RAY_ADDRESS", "").strip()
        try:
            if external_address:
                binding = {
                    name: environment.get(name, "").strip()
                    for name in ("RAY_NODE_TEMP_DIR", "RAY_NODE_ID", "RAY_NODE_IP_ADDRESS")
                }
                if any(binding.values()):
                    if (
                        not all(binding.values())
                        or not Path(binding["RAY_NODE_TEMP_DIR"]).is_absolute()
                    ):
                        raise ConfigurationError(
                            "external node binding requires absolute RAY_NODE_TEMP_DIR, "
                            "RAY_NODE_ID and RAY_NODE_IP_ADDRESS"
                        )
                    ray.init(
                        address=external_address,
                        _temp_dir=binding["RAY_NODE_TEMP_DIR"],
                        _node_ip_address=binding["RAY_NODE_IP_ADDRESS"],
                    )
                    if ray.get_runtime_context().get_node_id() != binding["RAY_NODE_ID"]:
                        raise ContractError("external Ray driver connected to an unexpected node")
                else:
                    ray.init(address=external_address)
                self.address = external_address
                self.manages_cluster = False
            else:
                self._start_local_cluster()
            self.state = ClusterState.CONNECTED
            atexit.register(self.close)
            self._atexit_registered = True
            assert self.address is not None
            return self.address
        except Exception:
            self._cleanup_failed_start()
            raise

    def close(self) -> None:
        """Disconnect the driver and stop only a cluster owned by this client."""

        if self.state is ClusterState.CLOSED:
            return
        started = time.monotonic()
        _LOGGER.info(
            "cluster client close started manages_cluster=%s",
            self.manages_cluster,
            extra={"event": "cluster.client_close.started", "component": "executor"},
        )
        try:
            for callback in self.before_close:
                try:
                    callback()
                except Exception:
                    _LOGGER.exception("cluster before-close callback failed")
            if ray.is_initialized():
                with _timed_close_step("ray_shutdown"):
                    ray.shutdown()
            if self.manages_cluster:
                with _timed_close_step("managed_process_stop"):
                    self._stop_managed_process()
            with _timed_close_step("local_cleanup"):
                self._close_log()
                self._remove_temp_dir_symlink()
                if self._owns_temp_dir and self.ray_temp_dir is not None:
                    shutil.rmtree(self.ray_temp_dir, ignore_errors=True)
            if self._atexit_registered:
                atexit.unregister(self.close)
                self._atexit_registered = False
            self.state = ClusterState.CLOSED
        except BaseException:
            _LOGGER.exception(
                "cluster client close failed elapsed_seconds=%.3f",
                time.monotonic() - started,
                extra={"event": "cluster.client_close.failed", "component": "executor"},
            )
            raise
        else:
            _LOGGER.info(
                "cluster client close finished elapsed_seconds=%.3f",
                time.monotonic() - started,
                extra={"event": "cluster.client_close.completed", "component": "executor"},
            )

    def __enter__(self) -> ClusterClient:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _start_local_cluster(self) -> None:
        port = _get_free_port()
        if self.ray_temp_dir is None:
            self.ray_temp_dir = tempfile.mkdtemp(prefix="rfc-ray-", dir="/tmp")
            self._owns_temp_dir = True
        else:
            configured_temp_dir = Path(self.ray_temp_dir).expanduser()
            if not configured_temp_dir.is_absolute():
                configured_temp_dir = Path.cwd() / configured_temp_dir
            self.ray_temp_dir = str(configured_temp_dir)
            configured_temp_dir.mkdir(parents=True, exist_ok=True)

        effective_temp_dir = self._prepare_socket_safe_temp_dir(self.ray_temp_dir)

        log_path = Path(self.ray_temp_dir) / "cluster.log"
        self._log_handle = log_path.open("w", encoding="utf-8")
        command = [
            _find_ray_binary(),
            "start",
            "--head",
            "--block",
            "--disable-usage-stats",
            "--include-dashboard=false",
            "--node-ip-address=127.0.0.1",
            f"--port={port}",
            f"--temp-dir={effective_temp_dir}",
        ]
        if self.num_cpus is not None:
            command.append(f"--num-cpus={self.num_cpus}")
        if self.object_store_memory_bytes is not None:
            command.append(f"--object-store-memory={self.object_store_memory_bytes}")
        if self.object_spilling_directory is not None:
            Path(self.object_spilling_directory).mkdir(parents=True, exist_ok=True)
            command.append(f"--object-spilling-directory={self.object_spilling_directory}")

        self.process = subprocess.Popen(  # noqa: S603
            command,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.manages_cluster = True
        self.address = f"127.0.0.1:{port}"
        self._wait_until_ready()
        ray.init(address=self.address)

    def _prepare_socket_safe_temp_dir(self, temp_dir: str) -> str:
        # Ray places session sockets at <temp-dir>/session_<name>/sockets/plasma_store and
        # validates the literal path against the AF_UNIX limit; the session suffix alone can
        # cost ~64 bytes, which deep run-log directories cannot afford. Bridge those cases
        # through a short /tmp symlink; log files still land in the real directory.
        limit = _af_unix_socket_path_limit()
        if limit is None:
            return temp_dir
        if len(os.fsencode(temp_dir)) + _RAY_SESSION_SOCKET_SUFFIX_BYTES <= limit:
            return temp_dir
        for _ in range(3):
            candidate = Path("/tmp") / f"rfc-ray-{uuid.uuid4().hex[:8]}"
            try:
                os.symlink(temp_dir, candidate)
            except FileExistsError:
                continue
            self._temp_dir_symlink = candidate
            return str(candidate)
        raise ExecutionError(
            "failed to allocate a short /tmp symlink for the Ray temp dir",
            context=ExecutionContext(stage_name="cluster.start"),
        )

    def _remove_temp_dir_symlink(self) -> None:
        if self._temp_dir_symlink is None:
            return
        self._temp_dir_symlink.unlink(missing_ok=True)
        self._temp_dir_symlink = None

    def _wait_until_ready(self) -> None:
        assert self.address is not None
        host, raw_port = self.address.rsplit(":", 1)
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise ExecutionError(
                    f"local Ray process exited during startup; inspect {self._log_path()}",
                    context=ExecutionContext(stage_name="cluster.start"),
                )
            try:
                with socket.create_connection((host, int(raw_port)), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.1)
        raise TimeoutError(
            f"local Ray cluster did not become ready at {self.address} within "
            f"{self.startup_timeout_seconds:g}s; inspect {self._log_path()}"
        )

    def _cleanup_failed_start(self) -> None:
        if ray.is_initialized():
            ray.shutdown()
        if self.manages_cluster:
            self._stop_managed_process()
        self._close_log()
        self._remove_temp_dir_symlink()
        if self._owns_temp_dir and self.ray_temp_dir is not None:
            shutil.rmtree(self.ray_temp_dir, ignore_errors=True)
        self.state = ClusterState.CLOSED

    def _stop_managed_process(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=self.shutdown_timeout_seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait(timeout=self.shutdown_timeout_seconds)

    def _close_log(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _log_path(self) -> Path:
        if self.ray_temp_dir is None:
            raise ContractError("Ray temp directory is unavailable")
        return Path(self.ray_temp_dir) / "cluster.log"


def _find_ray_binary() -> str:
    candidate = Path(sys.executable).with_name("ray")
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    found = shutil.which("ray")
    if found is None:
        raise ConfigurationError(
            "could not find the ray CLI; install the 'ray' extra in the active environment"
        )
    return found


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
