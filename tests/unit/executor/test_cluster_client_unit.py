from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from recipe.common.core.errors import ExecutionContext, ExecutionError
from recipe.executor.cluster import client as cluster_client_module
from recipe.executor.cluster.client import ClusterClient, ClusterState


@pytest.fixture
def fake_ray_start(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    commands: list[list[str]] = []

    class _FakeProcess:
        # A pgid far beyond any real one: killpg() must miss and hit ProcessLookupError.
        pid = 1 << 30

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(command: list[str], **kwargs: object) -> _FakeProcess:
        commands.append(list(command))
        return _FakeProcess()

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setattr(cluster_client_module.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(ClusterClient, "_wait_until_ready", lambda self: None)
    monkeypatch.setattr(cluster_client_module.ray, "init", lambda *args, **kwargs: None)
    return commands


def test_deep_temp_dir_is_bridged_through_short_symlink(
    tmp_path: Path,
    fake_ray_start: list[list[str]],
) -> None:
    deep_dir = tmp_path / ("nested-" + "d" * 90)
    client = ClusterClient(ray_temp_dir=deep_dir)

    client.start()

    assert client.state is ClusterState.CONNECTED
    real_dir = Path(client.ray_temp_dir or "")
    effective = _temp_dir_arg(fake_ray_start[0])
    effective_path = Path(effective)
    assert effective != str(real_dir)
    assert effective_path.is_symlink()
    assert os.readlink(effective_path) == str(real_dir)
    limit = cluster_client_module._af_unix_socket_path_limit()
    assert limit is not None
    worst_case_socket = len(os.fsencode(effective))
    worst_case_socket += cluster_client_module._RAY_SESSION_SOCKET_SUFFIX_BYTES
    assert worst_case_socket <= limit
    # cluster.log and session logs still land in the real directory through the link.
    assert (real_dir / "cluster.log").is_file()

    client.close()

    assert not os.path.lexists(effective)
    assert real_dir.is_dir()
    assert client.state is ClusterState.CLOSED


def test_default_temp_dir_stays_unbridged(
    fake_ray_start: list[list[str]],
) -> None:
    client = ClusterClient()

    client.start()

    effective = _temp_dir_arg(fake_ray_start[0])
    assert effective == client.ray_temp_dir
    assert effective.startswith("/tmp/rfc-ray-")
    assert client._temp_dir_symlink is None

    client.close()

    assert not Path(effective).exists()


def test_failed_start_removes_symlink_and_keeps_real_dir(
    tmp_path: Path,
    fake_ray_start: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(self: ClusterClient) -> None:
        raise ExecutionError("boom", context=ExecutionContext(stage_name="cluster.start"))

    monkeypatch.setattr(ClusterClient, "_wait_until_ready", _raise)
    deep_dir = tmp_path / ("nested-" + "e" * 90)
    client = ClusterClient(ray_temp_dir=deep_dir)

    with pytest.raises(ExecutionError, match="boom"):
        client.start()

    assert client.state is ClusterState.CLOSED
    effective = _temp_dir_arg(fake_ray_start[0])
    assert not os.path.lexists(effective)
    assert Path(client.ray_temp_dir or "").is_dir()


def test_short_explicit_temp_dir_stays_unbridged(
    fake_ray_start: list[list[str]],
) -> None:
    short_dir = Path(tempfile.mkdtemp(prefix="rfc-ray-explicit-", dir="/tmp"))
    try:
        client = ClusterClient(ray_temp_dir=short_dir)
        client.start()

        effective = _temp_dir_arg(fake_ray_start[0])
        assert effective == str(short_dir)
        assert client._temp_dir_symlink is None

        client.close()

        assert short_dir.is_dir()
    finally:
        shutil.rmtree(short_dir, ignore_errors=True)


def _temp_dir_arg(command: list[str]) -> str:
    for item in command:
        if item.startswith("--temp-dir="):
            return item.removeprefix("--temp-dir=")
    raise AssertionError("ray start command lacks --temp-dir")


def test_before_close_callbacks_run_before_disconnect_once_and_errors_do_not_skip_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def failed():
        calls.append("callback")
        raise RuntimeError("cleanup pending")

    monkeypatch.setattr(cluster_client_module.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(cluster_client_module.ray, "shutdown", lambda: calls.append("shutdown"))
    client = ClusterClient(before_close=(failed, lambda: calls.append("report")))
    client.state = ClusterState.CONNECTED
    client.close()
    client.close()
    assert calls == ["callback", "report", "shutdown"]


@pytest.mark.parametrize("actual_node", ["head-node", "wrong-node"])
def test_external_driver_binds_owned_raylet(tmp_path, monkeypatch, actual_node):
    from types import SimpleNamespace

    from recipe.common.core.errors import ContractError

    calls = []
    shutdown = []
    monkeypatch.setattr(cluster_client_module.ray, "is_initialized", lambda: bool(calls))
    monkeypatch.setattr(cluster_client_module.ray, "init", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(cluster_client_module.ray, "shutdown", lambda: shutdown.append(True))
    monkeypatch.setattr(
        cluster_client_module.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: actual_node),
    )
    client = ClusterClient(
        environment={
            "RAY_ADDRESS": "10.0.0.1:19000",
            "RAY_NODE_TEMP_DIR": str(tmp_path),
            "RAY_NODE_ID": "head-node",
            "RAY_NODE_IP_ADDRESS": "10.0.0.1",
        }
    )
    if actual_node == "wrong-node":
        with pytest.raises(ContractError, match="unexpected node"):
            client.start()
        assert shutdown and client.state is ClusterState.CLOSED
    else:
        client.start()
        assert not client.manages_cluster
        client.close()
        assert tmp_path.is_dir()
    assert calls == [
        {"address": "10.0.0.1:19000", "_temp_dir": str(tmp_path), "_node_ip_address": "10.0.0.1"}
    ]


def test_partial_external_node_binding_is_rejected(monkeypatch):
    from recipe.common.core.errors import ConfigurationError

    monkeypatch.setattr(cluster_client_module.ray, "is_initialized", lambda: False)
    client = ClusterClient(environment={"RAY_ADDRESS": "10.0.0.1:19000", "RAY_NODE_ID": "head"})
    with pytest.raises(ConfigurationError, match="external node binding requires"):
        client.start()
