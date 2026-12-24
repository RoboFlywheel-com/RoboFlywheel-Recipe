from __future__ import annotations

# ruff: noqa: E402, I001

import os
from collections.abc import Callable
from typing import cast

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.executor.cluster import ClusterClient, ClusterState


@pytest.mark.ray
def test_cluster_client_owns_local_cluster_but_not_external_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    owner = ClusterClient(num_cpus=2)
    address = owner.start()
    process = owner.process

    assert owner.state is ClusterState.CONNECTED
    assert owner.manages_cluster is True
    assert process is not None and process.poll() is None
    assert ray.is_initialized()

    ray.shutdown()
    monkeypatch.setenv("RAY_ADDRESS", address)
    external = ClusterClient()
    assert external.start() == address
    assert external.manages_cluster is False
    external.close()

    assert external.state is ClusterState.CLOSED
    assert process.poll() is None
    ray.init(address=address)
    cluster_resources = cast(Callable[[], dict[str, float]], ray.cluster_resources)
    assert cluster_resources()["CPU"] >= 2
    ray.shutdown()

    owner.close()
    _assert_closed(owner)
    assert process.poll() is not None
    assert not ray.is_initialized()


@pytest.mark.ray
def test_cluster_client_context_cleans_up_after_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    client = ClusterClient(num_cpus=1)

    with pytest.raises(RuntimeError, match="boom"), client:
        raise RuntimeError("boom")

    assert client.state is ClusterState.CLOSED
    assert client.process is not None and client.process.poll() is not None
    assert not ray.is_initialized()
    assert "RAY_ADDRESS" not in os.environ


def _assert_closed(client: ClusterClient) -> None:
    assert client.state is ClusterState.CLOSED
