from __future__ import annotations

# ruff: noqa: E402
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core.errors import ContractError
from recipe.common.storage import StorageScope
from recipe.executor.ray_data import cache_topology as topology_module


@dataclass(frozen=True)
class FakeAffinity:
    node_id: str
    soft: bool


class FakeRemoteTask:
    def __init__(self, result: Callable[[FakeAffinity, tuple[Any, ...]], object]) -> None:
        self._result = result
        self.affinities: list[FakeAffinity] = []
        self._affinity: FakeAffinity | None = None

    def options(self, *, scheduling_strategy: FakeAffinity) -> FakeRemoteTask:
        clone = FakeRemoteTask(self._result)
        clone.affinities = self.affinities
        clone._affinity = scheduling_strategy
        self.affinities.append(scheduling_strategy)
        return clone

    def remote(self, *args: object) -> object:
        assert self._affinity is not None
        return self._result(self._affinity, args)


def test_plan_store_shared_path_probe_uses_every_live_node_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node_ids = ("node-a", "node-b", "node-c")
    create = FakeRemoteTask(
        lambda _affinity, args: topology_module._create_shared_path_probe(args[0])
    )
    observe = FakeRemoteTask(
        lambda _affinity, args: topology_module._observe_shared_path_probe(args[0], args[1])
    )
    remove = FakeRemoteTask(
        lambda _affinity, args: topology_module._remove_shared_path_probe(args[0], args[1])
    )
    monkeypatch.setattr(topology_module, "NodeAffinitySchedulingStrategy", FakeAffinity)
    monkeypatch.setattr(topology_module, "alive_ray_node_ids", lambda: node_ids)
    monkeypatch.setattr(topology_module, "_CREATE_SHARED_PATH_PROBE_TASK", create)
    monkeypatch.setattr(topology_module, "_OBSERVE_SHARED_PATH_PROBE_TASK", observe)
    monkeypatch.setattr(topology_module, "_REMOVE_SHARED_PATH_PROBE_TASK", remove)
    monkeypatch.setattr(topology_module, "ray", SimpleNamespace(get=lambda refs: refs))

    result = topology_module.qualify_shared_path_with_ray(tmp_path / "plans")

    assert result.path == (tmp_path / "plans").resolve()
    assert result.node_ids == node_ids
    assert result.writer_node_id == "node-a"
    assert result.observer_node_ids == ("node-b", "node-c")
    assert create.affinities == [FakeAffinity("node-a", False)]
    assert observe.affinities == [FakeAffinity("node-b", False), FakeAffinity("node-c", False)]
    assert remove.affinities == [FakeAffinity("node-a", False)]
    assert list((tmp_path / "plans").rglob("visibility.bin")) == []


def test_plan_store_shared_path_probe_rejects_single_node_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(topology_module, "alive_ray_node_ids", lambda: ("node-a",))

    with pytest.raises(ContractError, match="at least two live Ray nodes"):
        topology_module.qualify_shared_path_with_ray(tmp_path / "plans")


@pytest.mark.parametrize("scope", (StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED))
def test_post_writer_delete_uses_node_actor_coordinator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: StorageScope,
) -> None:
    root = tmp_path / "dataset"
    calls: list[tuple[str, object]] = []

    class FakeCoordinator:
        def __init__(self, **kwargs: object) -> None:
            calls.append(("init", kwargs))

        def cleanup_roots(
            self, roots: tuple[Path, ...], *, cache_root: Path | None = None
        ) -> tuple[Path, ...]:
            calls.append(("cleanup", (roots, cache_root)))
            return roots

    monkeypatch.setattr(topology_module, "ResidualCacheDeletionCoordinator", FakeCoordinator)

    deleted = topology_module.delete_dataset_mirrors_with_ray(
        (root,),
        node_ids=("node-a", "node-b"),
        scope=scope,
        concurrency=3,
        run_id="run-1",
    )

    assert deleted == (root,)
    assert calls == [
        (
            "init",
            {"node_ids": ("node-a", "node-b"), "scope": scope, "concurrency": 3, "run_id": "run-1"},
        ),
        ("cleanup", ((root,), None)),
    ]
