"""Ray node discovery, shared path visibility, and node-local mirror deletion."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

try:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
except ImportError as error:  # pragma: no cover - optional extra import guard
    raise ImportError(
        "Ray cache topology requires the 'ray' extra: pip install 'roboflywheel-recipe[ray]'"
    ) from error

from recipe.common.core.errors import ContractError
from recipe.common.storage import (
    NasProbeRecord,
    PosixArtifactStore,
    StorageScope,
    create_nas_probe,
    observe_nas_probe,
    remove_nas_probe,
)
from recipe.executor.ray_data.cache_residual_deletion import ResidualCacheDeletionCoordinator


def _create_shared_path_probe(path: Path) -> dict[str, object]:
    path.mkdir(parents=True, exist_ok=True)
    store = PosixArtifactStore(path, scope=StorageScope.CLUSTER_SHARED)
    return create_nas_probe(store).to_dict()


def _observe_shared_path_probe(path: Path, probe_raw: dict[str, object]) -> None:
    store = PosixArtifactStore(path, scope=StorageScope.CLUSTER_SHARED)
    observe_nas_probe(store, NasProbeRecord.from_dict(probe_raw))


def _remove_shared_path_probe(path: Path, probe_raw: dict[str, object]) -> None:
    store = PosixArtifactStore(path, scope=StorageScope.CLUSTER_SHARED)
    remove_nas_probe(store, NasProbeRecord.from_dict(probe_raw))


@dataclass(frozen=True, slots=True)
class SharedPathQualification:
    """Exact-node evidence for one cross-node POSIX visibility probe."""

    path: Path
    node_ids: tuple[str, ...]
    writer_node_id: str
    observer_node_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "node_ids": list(self.node_ids),
            "observer_node_ids": list(self.observer_node_ids),
            "path": str(self.path),
            "writer_node_id": self.writer_node_id,
        }


_CREATE_SHARED_PATH_PROBE_TASK = ray.remote(num_cpus=0, max_retries=0)(_create_shared_path_probe)
_OBSERVE_SHARED_PATH_PROBE_TASK = ray.remote(num_cpus=0, max_retries=0)(_observe_shared_path_probe)
_REMOVE_SHARED_PATH_PROBE_TASK = ray.remote(num_cpus=0, max_retries=0)(_remove_shared_path_probe)


def delete_dataset_mirrors_with_ray(
    roots: tuple[Path, ...],
    *,
    node_ids: tuple[str, ...],
    scope: StorageScope,
    cache_root: Path | None = None,
    concurrency: int = 8,
    run_id: str = "unknown",
) -> tuple[Path, ...]:
    """Delete residual mirrors with one Actor per node and disjoint shared work."""

    if not node_ids:
        raise ContractError("post-Writer cleanup requires qualified cache nodes")
    coordinator = ResidualCacheDeletionCoordinator(
        node_ids=node_ids, scope=scope, concurrency=concurrency, run_id=run_id
    )
    return coordinator.cleanup_roots(roots, cache_root=cache_root)


def alive_ray_node_ids() -> tuple[str, ...]:
    """Return the exact schedulable physical node IDs in deterministic order."""

    if not ray.is_initialized():
        raise ContractError("cache topology qualification requires an initialized Ray cluster")
    nodes_fn = cast(Callable[[], list[dict[str, Any]]], ray.nodes)
    nodes = nodes_fn()
    node_ids = tuple(
        sorted(str(node["NodeID"]) for node in nodes if node.get("Alive") and node.get("NodeID"))
    )
    if not node_ids:
        raise ContractError("Ray reports no alive nodes for cache topology qualification")
    return node_ids


def qualify_shared_path_with_ray(path: str | Path) -> SharedPathQualification:
    """Prove close-to-open visibility at one exact path across every live Ray node."""

    resolved = Path(path).expanduser().resolve(strict=False)
    node_ids = alive_ray_node_ids()
    if len(node_ids) < 2:
        raise ContractError(
            "cluster_shared PlanStore requires at least two live Ray nodes for visibility "
            "qualification"
        )
    writer = node_ids[0]
    observers = node_ids[1:]
    probe_raw = ray.get(
        _CREATE_SHARED_PATH_PROBE_TASK.options(scheduling_strategy=_hard_affinity(writer)).remote(
            resolved
        )
    )
    observation_refs = [
        _OBSERVE_SHARED_PATH_PROBE_TASK.options(scheduling_strategy=_hard_affinity(node_id)).remote(
            resolved, probe_raw
        )
        for node_id in observers
    ]
    try:
        ray.get(observation_refs)
    finally:
        ray.get(
            _REMOVE_SHARED_PATH_PROBE_TASK.options(
                scheduling_strategy=_hard_affinity(writer)
            ).remote(resolved, probe_raw)
        )
    return SharedPathQualification(
        path=resolved,
        node_ids=node_ids,
        writer_node_id=writer,
        observer_node_ids=observers,
    )


def _hard_affinity(node_id: str) -> Any:
    return NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
