"""Post-Writer residual cleanup for branches without early Task deletion."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, cast

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from recipe.common.storage import StorageScope
from recipe.common.storage.cache.deletion import (
    delete_residual_root,
    delete_shared_file_shard,
    prune_empty_mirror_parents,
    validate_mirror_root,
)

_LOGGER = logging.getLogger(__name__)
_ACTOR_READY_TIMEOUT_SECONDS = 30.0


class _DeletionActorImpl:
    def __init__(self, node_id: str, concurrency: int) -> None:
        self.node_id = node_id
        self.concurrency = concurrency

    def ready(self) -> str:
        actual = cast(str, ray.get_runtime_context().get_node_id())
        if actual != self.node_id:
            raise RuntimeError(f"cache deletion Actor moved from {self.node_id} to {actual}")
        return actual

    def delete_shared_shard(
        self, root: str, shard_index: int, shard_count: int, run_id: str
    ) -> tuple[int, int]:
        started = time.monotonic()
        result = delete_shared_file_shard(
            Path(root),
            shard_index=shard_index,
            shard_count=shard_count,
            concurrency=self.concurrency,
        )
        _LOGGER.info(
            "cache residual delete run_id=%s node_id=%s shard=%d/%d files=%d bytes=%d elapsed=%.3f",
            run_id,
            self.node_id,
            shard_index,
            shard_count,
            *result,
            time.monotonic() - started,
        )
        return result

    def cleanup_local_root(self, root: str, run_id: str) -> tuple[int, int]:
        return self.finish_shared_root(root, run_id)

    def finish_shared_root(self, root: str, run_id: str) -> tuple[int, int]:
        target = Path(root)
        files, size = delete_residual_root(target, concurrency=self.concurrency)
        _LOGGER.info(
            "cache residual finish run_id=%s node_id=%s files=%d bytes=%d",
            run_id,
            self.node_id,
            files,
            size,
        )
        return files, size

    def prune_empty_parents(self, root: str, cache_root: str, run_id: str) -> None:
        prune_empty_mirror_parents(Path(root), Path(cache_root))
        _LOGGER.info(
            "cache empty parents pruned run_id=%s node_id=%s root=%s",
            run_id,
            self.node_id,
            root,
        )


_DeletionActor = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(_DeletionActorImpl)


class ResidualCacheDeletionCoordinator:
    """Synchronous post-Writer cleanup for branches ineligible for early deletion."""

    def __init__(
        self,
        *,
        node_ids: tuple[str, ...],
        scope: StorageScope,
        concurrency: int,
        run_id: str,
    ) -> None:
        if not node_ids or concurrency <= 0:
            raise ValueError("cache deletion needs nodes and positive concurrency")
        self.run_id = run_id
        self.scope = scope
        self.node_ids = node_ids
        self._actors: dict[str, Any] = {}
        for index, node_id in enumerate(node_ids):
            quota = (
                concurrency
                if scope is StorageScope.NODE_LOCAL
                else concurrency // len(node_ids) + int(index < concurrency % len(node_ids))
            )
            actor = _DeletionActor.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
            ).remote(node_id, max(1, quota))
            self._actors[node_id] = actor
        actual_nodes = ray.get(
            [actor.ready.remote() for actor in self._actors.values()],
            timeout=_ACTOR_READY_TIMEOUT_SECONDS,
        )
        if tuple(actual_nodes) != node_ids:
            raise RuntimeError("cache deletion Actors are not on the qualified nodes")
        self._work_nodes = (
            node_ids
            if scope is StorageScope.NODE_LOCAL
            else node_ids[: min(concurrency, len(node_ids))]
        )

    def cleanup_roots(
        self, roots: tuple[Path, ...], *, cache_root: Path | None = None
    ) -> tuple[Path, ...]:
        deleted: list[Path] = []
        for root in roots:
            validate_mirror_root(root)
            if self.scope is StorageScope.NODE_LOCAL:
                refs = [
                    self._actors[node_id].cleanup_local_root.remote(str(root), self.run_id)
                    for node_id in self._work_nodes
                ]
                self._await_all(refs)
            else:
                self._cleanup_shared(root)
            deleted.append(root)
        if cache_root is not None:
            validate_mirror_root(cache_root)
            for root in roots:
                if not root.is_relative_to(cache_root):
                    continue
                nodes = (
                    self._work_nodes
                    if self.scope is StorageScope.NODE_LOCAL
                    else self._work_nodes[:1]
                )
                refs = [
                    self._actors[node_id].prune_empty_parents.remote(
                        str(root), str(cache_root), self.run_id
                    )
                    for node_id in nodes
                ]
                self._await_all(refs)
        for actor in self._actors.values():
            ray.kill(actor, no_restart=True)
        return tuple(deleted)

    def _cleanup_shared(self, root: Path) -> None:
        refs = [
            self._actors[node_id].delete_shared_shard.remote(
                str(root), index, len(self._work_nodes), self.run_id
            )
            for index, node_id in enumerate(self._work_nodes)
        ]
        self._await_all(refs)
        ray.get(self._actors[self._work_nodes[0]].finish_shared_root.remote(str(root), self.run_id))

    @staticmethod
    def _await_all(refs: list[Any]) -> None:
        failures: list[Exception] = []
        for ref in refs:
            try:
                ray.get(ref)
            except Exception as error:
                failures.append(error)
        if failures:
            raise RuntimeError(f"cache residual deletion failed: {failures[0]}") from failures[0]
