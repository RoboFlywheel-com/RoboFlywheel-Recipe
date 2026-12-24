"""Minimal post-Writer cleanup of framework-managed Dataset mirrors."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.storage import ResolvedOutputPlan, ResourceLifecycle, ResourceOwnership
from recipe.common.storage.config import CacheMode, CacheStorageProfile
from recipe.common.storage.errors import StorageConfigurationError

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from recipe.executor.ray_data.cache_deletion import CacheDeletionCoordinator


@dataclass(frozen=True, slots=True)
class CacheCleanupResult:
    status: str
    deleted: tuple[Path, ...] = ()
    reason: str | None = None

    @property
    def pending(self) -> bool:
        return self.status == "pending"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "deleted": [str(path) for path in self.deleted],
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CacheCleanupResult:
        status = raw.get("status")
        deleted = raw.get("deleted")
        reason = raw.get("reason")
        if (
            status not in {"complete", "pending", "not_applicable"}
            or not isinstance(deleted, list)
            or any(not isinstance(path, str) for path in deleted)
            or (reason is not None and not isinstance(reason, str))
        ):
            raise ValueError("invalid cache cleanup result")
        return cls(str(status), tuple(Path(path) for path in deleted), reason)


def cleanup_after_writer(
    plan: ResolvedOutputPlan | None,
    profile: CacheStorageProfile | None,
    *,
    node_ids: tuple[str, ...],
    run_id: str,
    coordinator: CacheDeletionCoordinator | None = None,
) -> CacheCleanupResult:
    """Apply the configured lifetime only after all Writer tasks have completed."""

    if profile is None or profile.mode is CacheMode.REUSABLE or plan is None:
        return CacheCleanupResult("not_applicable")
    targets = tuple(item.cache for item in plan.datasets if item.cache is not None)
    for target in targets:
        if (
            target.binding.ownership is not ResourceOwnership.FRAMEWORK_MANAGED
            or target.binding.lifecycle is not ResourceLifecycle.RUN_SCOPED
            or target.root == profile.local_root
        ):
            raise StorageConfigurationError("run_scoped cleanup target is not a managed Dataset")
    roots = tuple(sorted({target.root for target in targets}))
    if not roots:
        return CacheCleanupResult("not_applicable")
    try:
        if coordinator is not None:
            return CacheCleanupResult(
                "pending",
                reason=(
                    "best-effort deletion stopped; "
                    "metadata and residual cache require manual cleanup"
                ),
            )
        elif node_ids:
            from recipe.executor.ray_data.cache_topology import delete_dataset_mirrors_with_ray

            deleted = delete_dataset_mirrors_with_ray(
                roots,
                node_ids=node_ids,
                scope=profile.scope,
                cache_root=profile.local_root,
                concurrency=profile.delete_concurrency,
                run_id=run_id,
            )
        else:
            raise StorageConfigurationError("run_scoped cleanup requires Ray cache deletion nodes")
    except Exception as error:
        _LOGGER.warning(
            "post-Writer Dataset mirror cleanup pending run_id=%s: %s",
            run_id,
            error,
            exc_info=True,
        )
        return CacheCleanupResult("pending", reason=str(error))
    return CacheCleanupResult("complete", deleted=deleted)
