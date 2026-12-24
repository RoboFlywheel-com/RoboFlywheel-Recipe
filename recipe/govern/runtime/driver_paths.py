"""Admission checks for Driver-owned durable local work paths."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from recipe.common.core.errors import ConfigurationError
from recipe.common.utils.local_filesystem import (
    LOCAL_FILESYSTEMS as _LOCAL_FILESYSTEMS,
)
from recipe.common.utils.local_filesystem import (
    mounted_filesystem as _mounted_filesystem,
)
from recipe.deployment.plan_store import PlanStoreScope
from recipe.govern.runtime.context import RuntimeContext


def ensure_local_directory(path: Path, name: str) -> None:
    """Create and probe a local root; workload capacity is checked separately."""

    candidate = path.expanduser().resolve(strict=False)
    kind = _mounted_filesystem(candidate)
    if kind not in _LOCAL_FILESYSTEMS:
        raise ConfigurationError(
            f"runtime.{name} requires a persistent local filesystem: {candidate} ({kind})"
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
        resolved = path.resolve(strict=True)
        if _mounted_filesystem(resolved) not in _LOCAL_FILESYSTEMS:
            raise ConfigurationError(f"runtime.{name} changed to a nonlocal mount: {resolved}")
        with tempfile.NamedTemporaryFile(dir=resolved, prefix=".curator-write-probe-") as probe:
            probe.write(b"probe")
            probe.flush()
            os.fsync(probe.fileno())
        if shutil.disk_usage(resolved).free <= 0:
            raise ConfigurationError(f"runtime.{name} has no free bytes at bootstrap: {resolved}")
    except OSError as error:
        raise ConfigurationError(f"runtime.{name} is not writable: {candidate}") from error


def _is_nested(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _plan_directory_conflict(
    directory: Path, sealed: Path, *, derived_layout_allowed: bool
) -> bool:
    return _is_nested(sealed, directory) or (
        _is_nested(directory, sealed) and not derived_layout_allowed
    )


def ensure_driver_paths(context: RuntimeContext, *, cache_root: Path | None = None) -> None:
    """Create/probe local Driver roots and reject overlaps before execution starts."""

    plan = context.plan
    if plan.plan_store.scope is not PlanStoreScope.NODE_LOCAL:
        raise ConfigurationError("runtime.plan_store.scope must be node_local for ADR 0046")
    roots = {
        "driver_work_root": plan.driver_work_root,
        "planning_scratch_root": plan.planning_scratch_root,
        "plan_store.path": plan.plan_store.path,
    }
    if plan.checkpoint.path is not None:
        roots["checkpoint.path"] = plan.checkpoint.path
    for name, root in roots.items():
        assert root is not None
        ensure_local_directory(root, name)
    scratch = plan.effective_driver_work_root / "runs" / context.run_id / "scratch"
    staging = plan.effective_planning_scratch_root / "runs" / context.run_id / ".planning"
    sealed = plan.plan_store.path / "runs" / context.run_id
    if _is_nested(scratch, staging) or _is_nested(staging, scratch):
        raise ConfigurationError("Driver scratch and planning staging directories overlap")
    scratch_in_sealed_allowed = plan.plan_store.path == plan.effective_driver_work_root
    staging_in_sealed_allowed = plan.plan_store.path == plan.effective_planning_scratch_root
    if _plan_directory_conflict(
        scratch, sealed, derived_layout_allowed=scratch_in_sealed_allowed
    ) or _plan_directory_conflict(
        staging, sealed, derived_layout_allowed=staging_in_sealed_allowed
    ):
        raise ConfigurationError("Driver work and PlanStore directories overlap")
    if cache_root is not None:
        cache = cache_root.expanduser().resolve(strict=False)
        for name, directory in (
            ("driver_work_root", scratch),
            ("planning_scratch_root", staging),
            ("plan_store.path", sealed),
        ):
            if _is_nested(cache, directory) or _is_nested(directory, cache):
                raise ConfigurationError(f"runtime.{name} overlaps storage.cache.local_root")
