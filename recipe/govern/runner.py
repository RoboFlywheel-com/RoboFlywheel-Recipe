"""Public Recipe runner backed by the formal Runtime."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentRegistry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.writers import GovernanceCollectionWriteResult

if TYPE_CHECKING:
    from recipe.common.storage import StoreSet
    from recipe.executor.cluster import ClusterClient
    from recipe.executor.ray_data import RayDataExecutor
    from recipe.govern.runtime import RuntimePlan


def run_govern_pipeline(
    recipe: GovernSpec | str | Path,
    *,
    registry: ComponentRegistry | None = None,
    cluster_client: ClusterClient | None = None,
    executor: RayDataExecutor | None = None,
    environment: Mapping[str, str] | None = None,
    runtime_plan: RuntimePlan | None = None,
    stores: StoreSet | None = None,
    governance_scratch_root: str | Path | None = None,
    annotation_scratch_root: str | Path | None = None,
    run_id: str | None = None,
) -> GovernanceCollectionWriteResult:
    """Execute one single-pass Governance Recipe through the formal Runtime."""

    from recipe.govern.pipeline.runtime import Runtime, RuntimeResult

    runtime = Runtime(
        registry=registry,
        cluster_client=cluster_client,
        executor=executor,
        environment=environment,
        runtime_plan=runtime_plan,
        stores=stores,
        governance_scratch_root=governance_scratch_root,
        annotation_scratch_root=annotation_scratch_root,
    )
    try:
        result = runtime.run(recipe, run_id=run_id)
        if not isinstance(result, RuntimeResult):
            raise ConfigurationError("run_govern_pipeline() requires a single-pass Recipe")
        return result.output
    finally:
        runtime.close()


__all__ = ["run_govern_pipeline"]
