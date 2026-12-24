"""Freeze preinstalled model revisions in the environment that will execute the Stage."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.stage import Stage
from recipe.common.model_assets.preinstalled import PreinstalledRuntime
from recipe.executor.cluster.client import ClusterClient, ClusterContext, RetainedClusterContext
from recipe.executor.ray_data.adapter import RayDataStageAdapter
from recipe.executor.ray_data.run_resources import normalize_resources

if TYPE_CHECKING:
    from recipe.executor.ray_data.executor import RayDataExecutor


def freeze_worker_model_revisions(
    stages: Iterable[Stage[Any, Any]], executor: RayDataExecutor, cluster: ClusterContext
) -> None:
    models = [stage for stage in stages if isinstance(stage, PreinstalledRuntime)]
    if not models:
        return
    client = cluster.client if isinstance(cluster, RetainedClusterContext) else cluster
    if not isinstance(client, ClusterClient) or not client.uses_external_cluster:
        for model in models:
            model.implementation_revision = model.compute_runtime_revision()
        return

    # A completed Run can return before the execution client's normal start/close cycle.
    with nullcontext() if ray.is_initialized() else replace(client):
        nodes = [node for node in ray.nodes() if node["Alive"]]
        driver_node = ray.get_runtime_context().get_node_id()
        for model in models:
            adapter = RayDataStageAdapter(
                model,
                effective_resources=executor.ray_data_profile.effective_resources(model),
                gpu_allocation_resolver=executor.gpu_allocation_resolver,
            )
            required = normalize_resources(adapter.resource_kwargs())
            eligible = [
                node["NodeID"]
                for node in nodes
                if all(node["Resources"].get(key, 0) >= value for key, value in required.items())
            ]
            if not eligible:
                raise ConfigurationError(
                    f"no eligible node to read preinstalled runtime for {model.name}"
                )
            node_id = min(eligible, key=lambda node: (node == driver_node, node))
            task = ray.remote(num_cpus=0, max_retries=0)(
                PreinstalledRuntime.compute_runtime_revision
            )
            ref = task.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)
            ).remote(model)
            model.implementation_revision = ray.get(ref)
