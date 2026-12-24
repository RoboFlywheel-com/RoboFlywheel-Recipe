"""Resolve generic model policy at the existing Deployment composition boundary."""

from dataclasses import replace

from recipe.common.core.registry import ComponentKind, ComponentRegistry
from recipe.common.core.stage_runtime import ModelAssetsPolicy
from recipe.deployment.configuration import DeploymentProfile
from recipe.govern.spec import ComponentSpec, GovernSpec


def bind_model_assets_policy(
    deployment: DeploymentProfile,
    registry: ComponentRegistry,
    leaves: tuple[GovernSpec, ...],
) -> DeploymentProfile:
    selected = any(
        registry.resolve(entry.type, kind=ComponentKind.OPERATOR).runtime is not None
        for leaf in leaves
        for entry in leaf.pipeline
        if isinstance(entry, ComponentSpec)
    )
    if not selected or deployment.runtime is None or deployment.runtime.model_assets is not None:
        return deployment
    if deployment.paths is None:
        raise ValueError("model runtime requires Deployment worker_root")
    return replace(
        deployment,
        runtime=replace(
            deployment.runtime,
            model_assets=ModelAssetsPolicy(deployment.paths.worker_root / "model-cache"),
        ),
    )
