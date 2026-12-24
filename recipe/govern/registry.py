"""Govern component discovery and explicit per-run dependency binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentRegistry, discover_components
from recipe.common.core.stage_runtime import ModelAssetsPolicy
from recipe.common.media import MediaAccessor
from recipe.common.storage import ArtifactStore, StoreSet
from recipe.stage_extensions import ExtensionSet

if TYPE_CHECKING:
    from recipe.govern.stages.operators.opensearch_embedding_similarity import (
        OpenSearchClientFactory,
    )
    from recipe.govern.vector.faiss_ray import FaissIndexCoordinator
    from recipe.govern.vector.reusable_faiss import ReusableFaissVectorStore

_BUILTIN_PACKAGES = (
    "recipe.govern.stages.readers",
    "recipe.govern.stages.operators",
    "recipe.govern.stages.converge",
    "recipe.govern.stages.datasets",
    "recipe.govern.stages.aggregates",
    "recipe.govern.stages.writers",
)


def dynhamer_runtime_paths_from_environment(
    environment: Mapping[str, str],
) -> tuple[str, str, str] | None:
    names = (
        "CURATOR_DYNHAMER_PYTHON",
        "CURATOR_DYNHAMER_ROOT",
        "CURATOR_DYNHAMER_CHECKPOINT_ROOT",
    )
    if any(name not in environment for name in names):
        return None
    return environment[names[0]], environment[names[1]], environment[names[2]]


def create_builtin_registry(
    *,
    media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    artifact_store_factory: Callable[[], ArtifactStore] | None = None,
    source_stores_factory: Callable[[], StoreSet] | None = None,
    dataset_root_resolver: Callable[[str], Path] | None = None,
    dataset_artifact_loader: Callable[[str, str], Path] | None = None,
    model_assets: ModelAssetsPolicy | None = None,
    track4world_model_paths: tuple[str, str] | None = None,
    dynhamer_runtime_paths: tuple[str, str, str] | None = None,
    faiss_index_coordinator: FaissIndexCoordinator | None = None,
    opensearch_client_factory: OpenSearchClientFactory | None = None,
    reusable_faiss_factory: Callable[[], ReusableFaissVectorStore] | None = None,
    vector_backend_factory: Callable[..., object] | None = None,
    dedup_verification: Mapping[str, object] | None = None,
) -> ComponentRegistry:
    """Build an independent Registry without constructing components or resources."""
    return create_registry(
        media_accessor_factory=media_accessor_factory,
        artifact_store_factory=artifact_store_factory,
        source_stores_factory=source_stores_factory,
        dataset_root_resolver=dataset_root_resolver,
        dataset_artifact_loader=dataset_artifact_loader,
        model_assets=model_assets,
        track4world_model_paths=track4world_model_paths,
        dynhamer_runtime_paths=dynhamer_runtime_paths,
        faiss_index_coordinator=faiss_index_coordinator,
        opensearch_client_factory=opensearch_client_factory,
        reusable_faiss_factory=reusable_faiss_factory,
        vector_backend_factory=vector_backend_factory,
        dedup_verification=dedup_verification,
    )


def create_registry(
    extensions: ExtensionSet | None = None,
    *,
    media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    artifact_store_factory: Callable[[], ArtifactStore] | None = None,
    source_stores_factory: Callable[[], StoreSet] | None = None,
    dataset_root_resolver: Callable[[str], Path] | None = None,
    dataset_artifact_loader: Callable[[str, str], Path] | None = None,
    model_assets: ModelAssetsPolicy | None = None,
    track4world_model_paths: tuple[str, str] | None = None,
    dynhamer_runtime_paths: tuple[str, str, str] | None = None,
    faiss_index_coordinator: FaissIndexCoordinator | None = None,
    opensearch_client_factory: OpenSearchClientFactory | None = None,
    reusable_faiss_factory: Callable[[], ReusableFaissVectorStore] | None = None,
    vector_backend_factory: Callable[..., object] | None = None,
    dedup_verification: Mapping[str, object] | None = None,
) -> ComponentRegistry:
    """Compose builtins and explicitly frozen extensions with per-run bindings."""

    dependencies: dict[str, object] = {
        "media_accessor_factory": media_accessor_factory,
        "artifact_store_factory": artifact_store_factory,
        "source_stores_factory": source_stores_factory,
        "dataset_root_resolver": dataset_root_resolver,
        "dataset_artifact_loader": dataset_artifact_loader,
        "_model_paths": track4world_model_paths,
        "python_executable": None if dynhamer_runtime_paths is None else dynhamer_runtime_paths[0],
        "repository_root": None if dynhamer_runtime_paths is None else dynhamer_runtime_paths[1],
        "checkpoint_root": None if dynhamer_runtime_paths is None else dynhamer_runtime_paths[2],
        "faiss_index_coordinator": faiss_index_coordinator,
        "opensearch_client_factory": opensearch_client_factory,
        "reusable_faiss_factory": reusable_faiss_factory,
        "vector_backend_factory": vector_backend_factory,
        "dedup_verification": dedup_verification,
    }
    registry = ComponentRegistry(model_assets=model_assets)
    factories = discover_components(_BUILTIN_PACKAGES)
    if extensions is not None:
        factories += extensions.load_modules()
    for factory in factories:
        try:
            registry.register_declared(factory, dependencies=dependencies)
        except ConfigurationError as error:
            if extensions is None:
                raise
            bundle = next(
                (b for b in extensions.bundles if b.module_name == factory.__module__), None
            )
            if bundle is None:
                raise
            raise ConfigurationError(
                f"Stage extension name={bundle.name} sha256={bundle.sha256}: {error}"
            ) from error
    if model_assets is not None:
        known = {
            (r.name, m.name)
            for r in registry.registrations()
            if r.runtime is not None
            for m in r.runtime.models
        }
        if any((stage, model) not in known for stage, model, _ in model_assets.bindings):
            raise ValueError("model_assets binding names an undeclared Stage/model")
    return registry


__all__ = ["create_builtin_registry", "create_registry"]
