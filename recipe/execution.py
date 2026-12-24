"""Full Recipe loading and execution for selected Govern modules."""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    StorageProviderRegistry,
    configuration_sources,
    create_default_storage_registry,
)
from recipe.configuration_source import DEFAULT_CONFIGURATION_TIMEOUT
from recipe.execution_identity import validate_execution_name

if TYPE_CHECKING:
    from recipe.execution_result import RecipeExecutionResult

from recipe.loader import load_recipe


def run_recipe(
    recipe: str | Path,
    deployment: str | Path,
    *,
    execution_id: str | None = None,
    modules: Sequence[str] | None = None,
    overrides: Sequence[str] = (),
    environment: Mapping[str, str] | None = None,
    storage_registry: StorageProviderRegistry | None = None,
    stage_files: Sequence[str | Path] = (),
    result_consumer: str | None = None,
    exclusive_gpu: bool = False,
    gpu_device_memory_gb: float | None = None,
    configuration_timeout: float = DEFAULT_CONFIGURATION_TIMEOUT,
) -> RecipeExecutionResult:
    """Run selected full Recipe modules with durable receipts and Manifest refs."""

    from dataclasses import replace

    from recipe.deployment import load_deployment_profile
    from recipe.deployment.worker import WorkerOperatorResources
    from recipe.execution_bootstrap import compile_execution_bootstrap
    from recipe.execution_context import load_execution_context
    from recipe.execution_coordinator import RecipeExecutionCoordinator
    from recipe.govern.driver import GovernExecutionDriver, GovernRuntimeAdapter
    from recipe.govern.governance.receipt_store import GovernReceiptStore
    from recipe.govern.result_retention import validate_consumer
    from recipe.mix.mix import MixCompiler
    from recipe.mix_driver import MixExecutionAdapter
    from recipe.training.driver import TrainingDriver
    from recipe.training_driver import TrainingExecutionAdapter

    validate_consumer(result_consumer)
    execution_id = validate_execution_name(
        uuid.uuid4().hex if execution_id is None else execution_id, field="execution_id"
    )
    profile = load_deployment_profile(deployment, configuration_timeout=configuration_timeout)
    if profile.runtime is None:
        raise ConfigurationError("full Recipe requires deployment.runtime")
    execution_root = profile.runtime.run_root / "executions" / execution_id
    context = load_execution_context(execution_root)
    from recipe.execution_extensions import prepare_execution_extensions
    from recipe.govern.registry import create_registry

    extensions = prepare_execution_extensions(
        execution_root,
        stage_files,
        configured_files=()
        if profile.runtime.stage_extensions is None
        else profile.runtime.stage_extensions.files,
    )

    effective_environment = os.environ if environment is None else environment
    effective_storage_registry = (storage_registry or create_default_storage_registry()).freeze()
    with configuration_sources(
        profile.storage, effective_storage_registry, effective_environment
    ) as source_stores_factory:
        full_recipe = load_recipe(
            recipe,
            overrides=overrides,
            context=context,
            modules=modules,
            registry=create_registry(extensions, source_stores_factory=source_stores_factory),
            multipass_schedule=profile.runtime.multipass_schedule,
            configuration_timeout=configuration_timeout,
        )
    bootstrap = compile_execution_bootstrap(
        full_recipe,
        profile,
        modules=modules,
        registered_govern=dict(context.govern) if context is not None else None,
        environment=effective_environment,
        storage_registry=effective_storage_registry,
        execution_id=execution_id,
        extensions=extensions,
    )
    try:
        adapter = GovernRuntimeAdapter(
            full_recipe,
            bootstrap,
            effective_environment,
            execution_id,
            result_consumer=result_consumer,
            exclusive_gpu=exclusive_gpu,
            gpu_device_memory_gb=gpu_device_memory_gb,
        )
        driver = GovernExecutionDriver(adapter)
        mix_driver = None
        if full_recipe.mixes and (
            full_recipe.select_mixes(modules) or full_recipe.select_training(modules)
        ):
            storage = bootstrap.deployment.storage
            if storage is None or storage.manifests is None:
                raise ConfigurationError(
                    "mix modules require deployment.storage.manifests to be configured"
                )
            mix_driver = MixExecutionAdapter(
                MixCompiler(
                    sources={
                        name: GovernReceiptStore(stores)
                        for name, stores in bootstrap.stores.items()
                    },
                    stores=next(iter(bootstrap.stores.values())),
                    manifest_store=storage.manifests.store,
                    resources=bootstrap.deployment.training,
                )
            )
        sample_driver = None
        if full_recipe.select_training(modules):
            profile = bootstrap.deployment
            storage, runtime = profile.storage, profile.runtime
            if storage is None or storage.training is None:
                raise ConfigurationError(
                    "training modules require deployment.storage.training to be configured"
                )
            if storage.manifests is None:
                raise ConfigurationError(
                    "training modules require deployment.storage.manifests to be configured"
                )
            if runtime is None or runtime.checkpoint.path is None:
                raise ConfigurationError(
                    "training modules require deployment.runtime.checkpoint.path to be configured"
                )
            sample_driver = TrainingExecutionAdapter(
                TrainingDriver(
                    stores=next(iter(bootstrap.stores.values())),
                    route=storage.training,
                    manifest_store=storage.manifests.store,
                    source_resources={
                        name: WorkerOperatorResources(
                            replace(profile, storage=stores.profile).freeze(),
                            bootstrap.storage_registry,
                        )
                        for name, stores in bootstrap.stores.items()
                    },
                    checkpoint_root=runtime.checkpoint.path,
                    checkpoint_map_size=runtime.checkpoint.lmdb_map_size_bytes,
                    resources=profile.training,
                    recovery_mode=profile.training_recovery,
                    environment=effective_environment,
                )
            )
        result = RecipeExecutionCoordinator(
            recipe=full_recipe,
            deployment=bootstrap.deployment.to_dict(),
            run_root=bootstrap.run_root,
            driver=driver,
            mix_driver=mix_driver,
            sample_driver=sample_driver,
            extensions=extensions,
        ).run(execution_id=execution_id, modules=modules)
    except BaseException:
        try:
            bootstrap.close()
        except Exception:
            logging.getLogger(__name__).exception(
                "Execution resource cleanup failed execution_id=%s", execution_id
            )
        raise
    bootstrap.close()
    return result
