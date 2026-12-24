"""Lightweight Deployment and Store preparation for a full Recipe."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    OutputRouter,
    StoragePlan,
    StorageProviderRegistry,
    StoreSet,
    TomlCredentialResolver,
    bind_storage_profile_dataset_inputs,
    create_default_storage_registry,
)
from recipe.deployment import DeploymentProfile, load_deployment_profile
from recipe.execution_identity import private_run_id
from recipe.govern.registry import create_registry, dynhamer_runtime_paths_from_environment
from recipe.govern.runtime.bootstrap import build_deployment_stores, verify_store_qualifications
from recipe.govern.spec import GovernSpec
from recipe.schema import Recipe
from recipe.stage_extensions import ExtensionSet


@dataclass(frozen=True, slots=True)
class ExecutionBootstrap:
    deployment: DeploymentProfile
    stores: Mapping[str, StoreSet]
    storage_plans: Mapping[str, StoragePlan]
    output_routers: Mapping[str, OutputRouter]
    run_root: Path
    storage_registry: StorageProviderRegistry
    stage_bindings: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    extensions: ExtensionSet = field(default_factory=ExtensionSet)
    _closed: bool = field(default=False, init=False, compare=False, repr=False)

    def close(self) -> None:
        if self._closed:
            return
        object.__setattr__(self, "_closed", True)
        with ExitStack() as stack:
            for stores in self.stores.values():
                stack.callback(stores.close)

    def deployment_for_govern(self, name: str, recipe: Recipe) -> DeploymentProfile:
        if self.deployment.storage is None:
            raise ConfigurationError("full Recipe requires deployment.storage")
        leaves = dict(recipe.govern)
        if name not in leaves:
            raise ConfigurationError(f"unknown Govern module: {name}")
        prefix = f"govern.{name}/"
        overrides = {
            key: value
            for key, value in self.deployment.ray_data.stage_overrides.items()
            if key.startswith(prefix)
        }
        from recipe.deployment.stage_extensions import StageExtensionsConfig
        from recipe.execution_extensions import module_extension_references

        refs = module_extension_references(recipe, self.extensions).get(f"govern.{name}", [])
        return replace(
            self.deployment,
            runtime=None
            if self.deployment.runtime is None
            else replace(
                self.deployment.runtime,
                stage_extensions=StageExtensionsConfig(bundles=tuple(refs)) if refs else None,
            ),
            ray_data=replace(
                self.deployment.ray_data,
                stage_overrides=overrides,
                validated_module_addresses=frozenset(overrides),
                stage_address_bindings=self.stage_bindings.get(name, {}),
                stage_selector_bindings={
                    selector: address
                    for selector, address in (
                        self.deployment.ray_data.stage_selector_bindings.items()
                    )
                    if address.startswith(prefix)
                },
            ),
            storage=bind_storage_profile_dataset_inputs(
                self.stores[name].profile or self.deployment.storage,
                leaves[name].reader_paths,
                leaves[name].reader_revisions,
            ),
        )


def compile_execution_bootstrap(
    recipe: Recipe,
    deployment_path: str | Path | DeploymentProfile,
    *,
    environment: Mapping[str, str] | None = None,
    storage_registry: StorageProviderRegistry | None = None,
    modules: Sequence[str] | None = None,
    registered_govern: Mapping[str, GovernSpec] | None = None,
    execution_id: str | None = None,
    extensions: ExtensionSet | None = None,
) -> ExecutionBootstrap:
    """Validate static settings and build Stores without creating Ray resources."""

    deployment = (
        deployment_path
        if isinstance(deployment_path, DeploymentProfile)
        else load_deployment_profile(deployment_path)
    )
    if extensions is None:
        from recipe.execution_extensions import prepare_execution_extensions

        config = None if deployment.runtime is None else deployment.runtime.stage_extensions
        files = () if config is None else config.files
        if deployment.runtime is not None and execution_id is not None:
            extensions = prepare_execution_extensions(
                deployment.runtime.run_root / "executions" / execution_id,
                (),
                configured_files=files,
            )
        else:
            extensions = ExtensionSet.from_files(files) if files else ExtensionSet()
    if deployment.runtime is None or deployment.storage is None:
        raise ConfigurationError("full Recipe requires deployment.runtime and deployment.storage")
    if deployment.storage.receipts is None:
        raise ConfigurationError("full Recipe requires storage.receipts.store")
    if recipe.mixes and deployment.storage.manifests is None:
        raise ConfigurationError("Mix requires storage.manifests.store")
    if recipe.training and deployment.storage.training is None:
        raise ConfigurationError("Samples requires storage.training.store")
    runtime_environment = os.environ if environment is None else environment
    registry = create_registry(
        extensions,
        dynhamer_runtime_paths=dynhamer_runtime_paths_from_environment(runtime_environment),
        track4world_model_paths=(
            (
                runtime_environment["EC_TRACK4WORLD_REPO"],
                runtime_environment["EC_TRACK4WORLD_WEIGHTS"],
            )
            if "EC_TRACK4WORLD_REPO" in runtime_environment
            and "EC_TRACK4WORLD_WEIGHTS" in runtime_environment
            else None
        ),
    )
    for _, leaf in recipe.govern:
        leaf.validate_multipass_schedule(registry, deployment.runtime.multipass_schedule)
    from recipe.deployment.model_assets import bind_model_assets_policy

    # Deployment is frozen per Execution, so defaults must not depend on --modules.
    deployment = bind_model_assets_policy(
        deployment, registry, tuple(leaf for _, leaf in recipe.govern)
    )
    # Submission paths are diagnostics; committed code lives in the Execution plan.
    assert deployment.runtime is not None
    deployment = replace(deployment, runtime=replace(deployment.runtime, stage_extensions=None))
    from recipe.govern.stage_inventory import bind_stage_profile, build_stage_inventory

    selected_govern = recipe.select(modules)
    inventory = build_stage_inventory(
        recipe.govern,
        registry,
        selected_govern=frozenset(name for name, _ in selected_govern),
        registered_govern=registered_govern,
    )
    deployment = replace(deployment, ray_data=bind_stage_profile(inventory, deployment.ray_data))
    assert deployment.runtime is not None and deployment.storage is not None
    stage_bindings = {
        name: {
            entry.name: address
            for address, entry in inventory.items()
            if address.startswith(f"govern.{name}/")
        }
        for name, _ in recipe.govern
    }
    selected_mixes = recipe.select_mixes(modules)
    sample_mixes = {spec.use for _, spec in recipe.select_training(modules)}
    selected_mixes = tuple(
        {**dict(selected_mixes), **{n: m for n, m in recipe.mixes if n in sample_mixes}}.items()
    )
    needed = {name for name, _ in selected_govern}
    needed.update(source.use for _, mix in selected_mixes for source in mix.sources)
    selected = tuple(item for item in recipe.govern if item[0] in needed)
    registry_for_stores = (
        create_default_storage_registry() if storage_registry is None else storage_registry.freeze()
    )
    credentials_path = runtime_environment.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
    credentials = None if credentials_path is None else TomlCredentialResolver(credentials_path)
    stores_by_govern: dict[str, StoreSet] = {}
    plans: dict[str, StoragePlan] = {}
    routers: dict[str, OutputRouter] = {}
    try:
        for name, leaf in selected:
            frozen_storage = None
            if execution_id is not None:
                from recipe.common.core.run_layout import RunLayout
                from recipe.deployment.configuration import load_effective_deployment

                path = RunLayout(
                    deployment.runtime.run_root, private_run_id(execution_id, name)
                ).deployment_file
                if path.is_file():
                    frozen_storage = load_effective_deployment(path).storage
                    if frozen_storage is None:
                        raise ConfigurationError("Run recovery has no frozen storage profile")
            stores = build_deployment_stores(
                deployment.storage,
                registry=registry_for_stores,
                credentials=credentials,
                dataset_input_uris=leaf.reader_paths,
                source_revisions=leaf.reader_revisions,
                frozen_storage=frozen_storage,
            )
            stores_by_govern[name] = stores
            plans[name] = StoragePlan.from_stores(stores, source="deployment")
            verify_store_qualifications(stores, plans[name])
            routers[name] = OutputRouter(stores)
        return ExecutionBootstrap(
            deployment=deployment,
            stores=stores_by_govern,
            storage_plans=plans,
            output_routers=routers,
            run_root=deployment.runtime.run_root,
            storage_registry=registry_for_stores,
            stage_bindings=stage_bindings,
            extensions=extensions,
        )
    except BaseException:
        for name, stores in stores_by_govern.items():
            try:
                stores.close()
            except Exception:
                logging.getLogger(__name__).exception(
                    "Execution bootstrap cleanup failed module=govern.%s execution_id=%s",
                    name,
                    execution_id,
                )
        raise
