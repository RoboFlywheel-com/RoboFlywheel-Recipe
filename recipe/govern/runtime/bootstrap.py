"""Driver-side composition root for runtime, storage, and execution resources."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.run_layout import RunLayout
from recipe.common.sorting import TrainingResources
from recipe.common.storage import (
    CacheMode,
    OutputRouter,
    PublicationMode,
    StorageFactory,
    StoragePlan,
    StorageProfile,
    StorageProviderRegistry,
    StoreSet,
    apply_runtime_storage_overrides,
    bind_storage_profile_dataset_inputs,
    create_default_storage_registry,
    restore_frozen_source_profiles,
)
from recipe.govern.runtime.context import (
    EffectiveValueSource,
    RuntimeContext,
    RuntimeContextCompiler,
    RuntimeOverrides,
    RuntimePlan,
    compile_runtime_plan,
)
from recipe.govern.runtime.driver_paths import ensure_driver_paths

if TYPE_CHECKING:
    from recipe.common.storage import CredentialResolver
    from recipe.deployment import DeploymentProfile
    from recipe.executor.cluster import ClusterClient
    from recipe.executor.ray_data import RayDataExecutor


@dataclass(frozen=True, slots=True)
class RuntimeBootstrap:
    """One bound runtime plan plus the live resources created by the composition root."""

    context: RuntimeContext
    storage_plan: StoragePlan
    stores: StoreSet | None
    output_router: OutputRouter | None
    cluster_client: ClusterClient
    executor: RayDataExecutor
    storage_registry: StorageProviderRegistry | None = None
    training_resources: TrainingResources = field(default_factory=TrainingResources)


def build_deployment_stores(
    profile: StorageProfile,
    *,
    registry: StorageProviderRegistry,
    credentials: CredentialResolver | None,
    dataset_input_uris: Iterable[str],
    source_revisions: Mapping[str, str] | None = None,
    frozen_storage: StorageProfile | None = None,
) -> StoreSet:
    """Bind Recipe inputs and create the same StoreSet for Runtime and Execution."""

    bound = bind_storage_profile_dataset_inputs(profile, dataset_input_uris, source_revisions)
    if frozen_storage is not None:
        bound = restore_frozen_source_profiles(bound, frozen_storage, registry)
    return StorageFactory(registry, credentials=credentials).build(bound)


def verify_store_qualifications(stores: StoreSet, plan: StoragePlan) -> None:
    """Check deployment-supplied Store capability receipts before execution."""

    profile = stores.profile
    if profile is None:
        return
    for name, store_profile in profile.stores.items():
        qualification = store_profile.qualification
        if qualification is None:
            continue
        qualification.receipt.validate(
            plan.stores[name],
            required_probes=qualification.required_probes,
            max_age_seconds=qualification.max_age_seconds,
        )


@dataclass(frozen=True, slots=True)
class RuntimeInitialization:
    """Constructor result shared by single-pass and multi-pass runtimes."""

    runtime_plan: RuntimePlan
    runtime_context: RuntimeContext | None
    storage_plan: StoragePlan
    stores: StoreSet | None
    output_router: OutputRouter | None
    cluster_client: ClusterClient
    executor: RayDataExecutor


def initialize_runtime(
    *,
    environment: Mapping[str, str] | None,
    runtime_plan: RuntimePlan | None,
    runtime_context: RuntimeContext | None,
    runtime_bootstrap: RuntimeBootstrap | None,
    stores: StoreSet | None,
    cluster_client: ClusterClient | None,
    executor: RayDataExecutor | None,
) -> RuntimeInitialization:
    """Reconcile constructor inputs once for both core Runtime implementations."""

    if runtime_bootstrap is not None:
        if any(
            value is not None
            for value in (
                environment,
                runtime_plan,
                runtime_context,
                stores,
                cluster_client,
                executor,
            )
        ):
            raise ValueError("runtime_bootstrap cannot be combined with runtime dependencies")
        return RuntimeInitialization(
            runtime_plan=runtime_bootstrap.context.plan,
            runtime_context=runtime_bootstrap.context,
            storage_plan=runtime_bootstrap.storage_plan,
            stores=runtime_bootstrap.stores,
            output_router=runtime_bootstrap.output_router,
            cluster_client=runtime_bootstrap.cluster_client,
            executor=runtime_bootstrap.executor,
        )
    if runtime_context is not None and (runtime_plan is not None or environment is not None):
        raise ValueError("runtime_context cannot be combined with runtime_plan or environment")
    if runtime_plan is not None and environment is not None:
        raise ValueError("runtime_plan and environment are mutually exclusive")

    from recipe.executor.cluster import ClusterClient
    from recipe.executor.ray_data import RayDataExecutor

    plan = (
        runtime_context.plan
        if runtime_context is not None
        else runtime_plan or compile_runtime_plan(environment)
    )
    compiled_stores = stores
    return RuntimeInitialization(
        runtime_plan=plan,
        runtime_context=runtime_context,
        storage_plan=StoragePlan.from_stores(
            compiled_stores, source="caller" if stores is not None else "default"
        ),
        stores=compiled_stores,
        output_router=None if compiled_stores is None else OutputRouter(compiled_stores),
        cluster_client=cluster_client or ClusterClient(),
        executor=executor or RayDataExecutor(),
    )


class RuntimeBootstrapCompiler:
    """Interpret process/deployment inputs once and return one Driver bootstrap."""

    def __init__(
        self,
        environment: Mapping[str, str] | None = None,
        *,
        runtime_bootstrap: RuntimeBootstrap | None = None,
        runtime_context: RuntimeContext | None = None,
        runtime_plan: RuntimePlan | None = None,
        runtime_overrides: RuntimeOverrides | None = None,
        default_root: str | Path | None = None,
        deployment: DeploymentProfile | None = None,
        credentials: CredentialResolver | None = None,
        storage_registry: StorageProviderRegistry | None = None,
        cache_mode: str | None = None,
        publication_mode: PublicationMode | str | None = None,
        publication_root: str | Path | None = None,
        dataset_input_uris: Iterable[str] | None = None,
        source_revisions: Mapping[str, str] | None = None,
        stores: StoreSet | None = None,
        output_router: OutputRouter | None = None,
        cluster_client: ClusterClient | None = None,
        executor: RayDataExecutor | None = None,
        exclusive_gpu: bool = False,
        gpu_device_memory_gb: float | None = None,
    ) -> None:
        if runtime_bootstrap is not None and any(
            value is not None
            for value in (
                runtime_context,
                runtime_plan,
                deployment,
                stores,
                output_router,
                cluster_client,
                executor,
            )
        ):
            raise ValueError("runtime_bootstrap cannot be combined with precompiled runtime inputs")
        if runtime_context is not None and runtime_plan is not None:
            raise ValueError("runtime_context and runtime_plan are mutually exclusive")
        if (runtime_context is not None or runtime_plan is not None) and (
            runtime_overrides is not None or default_root is not None
        ):
            raise ValueError(
                "runtime_context/runtime_plan cannot be combined with "
                "runtime_overrides or default_root"
            )
        if deployment is not None and stores is not None and deployment.storage != stores.profile:
            raise ValueError("borrowed stores must match deployment.storage")
        self._environment = dict(os.environ if environment is None else environment)
        self._runtime_bootstrap = runtime_bootstrap
        self._runtime_context = runtime_context
        self._runtime_plan = runtime_plan
        self._runtime_overrides = runtime_overrides
        self._default_root = default_root
        self._deployment = deployment
        self._credentials = credentials
        inherited_registry = (
            None if runtime_bootstrap is None else runtime_bootstrap.storage_registry
        )
        if (
            storage_registry is not None
            and inherited_registry is not None
            and storage_registry is not inherited_registry
        ):
            raise ValueError("runtime_bootstrap cannot use a different storage registry")
        self._storage_registry = (
            storage_registry
            or inherited_registry
            or (stores.registry if stores is not None else None)
            or create_default_storage_registry()
        ).freeze()
        self._cache_mode = None if cache_mode is None else CacheMode(cache_mode)
        self._publication_mode = (
            None if publication_mode is None else PublicationMode(publication_mode)
        )
        self._publication_root = publication_root
        if isinstance(dataset_input_uris, str):
            raise TypeError("dataset_input_uris must be an iterable of URI strings")
        self._dataset_input_uris = None if dataset_input_uris is None else tuple(dataset_input_uris)
        self._source_revisions = source_revisions
        self._stores = stores
        self._output_router = output_router
        self._cluster_client = cluster_client
        self._executor = executor
        self._exclusive_gpu = exclusive_gpu
        if gpu_device_memory_gb is not None and (
            isinstance(gpu_device_memory_gb, bool)
            or not isinstance(gpu_device_memory_gb, (int, float))
            or not math.isfinite(gpu_device_memory_gb)
            or gpu_device_memory_gb <= 0
        ):
            raise ValueError("gpu_device_memory_gb must be positive and finite")
        if exclusive_gpu and gpu_device_memory_gb is not None:
            raise ConfigurationError(
                "exclusive_gpu and gpu_device_memory_gb are mutually exclusive"
            )
        self._gpu_device_memory_gb = gpu_device_memory_gb

    @property
    def _has_storage_overrides(self) -> bool:
        return any(
            value is not None
            for value in (self._cache_mode, self._publication_mode, self._publication_root)
        )

    def compile(self, run_id: str | None, *, generate: bool) -> RuntimeBootstrap:
        from recipe.deployment.checkpoint import validate_retired_runtime_environment

        validate_retired_runtime_environment(self._environment)
        previous = self._runtime_bootstrap
        context = None if previous is None else previous.context
        if context is None:
            context = self._runtime_context
        if context is None:
            plan = self._runtime_plan
            compile_deployment_policy = plan is None
            if (
                plan is None
                and self._deployment is not None
                and self._deployment.runtime is not None
            ):
                configured_run_id = self._environment.get("EC_JOB_ID")
                if configured_run_id is not None and not configured_run_id.strip():
                    raise ConfigurationError("EC_JOB_ID must not be empty")
                plan = self._deployment.runtime.to_runtime_plan(configured_run_id=configured_run_id)
            if plan is None:
                plan = RuntimeContextCompiler(
                    self._environment,
                    overrides=self._runtime_overrides,
                    default_root=self._default_root,
                ).compile()
            if compile_deployment_policy and self._deployment is not None:
                ratio = self._deployment.max_failed_episode_ratio
                if ratio is not None:
                    plan = replace(
                        plan,
                        max_failed_episode_ratio=ratio,
                        value_sources={
                            **plan.value_sources,
                            "max_failed_episode_ratio": EffectiveValueSource(
                                "execution.compiler", "deployment"
                            ),
                        },
                    )
            context = plan.bind(run_id, generate=generate)
        elif run_id is not None and context.run_id != run_id:
            raise ConfigurationError("runtime_context run_id differs from requested run_id")

        stores, storage_source = self._compile_stores(context, previous)
        try:
            cache_root = (
                None
                if stores is None or stores.profile is None or stores.profile.cache is None
                else stores.profile.cache.local_root
            )
            ensure_driver_paths(context, cache_root=cache_root)
            cluster_client, executor = self._compile_execution_resources(context, previous)
            storage_plan = (
                previous.storage_plan
                if previous is not None and stores is previous.stores
                else StoragePlan.from_stores(stores, source=storage_source)
            )
            if stores is not None:
                verify_store_qualifications(stores, storage_plan)
            output_router: OutputRouter | None
            if self._output_router is not None:
                if stores is None:
                    raise ConfigurationError("output_router requires stores")
                if self._output_router.stores is not stores:
                    raise ValueError("output_router must use the compiled StoreSet")
                output_router = self._output_router
            elif previous is not None and stores is previous.stores:
                output_router = previous.output_router
            else:
                output_router = None if stores is None else OutputRouter(stores)
            return RuntimeBootstrap(
                context=context,
                storage_plan=storage_plan,
                stores=stores,
                output_router=output_router,
                cluster_client=cluster_client,
                executor=executor,
                storage_registry=self._storage_registry,
                training_resources=(
                    self._deployment.training
                    if self._deployment is not None
                    else previous.training_resources
                    if previous is not None
                    else TrainingResources()
                ),
            )
        except BaseException:
            if (
                stores is not None
                and self._stores is None
                and (previous is None or stores is not previous.stores)
            ):
                try:
                    stores.close()
                except Exception:
                    import logging

                    logging.getLogger(__name__).exception(
                        "Runtime bootstrap cleanup failed run_id=%s", context.run_id
                    )
            raise

    def _compile_stores(
        self,
        context: RuntimeContext,
        previous: RuntimeBootstrap | None,
    ) -> tuple[StoreSet | None, str]:
        if self._stores is not None:
            if self._credentials is not None:
                raise ConfigurationError("credentials cannot be combined with prebuilt stores")
            if self._has_storage_overrides:
                raise ConfigurationError(
                    "storage overrides cannot be combined with prebuilt stores"
                )
            return self._stores, "caller"

        deployment = self._deployment
        if deployment is None:
            if self._credentials is not None:
                raise ConfigurationError("credentials require deployment.storage")
            if self._has_storage_overrides:
                raise ConfigurationError("storage overrides require deployment.storage")
            if previous is None:
                return None, "default"
            return previous.stores, previous.storage_plan.source
        if deployment.storage is None:
            if self._credentials is not None:
                raise ConfigurationError("credentials require deployment.storage")
            if self._has_storage_overrides:
                raise ConfigurationError("storage overrides require deployment.storage")
            return None, "deployment"

        profile = apply_runtime_storage_overrides(
            deployment.storage,
            cache_mode=self._cache_mode,
            publication_mode=self._publication_mode,
            publication_root=self._publication_root,
        )
        if self._dataset_input_uris is None:
            stores = StorageFactory(
                self._storage_registry,
                credentials=self._credentials,
            ).build(profile)
        else:
            frozen_storage = None
            if profile.sources and context.layout.deployment_file.is_file():
                from recipe.deployment.configuration import load_effective_deployment

                previous_deployment = load_effective_deployment(context.layout.deployment_file)
                frozen_storage = previous_deployment.storage
                if frozen_storage is None:
                    raise ConfigurationError("Run recovery has no frozen storage profile")
            stores = build_deployment_stores(
                profile,
                registry=self._storage_registry,
                credentials=self._credentials,
                dataset_input_uris=self._dataset_input_uris,
                source_revisions=self._source_revisions,
                frozen_storage=frozen_storage,
            )
        source = "deployment+override" if self._has_storage_overrides else "deployment"
        return stores, source

    def _compile_execution_resources(
        self,
        context: RuntimeContext,
        previous: RuntimeBootstrap | None,
    ) -> tuple[ClusterClient, RayDataExecutor]:
        if self._cluster_client is not None and self._executor is not None:
            return self._cluster_client, self._executor

        from recipe.executor.cluster import ClusterClient
        from recipe.executor.ray_data import (
            ExclusiveGpuAllocationResolver,
            FixedGpuCapacityResolver,
            RayDataExecutor,
        )

        deployment = self._deployment
        cluster_client = self._cluster_client or (
            None if previous is None else previous.cluster_client
        )
        executor = self._executor or (None if previous is None else previous.executor)
        if cluster_client is None:
            cluster_client = (
                ClusterClient()
                if deployment is None
                else ClusterClient(
                    object_spilling_directory=deployment.memory.ray_spill_directory,
                )
            )
        if executor is None:
            gpu_resolver = (
                ExclusiveGpuAllocationResolver()
                if self._exclusive_gpu
                else FixedGpuCapacityResolver(self._gpu_device_memory_gb)
                if self._gpu_device_memory_gb is not None
                else None
            )
            driver_scratch_root = (
                context.plan.effective_driver_work_root / "runs" / context.run_id / "scratch"
            )
            executor = (
                RayDataExecutor(
                    gpu_allocation_resolver=gpu_resolver,
                    driver_scratch_root=driver_scratch_root,
                )
                if deployment is None
                else RayDataExecutor(
                    memory_profile=deployment.memory,
                    ray_data_profile=deployment.ray_data,
                    oom_flow_path=context.layout.oom_flow_file,
                    driver_scratch_root=RunLayout(
                        context.plan.effective_driver_work_root, context.run_id
                    ).scratch_directory,
                    gpu_allocation_resolver=gpu_resolver,
                )
            )
        return cluster_client, executor
