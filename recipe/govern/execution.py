"""Prepare and execute one Govern with explicit resource ownership."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability import RunControlPaths
from recipe.common.storage import (
    CacheMode,
    OutputRouter,
    PublicationMode,
    StorageProviderRegistry,
    StoreSet,
    TomlCredentialResolver,
    bind_storage_profile_dataset_inputs,
    configuration_sources,
    create_default_storage_registry,
)
from recipe.deployment import (
    DeploymentProfile,
    RuntimeDeploymentProfile,
    load_deployment_profile,
    write_deployment_profile,
)
from recipe.govern.loader import load_govern_recipe
from recipe.govern.operator_resources import OperatorResources
from recipe.govern.registry import create_registry, dynhamer_runtime_paths_from_environment
from recipe.govern.runtime import (
    RuntimeBootstrap,
    RuntimeBootstrapCompiler,
    RuntimeContext,
    RuntimePlan,
    compile_runtime_plan,
)
from recipe.govern.spec import BoundGovernComponents, ComponentSpec, GovernSpec
from recipe.stage_extensions import ExtensionSet

if TYPE_CHECKING:
    from recipe.common.core.registry import ComponentRegistry
    from recipe.govern.pipeline.multipass.runtime import MultiPassRuntimeResult
    from recipe.govern.pipeline.runtime import RuntimeResult


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunRequest:
    """One normalized application-level execution request."""

    recipe: str | Path | GovernSpec
    deployment: str | Path | DeploymentProfile | None
    run_id: str | None = None
    recipe_overrides: tuple[str, ...] = ()
    credentials_path: str | Path | None = None
    cache_mode: str | None = None
    publication_mode: PublicationMode | str | None = None
    publication_root: str | Path | None = None
    reset_stale_cache_occupancy: bool = False
    governance_scratch_root: str | Path | None = None
    runtime_plan: RuntimePlan | None = None
    runtime_context: RuntimeContext | None = None
    default_root: str | Path | None = None
    exclusive_gpu: bool = False
    gpu_device_memory_gb: float | None = None
    extensions: ExtensionSet | None = None
    extension_root: Path | None = None
    result_consumer: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "recipe_overrides", tuple(self.recipe_overrides))
        if self.reset_stale_cache_occupancy:
            raise ConfigurationError("ADR 0047 retired reset_stale_cache_occupancy")
        if self.cache_mode is not None:
            try:
                object.__setattr__(self, "cache_mode", CacheMode(self.cache_mode).value)
            except ValueError as error:
                raise ConfigurationError(f"invalid cache_mode: {self.cache_mode!r}") from error
        if self.publication_mode is not None:
            try:
                publication_mode = PublicationMode(self.publication_mode)
            except ValueError as error:
                raise ConfigurationError(
                    f"invalid publication_mode: {self.publication_mode!r}"
                ) from error
            object.__setattr__(self, "publication_mode", publication_mode)
        if self.runtime_plan is not None and self.runtime_context is not None:
            raise ValueError("runtime_context and runtime_plan are mutually exclusive")
        if not isinstance(self.exclusive_gpu, bool):
            raise TypeError("exclusive_gpu must be a boolean")
        if self.gpu_device_memory_gb is not None and (
            isinstance(self.gpu_device_memory_gb, bool)
            or not isinstance(self.gpu_device_memory_gb, (int, float))
            or not math.isfinite(self.gpu_device_memory_gb)
            or self.gpu_device_memory_gb <= 0
        ):
            raise ValueError("gpu_device_memory_gb must be positive and finite")
        if self.exclusive_gpu and self.gpu_device_memory_gb is not None:
            raise ConfigurationError(
                "exclusive_gpu and gpu_device_memory_gb are mutually exclusive"
            )


@dataclass(slots=True)
class PreparedGovern:
    """Validated Recipe and bound runtime dependencies ready for execution."""

    recipe: GovernSpec
    registry: ComponentRegistry
    components: BoundGovernComponents
    runtime_bootstrap: RuntimeBootstrap
    run_id: str
    status_file: Path
    log_file: Path
    governance_scratch_root: Path
    owns_stores: bool
    result_consumer: str | None = None
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.owns_stores and self.runtime_bootstrap.stores is not None:
                self.runtime_bootstrap.stores.close()

    @property
    def runtime_context(self) -> RuntimeContext:
        return self.runtime_bootstrap.context


def prepare_govern(
    request: RunRequest,
    *,
    environment: Mapping[str, str],
    storage_registry: StorageProviderRegistry | None = None,
    stores: StoreSet | None = None,
    output_router: OutputRouter | None = None,
) -> PreparedGovern:
    """Validate and bind one request without starting the execution backend."""

    if isinstance(request.recipe, GovernSpec):
        if request.recipe_overrides:
            raise ConfigurationError("recipe_overrides require an author Recipe YAML path")
        recipe = request.recipe
    else:
        recipe = load_govern_recipe(str(request.recipe), request.recipe_overrides)
    effective_storage_registry = (
        storage_registry
        or (None if stores is None else stores.registry)
        or create_default_storage_registry()
    ).freeze()
    deployment = (
        request.deployment
        if isinstance(request.deployment, DeploymentProfile)
        else None
        if request.deployment is None
        else load_deployment_profile(request.deployment)
    )
    model_paths = (
        (environment["EC_TRACK4WORLD_REPO"], environment["EC_TRACK4WORLD_WEIGHTS"])
        if "EC_TRACK4WORLD_REPO" in environment and "EC_TRACK4WORLD_WEIGHTS" in environment
        else None
    )
    extensions = request.extensions
    frozen_extensions = None
    extension_run_root = None
    if request.runtime_context is not None:
        extension_run_root = request.runtime_context.layout.directory
    elif request.run_id is not None and deployment is not None and deployment.runtime is not None:
        from recipe.common.core.run_layout import RunLayout

        extension_run_root = RunLayout(deployment.runtime.run_root, request.run_id).directory
    if extension_run_root is not None and (extension_run_root / "deployment.yaml").is_file():
        from recipe.deployment.configuration import load_effective_deployment

        previous = load_effective_deployment(extension_run_root / "deployment.yaml")
        frozen_extensions = None if previous.runtime is None else previous.runtime.stage_extensions
    if extensions is None:
        config = (
            None
            if deployment is None or deployment.runtime is None
            else deployment.runtime.stage_extensions
        )
        from recipe.execution_context import read_json
        from recipe.execution_extensions import bind_extension_submissions

        frozen = ExtensionSet()
        diagnostics = {}
        if frozen_extensions is not None and extension_run_root is not None:
            frozen = ExtensionSet.load(
                request.extension_root or extension_run_root, frozen_extensions.bundles
            )
            source_path = extension_run_root / "stage-extension-sources.json"
            if source_path.is_file():
                diagnostics = read_json(source_path)
        extensions = bind_extension_submissions(
            frozen, diagnostics, (), configured_files=() if config is None else config.files
        )
    configuration_environment = dict(environment)
    if request.credentials_path is not None:
        configuration_environment["ROBOFLYWHEEL_CREDENTIALS_FILE"] = str(request.credentials_path)
    with configuration_sources(
        None if deployment is None else deployment.storage,
        effective_storage_registry,
        configuration_environment,
        stores=stores,
    ) as source_stores_factory:
        registry = create_registry(
            extensions,
            dedup_verification=None
            if deployment is None or deployment.dedup_verification is None
            else deployment.dedup_verification.to_dict(),
            source_stores_factory=source_stores_factory,
            track4world_model_paths=model_paths,
            dynhamer_runtime_paths=dynhamer_runtime_paths_from_environment(environment),
        )
        schedule = (
            request.runtime_context.plan.multipass_schedule
            if request.runtime_context is not None
            else request.runtime_plan.multipass_schedule
            if request.runtime_plan is not None
            else deployment.runtime.multipass_schedule
            if deployment is not None and deployment.runtime is not None
            else compile_runtime_plan(
                environment, default_root=request.default_root
            ).multipass_schedule
        )
        recipe.validate_multipass_schedule(registry, schedule)
        recipe = recipe.with_component_defaults(
            registry,
            base=None
            if isinstance(request.recipe, GovernSpec)
            else Path(request.recipe).expanduser().resolve(strict=False).parent,
        )
    if deployment is not None:
        from recipe.deployment.model_assets import bind_model_assets_policy

        deployment = bind_model_assets_policy(deployment, registry, (recipe,))
        if deployment.schema_version == "3" and (
            {"max_episodes_per_task", "max_frames_per_task"}.intersection(recipe.reader.parameters)
            or "format" in recipe.writer.parameters
        ):
            raise ConfigurationError(
                "Deployment schema 3 owns reader task packing and writer format; "
                "remove them from Recipe"
            )
        publication = None if deployment.storage is None else deployment.storage.publication
        recipe = recipe.with_execution_settings(
            task_packing=deployment.task_packing,
            governance_format=None if publication is None else publication.governance_format,
        )
    else:
        recipe = recipe.with_execution_settings()
    recipe.validate_registry(registry)
    from recipe.deployment.stage_extensions import StageExtensionsConfig
    from recipe.execution_extensions import govern_extension_names

    refs = extensions.references_for(govern_extension_names(recipe))
    if frozen_extensions is not None and list(frozen_extensions.bundles) != refs:
        raise ConfigurationError(
            "Govern external Stage identity changed; choose a new execution_id/run_id"
        )
    if deployment is not None and deployment.runtime is not None:
        deployment = replace(
            deployment,
            runtime=replace(
                deployment.runtime,
                stage_extensions=StageExtensionsConfig(bundles=tuple(refs)) if refs else None,
            ),
        )

    if request.deployment is None and (
        request.credentials_path is not None
        or request.cache_mode is not None
        or request.publication_mode is not None
        or request.publication_root is not None
    ):
        raise ConfigurationError(
            "--credentials-file, --cache-mode, --publication-mode and --publication-root "
            "require --deployment"
        )
    if (
        deployment is not None
        and deployment.runtime is None
        and request.runtime_plan is None
        and request.runtime_context is None
    ):
        raise ConfigurationError(
            "deployment.runtime.run_root is required; EC_RUN_DIR and local defaults do not "
            "complete a Runtime Deployment"
        )

    credentials_path = request.credentials_path
    if credentials_path is None and deployment is not None:
        credentials_path = environment.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
    credentials = (
        None
        if credentials_path is None or stores is not None
        else TomlCredentialResolver(credentials_path)
    )
    bootstrap = RuntimeBootstrapCompiler(
        environment=environment,
        runtime_context=request.runtime_context,
        runtime_plan=request.runtime_plan,
        default_root=request.default_root,
        deployment=deployment,
        stores=stores,
        output_router=output_router,
        credentials=credentials,
        storage_registry=effective_storage_registry,
        cache_mode=request.cache_mode,
        publication_mode=request.publication_mode,
        publication_root=request.publication_root,
        dataset_input_uris=recipe.reader_paths,
        exclusive_gpu=request.exclusive_gpu,
        gpu_device_memory_gb=request.gpu_device_memory_gb,
        source_revisions=recipe.reader_revisions,
    ).compile(request.run_id, generate=True)
    try:
        context = bootstrap.context
        if refs and request.extension_root is None:
            from recipe.execution_context import write_json

            ExtensionSet(
                tuple(bundle for bundle in extensions.bundles if bundle.reference() in refs)
            ).persist(context.layout.directory)
            write_json(
                context.layout.directory / "stage-extension-sources.json",
                {str(item.path): item.sha256 for item in extensions.sources},
            )
        resources = None
        worker_resources = None
        if deployment is not None and deployment.storage is not None:
            bound_storage = (
                bootstrap.stores.profile
                if bootstrap.stores is not None and bootstrap.stores.profile is not None
                else bind_storage_profile_dataset_inputs(deployment.storage, recipe.reader_paths)
            )
            cache_root = (
                bound_storage.cache.local_root.parent
                if bound_storage.cache is not None
                else deployment.runtime.run_root
                if deployment.runtime is not None
                else Path.cwd()
            )
            resources = OperatorResources(
                replace(deployment, storage=bound_storage).freeze(),
                cache_root / "media-cache",
                effective_storage_registry,
            )
            from recipe.deployment.worker import WorkerOperatorResources

            worker_resources = WorkerOperatorResources(
                replace(deployment, storage=bound_storage).freeze(),
                effective_storage_registry,
                recipe.video_downsample,
            )
        faiss_index_coordinator = None
        reusable_faiss_factory = None
        opensearch_client_factory = None
        if deployment is not None and deployment.opensearch is not None:
            if worker_resources is None:
                raise ConfigurationError("OpenSearch requires an explicit storage deployment")
            from recipe.govern.operator_resources import OpenSearchResources

            opensearch_client_factory = OpenSearchResources(deployment.opensearch, worker_resources)
        if any(
            isinstance(spec, ComponentSpec)
            and spec.type == "video_embedding"
            and spec.parameters.get("output_mode") == "faiss"
            for spec in recipe.pipeline
        ):
            if resources is None:
                raise ConfigurationError(
                    "Faiss output requires an explicit run_id and artifact storage"
                )
            if any(stage.type == "embedding_dedup" for stage in recipe.aggregate):
                from recipe.govern.vector.faiss_ray import FaissIndexCoordinator

                faiss_index_coordinator = FaissIndexCoordinator(
                    run_id=context.run_id,
                    artifact_store_factory=resources.artifact_store,
                )
            else:
                from recipe.govern.operator_resources import ReusableFaissResources

                if worker_resources is None:
                    raise ConfigurationError("reusable Faiss requires worker storage bindings")
                reusable_faiss_factory = ReusableFaissResources(worker_resources)
        from recipe.govern.operator_resources import VectorBackendResources

        registry = create_registry(
            extensions,
            dedup_verification=None
            if deployment is None or deployment.dedup_verification is None
            else deployment.dedup_verification.to_dict(),
            model_assets=None
            if deployment is None or deployment.runtime is None
            else deployment.runtime.model_assets,
            media_accessor_factory=(
                None if worker_resources is None else worker_resources.media_accessor
            ),
            artifact_store_factory=(
                None if worker_resources is None else worker_resources.artifact_store
            ),
            source_stores_factory=(
                None if worker_resources is None else worker_resources.source_stores
            ),
            dataset_root_resolver=None if resources is None else resources.dataset_root,
            dataset_artifact_loader=(
                None if resources is None else resources.materialize_dataset_artifact
            ),
            faiss_index_coordinator=faiss_index_coordinator,
            opensearch_client_factory=opensearch_client_factory,
            reusable_faiss_factory=reusable_faiss_factory,
            vector_backend_factory=VectorBackendResources(
                opensearch=opensearch_client_factory, faiss=reusable_faiss_factory
            ),
            track4world_model_paths=(
                (environment["EC_TRACK4WORLD_REPO"], environment["EC_TRACK4WORLD_WEIGHTS"])
                if "EC_TRACK4WORLD_REPO" in environment and "EC_TRACK4WORLD_WEIGHTS" in environment
                else None
            ),
            dynhamer_runtime_paths=dynhamer_runtime_paths_from_environment(environment),
        )
        components = recipe.bind(registry)
        if deployment is not None:
            effective_storage = (
                deployment.storage
                if bootstrap.stores is None or bootstrap.stores.profile is None
                else bootstrap.stores.profile
            )
            effective_deployment = replace(
                deployment,
                max_failed_episode_ratio=context.plan.max_failed_episode_ratio,
                runtime=replace(
                    RuntimeDeploymentProfile.from_runtime_plan(context.plan),
                    model_assets=None
                    if deployment.runtime is None
                    else deployment.runtime.model_assets,
                    stage_extensions=None
                    if deployment.runtime is None
                    else deployment.runtime.stage_extensions,
                ),
                storage=effective_storage,
            )
            _prepare_local_deployment_directories(effective_deployment)
            _prepare_run_layout_directories(context)
            write_deployment_profile(context.layout.deployment_file, effective_deployment)
        paths = RunControlPaths.from_layout(context.layout)
        scratch_root = (
            context.plan.effective_driver_work_root
            / "runs"
            / context.run_id
            / "scratch"
            / "publish"
            if request.governance_scratch_root is None
            else Path(request.governance_scratch_root).expanduser().resolve(strict=False)
        )
        scratch_parent = (
            context.plan.effective_driver_work_root / "runs" / context.run_id / "scratch"
        )
        if scratch_root != scratch_parent and scratch_parent not in scratch_root.parents:
            raise ConfigurationError(
                "governance_scratch_root must be inside runtime.driver_work_root scratch"
            )
        return PreparedGovern(
            recipe=recipe,
            registry=registry,
            components=components,
            runtime_bootstrap=bootstrap,
            run_id=context.run_id,
            status_file=paths.status_file,
            log_file=paths.driver_log_file,
            governance_scratch_root=scratch_root,
            owns_stores=stores is None,
            result_consumer=request.result_consumer,
        )
    except BaseException:
        if stores is None and bootstrap.stores is not None:
            try:
                bootstrap.stores.close()
            except Exception:
                _LOGGER.exception(
                    "Govern preparation resource cleanup failed run_id=%s", bootstrap.context.run_id
                )
        raise


def _prepare_local_deployment_directories(deployment: DeploymentProfile) -> None:
    runtime = deployment.runtime
    if runtime is None:
        return
    roots = [
        runtime.run_root,
        runtime.plan_store.path,
        runtime.driver_work_root or runtime.run_root,
        runtime.planning_scratch_root or runtime.plan_store.path,
    ]
    if runtime.checkpoint.path is not None:
        roots.append(runtime.checkpoint.path)
    storage = deployment.storage
    if storage is not None:
        if storage.cache is not None:
            roots.append(storage.cache.local_root)
        if storage.catalog is not None:
            roots.append(storage.catalog.local_root)
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)


def _prepare_run_layout_directories(context: RuntimeContext) -> None:
    scratch = context.plan.effective_driver_work_root / "runs" / context.run_id / "scratch"
    (scratch / "publish").mkdir(parents=True, exist_ok=True)
    (scratch / "verify").mkdir(parents=True, exist_ok=True)


def execute_govern(prepared: PreparedGovern) -> RuntimeResult | MultiPassRuntimeResult:
    """Execute a prepared request and release its process-local transfer resources."""

    try:
        result = prepared.recipe.run(
            registry=prepared.registry,
            components=prepared.components,
            run_id=prepared.run_id,
            runtime_bootstrap=prepared.runtime_bootstrap,
            governance_scratch_root=prepared.governance_scratch_root,
            result_consumer=prepared.result_consumer,
        )
    except BaseException:
        try:
            prepared.close()
        except Exception:
            _LOGGER.exception("Govern execution resource cleanup failed run_id=%s", prepared.run_id)
        raise
    prepared.close()
    return result


def run_govern(
    request: RunRequest,
    *,
    environment: Mapping[str, str] | None = None,
    storage_registry: StorageProviderRegistry | None = None,
    stores: StoreSet | None = None,
    output_router: OutputRouter | None = None,
) -> RuntimeResult | MultiPassRuntimeResult:
    """Prepare and execute one application request."""

    effective_environment = os.environ if environment is None else environment
    return execute_govern(
        prepare_govern(
            request,
            environment=effective_environment,
            storage_registry=storage_registry,
            stores=stores,
            output_router=output_router,
        )
    )


__all__ = [
    "PreparedGovern",
    "RunRequest",
    "execute_govern",
    "prepare_govern",
    "run_govern",
]
