"""Implementation of the bounded ``recipe-repro`` console command."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core.errors import ConfigurationError, CuratorError
from recipe.common.core.layout import package_root
from recipe.common.observability.evidence.incidents.models import LoadEvidence
from recipe.executor.flow_control import (
    ActorPoolMode,
    ActorPoolProfile,
    RayDataExecutionProfile,
    StageFlowOverride,
)
from recipe.govern.governance.errors import GovernanceSchemaError
from recipe.govern.governance.schema import validate_governance_run_id
from recipe.govern.observability.evidence.runtime import (
    build_run_evidence_manifest,
    runtime_deployment_profile,
)
from recipe.govern.observability.reproduction.drift import (
    ReproductionPreflightReport,
    compare_reproduction_environment,
)
from recipe.govern.observability.reproduction.manifest import load_repro_manifest
from recipe.govern.observability.reproduction.models import ReproManifest
from recipe.govern.observability.reproduction.runtime import EpisodeReplaySelection
from recipe.govern.pipeline.planning import ExecutionPlan, compile_execution_plan
from recipe.govern.registry import create_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.stage_extensions import ExtensionSet

if TYPE_CHECKING:
    from recipe.common.core.registry import ComponentRegistry
    from recipe.common.core.tasks import DatasetTaskPlan
    from recipe.common.storage import StoreSet
    from recipe.executor.cluster import ClusterClient
    from recipe.executor.ray_data import RayDataExecutor
    from recipe.govern.pipeline.runtime import RuntimeResult
    from recipe.govern.runtime import RuntimePlan


class ReproductionTimeoutError(CuratorError):
    """Raised when a bounded reproduction exceeds its manifest wall-time limit."""


@dataclass(frozen=True, slots=True)
class ReproductionRuntimeDependencies:
    cluster_client: ClusterClient
    executor: RayDataExecutor
    stores: StoreSet | None
    runtime_plan: RuntimePlan | None = None


@dataclass(frozen=True, slots=True)
class PreparedReproduction:
    manifest: ReproManifest
    recipe: GovernSpec
    selection: EpisodeReplaySelection
    run_id: str
    governance_scratch_root: str | None
    dependencies: ReproductionRuntimeDependencies
    report: ReproductionPreflightReport
    extensions: ExtensionSet = ExtensionSet()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay an exact bounded Episode allowlist from a ReproManifest"
    )
    parser.add_argument("--manifest", required=True, help="path to repro-manifest.json")
    parser.add_argument("--run-id", required=True, help="new Run correlation ID for this replay")
    parser.add_argument("--deployment", help="deployment YAML containing execution policy")
    parser.add_argument(
        "--extension-root",
        help="original Execution directory containing frozen external Stage bundles",
    )
    parser.add_argument(
        "--governance-scratch-root",
        help="Driver-local scratch directory used to build Governance run files",
    )
    parser.add_argument(
        "--credentials-file",
        help="user-owned TOML credential file; defaults to ROBOFLYWHEEL_CREDENTIALS_FILE",
    )
    parser.add_argument("--json", action="store_true", help="emit the preflight report as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prepared = prepare_reproduction(
            manifest_path=args.manifest,
            run_id=args.run_id,
            deployment_path=args.deployment,
            governance_scratch_root=args.governance_scratch_root,
            credentials_path=(
                args.credentials_file or os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
            ),
            environment=os.environ,
            extension_root=args.extension_root,
        )
        _print_preflight(prepared.report, as_json=args.json)
        result = execute_prepared_reproduction(prepared, environment=os.environ)
    except ReproductionTimeoutError as error:
        print(f"ERROR recipe-repro: {error}", file=sys.stderr)
        return 124
    except Exception as error:
        print(f"ERROR recipe-repro: {error}", file=sys.stderr)
        return 1

    print(f"replay_run_id={result.run_id}")
    print(f"plan_fingerprint={result.plan.fingerprint}")
    print(f"episodes={result.output.total_episodes}")
    return 0


def prepare_reproduction(
    *,
    manifest_path: str | Path,
    run_id: str,
    deployment_path: str | None,
    governance_scratch_root: str | None,
    credentials_path: str | None,
    environment: Mapping[str, str],
    extension_root: str | Path | None = None,
) -> PreparedReproduction:
    """Validate inputs and compute all drift before any execution cluster is started."""

    manifest = load_repro_manifest(Path(manifest_path))
    selection = EpisodeReplaySelection.from_manifest(manifest)
    replay_run_id = _validate_replay_run_id(run_id, original_run_id=manifest.original_run_id)
    if manifest.canonical_recipe is None:  # defended by the versioned model as well
        raise ConfigurationError("reproduction manifest does not contain canonical_recipe")
    recipe = GovernSpec.from_dict(manifest.canonical_recipe)
    from recipe.execution_extensions import extensions_for_run

    extensions = (
        ExtensionSet()
        if extension_root is None
        else extensions_for_run(Path(extension_root), manifest.original_run_id)
    )
    registry = create_registry(extensions)
    dependencies = _build_runtime_dependencies(
        run_id=replay_run_id,
        deployment_path=deployment_path,
        credentials_path=credentials_path,
        max_parallelism=manifest.safety_limits.max_parallelism,
        environment=environment,
    )
    plan, dataset_plans = _compile_and_validate_replay(
        recipe=recipe,
        registry=registry,
        executor=dependencies.executor,
        selection=selection,
        allow_gpu=manifest.safety_limits.allow_gpu,
        max_parallelism=manifest.safety_limits.max_parallelism,
        max_failed_episode_ratio=(
            None
            if dependencies.runtime_plan is None
            else dependencies.runtime_plan.max_failed_episode_ratio
        ),
    )
    host_cpu_count = os.cpu_count()
    current = build_run_evidence_manifest(
        run_id=replay_run_id,
        started_at=manifest.created_at,
        source_root=package_root(),
        deployment_profile=runtime_deployment_profile(
            cluster_client=dependencies.cluster_client,
            executor=dependencies.executor,
        ),
        cpu_count=(
            float(dependencies.cluster_client.num_cpus)
            if dependencies.cluster_client.num_cpus is not None
            else (None if host_cpu_count is None else float(host_cpu_count))
        ),
        object_store_memory_bytes=dependencies.cluster_client.object_store_memory_bytes,
        plan=plan,
        dataset_plans=dataset_plans,
    )
    current_load = _current_load_evidence(
        manifest=manifest,
        plan=plan,
        profile=dependencies.executor.ray_data_profile,
    )
    report = compare_reproduction_environment(
        manifest=manifest,
        replay_run_id=replay_run_id,
        current=current,
        current_load=current_load,
        content_replay_ready=True,
    )
    return PreparedReproduction(
        manifest=manifest,
        recipe=recipe,
        selection=selection,
        run_id=replay_run_id,
        governance_scratch_root=governance_scratch_root,
        dependencies=dependencies,
        report=report,
        extensions=extensions,
    )


def execute_prepared_reproduction(
    prepared: PreparedReproduction,
    *,
    environment: Mapping[str, str],
) -> RuntimeResult:
    """Run the exact replay selection under the manifest's hard wall-time limit."""

    from recipe.govern.pipeline.runtime import Runtime, RuntimeResult

    runtime = Runtime(
        registry=create_registry(prepared.extensions),
        cluster_client=prepared.dependencies.cluster_client,
        executor=prepared.dependencies.executor,
        **(
            {"environment": environment}
            if prepared.dependencies.runtime_plan is None
            else {"runtime_plan": prepared.dependencies.runtime_plan}
        ),
        stores=prepared.dependencies.stores,
        governance_scratch_root=prepared.governance_scratch_root,
    )
    limit = prepared.manifest.safety_limits.max_wall_time_seconds
    with _wall_time_limit(limit):
        result = runtime.run(
            prepared.recipe,
            run_id=prepared.run_id,
            replay_selection=prepared.selection,
        )
    if not isinstance(result, RuntimeResult):
        raise ConfigurationError("diagnostic replay unexpectedly returned a multi-pass result")
    return result


def _build_runtime_dependencies(
    *,
    run_id: str,
    deployment_path: str | None,
    credentials_path: str | None,
    max_parallelism: int,
    environment: Mapping[str, str],
) -> ReproductionRuntimeDependencies:
    from recipe.common.storage import (
        StorageFactory,
        TomlCredentialResolver,
        create_default_storage_registry,
    )
    from recipe.deployment import default_oom_flow_path, load_deployment_profile
    from recipe.executor.cluster import ClusterClient
    from recipe.executor.memory import ExecutionMemoryProfile
    from recipe.executor.ray_data import RayDataExecutor

    if credentials_path is not None and deployment_path is None:
        raise ConfigurationError("--credentials-file requires --deployment")

    stores = None
    memory = ExecutionMemoryProfile()
    profile = RayDataExecutionProfile()
    oom_flow_path = None
    runtime_plan = None
    if deployment_path is not None:
        deployment = load_deployment_profile(deployment_path)
        from recipe.govern.runtime import compile_runtime_plan

        runtime_plan = replace(
            compile_runtime_plan(environment),
            max_failed_episode_ratio=deployment.max_failed_episode_ratio,
        )
        memory = deployment.memory
        profile = deployment.ray_data
        credentials = None if credentials_path is None else TomlCredentialResolver(credentials_path)
        if deployment.storage is not None:
            stores = StorageFactory(
                create_default_storage_registry(), credentials=credentials
            ).build(deployment.storage)
        elif credentials is not None:
            raise ConfigurationError("--credentials-file requires deployment.storage")
        oom_flow_path = default_oom_flow_path(
            environment.get("EC_RUN_DIR", Path.cwd()),
            run_id=run_id,
        )

    bounded_profile = _bounded_replay_profile(profile, max_parallelism=max_parallelism)
    cluster_client = ClusterClient(
        object_spilling_directory=memory.ray_spill_directory,
    )
    executor = RayDataExecutor(
        memory_profile=memory,
        ray_data_profile=bounded_profile,
        oom_flow_path=oom_flow_path,
    )
    return ReproductionRuntimeDependencies(cluster_client, executor, stores, runtime_plan)


def _compile_and_validate_replay(
    *,
    recipe: GovernSpec,
    registry: ComponentRegistry,
    executor: RayDataExecutor,
    selection: EpisodeReplaySelection,
    allow_gpu: bool,
    max_parallelism: int,
    max_failed_episode_ratio: float | None = None,
) -> tuple[ExecutionPlan, tuple[DatasetTaskPlan, ...]]:
    components = recipe.bind(registry)
    pipeline = components.compile_stage_inventory(name=recipe.name)
    plan = compile_execution_plan(
        recipe=recipe,
        components=components,
        pipeline=pipeline,
        enable_auto_fusion=executor.enable_auto_fusion,
        max_failed_episode_ratio=max_failed_episode_ratio,
    )
    if plan.is_multi_pass:
        raise ConfigurationError("diagnostic replay currently supports only single-pass Recipes")
    if not allow_gpu and any(
        stage.gpus > 0 or stage.gpu_memory_gb is not None for stage in plan.stages
    ):
        raise ConfigurationError("reproduction manifest safety limits do not permit GPU execution")
    executor.ray_data_profile.validate_stage_overrides(plan.pipeline.stages)
    _validate_parallelism_bound(
        profile=executor.ray_data_profile,
        maximum=max_parallelism,
    )
    if not isinstance(components.reader, LeRobotReader):
        raise ConfigurationError("diagnostic replay currently requires LeRobotReader")
    dataset_plans = components.reader.build_task_plans()
    selection.select_dataset_plans(dataset_plans)
    return plan, dataset_plans


def _bounded_replay_profile(
    profile: RayDataExecutionProfile,
    *,
    max_parallelism: int,
) -> RayDataExecutionProfile:
    """Return a profile whose every configured Task/Actor pool is hard-capped."""

    if (
        not isinstance(max_parallelism, int)
        or isinstance(max_parallelism, bool)
        or max_parallelism <= 0
    ):
        raise ValueError("max_parallelism must be a positive integer")
    overrides = {
        name: StageFlowOverride(
            task_pool_max_workers=(
                None
                if override.actor_pool is not None
                else min(override.task_pool_max_workers or max_parallelism, max_parallelism)
            ),
            actor_pool=(
                None
                if override.actor_pool is None
                else _bounded_actor_pool(override.actor_pool, max_parallelism)
            ),
            task_max_calls=override.task_max_calls,
            task_batch_size=override.task_batch_size,
        )
        for name, override in profile.stage_overrides.items()
    }
    return replace(
        profile,
        task_pool_max_workers=min(
            profile.task_pool_max_workers or max_parallelism,
            max_parallelism,
        ),
        actor_pool=_bounded_actor_pool(profile.actor_pool, max_parallelism),
        stage_overrides=overrides,
    )


def _bounded_actor_pool(profile: ActorPoolProfile, maximum: int) -> ActorPoolProfile:
    bounded_max = min(profile.max_workers or maximum, maximum)
    if profile.mode is ActorPoolMode.FIXED:
        return ActorPoolProfile.fixed(bounded_max)
    return ActorPoolProfile(
        mode=profile.mode,
        min_workers=min(profile.min_workers, bounded_max),
        initial_workers=min(profile.initial_workers, bounded_max),
        max_workers=bounded_max,
    )


def _profile_parallelism_ceiling(profile: RayDataExecutionProfile) -> int:
    candidates = [profile.task_pool_max_workers, profile.actor_pool.max_workers]
    for override in profile.stage_overrides.values():
        candidates.append(override.task_pool_max_workers)
        if override.actor_pool is not None:
            candidates.append(override.actor_pool.max_workers)
    finite = [value for value in candidates if value is not None]
    if not finite:
        raise ConfigurationError("reproduction execution profile has no finite parallelism cap")
    return max(finite)


def _validate_parallelism_bound(
    *,
    profile: RayDataExecutionProfile,
    maximum: int,
) -> None:
    ceiling = _profile_parallelism_ceiling(profile)
    if ceiling > maximum:
        raise ConfigurationError(
            f"reproduction parallelism {ceiling} exceeds safety limit {maximum}"
        )


def _current_load_evidence(
    *,
    manifest: ReproManifest,
    plan: ExecutionPlan,
    profile: RayDataExecutionProfile,
) -> LoadEvidence:
    target_name = manifest.failure_signature.stage_name
    stage_spec = next((stage for stage in plan.stages if stage.name == target_name), None)
    if stage_spec is None:
        return LoadEvidence(None, None, None, 0, None, None)
    concrete_stage = plan.pipeline.stages[stage_spec.index]
    actor_stage = any(concrete_stage.worker_setup_signature)
    address = profile.configuration_stage_name(concrete_stage)
    override = profile.stage_overrides.get(address, StageFlowOverride())
    if actor_stage:
        actor_pool = override.actor_pool or profile.actor_pool
        parallelism = actor_pool.max_workers
        in_flight = profile.normal_max_tasks_in_flight_per_actor
        actor_pool_size = actor_pool.max_workers
    else:
        parallelism = override.task_pool_max_workers or profile.task_pool_max_workers
        in_flight = None
        actor_pool_size = None
    return LoadEvidence(
        batch_size=override.task_batch_size or stage_spec.batch_size,
        parallelism=parallelism,
        in_flight=in_flight,
        flow_generation=0,
        execution_condition_digest=None,
        actor_pool_size=actor_pool_size,
    )


def _validate_replay_run_id(run_id: str, *, original_run_id: str) -> str:
    try:
        validated = validate_governance_run_id(run_id)
    except GovernanceSchemaError as error:
        raise ConfigurationError(f"invalid replay run_id: {error}") from error
    if validated == original_run_id:
        raise ConfigurationError(
            "diagnostic replay requires a new run_id; refusing to reuse the original run"
        )
    return validated


@contextmanager
def _wall_time_limit(seconds: float) -> Iterator[None]:
    """Interrupt the main-thread Runtime and allow its context managers to clean up."""

    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise ConfigurationError("recipe-repro wall-time enforcement requires POSIX signals")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer[0] > 0:
        raise ConfigurationError("recipe-repro cannot replace an active process alarm")

    def handle_timeout(_signum: int, _frame: Any) -> None:
        raise ReproductionTimeoutError(f"reproduction exceeded max_wall_time_seconds={seconds:g}")

    signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _print_preflight(report: ReproductionPreflightReport, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
        return
    print(f"repro_preflight={report.schema_version}", flush=True)
    print(f"original_run_id={report.original_run_id}", flush=True)
    print(f"replay_run_id={report.replay_run_id}", flush=True)
    for dimension in report.dimensions:
        print(
            f"drift.{dimension.name}.equivalent={str(dimension.equivalent).lower()} "
            f"differences={len(dimension.differences)} "
            f"unavailable={len(dimension.unavailable)}",
            flush=True,
        )
        for difference in dimension.differences:
            print(f"drift.{dimension.name}.{difference.field}=changed", flush=True)
        for field in dimension.unavailable:
            print(f"drift.{dimension.name}.{field}=unavailable", flush=True)
    print(
        f"load_condition_reproduced={str(report.load_condition_reproduced).lower()}",
        flush=True,
    )
    print(
        f"environment_equivalent={str(report.environment_equivalent).lower()}",
        flush=True,
    )
