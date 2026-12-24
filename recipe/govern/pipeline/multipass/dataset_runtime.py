"""Dataset-scoped orchestration over one sealed plan and the existing segment runners."""

from __future__ import annotations

import heapq
import json
import logging
import threading
import time
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.registry import ComponentKind
from recipe.common.observability import RunPhase
from recipe.common.observability.status.models import MULTIPASS_STAGES, MultiPassStage
from recipe.common.storage import OutputKind, ResolvedOutputPlan, run_bound_store_smoke_checks
from recipe.common.utils.filesystem import fsync_directory
from recipe.executor.host_resources import available_cpu_count
from recipe.executor.ray_data import RayDataExecutor
from recipe.executor.ray_data.run_resources import (
    RunResourceScope,
    close_run_resource_scope,
    create_run_resource_scope,
)
from recipe.govern.checkpoint import (
    RunCheckpointRecord,
    create_run_checkpoint,
    finalize_run_checkpoint,
    load_run_checkpoint,
    validate_run_checkpoint,
)
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.checkpoint.ray_actor import (
    create_or_get_checkpoint_actor,
    shutdown_checkpoint_actor,
)
from recipe.govern.governance import CatalogProjector, CatalogPublisher, GovernancePublisher
from recipe.govern.governance.frame_detections import is_frame_detection_operator
from recipe.govern.pipeline.aggregation import (
    AggregateCheckpoint,
    AggregateInput,
    execute_aggregates,
)
from recipe.govern.pipeline.multipass.converge import ConvergeOperationIdentity, ConvergeRuntime
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeDatasetPublisher,
    ConvergeExecutionContext,
    ConvergePublicationContext,
    cancel_converge_on_error,
    converge_execution_mode,
    publish_converge_dataset,
    requires_shared_write_coordination,
)
from recipe.govern.pipeline.multipass.cooperative import DatasetSessions
from recipe.govern.pipeline.multipass.dataset_completion import (
    cleanup_dataset_payloads,
    commit_dataset_result,
    load_dataset_completion,
    recover_dataset_result,
)
from recipe.govern.pipeline.multipass.inline_provider import (
    InlineEvidenceProvider,
    InlineEvidenceStore,
)
from recipe.govern.pipeline.multipass.models import DecisionOutcome, DecisionRecord, digest_json
from recipe.govern.pipeline.multipass.pass1 import (
    InlineEvidencePass1Runner,
    Pass1RunResult,
    _write_json_atomically,
)
from recipe.govern.pipeline.multipass.pass2 import GovernancePass2Runner
from recipe.govern.pipeline.multipass.provider import (
    ProviderCoverage,
    ProviderManifest,
    ProviderShard,
)
from recipe.govern.pipeline.multipass.stage2_service import Stage2ExecutionService
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.multipass.task_state import TASK_STATE_SCHEMA_VERSION, TaskStateStore
from recipe.govern.pipeline.planning import ConvergeSegment, PipelineSegment
from recipe.govern.pipeline.task_plan_store import TaskPlanSource, TaskPlanStore
from recipe.govern.stages.aggregates import DatasetAggregateStage
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceCollectionWriteResult, GovernanceSidecarWriter

if TYPE_CHECKING:
    from recipe.govern.observability.evidence.runtime import RuntimeEvidenceSession
    from recipe.govern.observability.observer import RunObserver
    from recipe.govern.pipeline.multipass.converge import ConvergeOp
    from recipe.govern.pipeline.multipass.provider import ConvergeInputProvider
    from recipe.govern.pipeline.multipass.runtime import (
        DatasetMultiPassResult,
        MultiPassRuntime,
        MultiPassRuntimeResult,
    )
    from recipe.govern.pipeline.planning import ExecutionPlan
    from recipe.govern.spec import BoundGovernComponents, GovernSpec

_LOGGER = logging.getLogger(__name__)


def prepare_frozen_source(
    root: Path,
    reader: LeRobotReader,
    plan: ExecutionPlan,
    *,
    plan_root: Path | None = None,
    memory_budget_bytes: int = 0,
) -> TaskPlanSource:
    binding_path = root / "multipass-binding.json"
    binding = {
        "schema_version": "dataset-multipass/v2",
        "plan_fingerprint": plan.fingerprint,
        "task_state_schema_version": TASK_STATE_SCHEMA_VERSION,
    }
    if binding_path.exists():
        saved = json.loads(binding_path.read_bytes())
        if (
            not isinstance(saved, dict)
            or saved.get("schema_version") != binding["schema_version"]
            or saved.get("task_state_schema_version") != TASK_STATE_SCHEMA_VERSION
        ):
            raise ConfigurationError(
                "multi-pass Run uses an unsupported Task state format; "
                f"expected {TASK_STATE_SCHEMA_VERSION}; use a new Run"
            )
        if saved != binding:
            raise ConfigurationError("multi-pass Run configuration changed; use a new Run")
    else:
        _write_json_atomically(binding_path, binding)
    task_store = TaskPlanStore(plan_root or root / "task-plan")
    metadata_snapshot = task_store.root / "reader-metadata.json"
    if (task_store.root / "collection.v3.seal.json").exists():
        source = task_store.open_source()
        if source.source_identity is None:
            raise DataInvariantError("multi-pass plan lacks a frozen source identity")
        reader.restore_remote_metadata(
            metadata_snapshot, expected_source_identity=source.source_identity
        )
        if not reader.has_remote_inputs:
            reader.verify_discovery_source_identity(source.source_identity)
        return source
    reader.prepare_remote_metadata(
        snapshot_path=metadata_snapshot, report_path=root / "metadata-preparation.json"
    )
    return task_store.prepare(
        reader.freeze_task_plan(), memory_budget_bytes=memory_budget_bytes, persist=True
    ).source


def _fork_executor(
    executor: RayDataExecutor,
    *,
    resource_scope: RunResourceScope | None = None,
) -> RayDataExecutor:
    scope = (
        resource_scope if resource_scope is not None else getattr(executor, "resource_scope", None)
    )
    if type(executor) is not RayDataExecutor:
        cloned = copy(executor)
        cloned.resource_scope = scope
        return cloned
    return RayDataExecutor(
        gpu_allocation_resolver=executor.gpu_allocation_resolver,
        enable_auto_fusion=executor.enable_auto_fusion,
        memory_profile=executor.memory_profile,
        ray_data_profile=executor.ray_data_profile,
        oom_flow_path=(
            None if executor.oom_flow_controller is None else executor.oom_flow_controller.path
        ),
        driver_scratch_root=executor.driver_scratch_root,
        collect_stage_metrics=executor.collect_stage_metrics,
        metric_sink=executor.metric_sink,
        stage_metric_consumer=executor.stage_metric_consumer,
        resource_scope=scope,
    )


def _task_id(shard: ProviderShard) -> str:
    parts = shard.logical_shard_id.split("-", 3)
    if len(parts) != 4 or parts[0] != "dataset":
        raise DataInvariantError("state Provider shard lacks a frozen Task identity")
    return parts[3]


def _active(state: Mapping[str, Any]) -> bool:
    return state["activity"] == "active" and state["skip_remaining_stage"] is None


def _task_dispositions(state: TaskStateStore, task_id: str) -> dict[int, DecisionOutcome | None]:
    # Retain only per-Task terminal flags; business payloads remain streamed.
    dispositions: dict[int, DecisionOutcome | None] = {}
    for position, item in state.iter_terminal_states(task_id):
        outcomes = {fact["outcome"] for fact in item["governance"]}
        dispositions[position] = (
            None
            if _active(item)
            else DecisionOutcome.FAILED
            if "failed" in outcomes
            else DecisionOutcome.DROP
            if "filtered" in outcomes
            else DecisionOutcome.KEEP
        )
    return dispositions


class _ActiveStateProvider:
    """A computed view; immutable input artifacts remain verified by their original provider."""

    def __init__(self, provider: ConvergeInputProvider, state: TaskStateStore) -> None:
        self.original = provider
        self.state = state
        shards = []
        self.originals = {shard.logical_shard_id: shard for shard in provider.manifest.shards}
        self.active_counts: dict[str, int] = {}
        for shard in provider.manifest.shards:
            observed = count = 0
            for _, item in state.iter_terminal_states(_task_id(shard)):
                observed += 1
                count += _active(item)
            if observed != shard.record_count:
                raise DataInvariantError("first-stage state and evidence coverage differ")
            self.active_counts[shard.logical_shard_id] = count
            if count:
                shards.append(replace(shard, record_count=count))
        count = sum(shard.record_count for shard in shards)
        self._manifest = replace(
            provider.manifest,
            coverage=ProviderCoverage(count, count, 0),
            shards=tuple(shards),
            manifest_digest="",
        )

    @property
    def manifest(self) -> ProviderManifest:
        return self._manifest

    def iter_records(self, shard: ProviderShard) -> Iterator[Mapping[str, object]]:
        if shard not in self.manifest.shards:
            raise DataInvariantError("unknown active-state Provider shard")
        original = self.originals[shard.logical_shard_id]
        if shard.record_count == original.record_count:
            yield from self.original.iter_records(original)
            return
        dispositions = _task_dispositions(self.state, _task_id(original))
        for position, record in enumerate(self.original.iter_records(original)):
            if position not in dispositions:
                raise DataInvariantError("first-stage state misses original Task position")
            if dispositions[position] is None:
                yield record


class _StateAwareConverge:
    def __init__(self, operation: ConvergeOp, state: TaskStateStore) -> None:
        self.operation = operation
        self.state = state
        self.contract = operation.contract
        self.execution_mode = converge_execution_mode(operation)

    def requires_shared_write_coordination(self) -> bool:
        return requires_shared_write_coordination(self.operation)

    def converge(self, provider: ConvergeInputProvider) -> Iterator[DecisionRecord]:
        active = _ActiveStateProvider(provider, self.state)

        def terminal() -> Iterator[DecisionRecord]:
            for shard in provider.manifest.shards:
                if active.active_counts[shard.logical_shard_id] == shard.record_count:
                    continue
                dispositions = _task_dispositions(self.state, _task_id(shard))
                for position, record in enumerate(provider.iter_records(shard)):
                    if position not in dispositions:
                        raise DataInvariantError("first-stage state misses original Task position")
                    decision = dispositions[position]
                    if decision is None:
                        continue
                    yield DecisionRecord(
                        dataset_id=str(record["dataset_id"]),
                        source_order=cast(int, record["source_order"]),
                        episode_uid=str(record["episode_uid"]),
                        decision=decision,
                        reason_code="stage1_terminal_preserved",
                    )

        yield from heapq.merge(
            self.operation.converge(active),
            terminal(),
            key=lambda record: (record.dataset_id, record.source_order, record.episode_uid),
        )


def _initialize_stage2_layout(
    root: Path,
    checkpoint_root: Path,
    *,
    source: TaskPlanSource,
    plan: ExecutionPlan,
    recipe: GovernSpec,
    run_id: str,
) -> tuple[Path | None, RunCheckpointRecord | None]:
    """Keep existing Dataset checkpoints intact; bind new shared headers once."""
    path = root / "stage2-layout.json"
    legacy = any(
        load_run_checkpoint(checkpoint_root / "datasets" / item.dataset_id, run_id=run_id)
        is not None
        for item in source.manifests
    )
    expected = {
        "schema_version": "stage2-checkpoint-layout/v1",
        "run_id": run_id,
        "execution_plan_fingerprint": plan.fingerprint,
        "frozen_plan_fingerprint": source.collection.plan_fingerprint,
    }
    if path.exists():
        raw = json.loads(path.read_bytes())
        layout = raw.pop("layout", None)
        if raw != expected or layout not in {"shared-datasets/v1", "per-dataset/v1"}:
            raise ConfigurationError("Stage 2 checkpoint layout or frozen identity changed")
        shared = layout == "shared-datasets/v1"
        if shared and legacy:
            raise ConfigurationError("shared Stage 2 layout conflicts with per-Dataset checkpoints")
    else:
        shared = not legacy
        _write_json_atomically(
            path, {**expected, "layout": "shared-datasets/v1" if shared else "per-dataset/v1"}
        )
        fsync_directory(path.parent)
    if not shared:
        return None, None
    shared_root = checkpoint_root / "stage2"
    record = RunCheckpointRecord(
        run_id=run_id,
        plan_fingerprint=digest_json({"recipe": recipe.to_dict(), "plan": plan.fingerprint}),
        source_fingerprint=source.collection.plan_fingerprint,
    )
    if not validate_run_checkpoint(shared_root, record=record):
        create_run_checkpoint(shared_root, record=record)
        fsync_directory(checkpoint_run_directory(shared_root, run_id=run_id))
    persisted_record = load_run_checkpoint(shared_root, run_id=run_id)
    assert persisted_record is not None
    return shared_root, persisted_record


def run_partitioned(
    runtime: MultiPassRuntime,
    *,
    recipe: GovernSpec,
    components: BoundGovernComponents,
    plan: ExecutionPlan,
    run_id: str,
    observer: RunObserver,
    evidence: RuntimeEvidenceSession | None,
) -> MultiPassRuntimeResult:
    from recipe.govern.pipeline.multipass.runtime import (
        DatasetMultiPassResult,
        MultiPassRuntimeResult,
        _RetainedClusterContext,
    )

    context = runtime._require_context(run_id)
    root = context.layout.directory
    checkpoint_root = context.checkpoint.path
    assert checkpoint_root is not None and runtime.output_router is not None
    assert runtime.stores is not None and runtime.governance_scratch_root is not None
    stores = runtime.stores
    reader = cast(LeRobotReader, components.reader)
    writer = cast(GovernanceSidecarWriter, components.writer)
    writer.frame_detections_enabled = any(
        is_frame_detection_operator(plan.stages[index].component_name)
        for index in cast(PipelineSegment, plan.segments[-1]).stage_indexes
    )
    scratch_root = runtime.governance_scratch_root
    source = prepare_frozen_source(
        root,
        reader,
        plan,
        plan_root=runtime.runtime_plan.plan_store.path / "runs" / run_id / "multipass",
        memory_budget_bytes=runtime.runtime_plan.plan_store.plan_memory_budget_bytes,
    )
    observer.start_multipass(source.collection.episode_count)

    def phase_progress(stage: MultiPassStage) -> Callable[[int, bool], None]:
        return lambda count, restored: observer.advance_multipass(stage, count, restored=restored)

    from recipe.govern.operator_resources import bind_opensearch_source

    bind_opensearch_source(components, source)
    local_root = (
        runtime.runtime_plan.multipass_state.local_root
        or runtime.runtime_plan.effective_driver_work_root
    )
    payload_root = local_root / "runs" / run_id / "multipass-state"
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    state_storage = TaskStateStorage(
        runtime.runtime_plan.multipass_state,
        memory_budget_bytes=runtime.runtime_plan.result_processing_memory_budget_bytes,
    )
    shared_checkpoint_root, shared_run_record = _initialize_stage2_layout(
        root,
        Path(checkpoint_root),
        source=source,
        plan=plan,
        recipe=recipe,
        run_id=run_id,
    )
    shared_checkpoint_finalized = (
        shared_run_record is not None and shared_run_record.status == "finalized"
    )
    from recipe.govern.result_retention import load_retained_results, register_retained_results

    retained_consumer = runtime.result_consumer
    retained_descriptor = None
    if shared_checkpoint_root is not None:
        retained_descriptor = load_retained_results(shared_checkpoint_root / run_id)
        if retained_descriptor is not None and not retained_descriptor["released"]:
            retained_consumer = retained_consumer or str(retained_descriptor["consumer_id"])
    if retained_consumer is not None:
        from recipe.common.core.stage import Stage
        from recipe.govern.checkpoint.result_shards import ResultShardCommitStore

        if shared_checkpoint_root is None:
            raise ConfigurationError("retained final Task inputs require the current shared layout")
        if shared_checkpoint_finalized and retained_descriptor is None:
            raise ConfigurationError(
                "cannot enable result_consumer after finalization without retained original inputs"
            )
        assert shared_run_record is not None
        if not shared_checkpoint_finalized:
            with ResultShardCommitStore(
                shared_checkpoint_root,
                run_id=run_id,
                plan_fingerprint=shared_run_record.plan_fingerprint,
                source_fingerprint=shared_run_record.source_fingerprint,
                map_size=context.checkpoint.lmdb_map_size_bytes,
                shared_datasets=True,
            ):
                pass
        register_retained_results(
            shared_checkpoint_root / run_id,
            consumer_id=retained_consumer,
            run_id=run_id,
            checkpoint_root=shared_checkpoint_root,
            plan_root=source.persisted_root,
            sql_root=scratch_root,
            defer_rows=any(
                item.stage_name
                in {cast(Stage[Any, Any], stage).name for stage in components.aggregate_stages}
                for item in writer.governance_schema.outputs
            ),
            map_size=context.checkpoint.lmdb_map_size_bytes,
            shared_datasets=True,
        )
    if evidence is not None:
        evidence.start_frozen_source(plan=plan, source=source)
    output_plan = runtime.output_router.compile_for_datasets(
        (manifest.dataset_uri for manifest in source.manifests),
        include_catalog=writer.catalog_enabled,
    )
    runtime.resolved_output_plan = output_plan
    context.persist_effective_plan(storage_plan=runtime.storage_plan, output_plan=output_plan)
    run_bound_store_smoke_checks(runtime.stores, output_plan, run_id=run_id)
    retained = _RetainedClusterContext(runtime.cluster_client)
    stage2_service = (
        Stage2ExecutionService(
            executor=_fork_executor(runtime.executor),
            cluster_context=retained,
            run_id=run_id,
            budget_bytes=runtime.runtime_plan.result_processing_memory_budget_bytes,
            dataset_ids=tuple(manifest.dataset_id for manifest in source.manifests),
            max_episode_rows=reader.packing_config.max_episodes_per_task,
            executor_factory=lambda scope: _fork_executor(runtime.executor, resource_scope=scope),
            diagnostic_path=runtime.runtime_plan.effective_driver_work_root
            / "runs"
            / run_id
            / "stage2-service.json",
            source_scratch_root=runtime.runtime_plan.effective_driver_work_root
            / "runs"
            / run_id
            / ".stage2-source",
        )
        if shared_checkpoint_root is not None and not shared_checkpoint_finalized
        else None
    )
    if stage2_service is not None:
        state_storage.bind_workspace(stage2_service.state_workspace)
    converge_segment = next(item for item in plan.segments if isinstance(item, ConvergeSegment))
    manifest_by_id = {manifest.dataset_id: manifest for manifest in source.manifests}
    events_lock = threading.Lock()
    futures: dict[str, Future[DatasetMultiPassResult]] = {}
    completed_results: dict[str, DatasetMultiPassResult] = {}
    resource_scope: RunResourceScope | None = None
    original_executor_scope = getattr(runtime.executor, "resource_scope", None)

    aggregate_stages = cast(tuple[DatasetAggregateStage, ...], components.aggregate_stages)
    aggregate_pending = set(manifest_by_id)
    aggregate_inputs_by_id: dict[str, AggregateInput] = {}
    aggregate_checkpoints: dict[str, AggregateCheckpoint] = {}
    aggregate_ready: Future[None] = Future()
    aggregate_release: set[str] = set()
    aggregate_outputs: Future[dict[str, Any]] = Future()

    def arrive(dataset_id: str) -> None:
        if dataset_id in aggregate_release:
            return
        aggregate_release.add(dataset_id)
        if stage2_service is not None:
            stage2_service.producer_done()
        aggregate_pending.remove(dataset_id)
        if not aggregate_pending and not aggregate_ready.done():
            aggregate_ready.set_result(None)

    def prepare_aggregate(
        item: AggregateInput, checkpoint: AggregateCheckpoint
    ) -> Future[dict[str, Any]]:
        dataset_id = item.manifest.dataset_id
        aggregate_inputs_by_id[dataset_id] = item
        aggregate_checkpoints[dataset_id] = checkpoint
        result: Future[dict[str, Any]] = Future()

        def deliver(common: Future[dict[str, Any]]) -> None:
            try:
                result.set_result(common.result()[item.manifest.dataset_uri])
            except BaseException as error:
                result.set_exception(error)

        aggregate_outputs.add_done_callback(deliver)
        event(dataset_id, "pass2_committed")
        arrive(dataset_id)
        return result

    def project_completion(result: DatasetMultiPassResult) -> None:
        if shared_checkpoint_root is None or shared_checkpoint_finalized:
            return
        import ray

        raw = load_dataset_completion(root / "datasets" / result.manifest.dataset_id)
        binding = DatasetCheckpointBinding.from_dict(raw["checkpoint_binding"])
        with retained:
            actor = create_or_get_checkpoint_actor(
                shared_checkpoint_root,
                run_id=run_id,
                map_size=context.checkpoint.lmdb_map_size_bytes,
                result_protocol=context.checkpoint.result_protocol,
                actor_scope="stage2",
                shared_datasets=True,
            )
            ray.get(actor.register_dataset_binding.remote(binding.to_dict()))
            ray.get(
                actor.mark_dataset_published.remote(
                    binding.dataset_id, binding.digest, raw["record_digest"]
                )
            )

    def event(dataset_id: str, phase: str) -> None:
        with events_lock:
            path = root / "dataset-events.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {"dataset_id": dataset_id, "phase": phase, "time_ns": time.time_ns()},
                        sort_keys=True,
                    )
                    + "\n"
                )
        _LOGGER.info(
            "Dataset phase run_id=%s dataset_id=%s stage_name=%s", run_id, dataset_id, phase
        )

    def downstream(
        dataset_id: str, pass1: Pass1RunResult
    ) -> Generator[Future[Any], None, DatasetMultiPassResult]:
        try:
            return (yield from execute_dataset(dataset_id, pass1))
        except BaseException as error:
            if aggregate_stages and not aggregate_ready.done():
                aggregate_ready.set_exception(error)
            if stage2_service is not None:
                stage2_service.abort(error)
            raise
        finally:
            if stage2_service is not None and dataset_id not in aggregate_release:
                stage2_service.producer_done()

    def execute_dataset(
        dataset_id: str, pass1: Pass1RunResult
    ) -> Generator[Future[Any], None, DatasetMultiPassResult]:
        manifest = manifest_by_id[dataset_id]
        view = source.select_dataset(dataset_id)
        segment_root = root / "datasets" / dataset_id
        event(dataset_id, "converge_started")
        provider = InlineEvidenceProvider(
            InlineEvidenceStore(payload_root / "provider" / dataset_id)
        )
        operation = runtime.registry.create(
            converge_segment.component_name,
            kind=ComponentKind.CONVERGE_OP,
            parameters=converge_segment.component_parameters,
        )
        from recipe.govern.spec import ConvergeSpec, bind_pipeline_component_inputs

        position = next(
            index
            for index, item in enumerate(components.pipeline_components)
            if isinstance(item.spec, ConvergeSpec)
        )
        bind_pipeline_component_inputs(operation, components.pipeline_components[:position])
        if converge_segment.governance_outputs:
            cast(Any, operation)._selected_governance_outputs = frozenset(
                (kind, value["key"])
                for kind, values in converge_segment.governance_outputs.items()
                for value in values
            )
        state = TaskStateStore(
            cast(str, pass1.state_root),
            run_id=run_id,
            segment=pass1.segment,
            plan_digest=cast(str, pass1.state_plan_digest),
            storage=state_storage,
            dataset_id=dataset_id,
        )
        wrapped = _StateAwareConverge(cast(Any, operation), state)
        decisions_path = segment_root / "decisions"
        execution_context = ConvergeExecutionContext(
            run_id=run_id,
            segment=converge_segment.name,
            dataset=manifest,
            scratch_root=scratch_root / "datasets" / dataset_id / "converge",
            source=view,
        )
        preparation = preparation_pool.submit(
            lambda: ConvergeRuntime().run(
                run_id=run_id,
                provider_segment=pass1.segment,
                segment=converge_segment.name,
                source_fingerprint=pass1.source_fingerprint,
                dataset_catalog_digest=pass1.frozen_plan_identity.dataset_catalog_digest,
                episode_index_manifest_digest=pass1.frozen_plan_identity.episode_index_manifest_digest,
                provider=provider,
                operation=wrapped,
                operation_identity=ConvergeOperationIdentity(
                    implementation=converge_segment.component_implementation,
                    options={
                        "options": converge_segment.component_parameters,
                        "state_manifest_digest": pass1.state_manifest_digest,
                        **(
                            {"governance_outputs": converge_segment.governance_outputs}
                            if converge_segment.governance_outputs
                            else {}
                        ),
                    },
                ),
                output_store=CommittedControlStore(decisions_path),
                shard_size=runtime.decision_shard_size,
                worker_executor=runtime.converge_worker_executor,
                execution_context=execution_context,
                episode_progress=phase_progress("converge"),
            )
        )
        yield preparation
        converge = preparation.result()
        rebind = getattr(runtime.converge_worker_executor, "rebind", None)
        if converge.resumed and rebind is not None:
            rebound = preparation_pool.submit(rebind, wrapped, provider, execution_context)
            yield rebound
            rebound.result()
        event(dataset_id, "pass2_started")
        pass2 = yield from GovernancePass2Runner(
            max_failed_episode_ratio=plan.failure_policy.max_failed_episode_ratio,
            registry=runtime.registry,
            cluster_client=retained,
            executor=_fork_executor(runtime.executor),
            checkpoint_lmdb_map_size=context.checkpoint.lmdb_map_size_bytes,
            checkpoint_result_protocol=context.checkpoint.result_protocol,
            stores=runtime.stores,
            output_router=runtime.output_router,
            output_plan=output_plan,
            governance_scratch_root=scratch_root / "datasets" / dataset_id,
            result_consumer=retained_consumer,
            planning_scratch_root=runtime.runtime_plan.effective_planning_scratch_root
            / "runs"
            / run_id
            / ".planning"
            / dataset_id,
        ).run_steps(
            recipe,
            decisions_path=decisions_path,
            checkpoint_path=Path(checkpoint_root) / "datasets" / dataset_id,
            run_id=run_id,
            plan_shard_size=runtime.pass2_plan_shard_size,
            state_root=pass1.state_root,
            state_plan_digest=pass1.state_plan_digest,
            state_manifest_digest=pass1.state_manifest_digest,
            frozen_source=view,
            checkpoint_scope=dataset_id,
            defer_collection_catalog=True,
            state_storage=state_storage,
            prepared_reader=reader,
            shared_checkpoint_path=shared_checkpoint_root,
            frozen_plan_root=runtime.runtime_plan.plan_store.path / "runs" / run_id / "multipass",
            execution_service=stage2_service,
            aggregate_phase=prepare_aggregate if aggregate_stages else None,
            episode_progress=phase_progress("pass2"),
        )
        if aggregate_stages:
            arrive(dataset_id)
        event(dataset_id, "published")
        result = DatasetMultiPassResult(manifest, pass1, converge, pass2)
        if isinstance(operation, ConvergeDatasetPublisher):
            publication = preparation_pool.submit(
                publish_converge_dataset,
                operation,
                ConvergePublicationContext(
                    execution=execution_context,
                    source=view,
                    decisions_root=decisions_path,
                    decisions=converge.decisions_manifest,
                    governance=pass2.output,
                    stores=stores,
                ),
                worker_executor=runtime.converge_worker_executor,
            )
            yield publication
            publication.result()
            event(dataset_id, "converge_projection_confirmed")
        commit_dataset_result(
            segment_root,
            result,
            source=view,
            plan=plan,
            checkpoint_root=Path(checkpoint_root) / "datasets" / dataset_id,
            stores=stores,
        )
        project_completion(result)
        complete_worker = getattr(runtime.converge_worker_executor, "complete", None)
        if complete_worker is not None:
            completion = preparation_pool.submit(complete_worker, execution_context)
            yield completion
            completion.result()
        reclaim(result)
        return result

    def reclaim(result: DatasetMultiPassResult) -> None:
        dataset_id = result.manifest.dataset_id
        segment_root = root / "datasets" / dataset_id
        try:
            cleanup_dataset_payloads(
                segment_root,
                result,
                provider_root=payload_root / "provider" / dataset_id,
                storage=state_storage,
            )
            event(dataset_id, "stage1_reclaimed")
        except (OSError, DataInvariantError) as error:
            _write_json_atomically(
                segment_root / "cleanup.json",
                {
                    "schema_version": "1",
                    "status": "pending",
                    "error": str(error),
                },
            )
            _LOGGER.error(
                "Dataset cleanup pending run_id=%s dataset_id=%s stage_name=cleanup error=%s",
                run_id,
                dataset_id,
                error,
            )

    def dataset_digest(dataset_id: str) -> str:
        manifest = manifest_by_id[dataset_id]
        return digest_json({"datasets": [manifest.to_dict()], "schema_version": "1"})

    ids_by_digest = {dataset_digest(key): key for key in manifest_by_id}

    try:
        for manifest in source.manifests:
            result = recover_dataset_result(
                root / "datasets" / manifest.dataset_id,
                source=source.select_dataset(manifest.dataset_id),
                plan=plan,
                run_id=run_id,
                provider_root=payload_root / "provider" / manifest.dataset_id,
                checkpoint_root=Path(checkpoint_root) / "datasets" / manifest.dataset_id,
                stores=runtime.stores,
                writer=writer,
                output_plan=output_plan,
                contract=cast(
                    Any,
                    runtime.registry.create(
                        converge_segment.component_name,
                        kind=ComponentKind.CONVERGE_OP,
                        parameters=converge_segment.component_parameters,
                    ),
                ).contract,
            )
            if result is not None:
                completed_results[manifest.dataset_id] = result
                for stage in MULTIPASS_STAGES:
                    observer.advance_multipass(
                        stage, result.pass2.output.total_episodes, restored=True
                    )
                event(manifest.dataset_id, "completed_reused")
                project_completion(result)
                reclaim(result)

        aggregate_pending.difference_update(completed_results)
        if shared_checkpoint_finalized and len(completed_results) != len(manifest_by_id):
            raise DataInvariantError("finalized shared Run lacks a Dataset completion")

        if stage2_service is not None and len(completed_results) != len(manifest_by_id):
            import ray

            from recipe.govern.pipeline.multipass.resource_preflight import (
                build_resource_pipelines,
                needs_stage1_compute,
            )

            retained.__enter__()
            resource_scope = create_run_resource_scope(run_id)
            stage2_scope = resource_scope.with_phase("stage2", "0")
            first_pipeline, second_pipeline = build_resource_pipelines(
                components,
                plan,
                source,
                run_id=run_id,
                scratch_root=scratch_root / "resource-preflight",
            )
            first_compute = needs_stage1_compute(
                source.select_datasets(
                    key for key in manifest_by_id if key not in completed_results
                ),
                payload_root / "provider",
            )
            if first_compute:
                pipelines = ((first_pipeline, resource_scope), (second_pipeline, stage2_scope))
                if runtime.runtime_plan.multipass_schedule == "all_pass1":
                    runtime.executor.validate_phase_resources(pipelines)
                    runtime.executor.preflight_run_resources(pipelines[:1])
                else:
                    runtime.executor.preflight_run_resources(pipelines)
            _write_json_atomically(
                root / "stage2-service-location.json",
                {
                    "schema_version": "stage2-service-location/v1",
                    "local_path": str(stage2_service.diagnostic_path),
                },
            )
            ray.get(stage2_scope.broker.close_scope.remote(stage2_scope.as_dict()))
            runtime.executor.resource_scope = resource_scope
            stage2_service.bind_resource_scope(stage2_scope)
            ray.get(
                resource_scope.broker.set_phase_pressure.remote(
                    "stage1",
                    normal_demand=int(first_compute),
                )
            )

        with (
            ThreadPoolExecutor(
                max_workers=available_cpu_count(), thread_name_prefix="multipass-prepare"
            ) as preparation_pool,
            DatasetSessions() as pool,
            cancel_converge_on_error(runtime.converge_worker_executor),
        ):
            if stage2_service is not None:
                stage2_service.bind_state_preparation_executor(preparation_pool)

            wait_for_all_pass1 = runtime.runtime_plan.multipass_schedule == "all_pass1"

            def schedule_dataset(dataset_id: str, pass1: Pass1RunResult) -> None:
                if stage2_service is not None:
                    stage2_service.register_producer()
                futures[dataset_id] = pool.submit(lambda: downstream(dataset_id, pass1))

            def ready(pass1: Pass1RunResult) -> None:
                dataset_id = ids_by_digest.get(pass1.frozen_plan_identity.dataset_catalog_digest)
                if dataset_id is None:
                    raise DataInvariantError("ready Dataset is outside the frozen plan")
                if dataset_id in futures:
                    return
                event(dataset_id, "pass1_committed")
                if not wait_for_all_pass1:
                    schedule_dataset(dataset_id, pass1)

            if wait_for_all_pass1:
                _LOGGER.info(
                    "Pass 1 barrier waiting run_id=%s stage_name=pass1 datasets=%d",
                    run_id,
                    len(manifest_by_id) - len(completed_results),
                    extra={"event": "multipass.pass1_barrier.waiting"},
                )
            try:
                try:
                    pass1_results = InlineEvidencePass1Runner(
                        registry=runtime.registry,
                        cluster_client=retained,
                        executor=runtime.executor,
                        max_failed_episode_ratio=runtime.runtime_plan.max_failed_episode_ratio,
                    ).run_partitioned(
                        recipe,
                        provider_path=payload_root / "provider",
                        run_id=run_id,
                        frozen_plan=source.select_datasets(
                            key for key in manifest_by_id if key not in completed_results
                        ),
                        dataset_completion_consumer=ready,
                        state_storage=state_storage,
                        prepared_reader=reader,
                        episode_progress=phase_progress("pass1"),
                    )
                finally:
                    if resource_scope is not None:
                        import ray

                        ray.get(
                            resource_scope.broker.set_phase_pressure.remote(
                                "stage1",
                                normal_demand=0,
                                producer_done=True,
                            )
                        )
                if wait_for_all_pass1:
                    results_by_id = {
                        ids_by_digest.get(item.frozen_plan_identity.dataset_catalog_digest): item
                        for item in pass1_results
                    }
                    expected = set(manifest_by_id) - set(completed_results)
                    if set(results_by_id) != expected or len(results_by_id) != len(pass1_results):
                        raise DataInvariantError("Pass 1 barrier lacks complete Dataset coverage")
                    if resource_scope is not None:
                        ray.get(resource_scope.broker.retire_phase.remote("stage1"))
                    _LOGGER.info(
                        "Pass 1 barrier completed run_id=%s stage_name=pass1 datasets=%d",
                        run_id,
                        len(manifest_by_id),
                        extra={"event": "multipass.pass1_barrier.completed"},
                    )
                    for dataset_id in manifest_by_id:
                        if dataset_id not in completed_results:
                            schedule_dataset(dataset_id, results_by_id[dataset_id])
            except BaseException as error:
                if stage2_service is not None:
                    stage2_service.abort(error)
                raise
            finally:
                if stage2_service is not None:
                    stage2_service.seal_producers()
            if aggregate_stages and futures:
                aggregate_ready.result()
                if stage2_service is not None:
                    stage2_service.wait_for_compute()
                if aggregate_inputs_by_id:
                    if observer is not None:
                        observer.stage(RunPhase.FINALIZING, "aggregate")
                    scope = (
                        None
                        if resource_scope is None
                        else resource_scope.with_phase("aggregate", "0")
                    )
                    results_by_uri = execute_aggregates(
                        (aggregate_inputs_by_id[key] for key in sorted(aggregate_inputs_by_id)),
                        stages=aggregate_stages,
                        executor=_fork_executor(runtime.executor, resource_scope=scope),
                        run_id=run_id,
                        failure_policy=plan.failure_policy,
                        checkpoint=aggregate_checkpoints,
                    )
                    aggregate_outputs.set_result(results_by_uri)
            results = tuple(
                completed_results[manifest.dataset_id]
                if manifest.dataset_id in completed_results
                else futures[manifest.dataset_id].result()
                for manifest in source.manifests
            )
        output = GovernanceCollectionWriteResult(
            datasets=tuple(item for result in results for item in result.pass2.output.datasets),
            dataset_publications=tuple(
                item for result in results for item in result.pass2.output.dataset_publications
            ),
        )
        if writer.catalog_enabled:
            output = _publish_catalog(
                runtime,
                recipe,
                components,
                source,
                output,
                output_plan,
                Path(checkpoint_root),
                run_id,
            )
        if shared_checkpoint_root is not None and not shared_checkpoint_finalized:
            assert shared_run_record is not None
            finalize_run_checkpoint(
                shared_checkpoint_root,
                record=shared_run_record,
                output_summary=output.to_checkpoint_dict(),
            )
            import ray

            with retained:
                actor = create_or_get_checkpoint_actor(
                    shared_checkpoint_root,
                    run_id=run_id,
                    map_size=context.checkpoint.lmdb_map_size_bytes,
                    result_protocol=context.checkpoint.result_protocol,
                    actor_scope="stage2",
                    shared_datasets=True,
                )
                if runtime.result_consumer is None:
                    ray.get(actor.reclaim_finalized_result_shards.remote())
        return MultiPassRuntimeResult(
            run_id,
            plan,
            None,
            None,
            None,
            dataset_results=results,
            collection_output=output,
            input_data_summary=source.input_data_summary,
        )
    finally:
        from recipe.executor.cluster import ClusterState

        try:
            if stage2_service is not None:
                stage2_service.close()
                if (
                    stage2_service.diagnostic_path is not None
                    and stage2_service.diagnostic_path.is_file()
                ):
                    _write_json_atomically(
                        root / "stage2-service.json",
                        json.loads(stage2_service.diagnostic_path.read_bytes()),
                    )
            if resource_scope is not None:
                import ray

                from recipe.govern.pipeline.multipass.resource_preflight import summarize_resources

                ray.get(resource_scope.broker.close_scope.remote(resource_scope.as_dict()))
                snapshot = ray.get(resource_scope.broker.snapshot.remote())
                _write_json_atomically(
                    root / "run-resources.json",
                    {
                        "schema_version": "run-resources/v1",
                        "run_id": run_id,
                        **summarize_resources(snapshot),
                    },
                )
        finally:
            runtime.executor.resource_scope = original_executor_scope
            try:
                close_worker = getattr(runtime.converge_worker_executor, "close", None)
                if close_worker is not None:
                    close_worker()
                if resource_scope is not None:
                    close_run_resource_scope(resource_scope)
            finally:
                if runtime.cluster_client.state is not ClusterState.NEW:
                    try:
                        if shared_checkpoint_root is not None:
                            shutdown_checkpoint_actor(run_id=run_id, actor_scope="stage2")
                    finally:
                        runtime.cluster_client.close()


def _publish_catalog(
    runtime: MultiPassRuntime,
    recipe: GovernSpec,
    components: BoundGovernComponents,
    source: TaskPlanSource,
    output: GovernanceCollectionWriteResult,
    output_plan: ResolvedOutputPlan,
    checkpoint_root: Path,
    run_id: str,
) -> GovernanceCollectionWriteResult:
    assert runtime.stores is not None and runtime.governance_scratch_root is not None
    writer = cast(GovernanceSidecarWriter, components.writer)
    schema, profile = recipe.resolve_governance_schema(components)
    writer.prepare_sealed_source(
        source,
        run_id=run_id,
        governance_plan_fingerprint=digest_json(recipe.to_dict()),
        governance_schema=schema,
        catalog_query_profile=profile,
    )
    target = output_plan.collection
    assert target is not None
    collection = writer.build_catalog_collection(
        root_uri=target.source_root_uri, input_roots=target.input_roots
    )
    publisher = GovernancePublisher(
        runtime.stores,
        scratch_root=runtime.governance_scratch_root / "collection",
        router=runtime.output_router,
    )
    streams = {}
    outputs = {item.dataset_id: item for item in output.datasets}
    for manifest in source.manifests:
        completion = load_dataset_completion(
            runtime._require_context(run_id).layout.directory / "datasets" / manifest.dataset_id
        )
        if completion.get("schema_version") == "dataset-completion/v2":
            binding = DatasetCheckpointBinding.from_dict(completion["checkpoint_binding"])
            plan_fingerprint = binding.plan_fingerprint
        else:
            checkpoint = load_run_checkpoint(
                checkpoint_root / "datasets" / manifest.dataset_id, run_id=run_id
            )
            if checkpoint is None or checkpoint.status != "finalized":
                raise DataInvariantError("Catalog requires finalized Dataset outputs")
            plan_fingerprint = checkpoint.plan_fingerprint
        identity = replace(
            writer.get_prepared_identity(manifest.dataset_uri),
            governance_plan_fingerprint=plan_fingerprint,
        )
        publication = publisher.recover_existing(
            manifest=manifest,
            identity=identity,
            expected_episode_refs=(
                ref for task in source.iter_dataset_tasks(manifest) for ref in task.episode_refs
            ),
            storage_format=outputs[manifest.dataset_id].storage_format,
            target=output_plan.for_dataset(manifest.dataset_uri).require(OutputKind.GOVERNANCE),
        )
        if publication is None:
            raise DataInvariantError("published Dataset failed Catalog readback validation")
        streams[manifest.dataset_uri] = publisher.stream_published_rows(
            publication, storage_format=outputs[manifest.dataset_id].storage_format
        )
    projector = CatalogProjector(
        runtime.governance_scratch_root / "collection-projection" / run_id,
        query_profile=writer.catalog_query_profile,
        collection=collection,
    )
    projection = projector.project_collection(streams, run_id=run_id)
    catalog = CatalogPublisher(runtime.stores, router=runtime.output_router, target=target).publish(
        projection, collection=collection
    )
    return replace(output, catalogs=(catalog,))
