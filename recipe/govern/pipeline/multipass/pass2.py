"""Governance Writer runner for a committed Pass 2 plan."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote, urlsplit

from recipe.common.checkpoint._paths import checkpoint_database_path, checkpoint_run_directory
from recipe.common.checkpoint.limits import DEFAULT_LMDB_MAP_SIZE
from recipe.common.core.contracts import digest
from recipe.common.core.errors import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    ExecutionContext,
    ExecutionError,
    WorkerExecutionError,
)
from recipe.common.core.registry import ComponentKind, ComponentRegistry
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import EpisodeRefTask, FailedTask, SkippedTask
from recipe.common.observability import CheckpointLogFields
from recipe.common.storage import OutputRouter, ResolvedOutputPlan, StoreSet
from recipe.executor.cluster import ClusterClient, ClusterContext
from recipe.executor.oom import OomCircuitBreakerError, extract_oom_evidence
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
from recipe.govern.checkpoint import (
    RunCheckpointRecord,
    create_run_checkpoint,
    finalize_run_checkpoint,
    load_run_checkpoint,
    mark_run_checkpoint_incomplete,
    validate_run_checkpoint,
)
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.checkpoint.ray_actor import (
    create_or_get_checkpoint_actor,
    shutdown_checkpoint_actor,
)
from recipe.govern.checkpoint.result_shards import (
    DEFAULT_RESULT_SHARD_MAX_BYTES,
    ResultShardDescriptor,
    ResultShardFiles,
    TaskResultIdentity,
    encode_task_result_identity,
)
from recipe.govern.governance import CatalogProjector, CatalogPublisher, GovernancePublisher
from recipe.govern.governance.frame_detections import is_frame_detection_operator
from recipe.govern.pipeline import Pipeline
from recipe.govern.pipeline.aggregation import (
    AggregateCheckpoint,
    AggregateInput,
    aggregate_inputs,
    aggregate_plan_inputs,
    execute_aggregates,
)
from recipe.govern.pipeline.multipass._diagnostics import (
    collect_field_mismatches,
    format_field_mismatches,
)
from recipe.govern.pipeline.multipass.cooperative import run_steps as drive_steps
from recipe.govern.pipeline.multipass.decision_transport import TaskDecisionTransport
from recipe.govern.pipeline.multipass.models import (
    PASS2_PLAN_SCHEMA_VERSION,
    ControlShard,
    Pass2PlanManifest,
    Pass2PlanRecord,
    canonical_json_bytes,
)
from recipe.govern.pipeline.multipass.planner import build_pass2_plan, compute_frozen_plan_identity
from recipe.govern.pipeline.multipass.retry_policy import allows_pipeline_rebuild
from recipe.govern.pipeline.multipass.state_transport import TaskStateTransport
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.task_ownership import TaskOwnershipIndex
from recipe.govern.pipeline.task_plan_store import TaskPlanSource
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import ComponentSpec, GovernSpec
from recipe.govern.stages.aggregates import DatasetAggregateStage
from recipe.govern.stages.readers import (
    LeRobotReader,
    Pass2PlanShardTask,
    Pass2ReadAndSeedStage,
    Pass2RefSource,
)
from recipe.govern.stages.readers.ref_source import Pass2EpisodeRefTask
from recipe.govern.stages.writers import (
    GovernanceCollectionWriteResult,
    GovernanceFinalizationError,
    GovernanceFinalizationSession,
    GovernanceSidecarWriter,
    GovernanceTaskResult,
)

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.stage2_service import Stage2ExecutionService
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage
    from recipe.govern.pipeline.multipass.task_state import TaskStateStore


class _Pass2TaskSource(Stage[Pass2EpisodeRefTask, Pass2EpisodeRefTask]):
    """Receive Driver-expanded refs and state without reading Driver-local files."""

    def __init__(self) -> None:
        super().__init__(name="pass2.frozen_task", role=StageRole.SOURCE)

    def process(self, task: Pass2EpisodeRefTask) -> Pass2EpisodeRefTask:
        return task


@dataclass(frozen=True, slots=True)
class Pass2RunResult:
    run_id: str
    plan: Pass2PlanManifest
    execution: ExecutionResult
    output: GovernanceCollectionWriteResult
    restored_episodes: int
    processed_episodes: int
    checkpoint_binding: dict[str, object] | None = None


class GovernancePass2Runner:
    """Execute the final segment of a one-Converge Recipe from committed decisions."""

    def __init__(
        self,
        *,
        registry: ComponentRegistry | None = None,
        cluster_client: ClusterContext | None = None,
        executor: RayDataExecutor | None = None,
        governance_scratch_root: str | Path | None = None,
        planning_scratch_root: str | Path | None = None,
        result_consumer: str | None = None,
        checkpoint_lmdb_map_size: int = DEFAULT_LMDB_MAP_SIZE,
        checkpoint_result_protocol: str = "result-shard/v1",
        stores: StoreSet | None = None,
        output_router: OutputRouter | None = None,
        output_plan: ResolvedOutputPlan | None = None,
        max_failed_episode_ratio: float | None = None,
    ) -> None:
        if checkpoint_lmdb_map_size <= 0:
            raise ValueError("checkpoint_lmdb_map_size must be positive")
        self.registry = registry or create_builtin_registry()
        self.max_failed_episode_ratio = max_failed_episode_ratio
        self.result_consumer = result_consumer
        self.cluster_client = cluster_client or ClusterClient()
        self.executor = executor or RayDataExecutor()
        self.checkpoint_lmdb_map_size = checkpoint_lmdb_map_size
        if checkpoint_result_protocol != "result-shard/v1":
            raise ValueError("Pass 2 requires result-shard/v1")
        self.checkpoint_result_protocol = checkpoint_result_protocol
        self.stores = stores
        if output_router is not None and stores is None:
            raise ValueError("output_router requires stores")
        self.output_router = None if stores is None else output_router or OutputRouter(stores)
        if self.output_router is not None and self.output_router.stores is not stores:
            raise ValueError("output_router must use the same StoreSet")
        if output_plan is not None and stores is None:
            raise ValueError("output_plan requires stores")
        self.output_plan = output_plan
        self.governance_scratch_root = (
            None if governance_scratch_root is None else Path(governance_scratch_root)
        )
        self.planning_scratch_root = (
            None if planning_scratch_root is None else Path(planning_scratch_root)
        )

    def run(
        self,
        recipe: GovernSpec | str | Path,
        *,
        decisions_path: str | Path,
        checkpoint_path: str | Path,
        run_id: str,
        plan_shard_size: int = 10_000,
        state_root: str | Path | None = None,
        state_plan_digest: str | None = None,
        state_manifest_digest: str | None = None,
        frozen_source: TaskPlanSource | None = None,
        checkpoint_scope: str | None = None,
        defer_collection_catalog: bool = False,
        state_storage: TaskStateStorage | None = None,
        prepared_reader: LeRobotReader | None = None,
        shared_checkpoint_path: str | Path | None = None,
        frozen_plan_root: str | Path | None = None,
        execution_service: Stage2ExecutionService | None = None,
    ) -> Pass2RunResult:
        return drive_steps(
            self.run_steps(
                recipe,
                decisions_path=decisions_path,
                checkpoint_path=checkpoint_path,
                run_id=run_id,
                plan_shard_size=plan_shard_size,
                state_root=state_root,
                state_plan_digest=state_plan_digest,
                state_manifest_digest=state_manifest_digest,
                frozen_source=frozen_source,
                checkpoint_scope=checkpoint_scope,
                defer_collection_catalog=defer_collection_catalog,
                state_storage=state_storage,
                prepared_reader=prepared_reader,
                shared_checkpoint_path=shared_checkpoint_path,
                frozen_plan_root=frozen_plan_root,
                execution_service=execution_service,
            )
        )

    def run_steps(
        self,
        recipe: GovernSpec | str | Path,
        *,
        decisions_path: str | Path,
        checkpoint_path: str | Path,
        run_id: str,
        plan_shard_size: int = 10_000,
        state_root: str | Path | None = None,
        state_plan_digest: str | None = None,
        state_manifest_digest: str | None = None,
        frozen_source: TaskPlanSource | None = None,
        checkpoint_scope: str | None = None,
        defer_collection_catalog: bool = False,
        state_storage: TaskStateStorage | None = None,
        prepared_reader: LeRobotReader | None = None,
        shared_checkpoint_path: str | Path | None = None,
        frozen_plan_root: str | Path | None = None,
        execution_service: Stage2ExecutionService | None = None,
        aggregate_phase: Callable[[AggregateInput, AggregateCheckpoint], Future[dict[str, Any]]]
        | None = None,
        episode_progress: Callable[[int, bool], None] | None = None,
    ) -> Generator[Future[Any], None, Pass2RunResult]:
        if not run_id.strip():
            raise ConfigurationError("run_id must not be empty")
        if plan_shard_size <= 0:
            raise ValueError("plan_shard_size must be positive")
        if not isinstance(defer_collection_catalog, bool):
            raise ConfigurationError("defer_collection_catalog must be a boolean")
        if checkpoint_scope is not None and (
            not isinstance(checkpoint_scope, str) or not checkpoint_scope.strip()
        ):
            raise ConfigurationError("checkpoint_scope must be a non-empty string")
        shared = shared_checkpoint_path is not None
        if execution_service is not None and not shared:
            raise ConfigurationError("Stage2 execution service requires a shared checkpoint")
        if shared and (frozen_source is None or frozen_plan_root is None):
            raise ConfigurationError("shared Pass 2 checkpoint requires a persisted frozen source")
        loaded = recipe if isinstance(recipe, GovernSpec) else GovernSpec.from_yaml(recipe)
        failure_policy = replace(
            loaded.failure_policy, max_failed_episode_ratio=self.max_failed_episode_ratio
        )
        components = loaded.bind(self.registry)
        if prepared_reader is not None:
            if not isinstance(prepared_reader, LeRobotReader):
                raise ConfigurationError("prepared_reader must be a LeRobotReader")
            components = replace(components, reader=prepared_reader)
        if not isinstance(components.reader, LeRobotReader):
            raise ConfigurationError("GovernancePass2Runner requires LeRobotReader")
        if not isinstance(components.writer, GovernanceSidecarWriter):
            raise ConfigurationError("GovernancePass2Runner requires GovernanceSidecarWriter")
        if self.stores is None or self.governance_scratch_root is None:
            raise ConfigurationError(
                "GovernancePass2Runner requires explicit stores and governance_scratch_root"
            )
        converge_indexes = [
            index
            for index, entry in enumerate(components.pipeline_components)
            if entry.kind is ComponentKind.CONVERGE_OP
        ]
        if len(converge_indexes) != 1:
            raise ConfigurationError(
                "GovernancePass2Runner currently requires exactly one converge"
            )
        pass2_entries = components.pipeline_components[converge_indexes[0] + 1 :]
        components.writer.frame_detections_enabled = any(
            isinstance(entry.spec, ComponentSpec) and is_frame_detection_operator(entry.spec.type)
            for entry in pass2_entries
        )

        full_plans = () if frozen_source is not None else components.reader.build_task_plans()
        dataset_manifests = (
            frozen_source.manifests
            if frozen_source is not None
            else tuple(item.manifest for item in full_plans)
        )
        if not dataset_manifests:
            raise ConfigurationError("Pass 2 requires at least one frozen Dataset")
        planning_source = frozen_source if frozen_source is not None else full_plans
        if self.output_plan is None:
            assert self.output_router is not None
            output_plan = self.output_router.compile_for_datasets(
                (manifest.dataset_uri for manifest in dataset_manifests),
                include_catalog=components.writer.catalog_enabled,
            )
        else:
            output_plan = self.output_plan
            for manifest in dataset_manifests:
                output_plan.for_dataset(manifest.dataset_uri)
            if components.writer.catalog_enabled and output_plan.collection is None:
                raise ConfigurationError(
                    "Catalog Pass 2 requires a resolved Collection output target"
                )
        identity = compute_frozen_plan_identity(planning_source)
        state_store = None
        if state_root is not None:
            from recipe.govern.pipeline.multipass.task_state import TaskStateStore

            if not state_plan_digest or not state_manifest_digest:
                raise ConfigurationError("Pass 2 state requires frozen plan and manifest digests")
            state_store = TaskStateStore(
                state_root,
                run_id=run_id,
                segment="pass1",
                plan_digest=state_plan_digest,
                storage=state_storage,
                dataset_id=dataset_manifests[0].dataset_id if len(dataset_manifests) == 1 else None,
            )
            if state_store.manifest_digest() != state_manifest_digest:
                raise DataInvariantError("Pass 2 first-stage state manifest differs")
        decisions_store = CommittedControlStore(decisions_path)
        decisions = decisions_store.load_decisions_manifest()
        if decisions.run_id != run_id:
            raise ConfigurationError(
                "decisions manifest belongs to a different logical run: "
                f"manifest_path={decisions_store.root / 'manifest.json'}, "
                f"decisions_run_id={decisions.run_id!r}, requested_run_id={run_id!r}. "
                "Use decisions committed for the requested run_id."
            )
        source_fingerprint = hashlib.sha256(
            f"{identity.episode_index_manifest_digest}:{decisions.manifest_digest}:"
            f"{state_manifest_digest or ''}".encode()
        ).hexdigest()
        previous = None if shared else load_run_checkpoint(checkpoint_path, run_id=run_id)
        plan_store = CommittedControlStore(
            checkpoint_run_directory(checkpoint_path, run_id=run_id) / "multipass" / "pass2_plan"
        )
        if plan_store.is_committed:
            pass2_plan = plan_store.load_pass2_plan_manifest()
            persisted_identity = {
                "run_id": pass2_plan.run_id,
                "decisions_manifest_digest": pass2_plan.decisions_manifest_digest,
                "dataset_catalog_digest": pass2_plan.dataset_catalog_digest,
                "episode_index_manifest_digest": pass2_plan.episode_index_manifest_digest,
            }
            current_identity = {
                "run_id": run_id,
                "decisions_manifest_digest": decisions.manifest_digest,
                "dataset_catalog_digest": identity.dataset_catalog_digest,
                "episode_index_manifest_digest": identity.episode_index_manifest_digest,
            }
            mismatches = collect_field_mismatches(persisted_identity, current_identity)
            if mismatches:
                raise ConfigurationError(
                    "committed Pass2Plan cannot be resumed because immutable planning "
                    f"inputs differ; plan_root={plan_store.root}; "
                    + format_field_mismatches(
                        mismatches,
                        persisted_label="pass2_plan",
                        current_label="current_run",
                    )
                    + ". Recovery: restore the original decisions, Reader inputs, and failure "
                    "policy, or use a new run_id/checkpoint directory. Existing artifacts "
                    "were not modified."
                )
        else:
            pass2_plan = build_pass2_plan(
                decisions_store=decisions_store,
                decisions_manifest=decisions,
                dataset_plans=planning_source,
                output_store=plan_store,
                planning_scratch_root=self.planning_scratch_root,
                shard_size=plan_shard_size,
            )
        segment_fingerprint = hashlib.sha256(
            canonical_json_bytes(
                {
                    "decisions_manifest_digest": decisions.manifest_digest,
                    "pass2_plan_digest": _logical_pass2_plan_digest(plan_store, pass2_plan),
                    "recipe": loaded.to_dict(),
                    **(
                        {"max_failed_episode_ratio": self.max_failed_episode_ratio}
                        if self.max_failed_episode_ratio is not None
                        else {}
                    ),
                    "schema_version": "1",
                    "state_manifest_digest": state_manifest_digest,
                    "state_plan_digest": state_plan_digest,
                    "defer_collection_catalog": defer_collection_catalog,
                }
            )
        ).hexdigest()
        run_record = RunCheckpointRecord(
            run_id=run_id,
            plan_fingerprint=segment_fingerprint,
            source_fingerprint=source_fingerprint,
            result_protocol=self.checkpoint_result_protocol,
        )
        checkpoint_binding: DatasetCheckpointBinding | None = None
        if shared:
            assert frozen_source is not None and frozen_plan_root is not None
            if len(dataset_manifests) != 1:
                raise ConfigurationError("shared Pass 2 preparation requires exactly one Dataset")
            if frozen_source.persisted_root != Path(frozen_plan_root).expanduser().resolve():
                raise ConfigurationError("shared Pass 2 plan root differs from its frozen source")
            checkpoint_binding = DatasetCheckpointBinding(
                dataset_id=dataset_manifests[0].dataset_id,
                plan_fingerprint=segment_fingerprint,
                source_fingerprint=source_fingerprint,
                frozen_plan_root=str(Path(frozen_plan_root).expanduser().resolve()),
                frozen_plan_fingerprint=frozen_source.full_plan_fingerprint,
                task_count=frozen_source.collection.task_count,
                episode_count=frozen_source.collection.episode_count,
            )
        if previous is not None:
            validate_run_checkpoint(checkpoint_path, record=run_record)
            database_path = checkpoint_database_path(checkpoint_path, run_id=run_id)
            if previous.status == "finalized":
                if previous.output_summary is None:
                    raise DataInvariantError("finalized Pass 2 run lacks output_summary")
                try:
                    output = GovernanceCollectionWriteResult.from_checkpoint_dict(
                        previous.output_summary
                    )
                except ValueError as error:
                    raise ContractError(
                        "finalized Pass 2 checkpoint contains an invalid output summary"
                    ) from error
                if components.writer.frame_detections_enabled:
                    output = components.writer.restore_published_artifact_refs(output, output_plan)
                from recipe.govern.pipeline.multipass.dataset_completion import (
                    verify_completed_output,
                )

                verify_completed_output(self.stores, output)
                _LOGGER.info(
                    "repeated Pass 2 run found finalized checkpoint; reusing persisted output "
                    "without reading completion LMDB run_id=%s checkpoint_status=%s "
                    "lmdb_path=%s completion_lmdb_read=false restored_episodes=%d "
                    "scheduled_episodes=0",
                    run_id,
                    previous.status,
                    database_path,
                    output.total_episodes,
                    extra={
                        "event": "checkpoint.finalized_reused",
                        "component": "multipass.pass2",
                        "episode_count": output.total_episodes,
                        "checkpoint_fields": CheckpointLogFields(
                            status=previous.status,
                            lmdb_path=str(database_path),
                            completion_lmdb_read=False,
                            total_episodes=output.total_episodes,
                            restored_episodes=output.total_episodes,
                            scheduled_episodes=0,
                            processed_episodes=0,
                            failure_affected_episodes=0,
                            task_skipped_episodes=0,
                            unresolved_episodes=0,
                        ),
                    },
                )
                if episode_progress is not None:
                    episode_progress(output.total_episodes, True)
                return Pass2RunResult(
                    run_id,
                    pass2_plan,
                    ExecutionResult((), (), ()),
                    output,
                    restored_episodes=output.total_episodes,
                    processed_episodes=0,
                )
            _LOGGER.info(
                "Pass 2 checkpoint resume detected; previous completion LMDB will be read "
                "run_id=%s checkpoint_status=%s lmdb_path=%s",
                run_id,
                previous.status,
                database_path,
                extra={
                    "event": "checkpoint.resume_detected",
                    "component": "multipass.pass2",
                    "checkpoint_fields": CheckpointLogFields(
                        status=previous.status,
                        lmdb_path=str(database_path),
                    ),
                },
            )

        components.writer.validate_frame_detection_outputs(output_plan, run_id)
        governance_schema, catalog_query_profile = loaded.resolve_governance_schema(components)
        if output_plan.collection is not None and len(output_plan.collection.input_roots) > 1:
            catalog_query_profile = catalog_query_profile.for_multi_root()
        if defer_collection_catalog:
            components.writer.catalog_enabled = False
        if frozen_source is not None:
            components.writer.prepare_sealed_source(
                frozen_source,
                run_id=run_id,
                governance_plan_fingerprint=segment_fingerprint,
                governance_schema=governance_schema,
                catalog_query_profile=catalog_query_profile,
            )
        else:
            components.writer.prepare(
                full_plans,
                run_id=run_id,
                governance_plan_fingerprint=segment_fingerprint,
                governance_schema=governance_schema,
                catalog_query_profile=catalog_query_profile,
            )
        if previous is None and not shared:
            create_run_checkpoint(checkpoint_path, record=run_record)
            _LOGGER.info(
                "new Pass 2 checkpoint initialized; completion LMDB starts empty "
                "run_id=%s lmdb_path=%s",
                run_id,
                checkpoint_database_path(checkpoint_path, run_id=run_id),
                extra={
                    "event": "checkpoint.initialized",
                    "component": "multipass.pass2",
                    "checkpoint_fields": CheckpointLogFields(
                        status=run_record.status,
                        lmdb_path=str(checkpoint_database_path(checkpoint_path, run_id=run_id)),
                        completion_lmdb_read=False,
                    ),
                },
            )
        publisher = GovernancePublisher(
            self.stores,
            scratch_root=self.governance_scratch_root,
            router=self.output_router,
        )
        catalog_projector: CatalogProjector | None = None
        catalog_collection = None
        catalog_publisher: CatalogPublisher | None = None
        if components.writer.catalog_enabled:
            collection_target = output_plan.collection
            assert collection_target is not None
            catalog_publisher = CatalogPublisher(
                self.stores,
                router=self.output_router,
                target=collection_target,
            )
            projection_root = self.governance_scratch_root / "catalog-projections" / run_id
            catalog_collection = components.writer.build_catalog_collection(
                root_uri=collection_target.source_root_uri,
                input_roots=collection_target.input_roots,
            )
            catalog_projector = CatalogProjector(
                projection_root.joinpath(*collection_target.identity_path.parts),
                query_profile=components.writer.catalog_query_profile,
                collection=catalog_collection,
            )

        manifests = {manifest.dataset_id: manifest for manifest in dataset_manifests}
        ref_source = Pass2RefSource(manifests)
        decision_transport = (
            TaskDecisionTransport(decisions_store, decisions)
            if pass2_plan.schema_version == PASS2_PLAN_SCHEMA_VERSION
            else None
        )
        driver_expands_tasks = (
            state_store is not None or frozen_source is not None or decision_transport is not None
        )
        operators = tuple(entry.component for entry in pass2_entries)
        if any(entry.kind is not ComponentKind.OPERATOR for entry in pass2_entries):
            raise ContractError("Pass 2 entries after converge must be ordinary operators")
        stages = (
            _Pass2TaskSource() if driver_expands_tasks else ref_source,
            Pass2ReadAndSeedStage(
                components.reader,
                decision_stage_name=decisions.segment,
            ),
            *operators,
            components.writer,
        )
        if any(not isinstance(stage, Stage) for stage in stages):
            raise ContractError("Pass 2 components must implement Stage")
        pipeline = Pipeline.from_stages(
            cast(tuple[Stage[object, object], ...], stages), name="pass2"
        )

        retry_allowed = allows_pipeline_rebuild(pipeline)
        pending = TaskOwnershipIndex(self.governance_scratch_root / "pass2-ownership.sqlite")
        result_checkpoint_path = shared_checkpoint_path if shared else checkpoint_path
        assert result_checkpoint_path is not None
        actor_scope = "stage2" if shared else checkpoint_scope
        local_state_transport = TaskStateTransport()
        with self.cluster_client:
            actor = create_or_get_checkpoint_actor(
                result_checkpoint_path,
                run_id=run_id,
                map_size=self.checkpoint_lmdb_map_size,
                result_protocol=self.checkpoint_result_protocol,
                actor_scope=actor_scope,
                shared_datasets=shared,
            )
            stream_finalization: GovernanceFinalizationSession | None = None
            try:
                if checkpoint_binding is not None:
                    import ray

                    ray.get(actor.register_dataset_binding.remote(checkpoint_binding.to_dict()))
                    prepared_output = ray.get(
                        actor.get_dataset_output.remote(checkpoint_binding.dataset_id)
                    )
                    if prepared_output is not None:
                        from recipe.govern.pipeline.multipass.dataset_completion import (
                            _validate_output_coverage,
                            verify_completed_output,
                        )

                        output = GovernanceCollectionWriteResult.from_checkpoint_dict(
                            prepared_output
                        )
                        _validate_output_coverage(
                            output,
                            dataset_id=checkpoint_binding.dataset_id,
                            dataset_uri=dataset_manifests[0].dataset_uri,
                            episode_count=checkpoint_binding.episode_count,
                            run_id=run_id,
                        )
                        verify_completed_output(self.stores, output)
                        if episode_progress is not None:
                            episode_progress(output.total_episodes, True)
                        return Pass2RunResult(
                            run_id,
                            pass2_plan,
                            ExecutionResult((), (), ()),
                            output,
                            output.total_episodes,
                            0,
                            checkpoint_binding=checkpoint_binding.to_dict(),
                        )
                restored_counter = [0]
                progress_lock = Lock()
                # A retry can read shards written earlier in this very attempt.
                # Track shard IDs (only when retries are possible), never Episode UIDs.
                fresh_shards: set[str] | None = (
                    set()
                    if episode_progress is not None and failure_policy.max_attempts > 1
                    else None
                )
                restored_this_scan = 0
                restored_reported = 0

                def observe_prior(descriptor: ResultShardDescriptor, count: int) -> None:
                    nonlocal restored_this_scan, restored_reported
                    assert episode_progress is not None
                    with progress_lock:
                        if fresh_shards is not None and descriptor.shard_id in fresh_shards:
                            return
                        restored_this_scan += count
                        if restored_this_scan > restored_reported:
                            episode_progress(restored_this_scan - restored_reported, True)
                            restored_reported = restored_this_scan

                dataset_uris = {
                    manifest.dataset_id: manifest.dataset_uri for manifest in dataset_manifests
                }
                result_files = ResultShardFiles(result_checkpoint_path, run_id=run_id)
                failures: list[FailedTask] = []
                skipped: list[SkippedTask] = []
                import ray

                stream_finalization = (
                    GovernanceFinalizationSession(
                        components.writer,
                        publisher=publisher,
                        output_plan=output_plan,
                        catalog_projector=catalog_projector,
                        catalog_collection=catalog_collection,
                        catalog_publisher=catalog_publisher,
                        project_from_spool=True,
                        retain_inputs=True,
                        preserve_inputs=True,
                        reuse_scratch=True,
                        file_executor=None
                        if execution_service is None
                        else execution_service.publication_executor(publisher.file_work_workers),
                    )
                    if self.result_consumer is not None
                    else None
                )
                buffered_inputs: dict[str, dict[str, object]] = {}

                def retain_task_sql(item: GovernanceTaskResult) -> dict[str, object]:
                    from recipe.common.core.models import EpisodeRef
                    from recipe.govern.governance.sqlite_inputs import input_files_proof

                    assert stream_finalization is not None
                    task = EpisodeRefTask(
                        tuple(
                            EpisodeRef(
                                row.episode_uid,
                                row.source_ref,
                                frame_count=row.frame_count,
                                task_names=row.task_names,
                            )
                            for row in item.rows
                        )
                    )
                    if task.task_id != item.task_id:
                        raise DataInvariantError(
                            "final Task SQL differs from original Task identity"
                        )
                    paths = {
                        f"governance/{path.name}": path
                        for path in stream_finalization.task_input_paths(task)
                    }
                    prior = ray.get(actor.lookup_local_inputs.remote([item.task_id]))[0]
                    if prior is not None:
                        current = input_files_proof(paths)
                        if current != prior:
                            raise DataInvariantError("retained final Task SQL binding differs")
                        return cast(dict[str, object], current)
                    ray.get(actor.invalidate_inputs.remote([item.task_id]))
                    stream_finalization.discard_task_inputs(task)
                    stream_finalization.append_many((item,), advance=False)
                    proof = input_files_proof(paths, initialize=True)
                    assert proof is not None
                    return proof

                def restore_task_sql(
                    item: GovernanceTaskResult,
                    descriptor: ResultShardDescriptor,
                    binding_proof: dict[str, object] | None,
                ) -> None:
                    proof = retain_task_sql(item)
                    ray.get(
                        actor.commit_replayed_task.remote(
                            descriptor.to_dict(),
                            item.task_id,
                            proof,
                            binding_proof,
                        )
                    )

                buffered: list[GovernanceTaskResult] = []
                buffered_identities: list[TaskResultIdentity] = []
                buffered_bytes = 0
                buffered_bindings: dict[str, dict[str, object]] = {}

                def flush_results() -> tuple[str, ...]:
                    nonlocal buffered_bytes
                    if not buffered:
                        return ()
                    import ray

                    descriptor = result_files.write(
                        buffered,
                        plan_fingerprint=segment_fingerprint,
                        source_fingerprint=source_fingerprint,
                        task_identities=buffered_identities,
                    )
                    if stream_finalization is not None and execution_service is None:
                        buffered_inputs.update(
                            {item.task_id: retain_task_sql(item) for item in buffered}
                        )
                    if checkpoint_binding is None:
                        ray.get(
                            actor.commit_result_shard.remote(
                                descriptor.to_dict(),
                                buffered_inputs or None,
                            )
                        )
                    else:
                        ray.get(
                            actor.commit_result_shard.remote(
                                descriptor.to_dict(),
                                buffered_inputs or None,
                                task_bindings=buffered_bindings,
                            )
                        )
                    if episode_progress is not None:
                        with progress_lock:
                            if fresh_shards is not None:
                                fresh_shards.add(descriptor.shard_id)
                            episode_progress(
                                sum(task.episode_count for task in descriptor.tasks), False
                            )
                    committed = tuple(item.task_id for item in buffered)
                    for task_id in committed:
                        if decision_transport is not None:
                            decision_transport.release(task_id)
                        if execution_service is None:
                            local_state_transport.release(task_id)
                    buffered.clear()
                    buffered_inputs.clear()
                    buffered_identities.clear()
                    buffered_bindings.clear()
                    buffered_bytes = 0
                    return committed

                def consume(item: object) -> tuple[str, ...]:
                    nonlocal buffered_bytes
                    committed: tuple[str, ...] = ()
                    if isinstance(item, FailedTask):
                        failures.append(item)
                    elif isinstance(item, SkippedTask):
                        skipped.append(item)
                    else:
                        _require_governance_result(item)
                        assert isinstance(item, GovernanceTaskResult)
                        binding = _validate_owned_result(pending, item)
                        writer = cast(GovernanceSidecarWriter, components.writer)
                        item = writer.commit_task_artifacts(item, output_plan)
                        pending.remove_task(item.task_id)
                        identity, encoded_size = encode_task_result_identity(item)
                        if encoded_size > DEFAULT_RESULT_SHARD_MAX_BYTES:
                            raise DataInvariantError("one Pass 2 Task exceeds result shard budget")
                        if (
                            buffered
                            and buffered_bytes + encoded_size > DEFAULT_RESULT_SHARD_MAX_BYTES
                        ):
                            committed += flush_results()
                        buffered.append(item)
                        if checkpoint_binding is not None:
                            assert binding is not None
                            buffered_bindings[item.task_id] = binding
                        buffered_identities.append(identity)
                        buffered_bytes += encoded_size
                        if (
                            buffered_bytes >= DEFAULT_RESULT_SHARD_MAX_BYTES
                            or stream_finalization is not None
                        ):
                            committed += flush_results()
                    return committed

                def flush_steps() -> Generator[Future[Any], None, tuple[str, ...]]:
                    if not buffered:
                        return ()
                    assert execution_service is not None
                    if stream_finalization is not None:
                        buffered_inputs.update(
                            {item.task_id: retain_task_sql(item) for item in buffered}
                        )
                    future = execution_service.submit_commit(flush_results)
                    yield future
                    return cast(tuple[str, ...], future.result())

                def consume_steps(item: object) -> Generator[Future[Any], None, tuple[str, ...]]:
                    nonlocal buffered_bytes
                    if isinstance(item, (FailedTask, SkippedTask)):
                        return consume(item)
                    _require_governance_result(item)
                    assert isinstance(item, GovernanceTaskResult)
                    assert execution_service is not None
                    binding = _validate_owned_result(pending, item)
                    writer = cast(GovernanceSidecarWriter, components.writer)
                    artifact_result = execution_service.submit_commit(
                        lambda: writer.commit_task_artifacts(
                            cast(GovernanceTaskResult, item), output_plan
                        )
                    )
                    yield artifact_result
                    item = artifact_result.result()
                    assert isinstance(item, GovernanceTaskResult)
                    pending.remove_task(item.task_id)
                    identity, encoded_size = encode_task_result_identity(item)
                    if encoded_size > DEFAULT_RESULT_SHARD_MAX_BYTES:
                        raise DataInvariantError("one Pass 2 Task exceeds result shard budget")
                    committed: tuple[str, ...] = ()
                    if buffered and buffered_bytes + encoded_size > DEFAULT_RESULT_SHARD_MAX_BYTES:
                        committed += yield from flush_steps()
                    buffered.append(item)
                    if checkpoint_binding is not None:
                        assert binding is not None
                        buffered_bindings[item.task_id] = binding
                    buffered_identities.append(identity)
                    buffered_bytes += encoded_size
                    if (
                        buffered_bytes >= DEFAULT_RESULT_SHARD_MAX_BYTES
                        or stream_finalization is not None
                    ):
                        committed += yield from flush_steps()
                    return committed

                def consume_static(item: object) -> None:
                    consume(item)

                def flush_static() -> None:
                    flush_results()

                for attempt in range(failure_policy.max_attempts):
                    pending.clear()
                    restored_counter[0] = 0
                    restored_this_scan = 0
                    try:
                        descriptors = _iter_shard_resume_descriptors(
                            plan_store=plan_store,
                            manifest=pass2_plan,
                            actor=actor,
                            files=result_files,
                            dataset_uris=dataset_uris,
                            pending=pending,
                            restored_counter=restored_counter,
                            restored_result_consumer=(
                                restore_task_sql if stream_finalization is not None else None
                            ),
                            restored_episode_consumer=(
                                None if episode_progress is None else observe_prior
                            ),
                            frozen_source=frozen_source if shared else None,
                            checkpoint_binding=checkpoint_binding,
                            execution_service=execution_service,
                        )
                        tasks_to_execute = (
                            _iter_state_tasks(
                                descriptors,
                                ref_source,
                                state_store,
                                frozen_source=frozen_source,
                                execution_service=execution_service,
                                state_transport=local_state_transport,
                                decision_transport=decision_transport,
                            )
                            if driver_expands_tasks
                            else descriptors
                        )

                        def task_identity(task: object) -> str:
                            return (
                                task.task_id
                                if isinstance(task, Pass2EpisodeRefTask)
                                else cast(Pass2PlanShardTask, task).logical_shard_id
                            )

                        def task_uids(task: object) -> tuple[str, ...]:
                            return (
                                task.episode_uids
                                if isinstance(task, Pass2EpisodeRefTask)
                                else cast(Pass2PlanShardTask, task).pending_episode_uids
                            )

                        if execution_service is None:
                            execution = self.executor.execute_task_stream(
                                pipeline,
                                failure_policy=failure_policy,
                                tasks=tasks_to_execute,
                                run_id=run_id,
                                checkpoint_enabled=False,
                                terminal_event_consumer=consume_static,
                                stream_completion_consumer=flush_static,
                                task_identity=task_identity,
                                task_uids=task_uids,
                            )
                        else:
                            from recipe.govern.stages.writers.prepared_view import (
                                GovernanceWriterView,
                            )

                            assert checkpoint_binding is not None
                            writer_view = GovernanceWriterView.from_writer(
                                components.writer,
                                dataset_manifests[0].dataset_uri,
                                plan_fingerprint=segment_fingerprint,
                                source_fingerprint=source_fingerprint,
                            )
                            execution = yield from execution_service.execute_task_stream_steps(
                                pipeline,
                                failure_policy=failure_policy,
                                tasks=tasks_to_execute,
                                run_id=run_id,
                                terminal_event_consumer=consume_steps,
                                stream_completion_consumer=flush_steps,
                                task_identity=task_identity,
                                task_uids=task_uids,
                                binding=checkpoint_binding,
                                writer_view=writer_view,
                            )
                        if execution_service is None:
                            flush_results()
                        else:
                            yield from flush_steps()
                        break
                    except Exception as error:
                        # This attempt is isolated and its source has been stopped.
                        # Complete received Tasks are committed before reopening the plan.
                        if execution_service is None:
                            flush_results()
                        else:
                            yield from flush_steps()
                        recoverable = (
                            retry_allowed
                            and not isinstance(error, OomCircuitBreakerError)
                            and (
                                isinstance(error, WorkerExecutionError)
                                or extract_oom_evidence(error) is not None
                            )
                        )
                        if not recoverable or attempt + 1 >= failure_policy.max_attempts:
                            raise
                restored_count = restored_counter[0]
                if previous is not None:
                    _LOGGER.info(
                        "Pass 2 completion LMDB read completed run_id=%s "
                        "checkpoint_status=%s lmdb_path=%s total_episodes=%d "
                        "restored_episodes=%d scheduled_episodes=%d",
                        run_id,
                        previous.status,
                        checkpoint_database_path(checkpoint_path, run_id=run_id),
                        pass2_plan.total_count,
                        restored_count,
                        pass2_plan.total_count - restored_count,
                        extra={
                            "event": "checkpoint.resume_accounted",
                            "component": "multipass.pass2",
                            "episode_count": pass2_plan.total_count,
                            "checkpoint_fields": CheckpointLogFields(
                                status=previous.status,
                                lmdb_path=str(
                                    checkpoint_database_path(checkpoint_path, run_id=run_id)
                                ),
                                completion_lmdb_read=True,
                                total_episodes=pass2_plan.total_count,
                                restored_episodes=restored_count,
                                scheduled_episodes=pass2_plan.total_count - restored_count,
                            ),
                        },
                    )
                if failures:
                    failed = failures[0]
                    raise ExecutionError(
                        f"Pass 2 stopped with {len(failures)} failed task(s); "
                        f"first failure: {failed.message}",
                        context=ExecutionContext(
                            stage_name=failed.stage_name,
                            task_id=failed.task_id,
                            run_id=run_id,
                        ),
                        category=failed.category,
                    )
                if skipped:
                    raise ContractError(
                        "Pass 2 Writer finalization cannot complete when task-level "
                        "skips are present"
                    )
                pending.verify_complete()
                if components.aggregate_stages:

                    def dataset_results(uri: str) -> Iterator[GovernanceTaskResult]:
                        return _iter_all_shard_results(
                            plan_store=plan_store,
                            manifest=pass2_plan,
                            actor=actor,
                            files=result_files,
                            dataset_uris=dataset_uris,
                            dataset_uri=uri,
                        )

                    inputs = (
                        aggregate_inputs(frozen_source, dataset_results)
                        if frozen_source is not None
                        else aggregate_plan_inputs(full_plans, dataset_results)
                    )
                    aggregate_checkpoint = AggregateCheckpoint(
                        root=checkpoint_run_directory(result_checkpoint_path, run_id=run_id),
                        actor=actor,
                        fingerprint=f"{segment_fingerprint}:{source_fingerprint}",
                        stores=self.stores,
                    )
                    if aggregate_phase is None:
                        operator_results = execute_aggregates(
                            inputs,
                            stages=cast(
                                tuple[DatasetAggregateStage, ...], components.aggregate_stages
                            ),
                            executor=self.executor,
                            run_id=run_id,
                            failure_policy=failure_policy,
                            checkpoint=aggregate_checkpoint,
                        )
                    else:
                        (aggregate_input,) = tuple(inputs)
                        result = aggregate_phase(aggregate_input, aggregate_checkpoint)
                        yield result
                        operator_results = {aggregate_input.manifest.dataset_uri: result.result()}
                    components.writer.merge_dataset_operator_results(operator_results)
                final_results = _iter_all_shard_results(
                    plan_store=plan_store,
                    manifest=pass2_plan,
                    actor=actor,
                    files=result_files,
                    dataset_uris=dataset_uris,
                )
                try:
                    finalization = stream_finalization or GovernanceFinalizationSession(
                        components.writer,
                        publisher=publisher,
                        output_plan=output_plan,
                        catalog_projector=catalog_projector,
                        catalog_collection=catalog_collection,
                        catalog_publisher=catalog_publisher,
                        project_from_spool=True,
                        file_executor=(
                            None
                            if execution_service is None
                            else execution_service.publication_executor(publisher.file_work_workers)
                        ),
                    )
                    try:
                        if stream_finalization is None:
                            if execution_service is None:
                                finalization.append_many(final_results)
                            else:
                                yield from _ingest_publication_steps(
                                    final_results,
                                    finalization,
                                    execution_service,
                                    dataset_manifests[0].dataset_id,
                                )
                        if execution_service is not None:
                            dataset_id = dataset_manifests[0].dataset_id
                            finalization.request_dataset_completion(dataset_id)
                            while not finalization.poll_dataset_publication(dataset_id):
                                yield finalization.progress_future()
                        output = finalization.finish()
                    finally:
                        try:
                            finalization.close(drain=False)
                        finally:
                            if execution_service is not None:
                                execution_service.finish_publication(
                                    dataset_manifests[0].dataset_id
                                )
                except GovernanceFinalizationError:
                    if not shared:
                        mark_run_checkpoint_incomplete(checkpoint_path, record=run_record)
                    raise
                processed = output.total_episodes - restored_count
                if checkpoint_binding is not None:
                    import ray

                    ray.get(
                        actor.record_dataset_output.remote(
                            checkpoint_binding.dataset_id,
                            checkpoint_binding.digest,
                            output.to_checkpoint_dict(),
                        )
                    )
                if not shared:
                    finalize_run_checkpoint(
                        checkpoint_path,
                        record=run_record,
                        output_summary=output.to_checkpoint_dict(),
                    )
                    import ray

                    ray.get(actor.reclaim_finalized_result_shards.remote())
                return Pass2RunResult(
                    run_id,
                    pass2_plan,
                    execution,
                    output,
                    restored_episodes=restored_count,
                    processed_episodes=processed,
                    checkpoint_binding=(
                        None if checkpoint_binding is None else checkpoint_binding.to_dict()
                    ),
                )
            except BaseException:
                raise
            finally:
                if stream_finalization is not None:
                    stream_finalization.close(drain=False)
                pending.close()
                local_state_transport.close()
                if decision_transport is not None:
                    decision_transport.close()
                if not shared:
                    shutdown_checkpoint_actor(run_id=run_id, actor_scope=checkpoint_scope)


def _records_for_shard(
    store: CommittedControlStore, shard: ControlShard
) -> tuple[Pass2PlanRecord, ...]:
    return tuple(store.iter_pass2_plan_shard(shard))


def _logical_pass2_plan_digest(store: CommittedControlStore, manifest: Pass2PlanManifest) -> str:
    digest = hashlib.sha256()
    for shard in manifest.shards:
        for record in store.iter_pass2_plan_shard(shard):
            digest.update(canonical_json_bytes(record.to_dict()))
            digest.update(b"\n")
    return digest.hexdigest()


def _source_task_groups(
    records: tuple[Pass2PlanRecord, ...],
) -> Iterator[tuple[str, tuple[Pass2PlanRecord, ...]]]:
    current_id: str | None = None
    group: list[Pass2PlanRecord] = []
    for record in records:
        if current_id is not None and record.source_task_id != current_id:
            yield current_id, tuple(group)
            group.clear()
        current_id = record.source_task_id
        group.append(record)
    if current_id is not None:
        yield current_id, tuple(group)


def _validate_shard_result(
    result: GovernanceTaskResult,
    dataset_uri: str,
    records: tuple[Pass2PlanRecord, ...],
) -> None:
    expected = {record.episode_uid: record.source_order for record in records}
    actual = {row.episode_uid: row.source_ref.source_order for row in result.rows}
    if result.dataset_uri != dataset_uri or len(actual) != len(result.rows) or actual != expected:
        raise DataInvariantError("Pass 2 Writer result differs from frozen Task coverage")


def _coverage_digest(dataset_uri: str, rows: Iterable[tuple[str, int]]) -> str:
    source_orders: dict[str, int] = {}
    for uid, source_order in rows:
        if uid in source_orders:
            raise DataInvariantError("Pass 2 Writer result differs from frozen Task coverage")
        source_orders[uid] = source_order
    return digest((dataset_uri, source_orders))


def _validate_owned_result(
    pending: TaskOwnershipIndex, result: GovernanceTaskResult
) -> dict[str, object] | None:
    expected, binding = cast(list[Any], pending.get(result.task_id))
    actual = _coverage_digest(
        result.dataset_uri, ((row.episode_uid, row.source_ref.source_order) for row in result.rows)
    )
    if actual != expected:
        raise DataInvariantError("Pass 2 Writer result differs from frozen Task coverage")
    return cast(dict[str, object] | None, binding)


def _lookup_shard_tasks(
    actor: Any, task_ids: tuple[str, ...]
) -> tuple[dict[str, object] | None, ...]:
    import ray

    found: list[dict[str, object] | None] = []
    source = iter(task_ids)
    while batch := tuple(islice(source, 256)):
        values = ray.get(actor.lookup_result_tasks.remote(list(batch)))
        if len(values) != len(batch):
            raise DataInvariantError("Pass 2 Task lookup count differs")
        found.extend(values)
    return tuple(found)


def _iter_shard_resume_descriptors(
    *,
    plan_store: CommittedControlStore,
    manifest: Pass2PlanManifest,
    actor: Any,
    files: ResultShardFiles,
    dataset_uris: dict[str, str],
    pending: TaskOwnershipIndex,
    restored_counter: list[int],
    restored_result_consumer: Any = None,
    restored_episode_consumer: Callable[[ResultShardDescriptor, int], None] | None = None,
    frozen_source: TaskPlanSource | None = None,
    checkpoint_binding: DatasetCheckpointBinding | None = None,
    execution_service: Stage2ExecutionService | None = None,
) -> Iterator[Pass2PlanShardTask | Future[Any]]:
    locations = (
        iter(())
        if frozen_source is None
        else (
            value
            for dataset in frozen_source.manifests
            for value in frozen_source.iter_task_locations(dataset)
        )
    )
    for shard in manifest.shards:
        records = _records_for_shard(plan_store, shard)
        groups = tuple(_source_task_groups(records))
        lookups = _lookup_shard_tasks(actor, tuple(task_id for task_id, _ in groups))
        excluded: list[str] = []
        scheduled: list[str] = []
        dataset_uri = dataset_uris[shard.dataset_id]
        for (task_id, task_records), raw in zip(groups, lookups, strict=True):
            proof: dict[str, object] | None = None
            if checkpoint_binding is not None:
                location = next(locations, None)
                if location is None or location[0] != task_id or location[4] != len(task_records):
                    raise DataInvariantError("Pass 2 Task differs from its frozen plan location")
                proof = {
                    "dataset_id": shard.dataset_id,
                    "binding_digest": checkpoint_binding.digest,
                    "path": location[1],
                    "offset": location[2],
                    "length": location[3],
                }
            if raw is None:
                coverage = _coverage_digest(
                    dataset_uri,
                    ((record.episode_uid, record.source_order) for record in task_records),
                )
                pending.register(
                    task_id,
                    task_id=task_id,
                    payload=(coverage, proof),
                )
                scheduled.extend(record.episode_uid for record in task_records)
                continue
            descriptor = ResultShardDescriptor.from_dict(raw)
            workspace = 0
            replay: AbstractContextManager[Any]
            if execution_service is None:
                replay = nullcontext()
            else:
                workspace = files.estimate_task_workspace(descriptor, task_id)
                replay = yield from execution_service.replay_workspace_steps(
                    shard.dataset_id, workspace
                )
            with replay:
                if execution_service is not None:
                    execution_service.record_workspace(
                        shard.dataset_id, workspace, len(task_records)
                    )
                results = tuple(files.iter_results(descriptor, task_id=task_id))
                if len(results) != 1 or results[0].task_id != task_id:
                    raise DataInvariantError("committed Pass 2 shard lacks its planned Task")
                _validate_shard_result(results[0], dataset_uri, task_records)
                if restored_result_consumer is not None:
                    restored_result_consumer(results[0], descriptor, proof)
                del results
            excluded.extend(record.episode_uid for record in task_records)
            restored_counter[0] += len(task_records)
            if restored_episode_consumer is not None:
                restored_episode_consumer(descriptor, len(task_records))
        if scheduled:
            base = Pass2PlanShardTask.from_shard(root=plan_store.root, shard=shard)
            yield replace(
                base,
                excluded_episode_uids=tuple(excluded),
                pending_episode_uids=tuple(scheduled),
            )


def _iter_state_tasks(
    descriptors: Iterator[Pass2PlanShardTask | Future[Any]],
    ref_source: Pass2RefSource,
    state_store: TaskStateStore | None,
    *,
    frozen_source: TaskPlanSource | None = None,
    execution_service: Stage2ExecutionService | None = None,
    state_transport: TaskStateTransport | None = None,
    decision_transport: TaskDecisionTransport | None = None,
) -> Iterator[Pass2EpisodeRefTask | Future[Any]]:
    tasks = (
        _iter_frozen_pass2_tasks(descriptors, frozen_source)
        if frozen_source is not None
        else _expand_ref_tasks(descriptors, ref_source)
    )
    for task in tasks:
        if isinstance(task, Future):
            yield task
            continue
        if decision_transport is not None and any(row.decision_ref for row in task.plan_records):
            if execution_service is None:
                shards = decision_transport.publish(task.task_id, task.plan_records)
            else:
                ready = execution_service.submit_input_preparation(
                    decision_transport.publish, task.task_id, task.plan_records
                )
                yield ready
                shards = ready.result()
            task = replace(task, decision_shards=shards)
        if state_store is not None:
            if execution_service is not None:
                prepared = execution_service.publish_task_state(
                    state_store,
                    task_id=task.task_id,
                    source_task_id=task.source_task_id,
                    task_digest=task.source_task_digest,
                    positions=task.episode_positions,
                )
                yield prepared
                yield replace(task, state_reference=prepared.result())
                continue
            if state_transport is not None:
                yield replace(
                    task,
                    state_reference=state_transport.publish(
                        state_store,
                        task_id=task.task_id,
                        source_task_id=task.source_task_id,
                        task_digest=task.source_task_digest,
                        positions=task.episode_positions,
                    ),
                )
                continue
            wanted = set(task.episode_positions)
            states = {
                position: state
                for position, state in state_store.iter_states(
                    task.source_task_id, task_digest=task.source_task_digest
                )
                if position in wanted
            }
            if set(states) != wanted:
                raise DataInvariantError("Pass 2 original position exceeds first-stage Task state")
            task = replace(
                task,
                episode_states=tuple(states[position] for position in task.episode_positions),
            )
        yield task
    if decision_transport is not None:
        decision_transport.finish_input()


def _descriptor_records(descriptor: Pass2PlanShardTask) -> tuple[Pass2PlanRecord, ...]:
    parsed = urlsplit(descriptor.plan_uri)
    if parsed.scheme not in {"", "file"} or parsed.netloc not in {"", "localhost"}:
        raise DataInvariantError("Pass 2 control plan must be readable on the Driver")
    path = Path(unquote(parsed.path))
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != descriptor.sha256:
            raise DataInvariantError(f"Pass2Plan shard digest mismatch: {path}")
        records = tuple(
            Pass2PlanRecord.from_dict(json.loads(line)) for line in payload.splitlines()
        )
    except (OSError, ValueError, TypeError) as error:
        raise DataInvariantError(f"cannot load frozen Pass2Plan shard {path}: {error}") from error
    if len(records) != descriptor.row_count:
        raise DataInvariantError("Pass2Plan shard row_count mismatch")
    if any(record.dataset_id != descriptor.dataset_id for record in records):
        raise DataInvariantError("Pass2Plan shard contains a different Dataset")
    if any(
        current.source_order <= previous.source_order
        for previous, current in zip(records, records[1:], strict=False)
    ):
        raise DataInvariantError("Pass2Plan shard source_order values must be ascending")
    if records and (records[0].source_order, records[-1].source_order) != (
        descriptor.first_source_order,
        descriptor.last_source_order,
    ):
        raise DataInvariantError("Pass2Plan shard source-order bounds differ")
    observed = {record.episode_uid for record in records}
    excluded = set(descriptor.excluded_episode_uids)
    if excluded - observed:
        raise DataInvariantError("Pass2Plan excludes Episode IDs outside the shard")
    if (
        descriptor.pending_episode_uids
        and set(descriptor.pending_episode_uids) != observed - excluded
    ):
        raise DataInvariantError("Pass2Plan pending Episode IDs differ from frozen coverage")
    return records


def _validate_original_task(original: EpisodeRefTask, records: tuple[Pass2PlanRecord, ...]) -> None:
    if len(original.episode_refs) != len(records):
        raise DataInvariantError("Pass2Plan group does not cover its complete original Task")
    for ref, record in zip(original.episode_refs, records, strict=True):
        expected = (
            ref.episode_uid,
            ref.source_ref.source_order,
            ref.frame_count,
            ref.task_names,
            ref.task_indices,
            ref.source_ref.data_version,
            ref.source_ref.data_size_bytes,
            ref.source_ref.data_sha256,
        )
        actual = (
            record.episode_uid,
            record.source_order,
            record.frame_count,
            record.task_names,
            record.task_indices,
            record.data_version,
            record.data_size_bytes,
            record.data_sha256,
        )
        if actual != expected:
            raise DataInvariantError("Pass2Plan record differs from original frozen Task")


def _iter_frozen_pass2_tasks(
    descriptors: Iterator[Pass2PlanShardTask | Future[Any]], frozen_source: TaskPlanSource
) -> Iterator[Pass2EpisodeRefTask | Future[Any]]:
    from recipe.govern.pipeline.multipass.task_state import task_state_identity

    manifests = {manifest.dataset_id: manifest for manifest in frozen_source.manifests}
    original_tasks = (
        task
        for manifest in sorted(frozen_source.manifests, key=lambda item: item.dataset_id)
        for task in frozen_source.iter_dataset_tasks(manifest)
    )
    for descriptor in descriptors:
        if isinstance(descriptor, Future):
            yield descriptor
            continue
        if descriptor.dataset_id not in manifests:
            raise DataInvariantError("Pass2Plan references an unknown frozen Dataset")
        manifest = manifests[descriptor.dataset_id]
        excluded = set(descriptor.excluded_episode_uids)
        for task_id, records in _source_task_groups(_descriptor_records(descriptor)):
            original = next(original_tasks, None)
            while original is not None and original.task_id != task_id:
                original = next(original_tasks, None)
            if original is None:
                raise DataInvariantError("Pass 2 Task is not in the original frozen plan")
            if any(
                ref.source_ref.dataset_uri != manifest.dataset_uri for ref in original.episode_refs
            ):
                raise DataInvariantError("Pass 2 frozen Task crosses Dataset identity")
            _validate_original_task(original, records)
            positions = tuple(
                position
                for position, ref in enumerate(original.episode_refs)
                if ref.episode_uid not in excluded
            )
            if positions:
                yield Pass2EpisodeRefTask(
                    episode_refs=tuple(original.episode_refs[position] for position in positions),
                    plan_records=tuple(records[position] for position in positions),
                    source_task_id=task_id,
                    episode_positions=positions,
                    source_task_digest=task_state_identity(original.episode_refs),
                    dataset_operator_results=dict(original.dataset_operator_results),
                )


def _iter_all_shard_results(
    *,
    plan_store: CommittedControlStore,
    manifest: Pass2PlanManifest,
    actor: Any,
    files: ResultShardFiles,
    dataset_uris: dict[str, str],
    dataset_uri: str | None = None,
) -> Iterator[GovernanceTaskResult]:
    for shard in manifest.shards:
        if dataset_uri is not None and dataset_uris[shard.dataset_id] != dataset_uri:
            continue
        groups = tuple(_source_task_groups(_records_for_shard(plan_store, shard)))
        lookups = _lookup_shard_tasks(actor, tuple(task_id for task_id, _ in groups))
        for (task_id, records), raw in zip(groups, lookups, strict=True):
            if raw is None:
                raise DataInvariantError("Pass 2 finalization lacks a committed Task")
            descriptor = ResultShardDescriptor.from_dict(raw)
            results = tuple(files.iter_results(descriptor, task_id=task_id))
            if len(results) != 1 or results[0].task_id != task_id:
                raise DataInvariantError("Pass 2 committed Task result is missing")
            _validate_shard_result(results[0], dataset_uris[shard.dataset_id], records)
            yield results[0]
            del results


def _require_governance_result(value: object) -> None:
    if not isinstance(value, GovernanceTaskResult):
        raise ContractError(
            f"Pass 2 terminal Stage emitted {type(value).__name__}, expected GovernanceTaskResult"
        )


def _expand_ref_tasks(
    descriptors: Iterator[Pass2PlanShardTask | Future[Any]], ref_source: Pass2RefSource
) -> Iterator[Pass2EpisodeRefTask | Future[Any]]:
    for descriptor in descriptors:
        if isinstance(descriptor, Future):
            yield descriptor
        else:
            yield from ref_source.process(descriptor)


def _ingest_publication_steps(
    results: Iterator[GovernanceTaskResult],
    finalization: GovernanceFinalizationSession,
    service: Stage2ExecutionService,
    dataset_id: str,
) -> Generator[Future[Any], None, None]:
    pending: list[GovernanceTaskResult] = []
    leased = rows = 0

    def flush() -> None:
        nonlocal leased, rows
        try:
            if pending:
                finalization.append_many(pending)
        finally:
            pending.clear()
            service.release_workspace(leased)
            leased = rows = 0

    try:
        while True:
            # Observe before attempting admission so a concurrent release cannot be missed.
            lease = service.try_publication_workspace(dataset_id)
            if lease is None:
                if pending:
                    flush()
                    continue
                else:
                    lease = yield from service.publication_workspace_steps(dataset_id)
            try:
                result = next(results, None)
            except BaseException:
                service.release_workspace(lease)
                raise
            if result is None:
                service.release_workspace(lease)
                break
            pending.append(result)
            leased += lease
            rows += len(result.rows)
            del result
            if rows >= finalization.ingestion_batch_row_limit:
                flush()
                ready: Future[None] = Future()
                ready.set_result(None)
                yield ready
        flush()
    finally:
        if leased:
            pending.clear()
            service.release_workspace(leased)
