"""Driver segment loop for the currently supported multi-pass Recipe shape."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import cast

from recipe.common.core.errors import ConfigurationError, ContractError
from recipe.common.core.models import DatasetManifest
from recipe.common.core.registry import ComponentKind, ComponentRegistry
from recipe.common.observability import RunPhase
from recipe.common.observability.status.input_data import InputDataSummary
from recipe.common.storage import ResolvedOutputPlan, StoreSet, run_bound_store_smoke_checks
from recipe.executor.cluster import ClusterClient, ClusterState
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
from recipe.govern.observability.evidence.runtime import RuntimeEvidenceSession
from recipe.govern.observability.observer import NullRunStatusObserver, RunObserver
from recipe.govern.pipeline.cache_cleanup import CacheCleanupResult, cleanup_after_writer
from recipe.govern.pipeline.multipass.candidate_graph import CandidateGraphReference
from recipe.govern.pipeline.multipass.converge import (
    ConvergeContract,
    ConvergeOp,
    ConvergeOperationIdentity,
    ConvergeRunResult,
    ConvergeRuntime,
)
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeDatasetPublisher,
    ConvergeExecutionMode,
    ConvergeWorkerExecutor,
    converge_execution_mode,
    validate_converge_execution,
)
from recipe.govern.pipeline.multipass.external_provider import (
    CandidateGraphPass1Runner,
    ExternalProviderRunResult,
)
from recipe.govern.pipeline.multipass.inline_sink import InlineEvidenceProjection
from recipe.govern.pipeline.multipass.pass1 import Pass1RunResult
from recipe.govern.pipeline.multipass.pass2 import GovernancePass2Runner, Pass2RunResult
from recipe.govern.pipeline.multipass.provider import ConvergeInputProvider
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.planning import (
    ConvergeSegment,
    ExecutionPlan,
    PipelineSegment,
    compile_execution_plan,
)
from recipe.govern.registry import create_builtin_registry
from recipe.govern.runtime import (
    RuntimeBootstrap,
    RuntimeBootstrapCompiler,
    RuntimeContext,
    RuntimePlan,
    compile_runtime_plan,
    initialize_runtime,
)
from recipe.govern.spec import BoundGovernComponents, ConvergeSpec, GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceCollectionWriteResult, GovernanceSidecarWriter

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DatasetMultiPassResult:
    """Actual committed segment results for one frozen Dataset."""

    manifest: DatasetManifest
    pass1: Pass1RunResult
    converge: ConvergeRunResult
    pass2: Pass2RunResult


@dataclass(frozen=True, slots=True)
class MultiPassRuntimeResult:
    """Driver-visible result of one supported multi-pass execution."""

    run_id: str
    plan: ExecutionPlan
    _pass1: Pass1RunResult | ExternalProviderRunResult | None
    _converge: ConvergeRunResult | None
    _pass2: Pass2RunResult | None
    cleanup: CacheCleanupResult | None = None
    dataset_results: tuple[DatasetMultiPassResult, ...] = ()
    collection_output: GovernanceCollectionWriteResult | None = None
    input_data_summary: InputDataSummary | None = None

    @property
    def pass1(self) -> Pass1RunResult | ExternalProviderRunResult:
        if self._pass1 is not None:
            return self._pass1
        if len(self.dataset_results) == 1:
            return self.dataset_results[0].pass1
        raise ContractError("multiple Datasets have separate Pass 1 results; use dataset_results")

    @property
    def converge(self) -> ConvergeRunResult:
        if self._converge is not None:
            return self._converge
        if len(self.dataset_results) == 1:
            return self.dataset_results[0].converge
        raise ContractError("multiple Datasets have separate decisions; use dataset_results")

    @property
    def pass2(self) -> Pass2RunResult:
        if self._pass2 is not None:
            return self._pass2
        if len(self.dataset_results) == 1:
            return self.dataset_results[0].pass2
        raise ContractError("multiple Datasets have separate Pass 2 results; use dataset_results")

    @property
    def restored_episodes(self) -> int:
        return (
            sum(item.pass2.restored_episodes for item in self.dataset_results)
            if self.dataset_results
            else self.pass2.restored_episodes
        )

    @property
    def processed_episodes(self) -> int:
        return (
            sum(item.pass2.processed_episodes for item in self.dataset_results)
            if self.dataset_results
            else self.pass2.processed_episodes
        )

    @property
    def execution(self) -> ExecutionResult:
        """Return the final distributed segment execution summary."""

        if not self.dataset_results:
            return self.pass2.execution
        results = tuple(item.pass2.execution for item in self.dataset_results)
        return ExecutionResult(
            tuple(value for result in results for value in result.outputs),
            tuple(value for result in results for value in result.failures),
            tuple(value for result in results for value in result.skipped),
            output_count=sum(cast(int, result.output_count) for result in results),
            failure_count=sum(cast(int, result.failure_count) for result in results),
            skipped_count=sum(cast(int, result.skipped_count) for result in results),
        )

    @property
    def output(self) -> GovernanceCollectionWriteResult:
        return self.collection_output if self.collection_output is not None else self.pass2.output

    @property
    def resume(self) -> None:
        """Keep the single-pass result surface compatible for CLI consumers."""

        return None


class _RetainedClusterContext:
    """Start one ClusterClient lazily and retain it across segment contexts."""

    def __init__(self, client: ClusterClient) -> None:
        self.client = client
        self._lock = threading.Lock()

    def __enter__(self) -> ClusterClient:
        with self._lock:
            if self.client.state is ClusterState.NEW:
                self.client.start()
            elif self.client.state is ClusterState.CLOSED:
                raise ContractError(
                    "multi-pass cluster client was closed before all segments completed"
                )
        return self.client

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback


class MultiPassRuntime:
    """Execute the first general Driver loop over compiled execution segments.

    The current implementation deliberately supports exactly one
    ``PipelineSegment -> ConvergeSegment -> PipelineSegment`` sequence with an
    inline-evidence or external candidate-graph Provider and the Governance
    Writer. Segment
    artifacts are identity-derived under ``EC_RUN_DIR/runs/<run_id>`` and Ray starts lazily:
    completed Pass 1 and Pass 2 segments do not start a cluster merely to prove
    that their committed outputs are reusable.
    """

    def __init__(
        self,
        *,
        registry: ComponentRegistry | None = None,
        cluster_client: ClusterClient | None = None,
        executor: RayDataExecutor | None = None,
        environment: Mapping[str, str] | None = None,
        runtime_plan: RuntimePlan | None = None,
        runtime_context: RuntimeContext | None = None,
        runtime_bootstrap: RuntimeBootstrap | None = None,
        stores: StoreSet | None = None,
        governance_scratch_root: str | Path | None = None,
        decision_shard_size: int = 10_000,
        pass2_plan_shard_size: int = 10_000,
        result_consumer: str | None = None,
        converge_worker_executor: ConvergeWorkerExecutor | None = None,
    ) -> None:
        for name, value in (
            ("decision_shard_size", decision_shard_size),
            ("pass2_plan_shard_size", pass2_plan_shard_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.registry = registry or create_builtin_registry()
        initialized = initialize_runtime(
            environment=environment,
            runtime_plan=runtime_plan,
            runtime_context=runtime_context,
            runtime_bootstrap=runtime_bootstrap,
            stores=stores,
            cluster_client=cluster_client,
            executor=executor,
        )
        self.runtime_plan = initialized.runtime_plan
        self.runtime_context = initialized.runtime_context
        self.storage_plan = initialized.storage_plan
        self.cluster_client = initialized.cluster_client
        self.executor = initialized.executor
        self.stores = initialized.stores
        self.output_router = initialized.output_router
        self.resolved_output_plan: ResolvedOutputPlan | None = None
        self.governance_scratch_root = (
            None if governance_scratch_root is None else Path(governance_scratch_root)
        )
        self.decision_shard_size = decision_shard_size
        self.pass2_plan_shard_size = pass2_plan_shard_size
        self.result_consumer = result_consumer
        self.converge_worker_executor = converge_worker_executor

    def _compile_context(self, run_id: str | None, *, generate: bool) -> RuntimeContext:
        bootstrap = RuntimeBootstrapCompiler(
            runtime_plan=self.runtime_plan,
            stores=self.stores,
            output_router=self.output_router,
            cluster_client=self.cluster_client,
            executor=self.executor,
        ).compile(run_id, generate=generate)
        self.runtime_context = bootstrap.context
        self.storage_plan = bootstrap.storage_plan
        return bootstrap.context

    def _require_context(self, run_id: str) -> RuntimeContext:
        context = self.runtime_context
        if context is None:
            context = self._compile_context(run_id, generate=False)
        if context.run_id != run_id:
            raise ContractError("MultiPassRuntime context run_id differs from execution run_id")
        return context

    def run(
        self,
        recipe: GovernSpec | str | Path,
        *,
        run_id: str | None = None,
    ) -> MultiPassRuntimeResult:
        """Compile and execute one supported multi-pass Recipe."""

        loaded = (
            recipe if isinstance(recipe, GovernSpec) else GovernSpec.from_yaml(recipe)
        ).with_execution_settings()
        loaded.validate_multipass_schedule(self.registry, self.runtime_plan.multipass_schedule)
        components = loaded.bind(self.registry)
        from recipe.executor.ray_data.model_revisions import freeze_worker_model_revisions

        inventory = components.compile_stage_inventory(name=loaded.name)
        freeze_worker_model_revisions(inventory.stages, self.executor, self.cluster_client)
        plan = compile_execution_plan(
            recipe=loaded,
            components=components,
            pipeline=inventory,
            enable_auto_fusion=self.executor.enable_auto_fusion,
            max_failed_episode_ratio=self.runtime_plan.max_failed_episode_ratio,
        )
        if run_id is None:
            context = self.runtime_context
            if context is None:
                context = self._compile_context(None, generate=False)
        else:
            context = self._require_context(run_id)
        return self._run_compiled(
            loaded,
            components=components,
            plan=plan,
            run_id=context.run_id,
        )

    def validate_execution(
        self, *, components: BoundGovernComponents, plan: ExecutionPlan
    ) -> tuple[ConvergeSegment, ConvergeOp]:
        """Validate logical capabilities before either entry point prepares input."""
        components.recipe.validate_multipass_schedule(
            self.registry, self.runtime_plan.multipass_schedule
        )
        _validate_supported_plan(plan, components=components)
        segment = next(item for item in plan.segments if isinstance(item, ConvergeSegment))
        operation = _bound_converge_operation(components, segment=segment)
        if not isinstance(operation, ConvergeOp):
            raise ContractError("registered converge component must implement ConvergeOp")
        _validate_converge_contract(operation, segment=segment)
        if (
            converge_execution_mode(operation) is ConvergeExecutionMode.DATASET_WORKER
            and self.converge_worker_executor is None
        ):
            from recipe.govern.pipeline.multipass.ray_converge import RayConvergeWorkerExecutor

            if self.stores is None:
                raise ConfigurationError("Dataset Worker requires shared coordination storage")
            self.converge_worker_executor = RayConvergeWorkerExecutor(self.stores)
        validate_converge_execution(operation, self.converge_worker_executor)
        if (
            converge_execution_mode(operation) is ConvergeExecutionMode.DATASET_WORKER
            or isinstance(operation, ConvergeDatasetPublisher)
        ) and not isinstance(segment.provider, InlineEvidenceProjection):
            raise ConfigurationError(
                "Dataset execution/publication capabilities require Dataset-scoped inline evidence"
            )
        return segment, operation

    def _run_compiled(
        self,
        recipe: GovernSpec,
        *,
        components: BoundGovernComponents,
        plan: ExecutionPlan,
        run_id: str,
        observer: RunObserver | None = None,
        evidence: RuntimeEvidenceSession | None = None,
    ) -> MultiPassRuntimeResult:
        """Execute an already bound and compiled plan without repeating compilation."""

        run_observer = observer or NullRunStatusObserver()
        converge_segment, operation = self.validate_execution(components=components, plan=plan)
        if not isinstance(components.reader, LeRobotReader):
            raise ConfigurationError("multi-pass Runtime currently requires LeRobotReader")
        if not isinstance(components.writer, GovernanceSidecarWriter):
            raise ConfigurationError(
                "multi-pass Runtime currently requires GovernanceSidecarWriter"
            )
        context = self._require_context(run_id)
        from recipe.common.storage import CacheMode, StorageScope
        from recipe.executor.ray_data.cache_deletion import bind_work_cleanup

        profile = None if self.stores is None else self.stores.profile
        bind_work_cleanup(
            self.cluster_client,
            run_id,
            context.layout.directory / "work-media-cleanup.json",
            work_root=(
                None
                if profile is None
                or profile.worker_scratch_root is None
                or profile.cache is None
                or profile.cache.mode is not CacheMode.RUN_SCOPED
                or profile.cache.scope is not StorageScope.NODE_LOCAL
                else profile.worker_scratch_root / run_id / "media"
            ),
        )
        if not context.plan.run_root_configured:
            raise ConfigurationError("multi-pass Runtime requires EC_RUN_DIR")
        if self.stores is None or self.governance_scratch_root is None:
            raise ConfigurationError(
                "multi-pass Governance Writer requires explicit stores and governance_scratch_root"
            )
        run_directory = context.layout.directory
        checkpoint_config = context.checkpoint
        if checkpoint_config.path is None:
            raise ConfigurationError(
                "multi-pass Runtime requires EC_CHECKPOINT_DIR for Pass 2 recovery"
            )
        if isinstance(converge_segment.provider, InlineEvidenceProjection):
            from recipe.govern.pipeline.multipass.dataset_runtime import run_partitioned

            return run_partitioned(
                self,
                recipe=recipe,
                components=components,
                plan=plan,
                run_id=run_id,
                observer=run_observer,
                evidence=evidence,
            )
        dataset_uris = tuple(
            manifest.dataset_uri for manifest in components.reader.discover_datasets()
        )
        if self.output_router is None:
            raise ConfigurationError("output preflight requires explicit stores")
        output_plan = self.output_router.compile_for_datasets(
            dataset_uris,
            include_catalog=components.writer.catalog_enabled,
        )
        self.resolved_output_plan = output_plan
        context.persist_effective_plan(storage_plan=self.storage_plan, output_plan=output_plan)
        if self.stores is not None:
            smoke_results = run_bound_store_smoke_checks(
                self.stores,
                output_plan,
                run_id=context.run_id,
            )
            if isinstance(evidence, RuntimeEvidenceSession):
                evidence.record_storage_qualification(smoke_results)
        retained_cluster = _RetainedClusterContext(self.cluster_client)
        pass1: Pass1RunResult | ExternalProviderRunResult | None = None
        converge: ConvergeRunResult | None = None
        pass2: Pass2RunResult | None = None
        provider: ConvergeInputProvider | None = None
        decisions_path: Path | None = None
        cleanup: CacheCleanupResult | None = None

        try:
            if any(not uri.startswith("file://") for uri in dataset_uris):
                retained_cluster.__enter__()
            for segment in plan.segments:
                if isinstance(segment, PipelineSegment) and segment.sink == "provider_sink":
                    run_observer.stage(RunPhase.EXECUTING, segment.name)
                    provider_spec = converge_segment.provider
                    if isinstance(provider_spec, CandidateGraphReference):
                        pass1, provider = CandidateGraphPass1Runner().run(
                            reader=components.reader,
                            plan=plan,
                            segment=segment,
                            reference=provider_spec,
                            completion_directory=(run_directory / "segments" / segment.name),
                            run_id=run_id,
                        )
                    else:  # pragma: no cover - Recipe union is closed
                        raise ContractError("unsupported Converge Provider declaration")
                    if pass1.segment != segment.name:
                        raise ContractError("Pass 1 runner returned a result for the wrong segment")
                    run_observer.set_total(
                        pass1.frozen_plan_identity.total_count,
                        stage_name=f"{segment.name}.completed",
                    )
                    continue

                if isinstance(segment, ConvergeSegment):
                    run_observer.stage(RunPhase.EXECUTING, segment.name)
                    if pass1 is None or provider is None:
                        raise ContractError("ConvergeSegment requires a committed provider input")
                    decisions_path = run_directory / "segments" / segment.name / "decisions"
                    converge = ConvergeRuntime().run(
                        run_id=run_id,
                        provider_run_id=provider.manifest.run_id,
                        provider_segment=provider.manifest.segment,
                        segment=segment.name,
                        source_fingerprint=pass1.source_fingerprint,
                        dataset_catalog_digest=(pass1.frozen_plan_identity.dataset_catalog_digest),
                        episode_index_manifest_digest=(
                            pass1.frozen_plan_identity.episode_index_manifest_digest
                        ),
                        provider=provider,
                        operation=operation,
                        operation_identity=ConvergeOperationIdentity(
                            implementation=segment.component_implementation,
                            options=segment.component_parameters,
                        ),
                        output_store=CommittedControlStore(decisions_path),
                        shard_size=self.decision_shard_size,
                    )
                    if converge.completion.segment != segment.name:
                        raise ContractError(
                            "Converge runtime returned a result for the wrong segment"
                        )
                    continue

                if isinstance(segment, PipelineSegment) and segment.sink == "writer":
                    run_observer.stage(RunPhase.EXECUTING, segment.name)
                    if pass1 is None or converge is None or decisions_path is None:
                        raise ContractError("final PipelineSegment requires committed decisions")
                    pass2 = GovernancePass2Runner(
                        max_failed_episode_ratio=plan.failure_policy.max_failed_episode_ratio,
                        registry=self.registry,
                        cluster_client=retained_cluster,
                        executor=self.executor,
                        checkpoint_lmdb_map_size=checkpoint_config.lmdb_map_size_bytes,
                        checkpoint_result_protocol=checkpoint_config.result_protocol,
                        stores=self.stores,
                        output_router=self.output_router,
                        output_plan=output_plan,
                        governance_scratch_root=self.governance_scratch_root,
                        planning_scratch_root=(
                            self.runtime_plan.effective_planning_scratch_root
                            / "runs"
                            / run_id
                            / ".planning"
                            / "multipass"
                            / "pass2_plan"
                        ),
                    ).run(
                        recipe,
                        decisions_path=decisions_path,
                        checkpoint_path=checkpoint_config.path,
                        run_id=run_id,
                        plan_shard_size=self.pass2_plan_shard_size,
                        state_root=getattr(pass1, "state_root", None),
                        state_plan_digest=getattr(pass1, "state_plan_digest", None),
                        state_manifest_digest=getattr(pass1, "state_manifest_digest", None),
                    )
                    for failure in pass2.execution.failures:
                        run_observer.record_failed_task(failure)
                    for skipped in pass2.execution.skipped:
                        run_observer.record_skipped_task(skipped)
                    run_observer.record_progress(
                        total_episodes=pass1.frozen_plan_identity.total_count,
                        restored_episodes=pass2.restored_episodes,
                        processed_episodes=pass2.processed_episodes,
                        failure_affected_episodes=sum(
                            len(failure.episode_uids) for failure in pass2.execution.failures
                        ),
                        task_skipped_episodes=sum(
                            len(skipped.episode_uids) for skipped in pass2.execution.skipped
                        ),
                        stage_name=f"{segment.name}.completed",
                        force=True,
                    )
                    continue

                raise ConfigurationError(
                    f"unsupported multi-pass segment boundary: {segment.to_dict()}"
                )
            if pass2 is None:
                raise ContractError("multi-pass segment loop completed without Pass 2")
            cleanup = cleanup_after_writer(
                output_plan,
                None if self.stores.profile is None else self.stores.profile.cache,
                node_ids=(
                    self.executor.cache_node_ids()
                    if self.cluster_client.state is ClusterState.CONNECTED
                    else ()
                ),
                run_id=run_id,
            )
        finally:
            if self.cluster_client.state is not ClusterState.NEW:
                self.cluster_client.close()

        if pass1 is None or converge is None or pass2 is None:
            raise ContractError("multi-pass segment loop completed without all required results")
        return MultiPassRuntimeResult(run_id, plan, pass1, converge, pass2, cleanup)


def _validate_supported_plan(
    plan: ExecutionPlan,
    *,
    components: BoundGovernComponents,
) -> tuple[PipelineSegment, ConvergeSegment, PipelineSegment]:
    converges = tuple(segment for segment in plan.segments if isinstance(segment, ConvergeSegment))
    if len(converges) != 1:
        raise ConfigurationError(
            "multi-pass Runtime currently supports exactly one ConvergeSegment"
        )
    if len(plan.segments) != 3:
        raise ConfigurationError(
            "multi-pass Runtime currently requires exactly pass1 -> converge -> pass2"
        )
    first, middle, last = plan.segments
    if not isinstance(first, PipelineSegment) or not isinstance(middle, ConvergeSegment):
        raise ConfigurationError("multi-pass execution plan must start with pass1 -> converge")
    if not isinstance(last, PipelineSegment):
        raise ConfigurationError("multi-pass execution plan must end with a PipelineSegment")
    if first.source != "reader" or first.sink != "provider_sink":
        raise ConfigurationError(
            "first multi-pass PipelineSegment must use reader -> provider_sink"
        )
    if isinstance(middle.provider, CandidateGraphReference) and any(
        plan.stages[index].component_kind != "reader" for index in first.stage_indexes
    ):
        raise ConfigurationError(
            "external candidate_graph Provider cannot silently skip Pass 1 operators; "
            "place converge immediately after reader"
        )
    if last.source != "ref_source" or last.sink != "writer":
        raise ConfigurationError("final multi-pass PipelineSegment must use ref_source -> writer")
    if [segment.index for segment in plan.segments] != [0, 1, 2]:
        raise ContractError("multi-pass execution plan segment indexes must be contiguous")
    converge_components = tuple(
        entry for entry in components.pipeline_components if entry.kind is ComponentKind.CONVERGE_OP
    )
    if len(converge_components) != 1:
        raise ContractError("compiled plan and bound converge components disagree")
    return first, middle, last


def _bound_converge_operation(
    components: BoundGovernComponents,
    *,
    segment: ConvergeSegment,
) -> ConvergeOp:
    matches = tuple(
        entry.component
        for entry in components.pipeline_components
        if entry.kind is ComponentKind.CONVERGE_OP
        and isinstance(entry.spec, ConvergeSpec)
        and entry.spec.op == segment.component_name
    )
    if len(matches) != 1:
        raise ContractError(
            f"execution plan must bind exactly one converge component {segment.component_name!r}"
        )
    return cast(ConvergeOp, matches[0])


def _validate_converge_contract(
    operation: ConvergeOp,
    *,
    segment: ConvergeSegment,
) -> ConvergeContract:
    """Reject an incompatible operation before Pass 1 reads any source data."""

    contract = operation.contract
    if not isinstance(contract, ConvergeContract):
        raise ContractError("ConvergeOp.contract must be a ConvergeContract")
    mismatches: list[str] = []
    if contract.provider_kind is not segment.provider.provider_kind:
        mismatches.append(
            "provider_kind "
            f"expected={segment.provider.provider_kind.value!r} "
            f"actual={contract.provider_kind.value!r}"
        )
    if contract.payload_schema_name != segment.provider.payload_schema_name:
        mismatches.append(
            "payload_schema_name "
            f"expected={segment.provider.payload_schema_name!r} "
            f"actual={contract.payload_schema_name!r}"
        )
    if contract.payload_schema_version != segment.provider.payload_schema_version:
        mismatches.append(
            "payload_schema_version "
            f"expected={segment.provider.payload_schema_version!r} "
            f"actual={contract.payload_schema_version!r}"
        )
    if mismatches:
        raise ContractError(
            "registered converge component is incompatible with the declared Provider: "
            + "; ".join(mismatches)
        )
    return contract


def _run_directory(environment: Mapping[str, str], *, run_id: str) -> Path:
    """Compatibility adapter for callers that have not adopted RuntimePlan yet."""

    if "EC_RUN_DIR" not in environment:
        raise ConfigurationError("multi-pass Runtime requires EC_RUN_DIR")
    return compile_runtime_plan(environment).bind(run_id, generate=False).layout.directory
