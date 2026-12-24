"""Formal Driver-side composition of Recipe, cluster, Executor, and Writer."""

from __future__ import annotations

import json
import logging
import os
import platform
import resource
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from recipe.common.core.errors import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    ExecutionContext,
    ExecutionError,
    FailureAction,
    FailureCategory,
    WorkerExecutionError,
)
from recipe.common.core.layout import package_root
from recipe.common.core.models import DatasetManifest, GovernanceOutcome
from recipe.common.core.registry import ComponentRegistry
from recipe.common.core.stage import initialize_stage
from recipe.common.core.tasks import (
    DatasetTask,
    DatasetTaskPlan,
    EpisodeRefTask,
    FailedTask,
    SkippedTask,
)
from recipe.common.observability import (
    CheckpointLogFields,
    CorrelationContext,
    OperationalLoggingHealth,
    RunControlPaths,
    RunPhase,
    bind_log_context,
    bootstrap_operational_logging,
    build_driver_log_manifest,
    current_operational_logging_session,
    ray_log_sources,
    write_log_manifest,
)
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.evidence.config import EvidenceConfigurationError
from recipe.common.observability.finalization_profile import build_finalization_profile
from recipe.common.observability.metrics.prometheus import PrometheusMetricController
from recipe.common.observability.status.input_data import (
    load_input_data_summary,
    log_input_data_summary,
)
from recipe.common.storage import (
    ArtifactRef,
    CacheMode,
    OutputKind,
    ResolvedOutputPlan,
    StoreSet,
    TransferStorageProfile,
    VerificationLevel,
    run_bound_store_smoke_checks,
    uri_contains,
)
from recipe.common.storage.errors import StorageError, StorageNotFoundError
from recipe.common.storage.models import StorageScope, VerificationStatus
from recipe.deployment import DeploymentProfile
from recipe.deployment.checkpoint import CheckpointConfig
from recipe.executor.cluster import ClusterClient, ClusterState, RetainedClusterContext
from recipe.executor.oom import OomCircuitBreakerError, extract_oom_evidence
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
from recipe.govern.checkpoint import (
    RunCheckpointRecord,
    checkpoint_database_path,
    checkpoint_result_spool_directory,
    compute_source_fingerprint,
    compute_task_source_fingerprint,
    create_run_checkpoint,
    finalize_run_checkpoint,
    load_run_checkpoint,
    mark_run_checkpoint_incomplete,
    validate_run_checkpoint,
    validate_run_plan,
)
from recipe.govern.governance import (
    AnnotationDerivationSpool,
    AnnotationFormat,
    AnnotationPublicationError,
    AnnotationPublisher,
    AnnotationPublishResult,
    CatalogCollection,
    CatalogProjectionError,
    CatalogProjector,
    CatalogPublicationError,
    CatalogPublisher,
    CatalogQueryProfile,
    EpisodeDerivation,
    GovernancePublisher,
    GovernanceSchemaDescriptor,
    GovernanceSchemaError,
    validate_governance_run_id,
)
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
from recipe.govern.governance.frame_detections import is_frame_detection_operator
from recipe.govern.governance.quality_reports import (
    QualityReportPlan,
    QualityReportSpool,
    episode_quality_facts,
)
from recipe.govern.governance.replay_records import (
    PreparedTaskReplay,
    prepare_task_replay,
)
from recipe.govern.materialization import (
    DatasetMaterializationPlan,
    DatasetPublicationSummary,
    DatasetPublisher,
    FrozenStageOutput,
    LeRobotV21MaterializationFormat,
)
from recipe.govern.observability.evidence.runtime import (
    RuntimeEvidenceSession,
    runtime_deployment_profile,
)
from recipe.govern.observability.metrics.runtime import RuntimeObservabilitySession
from recipe.govern.observability.observer import (
    NullRunStatusObserver,
    RunObserver,
    RunStatusObserver,
    SafeRunObserver,
)
from recipe.govern.observability.reproduction.runtime import EpisodeReplaySelection
from recipe.govern.pipeline.accounting import ResumeAccounting
from recipe.govern.pipeline.aggregation import (
    AggregateCheckpoint,
    aggregate_inputs,
    aggregate_plan_inputs,
    execute_aggregates,
    run_dataset_aggregates,
    run_task_source_aggregates,
)
from recipe.govern.pipeline.cache_cleanup import CacheCleanupResult, cleanup_after_writer
from recipe.govern.pipeline.cache_reclamation import EpisodeCacheCandidates
from recipe.govern.pipeline.dataset_publication_index import DatasetPublicationIndex
from recipe.govern.pipeline.multipass.converge_execution import ConvergeWorkerExecutor
from recipe.govern.pipeline.planning import ExecutionPlan, compile_execution_plan
from recipe.govern.pipeline.planning_capacity import run_planning_preflight
from recipe.govern.pipeline.shard_checkpoint_runtime import ShardCheckpointTaskRunner
from recipe.govern.pipeline.task_plan_store import TaskPlanSource, TaskPlanStore
from recipe.govern.registry import create_builtin_registry
from recipe.govern.runtime import (
    PlanStoreConfig,
    PlanStoreScope,
    RuntimeBootstrap,
    RuntimeBootstrapCompiler,
    RuntimeContext,
    RuntimePlan,
    initialize_runtime,
)
from recipe.govern.runtime.driver_paths import ensure_local_directory
from recipe.govern.spec import BoundGovernComponents, GovernSpec
from recipe.govern.stages.aggregates import DatasetAggregateStage
from recipe.govern.stages.operators.derivation import DerivationOperator
from recipe.govern.stages.operators.subtask_annotation import SubtaskAnnotationOperator
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import (
    GovernanceCollectionWriteResult,
    GovernanceFinalizationError,
    GovernanceFinalizationSession,
    GovernanceSidecarWriter,
    GovernanceTaskResult,
)

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.runtime import MultiPassRuntimeResult
    from recipe.govern.vector.faiss_ray import FaissIndexCoordinator


_LOGGER = logging.getLogger(__name__)
_STREAM_INGESTION_BATCH_SIZE = 10_000


@contextmanager
def _timed_finalization_step(run_id: str, operation: str) -> Iterator[None]:
    started = time.monotonic()
    _LOGGER.info(
        "finalization step started run_id=%s operation=%s",
        run_id,
        operation,
        extra={
            "event": "runtime.finalization_step.started",
            "component": "runtime",
            "operation": operation,
        },
    )
    try:
        yield
    except BaseException:
        _LOGGER.exception(
            "finalization step failed run_id=%s operation=%s elapsed_seconds=%.3f",
            run_id,
            operation,
            time.monotonic() - started,
            extra={
                "event": "runtime.finalization_step.failed",
                "component": "runtime",
                "operation": operation,
            },
        )
        raise
    _LOGGER.info(
        "finalization step completed run_id=%s operation=%s elapsed_seconds=%.3f",
        run_id,
        operation,
        time.monotonic() - started,
        extra={
            "event": "runtime.finalization_step.completed",
            "component": "runtime",
            "operation": operation,
        },
    )


RuntimeWriter: TypeAlias = GovernanceSidecarWriter
RuntimeTaskResult: TypeAlias = GovernanceTaskResult
RuntimeOutput: TypeAlias = GovernanceCollectionWriteResult


def _driver_peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _build_ingestion_observation(
    *,
    source: str,
    result_count: int,
    episode_count: int,
    derivation_count: int,
    governance_transactions: int,
    annotation_transactions: int,
    governance_sqlite_seconds: float,
    annotation_sqlite_seconds: float,
    batch_index: int | None = None,
    ray_execute_seconds: float = 0.0,
) -> dict[str, object]:
    """Build one bounded stream-ingestion observation."""

    return {
        "source": source,
        "batch_index": batch_index,
        "result_count": result_count,
        "episode_count": episode_count,
        "derivation_count": derivation_count,
        "governance_transactions": governance_transactions,
        "annotation_transactions": annotation_transactions,
        "governance_sqlite_seconds": governance_sqlite_seconds,
        "annotation_sqlite_seconds": annotation_sqlite_seconds,
        "ray_execute_seconds": ray_execute_seconds,
    }


def _refresh_ingestion_peak(path: Path) -> None:
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise DataInvariantError(f"invalid batch ingestion report: {path}")
        report["driver_peak_rss_bytes"] = _driver_peak_rss_bytes()
        write_json_object_atomic(path, report)


def _annotation_ref_log_value(ref: ArtifactRef | None) -> str:
    if ref is None:
        return "null"
    return json.dumps(ref.to_dict(), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True, slots=True)
class _GovernancePublicationContext:
    publisher: GovernancePublisher
    output_plan: ResolvedOutputPlan
    catalog_projector: CatalogProjector | None = None
    catalog_collection: CatalogCollection | None = None
    catalog_publisher: CatalogPublisher | None = None


@dataclass(frozen=True, slots=True)
class RuntimeResult:
    """Driver-visible result of one completed Ray execution."""

    run_id: str
    plan: ExecutionPlan
    execution: ExecutionResult
    output: RuntimeOutput
    resume: ResumeAccounting | None = None
    cleanup: CacheCleanupResult | None = None
    annotations: tuple[AnnotationPublishResult, ...] = ()
    incomplete_annotation_datasets: tuple[str, ...] = ()


class Runtime:
    """M0 composition root with explicit cluster and Executor dependencies."""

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
        components: BoundGovernComponents | None = None,
        stores: StoreSet | None = None,
        governance_scratch_root: str | Path | None = None,
        annotation_scratch_root: str | Path | None = None,
        result_consumer: str | None = None,
        converge_worker_executor: ConvergeWorkerExecutor | None = None,
    ) -> None:
        from recipe.common.sorting import TrainingResources
        from recipe.govern.result_retention import validate_consumer

        self.result_consumer = validate_consumer(result_consumer)
        self.converge_worker_executor = converge_worker_executor
        self.training_resources = (
            runtime_bootstrap.training_resources
            if runtime_bootstrap is not None
            else TrainingResources()
        )
        self.registry = registry or create_builtin_registry()
        self.components = components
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
        self.dataset_materialization_plans: dict[str, DatasetMaterializationPlan] = {}
        self.dataset_materialization_formats: dict[str, LeRobotV21MaterializationFormat] = {}
        self._publication_report_writer: RuntimeWriter | None = None
        self._quality_report_plan: QualityReportPlan | None = None
        self._faiss_index_coordinator: FaissIndexCoordinator | None = None
        self._annotation_publications: list[AnnotationPublishResult] = []
        self._incomplete_annotation_datasets: list[str] = []
        self._plan_store_required = False
        self._prometheus_controller: PrometheusMetricController | None = None
        self.governance_scratch_root = (
            None if governance_scratch_root is None else Path(governance_scratch_root)
        )
        self.annotation_scratch_root = (
            None if annotation_scratch_root is None else Path(annotation_scratch_root)
        )

    def _require_context(self) -> RuntimeContext:
        if self.runtime_context is None:
            raise ContractError("RuntimeContext is not bound before execution")
        return self.runtime_context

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

    def _runtime_bootstrap(self) -> RuntimeBootstrap:
        return RuntimeBootstrap(
            context=self._require_context(),
            storage_plan=self.storage_plan,
            stores=self.stores,
            output_router=self.output_router,
            cluster_client=self.cluster_client,
            executor=self.executor,
            training_resources=self.training_resources,
        )

    def run(
        self,
        recipe: GovernSpec | str | Path,
        *,
        run_id: str | None = None,
        replay_selection: EpisodeReplaySelection | None = None,
    ) -> RuntimeResult | MultiPassRuntimeResult:
        """Compile and execute while publishing best-effort diagnostic snapshots."""

        if replay_selection is not None and not isinstance(
            replay_selection, EpisodeReplaySelection
        ):
            raise TypeError("replay_selection must be an EpisodeReplaySelection or null")
        recipe = recipe if isinstance(recipe, GovernSpec) else GovernSpec.from_yaml(recipe)
        recipe.validate_multipass_schedule(self.registry, self.runtime_plan.multipass_schedule)
        self._annotation_publications.clear()
        self._incomplete_annotation_datasets.clear()
        context = self.runtime_context
        if context is None:
            context = self._compile_context(run_id, generate=False)
        elif run_id is not None and run_id != context.run_id:
            raise ContractError("RuntimeContext run_id differs from execution run_id")
        effective_run_id = context.run_id
        if replay_selection is not None and effective_run_id == replay_selection.original_run_id:
            raise ConfigurationError(
                "diagnostic replay requires a new run_id; refusing to reuse the original run"
            )
        # Configuration errors are part of the Runtime boundary contract and must be raised
        # before logging/status paths create observable Run state.
        paths = _run_control_paths(context)
        controller = getattr(self.executor, "oom_flow_controller", None)
        attempt = (
            nullcontext()
            if controller is None
            else controller.execution_attempt(
                run_id=effective_run_id, lock_path=context.layout.directory / "driver.lock"
            )
        )
        with attempt, self._local_ray_log_directory(paths):
            active_logging = current_operational_logging_session(effective_run_id)
            if active_logging is not None:
                try:
                    return self._run_with_logging_context(
                        recipe,
                        run_id=effective_run_id,
                        replay_selection=replay_selection,
                    )
                finally:
                    self._write_log_manifest_best_effort(
                        run_id=effective_run_id,
                        paths=paths,
                        logging_health=active_logging.health,
                    )

            logging_session = bootstrap_operational_logging(
                log_file=paths.driver_log_file,
                run_id=effective_run_id,
            )
            try:
                with logging_session:
                    return self._run_with_logging_context(
                        recipe,
                        run_id=effective_run_id,
                        replay_selection=replay_selection,
                    )
            finally:
                self._write_log_manifest_best_effort(
                    run_id=effective_run_id,
                    paths=paths,
                    logging_health=logging_session.health,
                )

    def _run_with_logging_context(
        self,
        recipe: GovernSpec | str | Path,
        *,
        run_id: str,
        replay_selection: EpisodeReplaySelection | None,
    ) -> RuntimeResult | MultiPassRuntimeResult:
        from recipe.executor.ray_data.cache_deletion import bind_work_cleanup

        profile = None if self.stores is None else self.stores.profile
        bind_work_cleanup(
            self.cluster_client,
            run_id,
            self._require_context().layout.directory / "work-media-cleanup.json",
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
        correlation = CorrelationContext(run_id=run_id)
        with bind_log_context(correlation):
            _LOGGER.info(
                "run started",
                extra={"event": "run.started", "component": "runtime"},
            )
            try:
                result = self._run_with_observer(
                    recipe,
                    run_id=run_id,
                    replay_selection=replay_selection,
                )
            except BaseException:
                _LOGGER.exception(
                    "run failed",
                    extra={"event": "run.failed", "component": "runtime"},
                )
                raise
            finally:
                self._close_faiss_cluster()
            _LOGGER.info(
                "run completed",
                extra={"event": "run.completed", "component": "runtime"},
            )
            log_input_data_summary(
                _LOGGER,
                load_input_data_summary(self._require_context().layout.directory),
                run_id=run_id,
            )
            return result

    def _close_faiss_cluster(self) -> None:
        coordinator = self._faiss_index_coordinator
        if coordinator is None:
            return
        self._faiss_index_coordinator = None
        business_error = sys.exc_info()[1]
        cleanup_error: Exception | None = None
        operations = [coordinator.shutdown]
        if self.cluster_client.state is not ClusterState.NEW:
            operations.append(self.cluster_client.close)
        for operation in operations:
            try:
                operation()
            except Exception as error:
                if business_error is not None or cleanup_error is not None:
                    _LOGGER.warning("Faiss runtime cleanup failed", exc_info=True)
                if cleanup_error is None:
                    cleanup_error = error
        if business_error is None and cleanup_error is not None:
            raise cleanup_error

    @contextmanager
    def _local_ray_log_directory(self, paths: RunControlPaths) -> Iterator[None]:
        if (
            bool(getattr(self.cluster_client, "uses_external_cluster", False))
            or getattr(self.cluster_client, "ray_temp_dir", None) is not None
        ):
            yield
            return

        # Ray puts Unix-domain sockets below its temp root. Keep the path passed to Ray
        # short while retaining the actual logs inside the Run control directory.
        ray_log_directory = paths.logs_directory / "ray"
        ray_log_directory.mkdir(parents=True, exist_ok=True)
        alias_parent = Path(tempfile.mkdtemp(prefix="rfc-ray-link-", dir="/tmp"))
        alias = alias_parent / "root"
        try:
            alias.symlink_to(ray_log_directory.resolve(), target_is_directory=True)
            self.cluster_client.ray_temp_dir = alias
            yield
        finally:
            self.cluster_client.ray_temp_dir = None
            shutil.rmtree(alias_parent, ignore_errors=True)

    def _write_log_manifest_best_effort(
        self,
        *,
        run_id: str,
        paths: RunControlPaths,
        logging_health: OperationalLoggingHealth,
    ) -> None:
        try:
            ray_root = getattr(self.cluster_client, "ray_temp_dir", None)
            external_sources = (
                ray_log_sources(ray_root)
                if ray_root is not None and Path(ray_root).is_dir()
                else ()
            )
            manifest = build_driver_log_manifest(
                run_id=run_id,
                driver_log_file=paths.driver_log_file,
                health=logging_health,
                external_sources=external_sources,
            )
            write_log_manifest(paths.log_manifest_file, manifest)
        except Exception:
            _LOGGER.error(
                "operational log manifest unavailable run_id=%s",
                run_id,
                exc_info=True,
            )

    def _run_with_observer(
        self,
        recipe: GovernSpec | str | Path,
        *,
        run_id: str,
        replay_selection: EpisodeReplaySelection | None,
    ) -> RuntimeResult | MultiPassRuntimeResult:
        observer = self._create_run_observer(run_id)
        evidence = self._create_run_evidence_session(run_id)
        observability = self._create_runtime_observability_session(
            run_id,
            evidence=evidence,
            observer=observer,
        )
        self._publication_report_writer = None
        observer.start()
        if not evidence.enabled:
            observability.start()
        try:
            result = self._run_observed(
                recipe,
                run_id=run_id,
                observer=observer,
                evidence=evidence,
                replay_selection=replay_selection,
            )
        except BaseException as error:
            observability.close()
            evidence.record_exception(error)
            evidence.close_partial("run_failed_before_summary")
            observer.record_exception(
                error,
                incomplete=isinstance(
                    error,
                    (
                        GovernanceFinalizationError,
                        CatalogProjectionError,
                        CatalogPublicationError,
                        AnnotationPublicationError,
                    ),
                ),
            )
            raise
        finally:
            with _timed_finalization_step(run_id, "observability_close"):
                observability.close()
            with _timed_finalization_step(run_id, "resource_reports"):
                self._persist_adr35_resource_reports(run_id=run_id)
                stage_resources = getattr(self.executor, "stage_resource_report", ())
                if stage_resources:
                    try:
                        write_json_object_atomic(
                            self._require_context().layout.directory / "stage-resources.json",
                            {
                                "schema_version": "stage-resource-report/v1",
                                "run_id": run_id,
                                "stages": list(stage_resources),
                            },
                        )
                    except OSError:
                        _LOGGER.exception(
                            "Stage resource diagnostic write failed run_id=%s", run_id
                        )
            run_directory = self._require_context().layout.directory
            driver_log = run_directory / "logs" / "driver.jsonl"
            batch_report = run_directory / "batch-ingestion.json"
            if driver_log.exists() and batch_report.exists():
                with _timed_finalization_step(run_id, "finalization_profile"):
                    try:
                        write_json_object_atomic(
                            run_directory / "finalization-profile.json",
                            build_finalization_profile(driver_log, batch_report),
                        )
                    except (OSError, ValueError, json.JSONDecodeError):
                        _LOGGER.exception(
                            "finalization profile failed run_id=%s",
                            run_id,
                            extra={"event": "runtime.finalization_profile.failed"},
                        )
        if result.cleanup is not None and result.cleanup.pending:
            evidence.record_cleanup_failure(
                RuntimeError(result.cleanup.reason or "cache cleanup pending")
            )
        with _timed_finalization_step(run_id, "evidence_finish"):
            evidence.finish(
                total_episodes=result.output.total_episodes,
                failures=result.execution.failures,
                skipped=result.execution.skipped,
            )
        cleanup = result.cleanup
        with _timed_finalization_step(run_id, "terminal_status"):
            observer.succeed(
                total_episodes=result.output.total_episodes,
                cleanup_pending=cleanup.pending if cleanup is not None else False,
                cleanup_reason=cleanup.reason if cleanup is not None else None,
            )
        return result

    def close(self) -> None:
        """Release Runtime-owned optional exporter resources idempotently."""

        controller = self._prometheus_controller
        self._prometheus_controller = None
        if controller is not None:
            try:
                controller.close()
            except Exception:
                _LOGGER.warning(
                    "Runtime metrics exporter close failed",
                    extra={
                        "event": "observability.metrics.degraded",
                        "component": "runtime",
                        "operation": "exporter_close",
                    },
                    exc_info=True,
                )

    def _create_runtime_observability_session(
        self,
        run_id: str,
        *,
        evidence: RuntimeEvidenceSession,
        observer: RunObserver,
    ) -> RuntimeObservabilitySession:
        session = RuntimeObservabilitySession(
            run_id=run_id,
            metrics_config=self._require_context().metrics,
            evidence=evidence,
            executor=self.executor,
            ray_discovery_path=self._ray_metrics_discovery_path,
            stage_timing_consumer=observer.record_stage_metrics,
            prometheus_controller=self._prometheus_controller,
        )
        self._prometheus_controller = session.prometheus_controller
        return session

    def _ray_metrics_discovery_path(self) -> Path:
        root = getattr(self.cluster_client, "ray_temp_dir", None)
        if root is None:
            root = Path("/tmp/ray")
        return Path(root) / "session_latest" / "metrics" / "prom_metrics_service_discovery.json"

    def _create_run_evidence_session(self, run_id: str) -> RuntimeEvidenceSession:
        try:
            host_cpu_count = os.cpu_count()
            return RuntimeEvidenceSession.create(
                run_id=run_id,
                config=self._require_context().evidence,
                run_paths=_run_control_paths(self._require_context()),
                source_root=package_root(),
                deployment_profile=runtime_deployment_profile(
                    cluster_client=self.cluster_client,
                    executor=self.executor,
                ),
                cpu_count=(
                    float(self.cluster_client.num_cpus)
                    if self.cluster_client.num_cpus is not None
                    else (None if host_cpu_count is None else float(host_cpu_count))
                ),
                object_store_memory_bytes=self.cluster_client.object_store_memory_bytes,
            )
        except EvidenceConfigurationError:
            raise
        except Exception:
            _LOGGER.error(
                "run evidence setup failed run_id=%s",
                run_id,
                exc_info=True,
            )
            return RuntimeEvidenceSession.disabled(run_id=run_id, source_root=package_root())

    def _create_run_observer(self, run_id: str) -> RunObserver:
        try:
            context = self._require_context()
            paths = _run_control_paths(context)
            refresh_seconds = context.status_refresh_seconds
            return SafeRunObserver(
                RunStatusObserver(
                    run_id,
                    paths,
                    refresh_interval_seconds=refresh_seconds,
                ),
                run_id=run_id,
                status_path=paths.status_file,
            )
        except Exception as error:
            _LOGGER.error(
                "run observability setup failed run_id=%s error_type=%s",
                run_id,
                type(error).__name__,
                exc_info=True,
            )
            return NullRunStatusObserver()

    def _run_observed(
        self,
        recipe: GovernSpec | str | Path,
        *,
        run_id: str,
        observer: RunObserver,
        evidence: RuntimeEvidenceSession,
        replay_selection: EpisodeReplaySelection | None,
    ) -> RuntimeResult | MultiPassRuntimeResult:
        """Execute one run after its identity and observer have been established."""

        loaded = (
            (recipe if isinstance(recipe, GovernSpec) else GovernSpec.from_yaml(recipe))
            .with_component_defaults(self.registry)
            .with_execution_settings()
        )
        components = self.components
        if components is None:
            components = loaded.bind(self.registry)
        elif components.recipe != loaded:
            raise ConfigurationError("prepared components belong to a different Govern Recipe")
        if not isinstance(components.reader, LeRobotReader):
            raise ConfigurationError("the M0 runtime currently requires LeRobotReader")
        components.reader.configure_discovery_report(
            self._require_context().layout.directory / "reader-discovery.json"
        )
        if not isinstance(components.writer, GovernanceSidecarWriter):
            raise ConfigurationError("the runtime requires GovernanceSidecarWriter")
        self._publication_report_writer = components.writer
        self._faiss_index_coordinator = components.writer._faiss_index_coordinator
        if (
            self._faiss_index_coordinator is not None
            and self._require_context().checkpoint.path is not None
        ):
            raise ConfigurationError("direct Faiss output does not support checkpoint/resume")
        if (
            self.stores is not None
            and self.stores.profile is not None
            and self.output_router is not None
        ):
            components.reader.configure_runtime_storage(
                stores=self.stores,
                router=self.output_router,
                deployment=DeploymentProfile(
                    storage=self.stores.profile,
                    memory=self.executor.memory_profile,
                    ray_data=self.executor.ray_data_profile,
                ).freeze(),
            )
        elif components.reader.has_remote_inputs:
            raise ConfigurationError(
                "remote LeRobot inputs require Deployment storage and cache routing"
            )

        from recipe.executor.ray_data.model_revisions import freeze_worker_model_revisions

        pipeline = components.compile_stage_inventory(name=loaded.name)
        freeze_worker_model_revisions(pipeline.stages, self.executor, self.cluster_client)
        plan = compile_execution_plan(
            recipe=loaded,
            components=components,
            pipeline=pipeline,
            enable_auto_fusion=self.executor.enable_auto_fusion,
            max_failed_episode_ratio=self.runtime_plan.max_failed_episode_ratio,
        )
        if plan.is_multi_pass and replay_selection is not None:
            raise ConfigurationError(
                "diagnostic replay currently supports only single-pass Recipes"
            )
        components.writer.frame_detections_enabled = any(
            is_frame_detection_operator(stage.component_name) for stage in plan.stages
        )
        self._quality_report_plan = (
            None
            if plan.is_multi_pass
            else QualityReportPlan.bind(components.dataset_stages, components.operators)
        )
        effective_run_id = run_id
        observer.stage(RunPhase.PREPARING, "plan.compiled")
        try:
            validate_governance_run_id(effective_run_id)
        except GovernanceSchemaError as error:
            raise ConfigurationError(f"invalid Governance run_id: {error}") from error
        from recipe.govern.governance.semantic_schema_publication import (
            bind_semantic_schema_publication,
        )

        context = self._require_context()
        bind_semantic_schema_publication(
            components.dataset_stages,
            router=self.output_router,
            run_id=effective_run_id,
            scratch_root=context.plan.effective_driver_work_root
            / "runs"
            / effective_run_id
            / "scratch"
            / "semantic-schema",
            include_dataset_outputs=bool(plan.dataset_output_descriptors),
        )
        if plan.is_multi_pass:
            if not self._require_context().plan.run_root_configured:
                raise ConfigurationError("multi-pass Runtime requires EC_RUN_DIR")
            if self._require_context().checkpoint.path is None:
                raise ConfigurationError(
                    "multi-pass Runtime requires EC_CHECKPOINT_DIR for Pass 2 recovery"
                )
            from recipe.govern.pipeline.multipass.runtime import MultiPassRuntime

            multi_pass = MultiPassRuntime(
                registry=self.registry,
                runtime_bootstrap=self._runtime_bootstrap(),
                governance_scratch_root=self.governance_scratch_root,
                result_consumer=self.result_consumer,
                converge_worker_executor=self.converge_worker_executor,
            )
            multi_pass.validate_execution(components=components, plan=plan)
            if evidence.enabled:
                from recipe.govern.pipeline.multipass.dataset_runtime import prepare_frozen_source
                from recipe.govern.pipeline.multipass.inline_sink import InlineEvidenceProjection
                from recipe.govern.spec import ConvergeSpec

                if any(
                    isinstance(entry, ConvergeSpec)
                    and isinstance(entry.provider, InlineEvidenceProjection)
                    for entry in loaded.pipeline
                ):
                    source = prepare_frozen_source(
                        self._require_context().layout.directory,
                        components.reader,
                        plan,
                        plan_root=self.runtime_plan.plan_store.path / "runs" / run_id / "multipass",
                    )
                    evidence.start_frozen_source(plan=plan, source=source)
                else:
                    evidence.start(
                        plan=plan,
                        dataset_plans=_build_dataset_plans(
                            components.reader,
                            replay_selection=None,
                        ),
                    )
            observer.stage(RunPhase.EXECUTING, "multi_pass")
            result = multi_pass._run_compiled(
                loaded,
                components=components,
                plan=plan,
                run_id=effective_run_id,
                observer=observer,
                evidence=evidence,
            )
            input_summary = result.input_data_summary
            if input_summary is None and not result.dataset_results:
                input_summary = result.pass1.input_data_summary
            if input_summary is not None:
                write_json_object_atomic(
                    self._require_context().layout.directory / "input-data-summary.json",
                    input_summary.to_dict(),
                )
            observer.stage(RunPhase.FINALIZING, "multi_pass.completed")
            return result
        checkpoint_config = self._require_context().checkpoint
        existing_record = None
        if checkpoint_config.path is not None:
            existing_record = load_run_checkpoint(
                checkpoint_config.path,
                run_id=effective_run_id,
            )
            if existing_record is not None:
                _reject_legacy_task_run_controls(
                    checkpoint_config.path,
                    plan_store_root=self.runtime_plan.plan_store.path,
                    run_id=effective_run_id,
                )
            if (
                existing_record is not None
                and existing_record.status == "finalized"
                and (not evidence.enabled or evidence.has_persisted_manifest)
            ):
                validate_run_plan(
                    existing_record,
                    run_id=effective_run_id,
                    plan_fingerprint=plan.fingerprint,
                    checkpoint_path=checkpoint_config.path,
                    result_protocol=checkpoint_config.result_protocol,
                )
                return self._reuse_finalized_checkpoint(
                    record=existing_record,
                    checkpoint_config=checkpoint_config,
                    plan=plan,
                    run_id=effective_run_id,
                    observer=observer,
                    evidence=evidence,
                    writer=components.writer,
                )

        dataset_plans: tuple[DatasetTaskPlan, ...] | None = None
        sealed_source: TaskPlanSource | None = None
        if replay_selection is None:
            # Driver-side metadata planning precedes the single Ray execution scope.
            planning_started = time.perf_counter()
            if components.reader.has_remote_inputs:
                _LOGGER.info(
                    "remote source planning started run_id=%s",
                    effective_run_id,
                    extra={"event": "source_plan.started", "component": "runtime"},
                )
            sealed_source = self._prepare_task_plan(
                components.reader,
                run_id=effective_run_id,
                execution_plan_fingerprint=plan.fingerprint,
            )
            from recipe.govern.operator_resources import bind_opensearch_source

            bind_opensearch_source(components, sealed_source)
            if sealed_source.collection.input_data_summary is not None:
                write_json_object_atomic(
                    self._require_context().layout.directory / "input-data-summary.json",
                    sealed_source.collection.input_data_summary.to_dict(),
                )
            if components.reader.has_remote_inputs:
                _LOGGER.info(
                    "remote source planning completed run_id=%s datasets=%d elapsed_seconds=%.3f",
                    effective_run_id,
                    len(sealed_source.manifests),
                    time.perf_counter() - planning_started,
                    extra={"event": "source_plan.completed", "component": "runtime"},
                )
            manifests = sealed_source.manifests
            source_fingerprint = compute_task_source_fingerprint(sealed_source)
        else:
            dataset_plans = _build_dataset_plans(
                components.reader,
                replay_selection=replay_selection,
            )
            manifests = tuple(item.manifest for item in dataset_plans)
            source_fingerprint = compute_source_fingerprint(dataset_plans)

        def start_evidence() -> None:
            if sealed_source is not None:
                evidence.start_frozen_source(plan=plan, source=sealed_source)
            else:
                assert dataset_plans is not None
                evidence.start(plan=plan, dataset_plans=dataset_plans)

        if checkpoint_config.path is not None and existing_record is not None:
            validate_run_plan(
                existing_record,
                run_id=effective_run_id,
                plan_fingerprint=plan.fingerprint,
                checkpoint_path=checkpoint_config.path,
                result_protocol=checkpoint_config.result_protocol,
            )
            database_path = checkpoint_database_path(
                checkpoint_config.path,
                run_id=effective_run_id,
            )
            if existing_record.status == "finalized":
                if evidence.enabled and not evidence.has_persisted_manifest:
                    validate_run_checkpoint(
                        checkpoint_config.path,
                        record=RunCheckpointRecord(
                            run_id=effective_run_id,
                            plan_fingerprint=plan.fingerprint,
                            source_fingerprint=source_fingerprint,
                            result_protocol=checkpoint_config.result_protocol,
                        ),
                    )
                    start_evidence()
                return self._reuse_finalized_checkpoint(
                    record=existing_record,
                    checkpoint_config=checkpoint_config,
                    plan=plan,
                    run_id=effective_run_id,
                    observer=observer,
                    evidence=evidence,
                    writer=components.writer,
                )
            _LOGGER.info(
                "checkpoint resume detected; persisted result protocol=%s "
                "will be read as needed run_id=%s checkpoint_status=%s lmdb_path=%s",
                checkpoint_config.result_protocol,
                effective_run_id,
                existing_record.status,
                database_path,
                extra={
                    "event": "checkpoint.resume_detected",
                    "component": "runtime",
                    "checkpoint_fields": CheckpointLogFields(
                        status=existing_record.status,
                        lmdb_path=str(database_path),
                    ),
                },
            )
            start_evidence()
            validate_run_checkpoint(
                checkpoint_config.path,
                record=RunCheckpointRecord(
                    run_id=effective_run_id,
                    plan_fingerprint=plan.fingerprint,
                    source_fingerprint=source_fingerprint,
                    result_protocol=checkpoint_config.result_protocol,
                ),
            )

        self._validate_writer_dependencies(components.writer)
        start_evidence()
        self._prepare_output_storage(
            self._resolve_output_plan(
                plan,
                (item.dataset_uri for item in manifests),
                include_catalog=components.writer.catalog_enabled,
            ),
            evidence=evidence,
        )
        self._prepare_dataset_materialization(
            reader=components.reader,
            plan=plan,
            manifests=manifests,
            source=sealed_source,
            dataset_plans=dataset_plans,
        )
        if plan.dataset_output_descriptors:
            from recipe.govern.stages.datasets.publication import (
                EpisodeDatasetSink,
                _DatasetWorkerPlan,
            )

            if self.stores is None or self.stores.profile is None or self.stores.registry is None:
                raise ConfigurationError("Episode Dataset Sink requires frozen Deployment storage")
            storage_profile = self.stores.profile
            if storage_profile.worker_scratch_root is None and storage_profile.cache is None:
                raise ConfigurationError(
                    "Episode Dataset Sink requires storage.worker_scratch_root or "
                    "storage.cache.local_root for Worker scratch"
                )
            sink = next(
                (stage for stage in plan.pipeline.stages if isinstance(stage, EpisodeDatasetSink)),
                None,
            )
            if sink is None:
                raise ContractError("compiled Dataset output plan lacks Episode Dataset Sink")
            sink.configure(
                run_id=effective_run_id,
                plans={
                    uri: _DatasetWorkerPlan(
                        plan=replace(
                            materialization_plan,
                            episodes=(),
                            early_metadata=(),
                            discovery_metadata=(),
                        ),
                        materializer=self.dataset_materialization_formats[uri],
                        source_info=(
                            self.dataset_materialization_formats[uri].source.load_effective_info()
                        ),
                    )
                    for uri, materialization_plan in self.dataset_materialization_plans.items()
                },
                deployment=DeploymentProfile(
                    storage=self.stores.profile,
                    memory=self.executor.memory_profile,
                    ray_data=self.executor.ray_data_profile,
                ).freeze(),
                registry=self.stores.registry,
            )
            producer_names = {stage.name for stage, _ in plan.dataset_output_descriptors}
            for stage in plan.pipeline.stages:
                if stage.name in producer_names:
                    stage._dataset_media_publisher = sink
        total_episodes = sum(cast(int, manifest.expected_episode_count) for manifest in manifests)
        observer.set_total(total_episodes)
        run_checkpoint_record: RunCheckpointRecord | None = None
        if checkpoint_config.path is not None:
            run_checkpoint_record = RunCheckpointRecord(
                run_id=effective_run_id,
                plan_fingerprint=plan.fingerprint,
                source_fingerprint=source_fingerprint,
                result_protocol=checkpoint_config.result_protocol,
            )
            validate_run_checkpoint(
                checkpoint_config.path,
                record=run_checkpoint_record,
            )

        governance_schema, catalog_query_profile = loaded.resolve_governance_schema(components)
        aggregate_stages = cast(Sequence[DatasetAggregateStage], components.aggregate_stages)
        governance_publication = self._prepare_writer(
            components.writer,
            dataset_plans,
            reporters=(components.reader, *components.dataset_stages),
            sealed_source=sealed_source,
            run_id=effective_run_id,
            plan=plan,
            publication_digest=loaded.governance_publication_digest,
            governance_schema=governance_schema,
            catalog_query_profile=catalog_query_profile,
        )
        if checkpoint_config.path is not None and run_checkpoint_record is not None:
            create_run_checkpoint(checkpoint_config.path, record=run_checkpoint_record)
            if existing_record is None:
                _LOGGER.info(
                    "new checkpoint initialized; result protocol=%s run_id=%s lmdb_path=%s",
                    run_checkpoint_record.result_protocol,
                    effective_run_id,
                    checkpoint_database_path(
                        checkpoint_config.path,
                        run_id=effective_run_id,
                    ),
                    extra={
                        "event": "checkpoint.initialized",
                        "component": "runtime",
                        "checkpoint_fields": CheckpointLogFields(
                            status=run_checkpoint_record.status,
                            lmdb_path=str(
                                checkpoint_database_path(
                                    checkpoint_config.path,
                                    run_id=effective_run_id,
                                )
                            ),
                            completion_lmdb_read=False,
                        ),
                    },
                )

        checkpoint_source = sealed_source
        if checkpoint_config.path is not None and checkpoint_source is None:
            assert dataset_plans is not None
            selected_source = _SelectedTaskPlanSource(dataset_plans, source_fingerprint)
            selected_store = TaskPlanStore(
                self.runtime_plan.plan_store.path / "runs" / effective_run_id
            )
            if (selected_store.root / "collection.v3.seal.json").exists():
                checkpoint_source = selected_store.open_source()
                if checkpoint_source.source_identity != source_fingerprint:
                    raise DataInvariantError("selected Task plan differs from the checkpoint")
            else:
                checkpoint_source = selected_store.prepare(
                    selected_source,
                    memory_budget_bytes=self.runtime_plan.plan_store.plan_memory_budget_bytes,
                    persist=self.result_consumer is not None,
                ).source

        empty_execution = ExecutionResult(outputs=(), failures=(), skipped=())
        if components.writer.is_ignored or total_episodes == 0:
            from recipe.govern.result_retention import (
                register_retained_results,
                result_inputs_retained,
            )

            if self.result_consumer is not None:
                assert checkpoint_config.path is not None
                assert (
                    checkpoint_source is not None and checkpoint_source.persisted_root is not None
                )
                assert governance_publication is not None
                register_retained_results(
                    checkpoint_config.path / effective_run_id,
                    consumer_id=self.result_consumer,
                    run_id=effective_run_id,
                    checkpoint_root=checkpoint_config.path,
                    plan_root=checkpoint_source.persisted_root,
                    sql_root=governance_publication.publisher.scratch_root,
                    defer_rows=False,
                    map_size=checkpoint_config.lmdb_map_size_bytes,
                )
            preserve_inputs = checkpoint_config.path is not None and result_inputs_retained(
                checkpoint_config.path / effective_run_id
            )
            if self._faiss_index_coordinator is not None:
                self.cluster_client.start()
                if sealed_source is not None:
                    components.writer.prepare_faiss_source(sealed_source)
                else:
                    assert dataset_plans is not None
                    components.writer.prepare_faiss(dataset_plans)
            observer.stage(RunPhase.FINALIZING, "writer.finalize")
            try:
                if aggregate_stages and not components.writer.is_ignored:
                    _merge_dataset_aggregates(
                        components.writer,
                        aggregate_stages,
                        sealed_source=sealed_source,
                        dataset_plans=dataset_plans,
                        results=(),
                    )
                dataset_publications, finalized_results = self._publish_datasets(
                    results=(),
                    manifests=manifests,
                    run_id=effective_run_id,
                )
                output = _finalize_writer(
                    components.writer,
                    finalized_results,
                    governance_publication=governance_publication,
                    preserve_inputs=preserve_inputs,
                )
                output = output.with_dataset_publications(dataset_publications)
            except GovernanceFinalizationError as error:
                if checkpoint_config.path is not None and run_checkpoint_record is not None:
                    _record_incomplete_governance_run(
                        checkpoint_config.path,
                        record=run_checkpoint_record,
                        error=error,
                    )
                raise
            except (CatalogProjectionError, CatalogPublicationError) as error:
                if checkpoint_config.path is not None and run_checkpoint_record is not None:
                    _record_incomplete_catalog_run(
                        checkpoint_config.path,
                        record=run_checkpoint_record,
                        error=error,
                    )
                raise
            output = self._publish_quality_reports(
                components.writer, governance_publication, output, run_id=effective_run_id
            )
            if checkpoint_config.path is not None and run_checkpoint_record is not None:
                finalize_run_checkpoint(
                    checkpoint_config.path,
                    record=run_checkpoint_record,
                    output_summary=output.to_checkpoint_dict(),
                )
            cleanup = self._cleanup_after_writer(
                effective_run_id,
                manual_cleanup=(
                    checkpoint_config.path is not None
                    and not components.writer.is_ignored
                    and type(components.reader) is LeRobotReader
                    and not aggregate_stages
                    and not self.dataset_materialization_plans
                ),
            )
            return RuntimeResult(
                effective_run_id,
                plan,
                empty_execution,
                output,
                cleanup=cleanup,
                annotations=tuple(self._annotation_publications),
                incomplete_annotation_datasets=tuple(self._incomplete_annotation_datasets),
            )

        if checkpoint_config.path is None:
            observer.stage(
                RunPhase.EXECUTING,
                (
                    components.reader.RESUME_STAGE_NAME
                    if replay_selection is not None
                    else _first_executable_stage_name(plan)
                ),
            )

            with (
                (
                    RetainedClusterContext(self.cluster_client)
                    if self._faiss_index_coordinator is not None
                    else self.cluster_client
                ),
                self._execution_storage_session(),
            ):
                if sealed_source is not None:
                    components.writer.prepare_faiss_source(sealed_source)
                else:
                    assert dataset_plans is not None
                    components.writer.prepare_faiss(dataset_plans)
                if sealed_source is not None:
                    if governance_publication is None:
                        raise ContractError("Governance Writer publication context is missing")
                    scratch_root = self._annotation_work_root(effective_run_id)
                    ensure_local_directory(scratch_root, "annotation_scratch_root")
                    manifest_by_uri = {item.dataset_uri: item for item in manifests}
                    with (
                        tempfile.TemporaryDirectory(
                            dir=scratch_root,
                            prefix=f".annotation-derivations-{effective_run_id}.",
                        ) as annotation_directory,
                        AnnotationDerivationSpool(
                            Path(annotation_directory) / "derivations.sqlite3"
                        ) as annotation_spool,
                        (
                            QualityReportSpool(Path(annotation_directory) / "qc-details.sqlite3")
                            if self._quality_report_plan is not None
                            and self._quality_report_plan.has_episode_facts
                            else nullcontext()
                        ) as quality_spool,
                    ):
                        annotation_path = annotation_spool.path

                        def publish_annotations_for_dataset(dataset_uri: str) -> None:
                            if not AnnotationDerivationSpool.persisted_dataset_exists(
                                annotation_path,
                                dataset_uri,
                            ):
                                return
                            self._publish_annotation_dataset(
                                manifest_by_uri[dataset_uri],
                                AnnotationDerivationSpool.persisted_dataset_derivations(
                                    annotation_path,
                                    dataset_uri,
                                ),
                                run_id=effective_run_id,
                            )

                        finalization = GovernanceFinalizationSession(
                            components.writer,
                            publisher=governance_publication.publisher,
                            output_plan=governance_publication.output_plan,
                            catalog_projector=governance_publication.catalog_projector,
                            catalog_collection=governance_publication.catalog_collection,
                            catalog_publisher=governance_publication.catalog_publisher,
                            post_publication=publish_annotations_for_dataset,
                        )
                        failures: list[FailedTask] = []
                        skipped: list[SkippedTask] = []
                        dataset_publication_enabled = bool(self.dataset_materialization_plans)
                        aggregate_enabled = bool(aggregate_stages)
                        publication_index: DatasetPublicationIndex | None = None
                        pending_results: list[RuntimeTaskResult] = []
                        pending_episodes = 0
                        batch_observations: list[dict[str, object]] = []

                        def flush_terminal_results() -> None:
                            nonlocal pending_episodes
                            if not pending_results:
                                return
                            governance_before = finalization.batch_transaction_count
                            annotation_before = annotation_spool.batch_transaction_count
                            started = time.perf_counter()
                            if not dataset_publication_enabled:
                                finalization.append_many(pending_results)
                            if quality_spool is not None:
                                quality_spool.append(
                                    episode
                                    for result in pending_results
                                    for episode in result.aggregate_episodes
                                )
                            governance_seconds = time.perf_counter() - started
                            annotation_started = time.perf_counter()
                            derivation_count = annotation_spool.append(
                                derivation
                                for result in pending_results
                                for derivation in result.derivations
                            )
                            annotation_seconds = time.perf_counter() - annotation_started
                            batch_observations.append(
                                _build_ingestion_observation(
                                    source="stream",
                                    batch_index=len(batch_observations),
                                    result_count=len(pending_results),
                                    episode_count=pending_episodes,
                                    derivation_count=derivation_count,
                                    governance_transactions=(
                                        finalization.batch_transaction_count - governance_before
                                    ),
                                    annotation_transactions=(
                                        annotation_spool.batch_transaction_count - annotation_before
                                    ),
                                    governance_sqlite_seconds=governance_seconds,
                                    annotation_sqlite_seconds=annotation_seconds,
                                )
                            )
                            pending_results.clear()
                            pending_episodes = 0

                        def observe_terminal(item: object) -> None:
                            nonlocal pending_episodes
                            if isinstance(item, FailedTask):
                                failures.append(item)
                                evidence.record_failed_task(item)
                            elif isinstance(item, SkippedTask):
                                skipped.append(item)
                            elif _is_writer_task_result(item):
                                result = cast(RuntimeTaskResult, item)
                                if publication_index is not None:
                                    publication_index.append(result)
                                pending_results.append(result)
                                pending_episodes += _result_episode_count(result)
                                if (
                                    pending_episodes >= _STREAM_INGESTION_BATCH_SIZE
                                    or len(pending_results) >= _STREAM_INGESTION_BATCH_SIZE
                                ):
                                    flush_terminal_results()
                            _observe_terminal_item(observer, item)

                        try:
                            if dataset_publication_enabled or aggregate_enabled:
                                publication_index = DatasetPublicationIndex(scratch_root)

                            def complete_dataset(dataset_id: str) -> None:
                                flush_terminal_results()
                                if not dataset_publication_enabled and not aggregate_enabled:
                                    finalization.complete_dataset(dataset_id)

                            assert isinstance(sealed_source, TaskPlanSource)
                            execution_stream = self.executor.execute_dataset_task_stream(
                                plan,
                                datasets=(
                                    (
                                        manifest.dataset_id,
                                        sealed_source.iter_dataset_tasks(manifest),
                                    )
                                    for manifest in manifests
                                ),
                                start_stage_index=_stage_index(
                                    plan,
                                    components.reader.RESUME_STAGE_NAME,
                                ),
                                run_id=effective_run_id,
                                checkpoint_enabled=False,
                                terminal_event_consumer=observe_terminal,
                                dataset_completion_consumer=complete_dataset,
                            )
                            flush_terminal_results()
                            write_json_object_atomic(
                                self._require_context().layout.directory / "batch-ingestion.json",
                                {
                                    "schema_version": "1",
                                    "mode": "stream",
                                    "batch_target_episodes": _STREAM_INGESTION_BATCH_SIZE,
                                    "batches": batch_observations,
                                    "driver_peak_rss_bytes": _driver_peak_rss_bytes(),
                                },
                            )
                            execution = ExecutionResult(
                                outputs=(),
                                failures=tuple(failures),
                                skipped=tuple(skipped),
                                output_count=execution_stream.output_count,
                                failure_count=execution_stream.failure_count,
                                skipped_count=execution_stream.skipped_count,
                            )
                            task_report = self.executor.last_dataset_task_report
                            if task_report is not None:
                                write_json_object_atomic(
                                    self._require_context().layout.directory
                                    / "dataset-window.json",
                                    task_report,
                                )
                            _raise_terminal_errors(execution, run_id=effective_run_id)
                            observer.stage(RunPhase.FINALIZING, "writer.finalize")
                            if aggregate_enabled:
                                assert publication_index is not None
                                components.writer.merge_dataset_operator_results(
                                    execute_aggregates(
                                        aggregate_inputs(
                                            sealed_source, publication_index.iter_results
                                        ),
                                        stages=aggregate_stages,
                                        executor=self.executor,
                                        run_id=effective_run_id,
                                        failure_policy=plan.failure_policy,
                                    )
                                )
                            if dataset_publication_enabled:
                                dataset_publications, finalized_results = self._publish_datasets(
                                    results=(),
                                    manifests=manifests,
                                    run_id=effective_run_id,
                                    publication_index=publication_index,
                                )
                                finalization.append_many(finalized_results)
                            else:
                                dataset_publications = ()
                            output = finalization.finish()
                            output = output.with_dataset_publications(dataset_publications)
                            output = self._publish_quality_reports(
                                components.writer,
                                governance_publication,
                                output,
                                run_id=effective_run_id,
                                facts_for=None
                                if quality_spool is None
                                else quality_spool.iter_facts,
                            )
                        finally:
                            task_report = self.executor.last_dataset_task_report
                            if task_report is not None:
                                write_json_object_atomic(
                                    self._require_context().layout.directory
                                    / "dataset-window.json",
                                    task_report,
                                )
                            finalization.close(drain=False)
                            if publication_index is not None:
                                publication_index.close()
                else:
                    assert dataset_plans is not None

                    def observe_terminal(item: object) -> None:
                        if isinstance(item, FailedTask):
                            evidence.record_failed_task(item)
                        _observe_terminal_item(observer, item)

                    execution = self.executor.execute(
                        plan,
                        initial_tasks=_dataset_plan_tasks(dataset_plans),
                        run_id=effective_run_id,
                        start_stage_index=_stage_index(
                            plan,
                            components.reader.RESUME_STAGE_NAME,
                        ),
                        terminal_event_consumer=observe_terminal,
                    )
                    new_results = _validated_writer_results(
                        components.writer,
                        execution.outputs,
                    )
                    _observe_execution_result(
                        observer,
                        execution,
                        total_episodes=total_episodes,
                        outputs=new_results,
                    )
                    _raise_terminal_errors(execution, run_id=effective_run_id)
                    observer.stage(RunPhase.FINALIZING, "writer.finalize")
                    if aggregate_stages:

                        def indexed_results(uri: str) -> Iterator[RuntimeTaskResult]:
                            return (result for result in new_results if result.dataset_uri == uri)

                        components.writer.merge_dataset_operator_results(
                            execute_aggregates(
                                aggregate_plan_inputs(dataset_plans, indexed_results),
                                stages=aggregate_stages,
                                executor=self.executor,
                                run_id=effective_run_id,
                                failure_policy=plan.failure_policy,
                            )
                        )
                    dataset_publications, finalized_results = self._publish_datasets(
                        results=new_results,
                        manifests=manifests,
                        run_id=effective_run_id,
                    )
                    output = _finalize_writer(
                        components.writer,
                        finalized_results,
                        governance_publication=governance_publication,
                    )
                    output = output.with_dataset_publications(dataset_publications)

                    def quality_facts(manifest: DatasetManifest) -> Iterable[Mapping[str, Any]]:
                        episodes = sorted(
                            (
                                episode
                                for result in new_results
                                if result.dataset_uri == manifest.dataset_uri
                                for episode in result.aggregate_episodes
                            ),
                            key=lambda episode: episode.source_ref.source_order,
                        )
                        return (
                            facts
                            for episode in episodes
                            if (facts := episode_quality_facts(episode))
                        )

                    output = self._publish_quality_reports(
                        components.writer,
                        governance_publication,
                        output,
                        run_id=effective_run_id,
                        facts_for=quality_facts,
                    )
                    self._publish_annotations(
                        manifests,
                        new_results,
                        run_id=effective_run_id,
                    )
                cleanup = self._cleanup_after_writer(effective_run_id)
            _refresh_ingestion_peak(
                self._require_context().layout.directory / "batch-ingestion.json"
            )
            return RuntimeResult(
                effective_run_id,
                plan,
                execution,
                output,
                cleanup=cleanup,
                annotations=tuple(self._annotation_publications),
                incomplete_annotation_datasets=tuple(self._incomplete_annotation_datasets),
            )

        assert run_checkpoint_record is not None
        assert checkpoint_source is not None
        for restart_index in range(plan.failure_policy.max_attempts):
            try:
                return self._run_checkpoint_tasks(
                    reader=components.reader,
                    writer=components.writer,
                    plan=plan,
                    run_id=effective_run_id,
                    checkpoint_config=checkpoint_config,
                    run_checkpoint_record=run_checkpoint_record,
                    source=checkpoint_source,
                    manifests=manifests,
                    governance_publication=governance_publication,
                    observer=observer,
                    aggregate_stages=aggregate_stages,
                    existing_checkpoint_status=(
                        None if existing_record is None else existing_record.status
                    ),
                )
            except Exception as error:
                recoverable = not isinstance(error, OomCircuitBreakerError) and (
                    isinstance(error, WorkerExecutionError)
                    or extract_oom_evidence(error) is not None
                )
                if not recoverable or restart_index + 1 >= plan.failure_policy.max_attempts:
                    raise
                _LOGGER.warning(
                    "checkpoint Task stream restarting after backend failure "
                    "run_id=%s attempt=%d error=%s",
                    effective_run_id,
                    restart_index + 1,
                    error,
                    exc_info=True,
                )
                if isinstance(self.cluster_client, ClusterClient):
                    self.cluster_client = replace(self.cluster_client)
        raise AssertionError("checkpoint Task retry loop ended without a result")

    def _run_checkpoint_tasks(
        self,
        *,
        reader: LeRobotReader,
        writer: RuntimeWriter,
        plan: ExecutionPlan,
        run_id: str,
        checkpoint_config: CheckpointConfig,
        run_checkpoint_record: RunCheckpointRecord,
        source: TaskPlanSource,
        manifests: tuple[DatasetManifest, ...],
        governance_publication: _GovernancePublicationContext | None,
        observer: RunObserver,
        aggregate_stages: Sequence[DatasetAggregateStage],
        existing_checkpoint_status: str | None,
    ) -> RuntimeResult:
        from recipe.govern.checkpoint.result_shards import ResultShardCommitStore, TaskReplayError

        retried: set[str] = set()
        with ExitStack() as resources:
            cluster_entered = False

            @contextmanager
            def cluster_session() -> Iterator[None]:
                nonlocal cluster_entered
                if not cluster_entered:
                    resources.enter_context(self.cluster_client)
                    cluster_entered = True
                yield

            while True:
                try:
                    return self._run_checkpoint_tasks_once(
                        reader=reader,
                        writer=writer,
                        plan=plan,
                        run_id=run_id,
                        checkpoint_config=checkpoint_config,
                        run_checkpoint_record=run_checkpoint_record,
                        source=source,
                        manifests=manifests,
                        governance_publication=governance_publication,
                        observer=observer,
                        aggregate_stages=aggregate_stages,
                        existing_checkpoint_status=existing_checkpoint_status,
                        cluster_session=cluster_session(),
                    )
                except Exception as error:
                    failure = (
                        error
                        if isinstance(error, TaskReplayError)
                        else getattr(error, "cause", None)
                    )
                    if not isinstance(failure, TaskReplayError) or failure.task_id in retried:
                        raise
                    retried.add(failure.task_id)
                    assert checkpoint_config.path is not None
                    with ResultShardCommitStore(
                        checkpoint_config.path,
                        run_id=run_id,
                        plan_fingerprint=plan.fingerprint,
                        source_fingerprint=run_checkpoint_record.source_fingerprint,
                        map_size=checkpoint_config.lmdb_map_size_bytes,
                    ) as store:
                        store.invalidate_inputs((failure.task_id,), recompute=True)
                    _LOGGER.warning(
                        "recomputing failed replay Task run_id=%s task_id=%s reason=%s",
                        run_id,
                        failure.task_id,
                        failure,
                    )

    def _run_checkpoint_tasks_once(
        self,
        *,
        reader: LeRobotReader,
        writer: RuntimeWriter,
        plan: ExecutionPlan,
        run_id: str,
        checkpoint_config: CheckpointConfig,
        run_checkpoint_record: RunCheckpointRecord,
        source: TaskPlanSource,
        manifests: tuple[DatasetManifest, ...],
        governance_publication: _GovernancePublicationContext | None,
        observer: RunObserver,
        aggregate_stages: Sequence[DatasetAggregateStage],
        existing_checkpoint_status: str | None,
        cluster_session: AbstractContextManager[None],
    ) -> RuntimeResult:
        """Execute and recover a single-pass Run by Task, without page barriers."""

        import ray

        import recipe.govern.checkpoint.ray_actor as checkpoint_actor

        assert checkpoint_config.path is not None
        if governance_publication is None:
            raise ContractError("Governance Writer publication context is missing")
        scratch_root = self._annotation_work_root(run_id)
        ensure_local_directory(scratch_root, "annotation_scratch_root")
        if run_checkpoint_record.result_protocol != "result-shard/v1":
            raise ConfigurationError(
                "single-pass Governance requires result-shard/v1; "
                "use a new run_id for checkpoints from the retired completion-v2 protocol"
            )
        # Each attempt rebuilds publication references from replay or verified
        # outputs; references from an earlier attempt may have different versions.
        self._annotation_publications.clear()
        self._incomplete_annotation_datasets.clear()
        observer.stage(RunPhase.EXECUTING, _first_executable_stage_name(plan))
        manifest_by_uri = {manifest.dataset_uri: manifest for manifest in manifests}
        accounting = None
        from recipe.govern.governance.sqlite_inputs import input_file_identity, input_files_proof

        annotation_directory = scratch_root / f".annotation-inputs-{run_id}"
        annotation_directory.mkdir(parents=True, exist_ok=True)
        had_annotation_inputs = any(annotation_directory.glob("*.sqlite3"))
        inputs_consumed = False

        @contextmanager
        def publication_input_lifetime() -> Iterator[None]:
            try:
                yield
            finally:
                # Preserve failed attempts; reclaim internal inputs only after
                # finalized output is durable and every local reader has closed.
                if inputs_consumed:
                    shutil.rmtree(annotation_directory)

        with (
            publication_input_lifetime(),
            tempfile.TemporaryDirectory(
                dir=scratch_root, prefix=f".task-accounting-{run_id}."
            ) as accounting_directory,
            ExitStack() as prepared_resources,
            cluster_session,
            self._execution_storage_session(),
        ):
            writer.prepare_faiss_source(source)
            prepared_annotations: dict[str, AnnotationRowSpool] = {}

            def committed_inputs_require_file(dataset_uri: str, path: Path | None = None) -> bool:
                manifest = manifest_by_uri[dataset_uri]
                ids = iter(task_accounting.iter_task_ids(manifest.dataset_id))
                while batch := tuple(islice(ids, 256)):
                    facts = ray.get(actor.lookup_task_commits.remote(list(batch)))
                    for task_id, fact in zip(batch, facts, strict=True):
                        proof = None if fact is None else fact["local_inputs"]
                        if proof is None:
                            continue
                        if path is None:
                            return True
                        if proof.get("schema_version") == "sqlite-publication-inputs/v2":
                            if f"governance/{path.name}" in proof["files"]:
                                return True
                        else:
                            task, _ = task_accounting.load_task(task_id)
                            if path in finalization.task_input_paths(task):
                                return True
                return False

            def annotation_inputs(dataset_uri: str) -> AnnotationRowSpool:
                spool = prepared_annotations.get(dataset_uri)
                if spool is None:
                    manifest = manifest_by_uri[dataset_uri]
                    path = annotation_directory / f"rows-{manifest.dataset_id}.sqlite3"
                    if (
                        not path.exists()
                        and (require_existing_inputs or existing_checkpoint_status is not None)
                        and committed_inputs_require_file(dataset_uri)
                    ):
                        raise FileNotFoundError(
                            f"required Annotation input is missing: run_id={run_id} path={path}"
                        )
                    spool = prepared_resources.enter_context(AnnotationRowSpool(path, durable=True))
                    prepared_annotations[dataset_uri] = spool
                return spool

            def publish_annotations_for_dataset(dataset_uri: str) -> None:
                if (
                    not annotation_enabled
                    or manifest_by_uri[dataset_uri].expected_episode_count == 0
                    or any(
                        value.source_dataset_uri == dataset_uri
                        for value in self._annotation_publications
                    )
                ):
                    return
                import sqlite3
                from contextlib import closing

                path = (
                    annotation_directory / f"rows-{manifest_by_uri[dataset_uri].dataset_id}.sqlite3"
                )
                if not path.is_file():
                    raise FileNotFoundError(
                        f"required Annotation input is missing: run_id={run_id} path={path}"
                    )
                with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
                    if db.execute("SELECT COUNT(*) FROM annotation_rows").fetchone() == (0,):
                        return
                self._publish_annotation_dataset(
                    manifest_by_uri[dataset_uri],
                    (),
                    run_id=run_id,
                    source_spool_path=path,
                )

            dataset_publication_enabled = bool(self.dataset_materialization_plans)
            aggregate_enabled = bool(aggregate_stages)
            statistics_enabled = any(
                stage.name == "field_statistics" or stage.name.endswith(".field_statistics")
                for stage in plan.stages
            )
            early_dataset_publication = (
                not dataset_publication_enabled and not aggregate_enabled and not statistics_enabled
            )
            annotation_publisher = AnnotationPublisher(
                self.stores, scratch_root=scratch_root, router=self.output_router
            )
            annotation_enabled = any(
                isinstance(stage, (DerivationOperator, SubtaskAnnotationOperator))
                for stage in plan.pipeline.stages
            )

            def completed_annotation_outputs(
                dataset_uri: str,
                annotations: Sequence[AnnotationPublishResult] | None = None,
            ) -> Mapping[str, object]:
                values = self._annotation_publications if annotations is None else annotations
                row_count = None
                path = (
                    annotation_directory / f"rows-{manifest_by_uri[dataset_uri].dataset_id}.sqlite3"
                )
                if annotations is None and path.exists():
                    import sqlite3
                    from contextlib import closing

                    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
                        row_count = db.execute("SELECT COUNT(*) FROM annotation_rows").fetchone()[0]
                elif annotations is not None:
                    row_count = sum(value.counts.annotation_row_count for value in annotations)
                return {
                    "schema_version": "task-annotation-completion/v1",
                    "run_id": run_id,
                    "plan_fingerprint": plan.fingerprint,
                    "source_fingerprint": run_checkpoint_record.source_fingerprint,
                    "formats": [value.value for value in annotation_publisher.formats],
                    "annotation_row_count": row_count,
                    "annotations": [
                        value.to_dict()
                        for value in (values)
                        if value.source_dataset_uri == dataset_uri
                    ],
                }

            def record_replayed_outputs(
                dataset_uri: str, annotation: AnnotationPublishResult | None
            ) -> None:
                if annotation is not None:
                    GovernanceFinalizationSession.refresh_completed_outputs(
                        governance_publication.publisher,
                        run_id=run_id,
                        dataset_uri=dataset_uri,
                        completion=completed_annotation_outputs(dataset_uri, (annotation,)),
                    )

            def restore_annotation_outputs(dataset_uri: str, value: Mapping[str, object]) -> bool:
                if (
                    value.get("schema_version"),
                    value.get("run_id"),
                    value.get("plan_fingerprint"),
                    value.get("source_fingerprint"),
                    value.get("formats"),
                ) != (
                    "task-annotation-completion/v1",
                    run_id,
                    plan.fingerprint,
                    run_checkpoint_record.source_fingerprint,
                    [item.value for item in annotation_publisher.formats],
                ):
                    return False
                raw = value.get("annotations")
                if raw == [] and value.get("annotation_row_count") == 0:
                    return True
                if not isinstance(raw, list) or len(raw) != 1:
                    return False
                try:
                    annotation = AnnotationPublishResult.from_dict(raw[0])
                except (KeyError, TypeError, ValueError):
                    return False
                target = governance_publication.output_plan.for_dataset(dataset_uri).require(
                    OutputKind.ANNOTATION
                )
                if (
                    annotation.dataset_id,
                    annotation.source_dataset_uri,
                    annotation.run_id,
                    annotation.store_name,
                ) != (
                    manifest_by_uri[dataset_uri].dataset_id,
                    dataset_uri,
                    run_id,
                    target.store_name,
                ):
                    return False
                for ref in (
                    annotation.parquet_ref,
                    *annotation.part_artifact_refs,
                    *((annotation.jsonl_ref,) if annotation.jsonl_ref is not None else ()),
                ):
                    if not uri_contains(target.root_uri, ref.location.uri):
                        return False
                    target.store.stat(ref.location)
                    verification = target.store.verify(ref, level=VerificationLevel.IDENTITY)
                    if verification.status is VerificationStatus.MISSING:
                        raise StorageNotFoundError(
                            f"Annotation recovery file missing run_id={run_id} "
                            f"uri={ref.location.uri}: {verification.message}"
                        )
                    if verification.status is VerificationStatus.UNAVAILABLE:
                        raise StorageError(
                            f"Annotation recovery verification unavailable run_id={run_id} "
                            f"uri={ref.location.uri}: {verification.message}"
                        )
                    if not verification.valid:
                        return False
                self._annotation_publications.append(annotation)
                return True

            from recipe.govern.pipeline.task_accounting import TaskStreamAccounting

            task_accounting = TaskStreamAccounting(
                Path(accounting_directory) / "task-accounting.sqlite3",
                total_episodes=source.collection.episode_count,
                source=source,
                # This attempt's temporary index is rebuilt from the frozen plan
                # and committed shards; checkpoint durability stays with the actor.
                durable=False,
            )
            accounting = task_accounting
            try:
                actor = checkpoint_actor.create_or_get_checkpoint_actor(
                    checkpoint_config.path,
                    run_id=run_id,
                    map_size=checkpoint_config.lmdb_map_size_bytes,
                    result_protocol=run_checkpoint_record.result_protocol,
                )
            except BaseException:
                accounting.close()
                raise

            try:
                require_existing_inputs = ray.get(actor.has_input_bindings.remote())
            except BaseException:
                accounting.close()
                checkpoint_actor.shutdown_checkpoint_actor(run_id=run_id)
                raise

            segments = (
                governance_publication.publisher.scratch_root
                / f".governance-finalize.{run_id}"
                / "segments"
            )
            general_inputs = segments.parent / "rows.sqlite3"
            retained_wide_inputs = general_inputs.exists() or any(
                path.name != "index.sqlite3" for path in segments.glob("*.sqlite3")
            )
            had_publication_inputs = (
                had_annotation_inputs or general_inputs.exists() or any(segments.glob("*.sqlite3"))
            )
            if (
                existing_checkpoint_status is not None
                and not retained_wide_inputs
                and not require_existing_inputs
                and not segments.exists()
            ):
                from recipe.govern.pipeline.worker_checkpoint_replay import (
                    try_worker_checkpoint_replay,
                )

                try:
                    restored = try_worker_checkpoint_replay(
                        self,
                        writer=writer,
                        plan=plan,
                        run_id=run_id,
                        checkpoint_config=checkpoint_config,
                        record=run_checkpoint_record,
                        source=source,
                        manifests=manifests,
                        publication=governance_publication,
                        observer=observer,
                        aggregate_stages=aggregate_stages,
                        actor=actor,
                        accounting=task_accounting,
                        record_completed_outputs=record_replayed_outputs,
                    )
                except BaseException:
                    accounting.close()
                    checkpoint_actor.shutdown_checkpoint_actor(run_id=run_id)
                    raise
                if restored is not None:
                    accounting.close()
                    checkpoint_actor.shutdown_checkpoint_actor(run_id=run_id)
                    inputs_consumed = True
                    return restored

            def reusable_dataset(manifest: DatasetManifest) -> bool:
                tasks = iter(task_accounting.iter_task_ids(manifest.dataset_id))
                while task_ids := tuple(islice(tasks, 256)):
                    lookups = ray.get(actor.lookup_task_commits.remote(task_ids))
                    if len(lookups) != len(task_ids):
                        raise DataInvariantError("checkpoint Task lookup length differs")
                    if any(item is None for item in lookups):
                        return False
                return True

            aggregate_output_stages = {stage.name for stage in aggregate_stages}
            deferred_result_rows = dataset_publication_enabled or any(
                item.stage_name in aggregate_output_stages
                for item in writer.governance_schema.outputs
            )
            if self.result_consumer is not None:
                from recipe.govern.result_retention import register_retained_results

                assert source.persisted_root is not None
                register_retained_results(
                    checkpoint_config.path / run_id,
                    consumer_id=self.result_consumer,
                    run_id=run_id,
                    checkpoint_root=checkpoint_config.path,
                    plan_root=source.persisted_root,
                    sql_root=governance_publication.publisher.scratch_root,
                    defer_rows=deferred_result_rows,
                    map_size=checkpoint_config.lmdb_map_size_bytes,
                )
            from recipe.govern.result_retention import result_inputs_retained

            preserve_inputs = result_inputs_retained(checkpoint_config.path / run_id)
            stream_final_rows = preserve_inputs and not deferred_result_rows
            try:
                finalization = GovernanceFinalizationSession(
                    writer,
                    publisher=governance_publication.publisher,
                    output_plan=governance_publication.output_plan,
                    catalog_projector=governance_publication.catalog_projector,
                    catalog_collection=governance_publication.catalog_collection,
                    catalog_publisher=governance_publication.catalog_publisher,
                    post_publication=publish_annotations_for_dataset,
                    completed_outputs=completed_annotation_outputs if annotation_enabled else None,
                    restore_completed_outputs=(
                        restore_annotation_outputs if annotation_enabled else None
                    ),
                    project_from_spool=True,
                    preseal_parts=early_dataset_publication,
                    reuse_scratch=early_dataset_publication,
                    reusable_dataset=reusable_dataset,
                    retain_inputs=True,
                    preserve_inputs=preserve_inputs,
                    require_existing_index=(
                        early_dataset_publication
                        and (
                            require_existing_inputs
                            or (existing_checkpoint_status is not None and segments.exists())
                        )
                    ),
                    requires_input_file=committed_inputs_require_file,
                    frame_detection_tasks=(
                        source.iter_dataset_tasks
                        if existing_checkpoint_status is not None
                        and writer.frame_detections_enabled
                        else None
                    ),
                )
            except BaseException:
                accounting.close()
                checkpoint_actor.shutdown_checkpoint_actor(run_id=run_id)
                raise

            try:
                publication_path = annotation_directory / "dataset-publication.sqlite3"
                if require_existing_inputs and (
                    dataset_publication_enabled or aggregate_enabled or statistics_enabled
                ):
                    input_file_identity(publication_path, expected_version=1)
                publication_index = (
                    DatasetPublicationIndex(scratch_root, path=publication_path)
                    if dataset_publication_enabled or aggregate_enabled or statistics_enabled
                    else None
                )
            except BaseException:
                accounting.close()
                finalization.close(drain=False)
                checkpoint_actor.shutdown_checkpoint_actor(run_id=run_id)
                raise

            # Only the admitted group may initialize input identities before Task commit.
            written_input_tasks: set[str] = set()

            def local_input_proof(
                task: EpisodeRefTask, manifest: DatasetManifest
            ) -> Mapping[str, object] | None:
                written = task.task_id in written_input_tasks
                written_input_tasks.discard(task.task_id)
                paths = {}
                if publication_index is None or stream_final_rows:
                    paths.update(
                        {
                            f"governance/{path.name}": path
                            for path in finalization.task_input_paths(task)
                        }
                    )
                if publication_index is not None:
                    paths["postprocessing/index"] = publication_index.path
                if annotation_enabled:
                    paths["annotation/rows"] = (
                        annotation_directory / f"rows-{manifest.dataset_id}.sqlite3"
                    )
                return input_files_proof(paths, initialize=written)

            pending_governance: list[GovernanceTaskResult | PreparedTaskReplay] = []
            pending_derivations: list[EpisodeDerivation] = []
            pending_rows = 0

            def discard_task_inputs(result: GovernanceTaskResult | PreparedTaskReplay) -> None:
                if not had_publication_inputs:
                    return
                ray.get(actor.invalidate_inputs.remote([result.task_id]))
                task, manifest = task_accounting.load_task(result.task_id)
                if publication_index is None or stream_final_rows:
                    finalization.discard_task_inputs(task)
                if publication_index is not None:
                    publication_index.discard_task_inputs(
                        task.task_id,
                        manifest.dataset_uri,
                        tuple(ref.episode_uid for ref in task.episode_refs),
                    )
                if annotation_enabled:
                    annotation_inputs(manifest.dataset_uri).discard_parents(
                        ref.episode_uid for ref in task.episode_refs
                    )

            def flush_result_indexes() -> None:
                nonlocal pending_rows
                if pending_governance:
                    finalization.append_many(pending_governance, advance=False)
                    if annotation_enabled:
                        by_dataset: dict[str, list[PreparedTaskReplay]] = {}
                        for result in pending_governance:
                            if isinstance(result, PreparedTaskReplay):
                                by_dataset.setdefault(result.dataset_uri, []).append(result)
                        for uri, results in by_dataset.items():
                            annotation_inputs(uri).append_prepared_many(results)
                    pending_governance.clear()
                if pending_derivations:
                    by_uri: dict[str, list[EpisodeDerivation]] = {}
                    for derivation in pending_derivations:
                        by_uri.setdefault(derivation.dataset_uri, []).append(derivation)
                    for uri, values in by_uri.items():
                        annotation_inputs(uri).append_derivations(manifest_by_uri[uri], values)
                    pending_derivations.clear()
                pending_rows = 0

            def on_result(result: GovernanceTaskResult) -> bool:
                nonlocal pending_rows
                discard_task_inputs(result)
                written_input_tasks.add(result.task_id)
                if annotation_enabled and not result.derivations:
                    manifest = manifest_by_uri[result.dataset_uri]
                    annotation_inputs(result.dataset_uri).append_derivations(manifest, ())
                if publication_index is not None:
                    publication_index.append(result)
                    if not stream_final_rows:
                        pending_derivations.extend(result.derivations)
                if publication_index is None or stream_final_rows:
                    manifest = manifest_by_uri[result.dataset_uri]
                    pending_governance.append(
                        prepare_task_replay(result, finalization.replay_encoding_spec(manifest))
                    )
                pending_rows += max(len(result.rows), len(result.derivations))
                if preserve_inputs or pending_rows >= _STREAM_INGESTION_BATCH_SIZE:
                    flush_result_indexes()
                return not pending_governance and not pending_derivations

            def on_replay_records(result: PreparedTaskReplay) -> bool:
                nonlocal pending_rows
                discard_task_inputs(result)
                written_input_tasks.add(result.task_id)
                pending_governance.append(result)
                pending_rows += max(len(result.rows), len(result.annotation_rows))
                if pending_rows >= _STREAM_INGESTION_BATCH_SIZE:
                    flush_result_indexes()
                return not pending_governance and not pending_derivations

            def on_dataset_complete(
                dataset_id: str, on_failure: Callable[[BaseException], None]
            ) -> Callable[[], bool] | None:
                flush_result_indexes()
                if early_dataset_publication:
                    manifest = task_accounting.load_manifest(dataset_id)
                    prepared = prepared_annotations.get(manifest.dataset_uri)
                    if prepared is not None:
                        prepared.close()
                    finalization.request_dataset_completion(dataset_id)
                    finalization.subscribe_dataset_publication_failure(dataset_id, on_failure)
                    return lambda: finalization.poll_dataset_publication(dataset_id)
                return None

            coordinator: Any | None = None
            coordinator_error: str | None = None
            runtime_deletion_enabled = (
                not aggregate_enabled
                and not dataset_publication_enabled
                and type(reader) is LeRobotReader
            )
            try:
                settled_dataset_ids = finalization.settled_dataset_ids
                cache_profile = (
                    None
                    if self.stores is None or self.stores.profile is None
                    else self.stores.profile.cache
                )
                if (
                    cache_profile is not None
                    and cache_profile.mode is CacheMode.RUN_SCOPED
                    and self.resolved_output_plan is not None
                    and runtime_deletion_enabled
                ):
                    cache_roots = tuple(
                        sorted(
                            {
                                item.cache.root
                                for item in self.resolved_output_plan.datasets
                                if item.cache is not None
                            }
                        )
                    )
                    if cache_roots:
                        from recipe.executor.ray_data.cache_deletion import CacheDeletionCoordinator

                        try:
                            coordinator = CacheDeletionCoordinator(
                                node_ids=self._cache_node_ids(),
                                scope=cache_profile.scope,
                                concurrency=cache_profile.delete_concurrency,
                                run_id=run_id,
                                roots={
                                    str(item.cache.root): item.dataset_uri
                                    for item in self.resolved_output_plan.datasets
                                    if item.cache is not None
                                },
                                work_root=(
                                    str(self.stores.profile.worker_scratch_root / run_id / "media")
                                    if self.stores is not None
                                    and self.stores.profile is not None
                                    and self.stores.profile.worker_scratch_root is not None
                                    and cache_profile.scope is StorageScope.NODE_LOCAL
                                    else None
                                ),
                            )
                        except Exception as error:
                            coordinator_error = str(error)
                            _LOGGER.warning(
                                "runtime cache deletion unavailable run_id=%s; "
                                "cache roots require manual cleanup",
                                run_id,
                                exc_info=True,
                            )
                candidates = (
                    EpisodeCacheCandidates(reader, manifests, self.resolved_output_plan)
                    if coordinator is not None
                    and not aggregate_enabled
                    and not dataset_publication_enabled
                    and self.resolved_output_plan is not None
                    else None
                )
                restored_deletion_skipped = (
                    existing_checkpoint_status is not None and candidates is None
                )

                def on_committed_task(task: EpisodeRefTask, manifest: DatasetManifest) -> None:
                    if candidates is None or coordinator is None:
                        return
                    coordinator.offer_task(candidates, task, manifest)

                ray_profile = self.executor.ray_data_profile
                writer_override = ray_profile.stage_overrides.get(
                    ray_profile.configuration_stage_name(writer)
                )
                shard_runner = ShardCheckpointTaskRunner(
                    result_processing_memory_budget_bytes=self.runtime_plan.result_processing_memory_budget_bytes,
                    result_commit_batch_size=(
                        1 if writer_override is None else writer_override.task_batch_size or 1
                    ),
                    run_id=run_id,
                    source_fingerprint=run_checkpoint_record.source_fingerprint,
                    checkpoint_path=checkpoint_config.path,
                    actor=actor,
                    source=source,
                    accounting=task_accounting,
                    accounting_path=Path(accounting_directory) / "task-accounting.sqlite3",
                    executor=self.executor,
                    plan=plan,
                    start_stage_index=_stage_index(plan, reader.RESUME_STAGE_NAME),
                    observer=observer,
                    before_commit_result=lambda result: writer.commit_task_artifacts(
                        result, governance_publication.output_plan
                    ),
                    on_result=on_result,
                    on_replay_records=on_replay_records if early_dataset_publication else None,
                    replay_encoding_spec=(
                        finalization.replay_encoding_spec if early_dataset_publication else None
                    ),
                    on_ingestion_flush=flush_result_indexes,
                    persisted_inputs=local_input_proof,
                    on_committed_task=on_committed_task,
                    on_restored_task=(
                        on_committed_task
                        if existing_checkpoint_status is not None
                        and candidates is not None
                        and candidates.roots
                        else None
                    ),
                    on_dataset_complete=on_dataset_complete,
                    on_progress=(finalization.advance if early_dataset_publication else None),
                    settled_datasets=(
                        settled_dataset_ids.__contains__ if settled_dataset_ids else None
                    ),
                )
                try:
                    execution, accounting, result_shard_count = shard_runner.run()
                except GovernanceFinalizationError as error:
                    _record_incomplete_governance_run(
                        checkpoint_config.path,
                        record=run_checkpoint_record,
                        error=error,
                    )
                    raise
                flush_result_indexes()
                resume_accounting = accounting.verify_complete()
                task_report = self.executor.last_dataset_task_report
                if task_report is not None:
                    task_report["completion_boundary"] = (
                        "committed_and_ingested"
                        if not early_dataset_publication
                        else "dataset_published"
                    )
                    write_json_object_atomic(
                        self._require_context().layout.directory / "dataset-window.json",
                        task_report,
                    )
                if existing_checkpoint_status is not None:
                    _LOGGER.info(
                        "checkpoint resume accounted run_id=%s status=%s restored=%d "
                        "processed=%d unresolved=%d",
                        run_id,
                        existing_checkpoint_status,
                        resume_accounting.restored_episodes,
                        resume_accounting.processed_episodes,
                        resume_accounting.unresolved_episodes,
                        extra={
                            "event": "checkpoint.resume_accounted",
                            "component": "runtime",
                            "episode_count": resume_accounting.total_episodes,
                            "checkpoint_fields": CheckpointLogFields(
                                status=existing_checkpoint_status,
                                lmdb_path=str(
                                    checkpoint_database_path(checkpoint_config.path, run_id=run_id)
                                ),
                                completion_lmdb_read=False,
                                total_episodes=resume_accounting.total_episodes,
                                restored_episodes=resume_accounting.restored_episodes,
                                scheduled_episodes=resume_accounting.scheduled_episodes,
                                processed_episodes=resume_accounting.processed_episodes,
                                failure_affected_episodes=(
                                    resume_accounting.failure_affected_episodes
                                ),
                                task_skipped_episodes=resume_accounting.task_skipped_episodes,
                                unresolved_episodes=resume_accounting.unresolved_episodes,
                            ),
                        },
                    )
                write_json_object_atomic(
                    self._require_context().layout.directory / "batch-ingestion.json",
                    {
                        "schema_version": "2",
                        "mode": "checkpoint_result_shards",
                        "task_count": source.collection.task_count,
                        "result_shard_count": result_shard_count,
                        "governance_sqlite_transactions": finalization.batch_transaction_count,
                        "annotation_sqlite_transactions": sum(
                            spool.derivation_transaction_count
                            for spool in prepared_annotations.values()
                        ),
                        "annotation_prepared_sqlite_transactions": sum(
                            spool.prepared_transaction_count
                            for spool in prepared_annotations.values()
                        ),
                        "driver_peak_rss_bytes": _driver_peak_rss_bytes(),
                        "result_processing": shard_runner.processing_diagnostics,
                    },
                )
                observer.stage(RunPhase.FINALIZING, "writer.finalize")
                try:
                    if statistics_enabled:
                        from recipe.common.storage.artifacts import TrainingArtifacts
                        from recipe.govern.govern_artifacts import publish_statistics_results

                        assert publication_index is not None
                        assert self.stores is not None and self.stores.profile is not None
                        receipts = self.stores.profile.receipts
                        if receipts is None:
                            raise ConfigurationError(
                                "field_statistics requires storage.receipts.store"
                            )
                        artifacts = TrainingArtifacts(
                            self.stores, receipts.store, scratch_root, self.training_resources
                        )
                        publish_statistics_results(
                            publication_index.iter_results(), manifests, artifacts, run_id
                        )
                        if (
                            not dataset_publication_enabled
                            and not aggregate_enabled
                            and not stream_final_rows
                        ):
                            finalization.append_many(publication_index.iter_results())
                    if aggregate_enabled:
                        assert publication_index is not None
                        writer.merge_dataset_operator_results(
                            execute_aggregates(
                                aggregate_inputs(source, publication_index.iter_results),
                                stages=aggregate_stages,
                                executor=self.executor,
                                run_id=run_id,
                                failure_policy=plan.failure_policy,
                                checkpoint=AggregateCheckpoint(
                                    root=Path(checkpoint_config.path) / run_id,
                                    actor=actor,
                                    fingerprint=plan.fingerprint,
                                    stores=self.stores,
                                ),
                            )
                        )
                        if not dataset_publication_enabled and not stream_final_rows:
                            finalization.append_many(publication_index.iter_results())
                    if dataset_publication_enabled:
                        dataset_publications, finalized_results = self._publish_datasets(
                            results=(),
                            manifests=manifests,
                            run_id=run_id,
                            publication_index=publication_index,
                        )
                        finalization.append_many(finalized_results)
                    else:
                        dataset_publications = ()
                    output = finalization.finish()
                    output = output.with_dataset_publications(dataset_publications)
                except GovernanceFinalizationError as error:
                    _record_incomplete_governance_run(
                        checkpoint_config.path,
                        record=run_checkpoint_record,
                        error=error,
                    )
                    raise
                except (CatalogProjectionError, CatalogPublicationError) as error:
                    _record_incomplete_catalog_run(
                        checkpoint_config.path,
                        record=run_checkpoint_record,
                        error=error,
                    )
                    raise
                with _timed_finalization_step(run_id, "checkpoint_finalize"):
                    output = self._publish_checkpoint_quality_reports(
                        writer,
                        governance_publication,
                        output,
                        run_id=run_id,
                        checkpoint_path=checkpoint_config.path,
                        source=source,
                        actor=actor,
                    )
                    finalize_run_checkpoint(
                        checkpoint_config.path,
                        record=run_checkpoint_record,
                        output_summary=output.to_checkpoint_dict(),
                    )
                with _timed_finalization_step(run_id, "cache_cleanup"):
                    report_error = None
                    if coordinator is not None:
                        try:
                            coordinator.stop_and_report(
                                self._require_context().layout.directory
                                / "cache-runtime-deletion.json",
                                roots={
                                    str(item.cache.root): item.dataset_uri
                                    for item in (
                                        ()
                                        if self.resolved_output_plan is None
                                        else self.resolved_output_plan.datasets
                                    )
                                    if item.cache is not None
                                },
                                replay_skipped=restored_deletion_skipped,
                            )
                        except Exception as error:
                            report_error = f"runtime deletion report unavailable: {error}"
                            _LOGGER.warning("%s run_id=%s", report_error, run_id, exc_info=True)
                    elif runtime_deletion_enabled and coordinator_error is not None:
                        try:
                            write_json_object_atomic(
                                self._require_context().layout.directory
                                / "cache-runtime-deletion.json",
                                {
                                    "schema_version": "2",
                                    "run_id": run_id,
                                    "inventory_exact": False,
                                    "actors": [],
                                    "errors": [coordinator_error],
                                    "failure_count": 1,
                                    "residual_ranges": [
                                        {
                                            "node_id": "unknown",
                                            "root": str(item.cache.root),
                                            "dataset_uri": item.dataset_uri,
                                            "stop_confirmed": False,
                                            "range": (
                                                "all cache objects; "
                                                "deletion Actor startup unavailable"
                                            ),
                                        }
                                        for item in (
                                            ()
                                            if self.resolved_output_plan is None
                                            else self.resolved_output_plan.datasets
                                        )
                                        if item.cache is not None
                                    ],
                                },
                            )
                        except Exception as error:
                            report_error = f"runtime deletion report unavailable: {error}"
                    cleanup = self._cleanup_after_writer(
                        run_id,
                        coordinator=coordinator,
                        manual_cleanup=runtime_deletion_enabled,
                        cleanup_reason=coordinator_error,
                    )
                    if report_error is not None:
                        cleanup = CacheCleanupResult("pending", reason=report_error)
                        try:
                            write_json_object_atomic(
                                self._require_context().layout.directory / "cache-cleanup.json",
                                cleanup.to_dict(),
                            )
                        except OSError as error:
                            cleanup = CacheCleanupResult(
                                "pending",
                                reason=f"{report_error}; cleanup receipt unavailable: {error}",
                            )
                            _LOGGER.warning("%s run_id=%s", cleanup.reason, run_id, exc_info=True)
                with _timed_finalization_step(run_id, "result_shard_reclaim"):
                    import ray

                    if self.result_consumer is None:
                        ray.get(actor.reclaim_finalized_result_shards.remote())
                inputs_consumed = True
                with _timed_finalization_step(run_id, "ingestion_peak"):
                    _refresh_ingestion_peak(
                        self._require_context().layout.directory / "batch-ingestion.json"
                    )
                return RuntimeResult(
                    run_id,
                    plan,
                    execution,
                    output,
                    resume_accounting,
                    cleanup,
                    annotations=tuple(self._annotation_publications),
                    incomplete_annotation_datasets=tuple(self._incomplete_annotation_datasets),
                )
            finally:
                if coordinator is not None:
                    try:
                        coordinator.stop_and_report(
                            self._require_context().layout.directory / "cache-runtime-deletion.json"
                        )
                    except Exception:
                        _LOGGER.warning(
                            "runtime cache deletion stop failed run_id=%s", run_id, exc_info=True
                        )
                if accounting is not None:
                    with _timed_finalization_step(run_id, "accounting_close"):
                        accounting.close()
                with _timed_finalization_step(run_id, "writer_session_close"):
                    finalization.close(drain=False)
                if finalization.scratch_metrics is not None:
                    write_json_object_atomic(
                        self._require_context().layout.directory / "governance-scratch.json",
                        {
                            "schema_version": "1",
                            "run_id": run_id,
                            **finalization.scratch_metrics,
                        },
                    )
                if publication_index is not None:
                    with _timed_finalization_step(run_id, "publication_index_close"):
                        publication_index.close()
                with _timed_finalization_step(run_id, "checkpoint_actor_shutdown"):
                    checkpoint_actor.shutdown_checkpoint_actor(run_id=run_id)

    def _publish_quality_reports(
        self,
        writer: RuntimeWriter,
        publication: _GovernancePublicationContext | None,
        output: RuntimeOutput,
        *,
        run_id: str,
        facts_for: Callable[[DatasetManifest], Iterable[Mapping[str, Any]]] | None = None,
    ) -> RuntimeOutput:
        plan = self._quality_report_plan
        if plan is None or not plan.enabled or not output.datasets:
            return output
        if publication is None:
            raise ConfigurationError("QC report publication requires output storage")
        return plan.publish(
            output,
            dataset_inputs=writer.iter_dataset_report_inputs(),
            facts_for=facts_for if facts_for is not None else lambda _: (),
            output_plan=publication.output_plan,
            scratch_root=self.runtime_plan.effective_driver_work_root
            / "runs"
            / run_id
            / "scratch"
            / "qc-reports",
        )

    def _publish_checkpoint_quality_reports(
        self,
        writer: RuntimeWriter,
        publication: _GovernancePublicationContext,
        output: RuntimeOutput,
        *,
        run_id: str,
        checkpoint_path: Path,
        source: TaskPlanSource,
        actor: Any,
    ) -> RuntimeOutput:
        plan = self._quality_report_plan
        if plan is None or not plan.has_episode_facts:
            return self._publish_quality_reports(writer, publication, output, run_id=run_id)

        import ray

        from recipe.govern.checkpoint.result_shards import (
            ResultShardDescriptor,
            ResultShardFiles,
            TaskReplayError,
        )
        from recipe.govern.pipeline.shard_checkpoint_runtime import _validate_result

        files = ResultShardFiles(checkpoint_path, run_id=run_id)

        def checkpoint_facts(manifest: DatasetManifest) -> Iterator[Mapping[str, Any]]:
            tasks = iter(source.iter_dataset_tasks(manifest))
            while chunk := tuple(islice(tasks, 256)):
                lookups = ray.get(
                    actor.lookup_task_commits.remote([task.task_id for task in chunk])
                )
                for task, lookup in zip(chunk, lookups, strict=True):
                    if lookup is None:
                        raise DataInvariantError(
                            f"QC report requires committed Task {task.task_id}"
                        )
                    descriptor = ResultShardDescriptor.from_dict(lookup["descriptor"])
                    try:
                        (result,) = files.iter_results(descriptor, task_id=task.task_id)
                        _validate_result(task, result, manifest)
                    except (DataInvariantError, FileNotFoundError) as error:
                        raise TaskReplayError(task.task_id, str(error)) from error
                    for episode in result.aggregate_episodes:
                        if facts := episode_quality_facts(episode):
                            yield facts

        return self._publish_quality_reports(
            writer, publication, output, run_id=run_id, facts_for=checkpoint_facts
        )

    def _reuse_finalized_checkpoint(
        self,
        *,
        record: RunCheckpointRecord,
        checkpoint_config: CheckpointConfig,
        plan: ExecutionPlan,
        run_id: str,
        observer: RunObserver,
        evidence: RuntimeEvidenceSession,
        writer: GovernanceSidecarWriter,
    ) -> RuntimeResult:
        """Return a finalized run without enumerating or materializing its source plan."""

        assert checkpoint_config.path is not None
        assert record.output_summary is not None
        try:
            output = _load_output_summary(record.output_summary)
        except ValueError as error:
            raise ContractError(
                "finalized checkpoint contains an invalid output summary"
            ) from error
        if writer.frame_detections_enabled:
            output = writer.restore_published_artifact_refs(
                output,
                self._resolve_output_plan(
                    plan, (item.source_dataset_uri for item in output.datasets)
                ),
            )
        if output.dataset_reports:
            assert self.stores is not None
            for report in output.dataset_reports:
                _, store = self.stores.select_for_uri(report.artifact_ref.location.uri)
                if not store.verify(report.artifact_ref, level=VerificationLevel.CONTENT).valid:
                    raise ContractError(
                        "finalized Dataset report failed verification: "
                        f"{report.artifact_ref.location.uri}"
                    )
        database_path = checkpoint_database_path(checkpoint_config.path, run_id=run_id)
        _LOGGER.info(
            "repeated run found finalized checkpoint; reusing persisted output "
            "without reading completion LMDB run_id=%s checkpoint_status=%s "
            "lmdb_path=%s completion_lmdb_read=false restored_episodes=%d "
            "scheduled_episodes=0",
            run_id,
            record.status,
            database_path,
            output.total_episodes,
            extra={
                "event": "checkpoint.finalized_reused",
                "component": "runtime",
                "episode_count": output.total_episodes,
                "checkpoint_fields": CheckpointLogFields(
                    status=record.status,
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
        empty = ExecutionResult(outputs=(), failures=(), skipped=())
        observer.set_total(output.total_episodes, stage_name="checkpoint.restored")
        observer.record_progress(
            total_episodes=output.total_episodes,
            restored_episodes=output.total_episodes,
            stage_name="checkpoint.restored",
            force=True,
        )
        cleanup = self._recover_finalized_cache_cleanup(run_id)
        return RuntimeResult(run_id, plan, empty, output, cleanup=cleanup)

    def _cleanup_after_writer(
        self,
        run_id: str,
        *,
        coordinator: Any | None = None,
        manual_cleanup: bool = False,
        cleanup_reason: str | None = None,
    ) -> CacheCleanupResult:
        profile = (
            None
            if self.stores is None or self.stores.profile is None
            else self.stores.profile.cache
        )
        if (
            manual_cleanup
            and coordinator is None
            and profile is not None
            and profile.mode is CacheMode.RUN_SCOPED
            and self.resolved_output_plan is not None
            and any(item.cache is not None for item in self.resolved_output_plan.datasets)
        ):
            result = CacheCleanupResult(
                "pending",
                reason=cleanup_reason or "automatic deletion unavailable; manual cleanup required",
            )
            if cleanup_reason is None:
                result = self._write_finalized_manual_cleanup(run_id, result)
        elif (
            coordinator is None
            and profile is not None
            and profile.mode is CacheMode.RUN_SCOPED
            and self.resolved_output_plan is not None
            and any(item.cache is not None for item in self.resolved_output_plan.datasets)
            and self.cluster_client.state is ClusterState.NEW
        ):
            try:
                with self.cluster_client:
                    return self._cleanup_after_writer(run_id)
            except Exception as error:
                _LOGGER.warning(
                    "Ray cache cleanup unavailable run_id=%s: %s",
                    run_id,
                    error,
                    exc_info=True,
                )
                result = CacheCleanupResult("pending", reason=f"Ray cleanup unavailable: {error}")
        else:
            try:
                node_ids = () if coordinator is not None else self._cache_node_ids()
            except Exception as error:
                _LOGGER.warning(
                    "Ray cache node discovery unavailable run_id=%s: %s",
                    run_id,
                    error,
                    exc_info=True,
                )
                result = cleanup_after_writer(
                    self.resolved_output_plan,
                    profile,
                    node_ids=(),
                    run_id=run_id,
                )
                if result.pending:
                    result = CacheCleanupResult(
                        "pending", reason=f"Ray cache node discovery unavailable: {error}"
                    )
            else:
                result = cleanup_after_writer(
                    self.resolved_output_plan,
                    profile,
                    node_ids=node_ids,
                    run_id=run_id,
                    coordinator=coordinator,
                )
        try:
            write_json_object_atomic(
                self._require_context().layout.directory / "cache-cleanup.json",
                result.to_dict(),
            )
        except OSError as error:
            _LOGGER.warning(
                "cache cleanup receipt unavailable run_id=%s: %s", run_id, error, exc_info=True
            )
            return CacheCleanupResult("pending", reason=f"cleanup receipt unavailable: {error}")
        return result

    def _recover_finalized_cache_cleanup(self, run_id: str) -> CacheCleanupResult | None:
        """Read historical receipts; finalized reuse never starts automatic deletion."""
        context = self._require_context()
        receipt_path = context.layout.directory / "cache-cleanup.json"
        profile = (
            None
            if self.stores is None or self.stores.profile is None
            else self.stores.profile.cache
        )
        if receipt_path.exists():
            try:
                raw_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if not isinstance(raw_receipt, dict):
                    raise ValueError("cleanup receipt is not an object")
                receipt = CacheCleanupResult.from_dict(raw_receipt)
                if (
                    receipt.status == "not_applicable"
                    and profile is not None
                    and profile.mode is CacheMode.RUN_SCOPED
                ):
                    receipt = CacheCleanupResult(
                        "pending", reason="finalized cache policy changed; manual cleanup required"
                    )
                    return self._write_finalized_manual_cleanup(run_id, receipt)
                if receipt.pending:
                    report_path = context.layout.directory / "cache-runtime-deletion.json"
                    try:
                        raw_report = json.loads(report_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        raw_report = None
                    if not isinstance(raw_report, dict) or raw_report.get("schema_version") != "2":
                        return self._write_finalized_manual_cleanup(run_id, receipt)
                return receipt
            except (OSError, ValueError) as error:
                raise ContractError(f"invalid cache cleanup receipt: {receipt_path}") from error
        if profile is None or profile.mode is CacheMode.REUSABLE:
            return None
        return self._write_finalized_manual_cleanup(
            run_id,
            CacheCleanupResult(
                "pending", reason="finalized Run has no cleanup receipt; manual cleanup required"
            ),
        )

    def _write_finalized_manual_cleanup(
        self, run_id: str, receipt: CacheCleanupResult
    ) -> CacheCleanupResult:
        context = self._require_context()
        try:
            frozen = json.loads(context.layout.effective_plan_file.read_text(encoding="utf-8"))
            targets = frozen["resolved_output_plan"]["datasets"]
            if not any(item.get("cache") is not None for item in targets):
                receipt = CacheCleanupResult("not_applicable")
                write_json_object_atomic(
                    context.layout.directory / "cache-cleanup.json", receipt.to_dict()
                )
                return receipt
            write_json_object_atomic(
                context.layout.directory / "cache-runtime-deletion.json",
                {
                    "schema_version": "2",
                    "run_id": run_id,
                    "policy": "best_effort_manual_remainder",
                    "finalized_reuse": True,
                    "inventory_exact": False,
                    "actors": [],
                    "residual_ranges": [
                        {
                            "node_id": "unknown",
                            "root": item["cache"]["root"],
                            "dataset_uri": item["dataset_uri"],
                            "stop_confirmed": False,
                            "range": "frozen cache objects; historical stop is unconfirmed",
                        }
                        for item in targets
                        if item.get("cache") is not None
                    ],
                },
            )
            write_json_object_atomic(
                context.layout.directory / "cache-cleanup.json", receipt.to_dict()
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            return CacheCleanupResult(
                "pending", reason=f"finalized cleanup report unavailable: {error}"
            )
        return receipt

    def _cache_node_ids(self) -> tuple[str, ...]:
        if self.cluster_client.state is not ClusterState.CONNECTED:
            return ()
        return self.executor.cache_node_ids()

    @contextmanager
    def _execution_storage_session(self) -> Iterator[None]:
        self._qualify_plan_store_visibility()
        yield

    def _qualify_plan_store_visibility(self) -> None:
        configured = self.runtime_plan.plan_store
        report_path = self._require_context().layout.directory / "plan-store-visibility.json"
        base: dict[str, object] = {
            "schema_version": "1",
            "run_id": self._require_context().run_id,
            "scope": configured.scope.value,
            "path": str(configured.path),
        }
        if not self._plan_store_required:
            write_json_object_atomic(
                report_path,
                {**base, "status": "not_required", "qualification": None},
            )
            return
        if configured.scope is PlanStoreScope.NODE_LOCAL:
            write_json_object_atomic(
                report_path,
                {**base, "status": "not_required", "qualification": None},
            )
            return
        try:
            qualification = self.executor.qualify_plan_store_visibility(configured.path)
        except Exception as error:
            write_json_object_atomic(
                report_path,
                {
                    **base,
                    "status": "rejected",
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
            )
            raise
        if qualification.path != configured.path:
            raise ContractError("PlanStore visibility probe resolved a different path")
        write_json_object_atomic(
            report_path,
            {**base, "status": "qualified", "qualification": qualification.to_dict()},
        )

    def _prepare_task_plan(
        self,
        reader: LeRobotReader,
        *,
        run_id: str,
        execution_plan_fingerprint: str,
    ) -> TaskPlanSource:
        """Freeze a v2 Task stream without assigning physical page identities."""

        self._plan_store_required = False
        configured = self.runtime_plan.plan_store
        task_plan_path = configured.path / "runs" / run_id
        active_config = PlanStoreConfig(
            configured.scope,
            task_plan_path,
            configured.plan_memory_budget_bytes,
        )
        store = TaskPlanStore(active_config.path)
        run_directory = self._require_context().layout.directory
        metadata_snapshot = run_directory / "reader-metadata.json"
        if (store.root / "collection.v3.seal.json").exists():
            recovered_metadata = store.root / "reader-metadata.json"
            if not metadata_snapshot.is_file() and recovered_metadata.is_file():
                shutil.copy2(recovered_metadata, metadata_snapshot)
            self._plan_store_required = True
            _bind_task_plan_execution(
                store.root,
                run_id=run_id,
                execution_plan_fingerprint=execution_plan_fingerprint,
            )
            source = store.open_source(validate_records=False)
            if source.source_identity is None:
                raise DataInvariantError("committed Task plan lacks frozen source identity")
            reader.restore_remote_metadata(
                metadata_snapshot,
                expected_source_identity=source.source_identity,
            )
            if not reader.has_remote_inputs:
                reader.verify_discovery_source_identity(source.source_identity)
            return source

        if metadata_snapshot.is_file():
            reader.restore_prepared_remote_metadata(
                metadata_snapshot,
                report_path=run_directory / "metadata-preparation.json",
            )
        else:
            reader.prepare_remote_metadata(
                snapshot_path=metadata_snapshot,
                report_path=run_directory / "metadata-preparation.json",
            )
        frozen = reader.freeze_task_plan(
            dataset_task_processor=getattr(self.executor, "process_dataset_plan_tasks", None),
            skip_report_path=run_directory / "dataset-plan-skips.json",
        )
        profile = (
            TransferStorageProfile()
            if self.stores is None or self.stores.profile is None
            else self.stores.profile.transfer
        )
        preflight = run_planning_preflight(
            frozen,
            plan_store=active_config,
            transfer=profile,
            metadata_bytes=frozen.required_metadata_bytes,
            report_path=run_directory / "planning-preflight.json",
            planning_scratch_path=(
                self.runtime_plan.effective_planning_scratch_root / "runs" / run_id / ".planning"
            ),
        )
        prepared = store.prepare(
            frozen,
            memory_budget_bytes=active_config.plan_memory_budget_bytes,
            force_spill=False,
            persist=self.result_consumer is not None,
        )
        if prepared.mode == "spill" or self.result_consumer is not None:
            self._plan_store_required = True
            _bind_task_plan_execution(
                store.root,
                run_id=run_id,
                execution_plan_fingerprint=execution_plan_fingerprint,
            )
        write_json_object_atomic(
            run_directory / "plan-preparation.json",
            {
                "schema_version": "2",
                "predicted_mode": preflight.predicted_mode,
                "final_mode": prepared.mode,
                "plan_memory_budget_bytes": active_config.plan_memory_budget_bytes,
                "actual_plan_bytes": prepared.actual_plan_bytes,
                "peak_in_memory_plan_bytes": prepared.peak_in_memory_plan_bytes,
                "dataset_count": len(prepared.source.manifests),
                "task_count": prepared.source.collection.task_count,
                "plan_fingerprint": prepared.source.collection.plan_fingerprint,
            },
        )
        return prepared.source

    def _persist_adr35_resource_reports(self, *, run_id: str) -> None:
        """Best-effort durable evidence for process-wide transfer/publication hard caps."""

        run_directory = self._require_context().layout.directory
        plan_store_visibility_path = run_directory / "plan-store-visibility.json"
        configured_plan_store = self.runtime_plan.plan_store
        if not plan_store_visibility_path.exists():
            try:
                write_json_object_atomic(
                    plan_store_visibility_path,
                    {
                        "schema_version": "1",
                        "run_id": run_id,
                        "scope": configured_plan_store.scope.value,
                        "path": str(configured_plan_store.path),
                        "status": (
                            "not_required"
                            if configured_plan_store.scope is PlanStoreScope.NODE_LOCAL
                            else "not_exercised"
                        ),
                        "qualification": None,
                    },
                )
            except Exception:
                _LOGGER.error(
                    "PlanStore visibility evidence unavailable run_id=%s",
                    run_id,
                    exc_info=True,
                )
        budget = None if self.stores is None else self.stores.transfer_budget
        if budget is not None:
            try:
                transfer_metrics = budget.snapshot()
                transfer_limits = {
                    "pending_transfers": (
                        transfer_metrics.peak_pending_transfers
                        <= budget.profile.max_pending_transfers
                    ),
                    "requests": (
                        transfer_metrics.peak_active_requests
                        <= budget.profile.max_concurrent_requests
                    ),
                    "upload_requests": (
                        transfer_metrics.peak_active_upload_requests
                        <= budget.profile.max_concurrent_upload_requests
                    ),
                }
                write_json_object_atomic(
                    run_directory / "transfer-budget.json",
                    {
                        "schema_version": "2",
                        "run_id": run_id,
                        "profile": budget.profile.to_dict(),
                        "metrics": transfer_metrics.to_dict(),
                        "limits": transfer_limits,
                        "limits_satisfied": all(transfer_limits.values()),
                        "environment": {
                            "pid": os.getpid(),
                            "platform": platform.platform(),
                            "python_version": sys.version.split()[0],
                        },
                    },
                )
            except Exception:
                _LOGGER.error(
                    "transfer budget evidence unavailable run_id=%s",
                    run_id,
                    exc_info=True,
                )

        writer = self._publication_report_writer
        self._publication_report_writer = None
        report = None if writer is None else writer.publication_queue_report
        if report is None:
            return
        try:
            publication_limits = {
                "terminal_accounting": (
                    report.completed_datasets + report.failed_datasets == report.dataset_count
                ),
            }
            write_json_object_atomic(
                run_directory / "publication-queue.json",
                {
                    "schema_version": "2",
                    "run_id": run_id,
                    "metrics": report.to_dict(),
                    "limits": publication_limits,
                    "limits_satisfied": all(publication_limits.values()),
                },
            )
        except Exception:
            _LOGGER.error(
                "publication queue evidence unavailable run_id=%s",
                run_id,
                exc_info=True,
            )

    def _resolve_output_plan(
        self,
        plan: ExecutionPlan,
        dataset_uris: Iterable[str],
        *,
        include_catalog: bool = False,
    ) -> ResolvedOutputPlan:
        if self.output_router is None:
            raise ConfigurationError("output preflight requires explicit stores")
        return self.output_router.compile_for_datasets(
            dataset_uris,
            include_catalog=include_catalog,
            include_dataset=bool(plan.dataset_output_descriptors),
            run_id=self._require_context().run_id,
        )

    def _prepare_output_storage(
        self, output_plan: ResolvedOutputPlan, *, evidence: RuntimeEvidenceSession
    ) -> None:
        self.resolved_output_plan = output_plan
        self._require_context().persist_effective_plan(
            storage_plan=self.storage_plan, output_plan=output_plan
        )
        if self.stores is not None:
            smoke_results = run_bound_store_smoke_checks(
                self.stores,
                output_plan,
                run_id=self._require_context().run_id,
            )
            evidence.record_storage_qualification(smoke_results)

    def _prepare_dataset_materialization(
        self,
        *,
        reader: LeRobotReader,
        plan: ExecutionPlan,
        manifests: tuple[DatasetManifest, ...],
        source: TaskPlanSource | None,
        dataset_plans: tuple[DatasetTaskPlan, ...] | None,
    ) -> None:
        self.dataset_materialization_plans = {}
        self.dataset_materialization_formats = {}
        if not plan.dataset_output_descriptors:
            return
        frozen_outputs = tuple(
            FrozenStageOutput.create(
                stage_name=stage.name,
                implementation=stage.stage_implementation,
                descriptor=descriptor,
            )
            for stage, descriptor in plan.dataset_output_descriptors
        )
        plans_by_id = {item.manifest.dataset_id: item for item in (dataset_plans or ())}
        for manifest in manifests:
            if source is not None:
                refs = tuple(
                    ref for task in source.iter_dataset_tasks(manifest) for ref in task.episode_refs
                )
            else:
                dataset_plan = plans_by_id[manifest.dataset_id]
                refs = tuple(ref for task in dataset_plan.tasks for ref in task.episode_refs)
            source_format = reader._format_for_manifest(manifest)
            target_format = LeRobotV21MaterializationFormat(
                source_format.root,
                source_passthrough=plan.materialization_policy.source_passthrough,
            )
            materialization_plan = target_format.prepare(
                manifest=manifest,
                episode_refs=refs,
                outputs=frozen_outputs,
            )
            self.dataset_materialization_formats[manifest.dataset_uri] = target_format
            self.dataset_materialization_plans[manifest.dataset_uri] = materialization_plan

    def _publish_datasets(
        self,
        *,
        results: Iterable[RuntimeTaskResult],
        manifests: Iterable[DatasetManifest],
        run_id: str,
        publication_index: DatasetPublicationIndex | None = None,
    ) -> tuple[tuple[DatasetPublicationSummary, ...], Iterable[RuntimeTaskResult]]:
        if not self.dataset_materialization_plans:
            return (), results
        if self.resolved_output_plan is None or self.governance_scratch_root is None:
            raise ContractError("Dataset publication requires resolved output and scratch roots")
        index = publication_index or DatasetPublicationIndex(self.governance_scratch_root)
        try:
            for result in results:
                index.append(result)
            publisher = DatasetPublisher(
                scratch_root=self.governance_scratch_root,
                run_id=run_id,
            )
            summaries = []
            for manifest in sorted(manifests, key=lambda item: item.dataset_uri):
                materialization_plan = self.dataset_materialization_plans[manifest.dataset_uri]
                published = publisher.finalize_worker_result(
                    format=self.dataset_materialization_formats[manifest.dataset_uri],
                    plan=materialization_plan,
                    target=self.resolved_output_plan.for_dataset(manifest.dataset_uri).require(
                        OutputKind.DATASET
                    ),
                    publication_for_episode=partial(index.publication, manifest.dataset_uri),
                    episode_outputs=index.outputs(manifest.dataset_uri),
                    processing_failed_episode_uids=index.failed(manifest.dataset_uri),
                )
                summaries.append(published.summary)
                index.add_derived(published.derived_artifacts)
            return tuple(summaries), index.iter_enriched_results()
        except BaseException:
            index.close()
            raise

    def _prepare_writer(
        self,
        writer: RuntimeWriter,
        dataset_plans: tuple[DatasetTaskPlan, ...] | None,
        *,
        reporters: Sequence[object] = (),
        sealed_source: TaskPlanSource | None,
        run_id: str,
        plan: ExecutionPlan,
        publication_digest: str | None,
        governance_schema: GovernanceSchemaDescriptor,
        catalog_query_profile: CatalogQueryProfile,
    ) -> _GovernancePublicationContext:
        assert self.stores is not None
        assert self.output_router is not None
        assert self.governance_scratch_root is not None
        output_plan = self.resolved_output_plan
        if output_plan is None:
            raise ContractError("Governance Writer requires a resolved output plan")
        if (dataset_plans is None) == (sealed_source is None):
            raise ContractError("Writer preparation requires exactly one frozen plan source")
        writer.validate_frame_detection_outputs(output_plan, run_id)
        if sealed_source is not None:
            writer.prepare_sealed_source(
                sealed_source,
                run_id=run_id,
                governance_plan_fingerprint=publication_digest or plan.fingerprint,
                governance_schema=governance_schema,
                catalog_query_profile=catalog_query_profile,
            )
        else:
            assert dataset_plans is not None
            writer.prepare(
                dataset_plans,
                run_id=run_id,
                governance_plan_fingerprint=publication_digest or plan.fingerprint,
                governance_schema=governance_schema,
                catalog_query_profile=catalog_query_profile,
            )
        from recipe.govern.governance.dataset_reports import publish_dataset_reports

        writer.dataset_reports = publish_dataset_reports(
            reporters=reporters,
            dataset_inputs=writer.iter_dataset_report_inputs(),
            router=self.output_router,
            run_id=run_id,
            scratch_root=self.governance_scratch_root / "dataset-reports",
            include_dataset_outputs=bool(plan.dataset_output_descriptors),
        )
        publisher = GovernancePublisher(
            self.stores,
            scratch_root=self.governance_scratch_root,
            router=self.output_router,
        )
        if not writer.catalog_enabled:
            return _GovernancePublicationContext(publisher, output_plan)

        # Constructing the publisher performs the deployment-level fail-fast checks
        # for the Driver-local persistent root and Dataset -> OSS routes.
        collection_target = output_plan.collection
        if collection_target is None:
            raise ContractError("Catalog Writer requires a resolved Collection target")
        catalog_publisher = CatalogPublisher(
            self.stores,
            router=self.output_router,
            target=collection_target,
        )
        projection_root = (
            self.governance_scratch_root / "catalog-projections" / f"{run_id}-{uuid.uuid4().hex}"
        )
        collection = writer.build_catalog_collection(
            root_uri=collection_target.source_root_uri,
            input_roots=collection_target.input_roots,
        )
        catalog_projector = CatalogProjector(
            projection_root.joinpath(*collection_target.identity_path.parts),
            query_profile=writer.catalog_query_profile,
            collection=collection,
        )
        return _GovernancePublicationContext(
            publisher,
            output_plan,
            catalog_projector=catalog_projector,
            catalog_collection=collection,
            catalog_publisher=catalog_publisher,
        )

    def _annotation_work_root(self, run_id: str) -> Path:
        return self.annotation_scratch_root or (
            self.runtime_plan.effective_driver_work_root
            / "runs"
            / run_id
            / "scratch"
            / "annotations"
        )

    def _publish_annotations(
        self,
        datasets: Iterable[object],
        results: Iterable[RuntimeTaskResult],
        *,
        run_id: str,
    ) -> None:
        scratch_root = self._annotation_work_root(run_id)
        ensure_local_directory(scratch_root, "annotation_scratch_root")
        with (
            tempfile.TemporaryDirectory(
                dir=scratch_root,
                prefix=f".annotation-derivations-{run_id}.",
            ) as directory,
            AnnotationDerivationSpool(Path(directory) / "derivations.sqlite3") as spool,
        ):
            for result in results:
                spool.append(result.derivations)
            dataset_uris = spool.dataset_uris()
            if not dataset_uris:
                return

            manifests = {
                manifest.dataset_uri: manifest
                for item in datasets
                for manifest in (
                    item
                    if isinstance(item, DatasetManifest)
                    else cast(DatasetTaskPlan, item).manifest,
                )
            }
            for dataset_uri in dataset_uris:
                manifest = manifests.get(dataset_uri)
                if manifest is None:
                    _LOGGER.warning(
                        "annotation publication skipped for unknown dataset "
                        "run_id=%s dataset_uri=%s",
                        run_id,
                        dataset_uri,
                    )
                    continue
                self._publish_annotation_dataset(
                    manifest,
                    spool.dataset_derivations(dataset_uri),
                    run_id=run_id,
                )

    def _publish_annotation_dataset(
        self,
        manifest: DatasetManifest,
        derivations: Iterable[EpisodeDerivation],
        *,
        run_id: str,
        source_spool_path: Path | None = None,
    ) -> None:
        output_plan = self.resolved_output_plan
        scratch_root = self._annotation_work_root(run_id)
        publisher = AnnotationPublisher(
            self.stores,
            scratch_root=scratch_root,
            router=self.output_router,
        )
        prepared_options: dict[str, Any] = (
            {} if source_spool_path is None else {"source_spool_path": source_spool_path}
        )
        try:
            if output_plan is None:
                published = publisher.publish(
                    manifest=manifest,
                    run_id=run_id,
                    derivations=derivations,
                    **prepared_options,
                )
            else:
                published = publisher.publish(
                    manifest=manifest,
                    run_id=run_id,
                    derivations=derivations,
                    **prepared_options,
                    target=output_plan.for_dataset(manifest.dataset_uri).require(
                        OutputKind.ANNOTATION
                    ),
                )
        except AnnotationPublicationError as error:
            log_args = (
                run_id,
                manifest.dataset_uri,
                error.parquet_status,
                error.jsonl_status,
                _annotation_ref_log_value(error.parquet_ref),
                _annotation_ref_log_value(error.jsonl_ref),
            )
            if (
                error.failed_format == AnnotationFormat.JSONL.value
                and error.parquet_ref is not None
            ):
                self._incomplete_annotation_datasets.append(manifest.dataset_uri)
                _LOGGER.warning(
                    "annotation publication failed and will not block run finalization "
                    "run_id=%s dataset_uri=%s parquet_status=%s jsonl_status=%s "
                    "parquet_ref=%s jsonl_ref=%s",
                    *log_args,
                    exc_info=True,
                )
                return
            _LOGGER.error(
                "authoritative annotation Parquet publication failed; "
                "run finalization is blocked run_id=%s dataset_uri=%s "
                "parquet_status=%s jsonl_status=%s parquet_ref=%s jsonl_ref=%s",
                *log_args,
                exc_info=True,
            )
            raise
        self._annotation_publications.append(published)
        _LOGGER.info(
            "annotation publication completed run_id=%s dataset_uri=%s "
            "derivations=%d children=%d empty=%d rows=%d "
            "output_form=%s part_count=%d jsonl=%s",
            run_id,
            manifest.dataset_uri,
            published.counts.derivation_result_count,
            published.counts.child_row_count,
            published.counts.empty_result_count,
            published.counts.annotation_row_count,
            published.output_form,
            published.part_count,
            "published" if published.jsonl_ref is not None else "skipped",
        )

    def _validate_writer_dependencies(self, writer: RuntimeWriter) -> None:
        del writer
        if self.stores is None or self.governance_scratch_root is None:
            raise ConfigurationError(
                "GovernanceSidecarWriter requires explicit stores and "
                "governance_scratch_root runtime dependencies"
            )


def _run_control_paths(context: RuntimeContext) -> RunControlPaths:
    return RunControlPaths.from_layout(context.layout)


def _bind_task_plan_execution(
    root: Path,
    *,
    run_id: str,
    execution_plan_fingerprint: str,
) -> None:
    """Bind a v2 Task plan to its logical Recipe identity."""

    if len(execution_plan_fingerprint) != 64 or any(
        character not in "0123456789abcdef" for character in execution_plan_fingerprint
    ):
        raise ValueError("execution_plan_fingerprint must be a lowercase SHA-256 digest")
    target = root / "runtime-plan.json"
    expected = {
        "execution_plan_fingerprint": execution_plan_fingerprint,
        "run_id": run_id,
        "schema_version": "3",
    }
    if not target.exists():
        write_json_object_atomic(target, expected)
        return
    try:
        observed = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataInvariantError(f"Task plan execution binding is unreadable: {target}") from error
    if not isinstance(observed, Mapping) or set(observed) != set(expected):
        raise DataInvariantError(f"Task plan execution binding is invalid: {target}")
    if observed != expected:
        field = next(key for key in expected if observed.get(key) != expected[key])
        raise ConfigurationError(
            f"Task plan execution {field} differs for the same run_id; "
            "use the original Recipe or a new run_id"
        )


def _reject_legacy_task_run_controls(
    checkpoint_path: Path,
    *,
    plan_store_root: Path,
    run_id: str,
) -> None:
    plan_root = plan_store_root / "runs" / run_id
    spool_root = checkpoint_result_spool_directory(checkpoint_path, run_id=run_id)
    if (plan_root / "collection-seal.json").exists() or (spool_root / "manifest.json").exists():
        raise DataInvariantError(
            "same run_id contains the retired page control format; use a new run_id"
        )


def _record_incomplete_governance_run(
    checkpoint_path: Path,
    *,
    record: RunCheckpointRecord,
    error: GovernanceFinalizationError,
) -> None:
    """Retain committed result shards while recording dataset diagnostics."""

    mark_run_checkpoint_incomplete(
        checkpoint_path,
        record=record,
        output_summary=error.to_output_summary(),
    )
    _LOGGER.error(
        "Governance finalization incomplete run_id=%s failed_datasets=%d published_datasets=%d",
        record.run_id,
        len(error.failures),
        len(error.publications),
    )


def _record_incomplete_catalog_run(
    checkpoint_path: Path,
    *,
    record: RunCheckpointRecord,
    error: CatalogProjectionError | CatalogPublicationError,
) -> None:
    """Retain committed result shards while making Catalog finalize resumable."""

    mark_run_checkpoint_incomplete(checkpoint_path, record=record)
    _LOGGER.error(
        "Catalog finalization incomplete run_id=%s error_type=%s error=%s",
        record.run_id,
        type(error).__name__,
        error,
    )


def _load_output_summary(raw: Mapping[str, object]) -> GovernanceCollectionWriteResult:
    return GovernanceCollectionWriteResult.from_checkpoint_dict(raw)


def _is_writer_task_result(result: object) -> bool:
    return isinstance(result, GovernanceTaskResult)


def _validated_writer_results(
    writer: RuntimeWriter, results: Iterable[object]
) -> tuple[RuntimeTaskResult, ...]:
    materialized = tuple(results)
    if any(not _is_writer_task_result(result) for result in materialized):
        raise ContractError(f"{type(writer).__name__} Sink emitted an invalid task result")
    return cast(tuple[RuntimeTaskResult, ...], materialized)


def _merge_dataset_aggregates(
    writer: RuntimeWriter,
    stages: Sequence[DatasetAggregateStage],
    *,
    sealed_source: TaskPlanSource | None,
    dataset_plans: tuple[DatasetTaskPlan, ...] | None,
    results: Iterable[RuntimeTaskResult],
) -> None:
    if not stages:
        return
    if (sealed_source is None) == (dataset_plans is None):
        raise ContractError("Dataset aggregation requires exactly one frozen plan source")
    aggregated = (
        run_task_source_aggregates(stages=stages, source=sealed_source, results=results)
        if sealed_source is not None
        else run_dataset_aggregates(
            stages=stages,
            plans=cast(tuple[DatasetTaskPlan, ...], dataset_plans),
            results=results,
        )
    )
    writer.merge_dataset_operator_results(aggregated)


def _finalize_writer(
    writer: RuntimeWriter,
    results: Iterable[RuntimeTaskResult],
    *,
    governance_publication: _GovernancePublicationContext | None,
    preserve_inputs: bool = False,
) -> RuntimeOutput:
    if governance_publication is None:
        raise ContractError("Governance Writer publication context is missing")
    if preserve_inputs:
        finalization = GovernanceFinalizationSession(
            writer,
            publisher=governance_publication.publisher,
            output_plan=governance_publication.output_plan,
            catalog_projector=governance_publication.catalog_projector,
            catalog_collection=governance_publication.catalog_collection,
            catalog_publisher=governance_publication.catalog_publisher,
            project_from_spool=True,
            retain_inputs=True,
            preserve_inputs=True,
        )
        try:
            finalization.append_many(results)
            return finalization.finish()
        finally:
            finalization.close(drain=False)
    return writer.finalize(
        results,
        publisher=governance_publication.publisher,
        output_plan=governance_publication.output_plan,
        catalog_projector=governance_publication.catalog_projector,
        catalog_collection=governance_publication.catalog_collection,
        catalog_publisher=governance_publication.catalog_publisher,
    )


def _result_episode_count(result: RuntimeTaskResult) -> int:
    return len(result.rows)


def _result_episode_uids(results: Iterable[RuntimeTaskResult]) -> Iterator[str]:
    for result in results:
        yield from result.episode_uids


def _raise_terminal_errors(
    execution: ExecutionResult,
    *,
    run_id: str,
    accounting: ResumeAccounting | None = None,
) -> None:
    accounting_suffix = _resume_accounting_suffix(accounting)
    if execution.failure_count:
        if not execution.failures:
            raise ContractError(
                "pipeline reported failed tasks without retaining failure diagnostics"
                f"{accounting_suffix}"
            )
        failed = execution.failures[0]
        raise ExecutionError(
            f"pipeline produced {execution.failure_count} failed task(s); "
            f"first failure: {failed.message}{accounting_suffix}",
            context=ExecutionContext(
                stage_name=failed.stage_name,
                task_id=failed.task_id,
                run_id=run_id,
            ),
            category=failed.category,
        )
    if execution.skipped_count:
        raise ContractError(
            "Writer finalization cannot complete when task-level skips are present"
            f"{accounting_suffix}"
        )


def _first_executable_stage_name(plan: ExecutionPlan) -> str:
    if not plan.pipeline.stages:
        return "executor"
    return plan.pipeline.stages[0].name


def _observe_terminal_item(observer: RunObserver, item: object) -> None:
    if isinstance(item, FailedTask):
        observer.record_failed_task(item)
        observer.advance_progress(
            failure_affected_episodes=len(item.episode_uids),
            stage_name=item.stage_name,
        )
    elif isinstance(item, SkippedTask):
        observer.record_skipped_task(item)
        observer.advance_progress(
            task_skipped_episodes=len(item.episode_uids),
            stage_name=item.stage_name,
        )
    elif _is_writer_task_result(item):
        result = cast(RuntimeTaskResult, item)
        _observe_operator_episode_failures(observer, result)
        observer.advance_progress(
            processed_episodes=_result_episode_count(result),
        )


def _observe_operator_episode_failures(
    observer: RunObserver,
    result: RuntimeTaskResult,
) -> None:
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in result.rows:
        for record in row.records:
            if record.outcome is not GovernanceOutcome.FAILED:
                continue
            key = (record.stage_name, record.message or "operator marked episode failed")
            grouped.setdefault(key, []).append(row.episode_uid)
    for (stage_name, message), episode_uids in grouped.items():
        observer.record_failed_task(
            FailedTask(
                task_id=result.task_id,
                stage_name=stage_name,
                episode_uids=tuple(episode_uids),
                category=FailureCategory.EPISODE_DATA,
                action=FailureAction.SKIP,
                error_type="EpisodeMarkedFailed",
                message=message,
                attempts=1,
            )
        )


def _observe_execution_errors(
    observer: RunObserver,
    execution: ExecutionResult,
) -> None:
    for failure in execution.failures:
        observer.record_failed_task(failure)
    for skipped in execution.skipped:
        observer.record_skipped_task(skipped)


def _observe_execution_result(
    observer: RunObserver,
    execution: ExecutionResult,
    *,
    total_episodes: int,
    outputs: tuple[RuntimeTaskResult, ...],
) -> None:
    observer.record_progress(
        total_episodes=total_episodes,
        processed_episodes=sum(_result_episode_count(result) for result in outputs),
        failure_affected_episodes=sum(len(failure.episode_uids) for failure in execution.failures),
        task_skipped_episodes=sum(len(item.episode_uids) for item in execution.skipped),
        force=True,
    )


def _resume_accounting_suffix(accounting: ResumeAccounting | None) -> str:
    if accounting is None:
        return ""
    return (
        "; checkpoint accounting: "
        f"total={accounting.total_episodes}, "
        f"restored={accounting.restored_episodes}, "
        f"processed={accounting.processed_episodes}, "
        f"failure_affected={accounting.failure_affected_episodes}, "
        f"task_skipped={accounting.task_skipped_episodes}, "
        f"unresolved={accounting.unresolved_episodes}"
    )


def _build_dataset_plans(
    reader: LeRobotReader,
    *,
    replay_selection: EpisodeReplaySelection | None,
) -> tuple[DatasetTaskPlan, ...]:
    plans = reader.build_task_plans()
    if reader.dataset_stages and any(item.tasks for item in plans):
        for stage in reader.dataset_stages:
            initialize_stage(stage)
        prepared: list[DatasetTaskPlan] = []
        for initial in plans:
            task = DatasetTask(
                initial.manifest,
                source_to_episode_fields=reader.source_to_episode_fields(initial.manifest),
            )
            for stage in reader.dataset_stages:
                processed = stage.process(task)
                if not isinstance(processed, DatasetTask):
                    raise ContractError(f"dataset Stage {stage.name!r} must return DatasetTask")
                task = processed
            prepared.append(
                reader.enumerate_dataset(
                    task.manifest,
                    dataset_operator_results=task.operator_results,
                )
            )
        plans = tuple(prepared)
    if replay_selection is None:
        return plans
    return replay_selection.select_dataset_plans(plans)


@dataclass(frozen=True, slots=True)
class _SelectedTaskPlanSource:
    plans: tuple[DatasetTaskPlan, ...]
    source_identity: str

    @property
    def manifests(self) -> tuple[DatasetManifest, ...]:
        return tuple(
            plan.manifest for plan in sorted(self.plans, key=lambda plan: plan.manifest.dataset_id)
        )

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
        plan = next((item for item in self.plans if item.manifest == manifest), None)
        if plan is None:
            raise DataInvariantError("selected Task plan Dataset manifest differs")
        yield from plan.tasks

    def dataset_operator_results(self, manifest: DatasetManifest) -> dict[str, Any]:
        plan = next((item for item in self.plans if item.manifest == manifest), None)
        if plan is None:
            raise DataInvariantError("selected Task plan Dataset manifest differs")
        return plan.dataset_operator_results


def _dataset_plan_tasks(
    dataset_plans: tuple[DatasetTaskPlan, ...],
) -> tuple[EpisodeRefTask, ...]:
    return tuple(task for plan in dataset_plans for task in plan.tasks)


def _stage_index(plan: ExecutionPlan, stage_name: str) -> int:
    indexes = [
        index for index, stage in enumerate(plan.pipeline.stages) if stage.name == stage_name
    ]
    if len(indexes) != 1:
        raise ContractError(f"execution plan must contain exactly one {stage_name!r} Stage")
    return indexes[0]
