"""Ray Data execution of a compiled backend-neutral pipeline."""

from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from contextvars import copy_context
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from typing import Any, cast

try:
    import ray
    from ray.data import DataContext, Dataset
except ImportError as error:  # pragma: no cover - exercised only without the optional extra
    raise ImportError(
        "Ray Data support requires the 'ray' extra: pip install 'roboflywheel-recipe[ray]'"
    ) from error

from recipe.common.core.errors import (
    ConfigurationError,
    ContractError,
    FailurePolicy,
    WorkerExecutionError,
)
from recipe.common.core.execution import ExecutablePlan
from recipe.common.core.fusion import ExecutionGroup, build_linear_groups, slice_execution_groups
from recipe.common.core.operator import Operator
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.stage import PipelineStart, Stage, StageRole
from recipe.common.core.tasks import DatasetTask, EpisodeRefTask, FailedTask, SkippedTask
from recipe.common.observability.metrics import (
    MetricSink,
    PhysicalGroupMetricSnapshot,
    StageMetricAccumulator,
    StageMetricSnapshot,
    emit_stage_metric_batch,
    emit_stage_metric_snapshot,
)
from recipe.common.observability.metrics.catalog import DEFAULT_METRIC_CATALOG
from recipe.executor.flow_control import (
    ActorPoolProfile,
    EffectiveStageFlow,
    RayDataExecutionProfile,
    StageFlowOverride,
    resolve_effective_stage_flow,
)
from recipe.executor.memory import ExecutionMemoryProfile
from recipe.executor.oom import (
    OomEvidence,
    OomExecutionError,
    OomFlowAction,
    OomFlowController,
    extract_oom_evidence,
)
from recipe.executor.ray_client import get_checkpoint_actor_handle, lookup_result_tasks
from recipe.executor.ray_data.adapter import (
    RayDataStageAdapter,
    _split_stage_transport,
    _StageTransport,
    is_actor_stage,
)
from recipe.executor.ray_data.cache_topology import (
    SharedPathQualification,
    alive_ray_node_ids,
    qualify_shared_path_with_ray,
)
from recipe.executor.ray_data.cancellation import CancellableDataIterator, PullStreamCancellation
from recipe.executor.ray_data.cooperative_tail import (
    TailRuntime,
    create_coordinator,
    shutdown_coordinator,
)
from recipe.executor.ray_data.dataset_admission import (
    DATASET_BOUNDARY,
    DatasetBoundary,
    DatasetTaskAdmission,
    DynamicDatasetTaskAdmission,
)
from recipe.executor.ray_data.diagnostics import (
    capture_public_diagnostics,
    configure_arrow_object_fallback,
    find_ray_worker_failure,
    format_structured_event,
    install_scheduler_diagnostics,
)
from recipe.executor.ray_data.dynamic_stream import (
    BackendTaskContext,
    BackendTaskEnvelope,
    DynamicTaskSource,
    DynamicWait,
    SourceAdmissionWindow,
)
from recipe.executor.ray_data.extension_transport import dump_stage_blueprint
from recipe.executor.ray_data.gpu_allocation import GpuAllocationResolver, NvmlGpuAllocationResolver
from recipe.executor.ray_data.oom_generation import (
    close_oom_generation_coordinator,
    create_oom_generation_coordinator,
    discard_oom_generation,
    drain_oom_generation,
)
from recipe.executor.ray_data.result_receiver import ResultReceiver
from recipe.executor.ray_data.run_resources import (
    RunResourceScope,
    close_run_resource_scope,
    create_run_resource_scope,
)
from recipe.executor.ray_data.scoped_progress import ProgressNotifier
from recipe.executor.ray_data.task_source import PullTaskSource
from recipe.executor.stage_cpu import refine_cpu_groups, validate_cpu_node_admission
from recipe.executor.stage_cpu_history import record_group_history

_LOGGER = logging.getLogger(__name__)


def _source_admission_publisher(
    capacity: int, consumer: Callable[[SourceAdmissionWindow], None] | None
) -> Callable[[int, int, int], None]:
    facts: tuple[int, int, int] | None = None
    revision = -1

    def publish(active: int, pending: int, resident: int) -> None:
        nonlocal facts, revision
        current = active, pending, resident
        if current == facts:
            return
        facts = current
        revision += 1
        if consumer is not None:
            consumer(
                SourceAdmissionWindow(
                    revision=revision,
                    task_credits=capacity,
                    byte_credits=0,
                    active_tasks=active,
                    pending_tasks=pending,
                    resident_actors=resident,
                )
            )

    return publish


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Terminal counts plus any rows explicitly retained by the caller."""

    outputs: tuple[object, ...]
    failures: tuple[FailedTask, ...]
    skipped: tuple[SkippedTask, ...]
    output_count: int | None = None
    failure_count: int | None = None
    skipped_count: int | None = None
    stage_metrics: StageMetricSnapshot | None = None

    def __post_init__(self) -> None:
        for field_name, values, count in (
            ("output_count", self.outputs, self.output_count),
            ("failure_count", self.failures, self.failure_count),
            ("skipped_count", self.skipped, self.skipped_count),
        ):
            effective = len(values) if count is None else count
            if (
                not isinstance(effective, int)
                or isinstance(effective, bool)
                or effective < len(values)
            ):
                raise ValueError(f"{field_name} must be an integer no smaller than retained rows")
            object.__setattr__(self, field_name, effective)

    @property
    def succeeded(self) -> bool:
        return self.failure_count == 0


class _TerminalConsumerGuard:
    """Drain Ray Data before re-raising a Driver terminal-consumer failure."""

    def __init__(
        self,
        consumer: Callable[[object], None],
        close_input: Callable[[], None],
    ) -> None:
        self._consumer = consumer
        self._close_input = close_input
        self.error: Exception | None = None

    def __call__(self, item: object) -> None:
        if self.error is not None:
            return
        try:
            self._consumer(item)
        except Exception as error:
            self.error = error
            try:
                self._close_input()
            except Exception:
                _LOGGER.exception("failed to close Ray Task input after terminal consumer failure")

    def raise_if_failed(self) -> None:
        if self.error is not None:
            raise self.error


class RayDataExecutor:
    """Submit every Stage in an ExecutionPlan through Ray Data.

    Cluster startup and shutdown intentionally remain outside this class. A
    ``ClusterClient`` must initialize Ray before ``execute`` is called.
    """

    def __init__(
        self,
        *,
        actor_pool_size: int | None = None,
        gpu_allocation_resolver: GpuAllocationResolver | None = None,
        enable_auto_fusion: bool = True,
        memory_profile: ExecutionMemoryProfile | None = None,
        ray_data_profile: RayDataExecutionProfile | None = None,
        oom_flow_path: str | Path | None = None,
        driver_scratch_root: str | Path | None = None,
        collect_stage_metrics: bool = False,
        metric_sink: MetricSink | None = None,
        stage_metric_consumer: Callable[[StageMetricSnapshot], None] | None = None,
        resource_scope: RunResourceScope | None = None,
    ) -> None:
        if actor_pool_size is not None and (
            not isinstance(actor_pool_size, int)
            or isinstance(actor_pool_size, bool)
            or actor_pool_size <= 0
        ):
            raise ValueError("actor_pool_size must be a positive integer or null")
        if actor_pool_size is not None and ray_data_profile is not None:
            raise ValueError("actor_pool_size and ray_data_profile are mutually exclusive")
        if memory_profile is not None and not isinstance(memory_profile, ExecutionMemoryProfile):
            raise TypeError("memory_profile must be an ExecutionMemoryProfile or null")
        if ray_data_profile is not None and not isinstance(
            ray_data_profile, RayDataExecutionProfile
        ):
            raise TypeError("ray_data_profile must be a RayDataExecutionProfile or null")
        self.memory_profile = memory_profile or ExecutionMemoryProfile()
        self.resource_scope = resource_scope
        self._resource_scope_closed = False
        self.ray_data_profile = ray_data_profile or RayDataExecutionProfile(
            actor_pool=(
                ActorPoolProfile.fixed(actor_pool_size)
                if actor_pool_size is not None
                else ActorPoolProfile()
            )
        )
        self.oom_flow_controller = (
            None if oom_flow_path is None else OomFlowController(oom_flow_path)
        )
        self.driver_scratch_root = (
            None if driver_scratch_root is None else Path(driver_scratch_root)
        )
        # Kept as an observable compatibility attribute; policy resolution no
        # longer reads it after construction.
        self.actor_pool_size = actor_pool_size
        if not isinstance(enable_auto_fusion, bool):
            raise TypeError("enable_auto_fusion must be a boolean")
        self.enable_auto_fusion = enable_auto_fusion
        self.gpu_allocation_resolver = (
            gpu_allocation_resolver
            if gpu_allocation_resolver is not None
            else NvmlGpuAllocationResolver()
        )
        self._last_dataset_task_report: dict[str, object] | None = None
        self.last_cooperative_tail_report: dict[str, Any] | None = None
        self.last_run_resource_report: dict[str, Any] | None = None
        self._tail_coordinator: Any = None
        self._tail_snapshot_request: Any = None
        self._tail_sampled_at = 0.0
        if not isinstance(collect_stage_metrics, bool):
            raise TypeError("collect_stage_metrics must be a boolean")
        self.collect_stage_metrics = collect_stage_metrics or metric_sink is not None
        self.metric_sink = metric_sink
        self.stage_metric_consumer = stage_metric_consumer
        self._group_inherit_names: dict[str, tuple[str, ...]] = {}
        self._resource_probe: Any = None
        self._resource_description: (
            tuple[Pipeline, RunResourceScope, tuple[dict[str, Any], ...]] | None
        ) = None
        self._resource_probe_state: tuple[Pipeline, RunResourceScope, str, int, int] | None = None
        self._stage_resource_report: dict[str, dict[str, object]] = {}
        self._resource_report_run_id: str | None = None

    def describe_resource_groups(
        self, pipeline: Pipeline, scope: RunResourceScope
    ) -> tuple[dict[str, Any], ...]:
        cached = self._resource_description
        if cached is not None and cached[0] is pipeline and cached[1] == scope:
            return cached[2]
        groups = refine_cpu_groups(
            build_linear_groups(pipeline.stages, enabled=self.enable_auto_fusion),
            self.ray_data_profile,
        )
        result = self._describe_group_resources(groups, scope)
        self._resource_description = pipeline, scope, result
        return result

    def _describe_group_resources(
        self, groups: tuple[ExecutionGroup, ...], scope: RunResourceScope
    ) -> tuple[dict[str, Any], ...]:
        flows = self._resolve_group_flows(
            groups,
            run_id=None,
            cluster_resources=ray.cluster_resources(),
            context=DataContext.get_current(),
        )
        declarations = []
        for group, flow in zip(groups, flows, strict=True):
            adapter = RayDataStageAdapter(
                group,
                effective_flow=flow,
                effective_resources=self.ray_data_profile.effective_resources(group.stages[0]),
                gpu_allocation_resolver=self.gpu_allocation_resolver,
            )
            resources = adapter.resource_kwargs()
            resources.setdefault("num_cpus", 1)
            declarations.append(
                {
                    "scope": scope.for_group(group.name).as_dict(),
                    "cap": flow.baseline_parallelism_cap,
                    "resources": resources,
                    "actor_min": flow.actor_min_workers or 0,
                    "actor_max": flow.actor_max_workers or 0,
                    "role": "normal",
                }
            )
        declarations.append(
            {
                "scope": scope.for_group("__result_drain__").as_dict(),
                "cap": 1,
                "resources": {"num_cpus": 1},
                "actor_min": 0,
                "actor_max": 0,
                "role": "drain",
            }
        )
        return tuple(declarations)

    def validate_phase_resources(
        self, pipelines: tuple[tuple[Pipeline, RunResourceScope], ...]
    ) -> None:
        """Validate each serial phase independently, without registering its groups."""

        for pipeline, scope in pipelines:
            declarations = self.describe_resource_groups(pipeline, scope)
            ray.get(scope.broker.validate_groups.remote(declarations))

    def preflight_run_resources(
        self, pipelines: tuple[tuple[Pipeline, RunResourceScope], ...]
    ) -> None:
        for pipeline, scope in pipelines:
            for declaration in self.describe_resource_groups(pipeline, scope):
                if ray.get(scope.broker.register_group.remote(**declaration)) is False:
                    raise ContractError(
                        "Run resource preflight exceeded active generation capacity"
                    )
        for _, scope in pipelines:
            ray.get(scope.broker.preflight.remote())

    def can_start_generation(
        self, pipeline: Pipeline, scope: RunResourceScope, *, run_id: str | None = None
    ) -> bool:
        for declaration in self.describe_resource_groups(pipeline, scope):
            if ray.get(scope.broker.register_group.remote(**declaration)) is False:
                return False
        if self.oom_flow_controller is not None and run_id is not None:
            stamp = self._oom_probe_stamp()
            cached = self._resource_probe_state
            if cached is None or cached[0] is not pipeline or cached[1:] != (scope, run_id, *stamp):
                groups = refine_cpu_groups(
                    build_linear_groups(pipeline.stages, enabled=self.enable_auto_fusion),
                    self.ray_data_profile,
                )
                resources = ray.cluster_resources()
                context = DataContext.get_current()
                flows = self._resolve_group_flows(
                    groups, run_id=run_id, cluster_resources=resources, context=context
                )
                self._apply_run_resource_limits(
                    groups,
                    flows,
                    scope=scope,
                    run_id=run_id,
                    cluster_resources=resources,
                    context=context,
                )
                self._resource_probe_state = pipeline, scope, run_id, *self._oom_probe_stamp()
        return bool(ray.get(scope.broker.can_start_generation.remote(scope.as_dict())))

    def _oom_probe_stamp(self) -> tuple[int, int]:
        assert self.oom_flow_controller is not None
        try:
            stat = self.oom_flow_controller.path.stat()
        except FileNotFoundError:
            return -1, 0
        return stat.st_mtime_ns, stat.st_size

    def _prepare_resource_attempt(self) -> None:
        scope = self.resource_scope
        if scope is None or not self._resource_scope_closed:
            return
        if scope.phase != "stage1":
            raise ContractError("a closed Stage2 resource generation cannot be reused")
        number = 0 if scope.generation == "stage1" else int(scope.generation)
        self.resource_scope = scope.for_generation(str(number + 1))
        self._resource_scope_closed = False
        self._resource_description = None
        self._resource_probe_state = None
        ray.get(scope.broker.set_phase_pressure.remote("stage1", normal_demand=1))

    def _close_resource_attempt(self) -> None:
        scope = self.resource_scope
        if scope is not None and not self._resource_scope_closed:
            ray.get(scope.broker.close_scope.remote(scope.as_dict()))
            self._resource_scope_closed = True

    def _apply_run_resource_limits(
        self,
        groups: tuple[ExecutionGroup, ...],
        flows: tuple[EffectiveStageFlow, ...],
        *,
        scope: RunResourceScope,
        run_id: str | None,
        cluster_resources: Mapping[str, float],
        context: DataContext,
        reloaded: bool = False,
    ) -> tuple[EffectiveStageFlow, ...]:
        result = []
        for group, flow in zip(groups, flows, strict=True):
            adapter = RayDataStageAdapter(
                group,
                effective_flow=flow,
                effective_resources=self.ray_data_profile.effective_resources(group.stages[0]),
                gpu_allocation_resolver=self.gpu_allocation_resolver,
            )
            requests = adapter.resource_kwargs()
            requests.setdefault("num_cpus", 1)
            effective = ray.get(
                scope.broker.update_group_runtime.remote(
                    scope.for_group(group.name).as_dict(),
                    flow.parallelism_cap,
                    flow.actor_min_workers or 0,
                    flow.actor_max_workers or 0,
                    flow.flow_generation,
                    resources=requests,
                )
            )
            if effective is None:
                raise ContractError("Run resource generation closed during flow admission")
            if effective["flow_generation"] > flow.flow_generation:
                if reloaded or self.oom_flow_controller is None or run_id is None:
                    raise ContractError("Run resource OOM epoch is newer than frozen flow state")
                return self._apply_run_resource_limits(
                    groups,
                    self._resolve_group_flows(
                        groups, run_id=run_id, cluster_resources=cluster_resources, context=context
                    ),
                    scope=scope,
                    run_id=run_id,
                    cluster_resources=cluster_resources,
                    context=context,
                    reloaded=True,
                )
            cap = min(flow.parallelism_cap, int(effective["cap"]))
            limits: dict[str, Any] = {"parallelism_cap": cap}
            if flow.actor_stage:
                minimum, maximum = int(effective["actor_min"]), int(effective["actor_max"])
                limits.update(
                    actor_min_workers=minimum,
                    actor_max_workers=maximum,
                    actor_initial_workers=max(
                        minimum, min(flow.actor_initial_workers or minimum, maximum)
                    ),
                )
            limited = replace(flow, **limits)
            self._record_stage_resources(group, limited, run_id=run_id)
            result.append(limited)
        return tuple(result)

    @property
    def stage_resource_report(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(row) for _, row in sorted(self._stage_resource_report.items()))

    @property
    def last_dataset_task_report(self) -> dict[str, object] | None:
        return self._last_dataset_task_report

    def process_dataset_plan_tasks(
        self,
        tasks: Iterable[DatasetTask],
        stages: tuple[Stage[DatasetTask, DatasetTask], ...],
        process: Callable[[DatasetTask], DatasetTask | None],
    ) -> Iterator[DatasetTask | None]:
        """Bound concurrent Driver I/O to planning stages that support shared instances."""
        if not all(stage.dataset_plan_parallel_safe for stage in stages):
            yield from map(process, tasks)
            return

        max_workers = 8
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dataset-plan") as pool:
            submissions = (pool.submit(copy_context().run, process, task) for task in tasks)
            pending = set(islice(submissions, max_workers))
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    yield future.result()
                pending.update(islice(submissions, len(completed)))

    def execute(
        self,
        plan: ExecutablePlan,
        *,
        initial_tasks: Iterable[object] | None = None,
        run_id: str | None = None,
        start_stage_index: int = 0,
        end_stage_index: int | None = None,
        checkpoint_enabled: bool = False,
        terminal_event_consumer: Callable[[object], None] | None = None,
        materialize_terminal: bool = True,
    ) -> ExecutionResult:
        """Execute a compiled plan and collect its small terminal task results."""

        if plan.is_multi_pass:
            raise ContractError(
                "RayDataExecutor.execute() accepts one PipelineSegment; "
                "the flattened multi-pass plan must not be executed directly"
            )
        if (
            not isinstance(start_stage_index, int)
            or isinstance(start_stage_index, bool)
            or not 0 <= start_stage_index <= len(plan.pipeline.stages)
        ):
            raise ValueError("start_stage_index must select a valid Pipeline stage boundary")
        if end_stage_index is None:
            end_stage_index = len(plan.pipeline.stages)
        if (
            not isinstance(end_stage_index, int)
            or isinstance(end_stage_index, bool)
            or not start_stage_index <= end_stage_index <= len(plan.pipeline.stages)
        ):
            raise ValueError(
                "end_stage_index must select a Pipeline boundary at or after start_stage_index"
            )
        return self._execute_stages(
            stages=plan.pipeline.stages[start_stage_index:end_stage_index],
            groups=slice_execution_groups(
                plan.physical_plan.groups,
                start_stage_index=start_stage_index,
                stop_stage_index=end_stage_index,
            ),
            failure_policy=plan.failure_policy,
            initial_tasks=(PipelineStart(),) if initial_tasks is None else initial_tasks,
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            terminal_event_consumer=terminal_event_consumer,
            materialize_terminal=materialize_terminal,
        )

    def cache_node_ids(self) -> tuple[str, ...]:
        """Return the physical nodes that may contain node-local Dataset mirrors."""

        return alive_ray_node_ids()

    def qualify_plan_store_visibility(self, path: str | Path) -> SharedPathQualification:
        """Prove that every live Ray node observes the configured PlanStore path."""

        return qualify_shared_path_with_ray(path)

    def execute_pipeline(
        self,
        pipeline: Pipeline,
        *,
        failure_policy: FailurePolicy,
        initial_tasks: Iterable[object],
        run_id: str | None = None,
        checkpoint_enabled: bool = False,
        terminal_consumer: Callable[[object], None] | None = None,
        terminal_event_consumer: Callable[[object], None] | None = None,
        materialize_terminal: bool = True,
    ) -> ExecutionResult:
        """Execute one concrete segment and optionally consume terminal rows incrementally.

        ``terminal_consumer`` receives successful rows only, preserving the compatibility
        contract. ``terminal_event_consumer`` receives every successful, failed, or skipped
        row in stream order. Consumer side effects are not rolled back if a later row or the
        consumer itself raises, so consumers must be idempotent and resumable. Set
        ``materialize_terminal=False`` only with an event consumer; the returned result then
        retains no rows but still reports exact category counts.
        """

        return self._execute_stages(
            stages=pipeline.stages,
            groups=None,
            failure_policy=failure_policy,
            initial_tasks=initial_tasks,
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            terminal_consumer=terminal_consumer,
            terminal_event_consumer=terminal_event_consumer,
            materialize_terminal=materialize_terminal,
        )

    def execute_admitted_pipeline(
        self,
        pipeline: Pipeline,
        *,
        source: PullTaskSource,
        failure_policy: FailurePolicy,
        run_id: str | None = None,
        checkpoint_enabled: bool = False,
        terminal_event_consumer: Callable[[object], None],
        materialize_terminal: bool = False,
        terminal_transform: Callable[[object], object] | None = None,
        cancellation: PullStreamCancellation | None = None,
        source_batch_consumer: Callable[[tuple[tuple[str, int], ...]], None] | None = None,
        source_admission_consumer: Callable[[SourceAdmissionWindow], None] | None = None,
    ) -> ExecutionResult:
        """Execute a replenishable Task source in one Ray Data pipeline.

        The Driver supplies exactly one payload per consumer request and closes
        the source after plan exhaustion.
        """

        return self._execute_stages(
            stages=pipeline.stages,
            groups=None,
            failure_policy=failure_policy,
            initial_tasks=(),
            input_dataset=source.dataset(),
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            terminal_event_consumer=terminal_event_consumer,
            materialize_terminal=materialize_terminal,
            immediate_terminal=True,
            terminal_transform=terminal_transform,
            cancellation=cancellation,
            source_batch_consumer=source_batch_consumer,
            source_admission_consumer=source_admission_consumer,
            tail_source_handle=source.execution_progress_handle,
        )

    def execute_admitted_plan(
        self,
        plan: ExecutablePlan,
        *,
        source: PullTaskSource,
        start_stage_index: int,
        run_id: str,
        checkpoint_enabled: bool,
        terminal_event_consumer: Callable[[object], None],
        terminal_transform: Callable[[object], object] | None = None,
        cancellation: PullStreamCancellation | None = None,
        source_batch_consumer: Callable[[tuple[tuple[str, int], ...]], None] | None = None,
        source_admission_consumer: Callable[[SourceAdmissionWindow], None] | None = None,
    ) -> ExecutionResult:
        """Execute a frozen Task stream from a compiled resume Stage boundary."""

        if plan.is_multi_pass or not 0 <= start_stage_index < len(plan.pipeline.stages):
            raise ContractError("admitted plan requires a single pass and valid resume Stage")
        return self._execute_stages(
            stages=plan.pipeline.stages[start_stage_index:],
            groups=slice_execution_groups(
                plan.physical_plan.groups,
                start_stage_index=start_stage_index,
                stop_stage_index=len(plan.pipeline.stages),
            ),
            failure_policy=plan.failure_policy,
            initial_tasks=(),
            input_dataset=source.dataset(),
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            terminal_event_consumer=terminal_event_consumer,
            materialize_terminal=False,
            immediate_terminal=True,
            terminal_transform=terminal_transform,
            cancellation=cancellation,
            source_batch_consumer=source_batch_consumer,
            source_admission_consumer=source_admission_consumer,
            tail_source_handle=source.execution_progress_handle,
        )

    def _execute_pull_stream(
        self,
        pipeline: Pipeline | ExecutablePlan,
        *,
        datasets: Iterable[tuple[str, Iterable[object]]],
        failure_policy: FailurePolicy,
        terminal_event_consumer: Callable[[object], None],
        run_id: str | None,
        checkpoint_enabled: bool,
        start_stage_index: int = 0,
        dataset_completion_consumer: Callable[[str], None] | None = None,
        terminal_uids: Callable[[object], tuple[str, ...]] | None = None,
        task_identity: Callable[[object], str] | None = None,
        task_uids: Callable[[object], tuple[str, ...]] | None = None,
        task_coverage: Callable[[object], tuple[int, str]] | None = None,
        terminal_task_identity: Callable[[object], str] | None = None,
        terminal_task_coverage: Callable[[object], tuple[int, str]] | None = None,
        result_receiver: ResultReceiver | None = None,
        terminal_transform: Callable[[object], object] | None = None,
        dynamic_source: DynamicTaskSource | None = None,
        validate_context: Callable[[BackendTaskContext], None] | None = None,
    ) -> ExecutionResult:
        # Legacy consumers acknowledge their callback; shard consumers acknowledge
        # bounded ownership transfer and report durable completion separately.
        wake = Event()
        if not ray.is_initialized():
            raise ContractError("Task source requires an initialized Ray cluster")
        self._prepare_resource_attempt()
        source: PullTaskSource | None = None
        events: Queue[tuple[object, Future[None]]] = Queue(maxsize=1)
        scratch = self.driver_scratch_root
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="task-admission-", dir=scratch)

        def serialize(task: object) -> bytes:
            payload = cast(bytes, ray.cloudpickle.dumps(task))
            self.memory_profile.validate_serialized_task(
                payload, task_id=str(getattr(task, "task_id", "unknown")), run_id=run_id
            )
            return payload

        admission_options: dict[str, Any] = dict(
            index_path=Path(temporary.name) / "admission.sqlite",
            serialize_task=serialize,
            terminal_consumer=terminal_event_consumer,
            dataset_completion_consumer=dataset_completion_consumer,
            terminal_uids=terminal_uids,
            task_identity=task_identity,
            task_uids=task_uids,
            task_coverage=task_coverage,
            terminal_task_identity=terminal_task_identity,
            terminal_task_coverage=terminal_task_coverage,
            dataset_completion_submitter=(
                None if result_receiver is None else result_receiver.complete_dataset
            ),
            task_admitted=None if result_receiver is None else result_receiver.task_admitted,
            dataset_admitted=getattr(result_receiver, "dataset_admitted", None),
            task_payload_admitted=getattr(result_receiver, "task_payload_admitted", None),
        )
        if dynamic_source is None:
            admission = DatasetTaskAdmission(datasets=datasets, **admission_options)
        else:
            if validate_context is None or any(
                callback is None
                for callback in (
                    task_identity,
                    task_uids,
                    terminal_task_identity,
                    terminal_task_coverage,
                )
            ):
                raise ContractError(
                    "dynamic Task execution requires context and complete-Task proofs"
                )
            admission = DynamicDatasetTaskAdmission(
                source=dynamic_source, validate_context=validate_context, **admission_options
            )
        stopped = False
        cancellation = PullStreamCancellation()

        def relay(item: object) -> None:
            cancellation.raise_if_cancelled()
            if result_receiver is not None:
                result_receiver.prepare(item)
            acknowledgement = cancellation.register_acknowledgement()
            try:
                events.put_nowait((item, acknowledgement))
                wake.set()
                acknowledgement.result()
            except BaseException as callback_error:
                cancellation.acknowledge(acknowledgement, callback_error)
                raise

        def execute() -> ExecutionResult:
            assert source is not None
            if isinstance(pipeline, ExecutablePlan):
                if run_id is None:
                    raise ContractError("admitted execution plan requires a run_id")
                return self.execute_admitted_plan(
                    pipeline,
                    source=source,
                    start_stage_index=start_stage_index,
                    run_id=run_id,
                    checkpoint_enabled=checkpoint_enabled,
                    terminal_event_consumer=relay,
                    terminal_transform=terminal_transform,
                    cancellation=cancellation,
                    source_batch_consumer=getattr(
                        result_receiver, "configure_source_batches", None
                    ),
                    source_admission_consumer=getattr(
                        result_receiver, "configure_admission_window", None
                    ),
                )
            return self.execute_admitted_pipeline(
                pipeline,
                source=source,
                failure_policy=failure_policy,
                run_id=run_id,
                checkpoint_enabled=checkpoint_enabled,
                terminal_event_consumer=relay,
                terminal_transform=terminal_transform,
                cancellation=cancellation,
                source_batch_consumer=getattr(result_receiver, "configure_source_batches", None),
                source_admission_consumer=getattr(
                    result_receiver, "configure_admission_window", None
                ),
            )

        pool: ThreadPoolExecutor | None = None
        execution: Future[ExecutionResult] = Future()
        prefetched: bytes | None = None
        error: BaseException | None = None
        handoff: tuple[object, Future[None]] | None = None
        handoff_received = False
        scratch_transferred = False
        dynamic_waiting = False

        def poll_control() -> bool:
            nonlocal prefetched, stopped, scratch_transferred
            if stopped or not isinstance(admission, DynamicDatasetTaskAdmission):
                return False
            control = admission.poll_control()
            if control is DATASET_BOUNDARY:
                return True
            if control is not None:
                return False
            deferred = admission.defer_unsubmitted(
                prefetched,
                deserialize=ray.cloudpickle.loads,
                cleanup=temporary.cleanup,
            )
            if deferred is not None:
                assert dynamic_source is not None
                defer = getattr(dynamic_source, "defer_unsubmitted", None)
                if defer is None:
                    raise ContractError("dynamic source cannot retain its unsubmitted lookahead")
                defer(deferred)
                scratch_transferred = True
            prefetched = None
            stopped = True
            if source is not None:
                source.request_seal()
            return True

        def input_finished() -> None:
            if self.resource_scope is not None and self.resource_scope.phase == "stage1":
                ray.get(
                    self.resource_scope.broker.set_phase_pressure.remote("stage1", normal_demand=0)
                )

        progress_watch: Any = None
        progress_revision = -1
        progress_closed = False
        activity_revision = -1

        def poll_resource_progress() -> None:
            nonlocal progress_watch, progress_revision, activity_revision, progress_closed
            if self.resource_scope is None or dynamic_source is None or progress_closed:
                return
            if progress_watch is not None and ray.wait([progress_watch], timeout=0)[0]:
                update = ray.get(progress_watch)
                progress_watch = None
                progress_revision = update["revision"]
                if update["closed"]:
                    progress_closed = True
                    return
            if progress_watch is None:
                progress_watch = (
                    self.resource_scope.broker.progress.remote(self.resource_scope.as_dict())
                    if progress_revision < 0
                    else self.resource_scope.broker.wait_progress.remote(
                        self.resource_scope.as_dict(), progress_revision
                    )
                )
                progress_watch.future().add_done_callback(lambda _: wake.set())
            if self._resource_probe is None and activity_revision < progress_revision:
                activity_revision = progress_revision
                self._resource_probe = self.resource_scope.broker.graph_activity.remote(
                    self.resource_scope.as_dict()
                )
                self._resource_probe.future().add_done_callback(lambda _: wake.set())

        def probe_finite_tail() -> None:
            if self.resource_scope is None or dynamic_source is None or source is None:
                return
            exhausted = getattr(dynamic_source, "input_exhausted", None)
            request_seal = getattr(dynamic_source, "request_seal", None)
            if self._resource_probe is not None and ray.wait([self._resource_probe], timeout=0)[0]:
                snapshot = ray.get(self._resource_probe)
                self._resource_probe = None
                if (
                    exhausted is not None
                    and request_seal is not None
                    and exhausted()
                    and snapshot.get("complete")
                    and snapshot.get("partial")
                    and snapshot.get("active") == 0
                    and snapshot["progress_revision"] >= progress_revision
                ):
                    request_seal("partial_batch_tail")
                    return
            if exhausted is None or request_seal is None or not exhausted():
                return
            if self._tail_coordinator is not None and source.helper_candidate(
                progress_revision=progress_revision
            ):
                request_seal("helper")

        notifier = None if self.resource_scope is None else ProgressNotifier(self.resource_scope)

        def source_progress() -> None:
            wake.set()
            if notifier is not None:
                notifier.notify()

        try:
            if dynamic_source is not None:
                dynamic_source.set_waker(source_progress)
            if isinstance(pipeline, ExecutablePlan):
                if run_id is None:
                    raise ContractError("admitted execution plan requires a run_id")
                if pipeline.is_multi_pass or not 0 <= start_stage_index < len(
                    pipeline.pipeline.stages
                ):
                    raise ContractError(
                        "admitted plan requires a single pass and valid resume Stage"
                    )
            if not isinstance(checkpoint_enabled, bool):
                raise TypeError("checkpoint_enabled must be a boolean")
            if checkpoint_enabled:
                if run_id is None:
                    raise ContractError("checkpoint execution requires a run_id")
                if get_checkpoint_actor_handle(run_id=run_id) is None:
                    raise ContractError(
                        f"checkpoint execution requires an active actor for run_id={run_id!r}"
                    )
            if self.oom_flow_controller is not None and run_id is None:
                raise ContractError("OOM flow persistence requires a run_id")
            if result_receiver is not None or dynamic_source is not None:
                # Pulling the frozen source also enqueues committed results for
                # the owner. Start Ray Data only when that source needs compute.
                while True:
                    wake.clear()
                    if result_receiver is not None:
                        result_receiver.poll()
                    admission.poll_completions()
                    control_progress = poll_control()
                    if stopped:
                        break
                    if control_progress:
                        continue
                    if result_receiver is not None and not result_receiver.can_admit():
                        result_receiver.wait_for_progress()
                        continue
                    payload = admission.pull()
                    if payload is DATASET_BOUNDARY:
                        continue
                    if isinstance(payload, DynamicWait):
                        dynamic_waiting = True
                        wake.wait(timeout=None if dynamic_source is not None else 0.01)
                        continue
                    if payload is None:
                        stopped = True
                        input_finished()
                    else:
                        assert not isinstance(payload, DatasetBoundary)
                        prefetched = payload
                        dynamic_waiting = False
                    break
            if stopped:
                if self._resource_report_run_id != run_id:
                    self._stage_resource_report.clear()
                    self._resource_report_run_id = run_id
                execution.set_result(
                    self._publish_stage_metric_snapshot(
                        ExecutionResult(
                            outputs=(),
                            failures=(),
                            skipped=(),
                            stage_metrics=(
                                StageMetricSnapshot(stages=())
                                if self.collect_stage_metrics
                                else None
                            ),
                        )
                    )
                )
            else:
                source = PullTaskSource(on_request=wake.set)
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ray-consumer")
                execution = pool.submit(execute)
                execution.add_done_callback(lambda _: wake.set())
            while True:
                wake.clear()
                progressed = False
                if result_receiver is not None:
                    result_receiver.poll()
                progressed = poll_control()
                poll_resource_progress()
                if (
                    dynamic_waiting
                    and not stopped
                    and prefetched is None
                    and (
                        not isinstance(admission, DynamicDatasetTaskAdmission)
                        or admission._pending_payload is None
                        and admission._pending_event is None
                    )
                ):
                    probe_finite_tail()
                    # Consuming a stale in-flight snapshot may expose a newer
                    # revision that still needs a query before we block.
                    poll_resource_progress()
                self._poll_tail_progress()
                if stopped and source is not None and dynamic_source is not None:
                    source.seal_complete()
                pending_completion = admission.poll_completions()
                if execution.done() and handoff is None and events.empty():
                    execution.result()
                    if not pending_completion:
                        break
                if handoff is None:
                    with suppress(Empty):
                        handoff = events.get_nowait()
                if handoff is not None:
                    item, acknowledgement = handoff
                    try:
                        if handoff_received:
                            accepted = True
                        elif result_receiver is None:
                            admission.terminal(item)
                            accepted = True
                        else:
                            accepted = admission.try_terminal(item, result_receiver.try_receive)
                        if accepted:
                            handoff_received = True
                    except BaseException as terminal_error:
                        cancellation.acknowledge(acknowledgement, terminal_error)
                        handoff = None
                        raise
                    if accepted and (result_receiver is None or result_receiver.can_acknowledge()):
                        cancellation.acknowledge(acknowledgement)
                        handoff = None
                        handoff_received = False
                        del item
                        progressed = True
                if (
                    not stopped
                    and (
                        prefetched is not None
                        or result_receiver is None
                        or result_receiver.can_admit()
                    )
                    and source is not None
                    and source.requested()
                ):
                    payload = prefetched if prefetched is not None else admission.pull()
                    prefetched = None
                    if payload is DATASET_BOUNDARY:
                        progressed = True
                    elif isinstance(payload, DynamicWait):
                        progressed = not dynamic_waiting
                        dynamic_waiting = True
                    elif payload is None:
                        stopped = True
                        input_finished()
                        if dynamic_source is None:
                            source.close()
                        else:
                            source.request_seal()
                        progressed = True
                    else:
                        assert not isinstance(payload, DatasetBoundary)
                        source.submit(payload)
                        dynamic_waiting = False
                        if isinstance(admission, DynamicDatasetTaskAdmission):
                            admission.mark_submitted()
                        progressed = True
                if handoff is not None and result_receiver is not None:
                    result_receiver.wait_for_progress()
                elif not progressed:
                    # Input/result readiness wakes immediately. The timeout also
                    # collects receiver and Dataset completion futures, whose
                    # existing interfaces do not expose wake notifications.
                    wake.wait(timeout=None if dynamic_source is not None else 0.01)
            result = execution.result()
            admission.verify_complete()
            self._last_dataset_task_report = {
                "schema_version": "4",
                "status": "completed",
                "dataset_count": admission.registered_dataset_count,
                "completed_dataset_count": admission.completed_dataset_count,
            }
            return result
        except BaseException as caught:
            error = caught
            raise
        finally:
            if dynamic_source is not None:
                dynamic_source.set_waker(None)
            if notifier is not None:
                notifier.close()
            if progress_watch is not None:
                ray.cancel(progress_watch)
            if self._resource_probe is not None:
                ray.cancel(self._resource_probe)
                self._resource_probe = None
            if error is not None:
                try:
                    cancellation.cancel(error)
                except Exception:
                    _LOGGER.exception("Ray stream cancellation failed run_id=%s", run_id)
            if source is not None:
                source.close()
            if handoff is not None:
                cancellation.acknowledge(handoff[1], error or ContractError("Task attempt stopped"))
            # A consumer waiting for the Driver must be released before joining.
            deadline = time.monotonic() + 10
            while pool is not None and not execution.done() and time.monotonic() < deadline:
                try:
                    _, acknowledgement = events.get(timeout=0.01)
                except Empty:
                    continue
                cancellation.acknowledge(
                    acknowledgement, error or ContractError("Task attempt stopped")
                )
            if pool is not None:
                if not execution.done():
                    _LOGGER.error("Ray consumer did not stop after cancellation run_id=%s", run_id)
                pool.shutdown(wait=execution.done(), cancel_futures=True)
            if source is not None:
                source.shutdown()
            admission.close()
            if not scratch_transferred:
                temporary.cleanup()
            if self.resource_scope is not None and source is None:
                self._close_resource_attempt()

    def execute_dynamic_task_stream(
        self,
        pipeline: Pipeline | ExecutablePlan,
        *,
        source: DynamicTaskSource,
        failure_policy: FailurePolicy,
        run_id: str,
        terminal_event_consumer: Callable[[object], None],
        task_identity: Callable[[object], str],
        task_uids: Callable[[object], tuple[str, ...]],
        validate_context: Callable[[BackendTaskContext], None],
        terminal_task_identity: Callable[[object], str],
        terminal_task_coverage: Callable[[object], tuple[int, str]],
        result_receiver: ResultReceiver | None = None,
        terminal_transform: Callable[[object], object] | None = None,
        dataset_completion_consumer: Callable[[str], None] | None = None,
    ) -> ExecutionResult:
        """Execute one safely sealable graph; Dataset completion does not require graph EOF."""
        return self._execute_pull_stream(
            pipeline,
            datasets=(),
            failure_policy=failure_policy,
            terminal_event_consumer=terminal_event_consumer,
            run_id=run_id,
            checkpoint_enabled=False,
            task_identity=task_identity,
            task_uids=task_uids,
            terminal_task_identity=terminal_task_identity,
            terminal_task_coverage=terminal_task_coverage,
            result_receiver=result_receiver,
            terminal_transform=terminal_transform,
            dataset_completion_consumer=dataset_completion_consumer,
            dynamic_source=source,
            validate_context=validate_context,
        )

    def execute_task_stream(
        self,
        pipeline: Pipeline | ExecutablePlan,
        *,
        tasks: Iterable[object],
        failure_policy: FailurePolicy,
        terminal_event_consumer: Callable[[object], None],
        run_id: str | None = None,
        checkpoint_enabled: bool = False,
        start_stage_index: int = 0,
        stream_completion_consumer: Callable[[], None] | None = None,
        task_identity: Callable[[object], str] | None = None,
        task_uids: Callable[[object], tuple[str, ...]] | None = None,
        result_receiver: ResultReceiver | None = None,
        task_coverage: Callable[[object], tuple[int, str]] | None = None,
    ) -> ExecutionResult:
        return self._execute_pull_stream(
            pipeline,
            datasets=(("stream", tasks),),
            failure_policy=failure_policy,
            terminal_event_consumer=terminal_event_consumer,
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            start_stage_index=start_stage_index,
            task_identity=task_identity,
            task_uids=task_uids,
            terminal_uids=task_uids,
            task_coverage=task_coverage,
            terminal_task_identity=task_identity if task_coverage is not None else None,
            terminal_task_coverage=task_coverage,
            result_receiver=result_receiver,
            dataset_completion_consumer=None
            if stream_completion_consumer is None
            else lambda _: stream_completion_consumer(),
        )

    def execute_dataset_task_stream(
        self,
        plan: ExecutablePlan,
        *,
        datasets: Iterable[tuple[str, Iterable[EpisodeRefTask | DatasetBoundary]]],
        start_stage_index: int,
        run_id: str,
        checkpoint_enabled: bool,
        terminal_event_consumer: Callable[[object], None],
        dataset_completion_consumer: Callable[[str], None] | None = None,
        terminal_task_identity: Callable[[object], str] | None = None,
        terminal_task_coverage: Callable[[object], tuple[int, str]] | None = None,
        result_receiver: ResultReceiver | None = None,
        terminal_transform: Callable[[object], object] | None = None,
    ) -> ExecutionResult:
        return self._execute_pull_stream(
            plan,
            datasets=datasets,
            failure_policy=plan.failure_policy,
            terminal_event_consumer=terminal_event_consumer,
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            start_stage_index=start_stage_index,
            dataset_completion_consumer=dataset_completion_consumer,
            terminal_task_identity=terminal_task_identity,
            terminal_task_coverage=terminal_task_coverage,
            result_receiver=result_receiver,
            terminal_transform=terminal_transform,
        )

    def execute_dataset_pipeline(
        self,
        pipeline: Pipeline,
        *,
        datasets: Iterable[tuple[str, Iterable[EpisodeRefTask | DatasetBoundary]]],
        failure_policy: FailurePolicy,
        run_id: str,
        checkpoint_enabled: bool,
        terminal_event_consumer: Callable[[object], None],
        terminal_uids: Callable[[object], tuple[str, ...]] | None = None,
        dataset_completion_consumer: Callable[[str], None] | None = None,
        terminal_task_identity: Callable[[object], str] | None = None,
        terminal_task_coverage: Callable[[object], tuple[int, str]] | None = None,
        result_receiver: ResultReceiver | None = None,
    ) -> ExecutionResult:
        return self._execute_pull_stream(
            pipeline,
            datasets=datasets,
            failure_policy=failure_policy,
            terminal_event_consumer=terminal_event_consumer,
            run_id=run_id,
            checkpoint_enabled=checkpoint_enabled,
            terminal_uids=terminal_uids,
            dataset_completion_consumer=dataset_completion_consumer,
            terminal_task_identity=terminal_task_identity,
            terminal_task_coverage=terminal_task_coverage,
            result_receiver=result_receiver,
        )

    @contextmanager
    def _single_pass_resources(
        self, stages: tuple[Stage[Any, Any], ...], run_id: str | None
    ) -> Iterator[None]:
        if (
            self.resource_scope is not None
            or not self.ray_data_profile.cooperative_tail
            or not any(isinstance(stage, Operator) for stage in stages)
        ):
            yield
            return
        if not ray.is_initialized():
            raise ContractError("RayDataExecutor requires an initialized Ray cluster")
        scope = create_run_resource_scope(run_id or "single-pass")
        self.resource_scope = scope
        self._resource_scope_closed = False
        try:
            yield
        finally:
            try:
                self._close_resource_attempt()
                self.last_run_resource_report = ray.get(scope.broker.snapshot.remote())
                self._write_progress("run-resources.json", self.last_run_resource_report)
            finally:
                close_run_resource_scope(scope)
                self.resource_scope = None
                self._resource_scope_closed = False
                self._resource_description = None
                self._resource_probe_state = None

    def _execute_stages(
        self,
        *,
        stages: tuple[Stage[Any, Any], ...],
        groups: tuple[ExecutionGroup, ...] | None,
        failure_policy: FailurePolicy,
        initial_tasks: Iterable[object],
        run_id: str | None,
        checkpoint_enabled: bool,
        terminal_consumer: Callable[[object], None] | None = None,
        terminal_event_consumer: Callable[[object], None] | None = None,
        materialize_terminal: bool = True,
        input_dataset: Dataset | None = None,
        immediate_terminal: bool = False,
        terminal_transform: Callable[[object], object] | None = None,
        cancellation: PullStreamCancellation | None = None,
        source_batch_consumer: Callable[[tuple[tuple[str, int], ...]], None] | None = None,
        source_admission_consumer: Callable[[SourceAdmissionWindow], None] | None = None,
        tail_source_handle: Any = None,
    ) -> ExecutionResult:
        with self._single_pass_resources(stages, run_id):
            return self._execute_stages_scoped(
                stages=stages,
                groups=groups,
                failure_policy=failure_policy,
                initial_tasks=initial_tasks,
                run_id=run_id,
                checkpoint_enabled=checkpoint_enabled,
                terminal_consumer=terminal_consumer,
                terminal_event_consumer=terminal_event_consumer,
                materialize_terminal=materialize_terminal,
                input_dataset=input_dataset,
                immediate_terminal=immediate_terminal,
                terminal_transform=terminal_transform,
                cancellation=cancellation,
                source_batch_consumer=source_batch_consumer,
                source_admission_consumer=source_admission_consumer,
                tail_source_handle=tail_source_handle,
            )

    def _execute_stages_scoped(
        self,
        *,
        stages: tuple[Stage[Any, Any], ...],
        groups: tuple[ExecutionGroup, ...] | None,
        failure_policy: FailurePolicy,
        initial_tasks: Iterable[object],
        run_id: str | None,
        checkpoint_enabled: bool,
        terminal_consumer: Callable[[object], None] | None = None,
        terminal_event_consumer: Callable[[object], None] | None = None,
        materialize_terminal: bool = True,
        input_dataset: Dataset | None = None,
        immediate_terminal: bool = False,
        terminal_transform: Callable[[object], object] | None = None,
        cancellation: PullStreamCancellation | None = None,
        source_batch_consumer: Callable[[tuple[tuple[str, int], ...]], None] | None = None,
        source_admission_consumer: Callable[[SourceAdmissionWindow], None] | None = None,
        tail_source_handle: Any = None,
    ) -> ExecutionResult:
        """Apply a Stage sequence with finite physical flow and OOM generations."""

        if not ray.is_initialized():
            raise ContractError("RayDataExecutor requires an initialized Ray cluster")
        self._prepare_resource_attempt()
        if self._resource_report_run_id != run_id:
            self._stage_resource_report.clear()
            self._resource_report_run_id = run_id
        if not isinstance(checkpoint_enabled, bool):
            raise TypeError("checkpoint_enabled must be a boolean")
        if checkpoint_enabled:
            if run_id is None:
                raise ContractError("checkpoint execution requires a run_id")
            if get_checkpoint_actor_handle(run_id=run_id) is None:
                raise ContractError(
                    f"checkpoint execution requires an active actor for run_id={run_id!r}"
                )
        if self.oom_flow_controller is not None and run_id is None:
            raise ContractError("OOM flow persistence requires a run_id")
        if not isinstance(materialize_terminal, bool):
            raise TypeError("materialize_terminal must be a boolean")
        if not materialize_terminal and terminal_event_consumer is None:
            raise ContractError(
                "non-materialized terminal execution requires terminal_event_consumer"
            )
        tasks = tuple(initial_tasks) if input_dataset is None else ()
        if input_dataset is None and not tasks:
            return self._publish_stage_metric_snapshot(
                ExecutionResult(
                    outputs=(),
                    failures=(),
                    skipped=(),
                    stage_metrics=(
                        StageMetricSnapshot(stages=()) if self.collect_stage_metrics else None
                    ),
                )
            )
        context = input_dataset.context if input_dataset is not None else DataContext.get_current()
        configure_arrow_object_fallback(context=context)
        install_scheduler_diagnostics(self.ray_data_profile.diagnostics_mode)
        effective_groups = (
            build_linear_groups(stages, enabled=self.enable_auto_fusion)
            if groups is None
            else groups
        )
        grouped_stages = tuple(child for group in effective_groups for child in group.stages)
        if grouped_stages != stages:
            raise ContractError(
                "physical execution groups must cover the selected logical Stages in order"
            )
        self.ray_data_profile.validate_stage_overrides(stages)
        effective_groups = refine_cpu_groups(effective_groups, self.ray_data_profile)
        if self.resource_scope is not None:
            for declaration in self._describe_group_resources(
                effective_groups, self.resource_scope
            ):
                if (
                    ray.get(self.resource_scope.broker.register_group.remote(**declaration))
                    is False
                ):
                    raise ContractError("Run graph admission is waiting for generation capacity")
            ray.get(self.resource_scope.broker.preflight.remote())
        self._group_inherit_names = {}
        if self.oom_flow_controller is not None and run_id is not None:
            self._group_inherit_names = record_group_history(
                self.oom_flow_controller.path.with_name("stage-resource-groups.json"),
                run_id=run_id,
                groups=effective_groups,
            )
        stage_names = tuple(stage.name for stage in stages)
        cluster_resources = {
            str(name): float(value) for name, value in cast(Any, ray.cluster_resources)().items()
        }
        backend_attempt = 0
        oom_generation_coordinator = (
            create_oom_generation_coordinator()
            if self.oom_flow_controller is not None and run_id is not None
            else None
        )
        tail_coordinator = None
        try:
            metric_collection_issues: set[str] = set()
            while True:
                if tail_coordinator is not None:
                    ray.get(tail_coordinator.close.remote())
                    shutdown_coordinator(tail_coordinator)
                    tail_coordinator = None
                if self.ray_data_profile.cooperative_tail and any(
                    isinstance(stage, Operator) for stage in stages
                ):
                    tail_coordinator = create_coordinator(
                        expected_tasks=len(tasks) if input_dataset is None else None,
                        source=tail_source_handle,
                        resource_scope=self.resource_scope,
                    )
                    self._tail_coordinator = tail_coordinator
                flows = self._resolve_group_flows(
                    effective_groups,
                    run_id=run_id,
                    cluster_resources=cluster_resources,
                    context=context,
                )
                if self.resource_scope is not None:
                    flows = self._apply_run_resource_limits(
                        effective_groups,
                        flows,
                        scope=self.resource_scope,
                        run_id=run_id,
                        cluster_resources=cluster_resources,
                        context=context,
                    )
                if source_batch_consumer is not None:
                    source_batch_consumer(
                        tuple((flow.stage_name, flow.batch_size) for flow in flows)
                    )
                admission_capacity = max(flow.parallelism_cap * flow.batch_size for flow in flows)
                publish_admission = _source_admission_publisher(
                    admission_capacity, source_admission_consumer
                )
                publish_admission(0, 0, 0)
                dataset = self._tasks_to_dataset(tasks) if input_dataset is None else input_dataset
                dataset.context.execution_no_progress_timeout_s = 86400
                # Ray uses one threshold per Dataset. Each serial actor UDF has one
                # execution slot, so its in-flight limit bounds reachable utilization.
                reachable = min(
                    (
                        flow.max_tasks_in_flight_per_actor
                        for flow in flows
                        if flow.max_tasks_in_flight_per_actor is not None
                        and flow.actor_min_workers != flow.actor_max_workers
                    ),
                    default=None,
                )
                if reachable is not None:
                    scaling = dataset.context.autoscaling_config
                    if scaling.actor_pool_util_upscaling_threshold > reachable:
                        dataset.context.autoscaling_config = replace(
                            scaling, actor_pool_util_upscaling_threshold=float(reachable)
                        )
                metric_accumulator = (
                    StageMetricAccumulator() if self.collect_stage_metrics else None
                )
                if metric_accumulator is not None:
                    for issue in metric_collection_issues:
                        metric_accumulator.record_transport_issue(issue)
                if hasattr(terminal_transform, "max_input_batch_rows"):
                    cast(Any, terminal_transform).max_input_batch_rows = max(
                        flow.batch_size for flow in flows
                    )
                for group, flow in zip(effective_groups, flows, strict=True):
                    stage = group
                    capture_public_diagnostics(run_id=run_id, flow=flow, context=dataset.context)
                    adapter = RayDataStageAdapter(
                        stage,
                        terminal_transform=terminal_transform
                        if group is effective_groups[-1]
                        else None,
                        failure_policy=failure_policy,
                        run_id=run_id,
                        effective_flow=flow,
                        gpu_allocation_resolver=self.gpu_allocation_resolver,
                        oom_generation_coordinator=oom_generation_coordinator,
                        metrics_enabled=self.collect_stage_metrics,
                        physical_group_name=group.name,
                        segment_name=f"segment-{group.segment_index}",
                        effective_resources=self.ray_data_profile.effective_resources(
                            group.stages[0]
                        ),
                        resource_scope=None
                        if self.resource_scope is None
                        else self.resource_scope.for_group(group.name),
                        admission_task_capacity=flow.parallelism_cap * flow.batch_size,
                        admission_activity_consumer=publish_admission,
                    )
                    if tail_coordinator is not None and any(
                        isinstance(child, Operator) for child in group.stages
                    ):
                        adapter.cooperative_runtime = TailRuntime(
                            coordinator=tail_coordinator,
                            group=f"{group.name}/{flow.flow_generation}",
                            cap=flow.parallelism_cap,
                            resources=adapter.resource_kwargs(),
                            resource_scope=None
                            if self.resource_scope is None
                            else self.resource_scope.for_group(group.name),
                            blueprints={
                                child.name: dump_stage_blueprint(child)
                                for child in group.stages
                                if isinstance(child, Operator)
                            },
                        )
                    dataset = adapter.apply(dataset)
                    if metric_accumulator is not None:
                        metric_accumulator.record_physical_group(
                            PhysicalGroupMetricSnapshot(
                                name=group.name,
                                batch_size=flow.batch_size,
                                parallelism=flow.parallelism_cap,
                                flow_generations=(flow.flow_generation,),
                            )
                        )
                try:
                    result = self._collect(
                        dataset,
                        run_id=run_id,
                        stage_names=stage_names,
                        max_attempts=failure_policy.max_attempts,
                        terminal_consumer=terminal_consumer,
                        terminal_event_consumer=terminal_event_consumer,
                        materialize_terminal=materialize_terminal,
                        metric_accumulator=metric_accumulator,
                        metric_sink=self.metric_sink,
                        immediate_terminal=immediate_terminal,
                        cancellation=cancellation,
                    )
                except Exception as error:
                    evidence = extract_oom_evidence(error)
                    if evidence is None:
                        if input_dataset is not None:
                            raise
                        backend_attempt += 1
                        if not isinstance(error, WorkerExecutionError) or (
                            backend_attempt >= failure_policy.max_attempts
                        ):
                            raise
                        if not _execution_groups_are_replay_safe(effective_groups):
                            raise
                        metric_collection_issues.add("worker_attempt_metrics_lost")
                        if checkpoint_enabled:
                            assert run_id is not None
                            tasks = _filter_checkpoint_committed_tasks(tasks, run_id=run_id)
                            if not tasks:
                                return self._publish_stage_metric_snapshot(
                                    ExecutionResult(outputs=(), failures=(), skipped=())
                                )
                        continue
                    if self.oom_flow_controller is None or run_id is None:
                        raise
                    metric_collection_issues.add("oom_generation_metrics_lost")
                    group_index = self._oom_group_index(effective_groups, evidence.stage_name)
                    group = effective_groups[group_index]
                    flow = flows[group_index]
                    properties = group.properties
                    idempotent = bool(getattr(properties, "idempotent", False))
                    aggregated = drain_oom_generation(
                        oom_generation_coordinator,
                        run_id=run_id,
                        stage_name=flow.stage_name,
                        flow_generation=flow.flow_generation,
                        fallback=OomEvidence(
                            flow.stage_name,
                            evidence.episode_uids,
                            evidence.worker_id,
                            evidence.message,
                        ),
                    )
                    evidences = aggregated.evidences
                    episode_uids = tuple(
                        dict.fromkeys(uid for item in evidences for uid in item.episode_uids)
                    )
                    worker_ids = tuple(dict.fromkeys(item.worker_id for item in evidences))
                    if aggregated.timed_out:
                        _LOGGER.warning(
                            format_structured_event(
                                "oom_generation_drain_timed_out",
                                run_id=run_id,
                                stage_name=flow.stage_name,
                                flow_generation=flow.flow_generation,
                                evidence_count=len(evidences),
                            )
                        )
                    _LOGGER.warning(
                        format_structured_event(
                            "oom_pressure_opened",
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=flow.flow_generation,
                            episode_uids=list(episode_uids),
                            worker_id=worker_ids[0],
                            worker_ids=list(worker_ids),
                        )
                    )
                    _LOGGER.warning(
                        format_structured_event(
                            "stage_admission_changed",
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=flow.flow_generation,
                            admission="closed",
                            reason="oom",
                        )
                    )
                    decision = self.oom_flow_controller.record_ooms(
                        run_id=run_id,
                        stage_name=flow.stage_name,
                        flow_generation=flow.flow_generation,
                        baseline_parallelism=flow.baseline_parallelism_cap,
                        baseline_batch_size=group.batch_size,
                        evidences=evidences,
                        execution_condition_digest=flow.execution_condition_digest,
                        idempotent=idempotent,
                    )
                    _LOGGER.warning(
                        format_structured_event(
                            "flow_generation_closed",
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=decision.previous_generation,
                            next_flow_generation=decision.state.generation,
                            action=decision.action.value,
                            affected_episode_uids=list(decision.state.affected_episode_uids),
                        )
                    )
                    event = (
                        "stage_breaker_opened"
                        if decision.action is OomFlowAction.BREAKER_OPENED
                        else "flow_policy_degraded"
                    )
                    _LOGGER.warning(
                        format_structured_event(
                            event,
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=decision.state.generation,
                            action=decision.action.value,
                            parallelism_cap=decision.state.parallelism_cap,
                            batch_size=decision.state.batch_size,
                            episode_uids=list(episode_uids),
                            worker_id=worker_ids[0],
                            worker_ids=list(worker_ids),
                            breaker_reason=decision.state.breaker_reason,
                        )
                    )
                    if decision.action is OomFlowAction.BREAKER_OPENED:
                        raise self.oom_flow_controller.breaker_error(decision.state) from error
                    try:
                        discard_oom_generation(
                            oom_generation_coordinator,
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=flow.flow_generation,
                        )
                    except Exception:
                        _LOGGER.warning(
                            "failed to discard OOM generation evidence for run_id=%s "
                            "stage=%s generation=%s",
                            run_id,
                            flow.stage_name,
                            flow.flow_generation,
                            exc_info=True,
                        )
                    _LOGGER.info(
                        format_structured_event(
                            "stage_admission_changed",
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=decision.state.generation,
                            admission="open",
                            reason="safer_generation_ready",
                        )
                    )
                    if input_dataset is not None:
                        # The caller must rebuild its bounded source from the frozen
                        # Task stream, filtering valid checkpoint credentials first.
                        raise
                    if checkpoint_enabled:
                        tasks = _filter_checkpoint_committed_tasks(tasks, run_id=run_id)
                        if not tasks:
                            return self._publish_stage_metric_snapshot(
                                ExecutionResult(outputs=(), failures=(), skipped=())
                            )
                    continue
                if self.oom_flow_controller is not None and run_id is not None:
                    for flow in flows:
                        self.oom_flow_controller.record_success(
                            run_id=run_id,
                            stage_name=flow.stage_name,
                            flow_generation=flow.flow_generation,
                        )
                if (
                    self.metric_sink is not None
                    and result.stage_metrics is not None
                    and run_id is not None
                ):
                    try:
                        emit_stage_metric_snapshot(
                            result.stage_metrics,
                            self.metric_sink,
                            run_id=run_id,
                            monotonic_ns=time.monotonic_ns(),
                        )
                    except Exception:
                        _LOGGER.warning(
                            "Stage metric sink failed run_id=%s",
                            run_id,
                            extra={
                                "event": "observability.stage_metrics.degraded",
                                "component": "ray_data_executor",
                                "operation": "snapshot_export",
                            },
                            exc_info=True,
                        )
                return self._publish_stage_metric_snapshot(result)
        finally:
            if tail_coordinator is not None:
                try:
                    ray.get(tail_coordinator.close.remote())
                finally:
                    self.last_cooperative_tail_report = shutdown_coordinator(tail_coordinator)
                    self._write_tail_progress(self.last_cooperative_tail_report)
                    self._tail_coordinator = None
                    self._tail_snapshot_request = None
            close_oom_generation_coordinator(oom_generation_coordinator)
            if self.resource_scope is not None:
                self._close_resource_attempt()

    def _poll_tail_progress(self) -> None:
        owner = self._tail_coordinator
        if owner is None:
            return
        try:
            if self._tail_snapshot_request is not None:
                ready, _ = ray.wait([self._tail_snapshot_request], timeout=0)
                if ready:
                    snapshot = ray.get(self._tail_snapshot_request)
                    self._tail_snapshot_request = None
                    self._write_tail_progress(snapshot)
            if (
                self._tail_snapshot_request is None
                and time.monotonic() - self._tail_sampled_at >= 5
            ):
                self._tail_sampled_at = time.monotonic()
                self._tail_snapshot_request = owner.snapshot.remote()
        except Exception:
            self._tail_snapshot_request = None
            _LOGGER.warning("Cooperative progress sampling failed", exc_info=True)

    def _write_tail_progress(self, snapshot: Mapping[str, Any]) -> None:
        self._write_progress("cooperative-tail.json", snapshot)

    def _write_progress(self, filename: str, snapshot: Mapping[str, Any]) -> None:
        if self.driver_scratch_root is None:
            return
        try:
            self.driver_scratch_root.mkdir(parents=True, exist_ok=True)
            target = self.driver_scratch_root / filename
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(snapshot, indent=2) + "\n")
            temporary.replace(target)
        except OSError:
            _LOGGER.warning("Cooperative progress file could not be written", exc_info=True)

    def _publish_stage_metric_snapshot(self, result: ExecutionResult) -> ExecutionResult:
        consumer = self.stage_metric_consumer
        if consumer is None or result.stage_metrics is None:
            return result
        try:
            consumer(result.stage_metrics)
        except Exception:
            _LOGGER.warning(
                "Stage metric result consumer failed",
                extra={
                    "event": "observability.stage_metrics.degraded",
                    "component": "ray_data_executor",
                    "operation": "snapshot_consumer",
                },
                exc_info=True,
            )
        return result

    def _resolve_group_flows(
        self,
        groups: tuple[ExecutionGroup, ...],
        *,
        run_id: str | None,
        cluster_resources: Mapping[str, float],
        context: DataContext,
    ) -> tuple[EffectiveStageFlow, ...]:
        flows: list[EffectiveStageFlow] = []
        for group in groups:
            stage = group.stages[0]
            self._validate_fused_group_overrides(group)
            physical_stage = group
            effective_resources = self.ray_data_profile.effective_resources(stage)
            actor_stage = is_actor_stage(physical_stage, effective_resources)
            request_adapter = RayDataStageAdapter(
                physical_stage,
                actor_pool_size=1,
                gpu_allocation_resolver=self.gpu_allocation_resolver,
                effective_resources=effective_resources,
            )
            stage_address = self.ray_data_profile.configuration_stage_name(stage)
            override = self.ray_data_profile.stage_overrides.get(stage_address)
            if override is not None and override.task_batch_size is not None:
                request_adapter.effective_flow = replace(
                    request_adapter.effective_flow, batch_size=override.task_batch_size
                )
            requests = request_adapter.resource_kwargs()
            cpu_override = any(
                self.ray_data_profile.stage_overrides.get(
                    self.ray_data_profile.configuration_stage_name(child), StageFlowOverride()
                ).cpus
                is not None
                for child in group.stages
            )
            members = tuple(child.name for child in group.stages) if cpu_override else ()
            candidate_nodes = ray.nodes() if cpu_override else ()
            if cpu_override:
                # Persisted OOM state can reduce batch-dependent memory below.
                validate_cpu_node_admission(
                    stage_name=self.ray_data_profile.configuration_stage_name(stage),
                    requests={key: value for key, value in requests.items() if key != "memory"},
                    nodes=candidate_nodes,
                )
            baseline = resolve_effective_stage_flow(
                physical_stage,
                profile=self.ray_data_profile,
                actor_stage=actor_stage,
                cluster_resources=cluster_resources,
                resource_requests=requests,
                ray_version=ray.__version__,
                op_resource_reservation_ratio=getattr(
                    context, "op_resource_reservation_ratio", None
                ),
                downstream_capacity_backpressure_ratio=getattr(
                    context, "downstream_capacity_backpressure_ratio", None
                ),
                object_store_budget_gate=getattr(context, "op_resource_reservation_enabled", None),
                object_store_capacity_bytes=(
                    None
                    if "object_store_memory" not in cluster_resources
                    else int(cluster_resources["object_store_memory"])
                ),
                spill_directory=(
                    None
                    if self.memory_profile is None
                    or self.memory_profile.ray_spill_directory is None
                    else str(self.memory_profile.ray_spill_directory)
                ),
                configuration_stage_name=stage_address,
                execution_stage_names=members,
            )
            state = None
            if self.oom_flow_controller is not None and run_id is not None:
                state = self.oom_flow_controller.resolve_stage(
                    run_id=run_id,
                    stage_name=physical_stage.name,
                    baseline_parallelism=baseline.parallelism_cap,
                    baseline_batch_size=baseline.batch_size,
                    inherit_stage_names=self._group_inherit_names.get(group.name, ()),
                )
                if state.breaker_open:
                    raise self.oom_flow_controller.breaker_error(state)
                request_adapter.effective_flow = replace(
                    baseline, batch_size=min(baseline.batch_size, state.batch_size)
                )
                requests = request_adapter.resource_kwargs()
            if cpu_override:
                validate_cpu_node_admission(
                    stage_name=self.ray_data_profile.configuration_stage_name(stage),
                    requests=requests,
                    nodes=candidate_nodes,
                )
            flow = resolve_effective_stage_flow(
                physical_stage,
                profile=self.ray_data_profile,
                actor_stage=actor_stage,
                cluster_resources=cluster_resources,
                resource_requests=requests,
                flow_generation=0 if state is None else state.generation,
                flow_parallelism_cap=None if state is None else state.parallelism_cap,
                flow_batch_size=None if state is None else state.batch_size,
                recovering=False if state is None else state.recovering,
                ray_version=ray.__version__,
                op_resource_reservation_ratio=getattr(
                    context, "op_resource_reservation_ratio", None
                ),
                downstream_capacity_backpressure_ratio=getattr(
                    context, "downstream_capacity_backpressure_ratio", None
                ),
                object_store_budget_gate=getattr(context, "op_resource_reservation_enabled", None),
                object_store_capacity_bytes=(
                    None
                    if "object_store_memory" not in cluster_resources
                    else int(cluster_resources["object_store_memory"])
                ),
                spill_directory=(
                    None
                    if self.memory_profile is None
                    or self.memory_profile.ray_spill_directory is None
                    else str(self.memory_profile.ray_spill_directory)
                ),
                configuration_stage_name=stage_address,
                execution_stage_names=members,
            )
            self._record_stage_resources(group, flow, run_id=run_id)
            flows.append(flow)
        return tuple(flows)

    def _validate_fused_group_overrides(self, group: ExecutionGroup) -> None:
        if len(group.stages) <= 1:
            return
        default = StageFlowOverride()
        effective = tuple(
            (
                stage.name,
                replace(
                    self.ray_data_profile.stage_overrides.get(
                        self.ray_data_profile.configuration_stage_name(stage), default
                    ),
                    cpus=None,
                ),
            )
            for stage in group.stages
        )
        reference = effective[0][1]
        mismatched = tuple(name for name, override in effective[1:] if override != reference)
        if mismatched:
            names = ", ".join(name for name, _ in effective)
            raise ConfigurationError(
                "fused Stages must resolve identical execution.ray_data.stage_overrides "
                f"because one physical Ray operator is created; group={group.name!r}, "
                f"stages=[{names}]"
            )

    def _record_stage_resources(
        self, group: ExecutionGroup, flow: EffectiveStageFlow, *, run_id: str | None
    ) -> None:
        for stage in group.stages:
            address = self.ray_data_profile.configuration_stage_name(stage)
            override = self.ray_data_profile.stage_overrides.get(address)
            cpus = self.ray_data_profile.effective_resources(stage).cpus
            row: dict[str, object] = {
                "stage_address": address,
                "stage_name": stage.name,
                "default_cpus": stage.resources.cpus,
                "override_cpus": None if override is None else override.cpus,
                "effective_cpus": cpus,
                "default_gpus": stage.resources.gpus,
                "override_gpus": None if override is None else override.gpus,
                "effective_gpus": self.ray_data_profile.effective_resources(stage).gpus,
                "ray_num_gpus": dict(flow.resource_requests).get("num_gpus"),
                "source": "deployment"
                if override is not None and override.cpus is not None
                else "stage",
                "ray_num_cpus": dict(flow.resource_requests).get("num_cpus"),
                "actor_stage": flow.actor_stage,
                "worker_cap": flow.parallelism_cap,
                "physical_group": group.name,
                "ancestor_group": group.ancestor_name or group.name,
                "group_members": [child.name for child in group.stages],
                "split_reason": "cpu_override_boundary" if group.ancestor_name else None,
                "execution_condition_digest": flow.execution_condition_digest,
                "selector_bindings": {
                    selector: target
                    for selector, target in self.ray_data_profile.stage_selector_bindings.items()
                    if target == address
                },
            }
            self._stage_resource_report[address] = row
            _LOGGER.info(format_structured_event("stage_resources_resolved", run_id=run_id, **row))
            if self.metric_sink is not None and run_id is not None:
                try:
                    self.metric_sink.record(
                        DEFAULT_METRIC_CATALOG.create_observation(
                            "stage.resource.requested",
                            cpus,
                            monotonic_ns=time.monotonic_ns(),
                            labels={
                                "run_id": run_id,
                                "stage": address,
                                "resource": "cpu",
                                "quality": "declared",
                            },
                        )
                    )
                except Exception as error:
                    _LOGGER.warning(
                        format_structured_event(
                            "observability.resource_request.degraded",
                            run_id=run_id,
                            stage_name=stage.name,
                            error_type=type(error).__name__,
                        )
                    )

    @staticmethod
    def _oom_group_index(groups: tuple[ExecutionGroup, ...], stage_name: str | None) -> int:
        if stage_name is not None:
            for index, group in enumerate(groups):
                if group.name == stage_name or any(
                    stage.name == stage_name for stage in group.stages
                ):
                    return index
        return len(groups) - 1

    @staticmethod
    def _tasks_to_dataset(tasks: tuple[object, ...]) -> Dataset:
        rows = [{"item": task} for task in tasks]
        return ray.data.from_items(rows, override_num_blocks=len(rows))

    @staticmethod
    def _collect(
        dataset: Dataset,
        *,
        run_id: str | None,
        stage_names: tuple[str, ...],
        max_attempts: int,
        terminal_consumer: Callable[[object], None] | None = None,
        terminal_event_consumer: Callable[[object], None] | None = None,
        materialize_terminal: bool = True,
        metric_accumulator: StageMetricAccumulator | None = None,
        metric_sink: MetricSink | None = None,
        immediate_terminal: bool = False,
        cancellation: PullStreamCancellation | None = None,
    ) -> ExecutionResult:
        if not materialize_terminal and terminal_event_consumer is None:
            raise ContractError(
                "non-materialized terminal collection requires terminal_event_consumer"
            )
        outputs: list[object] = []
        failures: list[FailedTask] = []
        skipped: list[SkippedTask] = []
        output_count = 0
        failure_count = 0
        skipped_count = 0
        rows: Iterable[Mapping[str, object]] | None = None
        try:
            rows = (
                _iter_immediate_terminal_rows(dataset, cancellation=cancellation)
                if immediate_terminal
                else dataset.iter_rows()
            )
            for row in rows:
                if not isinstance(row, Mapping) or "item" not in row:
                    raise ContractError(
                        "Ray Data Stage chain emitted a row without an 'item' field"
                    )
                item: Any = row["item"]
                business: list[object] = []
                if type(item) is _StageTransport:
                    if metric_accumulator is None:
                        raise ContractError(
                            "Ray Data emitted Stage transport while metric collection is disabled"
                        )
                    business, batches, issues = _split_stage_transport([item], enabled=True)
                    for issue in issues:
                        metric_accumulator.record_transport_issue(issue)
                    for batch in batches:
                        accepted = metric_accumulator.record(batch)
                        if accepted and metric_sink is not None:
                            try:
                                emit_stage_metric_batch(
                                    batch,
                                    metric_sink,
                                    monotonic_ns=time.monotonic_ns(),
                                )
                            except Exception:
                                _LOGGER.warning(
                                    "Stage metric batch sink failed run_id=%s stage=%s",
                                    run_id,
                                    batch.logical_stage_name,
                                    extra={
                                        "event": "observability.stage_metrics.degraded",
                                        "component": "ray_data_executor",
                                        "logical_stage_name": batch.logical_stage_name,
                                        "physical_group_name": batch.physical_group_name,
                                        "operation": "batch_export",
                                    },
                                    exc_info=True,
                                )
                    if not business:
                        continue
                    item = business[0]
                if terminal_event_consumer is not None:
                    terminal_event_consumer(item)
                business_item = item.item if isinstance(item, BackendTaskEnvelope) else item
                if isinstance(business_item, FailedTask):
                    failure_count += 1
                    if materialize_terminal:
                        failures.append(business_item)
                elif isinstance(business_item, SkippedTask):
                    skipped_count += 1
                    if materialize_terminal:
                        skipped.append(business_item)
                else:
                    output_count += 1
                    if terminal_consumer is not None:
                        terminal_consumer(item)
                    elif materialize_terminal:
                        outputs.append(item)
                if not materialize_terminal:
                    business.clear()
                    del item, row, business_item
        except Exception as error:
            evidence = extract_oom_evidence(error)
            if evidence is not None:
                if evidence.stage_name is None and not stage_names:
                    raise ContractError(
                        "OOM evidence has no Stage identity for an empty execution chain"
                    ) from error
                raise OomExecutionError(
                    evidence.message,
                    stage_name=evidence.stage_name or stage_names[-1],
                    episode_uids=evidence.episode_uids,
                    worker_id=evidence.worker_id,
                ) from error
            worker_failure = find_ray_worker_failure(error)
            if worker_failure is None:
                raise
            raise WorkerExecutionError(
                str(worker_failure),
                backend_error_type=type(worker_failure).__name__,
                run_id=run_id,
                stage_names=stage_names,
                max_attempts=max_attempts,
            ) from error
        finally:
            if rows is not None:
                close = getattr(rows, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        _LOGGER.warning(
                            "Ray terminal iterator cleanup failed run_id=%s",
                            run_id,
                            exc_info=True,
                        )
        return ExecutionResult(
            tuple(outputs),
            tuple(failures),
            tuple(skipped),
            output_count=output_count,
            failure_count=failure_count,
            skipped_count=skipped_count,
            stage_metrics=(
                None
                if metric_accumulator is None
                else metric_accumulator.snapshot(expected_stage_names=stage_names)
            ),
        )


def _execution_groups_are_replay_safe(groups: tuple[ExecutionGroup, ...]) -> bool:
    """Return whether a driver-level rebuild can safely replay every physical Stage."""

    for group in groups:
        for stage in group.stages:
            properties = getattr(stage, "properties", None)
            if properties is not None:
                if not bool(getattr(properties, "idempotent", False)):
                    return False
            elif stage.role is StageRole.SINK or not bool(getattr(stage, "is_resumable", False)):
                return False
    return True


def _iter_immediate_terminal_rows(
    dataset: Dataset, *, cancellation: PullStreamCancellation | None = None
) -> Iterable[Mapping[str, object]]:
    """Yield one terminal row without Ray's default iterator batch buffering."""

    iterator = dataset if cancellation is None else CancellableDataIterator(dataset, cancellation)
    batches = iter(iterator.iter_batches(batch_size=1, batch_format="numpy", prefetch_batches=0))
    try:
        for batch in batches:
            if "item" not in batch or len(batch["item"]) != 1:
                raise ContractError("Ray Data Stage chain emitted an invalid terminal batch")
            yield {"item": batch["item"][0]}
    finally:
        close = getattr(batches, "close", None)
        if callable(close):
            close()


def _merge_metric_snapshots(
    snapshots: list[StageMetricSnapshot],
) -> StageMetricSnapshot | None:
    if not snapshots:
        return None
    accumulator = StageMetricAccumulator()
    for snapshot in snapshots:
        accumulator.merge_snapshot(snapshot)
    return accumulator.snapshot()


def _filter_checkpoint_committed_tasks(
    tasks: tuple[object, ...], *, run_id: str
) -> tuple[object, ...]:
    task_ids = tuple(getattr(task, "task_id", None) for task in tasks)
    if any(not isinstance(task_id, str) or not task_id for task_id in task_ids):
        raise ContractError("checkpoint OOM recovery requires complete Task identities")
    lookups = lookup_result_tasks(run_id=run_id, task_ids=cast(tuple[str, ...], task_ids))
    return tuple(task for task, committed in zip(tasks, lookups, strict=True) if committed is None)
