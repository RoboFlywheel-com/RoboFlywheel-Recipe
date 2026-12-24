"""Ray Data adapter for backend-independent Stage objects."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from copy import copy
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast

from recipe.common.core.stage import initialize_stage
from recipe.common.core.work import stage_work_scope
from recipe.executor.ray_data.cache_deletion import submit_work_cleanup

try:
    from ray.data import ActorPoolStrategy, Dataset, TaskPoolStrategy
except ImportError as error:  # pragma: no cover - exercised only without the optional extra
    raise ImportError(
        "Ray Data support requires the 'ray' extra: pip install 'roboflywheel-recipe[ray]'"
    ) from error

from recipe.common.core.errors import ContractError, FailurePolicy
from recipe.common.core.fusion import ExecutionGroup
from recipe.common.core.stage import Stage, StageResources
from recipe.common.observability import CorrelationContext, bind_log_context
from recipe.common.observability.metrics import StageMetricBatch
from recipe.executor.base import StageAdapter
from recipe.executor.flow_control import ActorPoolMode, EffectiveStageFlow
from recipe.executor.oom import extract_oom_evidence
from recipe.executor.ray_data.cooperative_tail import TailRuntime
from recipe.executor.ray_data.diagnostics import (
    configure_arrow_object_fallback,
    format_structured_event,
)
from recipe.executor.ray_data.dynamic_stream import BackendTaskEnvelope
from recipe.executor.ray_data.extension_transport import (
    ExtensionBlueprint,
    freeze_extension_blueprint,
    load_stage_blueprint,
)
from recipe.executor.ray_data.gpu_allocation import GpuAllocationResolver, NvmlGpuAllocationResolver
from recipe.executor.ray_data.oom_generation import report_oom_evidence
from recipe.executor.ray_data.run_resources import RunResourceScope

_GIB = 1024**3
_LOGGER = logging.getLogger(__name__)
_TASK_WORKER_CALLS: dict[tuple[str | None, str, str], int] = {}
_TASK_WORKER_CALLS_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class _StageTransport:
    """Carry observations with an output without scheduling separate metric rows."""

    item: object
    batches: tuple[StageMetricBatch, ...]
    issues: tuple[str, ...] = ()
    has_item: bool = True
    schema_version: str = "ray-stage-transport/v1"

    def __post_init__(self) -> None:
        if not isinstance(self.has_item, bool) or (not self.has_item and self.item is not None):
            raise ValueError("invalid Stage transport payload")
        self.validate_metrics()

    def validate_metrics(self) -> None:
        if self.schema_version != "ray-stage-transport/v1":
            raise ValueError("unsupported Stage transport schema")
        if any(not isinstance(batch, StageMetricBatch) for batch in self.batches):
            raise TypeError("Stage transport batches must be StageMetricBatch values")
        if len(self.issues) > 16 or tuple(sorted(set(self.issues))) != self.issues:
            raise ValueError("Stage metric carrier issues must be bounded, unique, and sorted")


def _ray_operator_name(stage_name: str, run_id: str | None) -> str:
    return stage_name if run_id is None else f"{stage_name} [run_id={run_id}]"


class RayDataStageCallable(Protocol):
    def __call__(self, batch: dict[str, Any]) -> Any: ...


def is_actor_stage(
    stage: Stage[Any, Any] | ExecutionGroup, effective_resources: StageResources | None = None
) -> bool:
    """Return whether a Stage needs worker-local actor lifetime."""

    children = stage.stages if isinstance(stage, ExecutionGroup) else (stage,)
    overrides_worker_setup = any(any(child.worker_setup_signature) for child in children)
    resources = effective_resources or stage.resources
    requests_gpu = resources.gpus > 0 or resources.gpu_memory_gb is not None
    has_gpu_and_cpu = requests_gpu and resources.cpus > 0
    return overrides_worker_setup or has_gpu_and_cpu


class RayDataStageAdapter:
    """Translate one Stage into a finite Ray Data task or actor map operation."""

    def __init__(
        self,
        stage: Stage[Any, Any] | ExecutionGroup,
        *,
        failure_policy: FailurePolicy | None = None,
        run_id: str | None = None,
        actor_pool_size: int | None = None,
        effective_flow: EffectiveStageFlow | None = None,
        gpu_allocation_resolver: GpuAllocationResolver | None = None,
        oom_generation_coordinator: Any | None = None,
        metrics_enabled: bool = False,
        physical_group_name: str | None = None,
        segment_name: str | None = None,
        effective_resources: StageResources | None = None,
        terminal_transform: Callable[[object], object] | None = None,
        cooperative_runtime: TailRuntime | None = None,
        resource_scope: RunResourceScope | None = None,
        admission_task_capacity: int = 0,
        admission_activity_consumer: Callable[[int, int, int], None] | None = None,
    ) -> None:
        if actor_pool_size is not None and (
            not isinstance(actor_pool_size, int)
            or isinstance(actor_pool_size, bool)
            or actor_pool_size <= 0
        ):
            raise ValueError("actor_pool_size must be a positive integer or null")
        self.terminal_transform = terminal_transform
        self.cooperative_runtime = cooperative_runtime
        self.resource_scope = resource_scope
        self.admission_task_capacity = admission_task_capacity
        self.admission_activity_consumer = admission_activity_consumer
        self.stage = stage
        self.effective_resources = effective_resources or stage.resources
        self.failure_policy = failure_policy or FailurePolicy()
        self.run_id = run_id
        self.oom_generation_coordinator = oom_generation_coordinator
        if not isinstance(metrics_enabled, bool):
            raise TypeError("metrics_enabled must be a boolean")
        self.metrics_enabled = metrics_enabled
        if physical_group_name is not None and not physical_group_name.strip():
            raise ValueError("physical_group_name must be non-empty or null")
        if segment_name is not None and not segment_name.strip():
            raise ValueError("segment_name must be non-empty or null")
        self.physical_group_name = physical_group_name or stage.name
        self.segment_name = segment_name if segment_name is not None else _segment_name(stage)
        self.gpu_allocation_resolver = (
            gpu_allocation_resolver
            if gpu_allocation_resolver is not None
            else NvmlGpuAllocationResolver()
        )
        self.effective_flow = effective_flow or self._compatibility_flow(actor_pool_size)
        if self.effective_flow.stage_name != self.stage.name:
            raise ValueError("effective_flow stage_name must match the adapted Stage")
        if self.effective_flow.actor_stage != is_actor_stage(self.stage, self.effective_resources):
            raise ValueError("effective_flow actor_stage does not match the adapted Stage")

    def _compatibility_flow(self, actor_pool_size: int | None) -> EffectiveStageFlow:
        """Keep direct adapter construction finite while callers migrate to a compiled flow."""

        actor_stage = is_actor_stage(self.stage, self.effective_resources)
        cap = actor_pool_size or 1
        payload = {
            "actor_stage": actor_stage,
            "batch_size": self.stage.batch_size,
            "compatibility_parallelism_cap": cap,
            "stage_name": self.stage.name,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return EffectiveStageFlow(
            stage_name=self.stage.name,
            actor_stage=actor_stage,
            parallelism_cap=cap,
            baseline_parallelism_cap=cap,
            batch_size=self.stage.batch_size,
            flow_generation=0,
            recovering=False,
            actor_mode=ActorPoolMode.FIXED
            if actor_stage and actor_pool_size
            else (ActorPoolMode.BOUNDED_AUTO if actor_stage else None),
            actor_min_workers=cap if actor_stage else None,
            actor_initial_workers=cap if actor_stage else None,
            actor_max_workers=cap if actor_stage else None,
            max_tasks_in_flight_per_actor=1 if actor_stage else None,
            resource_cap=cap,
            execution_condition_digest=digest,
        )

    def resource_kwargs(self) -> dict[str, object]:
        """Translate portable resources to Ray ``map_batches`` arguments."""

        resources = self.effective_resources
        result: dict[str, object] = {}
        if resources.cpus > 0:
            result["num_cpus"] = resources.cpus
        if resources.gpu_memory_gb is not None:
            result["num_gpus"] = self.gpu_allocation_resolver.logical_gpus_for_memory(
                requested_gb=resources.gpu_memory_gb
            )
        elif resources.gpus > 0:
            result["num_gpus"] = resources.gpus
        if resources.max_task_memory_gb is not None:
            result["memory"] = int(
                resources.max_task_memory_gb * self.effective_flow.batch_size * _GIB
            )
        if resources.custom_resources:
            result["resources"] = dict(resources.custom_resources)
        return result

    def map_batches_kwargs(self) -> dict[str, object]:
        """Return the complete framework-owned Ray transform configuration."""

        flow = self.effective_flow
        result: dict[str, object] = {
            "batch_format": "numpy",
            "batch_size": flow.batch_size,
            "zero_copy_batch": False,
            **self.resource_kwargs(),
            **self.ray_retry_kwargs(actor_stage=flow.actor_stage),
        }
        if flow.actor_stage:
            if flow.actor_mode is ActorPoolMode.FIXED:
                result["compute"] = ActorPoolStrategy(
                    size=flow.parallelism_cap,
                    max_tasks_in_flight_per_actor=flow.max_tasks_in_flight_per_actor,
                )
            else:
                result["compute"] = ActorPoolStrategy(
                    min_size=flow.actor_min_workers,
                    initial_size=flow.actor_initial_workers,
                    max_size=flow.actor_max_workers,
                    max_tasks_in_flight_per_actor=flow.max_tasks_in_flight_per_actor,
                )
        else:
            result["compute"] = TaskPoolStrategy(size=flow.parallelism_cap)
            if flow.task_max_calls is not None:
                result["max_calls"] = flow.task_max_calls
        admission_factory = getattr(self.terminal_transform, "scheduling_admission", None)
        if admission_factory is not None:
            if flow.actor_stage:
                raise ValueError(
                    "terminal governance result admission requires a stateless sink group"
                )
            result["ray_remote_args_fn"] = admission_factory(
                self.resource_kwargs(), flow.batch_size
            )
        if self.resource_scope is not None:
            from recipe.executor.ray_data.resource_admission import (
                RunMapAdmission,
                install_run_resource_admission,
            )

            install_run_resource_admission()
            requests = self.resource_kwargs()
            requests.setdefault("num_cpus", 1)
            output = result.get("ray_remote_args_fn")
            if output is not None:
                from recipe.executor.ray_data.result_admission import NodeOutputAdmission

                if not isinstance(output, NodeOutputAdmission):
                    raise ContractError("Run resources require the existing node output admission")
            result["ray_remote_args_fn"] = RunMapAdmission(
                self.resource_scope,
                requests,
                actor=flow.actor_stage,
                run_id=self.run_id,
                output=cast(Any, output),
                admission_task_capacity=self.admission_task_capacity,
                admission_activity_consumer=self.admission_activity_consumer,
                kind="drain"
                if (
                    self.stage.stages[-1].role.value
                    if isinstance(self.stage, ExecutionGroup)
                    else self.stage.role.value
                )
                == "sink"
                else "task",
            )
        return result

    def ray_retry_kwargs(self, *, actor_stage: bool | None = None) -> dict[str, int]:
        """Disable Ray-native retries; the Driver owns generation recovery."""

        if actor_stage is None:
            actor_stage = self.effective_flow.actor_stage
        if actor_stage:
            return {"max_restarts": 0, "max_task_retries": 0}
        return {"max_retries": 0}

    def execution_condition_digest(self) -> str:
        return self.effective_flow.execution_condition_digest

    def apply(self, dataset: Dataset) -> Dataset:
        """Append this Stage to a Ray Dataset's lazy execution plan."""

        stage_callable: (
            type[RayDataStageCallable] | Callable[[dict[str, Any]], dict[str, list[object]]]
        )
        if self.effective_flow.actor_stage:
            stage_callable = create_stage_actor(
                self.stage,
                failure_policy=self.failure_policy,
                run_id=self.run_id,
                oom_generation_coordinator=self.oom_generation_coordinator,
                flow_generation=self.effective_flow.flow_generation,
                metrics_enabled=self.metrics_enabled,
                physical_group_name=self.physical_group_name,
                segment_name=self.segment_name,
                terminal_transform=self.terminal_transform,
                cooperative_runtime=self.cooperative_runtime,
                effective_resources=self.effective_resources,
            )
        else:
            stage_callable = create_stage_task(
                self.stage,
                failure_policy=self.failure_policy,
                run_id=self.run_id,
                task_max_calls=self.effective_flow.task_max_calls,
                oom_generation_coordinator=self.oom_generation_coordinator,
                flow_generation=self.effective_flow.flow_generation,
                metrics_enabled=self.metrics_enabled,
                physical_group_name=self.physical_group_name,
                segment_name=self.segment_name,
                terminal_transform=self.terminal_transform,
                cooperative_runtime=self.cooperative_runtime,
                effective_resources=self.effective_resources,
            )
        map_batches = cast(Any, dataset.map_batches)
        return cast(Dataset, map_batches(stage_callable, **self.map_batches_kwargs()))


def create_stage_actor(
    stage: Stage[Any, Any] | ExecutionGroup,
    *,
    failure_policy: FailurePolicy,
    run_id: str | None,
    oom_generation_coordinator: Any | None = None,
    flow_generation: int = 0,
    metrics_enabled: bool = False,
    physical_group_name: str | None = None,
    segment_name: str | None = None,
    terminal_transform: Callable[[object], object] | None = None,
    cooperative_runtime: TailRuntime | None = None,
    effective_resources: StageResources | None = None,
) -> type[RayDataStageCallable]:
    """Create a named actor class that owns one initialized Stage instance."""

    options: dict[str, Any] = {
        "failure_policy": failure_policy,
        "run_id": run_id,
        "oom_generation_coordinator": oom_generation_coordinator,
        "flow_generation": flow_generation,
        "metrics_enabled": metrics_enabled,
        "physical_group_name": physical_group_name,
        "segment_name": segment_name,
        "terminal_transform": terminal_transform,
        "cooperative_runtime": cooperative_runtime,
        "effective_resources": effective_resources,
    }
    blueprint = freeze_extension_blueprint((stage, options))
    if blueprint is not None:
        actor_name = (
            f"{type(stage).__name__}Actor"
            if run_id is None
            else _ray_operator_name(stage.name, run_id)
        )
        return _create_extension_actor(blueprint, actor_name)
    return _create_stage_actor(stage, **options)


def _create_extension_actor(
    blueprint: ExtensionBlueprint, actor_name: str
) -> type[RayDataStageCallable]:
    class ExtensionStageActor:
        def __init__(self) -> None:
            stage, options = load_stage_blueprint(blueprint)
            self._delegate = _create_stage_actor(stage, **options)()

        def __call__(self, batch: dict[str, Any]) -> Any:
            return self._delegate(batch)

    ExtensionStageActor.__name__ = actor_name
    ExtensionStageActor.__qualname__ = actor_name
    return ExtensionStageActor


def _create_stage_actor(
    stage: Stage[Any, Any] | ExecutionGroup,
    *,
    failure_policy: FailurePolicy,
    run_id: str | None,
    oom_generation_coordinator: Any | None = None,
    flow_generation: int = 0,
    metrics_enabled: bool = False,
    physical_group_name: str | None = None,
    segment_name: str | None = None,
    terminal_transform: Callable[[object], object] | None = None,
    cooperative_runtime: TailRuntime | None = None,
    effective_resources: StageResources | None = None,
) -> type[RayDataStageCallable]:

    serialized_context = _serialized_worker_context(
        run_id=run_id,
        stage_name=stage.name,
        flow_generation=flow_generation,
    )

    class RayDataStageActor:
        def __init__(self) -> None:
            self._cooperative_runtime = cooperative_runtime
            configure_arrow_object_fallback()
            children = stage.stages if isinstance(stage, ExecutionGroup) else (stage,)
            with _worker_log_scope(serialized_context):
                for child in children:
                    if effective_resources is not None:
                        child.resources = effective_resources
                    initialize_stage(child)
            self._adapters = tuple(
                StageAdapter(
                    child,
                    failure_policy=failure_policy,
                    run_id=run_id,
                    completion_reporter=None,
                    physical_group_name=physical_group_name or stage.name,
                    segment_name=segment_name,
                    flow_generation=flow_generation,
                    stage_process=None
                    if cooperative_runtime is None
                    else cooperative_runtime.process,
                )
                for child in children
            )

        def __call__(self, batch: dict[str, Any]) -> Any:
            if terminal_transform is not None:
                return _process_terminal_batch(
                    self._adapters,
                    batch,
                    terminal_transform,
                    serialized_context,
                    stage_name=stage.name,
                    run_id=run_id,
                    flow_generation=flow_generation,
                    oom_generation_coordinator=oom_generation_coordinator,
                    metrics_enabled=metrics_enabled,
                    task_max_calls=None,
                    cooperative_runtime=self._cooperative_runtime,
                )
            with _worker_log_scope(serialized_context):
                result = _process_group_batch(
                    self._adapters,
                    batch,
                    stage_name=stage.name,
                    run_id=run_id,
                    flow_generation=flow_generation,
                    oom_generation_coordinator=oom_generation_coordinator,
                    metrics_enabled=metrics_enabled,
                    cooperative_runtime=self._cooperative_runtime,
                )

                return result

    actor_name = (
        f"{type(stage).__name__}Actor" if run_id is None else _ray_operator_name(stage.name, run_id)
    )
    RayDataStageActor.__name__ = actor_name
    RayDataStageActor.__qualname__ = actor_name
    return RayDataStageActor


def create_stage_task(
    stage: Stage[Any, Any] | ExecutionGroup,
    *,
    failure_policy: FailurePolicy,
    run_id: str | None,
    task_max_calls: int | None = None,
    oom_generation_coordinator: Any | None = None,
    flow_generation: int = 0,
    metrics_enabled: bool = False,
    physical_group_name: str | None = None,
    segment_name: str | None = None,
    terminal_transform: Callable[[object], object] | None = None,
    cooperative_runtime: TailRuntime | None = None,
    effective_resources: StageResources | None = None,
) -> Callable[[dict[str, Any]], Any]:
    """Create a named stateless Ray Data task function for one Stage."""

    options: dict[str, Any] = {
        "failure_policy": failure_policy,
        "run_id": run_id,
        "task_max_calls": task_max_calls,
        "oom_generation_coordinator": oom_generation_coordinator,
        "flow_generation": flow_generation,
        "metrics_enabled": metrics_enabled,
        "physical_group_name": physical_group_name,
        "segment_name": segment_name,
        "terminal_transform": terminal_transform,
        "cooperative_runtime": cooperative_runtime,
        "effective_resources": effective_resources,
    }
    blueprint = freeze_extension_blueprint((stage, options))
    if blueprint is not None:
        task_name = (
            f"{type(stage).__name__}Task"
            if run_id is None
            else _ray_operator_name(stage.name, run_id)
        )
        return _create_extension_task(blueprint, task_name)
    return _create_stage_task(stage, **options)


def _create_extension_task(
    blueprint: ExtensionBlueprint, task_name: str
) -> Callable[[dict[str, Any]], Any]:
    worker_task: Callable[[dict[str, Any]], Any] | None = None

    def extension_task(batch: dict[str, Any]) -> Any:
        nonlocal worker_task
        if worker_task is None:
            stage, options = load_stage_blueprint(blueprint)
            worker_task = _create_stage_task(stage, **options)
        return worker_task(batch)

    extension_task.__name__ = task_name
    extension_task.__qualname__ = task_name
    return extension_task


def _create_stage_task(
    stage: Stage[Any, Any] | ExecutionGroup,
    *,
    failure_policy: FailurePolicy,
    run_id: str | None,
    task_max_calls: int | None = None,
    oom_generation_coordinator: Any | None = None,
    flow_generation: int = 0,
    metrics_enabled: bool = False,
    physical_group_name: str | None = None,
    segment_name: str | None = None,
    terminal_transform: Callable[[object], object] | None = None,
    cooperative_runtime: TailRuntime | None = None,
    effective_resources: StageResources | None = None,
) -> Callable[[dict[str, Any]], Any]:

    serialized_context = _serialized_worker_context(
        run_id=run_id,
        stage_name=stage.name,
        flow_generation=flow_generation,
    )
    children = stage.stages if isinstance(stage, ExecutionGroup) else (stage,)
    adapters = tuple(
        StageAdapter(
            child,
            failure_policy=failure_policy,
            run_id=run_id,
            completion_reporter=None,
            physical_group_name=physical_group_name or stage.name,
            segment_name=segment_name,
            flow_generation=flow_generation,
            stage_process=None if cooperative_runtime is None else cooperative_runtime.process,
        )
        for child in children
    )

    def stage_task(batch: dict[str, Any]) -> Any:
        if effective_resources is not None:
            for adapter in adapters:
                adapter.stage.resources = effective_resources
        if terminal_transform is not None:
            return _process_terminal_batch(
                adapters,
                batch,
                terminal_transform,
                serialized_context,
                stage_name=stage.name,
                run_id=run_id,
                flow_generation=flow_generation,
                oom_generation_coordinator=oom_generation_coordinator,
                metrics_enabled=metrics_enabled,
                task_max_calls=task_max_calls,
                cooperative_runtime=cooperative_runtime,
            )
        with _worker_log_scope(serialized_context):
            result = _process_group_batch(
                adapters,
                batch,
                stage_name=stage.name,
                run_id=run_id,
                flow_generation=flow_generation,
                oom_generation_coordinator=oom_generation_coordinator,
                metrics_enabled=metrics_enabled,
                cooperative_runtime=cooperative_runtime,
            )
            if task_max_calls is not None:
                _record_task_worker_call(
                    run_id=run_id,
                    stage_name=stage.name,
                    task_max_calls=task_max_calls,
                )
            return result

    task_name = (
        f"{type(stage).__name__}Task" if run_id is None else _ray_operator_name(stage.name, run_id)
    )
    stage_task.__name__ = task_name
    stage_task.__qualname__ = task_name
    return stage_task


def _process_terminal_batch(
    adapters: tuple[StageAdapter, ...],
    batch: dict[str, Any],
    transform: Callable[[object], object],
    serialized_context: Any,
    *,
    task_max_calls: int | None,
    **kwargs: Any,
) -> Iterator[dict[str, list[object]]]:
    scope = getattr(transform, "processing_scope", None)
    with (
        _worker_log_scope(serialized_context),
        nullcontext() if scope is None else scope(batch["item"]),
        stage_work_scope(
            (a.stage for a in adapters),
            run_id=kwargs.get("run_id"),
            submit_cleanup=submit_work_cleanup,
        ),
    ):
        result = _process_group_batch_inner(adapters, batch, **kwargs)
        yield from _transform_terminal_batch(result, transform)
        if task_max_calls is not None:
            _record_task_worker_call(
                run_id=kwargs["run_id"],
                stage_name=kwargs["stage_name"],
                task_max_calls=task_max_calls,
            )


def _transform_terminal_batch(
    batch: dict[str, list[object]], transform: Callable[[object], object]
) -> Iterator[dict[str, list[object]]]:
    # Yield every handoff before reserving the next: a physical batch must not
    # wait for capacity held by its own still-unpublished earlier outputs.
    items = batch["item"]
    while items:
        item = items.pop(0)
        transformed: object
        if isinstance(item, _StageTransport):
            transformed = (
                replace(item, item=_transform_item(item.item, transform)) if item.has_item else item
            )
        else:
            transformed = _transform_item(item, transform)
        del item
        yield {"item": [transformed]}
        del transformed


def _transform_item(item: object, transform: Callable[[object], object]) -> object:
    if not isinstance(item, BackendTaskEnvelope):
        return transform(item)
    encode = getattr(transform, "encode_with_context", None)
    result = transform(item.item) if encode is None else encode(item)
    if isinstance(result, BackendTaskEnvelope):
        if result.context != item.context:
            raise ContractError("terminal transform changed the backend Task context")
        return result
    return BackendTaskEnvelope(result, item.context)


def _process_dynamic_group(
    adapters: tuple[StageAdapter, ...],
    items: list[object],
    *,
    metrics_enabled: bool,
    metric_batches: list[StageMetricBatch],
    transport_issues: set[str],
) -> list[object]:
    outputs: list[object] = []
    for item in items:
        if not isinstance(item, BackendTaskEnvelope):
            raise ContractError("Ray batch mixes dynamic backend contexts and plain Tasks")
        item.__post_init__()
        item.context.__post_init__()
        views = {view.stage_name: view for view in item.context.stage_views}
        current = [item.item]
        for adapter in adapters:
            selected = adapter
            view = views.get(adapter.stage.name)
            if view is not None:
                bound = view.bind(adapter.stage)
                if (
                    not isinstance(bound, Stage)
                    or bound is adapter.stage
                    or type(bound) is not type(adapter.stage)
                    or (
                        bound.name,
                        bound.role,
                        bound.resources,
                        bound.batch_size,
                        bound.worker_setup_signature,
                        bound.runtime_contract,
                    )
                    != (
                        adapter.stage.name,
                        adapter.stage.role,
                        adapter.stage.resources,
                        adapter.stage.batch_size,
                        adapter.stage.worker_setup_signature,
                        adapter.stage.runtime_contract,
                    )
                ):
                    raise ContractError("prepared Stage view changed the shared Stage contract")
                selected = copy(adapter)
                selected.stage = bound
            result = selected.process_batch(current)
            current = [*result.outputs, *result.failures, *result.skipped]
            if metrics_enabled:
                if result.metrics is None:
                    transport_issues.add("stage_metric_batch_failed")
                else:
                    metric_batches.append(result.metrics)
        outputs.extend(BackendTaskEnvelope(value, item.context) for value in current)
    return outputs


def _process_batch(
    adapter: StageAdapter,
    tasks: list[object],
) -> tuple[list[object], StageMetricBatch | None]:
    result = adapter.process_batch(tasks)
    return [*result.outputs, *result.failures, *result.skipped], result.metrics


def _process_group_batch(
    adapters: tuple[StageAdapter, ...], batch: dict[str, Any], **kwargs: Any
) -> dict[str, list[object]]:
    with stage_work_scope(
        (a.stage for a in adapters),
        run_id=kwargs.get("run_id"),
        submit_cleanup=submit_work_cleanup,
    ):
        return _process_group_batch_inner(adapters, batch, **kwargs)


def _process_group_batch_inner(
    adapters: tuple[StageAdapter, ...],
    batch: dict[str, Any],
    *,
    stage_name: str = "stage",
    run_id: str | None = None,
    flow_generation: int = 0,
    oom_generation_coordinator: Any | None = None,
    metrics_enabled: bool = False,
    cooperative_runtime: TailRuntime | None = None,
) -> dict[str, list[object]]:
    configure_arrow_object_fallback()
    from recipe.executor.ray_data.resource_admission import confirm_worker_grant

    confirm_worker_grant()
    try:
        items, carried_batches, transport_issues = _split_stage_transport(
            list(batch["item"]),
            enabled=metrics_enabled,
        )
        current = items
        metric_batches: list[StageMetricBatch] = []
        if current:
            with (
                nullcontext()
                if cooperative_runtime is None
                else cooperative_runtime.batch(len(current))
            ):
                if any(isinstance(item, BackendTaskEnvelope) for item in current):
                    current = _process_dynamic_group(
                        adapters,
                        current,
                        metrics_enabled=metrics_enabled,
                        metric_batches=metric_batches,
                        transport_issues=transport_issues,
                    )
                else:
                    for adapter in adapters:
                        if metrics_enabled:
                            current, metric_batch = _process_batch(adapter, current)
                            if metric_batch is None:
                                transport_issues.add("stage_metric_batch_failed")
                            else:
                                metric_batches.append(metric_batch)
                        else:
                            result = adapter.process_batch(current)
                            current = [*result.outputs, *result.failures, *result.skipped]
        if metrics_enabled:
            batches = (*carried_batches, *metric_batches)
            if batches or transport_issues:
                # Only one fan-out branch carries the batch observations. Empty
                # output retains a control row without inventing a business result.
                transport = _StageTransport(
                    item=current[0] if current else None,
                    has_item=bool(current),
                    batches=batches,
                    issues=tuple(sorted(transport_issues)),
                )
                current = [transport, *current[1:]]
        return {"item": current}
    except Exception as error:
        evidence = extract_oom_evidence(error)
        if evidence is not None and run_id is not None and oom_generation_coordinator is not None:
            try:
                report_oom_evidence(
                    oom_generation_coordinator,
                    run_id=run_id,
                    stage_name=stage_name,
                    flow_generation=flow_generation,
                    evidence=evidence,
                )
            except Exception:
                _LOGGER.warning(
                    "failed to report OOM evidence for run_id=%s stage=%s generation=%s",
                    run_id,
                    stage_name,
                    flow_generation,
                    exc_info=True,
                )
        raise


def _split_stage_transport(
    items: list[object],
    *,
    enabled: bool,
) -> tuple[list[object], tuple[StageMetricBatch, ...], set[str]]:
    if not enabled:
        if any(type(item) is _StageTransport for item in items):
            raise ContractError("Stage transport requires metric collection")
        return items, (), set()
    business: list[object] = []
    batches: list[StageMetricBatch] = []
    issues: set[str] = set()
    for item in items:
        if type(item) is not _StageTransport:
            business.append(item)
            continue
        transport = item
        if not isinstance(getattr(transport, "has_item", None), bool) or not hasattr(
            transport, "item"
        ):
            raise ContractError("invalid Stage transport payload")
        if transport.has_item:
            business.append(transport.item)
        elif transport.item is not None:
            raise ContractError("invalid Stage transport control row")
        try:
            transport.validate_metrics()
            batches.extend(transport.batches)
            issues.update(transport.issues)
        except (AttributeError, TypeError, ValueError):
            issues.add("malformed_transport")
    return business, tuple(batches), issues


def _segment_name(stage: Stage[Any, Any] | ExecutionGroup) -> str | None:
    if isinstance(stage, ExecutionGroup):
        return f"segment-{stage.segment_index}"
    return None


def _serialized_worker_context(
    *,
    run_id: str | None,
    stage_name: str,
    flow_generation: int,
) -> dict[str, object] | None:
    if run_id is None:
        return None
    return CorrelationContext(
        run_id=run_id,
        stage_name=stage_name,
        flow_generation=flow_generation,
    ).to_dict()


def _worker_log_scope(
    serialized_context: Mapping[str, object] | None,
) -> AbstractContextManager[None]:
    if serialized_context is None:
        return nullcontext()
    base = CorrelationContext.from_dict(serialized_context)
    node_id, worker_id, actor_id = _ray_execution_identity()
    return bind_log_context(
        replace(
            base,
            node_id=node_id,
            worker_id=worker_id,
            actor_id=actor_id,
        )
    )


def _ray_execution_identity() -> tuple[str | None, str, str | None]:
    fallback_worker_id = f"pid:{os.getpid()}"
    try:
        import ray

        if not ray.is_initialized():
            return None, fallback_worker_id, None
        context = ray.get_runtime_context()
        node_id = _optional_ray_id(context.get_node_id())
        worker_id = _optional_ray_id(context.get_worker_id()) or fallback_worker_id
        actor_id = _optional_ray_id(context.get_actor_id())
    except (AttributeError, RuntimeError):
        return None, fallback_worker_id, None
    return node_id, worker_id, actor_id


def _optional_ray_id(value: object) -> str | None:
    is_nil = getattr(value, "is_nil", None)
    if callable(is_nil) and is_nil():
        return None
    text = str(value)
    return text if text else None


def _record_task_worker_call(
    *,
    run_id: str | None,
    stage_name: str,
    task_max_calls: int,
) -> int:
    """Record Task Worker lifetime without changing Ray retry accounting."""

    worker_id = _ray_worker_identity()
    key = (run_id, stage_name, worker_id)
    with _TASK_WORKER_CALLS_LOCK:
        completed_calls = _TASK_WORKER_CALLS.get(key, 0) + 1
        _TASK_WORKER_CALLS[key] = completed_calls
    if completed_calls == 1:
        _LOGGER.info(
            format_structured_event(
                "task_worker_started",
                run_id=run_id,
                stage_name=stage_name,
                worker_id=worker_id,
                pid=os.getpid(),
                task_max_calls=task_max_calls,
            )
        )
    if completed_calls >= task_max_calls:
        _LOGGER.info(
            format_structured_event(
                "worker_recycled",
                run_id=run_id,
                stage_name=stage_name,
                worker_id=worker_id,
                pid=os.getpid(),
                completed_calls=completed_calls,
                reason="task_max_calls",
            )
        )
        with _TASK_WORKER_CALLS_LOCK:
            _TASK_WORKER_CALLS.pop(key, None)
    return completed_calls


def _ray_worker_identity() -> str:
    try:
        import ray

        worker_id = ray.get_runtime_context().get_worker_id()
    except (AttributeError, RuntimeError):
        return f"pid:{os.getpid()}"
    text = str(worker_id)
    return text if text else f"pid:{os.getpid()}"
