from __future__ import annotations

# ruff: noqa: E402, I001

from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType, SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("ray")
from ray import cloudpickle
from ray.data import ActorPoolStrategy, Dataset, TaskPoolStrategy

pytestmark = pytest.mark.ray

from recipe.common.core import (
    ConfigurationError,
    ExecutionContext,
    ExecutionError,
    FailedTask,
    FailureAction,
    FailureCategory,
    FailurePolicy,
    SkippedTask,
)
from recipe.common.core.errors import ContractError
from recipe.executor import (
    ActorPoolMode,
    EffectiveStageFlow,
    OomEvidence,
    OomExecutionError,
    StageAdapter,
)
from recipe.executor.ray_data import adapter as adapter_module
from recipe.executor.ray_data import (
    ExclusiveGpuAllocationResolver,
    FixedGpuCapacityResolver,
    NvmlGpuAllocationResolver,
    RayDataExecutor,
    RayDataStageAdapter,
    create_stage_actor,
    create_stage_task,
)
from recipe.common.observability import (
    CorrelationContext,
    bind_log_context,
    current_correlation_context,
)
from recipe.common.observability.metrics import StageMetricAccumulator
from recipe.common.core.fusion import ExecutionGroup
from recipe.govern.stages import Stage, StageResources, StageRole
from recipe.govern.stages.operators import OperatorProperties


@dataclass(frozen=True, slots=True)
class ProbeTask:
    task_id: str
    value: int


class ProbeStage(Stage[ProbeTask, ProbeTask]):
    def __init__(
        self,
        *,
        role: StageRole = StageRole.PROCESSOR,
        batch_size: int = 1,
        resources: StageResources | None = None,
        outputs: int = 1,
        fail_times: int = 0,
        idempotent: bool = True,
        allows_retry: bool = True,
    ) -> None:
        super().__init__(
            name="probe",
            role=role,
            batch_size=batch_size,
            resources=resources,
        )
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=idempotent,
            has_side_effects=False,
            allows_retry=allows_retry,
        )
        self.outputs = outputs
        self.fail_times = fail_times
        self.process_calls = 0

    def process(self, task: ProbeTask) -> ProbeTask | tuple[ProbeTask, ...]:
        self.process_calls += 1
        if self.process_calls <= self.fail_times:
            raise TimeoutError("temporary failure")
        return tuple(
            ProbeTask(task_id=f"{task.task_id}:{index}", value=task.value + index)
            for index in range(self.outputs)
        )


class StatefulProbeStage(ProbeStage):
    def __init__(
        self,
        *,
        role: StageRole = StageRole.PROCESSOR,
        batch_size: int = 1,
        resources: StageResources | None = None,
        outputs: int = 1,
        fail_times: int = 0,
        idempotent: bool = True,
        allows_retry: bool = True,
    ) -> None:
        super().__init__(
            role=role,
            batch_size=batch_size,
            resources=resources,
            outputs=outputs,
            fail_times=fail_times,
            idempotent=idempotent,
            allows_retry=allows_retry,
        )
        self.setup_on_node_calls = 0
        self.setup_calls = 0

    def setup_on_node(self) -> None:
        self.setup_on_node_calls += 1

    def setup(self) -> None:
        self.setup_calls += 1


class NodeSetupProbeStage(ProbeStage):
    def setup_on_node(self) -> None:
        pass


class CapturingDataset:
    def __init__(self) -> None:
        self.fn: object | None = None
        self.kwargs: dict[str, object] = {}

    def map_batches(self, fn: object, **kwargs: object) -> Dataset:
        self.fn = fn
        self.kwargs = kwargs
        return cast(Dataset, self)


class RecordingGpuAllocationResolver:
    def __init__(self, logical_gpus: float) -> None:
        self.logical_gpus = logical_gpus
        self.requests: list[float] = []

    def logical_gpus_for_memory(self, *, requested_gb: float) -> float:
        self.requests.append(requested_gb)
        return self.logical_gpus


def _flow(
    stage: ProbeStage,
    *,
    actor: bool,
    parallelism: int = 4,
    batch_size: int | None = None,
    actor_mode: ActorPoolMode | None = None,
    actor_min: int | None = None,
    actor_initial: int | None = None,
    in_flight: int | None = None,
    task_max_calls: int | None = None,
    recovering: bool = False,
) -> EffectiveStageFlow:
    effective_batch = stage.batch_size if batch_size is None else batch_size
    return EffectiveStageFlow(
        stage_name=stage.name,
        actor_stage=actor,
        parallelism_cap=parallelism,
        baseline_parallelism_cap=parallelism,
        batch_size=effective_batch,
        flow_generation=1 if recovering else 0,
        recovering=recovering,
        actor_mode=actor_mode,
        actor_min_workers=actor_min,
        actor_initial_workers=actor_initial,
        actor_max_workers=parallelism if actor else None,
        max_tasks_in_flight_per_actor=in_flight,
        task_max_calls=task_max_calls,
        resource_cap=parallelism,
        execution_condition_digest=f"flow-{stage.name}-{parallelism}-{effective_batch}",
    )


def test_stateless_cpu_stage_uses_default_task_pool_and_explicit_batch_configuration() -> None:
    dataset = CapturingDataset()
    stage = ProbeStage(batch_size=7)

    result = RayDataStageAdapter(stage, actor_pool_size=3).apply(cast(Dataset, dataset))

    assert cast(object, result) is dataset
    compute = dataset.kwargs["compute"]
    assert isinstance(compute, TaskPoolStrategy)
    assert compute.size == 3
    assert dataset.kwargs["batch_size"] == 7
    assert dataset.kwargs["batch_format"] == "numpy"
    assert dataset.kwargs["zero_copy_batch"] is False
    assert isinstance(dataset.fn, FunctionType)
    assert dataset.fn.__name__ == "ProbeStageTask"


def test_callable_name_carries_run_id_without_creating_named_ray_workers() -> None:
    dataset = CapturingDataset()
    stage = ProbeStage()

    RayDataStageAdapter(stage, run_id="run-123").apply(cast(Dataset, dataset))

    assert "name" not in dataset.kwargs
    assert dataset.fn is not None
    assert dataset.fn.__name__ == "probe [run_id=run-123]"


@pytest.mark.parametrize("stage", [StatefulProbeStage(), NodeSetupProbeStage()])
def test_stage_worker_setup_selects_actor_pool(stage: ProbeStage) -> None:
    dataset = CapturingDataset()

    RayDataStageAdapter(stage, actor_pool_size=2).apply(cast(Dataset, dataset))

    assert isinstance(dataset.kwargs["compute"], ActorPoolStrategy)
    assert isinstance(dataset.fn, type)
    assert dataset.fn.__name__.endswith("Actor")


def test_fixed_actor_pool_uses_finite_size_and_normal_in_flight() -> None:
    dataset = CapturingDataset()
    stage = StatefulProbeStage()
    flow = _flow(
        stage,
        actor=True,
        parallelism=3,
        actor_mode=ActorPoolMode.FIXED,
        actor_min=3,
        actor_initial=3,
        in_flight=2,
    )

    RayDataStageAdapter(stage, effective_flow=flow).apply(cast(Dataset, dataset))

    compute = dataset.kwargs["compute"]
    assert isinstance(compute, ActorPoolStrategy)
    assert compute.min_size == 3
    assert compute.initial_size == 3
    assert compute.max_size == 3
    assert compute.max_tasks_in_flight_per_actor == 2


def test_bounded_actor_pool_uses_bounds_and_recovering_in_flight() -> None:
    dataset = CapturingDataset()
    stage = StatefulProbeStage(batch_size=8)
    flow = _flow(
        stage,
        actor=True,
        parallelism=4,
        batch_size=2,
        actor_mode=ActorPoolMode.BOUNDED_AUTO,
        actor_min=1,
        actor_initial=2,
        in_flight=1,
        recovering=True,
    )

    RayDataStageAdapter(stage, effective_flow=flow).apply(cast(Dataset, dataset))

    compute = dataset.kwargs["compute"]
    assert isinstance(compute, ActorPoolStrategy)
    assert compute.min_size == 1
    assert compute.initial_size == 2
    assert compute.max_size == 4
    assert compute.max_tasks_in_flight_per_actor == 1
    assert dataset.kwargs["batch_size"] == 2


def test_task_pool_applies_max_calls_and_effective_batch() -> None:
    dataset = CapturingDataset()
    stage = ProbeStage(batch_size=8)
    flow = _flow(
        stage,
        actor=False,
        parallelism=5,
        batch_size=2,
        task_max_calls=10,
    )

    adapter = RayDataStageAdapter(stage, effective_flow=flow)
    adapter.apply(cast(Dataset, dataset))

    compute = dataset.kwargs["compute"]
    assert isinstance(compute, TaskPoolStrategy)
    assert compute.size == 5
    assert dataset.kwargs["batch_size"] == 2
    assert dataset.kwargs["max_calls"] == 10
    assert adapter.execution_condition_digest() == flow.execution_condition_digest


def test_task_reports_oom_evidence_before_propagating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = ProbeStage()
    monkeypatch.setattr(
        stage,
        "process",
        lambda task: (_ for _ in ()).throw(MemoryError("allocation failed")),
    )
    reports: list[dict[str, object]] = []
    monkeypatch.setattr(
        adapter_module,
        "report_oom_evidence",
        lambda coordinator, **kwargs: reports.append({"coordinator": coordinator, **kwargs}),
    )
    coordinator = object()
    stage_task = create_stage_task(
        stage,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-oom",
        oom_generation_coordinator=coordinator,
        flow_generation=3,
    )

    with pytest.raises(OomExecutionError, match="allocation failed"):
        stage_task({"item": [ProbeTask(task_id="episode-1", value=1)]})

    assert len(reports) == 1
    assert reports[0]["coordinator"] is coordinator
    assert reports[0]["run_id"] == "run-oom"
    assert reports[0]["stage_name"] == stage.name
    assert reports[0]["flow_generation"] == 3
    evidence = cast(OomEvidence, reports[0]["evidence"])
    assert evidence.episode_uids == ("episode-1",)


def test_oom_reporting_failure_does_not_replace_worker_oom(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stage = ProbeStage()
    monkeypatch.setattr(
        stage,
        "process",
        lambda task: (_ for _ in ()).throw(MemoryError("original OOM")),
    )

    def fail_report(coordinator: object, **kwargs: object) -> None:
        raise RuntimeError("coordinator unavailable")

    monkeypatch.setattr(adapter_module, "report_oom_evidence", fail_report)
    stage_task = create_stage_task(
        stage,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-oom",
        oom_generation_coordinator=object(),
        flow_generation=3,
    )

    with caplog.at_level("WARNING"), pytest.raises(OomExecutionError, match="original OOM"):
        stage_task({"item": [ProbeTask(task_id="episode-1", value=1)]})

    assert "failed to report OOM evidence" in caplog.text


def test_retryable_task_stage_disables_ray_native_retries() -> None:
    adapter = RayDataStageAdapter(
        ProbeStage(),
        failure_policy=FailurePolicy(max_attempts=4),
    )

    assert adapter.ray_retry_kwargs() == {"max_retries": 0}


def test_retryable_actor_stage_disables_ray_native_restarts_and_retries() -> None:
    adapter = RayDataStageAdapter(
        StatefulProbeStage(),
        failure_policy=FailurePolicy(max_attempts=4),
    )

    assert adapter.ray_retry_kwargs() == {
        "max_restarts": 0,
        "max_task_retries": 0,
    }


@pytest.mark.parametrize(
    "stage",
    [
        ProbeStage(idempotent=False, allows_retry=False),
        ProbeStage(idempotent=True, allows_retry=False),
    ],
)
def test_stage_without_portable_retry_permission_disables_ray_worker_retry(
    stage: ProbeStage,
) -> None:
    adapter = RayDataStageAdapter(stage, failure_policy=FailurePolicy(max_attempts=4))

    assert adapter.ray_retry_kwargs() == {"max_retries": 0}


def test_execution_group_preserves_child_failure_and_does_not_call_later_child() -> None:
    failing = ProbeStage(fail_times=1)
    failing.name = "failing-child"
    downstream = ProbeStage()
    downstream.name = "downstream-child"
    group = ExecutionGroup(
        index=0,
        segment_index=0,
        stage_indexes=(1, 2),
        stages=(failing, downstream),
    )
    task = create_stage_task(
        group,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="fusion-run",
    )

    result = task({"item": [ProbeTask(task_id="task-1", value=1)]})

    assert len(result["item"]) == 1
    failure = result["item"][0]
    assert isinstance(failure, FailedTask)
    assert failure.stage_name == "failing-child"
    assert downstream.process_calls == 0


@pytest.mark.parametrize(
    "resources",
    [
        StageResources(cpus=1, gpus=0.25),
        StageResources(cpus=1, gpu_memory_gb=20),
    ],
)
def test_cpu_and_gpu_stage_uses_actor_pool(resources: StageResources) -> None:
    dataset = CapturingDataset()

    RayDataStageAdapter(
        ProbeStage(resources=resources),
        gpu_allocation_resolver=FixedGpuCapacityResolver(device_total_gb=80),
    ).apply(cast(Dataset, dataset))

    assert isinstance(dataset.kwargs["compute"], ActorPoolStrategy)
    assert isinstance(dataset.fn, type)


def test_gpu_only_stage_without_setup_can_use_task_pool() -> None:
    dataset = CapturingDataset()
    stage = ProbeStage(resources=StageResources(cpus=0, gpus=1))

    RayDataStageAdapter(stage).apply(cast(Dataset, dataset))

    compute = dataset.kwargs["compute"]
    assert isinstance(compute, TaskPoolStrategy)
    assert compute.size == 1
    assert isinstance(dataset.fn, FunctionType)


def test_execution_error_round_trips_through_ray_cloudpickle() -> None:
    error = ExecutionError(
        "worker decode failed",
        context=ExecutionContext(
            stage_name="decode",
            task_id="task-1",
            run_id="run-1",
        ),
        category=FailureCategory.WORKER,
    )

    serialized = cloudpickle.dumps(error)  # type: ignore[no-untyped-call]
    restored = cloudpickle.loads(serialized)

    assert isinstance(restored, ExecutionError)
    assert restored.message == error.message
    assert restored.context == error.context
    assert restored.category is FailureCategory.WORKER
    assert str(restored) == str(error)


def test_resources_translate_to_per_worker_ray_arguments() -> None:
    stage = ProbeStage(
        batch_size=4,
        resources=StageResources(cpus=2.5, gpus=0.25, max_task_memory_gb=1.5),
    )

    kwargs = RayDataStageAdapter(stage).resource_kwargs()

    assert kwargs == {
        "num_cpus": 2.5,
        "num_gpus": 0.25,
        "memory": 6 * 1024**3,
    }
    assert isinstance(kwargs["memory"], int)


def test_gpu_memory_uses_injected_fixed_capacity_and_conservative_share() -> None:
    stage = ProbeStage(resources=StageResources(cpus=1, gpu_memory_gb=20))

    kwargs = RayDataStageAdapter(
        stage,
        gpu_allocation_resolver=FixedGpuCapacityResolver(device_total_gb=80),
    ).resource_kwargs()

    assert kwargs == {"num_cpus": 1, "num_gpus": 0.3}


def test_custom_resources_are_forwarded_to_ray_map_batches() -> None:
    stage = ProbeStage(
        resources=StageResources(
            cpus=1,
            custom_resources={"accelerator_type:ExampleGPU": 1.0, "node:video": 0.5},
        )
    )

    kwargs = RayDataStageAdapter(stage).resource_kwargs()

    assert kwargs == {
        "num_cpus": 1,
        "resources": {"accelerator_type:ExampleGPU": 1.0, "node:video": 0.5},
    }


@pytest.mark.parametrize(
    ("requested_gb", "device_total_gb"),
    [(16.8, 24), (33.6, 48), (67.2, 96)],
)
def test_fixed_gpu_capacity_does_not_round_exact_decimal_boundary_up(
    requested_gb: float,
    device_total_gb: float,
) -> None:
    resolver = FixedGpuCapacityResolver(device_total_gb=device_total_gb)

    assert resolver.logical_gpus_for_memory(requested_gb=requested_gb) == 0.7


def test_fixed_gpu_capacity_preserves_full_and_minimum_share_boundaries() -> None:
    resolver = FixedGpuCapacityResolver(device_total_gb=24)

    assert resolver.logical_gpus_for_memory(requested_gb=24) == 1.0
    assert resolver.logical_gpus_for_memory(requested_gb=1e-9) == 0.1


def test_exclusive_gpu_resolver_reserves_one_whole_gpu() -> None:
    resolver = ExclusiveGpuAllocationResolver()
    assert resolver.logical_gpus_for_memory(requested_gb=8) == 1.0
    assert resolver.logical_gpus_for_memory(requested_gb=16) == 1.0
    with pytest.raises(ValueError, match="requested_gb"):
        resolver.logical_gpus_for_memory(requested_gb=0)


def test_gpu_allocation_resolvers_reject_invalid_capacity_parameters() -> None:
    with pytest.raises(ValueError, match="device_index"):
        NvmlGpuAllocationResolver(device_index=-1)

    with pytest.raises(ValueError, match="device_total_gb"):
        FixedGpuCapacityResolver(device_total_gb=-1)


def test_gpu_memory_uses_custom_allocation_resolver() -> None:
    resolver = RecordingGpuAllocationResolver(logical_gpus=0.4)
    stage = ProbeStage(resources=StageResources(gpu_memory_gb=18))

    kwargs = RayDataStageAdapter(stage, gpu_allocation_resolver=resolver).resource_kwargs()

    assert kwargs["num_gpus"] == 0.4
    assert resolver.requests == [18]


def test_executor_keeps_injected_gpu_allocation_resolver() -> None:
    resolver = RecordingGpuAllocationResolver(logical_gpus=0.5)

    executor = RayDataExecutor(gpu_allocation_resolver=resolver)

    assert executor.gpu_allocation_resolver is resolver


def test_explicit_gpu_share_does_not_call_allocation_resolver() -> None:
    resolver = RecordingGpuAllocationResolver(logical_gpus=0.4)
    stage = ProbeStage(resources=StageResources(gpus=0.25))

    kwargs = RayDataStageAdapter(stage, gpu_allocation_resolver=resolver).resource_kwargs()

    assert kwargs["num_gpus"] == 0.25
    assert resolver.requests == []


def test_gpu_memory_rejects_request_larger_than_fixed_device_capacity() -> None:
    stage = ProbeStage(resources=StageResources(gpu_memory_gb=32))
    adapter = RayDataStageAdapter(
        stage,
        gpu_allocation_resolver=FixedGpuCapacityResolver(device_total_gb=24),
    )

    with pytest.raises(ConfigurationError, match="exceeds single-GPU capacity"):
        adapter.resource_kwargs()


def test_gpu_memory_and_explicit_gpu_share_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        StageResources(gpus=0.5, gpu_memory_gb=10)


def test_nvml_resolver_reads_visible_gpu_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    class FakeNvml:
        def nvmlInit(self) -> None:
            calls.append("init")

        def nvmlDeviceGetHandleByIndex(self, index: int) -> object:
            calls.append(index)
            return "gpu-0"

        def nvmlDeviceGetMemoryInfo(self, handle: object) -> SimpleNamespace:
            calls.append(handle)
            return SimpleNamespace(total=80 * 1024**3)

        def nvmlShutdown(self) -> None:
            calls.append("shutdown")

    monkeypatch.setattr(
        "recipe.executor.ray_data.gpu_allocation.importlib.import_module",
        lambda _: FakeNvml(),
    )

    assert NvmlGpuAllocationResolver().logical_gpus_for_memory(requested_gb=20) == 0.3
    assert calls == ["init", 0, "gpu-0", "shutdown"]


def test_nvml_shutdown_error_does_not_mask_probe_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeNvml:
        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, index: int) -> object:
            return index

        def nvmlDeviceGetMemoryInfo(self, handle: object) -> SimpleNamespace:
            raise RuntimeError(f"probe failed for {handle}")

        def nvmlShutdown(self) -> None:
            raise RuntimeError("shutdown failed")

    monkeypatch.setattr(
        "recipe.executor.ray_data.gpu_allocation.importlib.import_module",
        lambda _: FakeNvml(),
    )

    with pytest.raises(ConfigurationError, match="could not detect visible GPU") as error_info:
        NvmlGpuAllocationResolver().logical_gpus_for_memory(requested_gb=20)

    assert isinstance(error_info.value.__cause__, RuntimeError)
    assert str(error_info.value.__cause__) == "probe failed for 0"


def test_nvml_resolver_requires_nvml_or_explicit_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_nvml(_: str) -> object:
        raise ModuleNotFoundError("pynvml")

    monkeypatch.setattr(
        "recipe.executor.ray_data.gpu_allocation.importlib.import_module",
        missing_nvml,
    )

    with pytest.raises(ConfigurationError, match="inject another GPU allocation resolver"):
        NvmlGpuAllocationResolver().logical_gpus_for_memory(requested_gb=20)


def test_actor_initializes_stage_once_and_supports_zero_one_many_outputs() -> None:
    for output_count in (0, 1, 3):
        stage = StatefulProbeStage(outputs=output_count)
        actor_type = create_stage_actor(
            stage,
            failure_policy=FailurePolicy(max_attempts=1),
            run_id="run-1",
        )

        actor = actor_type()
        first = actor({"item": [ProbeTask(task_id="input", value=10)]})
        second = actor({"item": [ProbeTask(task_id="input", value=10)]})

        expected = [
            ProbeTask(task_id=f"input:{index}", value=10 + index) for index in range(output_count)
        ]
        assert first == {"item": expected}
        assert second == {"item": expected}
        assert stage.setup_on_node_calls == 1
        assert stage.setup_calls == 1


def test_task_supports_zero_one_many_outputs_without_worker_setup() -> None:
    for output_count in (0, 1, 3):
        stage = ProbeStage(outputs=output_count)
        task = create_stage_task(
            stage,
            failure_policy=FailurePolicy(max_attempts=1),
            run_id="run-1",
        )

        result = task({"item": [ProbeTask(task_id="input", value=10)]})

        expected = [
            ProbeTask(task_id=f"input:{index}", value=10 + index) for index in range(output_count)
        ]
        assert result == {"item": expected}


@pytest.mark.parametrize("use_actor", [False, True])
def test_task_and_actor_preserve_failure_and_skip_sentinels(use_actor: bool) -> None:
    stage = StatefulProbeStage() if use_actor else ProbeStage()
    failed = FailedTask(
        task_id="failed",
        stage_name="previous",
        episode_uids=(),
        category=FailureCategory.UNKNOWN,
        action=FailureAction.TERMINATE,
        error_type="RuntimeError",
        message="failed",
        attempts=1,
    )
    skipped = SkippedTask(
        task_id="skipped",
        stage_name="previous",
        episode_uids=(),
        reason="skipped",
    )
    policy = FailurePolicy(max_attempts=1)
    stage_callable: Callable[[dict[str, Any]], dict[str, list[object]]]
    if use_actor:
        stage_callable = create_stage_actor(stage, failure_policy=policy, run_id="run-1")()
    else:
        stage_callable = create_stage_task(stage, failure_policy=policy, run_id="run-1")

    result = stage_callable({"item": [failed, ProbeTask(task_id="ok", value=1), skipped]})

    assert result == {"item": [ProbeTask(task_id="ok:0", value=1), failed, skipped]}
    assert stage.process_calls == 1


def test_transient_failure_retries_only_for_safe_stage() -> None:
    stage = ProbeStage(fail_times=1)
    sleeps: list[float] = []
    adapter = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=2, jitter_ratio=0),
        sleep=sleeps.append,
    )

    result = adapter.process_batch([ProbeTask(task_id="input", value=10)])

    assert result.outputs == (ProbeTask(task_id="input:0", value=10),)
    assert result.failures == ()
    assert stage.process_calls == 2
    assert sleeps == [1.0]


def test_non_idempotent_failure_is_not_retried_and_becomes_failed_task() -> None:
    stage = ProbeStage(fail_times=1, idempotent=False, allows_retry=False)
    adapter = StageAdapter(stage, run_id="run-1", sleep=lambda _: None)

    result = adapter.process_batch([ProbeTask(task_id="input", value=10)])

    assert result.outputs == ()
    assert len(result.failures) == 1
    failed = result.failures[0]
    assert failed.task_id == "input"
    assert failed.stage_name == "probe"
    assert failed.category is FailureCategory.TRANSIENT_IO
    assert failed.action is FailureAction.TERMINATE
    assert failed.attempts == 1
    assert failed.run_id == "run-1"
    assert stage.process_calls == 1


def test_source_stage_failure_terminates_instead_of_emitting_failed_task() -> None:
    stage = ProbeStage(
        role=StageRole.SOURCE,
        fail_times=1,
        idempotent=False,
        allows_retry=False,
    )

    with pytest.raises(ExecutionError, match="temporary failure"):
        StageAdapter(stage).process_batch([ProbeTask(task_id="root", value=0)])


def test_failure_and_skip_sentinels_bypass_later_business_stage() -> None:
    stage = ProbeStage()
    failed = FailedTask(
        task_id="failed",
        stage_name="previous",
        episode_uids=(),
        category=FailureCategory.UNKNOWN,
        action=FailureAction.TERMINATE,
        error_type="RuntimeError",
        message="failed",
        attempts=1,
    )
    skipped = SkippedTask(
        task_id="skipped",
        stage_name="previous",
        episode_uids=(),
        reason="skipped",
    )

    result = StageAdapter(stage).process_batch([failed, ProbeTask(task_id="ok", value=1), skipped])

    assert result.outputs == (ProbeTask(task_id="ok:0", value=1),)
    assert result.failures == (failed,)
    assert result.skipped == (skipped,)
    assert stage.process_calls == 1


def test_task_max_calls_records_worker_identity_and_recycle_reason(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import json
    import logging

    from recipe.executor.ray_data import adapter as adapter_module

    stage = ProbeStage()
    task = create_stage_task(
        stage,
        failure_policy=FailurePolicy(),
        run_id="run-1",
        task_max_calls=2,
    )
    monkeypatch.setattr(adapter_module, "_ray_worker_identity", lambda: "worker-1")
    adapter_module._TASK_WORKER_CALLS.clear()

    with caplog.at_level(logging.INFO, logger="recipe.executor.ray_data.adapter"):
        task({"item": [ProbeTask("task-1", 1)]})
        task({"item": [ProbeTask("task-2", 2)]})

    events = [json.loads(record.message) for record in caplog.records]
    assert [event["event"] for event in events] == [
        "task_worker_started",
        "worker_recycled",
    ]
    assert events[-1] == {
        "completed_calls": 2,
        "event": "worker_recycled",
        "pid": events[-1]["pid"],
        "reason": "task_max_calls",
        "run_id": "run-1",
        "stage_name": "probe",
        "worker_id": "worker-1",
    }


@dataclass(frozen=True, slots=True)
class ContextEcho:
    task_id: str
    context: CorrelationContext | None


class ContextEchoStage(Stage[ProbeTask, ContextEcho]):
    def __init__(self) -> None:
        super().__init__(name="context_echo", role=StageRole.PROCESSOR)

    def process(self, task: ProbeTask) -> ContextEcho:
        return ContextEcho(task_id=task.task_id, context=current_correlation_context())


@pytest.mark.parametrize("use_actor", [False, True])
def test_ray_callable_restores_explicit_serialized_worker_context(
    monkeypatch: pytest.MonkeyPatch,
    use_actor: bool,
) -> None:
    monkeypatch.setattr(
        adapter_module,
        "_ray_execution_identity",
        lambda: ("node-1", "worker-1", "actor-1" if use_actor else None),
    )
    stage = ContextEchoStage()
    if use_actor:
        callable_ = create_stage_actor(
            stage,
            failure_policy=FailurePolicy(),
            run_id="run-1",
            flow_generation=3,
        )()
    else:
        callable_ = create_stage_task(
            stage,
            failure_policy=FailurePolicy(),
            run_id="run-1",
            flow_generation=3,
        )
    ambient = CorrelationContext(
        run_id="unrelated-driver-run",
        segment_name="must-not-cross-worker-boundary",
    )

    with bind_log_context(ambient):
        result = callable_({"item": [ProbeTask("task-1", 1)]})
        assert current_correlation_context() == ambient

    assert result == {
        "item": [
            ContextEcho(
                task_id="task-1",
                context=CorrelationContext(
                    run_id="run-1",
                    stage_name="context_echo",
                    task_id="task-1",
                    attempt=1,
                    flow_generation=3,
                    node_id="node-1",
                    worker_id="worker-1",
                    actor_id="actor-1" if use_actor else None,
                ),
            )
        ]
    }
    assert current_correlation_context() is None


def test_ray_worker_context_payload_round_trips_through_cloudpickle() -> None:
    payload = adapter_module._serialized_worker_context(
        run_id="run-1",
        stage_name="decode",
        flow_generation=4,
    )
    restored = cloudpickle.loads(cloudpickle.dumps(payload))

    assert (
        restored
        == CorrelationContext(
            run_id="run-1",
            stage_name="decode",
            flow_generation=4,
        ).to_dict()
    )


def test_metric_transport_survives_fused_children_without_entering_business_stage() -> None:
    first = ProbeStage(outputs=1)
    first.name = "first"
    second = ProbeStage(outputs=1)
    second.name = "second"
    group = ExecutionGroup(
        index=0,
        segment_index=0,
        stage_indexes=(0, 1),
        stages=(first, second),
    )
    task = create_stage_task(
        group,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-metrics",
        metrics_enabled=True,
        physical_group_name=group.name,
    )

    result = task({"item": [ProbeTask("input", 1)]})
    business, batches, issues = adapter_module._split_stage_transport(
        result["item"],
        enabled=True,
    )

    assert business == [ProbeTask("input:0:0", 1)]
    assert [batch.logical_stage_name for batch in batches] == ["first", "second"]
    assert {batch.physical_group_name for batch in batches} == {"fusion[first+second]"}
    assert first.process_calls == second.process_calls == 1
    assert issues == set()
    assert len(result["item"]) == 1


@pytest.mark.parametrize("terminal", [False, True])
def test_fused_actor_work_reuses_media_then_accepts_next_call_while_cleanup_pending(
    tmp_path,
    monkeypatch,
    terminal,
) -> None:
    from tests.unit.common.media.test_accessor import _episode, _local_source

    from recipe.common.media import MediaAccessor
    from recipe.common.media.work import WorkMediaBinding, WorkMediaFileStore
    from recipe.common.storage import StoreSet

    ref, source = _local_source(tmp_path)
    binding = WorkMediaBinding(tmp_path / "scratch", 2)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source}),
        files=WorkMediaFileStore(binding, tmp_path / "fallback", node_id="node"),
    )
    episode = _episode(ref)
    tasks, paths = [], []

    def read():
        with accessor.acquire(episode, "observation.images.left_wrist") as lease:
            paths.append(lease.path)
            assert lease.path.read_bytes() == b"compressed-video"
            assert binding.current is not None
            assert not (binding.current.directory() / ".work-closed.json").exists()

    class MediaProbe(ProbeStage):
        def process(self, task):
            read()
            return task

    children = (MediaProbe(), MediaProbe())
    for child in children:
        child.work_scope_factories = (binding.scope,)
    group = ExecutionGroup(0, 0, (0, 1), children)
    monkeypatch.setattr(
        adapter_module,
        "submit_work_cleanup",
        lambda task, _: (tasks.append(task), "accepted")[1],
    )

    def transform(task):
        read()
        return task

    actor = create_stage_actor(
        group,
        failure_policy=FailurePolicy(),
        run_id="run",
        terminal_transform=transform if terminal else None,
    )()
    for index in range(2):
        result = actor({"item": [ProbeTask(str(index), index)]})
        if terminal:
            iterator = iter(result)
            next(iterator)
            assert len(tasks) == index, "yielded output still owns its live Work"
            list(iterator)
        assert len(tasks) == index + 1
    stride = 3 if terminal else 2
    assert len(set(paths[:stride])) == 1
    assert len(set(paths[stride:])) == 1
    assert paths[0] != paths[stride]
    assert all(path.is_file() for path in paths), "computation must not wait for unlink"
    assert tasks[0].task_id != tasks[1].task_id


def test_terminal_generator_close_seals_work_after_consumer_stops(tmp_path, monkeypatch):
    from recipe.common.media.work import WorkMediaBinding

    binding = WorkMediaBinding(tmp_path / "scratch", 1)
    tasks = []
    stage = ProbeStage()
    stage.work_scope_factories = (binding.scope,)
    monkeypatch.setattr(
        adapter_module, "submit_work_cleanup", lambda t, _: tasks.append(t) or "accepted"
    )

    def transform(task):
        assert binding.current is not None
        (binding.current.directory() / "temporary").write_bytes(b"media")
        return task

    actor = create_stage_actor(
        stage,
        failure_policy=FailurePolicy(),
        run_id="run",
        terminal_transform=transform,
    )()
    iterator = actor({"item": [ProbeTask("one", 1), ProbeTask("two", 2)]})
    next(iterator)
    assert tasks == []
    iterator.close()
    assert len(tasks) == 1
    assert (tmp_path / "scratch/run/media" / tasks[0].task_id / ".work-closed.json").is_file()


def test_metrics_travel_with_business_row_across_stages() -> None:
    first = ProbeStage(outputs=1)
    first.name = "first"
    second = ProbeStage(outputs=1)
    second.name = "second"
    first_task = create_stage_task(
        first,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-metrics",
        metrics_enabled=True,
    )
    second_task = create_stage_task(
        second,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-metrics",
        metrics_enabled=True,
    )

    first_result = first_task({"item": [ProbeTask("input", 1)]})
    assert len(first_result["item"]) == 1
    second_result = second_task(first_result)
    assert len(second_result["item"]) == 1
    business, batches, issues = adapter_module._split_stage_transport(
        second_result["item"], enabled=True
    )

    assert business == [ProbeTask("input:0:0", 1)]
    assert [batch.logical_stage_name for batch in batches] == ["first", "second"]
    assert issues == set()


def test_metric_envelope_preserves_fanout_rows() -> None:
    stage = ProbeStage(outputs=2)
    result = create_stage_task(
        stage,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-fanout",
        metrics_enabled=True,
    )({"item": [ProbeTask("input", 1)]})

    assert len(result["item"]) == 2
    business, batches, issues = adapter_module._split_stage_transport(result["item"], enabled=True)
    assert business == [ProbeTask("input:0", 1), ProbeTask("input:1", 2)]
    assert len(batches) == 1
    assert issues == set()


def test_control_only_ray_batch_does_not_create_empty_downstream_metric_batch() -> None:
    first = ProbeStage(outputs=0)
    first.name = "first"
    second = ProbeStage(outputs=1)
    second.name = "second"
    first_task = create_stage_task(
        first,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-metrics",
        metrics_enabled=True,
    )
    second_task = create_stage_task(
        second,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-metrics",
        metrics_enabled=True,
    )
    first_result = first_task({"item": [ProbeTask("input", 1)]})
    carrier = next(
        item for item in first_result["item"] if type(item) is adapter_module._StageTransport
    )

    second_result = second_task({"item": [carrier]})
    business, batches, issues = adapter_module._split_stage_transport(
        second_result["item"], enabled=True
    )

    assert business == []
    assert [batch.logical_stage_name for batch in batches] == ["first"]
    assert second.process_calls == 0
    assert issues == set()


def test_metric_transport_keeps_zero_output_chain_observable() -> None:
    empty = ProbeStage(outputs=0)
    empty.name = "empty"
    downstream = ProbeStage(outputs=1)
    downstream.name = "downstream"
    group = ExecutionGroup(0, 0, (0, 1), (empty, downstream))
    task = create_stage_task(
        group,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-empty",
        metrics_enabled=True,
    )

    result = task({"item": [ProbeTask("input", 1)]})
    business, batches, _ = adapter_module._split_stage_transport(
        result["item"],
        enabled=True,
    )

    assert business == []
    assert [batch.logical_stage_name for batch in batches] == ["empty", "downstream"]
    assert downstream.process_calls == 0
    assert batches[1].input_count == 0


def test_malformed_metric_transport_is_bounded_and_visible() -> None:
    malformed = object.__new__(adapter_module._StageTransport)
    object.__setattr__(malformed, "item", None)
    object.__setattr__(malformed, "has_item", False)
    object.__setattr__(malformed, "batches", ("not-a-batch",))
    object.__setattr__(malformed, "issues", ())
    object.__setattr__(malformed, "schema_version", "ray-stage-transport/v1")
    stage = ProbeStage()
    task = create_stage_task(
        stage,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-malformed",
        metrics_enabled=True,
    )

    result = task({"item": [malformed, ProbeTask("input", 1)]})
    business, batches, issues = adapter_module._split_stage_transport(
        result["item"],
        enabled=True,
    )

    assert business == [ProbeTask("input:0", 1)]
    assert len(batches) == 1
    assert issues == {"malformed_transport"}


def test_terminal_collection_unwraps_transport_for_counts_and_consumers() -> None:
    stage = ProbeStage()
    task = create_stage_task(
        stage,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-terminal",
        metrics_enabled=True,
    )
    rows = tuple({"item": item} for item in task({"item": [ProbeTask("input", 1)]})["item"])

    class Rows:
        def iter_rows(self) -> object:
            return iter(rows)

    observed: list[object] = []
    accumulator = StageMetricAccumulator()
    result = RayDataExecutor._collect(
        cast(Dataset, Rows()),
        run_id="run-terminal",
        stage_names=("probe",),
        max_attempts=1,
        terminal_event_consumer=observed.append,
        metric_accumulator=accumulator,
    )

    assert observed == [ProbeTask("input:0", 1)]
    assert result.output_count == 1
    assert result.failure_count == result.skipped_count == 0
    assert result.stage_metrics is not None
    assert [stage.logical_stage_name for stage in result.stage_metrics.stages] == ["probe"]


def test_fanout_carries_upstream_metrics_on_exactly_one_branch() -> None:
    first = ProbeStage(outputs=2)
    first.name = "fanout"
    second = ProbeStage()
    second.name = "downstream"
    first_task = create_stage_task(
        first, failure_policy=FailurePolicy(max_attempts=1), run_id="fanout", metrics_enabled=True
    )
    second_task = create_stage_task(
        second, failure_policy=FailurePolicy(max_attempts=1), run_id="fanout", metrics_enabled=True
    )
    outputs = first_task({"item": [ProbeTask("input", 1)]})["item"]
    assert len(outputs) == 2
    downstream = [second_task({"item": [item]})["item"] for item in outputs]
    accumulator = StageMetricAccumulator()
    business = []
    for items in downstream:
        tasks, batches, issues = adapter_module._split_stage_transport(items, enabled=True)
        business.extend(tasks)
        assert not issues
        for batch in batches:
            accumulator.record(batch)
    summaries = {s.logical_stage_name: s for s in accumulator.snapshot().stages}
    assert len(business) == 2
    assert summaries["fanout"].batch_count == 1
    assert summaries["fanout"].attempt_count == 1
    assert summaries["downstream"].batch_count == 2
    assert summaries["downstream"].attempt_count == 2


def test_transport_preserves_business_payload_when_metrics_are_malformed() -> None:
    malformed = object.__new__(adapter_module._StageTransport)
    object.__setattr__(malformed, "item", ProbeTask("input", 1))
    object.__setattr__(malformed, "has_item", True)
    object.__setattr__(malformed, "batches", ("not-a-batch",))
    object.__setattr__(malformed, "issues", ())
    object.__setattr__(malformed, "schema_version", "ray-stage-transport/v1")
    business, batches, issues = adapter_module._split_stage_transport([malformed], enabled=True)
    assert business == [ProbeTask("input", 1)]
    assert batches == ()
    assert issues == {"malformed_transport"}
    with pytest.raises(ContractError, match="metric collection"):
        task = create_stage_task(
            ProbeStage(), failure_policy=FailurePolicy(max_attempts=1), run_id="disabled"
        )
        task({"item": [malformed]})


def test_immediate_terminal_consumption_closes_numpy_iterator_on_consumer_failure() -> None:
    import numpy as np

    closed = []

    class Rows:
        def iter_batches(self, **kwargs: object) -> object:
            assert kwargs == {
                "batch_size": 1,
                "batch_format": "numpy",
                "prefetch_batches": 0,
            }

            def batches() -> object:
                try:
                    yield {"item": np.array([ProbeTask("input", 1)], dtype=object)}
                finally:
                    closed.append(True)

            return batches()

    def fail(item: object) -> None:
        assert item == ProbeTask("input", 1)
        raise ValueError("consumer failed")

    with pytest.raises(ValueError, match="consumer failed"):
        RayDataExecutor._collect(
            cast(Dataset, Rows()),
            run_id="consumer-failure",
            stage_names=("probe",),
            max_attempts=1,
            terminal_event_consumer=fail,
            materialize_terminal=False,
            immediate_terminal=True,
        )
    assert closed == [True]


@pytest.mark.parametrize("stage_count", [4, 10])
def test_unfused_metric_chain_preserves_business_row_cardinality(stage_count: int) -> None:
    current: list[object] = [ProbeTask("first", 1), ProbeTask("second", 2)]
    for index in range(stage_count):
        stage = ProbeStage(batch_size=2)
        stage.name = f"stage-{index}"
        task = create_stage_task(
            stage,
            failure_policy=FailurePolicy(max_attempts=1),
            run_id="chain",
            metrics_enabled=True,
        )
        current = task({"item": current})["item"]
        assert len(current) == 2
        assert stage.process_calls == 2
    business, batches, issues = adapter_module._split_stage_transport(current, enabled=True)
    assert len(business) == 2
    assert len(batches) == stage_count
    assert {batch.logical_stage_name for batch in batches} == {
        f"stage-{index}" for index in range(stage_count)
    }
    assert all(batch.attempt_count == 2 for batch in batches)
    assert issues == set()
