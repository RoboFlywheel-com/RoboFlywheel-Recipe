from __future__ import annotations

# ruff: noqa: E402, I001

import json
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core import FailurePolicy
from recipe.common.core.pipeline import Pipeline
from recipe.executor import RayDataExecutionProfile, RayDiagnosticsMode, StageFlowOverride
from recipe.executor.ray_data import RayDataExecutor
from recipe.executor.ray_data import diagnostics
from recipe.govern.stages import Stage, StageRole
from recipe.govern.stages.operators import OperatorProperties

_MIB = 1024 * 1024


@pytest.fixture(scope="module", autouse=True)
def local_ray_cluster() -> Iterator[None]:
    ray_temp_dir = tempfile.mkdtemp(prefix="rfc-backpressure-ray-", dir="/tmp")
    ray.init(
        address="local",
        num_cpus=4,
        object_store_memory=96 * _MIB,
        include_dashboard=False,
        _temp_dir=ray_temp_dir,
    )
    try:
        yield
    finally:
        ray.shutdown()
        shutil.rmtree(ray_temp_dir, ignore_errors=True)


def _structured_events(
    caplog: pytest.LogCaptureFixture, event_name: str
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for record in caplog.records:
        try:
            payload = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        if payload.get("event") == event_name:
            events.append(payload)
    return events


def _create_backlog_tracker():
    @ray.remote(num_cpus=0)
    class BacklogTracker:
        def __init__(self) -> None:
            self.produced = 0
            self.consumed = 0
            self.max_backlog = 0

        def record_produced(self) -> None:
            self.produced += 1
            self.max_backlog = max(self.max_backlog, self.produced - self.consumed)

        def record_consumed(self) -> None:
            self.consumed += 1

        def snapshot(self) -> dict[str, int]:
            return {
                "produced": self.produced,
                "consumed": self.consumed,
                "max_backlog": self.max_backlog,
            }

    return BacklogTracker.remote()


@pytest.mark.parametrize("admitted", [False, True], ids=["eager", "admitted"])
def test_real_ray_downstream_backpressure_bounds_producer_and_is_not_oom(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    admitted: bool,
) -> None:
    tracker = _create_backlog_tracker()

    @dataclass(frozen=True, slots=True)
    class SourceTask:
        task_id: str

    @dataclass(frozen=True, slots=True)
    class ProducedTask:
        task_id: str
        payload: bytes

    @dataclass(frozen=True, slots=True)
    class FinalTask:
        task_id: str

    class FastProducer(Stage[SourceTask, ProducedTask]):
        def __init__(self) -> None:
            super().__init__(name="fast-producer", role=StageRole.SOURCE, batch_size=1)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )

        def process(self, task: SourceTask) -> ProducedTask:
            payload = task.task_id.encode().ljust(_MIB, b"x")
            ray.get(tracker.record_produced.remote())
            return ProducedTask(task.task_id, payload)

    class SlowConsumer(Stage[ProducedTask, FinalTask]):
        def __init__(self) -> None:
            super().__init__(name="slow-consumer", role=StageRole.SINK, batch_size=1)
            self.properties = OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )

        def process(self, task: ProducedTask) -> FinalTask:
            ray.get(tracker.record_consumed.remote())
            time.sleep(0.08)
            return FinalTask(task.task_id)

    context = ray.data.DataContext.get_current()
    from ray.data._internal.execution.backpressure_policy import (
        downstream_capacity_backpressure_policy,
    )

    policy_class = downstream_capacity_backpressure_policy.DownstreamCapacityBackpressurePolicy
    monkeypatch.setattr(context, "op_resource_reservation_enabled", True)
    monkeypatch.setattr(context, "downstream_capacity_backpressure_ratio", 0.5)
    monkeypatch.setattr(policy_class, "OBJECT_STORE_BUDGET_UTIL_THRESHOLD", 0.0)
    tasks = tuple(SourceTask(f"task-{index:02d}") for index in range(32))
    profile = RayDataExecutionProfile(
        diagnostics_mode=RayDiagnosticsMode.SCHEDULER_REQUIRED,
        stage_overrides={
            "fast-producer": StageFlowOverride(task_pool_max_workers=4),
            "slow-consumer": StageFlowOverride(task_pool_max_workers=1),
        },
    )

    with caplog.at_level("DEBUG", logger=diagnostics.__name__):
        executor = RayDataExecutor(ray_data_profile=profile, enable_auto_fusion=False)
        stages = (FastProducer(), SlowConsumer())
        observed = []
        if admitted:
            result = executor.execute_task_stream(
                Pipeline(name="admitted-backpressure", stages=stages),
                tasks=tasks,
                failure_policy=FailurePolicy(max_attempts=1),
                run_id="run-backpressure",
                terminal_event_consumer=observed.append,
                task_identity=lambda task: task.task_id,
                task_uids=lambda task: (task.task_id,),
            )
        else:
            result = executor._execute_stages(
                stages=stages,
                groups=None,
                failure_policy=FailurePolicy(max_attempts=1),
                initial_tasks=tasks,
                run_id="run-backpressure",
                checkpoint_enabled=False,
            )
            observed.extend(result.outputs)

    snapshot = ray.get(tracker.snapshot.remote())
    backpressure_events = _structured_events(caplog, "backpressure_state_changed")
    blocked_events = [event for event in backpressure_events if event["state"] == "blocked"]
    resource_events = _structured_events(caplog, "resource_admission_blocked")
    resource_blocked_events = [event for event in resource_events if event["state"] == "blocked"]

    assert result.failures == ()
    assert result.skipped == ()
    assert result.output_count == len(tasks)
    assert {output.task_id for output in observed} == {task.task_id for task in tasks}
    assert snapshot["produced"] == len(tasks)
    assert snapshot["consumed"] == len(tasks)
    assert snapshot["max_backlog"] <= 8
    assert blocked_events
    assert all(event["policy"] == "DownstreamCapacity" for event in blocked_events)
    assert all(event["output_pressure"] > event["configured_ratio"] for event in blocked_events)
    assert resource_blocked_events
    assert all(event["policy"] == "ResourceBudget" for event in resource_blocked_events)
    assert _structured_events(caplog, "oom_pressure_opened") == []
