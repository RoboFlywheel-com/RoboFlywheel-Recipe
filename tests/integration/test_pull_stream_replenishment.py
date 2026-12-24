"""Verify ordinary Task refill through both Ray Data source entry points."""

# ruff: noqa: E402

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ray = pytest.importorskip("ray")

from recipe.common.core import EpisodeRef, EpisodeRefTask, FailurePolicy, SourceRef
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.stage import Stage, StageRole
from recipe.executor import ActorPoolProfile, RayDataExecutionProfile
from recipe.executor.ray_data import RayDataExecutor
from recipe.executor.ray_data.dataset_admission import compute_task_coverage
from recipe.executor.ray_data.dynamic_stream import (
    GENERATION_SEALED,
    BackendTaskContext,
    BackendTaskEnvelope,
    DynamicDatasetSealed,
)

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module")
def cluster():
    with TemporaryDirectory(prefix="rfc-refill-", dir="/tmp") as directory:
        ray.init(
            address="local",
            num_cpus=4,
            object_store_memory=128 * 1024**2,
            include_dashboard=False,
            _temp_dir=directory,
        )
        try:
            yield
        finally:
            ray.shutdown()


@pytest.mark.parametrize("dynamic", [False, True], ids=["frozen", "dynamic"])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("cross_dataset", [False, True], ids=["same-dataset", "cross-dataset"])
def test_two_slots_refill_through_three_stragglers(
    cluster, tmp_path: Path, dynamic: bool, batch_size: int, cross_dataset: bool
):
    @ray.remote(num_cpus=0)
    class Gate:
        def __init__(self):
            self.events = []
            self.started = 0
            self.releases = [asyncio.Event() for _ in range(3)]

        async def process(self, task_id):
            wave, role = divmod(self.started, 3)
            self.started += 1
            self.events.append(("start", task_id, time.monotonic_ns()))
            if wave < len(self.releases) and role == 0:
                await asyncio.wait_for(self.releases[wave].wait(), timeout=45)
            elif wave < len(self.releases) and role == 2:
                self.releases[wave].set()
            self.events.append(("finish", task_id, time.monotonic_ns()))

        def mark_inputs_ready(self):
            return time.monotonic_ns()

        def snapshot(self):
            return self.events

    gate = Gate.remote()

    class Source(Stage):
        def process(self, task):
            return task

    class GatedSink(Stage):
        def setup(self):
            self.gate = gate

        def process(self, task):
            ray.get(self.gate.process.remote(task.task_id))
            return task

    datasets = []
    # Three extra Tasks leave a full ordinary Ray batch available in the last
    # slow window even when another logical Task is already owned by its UDF.
    groups = [(f"d{i:02d}", 1) for i in range(12)] if cross_dataset else [("all", 12)]
    for key, count in groups:
        tasks = [
            EpisodeRefTask.from_refs(
                (EpisodeRef.from_source(SourceRef("test", f"file:///{key}", str(i), i)),)
            )
            for i in range(count)
        ]
        datasets.append((key, tasks))

    def dynamic_events():
        for key, tasks in datasets:
            for task in tasks:
                yield BackendTaskEnvelope(
                    task, BackendTaskContext(key, "a" * 64, "one", task.task_id)
                )
            yield DynamicDatasetSealed(key, "a" * 64)

    class ReadySource:
        def __init__(self):
            self.events = dynamic_events()

        def poll(self):
            return next(self.events, GENERATION_SEALED)

        def set_waker(self, callback):
            pass

    pipeline = Pipeline.from_stages(
        (
            Source(name="source", role=StageRole.SOURCE),
            GatedSink(name="sink", role=StageRole.SINK, batch_size=batch_size),
        ),
        name="refill",
    )
    executor = RayDataExecutor(
        driver_scratch_root=tmp_path,
        ray_data_profile=RayDataExecutionProfile(actor_pool=ActorPoolProfile.fixed(2)),
    )
    received, completed = [], []

    def uids(task):
        return tuple(ref.episode_uid for ref in task.episode_refs)

    kwargs = dict(
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="refill",
        terminal_task_identity=lambda task: task.task_id,
        terminal_task_coverage=lambda task: compute_task_coverage(uids(task)),
        dataset_completion_consumer=completed.append,
    )
    ready_at = ray.get(gate.mark_inputs_ready.remote())
    try:
        if dynamic:
            result = executor.execute_dynamic_task_stream(
                pipeline,
                source=ReadySource(),
                task_identity=lambda task: task.task_id,
                task_uids=uids,
                validate_context=lambda context: None,
                terminal_event_consumer=lambda envelope: received.append(envelope.item),
                **kwargs,
            )
        else:
            result = executor.execute_dataset_pipeline(
                pipeline,
                datasets=datasets,
                checkpoint_enabled=False,
                terminal_event_consumer=received.append,
                **kwargs,
            )
        events = ray.get(gate.snapshot.remote())
    finally:
        ray.kill(gate)

    expected = {task.task_id: task for _, tasks in datasets for task in tasks}
    assert result.output_count == len(expected) and not result.failure_count
    assert Counter(task.task_id for task in received) == Counter(expected.keys())
    assert all(task == expected[task.task_id] for task in received)
    assert sorted(completed) == [dataset for dataset, _ in groups]

    starts = [identity for event, identity, _ in events if event == "start"]
    assert Counter(starts) == Counter(expected.keys())
    dates = {(kind, identity): timestamp for kind, identity, timestamp in events}
    evidence = []
    for index in range(0, 9, 3):
        slow, second, third = starts[index : index + 3]
        assert dates["finish", second] < dates["start", third] < dates["finish", slow]
        evidence.append(
            {
                "task_ids": [slow, second, third],
                "dataset_uris": [
                    expected[t].episode_refs[0].source_ref.dataset_uri
                    for t in (slow, second, third)
                ],
                "ready_to_start_s": [
                    (dates["start", t] - ready_at) / 1e9 for t in (slow, second, third)
                ],
                "overlap_with_slow_s": [
                    (min(dates["finish", slow], dates["finish", t]) - dates["start", t]) / 1e9
                    for t in (second, third)
                ],
                "slot_refill_after_second_s": (dates["start", third] - dates["finish", second])
                / 1e9,
            }
        )
    (tmp_path / "refill.json").write_text(json.dumps(evidence, indent=2))
    assert all(len(set(wave["dataset_uris"])) == (3 if cross_dataset else 1) for wave in evidence)
