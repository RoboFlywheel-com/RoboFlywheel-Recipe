"""Exercise dynamic context transport and independent completion on real Ray."""

from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import pytest

from recipe.common.core import Episode, EpisodeRef, SourceRef
from recipe.common.core.errors import FailurePolicy
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import EpisodeTask
from recipe.executor.cluster import ClusterClient
from recipe.executor.ray_data import RayDataExecutor
from recipe.executor.ray_data.dataset_admission import compute_task_coverage
from recipe.executor.ray_data.dynamic_stream import (
    GENERATION_SEALED,
    WAIT,
    BackendTaskContext,
    BackendTaskEnvelope,
    DynamicDatasetSealed,
)
from recipe.govern.pipeline import Pipeline

pytestmark = pytest.mark.ray


class _PreparedMarker(Stage):
    def __init__(self):
        super().__init__(name="prepared_marker", role=StageRole.SINK)
        self.marker = "unprepared"

    def process(self, task):
        task.episodes[0].metadata["marker"] = self.marker
        return task


class _SourceStage(Stage):
    def __init__(self):
        super().__init__(name="dynamic_source", role=StageRole.SOURCE)

    def process(self, task):
        return task


@dataclass(frozen=True)
class _MarkerView:
    marker: str
    stage_name: str = "prepared_marker"

    def bind(self, stage):
        result = copy(stage)
        result.marker = self.marker
        return result


def _task(key: str) -> EpisodeTask:
    ref = EpisodeRef.from_source(
        SourceRef(format_name="test", dataset_uri=f"file:///{key}", episode_key="0", source_order=0)
    )
    return EpisodeTask.from_episodes((Episode(ref=ref),))


def test_dynamic_dataset_completion_opens_next_input_in_same_graph(tmp_path: Path) -> None:
    class Source:
        def __init__(self):
            self.events = deque()
            self.waker = None
            self.closed = False

        def append(self, key, digest):
            self.events.extend(
                (
                    BackendTaskEnvelope(
                        _task(key),
                        BackendTaskContext(
                            key, digest, "generation", f"lease-{key}", (_MarkerView(key),)
                        ),
                    ),
                    DynamicDatasetSealed(key, digest),
                )
            )
            if self.waker:
                self.waker()

        def poll(self):
            if self.events:
                return self.events.popleft()
            return GENERATION_SEALED if self.closed else WAIT

        def set_waker(self, callback):
            self.waker = callback

    class RecordingExecutor(RayDataExecutor):
        graphs = 0

        def _execute_stages(self, *args, **kwargs):
            self.graphs += 1
            return super()._execute_stages(*args, **kwargs)

    source = Source()
    source.append("z", "a" * 64)
    completed, received = [], []
    executor = RecordingExecutor(
        driver_scratch_root=tmp_path / "scratch", collect_stage_metrics=True
    )
    template = _PreparedMarker()
    pipeline = Pipeline.from_stages((_SourceStage(), template), name="dynamic")

    def complete(key):
        completed.append(key)
        if key == "z":
            assert not source.closed
            assert executor.graphs == 1
            # B does not exist until A is durably acknowledged by its callback.
            source.append("a", "b" * 64)
        else:
            source.closed = True
            if source.waker:
                source.waker()

    def consume(envelope):
        assert isinstance(envelope, BackendTaskEnvelope)
        assert envelope.item.episodes[0].metadata["marker"] == envelope.context.dataset_id
        received.append(envelope.context.dataset_id)

    def validate(context):
        assert context.generation == "generation"
        assert context.lease_id == f"lease-{context.dataset_id}"
        assert context.binding_digest == ("a" if context.dataset_id == "z" else "b") * 64

    with ClusterClient(num_cpus=2):
        result = executor.execute_dynamic_task_stream(
            pipeline,
            source=source,
            failure_policy=FailurePolicy(),
            run_id="dynamic-ray",
            terminal_event_consumer=consume,
            task_identity=lambda task: task.task_id,
            task_uids=lambda task: tuple(episode.episode_uid for episode in task.episodes),
            validate_context=validate,
            terminal_task_identity=lambda task: task.task_id,
            terminal_task_coverage=lambda task: compute_task_coverage(
                tuple(episode.episode_uid for episode in task.episodes)
            ),
            dataset_completion_consumer=complete,
        )
    assert received == completed == ["z", "a"]
    assert executor.graphs == 1
    assert template.marker == "unprepared"
    assert result.output_count == 2 and result.failure_count == 0
    assert result.stage_metrics is not None
