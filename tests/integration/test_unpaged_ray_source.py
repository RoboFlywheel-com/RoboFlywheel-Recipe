# ruff: noqa: E402
from collections.abc import Iterator
from pathlib import Path

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core.errors import FailurePolicy
from recipe.common.core.models import EpisodeRef, SourceRef
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.tasks import EpisodeRefTask
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.stages import Stage, StageRole


class Identity(Stage[EpisodeRefTask, EpisodeRefTask]):
    role = StageRole.SOURCE

    def process(self, task: EpisodeRefTask) -> EpisodeRefTask:
        return task


@pytest.fixture
def local_ray_cluster(tmp_path: Path) -> Iterator[None]:
    ray.init(address="local", num_cpus=1, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


def test_pull_stream_has_no_physical_page_barrier(local_ray_cluster: None) -> None:
    tasks = tuple(
        EpisodeRefTask.from_refs(
            (
                EpisodeRef.from_source(
                    SourceRef(
                        format_name="lerobot_v21",
                        dataset_uri="file:///dataset",
                        episode_key=str(i),
                        source_order=i,
                    )
                ),
            )
        )
        for i in range(70)
    )
    observed = []
    executor = RayDataExecutor()
    result = executor.execute_task_stream(
        Pipeline(
            name="identity",
            stages=(
                Identity(name="source", role=StageRole.SOURCE),
                Identity(name="sink", role=StageRole.SINK),
            ),
        ),
        tasks=tasks,
        failure_policy=FailurePolicy(),
        terminal_event_consumer=observed.append,
        task_identity=lambda item: item.task_id,
        task_uids=lambda item: tuple(ref.episode_uid for ref in item.episode_refs),
    )
    assert result.output_count == 70
    assert {item.task_id for item in observed} == {task.task_id for task in tasks}
