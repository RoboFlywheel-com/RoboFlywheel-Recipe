from __future__ import annotations

from pathlib import Path

from tests.collection_fixtures import load_test_collection

from recipe.govern.checkpoint.run import compute_task_source_fingerprint
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.stages.readers import LeRobotReader


def test_task_plan_v2_reopens_both_repository_datasets_independent_of_segments(
    tmp_path: Path,
) -> None:
    reader = LeRobotReader(
        paths=tuple(
            load_test_collection() / name for name in ("lerobot_pusht", "lerobot_sample_dataset")
        )
    )
    frozen = reader.freeze_task_plan()
    small_store = TaskPlanStore(tmp_path / "small", segment_max_bytes=4096)
    large_store = TaskPlanStore(tmp_path / "large", segment_max_bytes=1024 * 1024)

    small = small_store.prepare(frozen, memory_budget_bytes=1)
    large = large_store.prepare(frozen, memory_budget_bytes=1)
    reopened = small_store.open_source()

    assert len(reopened.manifests) == 2
    assert reopened.collection.episode_count == 208
    assert reopened.collection.plan_fingerprint == large.source.collection.plan_fingerprint
    assert compute_task_source_fingerprint(reopened) == compute_task_source_fingerprint(
        large.source
    )
    assert (
        sum(len(tuple(reopened.iter_dataset_tasks(manifest))) for manifest in reopened.manifests)
        == reopened.collection.task_count
    )
    assert small.mode == large.mode == "spill"
