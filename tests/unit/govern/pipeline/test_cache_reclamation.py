from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.pipeline.cache_reclamation import EpisodeCacheCandidates
from recipe.govern.stages.lerobot_format import LeRobotV21Format


def candidates(tmp_path: Path):
    write_lerobot_dataset(tmp_path, episode_count=1, video_key="camera")
    dataset_format = LeRobotV21Format(tmp_path)
    info = dataset_format.load_info()
    manifest = DatasetManifest(
        "lerobot_v21", "oss://bucket/dataset", "oss://bucket/dataset/meta/episodes.jsonl"
    )
    result = object.__new__(EpisodeCacheCandidates)
    result._datasets = {manifest.dataset_uri: (tmp_path, dataset_format, info, ("camera",))}
    return result, manifest


def ref(manifest: DatasetManifest, index: int) -> EpisodeRef:
    return EpisodeRef.from_source(
        SourceRef(
            manifest.format_name,
            manifest.dataset_uri,
            str(index),
            index,
            f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet",
        )
    )


def test_task_description_preserves_contiguous_and_sparse_ranges(tmp_path: Path) -> None:
    candidate, manifest = candidates(tmp_path)
    task = EpisodeRefTask.from_refs(ref(manifest, index) for index in (0, 1, 2, 1000, 1003))
    result = candidate.for_task(task, manifest)
    assert result is not None
    assert result.index_ranges == ((0, 3), (1000, 1001), (1003, 1004))
    assert result.task_id == task.task_id and result.root == str(tmp_path)
    assert len(tuple(result.iter_paths())) == 10
    assert tuple(result.iter_paths())[-1] == "videos/chunk-001/camera/episode_001003.mp4"


@pytest.mark.parametrize(
    "change",
    (
        {"dataset_uri": "oss://bucket/other"},
        {"source_order": 3},
        {"data_path": "data/shared.parquet"},
        {"episode_key": "nonstandard"},
    ),
)
def test_source_ownership_or_template_mismatch_never_generates_work(tmp_path: Path, change) -> None:
    candidate, manifest = candidates(tmp_path)
    source = replace(ref(manifest, 0).source_ref, **change)
    task = EpisodeRefTask.from_refs((EpisodeRef.from_source(source),))
    assert candidate.for_task(task, manifest) is None
