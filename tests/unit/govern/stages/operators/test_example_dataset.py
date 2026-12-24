"""Camera-candidate contract of the ADR 0039 example Dataset-output operator."""

from __future__ import annotations

import json

import pytest
from tests.collection_fixtures import load_test_collection
from tests.stage_fixtures.example_dataset import ExampleDatasetOutputOperator

from recipe.common.core import DatasetOutputKind

_DATA_ROOT = load_test_collection()
_REAL_DATASET_VIDEO_KEYS = {
    "observation.images.head_rgb",
    "observation.images.head_right_rgb",
    "observation.images.left_wrist_rgb",
    "observation.images.right_wrist_rgb",
}


def _media_candidates() -> list[str]:
    descriptor = next(
        item
        for item in ExampleDatasetOutputOperator.DATASET_OUTPUTS
        if item.kind is DatasetOutputKind.MEDIA
    )
    candidates = descriptor.schema["source_feature_candidates"]
    assert isinstance(candidates, list)
    return candidates


def _sample_video_keys(dataset: str) -> set[str]:
    info = json.loads((_DATA_ROOT / dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    return {
        key
        for key, schema in info["features"].items()
        if isinstance(schema, dict) and schema.get("dtype") == "video"
    }


@pytest.mark.parametrize(
    ("video_keys", "expected"),
    [
        ({"observation.image"}, "observation.image"),
        (
            {"observation.images.cam_high", "observation.images.cam_wrist"},
            "observation.images.cam_high",
        ),
        (_REAL_DATASET_VIDEO_KEYS, "observation.images.head_rgb"),
        ({"observation.images.ego"}, "observation.images.ego"),
        (
            {f"observation.images.camera{i}" for i in range(6)},
            "observation.images.camera0",
        ),
        (
            {"observation.images.cam_head_ego_left", "observation.images.cam_head_ego_right"},
            "observation.images.cam_head_ego_left",
        ),
    ],
)
def test_media_candidates_match_exactly_one_source_feature(
    video_keys: set[str],
    expected: str,
) -> None:
    matched = [key for key in _media_candidates() if key in video_keys]

    assert matched == [expected]


def test_media_candidates_match_repository_sample_datasets() -> None:
    expectations = {
        "lerobot_pusht": "observation.image",
        "lerobot_sample_dataset": "observation.images.cam_high",
    }

    for dataset, expected in expectations.items():
        matched = [key for key in _media_candidates() if key in _sample_video_keys(dataset)]
        assert matched == [expected], dataset


@pytest.mark.parametrize(
    "video_key",
    [
        "observation.images.ego",
        "observation.images.camera0",
        "observation.images.cam_head_ego_left",
    ],
)
def test_ego_dataset_output_keeps_source_media_and_derives_fields(tmp_path, video_key) -> None:
    from tests.lerobot_test_data import write_lerobot_dataset

    from recipe.govern.stages.readers import LeRobotReader

    source = tmp_path / "input"
    write_lerobot_dataset(source, episode_count=1, frames_per_episode=2, video_key=video_key)
    reader = LeRobotReader([source])
    plan = reader.build_task_plans()[0]
    episode = reader.read_episode_task(plan.tasks[0]).episodes[0]
    episode.fields["timestamp"] = [0.0, 1 / 30]
    original = episode.media[video_key].source_ref

    ExampleDatasetOutputOperator(local_media_output=False).process_episode(episode)

    media = episode.dataset_outputs["observation.images.roboflywheel_derived"]
    assert media.artifact_ref == original
    assert media.media_path is None
    assert episode.dataset_outputs["roboflywheel.stage_added"].value == [0, 0]
    assert episode.dataset_outputs["timestamp"].value == pytest.approx([0.25, 1 / 30 + 0.25])
