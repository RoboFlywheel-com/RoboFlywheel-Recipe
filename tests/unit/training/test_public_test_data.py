"""Check that public synthetic assets remain portable and independently consumable."""

import json
import shutil
from pathlib import Path

import pytest

from recipe.govern.stages.readers import LeRobotReader
from recipe.training.local_samples import LocalTrainingSamples

DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.mark.parametrize("version", [2, 3])
def test_local_training_data_survives_relocation(tmp_path, version):
    shutil.copytree(DATA / "local_training" / f"v{version}", tmp_path, dirs_exist_ok=True)
    manifest = tmp_path / json.loads((tmp_path / "entry.json").read_text())["manifest"]
    samples = LocalTrainingSamples(manifest)
    try:
        assert len(samples) == 10
        assert all(isinstance(samples[index], dict) for index in range(len(samples)))
    finally:
        samples.close()


@pytest.mark.parametrize(
    "snapshot,frames,count",
    [("frames_3", 6, 2), ("frames_4", 8, 2), ("mixed_3_4", 7, 2), ("episodes_3", 9, 3)],
)
def test_lerobot_data_is_readable(tmp_path, snapshot, frames, count):
    shutil.copytree(DATA / "lerobot_v21" / snapshot, tmp_path, dirs_exist_ok=True)
    reader = LeRobotReader([tmp_path])
    episodes = [
        episode
        for plan in reader.build_task_plans()
        for task in plan.tasks
        for episode in reader.read_episode_task(task).episodes
    ]
    assert len(episodes) == count
    assert sum(episode.ref.frame_count for episode in episodes) == frames
