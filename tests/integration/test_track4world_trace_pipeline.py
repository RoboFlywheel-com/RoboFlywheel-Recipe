"""Two real LeRobot inputs through Reader, trace artifacts, and Governance Writer."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from tests.collection_fixtures import load_test_collection

from recipe.common.storage import PosixArtifactStore, StorageScope
from recipe.govern.stages.operators import Track4WorldTraceOperator
from recipe.govern.stages.operators.track4world_trace import DenseOutput
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceSidecarWriter


def _fake_dense(frames: np.ndarray) -> DenseOutput:
    frame_count = len(frames)
    width = height = 64
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    flow = np.repeat(np.stack((x, y), axis=0)[None], frame_count - 1, axis=0)
    points = np.stack((x / width, y / height, np.ones_like(x)), axis=-1)
    return DenseOutput(
        flow_2d=flow.astype(np.float32),
        visconf=np.ones((frame_count - 1, 2, height, width), dtype=np.float32),
        points=np.repeat(points[None], frame_count, axis=0).astype(np.float32),
        depth=np.ones((frame_count, height, width), dtype=np.float32),
        camera_poses=np.repeat(np.eye(4, dtype=np.float32)[None], frame_count, axis=0),
        intrinsics=np.repeat(np.eye(3, dtype=np.float32)[None], frame_count, axis=0),
        hw=(height, width),
        scale=(1.0, 1.0),
    )


def test_two_repository_datasets_publish_trace_artifacts_and_governance_rows(
    tmp_path: Path,
) -> None:
    roots = (
        (load_test_collection() / "lerobot_sample_dataset"),
        (load_test_collection() / "lerobot_pusht"),
    )
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    operator = Track4WorldTraceOperator(
        _model_paths=("/preinstalled/Track4World", "/preinstalled/track4world_da3.pth"),
        artifact_store_factory=lambda: store,
        _backend_factory=lambda _repo, _checkpoint: _fake_dense,
    )
    operator.setup_on_node()
    operator.setup()

    for root in roots:
        reader = LeRobotReader([root], max_episodes_per_task=1)
        plans = reader.build_task_plans()
        shortest = min(plans[0].tasks, key=lambda task: task.episode_refs[0].frame_count)
        task = operator.process(reader.read_episode_task(shortest))
        writer = GovernanceSidecarWriter()
        writer.prepare(plans, run_id="track4world-smoke", governance_plan_fingerprint="a" * 64)
        row = writer.process(task).rows[0]

        assert task.episodes[0].metadata["operator_results"]["track4world_trace"]["success"] is True
        assert len(row.artifact_refs) == 1
        artifact = task.episodes[0].metadata["operator_artifacts"]["track4world_trace"]
        assert len(artifact["files"]) == 3
        assert all("artifact_ref" in item for item in artifact["files"])


def test_preprovisioned_gpu_model_on_two_repository_datasets(tmp_path: Path) -> None:
    if os.environ.get("ROBOFLYWHEEL_RUN_TRACK4WORLD_GPU_SMOKE") != "1":
        pytest.skip("set ROBOFLYWHEEL_RUN_TRACK4WORLD_GPU_SMOKE=1 to run the GPU gate")
    repository = os.environ["EC_TRACK4WORLD_REPO"]
    weights = os.environ["EC_TRACK4WORLD_WEIGHTS"]
    store = PosixArtifactStore(
        tmp_path / "gpu-artifacts", scope=StorageScope.NODE_LOCAL, create=True
    )
    operator = Track4WorldTraceOperator(
        _model_paths=(repository, weights), artifact_store_factory=lambda: store
    )
    operator.setup_on_node()
    operator.setup()
    for root in (
        (load_test_collection() / "lerobot_sample_dataset"),
        (load_test_collection() / "lerobot_pusht"),
    ):
        reader = LeRobotReader([root], max_episodes_per_task=1)
        shortest = min(
            reader.build_task_plans()[0].tasks, key=lambda task: task.episode_refs[0].frame_count
        )
        task = operator.process(reader.read_episode_task(shortest))
        result = task.episodes[0].metadata["operator_results"]["track4world_trace"]
        assert result["success"] is True
        assert (
            len(task.episodes[0].metadata["operator_artifacts"]["track4world_trace"]["files"]) == 3
        )
