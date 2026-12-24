from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recipe.common.core import DatasetManifest, DatasetTask
from recipe.govern.stages.datasets.fk_calibrator import (
    FKCalibratorStage,
    _fit_base_and_tcp,
    _umeyama,
)
from recipe.govern.stages.operators.fk_consistency_validate import _parse_profile


def _write_urdf(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0"?>
<robot name="test_robot">
  <link name="base"/><link name="tool"/>
  <joint name="arm_joint" type="revolute">
    <parent link="base"/><child link="tool"/>
    <origin xyz="1 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )


def _profile(urdf: Path) -> dict[str, object]:
    return {
        "name": "test_gripper",
        "robot_type": "test",
        "end_effector": "gripper",
        "urdf_path": str(urdf),
        "arms": [
            {
                "name": "left",
                "urdf_joint_names": ["arm_joint"],
                "ee_frame": "tool",
                "joint_ref": {"field": "state/joint/position", "start": 0, "end": 1},
                "ee_pos_ref": {"field": "state/end/position", "start": 0, "end": 3},
                "ee_quat_ref": {
                    "field": "state/end/orientation",
                    "start": 0,
                    "end": 4,
                },
            }
        ],
    }


def _dataset(root: Path, urdf: Path) -> DatasetTask:
    pytest.importorskip("pinocchio")
    meta = root / "meta"
    meta.mkdir(parents=True)
    state_description = {
        "state/joint/position": {"indices": [0]},
        "state/end/position": {"indices": [1, 2, 3]},
        "state/end/orientation": {"indices": [4, 5, 6, 7]},
    }
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 2,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "fps": 30,
        "features": {
            "observation.state": {
                "dtype": "float64",
                "shape": [8],
                "field_descriptions": state_description,
            }
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "length": 20, "tasks": ["test"]}) + "\n"
            for index in range(2)
        ),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "test"}) + "\n", encoding="utf-8"
    )
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    frame_id = model.getFrameId("tool")
    for episode_index in range(2):
        states = []
        for angle in np.linspace(-1.0, 1.0, 20):
            q = np.array([angle])
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacement(model, data, frame_id)
            placement = data.oMf[frame_id]
            quat = pin.Quaternion(placement.rotation).coeffs()
            states.append([angle, *placement.translation.tolist(), *quat.tolist()])
        path = root / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"observation.state": states}), path)
    canonical = root.resolve()
    return DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=canonical.as_uri(),
            episode_index_uri=(canonical / "meta/episodes.jsonl").as_uri(),
        )
    )


def test_umeyama_and_base_tcp_fit_recover_known_transforms() -> None:
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    translation = np.array([1.0, 2.0, 3.0])

    actual_rotation, actual_translation = _umeyama(points, (rotation @ points.T).T + translation)

    assert actual_rotation == pytest.approx(rotation)
    assert actual_translation == pytest.approx(translation)

    angles = np.linspace(-1.0, 1.0, 20)
    fk_rot = np.array(
        [[[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]] for a in angles]
    )
    fk_pos = np.column_stack((np.cos(angles), np.sin(angles), angles))
    tcp = np.array([0.05, -0.02, 0.03])
    logged = (rotation @ (fk_pos + np.einsum("nij,j->ni", fk_rot, tcp)).T).T + translation
    fit_rotation, fit_translation, fit_tcp = _fit_base_and_tcp(fk_pos, fk_rot, logged)
    reconstructed = (
        np.einsum("ij,nj->ni", fit_rotation, fk_pos + np.einsum("nij,j->ni", fk_rot, fit_tcp))
        + fit_translation
    )
    assert reconstructed == pytest.approx(logged, abs=2e-4)


def test_fk_calibrator_produces_candidate_profile_from_sampled_dataset(tmp_path: Path) -> None:
    urdf = tmp_path / "robot.urdf"
    _write_urdf(urdf)
    task = _dataset(tmp_path / "dataset", urdf)

    result = FKCalibratorStage(profile=_profile(urdf), num_frames=20, num_episodes=2).process(task)

    report = result.operator_results["fk_calibrator"]
    assert report["num_frames_used"] == 20
    assert report["num_episodes_used"] == 2
    assert report["joint_unit"] == "rad"
    assert report["quat_order"] == "xyzw"
    assert report["converged"] is True
    assert report["arm_results"][0]["matched_urdf_arm"] == "left"
    candidate = report["candidate_profile"]
    assert candidate["arms"][0]["urdf_joint_names"] == ["arm_joint"]
    assert "joint_signs" not in candidate["arms"][0]
    assert "tcp_offset" not in candidate["arms"][0]
    assert "tool_rotation" not in candidate["arms"][0]
    assert "base_rotation" not in candidate
    assert "base_translation" not in candidate
    assert _parse_profile(report["candidate_profile"]).urdf_path == str(urdf)
    assert report["arm_results"][0]["pos_rms_mm"] == pytest.approx(0.0, abs=1e-6)
