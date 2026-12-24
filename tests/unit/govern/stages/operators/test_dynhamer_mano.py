from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from recipe.govern.stages.operators.dynhamer_hand_pose import convert_dynhamer_result_to_200d


def _result(tmp_path: Path, *, duplicate_right: bool = False) -> tuple[Path, Path]:
    track_count = 3 if duplicate_right else 2
    frames = 5
    result_dir = tmp_path / "smooth_fit"
    result_dir.mkdir()
    result = result_dir / "episode_000300_world_results.npz"
    trans = np.zeros((track_count, frames, 3), dtype=np.float32)
    trans[0, :, 0] = np.arange(frames)
    trans[0, :, 2] = 2
    trans[1, :, 0] = -1
    trans[1, :, 2] = 2
    camera_translation = np.zeros((frames, 3), dtype=np.float32)
    camera_translation[:, 0] = -0.25
    np.savez(
        result,
        trans=trans,
        root_orient=np.zeros((track_count, frames, 3), dtype=np.float32),
        pose_body=np.zeros((track_count, frames, 45), dtype=np.float32),
        betas=np.arange(track_count * 10, dtype=np.float32).reshape(track_count, 10),
        is_right=np.array([1, 0, 1][:track_count]),
        cam_R=np.broadcast_to(np.eye(3), (frames, 3, 3)).copy(),
        cam_t=camera_translation,
        intrins=np.broadcast_to([100, 101, 32, 24], (frames, 4)).copy(),
    )
    tracks = {
        str(index): {"index": index, "vis_mask": [1, 0, 1, 1, 0]} for index in range(track_count)
    }
    info = tmp_path / "track_info.json"
    info.write_text(
        json.dumps({"tracks": tracks, "meta": {"seq_interval": [0, frames]}}),
        encoding="utf-8",
    )
    return result, info


def test_convert_dynhamer_result_to_200d_preserves_world_pose_and_visibility(
    tmp_path: Path,
) -> None:
    result, info = _result(tmp_path)
    states, hand_valid, camera_pose, intrinsics = convert_dynhamer_result_to_200d(result, info)

    assert states.shape == (5, 200)
    assert states[:, 0] == pytest.approx([0, 1, 2, 3, 4])
    assert states[:, 9] == pytest.approx([-1] * 5)
    assert states[0, 90:100] == pytest.approx(np.arange(10))
    assert states[0, 100:110] == pytest.approx(np.arange(10, 20))
    assert hand_valid.tolist() == [[1, 1], [0, 0], [1, 1], [1, 1], [0, 0]]
    assert camera_pose.shape == (5, 7)
    assert camera_pose[:, 0] == pytest.approx([0.25] * 5)
    assert camera_pose[:, 3:] == pytest.approx(np.tile([0, 0, 0, 1], (5, 1)))
    assert intrinsics == (100.0, 101.0, 32.0, 24.0)


def test_convert_dynhamer_result_to_200d_rejects_multiple_tracks_for_one_hand(
    tmp_path: Path,
) -> None:
    result, info = _result(tmp_path, duplicate_right=True)
    with pytest.raises(ValueError, match="multiple right-hand tracks"):
        convert_dynhamer_result_to_200d(result, info)


def test_fused_mano_postprocess_keeps_raw_and_smoothed_data_and_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2

    from recipe.govern.stages.operators import dynhamer_hand_pose, mano_visualization

    result, info = _result(tmp_path)
    with np.load(result) as archive:
        payload = {key: archive[key] for key in archive.files}
    payload["trans"][0, :, 0] = [0, 0, 5, 0, 0]
    np.savez(result, **payload)
    video = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (32, 24))
    for _ in range(7):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()

    def render(args: argparse.Namespace) -> dict[str, object]:
        with np.load(args.input) as data:
            assert data["observation.state"].shape == (5, 200)
            assert data["observation.state"][2, 0] < 5
        Path(args.output).write_bytes(b"final overlay")
        Path(args.report).write_text('{"num_frames": 5}', encoding="utf-8")
        return {"num_frames": 5, "projected_in_frame_ratio": 0.8}

    monkeypatch.setattr(mano_visualization, "run_worker", render)
    files, outputs, metrics = dynhamer_hand_pose._postprocess_mano(
        result, info, video, tmp_path, tmp_path, tmp_path / "outputs", 24.0
    )

    assert set(outputs) == {
        "mano_raw_200d_file",
        "mano_smoothed_200d_file",
        "mano_visualization_video_file",
        "mano_visualization_report_file",
    }
    assert all(Path(path).is_file() for path in files.values())
    with np.load(files[outputs["mano_raw_200d_file"]]) as raw:
        assert raw["observation.state"][2, 0] == 5
    with np.load(files[outputs["mano_smoothed_200d_file"]]) as smooth:
        assert smooth["observation.state"][2, 0] < 5
        assert smooth["action"][0, 0] == pytest.approx(smooth["observation.state"][1, 0])
        assert smooth["observation.cam_pose"].shape == (5, 7)
    assert metrics["projected_in_frame_ratio"] == 0.8
    assert metrics["result_start_frame"] == 0
