from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from recipe.common.core.operator import encode_operator_file
from recipe.govern.stages.operators import dynhamer_hand_pose as worker
from recipe.govern.stages.operators.dynhamer_hand_pose import (
    _load_result,
    _validate_track_ids,
    _write_vipe_camera_input,
)


def test_public_result_uses_per_frame_handedness_and_sequence_interval(tmp_path: Path) -> None:
    result = tmp_path / "smooth_fit" / "seq_000100_world_results.npz"
    result.parent.mkdir()
    np.savez(
        result,
        trans=np.zeros((2, 3, 3)),
        root_orient=np.zeros((2, 3, 3)),
        pose_body=np.zeros((2, 3, 45)),
        betas=np.zeros((2, 10)),
        is_right=np.array([[0, 0, 0], [1, 1, 1]]),
    )
    (tmp_path / "track_info.json").write_text(
        json.dumps(
            {
                "meta": {"seq_interval": [2, 5], "data_interval": [0, 6]},
                "tracks": {
                    "0": {"index": 0, "vis_mask": [False, False, True, False, True, False]},
                    "1": {"index": 1, "vis_mask": [False, False, False, True, True, False]},
                },
            }
        )
    )
    summary = _load_result(result)
    assert summary["num_frames"] == 3
    assert summary["hands"]["left"]["valid_frame_count"] == 2
    assert summary["hands"]["right"]["valid_frame_count"] == 2


def test_longest_tracks_are_accepted() -> None:
    assert _validate_track_ids("longest-2") == "longest-2"
    with pytest.raises(ValueError):
        _validate_track_ids("longest-0")


def test_optimized_joints_project_with_result_cameras() -> None:
    joints = np.array([[[[1.0, 2.0, 2.0], [0.0, 0.0, -1.0]]]])
    camera_rotation = np.eye(3)[None]
    camera_translation = np.zeros((1, 3))
    intrinsics = np.array([[10.0, 10.0, 16.0, 12.0]])

    points = worker._project_optimized_joints(
        joints, camera_rotation, camera_translation, intrinsics
    )

    np.testing.assert_allclose(points[0, 0, 0], [21.0, 22.0])
    assert np.isnan(points[0, 0, 1]).all()


@pytest.mark.parametrize("frames", [1, 33])
@pytest.mark.parametrize("reconstruction", ["valid", "missing_tips", "nonfinite"])
def test_optimized_joints_accept_public_unflattened_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: int, reconstruction: str
) -> None:
    torch = pytest.importorskip("torch")

    result = tmp_path / "world_results.npz"
    trans = np.zeros((1, frames, 3), dtype=np.float32)
    trans[0, :, 0] = np.arange(frames) + 1
    np.savez(
        result,
        trans=trans,
        root_orient=np.zeros((1, frames, 3)),
        pose_body=np.zeros((1, frames, 15, 3)),
        betas=np.zeros((1, 10)),
        is_right=np.ones((1, frames)),
        cam_R=np.tile([[0, -1, 0], [1, 0, 0], [0, 0, 1]], (frames, 1, 1)),
        cam_t=np.tile([-0.25, 0.5, 0], (frames, 1)),
        intrins=np.tile([50, 50, 16, 12], (frames, 1)),
        joints=np.full((1, frames, 16, 3), -99.0),
        native_metadata=np.array("preserve native payload"),
    )

    class FakeMANO:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def eval(self) -> FakeMANO:
            return self

    def run_mano(_model: Any, trans: Any, _orientation: Any, pose: Any, *_args: Any) -> Any:
        assert pose.shape == (1, trans.shape[1], 45)
        count = 16 if reconstruction == "missing_tips" else 21
        joints = torch.zeros((1, trans.shape[1], count, 3))
        joints[..., 0] = trans[..., :1] + torch.arange(count) * 0.01
        joints[..., 2] = 2
        if reconstruction == "nonfinite":
            joints[..., 0] = float("nan")
        return {"joints": joints}

    monkeypatch.setitem(
        sys.modules, "body_model", SimpleNamespace(MANO=FakeMANO, run_mano=run_mano)
    )
    if reconstruction != "valid":
        with pytest.raises(ValueError, match="finite shape"):
            worker._write_world_joints_from_result(result, tmp_path, tmp_path)
        with np.load(result, allow_pickle=False) as saved:
            assert "joints_world" not in saved.files
            np.testing.assert_array_equal(saved["trans"], trans)
        return
    points, is_right = worker._write_world_joints_from_result(result, tmp_path, tmp_path)

    assert points.shape == (1, frames, 21, 2)
    np.testing.assert_allclose(points[0, 0, 0], [9.75, 49.5])
    with np.load(result, allow_pickle=False) as saved:
        world = saved["joints_world"]
        assert world.shape == (1, frames, 21, 3)
        np.testing.assert_allclose(world[0, :, 0, 0], np.arange(frames) + 1)
        np.testing.assert_allclose(
            world[0, -1, [4, 8, 12, 16, 20], 0],
            frames + np.array([0.04, 0.08, 0.12, 0.16, 0.20]),
            atol=1e-5,
        )
        np.testing.assert_array_equal(saved["trans"], trans)
        assert saved["pose_body"].shape == (1, frames, 15, 3)
        assert saved["joints"].shape == (1, frames, 16, 3)
        assert str(saved["native_metadata"]) == "preserve native payload"
    assert is_right == [True]


def test_keypoints_video_marks_visible_hands_at_source_frames(tmp_path: Path) -> None:
    import cv2

    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for _ in range(6):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()
    points = np.zeros((2, 3, 21, 2), dtype=np.float32)
    points[0, :, :, :] = [8, 12]
    points[1, :, :, :] = [24, 12]
    output = tmp_path / "optimized_hand_keypoints.mp4"

    worker._write_keypoints_video(video, output, points, [{0, 2}, {1, 2}], 2, [False, True])

    capture = cv2.VideoCapture(str(output))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    assert len(frames) == 6
    assert frames[0].max() == 0
    assert frames[2][12, 8, 0] > frames[2][12, 8, 2]
    assert frames[2][12, 24].max() < 10
    assert frames[3][12, 8].max() < 10
    assert frames[3][12, 24, 2] > frames[3][12, 24, 0]
    assert frames[4][12, 8].max() > 0
    assert frames[4][12, 24].max() > 0


def test_keypoints_video_connects_mano_finger_joints(tmp_path: Path) -> None:
    import cv2

    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (200, 200))
    for _ in range(2):
        writer.write(np.zeros((200, 200, 3), dtype=np.uint8))
    writer.release()
    points = np.full((1, 2, 21, 2), -100, dtype=np.float32)
    points[0, 0, 0] = [20, 100]
    points[0, 0, 1:5] = [[60, 100], [100, 100], [140, 100], [180, 100]]
    points[0, 0, 5:9] = [[20, 60], [20, 20], [60, 20], [100, 20]]
    points[0, 0, 17:21] = [[60, 140], [100, 140], [140, 140], [180, 140]]
    output = tmp_path / "optimized_hand_keypoints.mp4"

    worker._write_keypoints_video(video, output, points, [{0}], 0, [True])

    capture = cv2.VideoCapture(str(output))
    ok, visible = capture.read()
    assert ok
    ok, hidden = capture.read()
    capture.release()
    assert ok
    for x, y in [(40, 100), (80, 100), (20, 80), (20, 40), (40, 120), (80, 140)]:
        assert visible[y, x].max() > 70
        assert hidden[y, x].max() < 20
    assert visible[80, 60].max() < 20


@pytest.mark.parametrize("sliced_mask", [False, True])
def test_overlapping_tracks_count_each_visible_frame_once(
    tmp_path: Path, sliced_mask: bool
) -> None:
    result = tmp_path / "smooth_fit" / "seq_000100_world_results.npz"
    result.parent.mkdir()
    np.savez(
        result,
        trans=np.zeros((2, 3, 3)),
        root_orient=np.zeros((2, 3, 3)),
        pose_body=np.zeros((2, 3, 45)),
        betas=np.zeros((2, 10)),
        is_right=np.ones((2, 3)),
    )
    masks = [[1, 1, 0], [0, 1, 1]]
    if not sliced_mask:
        masks = [[-1, -1, *mask, -1] for mask in masks]
    (tmp_path / "track_info.json").write_text(
        json.dumps(
            {
                "meta": {"seq_interval": [2, 5], "data_interval": [0, 6]},
                "tracks": {str(i): {"index": i, "vis_mask": mask} for i, mask in enumerate(masks)},
            }
        )
    )
    summary = _load_result(result)
    assert summary["hands"]["right"]["valid_frame_count"] == 3
    assert summary["hands"]["right"]["track_ids"] == [0, 1]


def test_vipe_sparse_camera_indices_fail_before_inference(tmp_path: Path) -> None:
    import io

    payload = io.BytesIO()
    np.savez(
        payload,
        c2w=np.tile(np.eye(4), (2, 1, 1)),
        intrins=np.tile([50, 50, 16, 12], (2, 1)),
        height=24,
        width=32,
        frame_indices=[0, 2],
    )
    with pytest.raises(ValueError, match="frame_indices"):
        _write_vipe_camera_input(encode_operator_file("camera.npz", payload.getvalue()), tmp_path)


def test_vipe_negative_focal_pair_preserves_projection(tmp_path: Path) -> None:
    import io

    c2w = np.eye(4, dtype=np.float32)[None]
    c2w[0, :3, 3] = [1, 2, 3]
    payload = io.BytesIO()
    np.savez(
        payload,
        c2w=c2w,
        intrins=[[-50, -60, 16, 12]],
        height=24,
        width=32,
        frame_indices=[0],
    )

    path = _write_vipe_camera_input(
        encode_operator_file("camera.npz", payload.getvalue()), tmp_path
    )
    with np.load(path) as camera:
        np.testing.assert_array_equal(camera["intrins"], [[50, 60, 16, 12]])
        world = np.array([2, 4, 8, 1], dtype=np.float32)
        original = np.linalg.inv(c2w[0]) @ world
        converted = camera["w2c"][0] @ world
        np.testing.assert_allclose(
            [16 - 50 * original[0] / original[2], 12 - 60 * original[1] / original[2]],
            [16 + 50 * converted[0] / converted[2], 12 + 60 * converted[1] / converted[2]],
        )


@pytest.mark.usefixtures("stub_mano_model")
def test_worker_preserves_only_durable_native_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2

    from recipe.govern.stages.operators import dynhamer_hand_pose as worker

    video = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for i in range(6):
        writer.write(np.full((24, 32, 3), i * 20, dtype=np.uint8))
    writer.release()
    camera = tmp_path / "camera.npz"
    np.savez(
        camera,
        w2c=np.tile(np.eye(4), (6, 1, 1)),
        intrins=np.tile([50, 50, 16, 12], (6, 1)),
        width=32,
        height=24,
        focal=50,
    )
    repository = tmp_path / "repository"
    (repository / "dyn-hamr").mkdir(parents=True)
    (repository / "dyn-hamr" / "run_opt.py").write_text("# external GPU entrypoint\n")
    hamer_entry = repository / "third-party/hamer/run.py"
    hamer_entry.parent.mkdir(parents=True)
    hamer_entry.write_text("# original HaMeR entrypoint\n")
    original_helper = hamer_entry.with_name("_recipe_sam3_hand.py")
    original_helper.write_text("# preexisting deployment file\n")
    monkeypatch.setattr(worker, "_adapt_hamer_entry", lambda _path: "# test SAM3 entry\n")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    work = tmp_path / "work"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    original_run = subprocess.run

    def external_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--public-script" not in command:
            return cast(subprocess.CompletedProcess[str], original_run(command, **kwargs))
        values = dict(item.lstrip("+").split("=", 1) for item in command if "=" in item)
        assert values["data"] == "video_driod"
        assert values["data.end_idx"] == "-1"
        assert values["gpu"].strip("'") == "3"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3"
        assert kwargs["env"]["RECIPE_HAMER_SAM3_CHECKPOINT"] == str(sam3_checkpoint)
        assert kwargs["env"]["RECIPE_HAMER_SAM3_THRESHOLD"] == "0.8"
        assert (Path(kwargs["cwd"]).parent / "_DATA").resolve() == checkpoints.resolve()
        episode_entry = Path(kwargs["cwd"]).parent / "third-party/hamer/run.py"
        assert not episode_entry.is_symlink()
        assert episode_entry.read_text() == "# test SAM3 entry\n"
        assert hamer_entry.read_text() == "# original HaMeR entrypoint\n"
        episode_helper = episode_entry.with_name(original_helper.name)
        assert not episode_helper.is_symlink()
        assert "class Sam3HandDetector:" in episode_helper.read_text()
        assert original_helper.read_text() == "# preexisting deployment file\n"
        output = Path(values["hydra.run.dir"])
        output.mkdir(parents=True)
        (output / "smooth_fit").mkdir()
        np.savez(
            output / "smooth_fit" / "seq_000100_world_results.npz",
            trans=np.zeros((2, 3, 3)),
            root_orient=np.zeros((2, 3, 3)),
            pose_body=np.zeros((2, 3, 45)),
            betas=np.zeros((2, 10)),
            is_right=np.array([[0, 0, 0], [1, 1, 1]]),
            cam_R=np.tile(np.eye(3), (3, 1, 1)),
            cam_t=np.zeros((3, 3)),
            intrins=np.tile([50, 50, 16, 12], (3, 1)),
        )
        (output / "track_info.json").write_text(
            json.dumps(
                {
                    "meta": {"seq_interval": [2, 5], "data_interval": [0, 6]},
                    "tracks": {
                        "0": {"index": 0, "vis_mask": [False, False, True, False, True, False]},
                        "1": {"index": 1, "vis_mask": [False, False, False, True, True, False]},
                    },
                }
            )
        )
        (output / "cameras.json").write_text("{}")
        intermediate = Path(values["data.root"]) / "dynhamr" / "hamer_out"
        intermediate.mkdir(parents=True)
        (intermediate / "hands.pkl").write_bytes(b"native hand detections")
        kwargs["stdout"].write("completed public optimization\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        "recipe.govern.stages.operators.dynhamer_hand_pose.subprocess.run", external_run
    )
    sam3_checkpoint = tmp_path.resolve() / "sam3.pt"
    args = worker._parser().parse_args(
        [
            "--video",
            str(video),
            "--sequence-id",
            "seq",
            "--fps",
            "10",
            "--repository-root",
            str(repository),
            "--checkpoint-root",
            str(checkpoints),
            "--sam3-checkpoint",
            str(sam3_checkpoint),
            "--detection-confidence-threshold",
            "0.8",
            "--camera-backend",
            "provided",
            "--camera-path",
            str(camera),
            "--track-ids",
            "longest-2",
            "--static-camera",
            "false",
            "--run-prior",
            "false",
            "--result-phase",
            "smooth",
            "--description",
            "pick up the cup",
            "--work-dir",
            str(work),
            "--result",
            str(work / "result.json"),
        ]
    )
    result = worker.run_worker(args)
    files = result["output_file_paths"]
    assert result["outputs"]["result_file"] in files
    assert result["outputs"]["track_info_file"] in files
    assert result["outputs"]["model_data_prefix"] == "model_data"
    assert result["outputs"]["keypoints_video_file"] in files
    with np.load(files[result["outputs"]["result_file"]], allow_pickle=False) as world:
        assert world["joints_world"].shape == (2, 3, 21, 3)
        np.testing.assert_array_equal(world["joints_world"][..., 2], 1)
        assert world["pose_body"].shape == (2, 3, 45)
        assert world["is_right"].tolist() == [[0, 0, 0], [1, 1, 1]]
    assert Path(files[result["outputs"]["keypoints_video_file"]]).is_file()
    assert "model_data/hamer_out/hands.pkl" in files
    assert "diagnostics/run_opt.log" in files
    assert all(not name.startswith(("intermediate/", "lerobot/")) for name in files)
    assert all("/videos/" not in name for name in files)
    with np.load(files[result["outputs"]["result_file"]]) as native:
        assert native["trans"].shape == (2, 3, 3)
    assert result["hands"]["right"]["valid_frame_count"] == 2
    assert "conversion" not in result
    assert not (repository / "_DATA").exists()


@pytest.mark.usefixtures("stub_mano_model")
def test_droid_worker_runs_split_slam_with_supplied_intrinsics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2

    from recipe.govern.stages.operators import dynhamer_hand_pose as worker

    video = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for index in range(4):
        writer.write(np.full((24, 32, 3), index * 30, dtype=np.uint8))
    writer.release()
    intrinsics = tmp_path / "intrinsics.txt"
    intrinsics.write_text("50 50 16 12\n", encoding="utf-8")
    repository = tmp_path / "repository"
    (repository / "dyn-hamr").mkdir(parents=True)
    (repository / "dyn-hamr" / "run_opt.py").write_text("# external GPU entrypoint\n")
    hamer_entry = repository / "third-party/hamer/run.py"
    hamer_entry.parent.mkdir(parents=True)
    hamer_entry.write_text("# original HaMeR entrypoint\n")
    monkeypatch.setattr(worker, "_adapt_hamer_entry", lambda _path: "# test SAM3 entry\n")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    work = tmp_path / "work"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    original_run = subprocess.run
    captured: dict[str, Any] = {}

    def external_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--public-script" not in command:
            return cast(subprocess.CompletedProcess[str], original_run(command, **kwargs))
        assert kwargs["env"]["RECIPE_HAMER_SAM3_THRESHOLD"] == "0.7"
        values = {
            item.lstrip("+").split("=", 1)[0]: item.split("=", 1)[1]
            for item in command
            if "=" in item and not item.startswith("--")
        }
        captured.update(values)
        captured["command"] = command
        staged_intrinsics = Path(values["data.sources.intrins"])
        captured["staged_intrinsics"] = staged_intrinsics.read_text(encoding="utf-8")
        captured["staged_cameras"] = (Path(values["data.root"]) / "dynhamr" / "cameras").exists()
        output = Path(values["hydra.run.dir"])
        output.mkdir(parents=True)
        (output / "smooth_fit").mkdir()
        np.savez(
            output / "smooth_fit" / "seq_000100_world_results.npz",
            trans=np.zeros((1, 2, 3)),
            root_orient=np.zeros((1, 2, 3)),
            pose_body=np.zeros((1, 2, 45)),
            betas=np.zeros((1, 2, 10)),
            is_right=np.ones((1, 2)),
            cam_R=np.tile(np.eye(3), (2, 1, 1)),
            cam_t=np.zeros((2, 3)),
            intrins=np.tile([50, 50, 16, 12], (2, 1)),
        )
        (output / "track_info.json").write_text(
            json.dumps(
                {
                    "meta": {"seq_interval": [0, 2], "data_interval": [0, 2]},
                    "tracks": {"0": {"index": 0, "vis_mask": [True, True]}},
                }
            )
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(
        "recipe.govern.stages.operators.dynhamer_hand_pose.subprocess.run", external_run
    )
    args = worker._parser().parse_args(
        [
            "--video",
            str(video),
            "--sequence-id",
            "seq",
            "--fps",
            "10",
            "--repository-root",
            str(repository),
            "--checkpoint-root",
            str(checkpoints),
            "--sam3-checkpoint",
            str(tmp_path / "sam3.pt"),
            "--camera-backend",
            "droid",
            "--intrinsics-path",
            str(intrinsics),
            "--track-ids",
            "all",
            "--static-camera",
            "false",
            "--run-prior",
            "false",
            "--result-phase",
            "smooth",
            "--description",
            "pick up the cup",
            "--work-dir",
            str(work),
            "--result",
            str(work / "result.json"),
        ]
    )
    result = worker.run_worker(args)

    assert captured["data"] == "video_driod"
    assert captured["data.split_cameras"] == "True"
    assert captured["staged_intrinsics"] == "50 50 16 12\n"
    assert captured["staged_cameras"] is False
    assert result["num_frames"] == 2


def test_model_environment_uses_private_egl_configuration() -> None:
    from recipe.common.model_assets import hand_runtime

    variable = "__EGL_VENDOR_LIBRARY_FILENAMES"
    with hand_runtime.model_runtime_environment(sys.executable) as first:
        first_path = Path(first[variable])
        assert first_path.parent.stat().st_mode & 0o077 == 0
        assert first_path.read_text(encoding="utf-8") == hand_runtime.EGL_VENDOR_CONFIG
        with (
            pytest.raises(RuntimeError, match="worker interrupted"),
            hand_runtime.model_runtime_environment(sys.executable) as second,
        ):
            second_path = Path(second[variable])
            assert second_path.parent != first_path.parent
            assert second_path.read_text(encoding="utf-8") == hand_runtime.EGL_VENDOR_CONFIG
            raise RuntimeError("worker interrupted")
        assert not second_path.parent.exists()
        assert first_path.is_file()
    assert not first_path.parent.exists()


def test_public_entry_keeps_physical_gpu_for_nested_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.common.model_assets import hand_runtime
    from recipe.govern.stages.operators import dynhamer_hand_pose as worker

    for folder in ("util", "data"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "__init__.py").write_text("")
    (tmp_path / "util" / "tensor.py").write_text("def get_device(i=0): return f'cuda:{i}'\n")
    (tmp_path / "data" / "vidproc.py").write_text(
        "def check_intrins(a,b,c,d): raise AssertionError('upstream arity mismatch')\n"
    )
    script = tmp_path / "run_opt.py"
    script.write_text(
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "from util.tensor import get_device\n"
        "from data.vidproc import check_intrins\n"
        "gpu = os.environ['CUDA_VISIBLE_DEVICES']\n"
        "os.environ['CUDA_VISIBLE_DEVICES'] = gpu\n"
        "nested = subprocess.check_output(['python', '-c', "
        '"import json,os,sys; from pathlib import Path; '
        "print(os.environ['CUDA_VISIBLE_DEVICES']); "
        "print(sys.prefix); print(json.loads(Path(os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'])"
        ".read_text())['ICD']['library_path'])\"], text=True)\n"
        "Path('result.json').write_text(json.dumps([get_device(gpu), nested, "
        "check_intrins('video', '/data', '/data/k.txt', 'seq', 'custom')]))\n"
    )
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "driver-home"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "driver-packages"))
    with hand_runtime.model_runtime_environment(sys.executable) as environment:
        assert environment["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
        assert environment["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] == "python"
        assert environment["PYTHONFAULTHANDLER"] == "1"
        assert environment["PYTHONNOUSERSITE"] == "1"
        assert environment["PYOPENGL_PLATFORM"] == "egl"
        assert "PYTHONHOME" not in environment
        assert "PYTHONPATH" not in environment
        assert environment["VIRTUAL_ENV"] == str(Path(sys.executable).absolute().parent.parent)
        environment["CUDA_VISIBLE_DEVICES"] = "GPU-abc123"
        completed = subprocess.run(
            [sys.executable, str(Path(worker.__file__)), "--public-script", str(script)],
            env=environment,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
    assert completed.returncode == 0, completed.stderr
    device, nested, intrinsic = json.loads((tmp_path / "result.json").read_text())
    assert device == "cuda:0"
    assert nested.splitlines() == ["GPU-abc123", sys.prefix, "libEGL_nvidia.so.0"]
    assert intrinsic == "/data/k.txt"


def test_native_vipe_requires_matching_pinhole_sidecar(tmp_path: Path) -> None:
    from recipe.govern.stages.operators.dynhamer_hand_pose import _load_native_vipe

    (tmp_path / "pose").mkdir()
    (tmp_path / "intrinsics").mkdir()
    np.savez(tmp_path / "pose" / "seq.npz", data=np.tile(np.eye(4), (2, 1, 1)), inds=[0, 1])
    np.savez(
        tmp_path / "intrinsics" / "seq.npz", data=np.tile([50, 50, 16, 12], (2, 1)), inds=[0, 1]
    )
    sidecar = tmp_path / "intrinsics" / "seq_camera.txt"
    sidecar.write_text("0: MEI\n1: MEI\n")
    target = tmp_path / "camera" / "cameras.npz"
    with pytest.raises(ValueError, match="pinhole"):
        _load_native_vipe(tmp_path, "seq", target, 32, 24)
    sidecar.write_text("0: PINHOLE\n1: PINHOLE\n")
    _load_native_vipe(tmp_path, "seq", target, 32, 24)
    with np.load(target) as camera:
        assert camera["w2c"].shape == (2, 4, 4)


def test_remote_provided_camera_is_materialized_via_source_store(tmp_path: Path) -> None:
    from tests.storage_fakes import FakeOssTransport
    from tests.unit.govern.stages.operators.test_dynhamer_hand_pose import _episode

    from recipe.common.media._artifacts import publish_operator_files
    from recipe.common.storage import ArtifactRef, OssArtifactStore, StoreSet
    from recipe.govern.stages.operators.dynhamer_hand_pose import DynHamerHandPoseOperator

    store = OssArtifactStore("oss://camera-test/input", transport=FakeOssTransport())
    record = publish_operator_files({"camera.npz": b"remote camera"}, store)[0]
    raw_ref = record["artifact_ref"]
    assert isinstance(raw_ref, dict)
    uri = ArtifactRef.from_dict(raw_ref).location.uri
    operator = DynHamerHandPoseOperator(
        repository_root=str(tmp_path),
        checkpoint_root=str(tmp_path),
        camera_backend="provided",
        camera_path=uri,
        source_stores_factory=lambda: StoreSet({"source": store}),
        _backend_factory=lambda *_args: lambda *_inputs: {},
    )
    operator.setup()
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    with ExitStack() as stack:
        path = operator._camera_input(
            _episode(video, with_vipe=False), "ego", tmp_path / "work", stack
        )
        assert path is not None
        assert path.read_bytes() == b"remote camera"
    assert not path.exists()


@pytest.mark.parametrize(
    "override",
    [
        "credentials.token=secret",
        "private_mode=true",
        "hydra.searchpath=[file:///private]",
        "data.end_idx=1",
    ],
)
def test_only_public_nonsecret_hydra_overrides_are_accepted(override: str) -> None:
    from recipe.govern.stages.operators.dynhamer_hand_pose import _validate_hydra_overrides

    with pytest.raises(ValueError):
        _validate_hydra_overrides([override])


def test_worker_rejects_invalid_sequence_before_importing_curator_package(tmp_path: Path) -> None:
    from recipe.govern.stages.operators import dynhamer_hand_pose as worker

    code = (
        "import importlib.abc, runpy, sys\n"
        "class BlockCurator(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'recipe' or fullname.startswith('recipe.'):\n"
        "            raise AssertionError('dedicated model environment must not import Curator')\n"
        "sys.meta_path.insert(0, BlockCurator())\n"
        "sys.argv = [sys.argv[1], '--video', 'video', '--sequence-id', '../invalid', "
        "'--fps', '30', '--repository-root', 'repo', '--checkpoint-root', 'weights', "
        "'--sam3-checkpoint', 'sam3.pt', "
        "'--camera-backend', 'droid', '--track-ids', '0', '--static-camera', 'true', "
        "'--run-prior', 'false', '--result-phase', 'smooth', '--work-dir', 'work', "
        "'--result', 'out']\n"
        "try:\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "except ValueError as error:\n"
        "    assert 'sequence_id' in str(error)\n"
        "else:\n"
        "    raise AssertionError('input boundary did not run')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(Path(worker.__file__))],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_worker_refuses_unknown_hamer_source_before_writing_runtime(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    entry = repository / "third-party/hamer/run.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("# unsupported upstream source\n")
    runtime = tmp_path / "runtime"
    with pytest.raises(ValueError, match="deploy the pinned HaMeR revision"):
        worker._stage_runtime(repository, runtime, tmp_path / "checkpoints")
    assert not runtime.exists()
    assert entry.read_text() == "# unsupported upstream source\n"


def test_bmc_assets_are_loaded_only_when_biomechanical_loss_is_used() -> None:
    from recipe.govern.stages.operators import dynhamer_hand_pose as worker

    initialized: list[int] = []

    class BMC:
        def __init__(self, value: int) -> None:
            initialized.append(value)

        def compute_loss(self, value: int) -> int:
            return value + initialized[0]

    losses = SimpleNamespace(BMCLoss=BMC)
    worker._defer_bmc_initialization(losses)
    bmc = losses.BMCLoss(2)
    assert initialized == []
    assert bmc.compute_loss(3) == 5
    assert bmc.compute_loss(4) == 6
    assert initialized == [2]


def test_public_plot_adapter_maps_removed_boxplot_labels_argument() -> None:
    from recipe.govern.stages.operators import dynhamer_hand_pose as worker

    seen: list[dict[str, object]] = []
    pyplot = SimpleNamespace(boxplot=lambda *args, **kwargs: seen.append(kwargs))
    worker._adapt_boxplot_labels(pyplot)
    pyplot.boxplot([1, 2], labels=["before", "after"])
    assert seen == [{"tick_labels": ["before", "after"]}]
