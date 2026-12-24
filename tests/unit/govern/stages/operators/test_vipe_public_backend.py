from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from recipe.govern.stages.operators import vipe_camera_pose as vipe


def _video(path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=12:duration=1",
            "-c:v",
            "libx264",
            str(path),
        ],
        check=True,
    )


def _frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        frames.append(frame)
    capture.release()
    return frames


def test_vipe_compat_defaults_and_no_media_is_failure() -> None:
    from recipe.common.core import Episode, EpisodeRef, SourceRef

    operator = vipe.VipeCameraPoseOperator(_backend_factory=lambda *args: lambda *args: {})
    assert (operator.fps, operator.max_seconds, operator.max_long_edge) == (24, None, 1080)
    operator.setup()
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="test",
                dataset_uri="file:///sample",
                episode_key="0",
                source_order=0,
            )
        )
    )
    operator.process_episode(episode)
    assert episode.metadata["operator_results"]["vipe_camera_pose"]["success"] is False


def test_vipe_real_repack_decodes_exact_prepared_pixels(tmp_path: Path) -> None:
    source, tracking, render = (
        tmp_path / name for name in ("source.mp4", "track.mp4", "render.mp4")
    )
    _video(source)
    vipe._prepare_video(source, tracking, 8, 0.75, 48, render)
    frames = tmp_path / "images"
    frames.mkdir()
    vipe._extract_frames(tracking, frames)
    decoded = _frames(tracking)
    assert len(decoded) == len(_frames(render)) == 6
    assert decoded[0].shape[:2] == (32, 48)
    assert _frames(render)[0].shape[:2] == (64, 96)
    for actual, image_path in zip(decoded, sorted(frames.glob("*.png")), strict=True):
        np.testing.assert_allclose(actual, cv2.imread(str(image_path)), rtol=0, atol=3)


def test_vipe_repack_rejects_empty_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vipe, "_run_checked", lambda *_args: None)

    with pytest.raises(RuntimeError, match="output is missing or empty"):
        vipe._prepare_video(tmp_path / "source.mp4", tmp_path / "tracking.mp4", 8, None, 48)


def _native_outputs(root: Path) -> None:
    for folder in ("pose", "intrinsics", "rgb", "depth", "vipe", "vipe_aux_vis", "mask"):
        (root / folder).mkdir(parents=True)
    np.savez(root / "pose/input.npz", inds=[0, 2], data=np.repeat(np.eye(4)[None], 2, axis=0))
    np.savez(
        root / "intrinsics/input.npz",
        inds=[2, 0, 1],
        data=[[22, 23, 24, 25, 0.2], [10, 11, 12, 13, 0.1], [30, 31, 32, 33, 0.3]],
    )
    (root / "intrinsics/input_camera.txt").write_text("2: MEI\n0: MEI\n1: MEI\n")
    for name in (
        "rgb/input.mp4",
        "depth/input.zip",
        "vipe/input_vis.mp4",
        "vipe/input_slam_map.pt",
        "vipe_aux_vis/input_plot.png",
        "mask/input.zip",
    ):
        (root / name).write_bytes(b"native")


def test_vipe_native_indices_models_and_directory_collection(tmp_path: Path) -> None:
    prepared = tmp_path / "input.mp4"
    _video(prepared)
    _native_outputs(tmp_path)
    result = vipe._read_public_artifact(tmp_path, prepared)
    normalized = vipe._normalize_vipe_result(result)
    assert normalized["frame_indices"].tolist() == [0, 2]
    assert normalized["intrins"].shape == (2, 5)
    assert normalized["intrins"][:, 0].tolist() == [10, 22]
    assert normalized["camera_type"] == "mei"
    assert normalized["expected_frame_count"] == 12
    outputs = vipe._collect_optional_outputs(tmp_path, True, True, False)
    assert {
        "pose/input.npz",
        "intrinsics/input_camera.txt",
        "depth/input.zip",
        "vipe/input_vis.mp4",
        "vipe_aux_vis/input_plot.png",
        "mask/input.zip",
    } <= outputs.keys()
    assert all(isinstance(path, Path) for path in outputs.values())


@pytest.mark.parametrize("indices", [[0, 0], [2, 0], [0, 12], [0.5, 2.5]])
def test_vipe_rejects_invalid_native_frame_indices(indices: list[float]) -> None:
    with pytest.raises(ValueError, match="indices"):
        vipe._normalize_vipe_result(
            {
                "frame_indices": np.asarray(indices),
                "expected_frame_count": 12,
                "c2w": np.repeat(np.eye(4)[None], 2, axis=0),
                "intrins": np.ones((2, 4)),
                "height": 64,
                "width": 96,
            }
        )


def test_vipe_requires_requested_map_and_matching_intrinsics(tmp_path: Path) -> None:
    _native_outputs(tmp_path)
    (tmp_path / "vipe/input_slam_map.pt").unlink()
    with pytest.raises(RuntimeError, match="SLAM map"):
        vipe._collect_optional_outputs(tmp_path, True, True, False)
    np.savez(tmp_path / "intrinsics/input.npz", inds=[1, 3], data=np.ones((2, 5)))
    with pytest.raises(ValueError, match="matching intrinsics"):
        vipe._read_public_artifact(tmp_path, tmp_path / "input.mp4")


def test_vipe_python_backend_real_hydra_repack_parse_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    pytest.importorskip("hydra")
    original_truetype = ImageFont.truetype
    configs = tmp_path / "configs"
    (configs / "pipeline").mkdir(parents=True)
    (configs / "default.yaml").write_text("defaults:\n  - pipeline: default\n  - _self_\n")
    (configs / "pipeline/wide_angle.yaml").write_text(
        "init:\n  camera_type: mei\nslam:\n  ba:\n    fused: auto\noutput:\n"
        "  path: unused\n  save_artifacts: false\n  save_viz: false\n  save_slam_map: false\n"
    )
    seen: dict[str, Any] = {}

    class Frames:
        def __init__(self, path: Path, **kwargs: object) -> None:
            self.path = path
            self._fps = 30

        def fps(self) -> float:
            return self._fps

    class Processed:
        def __init__(self, frames: Frames, processors: list[object]) -> None:
            self.frames = frames

        def cache(self, **kwargs: object) -> Processed:
            return self

    class Pipeline:
        out_path: Path

        def run(self, stream: Processed) -> None:
            canvas = Image.new("RGB", (160, 40))
            font = ImageFont.truetype(str(tmp_path / "missing-font.ttf"), 16)
            ImageDraw.Draw(canvas).text((0, 0), "ViPE frame 0", font=font, fill="white")
            assert canvas.getbbox() is not None
            seen["fps"] = stream.frames.fps()
            seen["pixels"] = cv2.imread(str(sorted(stream.frames.path.glob("*.png"))[0]))
            _native_outputs(self.out_path)

    def make_pipeline(config: Any) -> Pipeline:
        seen["config"] = config
        return Pipeline()

    monkeypatch.setitem(
        sys.modules,
        "vipe",
        SimpleNamespace(
            get_config_path=lambda: configs,
            make_pipeline=make_pipeline,
            __version__="test-public",
        ),
    )
    monkeypatch.setitem(
        sys.modules, "vipe.streams.base", SimpleNamespace(ProcessedVideoStream=Processed)
    )
    monkeypatch.setitem(
        sys.modules, "vipe.streams.frame_dir_stream", SimpleNamespace(FrameDirStream=Frames)
    )
    source = tmp_path / "source.mp4"
    _video(source)
    infer = vipe._create_vipe_backend("wide_angle", "python", True, True, True, ())
    work = tmp_path / "work"
    work.mkdir()
    result = infer(source, 8, None, 48, work)
    assert ImageFont.truetype is original_truetype
    assert seen["config"].slam.ba.fused is False
    assert "save_render_video" not in seen["config"].output
    assert seen["fps"] == 8
    assert result["expected_frame_count"] == 8
    assert result["frame_indices"].tolist() == [0, 2]
    outputs = result["output_file_paths"]
    assert outputs[result["prepared_video"]].is_file()
    first_png = cv2.imread(str(outputs["decoded_frames/00001.png"]))
    np.testing.assert_array_equal(seen["pixels"], first_png)
    np.testing.assert_allclose(
        first_png, _frames(outputs[result["prepared_video"]])[0], rtol=0, atol=3
    )
    assert "native/vipe/input_slam_map.pt" in outputs
    intrinsic = json.loads(outputs["camera_intrinsic.json"].read_text().splitlines()[0])
    assert intrinsic["camera_type"] == "mei"
    assert intrinsic["xi"] == pytest.approx(0.1)
    assert len(intrinsic["matrix"]) == 3
    assert len(json.loads(outputs["camera_extrinsic_c2w.json"].read_text().splitlines()[0])) == 3


def test_vipe_font_fallback_restores_on_pipeline_failure_and_preserves_other_errors() -> None:
    from PIL import ImageFont

    original = ImageFont.truetype
    with (
        pytest.raises(OSError, match="visualization write failed"),
        vipe._visualization_font_fallback(True),
    ):
        raise OSError("visualization write failed")
    assert ImageFont.truetype is original
    with vipe._visualization_font_fallback(True), pytest.raises(ValueError, match="font size"):
        ImageFont.truetype("missing-font.ttf", 0)
    assert ImageFont.truetype is original
    with vipe._visualization_font_fallback(False):
        assert ImageFont.truetype is original


@pytest.mark.parametrize(
    "override",
    [
        "pipeline.init.api_key=private",
        "pipeline.init.api-key=private",
        "pipeline.init.token=${oc.env:MY_TOKEN}",
        "pipeline.init.model=${oc.env:MODEL}",
    ],
)
def test_vipe_overrides_reject_credentials_and_environment_interpolation(override: str) -> None:
    with pytest.raises(ValueError, match="credentials|environment"):
        vipe.VipeCameraPoseOperator(hydra_overrides=[override])


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), float("-inf")])
def test_vipe_episode_fps_must_be_finite(fps: float) -> None:
    from recipe.common.core import DataInvariantError, Episode, EpisodeRef, SourceRef

    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="test",
                dataset_uri="file:///source",
                episode_key="0",
                source_order=0,
            )
        ),
        metadata={"fps": fps},
    )
    with pytest.raises(DataInvariantError, match="fps"):
        vipe._episode_fps(episode)


def test_vipe_sparse_camera_interpolation_uses_shortest_rotation_and_holds_endpoints() -> None:
    from scipy.spatial.transform import Rotation

    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[:, :3, :3] = Rotation.from_euler("z", [[170], [-170]], degrees=True).as_matrix()
    poses[:, 0, 3] = [0, 4]
    result = vipe._interpolate_camera_window(
        {
            "frame_indices": np.array([1, 3]),
            "expected_frame_count": 5,
            "c2w": poses,
            "intrins": np.array([[100, 100, 10, 10], [200, 200, 20, 20]]),
            "height": 32,
            "width": 48,
        }
    )
    np.testing.assert_allclose(result["c2w"][:, 0, 3], [0, 0, 2, 4, 4])
    np.testing.assert_allclose(result["c2w"][2, :3, :3], np.diag([-1, -1, 1]), atol=1e-6)
    np.testing.assert_allclose(result["intrins"][:, 0], [100, 100, 150, 200, 200])
    assert result["frame_indices"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("stationary", [False, True])
def test_vipe_camera_alignment_recovers_world_gauge_and_handles_static_overlap(
    stationary: bool,
) -> None:
    from scipy.spatial.transform import Rotation

    reference = np.repeat(np.eye(4)[None], 4, axis=0)
    reference[:, :3, :3] = Rotation.from_euler(
        "y", [[0], [10], [20], [30]], degrees=True
    ).as_matrix()
    reference[:, 0, 3] = [2, 2, 2, 2] if stationary else [0, 1, 2, 3]
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    translation = np.array([5, -3, 2])
    scale = 1 if stationary else 2
    local = reference.copy()
    local[:, :3, :3] = rotation.T @ reference[:, :3, :3]
    local[:, :3, 3] = (reference[:, :3, 3] - translation) @ rotation / scale
    aligned, transform = vipe._align_camera_window(reference, local, len(reference))
    np.testing.assert_allclose(aligned, reference, atol=1e-6)
    assert transform["scale"] == pytest.approx(scale)


def test_vipe_camera_alignment_rejects_inverted_motion_scale() -> None:
    reference = np.repeat(np.eye(4)[None], 3, axis=0)
    reference[:, 0, 3] = [0, 1, 2]
    local = reference.copy()
    local[:, 0, 3] *= -1
    with pytest.raises(ValueError, match="scale"):
        vipe._align_camera_window(reference, local, 3)


def test_vipe_overlap_blending_interpolates_rotations_on_so3() -> None:
    from scipy.spatial.transform import Rotation

    first = np.repeat(np.eye(4)[None], 3, axis=0)
    second = first.copy()
    second[:, :3, :3] = Rotation.from_euler("z", [[90], [90], [90]], degrees=True).as_matrix()
    second[:, 0, 3] = 2
    blended = vipe._blend_camera_overlap(first, second)
    np.testing.assert_allclose(blended[:, 0, 3], [0, 1, 2])
    np.testing.assert_allclose(
        blended[1, :3, :3], Rotation.from_euler("z", 45, degrees=True).as_matrix(), atol=1e-6
    )


@pytest.mark.parametrize("mode", ["python", "cli"])
@pytest.mark.parametrize("frame_count", [120, 121, 246])
def test_vipe_long_media_bounds_inference_and_feeds_complete_dynhamer_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, frame_count: int
) -> None:
    from scipy.spatial.transform import Rotation

    from recipe.govern.stages.operators import encode_operator_file
    from recipe.govern.stages.operators.dynhamer_hand_pose import _write_vipe_camera_input

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    calls: list[tuple[int, np.ndarray]] = []
    created: list[object] = []

    def model_output(root: Path, count: int, first_frame: np.ndarray) -> None:
        assert count <= 120, "VIPE received more than 60 seconds at 2 fps"
        start = len(calls) * 110
        calls.append((count, first_frame))
        indices = np.unique([0, count // 2, count - 1])
        global_indices = start + indices
        poses = np.repeat(np.eye(4)[None], len(indices), axis=0)
        poses[:, :3, :3] = Rotation.from_euler(
            "z", (global_indices * 0.2)[:, None], degrees=True
        ).as_matrix()
        poses[:, 0, 3] = global_indices * 0.01
        if start:
            gauge = Rotation.from_euler("z", 90, degrees=True).as_matrix()
            poses[:, :3, :3] = gauge.T @ poses[:, :3, :3]
            poses[:, :3, 3] = (poses[:, :3, 3] - [5, -3, 2]) @ gauge / 2
        (root / "pose").mkdir(parents=True)
        (root / "intrinsics").mkdir()
        np.savez(root / "pose/input.npz", inds=indices, data=poses)
        np.savez(
            root / "intrinsics/input.npz",
            inds=indices,
            data=np.tile([40, 40, 24, 16], (len(indices), 1)),
        )
        (root / "intrinsics/input_camera.txt").write_text(
            "".join(f"{index}: PINHOLE\n" for index in indices)
        )

    class Frames:
        def __init__(self, path: Path, **kwargs: object) -> None:
            self.path = path

    class Processed:
        def __init__(self, frames: Frames, processors: list[object]) -> None:
            self.frames = frames

        def cache(self, **kwargs: object) -> Processed:
            return self

    class Pipeline:
        out_path: Path

        def run(self, stream: Processed) -> None:
            paths = sorted(stream.frames.path.glob("*.png"))
            model_output(self.out_path, len(paths), cv2.imread(str(paths[0])))

    def load_pipeline(
        *args: object,
    ) -> tuple[Pipeline, dict[str, str], type[Frames], type[Processed]]:
        pipeline = Pipeline()
        created.append(pipeline)
        return pipeline, {"upstream": "test-public"}, Frames, Processed

    monkeypatch.setattr(vipe, "_load_vipe_python_pipeline", load_pipeline)
    monkeypatch.setitem(sys.modules, "vipe", SimpleNamespace(__version__="test-public"))
    run_checked = vipe._run_checked

    def run(command: list[str], label: str) -> None:
        if command[0] == "vipe":
            frames = _frames(Path(command[2]))
            model_output(Path(command[4]), len(frames), frames[0])
        else:
            if label == "lossless window extraction":
                assert "-ss" in command, (
                    "window extraction must seek instead of decoding the prefix"
                )
                assert command.index("-ss") < command.index("-i")
                assert "-frames:v" in command
            run_checked(command, label)

    monkeypatch.setattr(vipe, "_run_checked", run)
    which = shutil.which
    monkeypatch.setattr(
        vipe.shutil, "which", lambda name: "/stub/vipe" if name == "vipe" else which(name)
    )
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=48x32:rate=2:duration={frame_count / 2}",
            "-c:v",
            "libx264",
            str(source),
        ],
        check=True,
    )
    work = tmp_path / "work"
    work.mkdir()
    result = vipe._create_vipe_backend("default", mode, False, False, False, ())(
        source, 2, None, None, work
    )
    files = vipe._output_files(result, work)
    prepared_frames = _frames(files[result["prepared_video"]])
    assert len(prepared_frames) == result["expected_frame_count"] == frame_count
    assert len(calls) == (1 if frame_count == 120 else 2 if frame_count == 121 else 3)
    for index, (_, first) in enumerate(calls):
        start = index * 110
        expected = (
            cv2.imread(str(files[f"decoded_frames/{start + 1:05d}.png"]))
            if mode == "python"
            else prepared_frames[start]
        )
        np.testing.assert_array_equal(first, expected)
    assert len(created) == (1 if mode == "python" else 0)
    if frame_count > 120:
        assert result["frame_indices"].tolist() == list(range(frame_count))
        np.testing.assert_allclose(result["c2w"][:, 0, 3], np.arange(frame_count) * 0.01, atol=2e-5)
        np.testing.assert_allclose(result["c2w"][:, 1:3, 3], 0, atol=2e-5)
        camera_file = _write_vipe_camera_input(
            encode_operator_file("pose.npz", vipe._encode_pose_npz(result)), tmp_path / "camera"
        )
        with np.load(camera_file) as camera:
            assert camera["w2c"].shape == (frame_count, 4, 4)
            np.testing.assert_allclose(np.linalg.inv(camera["w2c"]), result["c2w"], atol=1e-6)
        assert len(result["chunks"]) == len(calls)
        assert "vipe_chunks.json" in files


@pytest.mark.parametrize("fault", ["none", "model", "missing", "inference", "decoded", "fps"])
def test_vipe_window_optional_artifacts_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    prepared = tmp_path / "prepared.mp4"
    metadata = {"expected_frame_count": 121, "width": 48, "height": 32, "fps": 2.0}
    monkeypatch.setattr(vipe, "_video_metadata", lambda _: metadata)
    native = tmp_path / "native"
    native.mkdir()
    calls = 0

    def run(start: int, stop: int, output: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2 and fault == "inference":
            raise RuntimeError("window inference failed")
        _native_outputs(output)
        if calls == 2 and fault == "missing":
            (output / "pose/input.npz").unlink()
        if calls == 2 and fault == "model":
            indices = np.array([0, 2])
            np.savez(output / "intrinsics/input.npz", inds=indices, data=np.ones((2, 4)))
            (output / "intrinsics/input_camera.txt").write_text("0: PINHOLE\n2: PINHOLE\n")

    if fault != "none":
        messages = {
            "model": "same camera model",
            "missing": "pose",
            "inference": "window inference failed",
            "decoded": "frame count",
            "fps": "at least two frames",
        }
        with pytest.raises((ValueError, RuntimeError), match=messages[fault]):
            vipe._run_vipe_windows(
                prepared,
                120 if fault == "decoded" else 121,
                native,
                0.01 if fault == "fps" else 2,
                run,
                True,
                True,
            )
        assert not (native / "pose/input.npz").exists()
        assert not (tmp_path / "vipe_chunks.json").exists()
        if fault in {"decoded", "fps"}:
            assert calls == 0
        return

    result = vipe._run_vipe_windows(prepared, 121, native, 2, run, True, True)
    files = result["output_file_paths"]
    assert calls == 2
    for index in (0, 1):
        prefix = f"native/chunks/{index:05d}"
        assert files[f"{prefix}/vipe/input_slam_map.pt"].read_bytes() == b"native"
        assert files[f"{prefix}/rgb/input.mp4"].read_bytes() == b"native"
    manifest = json.loads(files["vipe_chunks.json"].read_text())
    assert manifest["expected_frame_count"] == 121
    assert manifest["observed_frame_count"] == 4
    assert [(v["start_frame"], v["stop_frame"]) for v in manifest["chunks"]] == [
        (0, 120),
        (110, 121),
    ]
    with np.load(native / "pose/input.npz") as poses:
        assert poses["inds"].tolist() == list(range(121))


def test_vipe_single_pose_interpolation_retains_static_camera() -> None:
    result = vipe._interpolate_camera_window(
        {
            "c2w": np.eye(4)[None],
            "intrins": np.ones((1, 4)),
            "frame_indices": np.array([2]),
            "expected_frame_count": 4,
            "width": 48,
            "height": 32,
        }
    )
    np.testing.assert_array_equal(result["c2w"], np.repeat(np.eye(4)[None], 4, axis=0))
