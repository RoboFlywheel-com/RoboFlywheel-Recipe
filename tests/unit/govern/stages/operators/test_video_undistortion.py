from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.media._artifacts import read_operator_file
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.stages.operators.video_undistortion import VideoUndistortionOperator


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (16, 16))
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for value in range(4):
            writer.write(np.full((16, 16, 3), value * 30, dtype=np.uint8))
    finally:
        writer.release()


def _task(video: Path) -> EpisodeTask:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=video.parent.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=4),
        media={
            "observation.images.ego": EpisodeMedia(
                source_ref=ArtifactRef(
                    location=StorageLocation(
                        uri=video.resolve().as_uri(),
                        backend=StorageBackend.POSIX,
                        scope=StorageScope.NODE_LOCAL,
                        role=StorageRole.ARTIFACT,
                    ),
                    kind="media",
                    size_bytes=video.stat().st_size,
                    state=ArtifactState.PRESENT_UNVERIFIED,
                )
            )
        },
    )
    return EpisodeTask.from_episodes([episode])


def test_fisheye_intrinsic_and_seucm_map_match_aidata() -> None:
    intrinsic = VideoUndistortionOperator.intrinsic_matrix({"fx": 10, "fy": 11, "u0": 7, "v0": 8})

    map_x, map_y, new_intrinsic = VideoUndistortionOperator.build_seucm_map(
        intrinsic, alpha=0.5, beta=1.0, output_size=8, fov_degrees=90
    )

    assert intrinsic.tolist() == [[10.0, 0.0, 7.0], [0.0, 11.0, 8.0], [0.0, 0.0, 1.0]]
    assert map_x.shape == map_y.shape == (8, 8)
    assert new_intrinsic[0, 0] == pytest.approx(4.0)
    assert new_intrinsic[0, 2] == pytest.approx(4.0)


def test_video_undistortion_selects_wrist_semantic_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "source.avi"
    intrinsics = tmp_path / "intrinsics.json"
    _write_video(video)
    intrinsics.write_text("{}", encoding="utf-8")
    episode = _task(video).episodes[0]
    episode.media["a_main"] = episode.media["observation.images.ego"]
    episode.media["z_wrist"] = episode.media["observation.images.ego"]
    episode.metadata["dataset_operator_results"] = {
        "dataset_semantic_parsing": {
            "main_video_view": [{"key_name": "a_main", "type": "image", "distort": "common"}],
            "wrist_video_view": [{"key_name": "raw_wrist", "type": "image", "distort": "fisheye"}],
            "other_video_view": [],
        }
    }
    episode.metadata["source_to_episode_fields"] = {"raw_wrist": "z_wrist"}

    def fake_undistort(
        _self: VideoUndistortionOperator, _video: Path, _payload: dict[str, object], output: Path
    ) -> dict[str, object]:
        (output / "video.mp4").write_bytes(b"video")
        (output / "intrinsics.txt").write_text("10 10 8 8\n", encoding="utf-8")
        return {"output_frames": 4, "output_projection": "rectilinear"}

    monkeypatch.setattr(VideoUndistortionOperator, "_undistort", fake_undistort)
    operator = VideoUndistortionOperator(intrinsics_path=str(intrinsics))
    operator.setup_on_node()
    operator.process(EpisodeTask.from_episodes([episode]))

    assert episode.metadata["operator_artifacts"]["video_undistortion"]["stream"] == "z_wrist"


def test_video_undistortion_uses_quality_gated_dataset_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "source.avi"
    _write_video(video)
    episode = _task(video).episodes[0]
    episode.metadata["dataset_operator_results"] = {
        "fisheye_calibration": {
            "success": True,
            "stream": "observation.images.ego",
            "intrinsics": {"fx": 12, "fy": 12, "u0": 8, "v0": 8, "alpha": 0.7, "beta": 1},
            "calibration_metrics": {"quality_gate_reasons": []},
        }
    }
    seen = []

    def fake_undistort(
        _self: VideoUndistortionOperator, _video: Path, payload: dict[str, object], output: Path
    ) -> dict[str, object]:
        seen.append(payload)
        (output / "video.mp4").write_bytes(b"video")
        (output / "intrinsics.txt").write_text("10 10 8 8\n", encoding="utf-8")
        return {"output_frames": 4, "output_projection": "rectilinear"}

    monkeypatch.setattr(VideoUndistortionOperator, "_undistort", fake_undistort)
    operator = VideoUndistortionOperator(stream="observation.images.ego")
    operator.process(EpisodeTask.from_episodes([episode]))

    assert seen[0]["alpha"] == 0.7
    assert episode.metadata["operator_results"]["video_undistortion"]["intrinsic_source"] == (
        "fisheye_calibration"
    )


def test_explicit_intrinsics_take_priority_over_dataset_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "source.avi"
    intrinsics = tmp_path / "intrinsics.json"
    _write_video(video)
    intrinsics.write_text(
        json.dumps({"fx": 13, "fy": 13, "u0": 8, "v0": 8, "alpha": 0.7, "beta": 1}),
        encoding="utf-8",
    )
    episode = _task(video).episodes[0]
    episode.metadata["dataset_operator_results"] = {
        "govern.video/reader.dataset_pipeline.0.fisheye_calibration": {
            "success": False,
            "stream": "observation.images.ego",
        }
    }
    seen = []

    def fake_undistort(
        _self: VideoUndistortionOperator, _video: Path, payload: dict[str, object], output: Path
    ) -> dict[str, object]:
        seen.append(payload)
        (output / "video.mp4").write_bytes(b"video")
        (output / "intrinsics.txt").write_text("10 10 8 8\n", encoding="utf-8")
        return {"output_frames": 4, "output_projection": "rectilinear"}

    monkeypatch.setattr(VideoUndistortionOperator, "_undistort", fake_undistort)
    operator = VideoUndistortionOperator(
        stream="observation.images.ego", intrinsics_path=str(intrinsics)
    )
    operator.process(EpisodeTask.from_episodes([episode]))

    assert seen[0]["fx"] == 13
    assert episode.metadata["operator_results"][operator.name]["intrinsic_source"] == (
        "intrinsics_path"
    )


def test_duplicate_calibration_results_for_one_stream_are_rejected(tmp_path: Path) -> None:
    video = tmp_path / "source.avi"
    _write_video(video)
    episode = _task(video).episodes[0]
    report = {
        "success": True,
        "stream": "observation.images.ego",
        "intrinsics": {"fx": 12, "fy": 12, "u0": 8, "v0": 8, "alpha": 0.7, "beta": 1},
        "calibration_metrics": {"quality_gate_reasons": []},
    }
    episode.metadata["dataset_operator_results"] = {
        "fisheye_calibration": report,
        "govern.video/reader.dataset_pipeline.1.fisheye_calibration": report,
    }

    with pytest.raises(Exception, match="multiple fisheye calibrations"):
        VideoUndistortionOperator(stream="observation.images.ego").process(
            EpisodeTask.from_episodes([episode])
        )


@pytest.mark.parametrize("success,stream", [(False, "observation.images.ego"), (True, "other")])
def test_video_undistortion_rejects_unusable_dataset_calibration(
    tmp_path: Path, success: bool, stream: str
) -> None:
    video = tmp_path / "source.avi"
    _write_video(video)
    episode = _task(video).episodes[0]
    episode.metadata["dataset_operator_results"] = {
        "fisheye_calibration": {
            "success": success,
            "stream": stream,
            "intrinsics": {"fx": 12, "fy": 12, "u0": 8, "v0": 8, "alpha": 0.7, "beta": 1},
            "calibration_metrics": {"quality_gate_reasons": []},
        }
    }
    operator = VideoUndistortionOperator(stream="observation.images.ego")

    with pytest.raises(Exception, match="successful calibration"):
        operator.process(EpisodeTask.from_episodes([episode]))


def test_fisheye_intrinsic_rejects_non_finite_focal_length() -> None:
    with pytest.raises(ValueError, match="positive"):
        VideoUndistortionOperator.intrinsic_matrix({"fx": float("nan"), "fy": 12, "u0": 8, "v0": 8})


def test_video_undistortion_uses_aidata_defaults_and_opencv_model() -> None:
    operator = VideoUndistortionOperator(
        intrinsics_path="intrinsics.json", camera_model="opencv_fisheye"
    )

    assert operator.name == "video_undistortion"
    assert operator.output_size is None
    assert operator.output_fps is None
    assert operator.rotate_180 is False
    assert operator.crf == 15
    assert operator.output_projection == "stereographic"
    old = np.array([[12.0, 0, 8], [0, 12, 8], [0, 0, 1]])
    one, two, new = operator.build_opencv_fisheye_map(
        old, np.zeros(4), (16, 16), source_size=(16, 16)
    )
    assert one.shape[:2] == two.shape[:2] == (16, 16)
    assert new[0, 0] == pytest.approx(12)


def test_video_undistortion_supports_aspect_preserving_and_explicit_square_output() -> None:
    short_side = VideoUndistortionOperator(intrinsics_path="intrinsics.json", output_size=100)
    square = VideoUndistortionOperator(intrinsics_path="intrinsics.json", output_size=[100, 100])

    assert short_side._output_dimensions(200, 100) == (200, 100)
    assert square._output_dimensions(200, 100) == (100, 100)


def test_opencv_fisheye_requires_complete_distortion_coefficients() -> None:
    with pytest.raises(ValueError, match="four D coefficients"):
        VideoUndistortionOperator._opencv_fisheye_params({"fx": 12, "fy": 12, "u0": 8, "v0": 8})


def test_video_undistortion_accepts_yaml_output_dimensions() -> None:
    operator = VideoUndistortionOperator(intrinsics_path="intrinsics.json", output_size=[32, 24])

    assert operator._output_dimensions(16, 16) == (32, 24)


@pytest.mark.parametrize(
    "settings,match",
    [({"rotate_180": "false"}, "rotate_180"), ({"crf": 99}, "crf")],
)
def test_video_undistortion_rejects_invalid_encoding_settings(
    settings: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        VideoUndistortionOperator(intrinsics_path="intrinsics.json", **settings)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.parametrize("projection", ["rectilinear", "stereographic"])
def test_video_undistortion_publishes_video_intrinsics_and_report(
    tmp_path: Path, projection: str
) -> None:
    video = tmp_path / "source.avi"
    intrinsic_path = tmp_path / "intrinsic.json"
    _write_video(video)
    intrinsic_path.write_text(
        json.dumps({"fx": 12, "fy": 12, "cx": 8, "cy": 8, "alpha": 0.5, "beta": 1.0}),
        encoding="utf-8",
    )
    task = _task(video)
    operator = VideoUndistortionOperator(
        stream="observation.images.ego",
        intrinsics_path=str(intrinsic_path),
        output_size=16,
        output_fps=5,
        rotate_180=False,
        output_projection=projection,
    )
    operator.setup_on_node()

    operator.process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["video_undistortion"]
    assert report["success"] is True
    assert report["input_frames"] == report["output_frames"] == 4
    assert report["width"] == report["height"] == 16
    assert report["output_projection"] == projection
    artifact = episode.metadata["operator_artifacts"]["video_undistortion"]
    assert artifact["output_projection"] == projection
    assert [file["name"] for file in artifact["files"]] == [
        "intrinsics.txt",
        "report.json",
        "video.mp4",
    ]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_video_undistortion_encodes_source_fps_and_opencv_intrinsics(tmp_path: Path) -> None:
    video = tmp_path / "source.avi"
    intrinsic_path = tmp_path / "intrinsic.json"
    _write_video(video)
    intrinsic_path.write_text(
        json.dumps({"K": [[12, 0, 8], [0, 12, 8], [0, 0, 1]], "D": [0, 0, 0, 0]}),
        encoding="utf-8",
    )
    task = _task(video)
    operator = VideoUndistortionOperator(
        stream="observation.images.ego",
        intrinsics_path=str(intrinsic_path),
        camera_model="opencv_fisheye",
    )
    operator.process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["video_undistortion"]
    assert report["output_fps"] == pytest.approx(5)
    assert report["width"] == report["height"] == 16
    assert report["camera_model"] == "opencv_fisheye"
    assert report["output_projection"] == "rectilinear"
    artifact = episode.metadata["operator_artifacts"]["video_undistortion"]
    assert artifact["output_projection"] == "rectilinear"
    encoded = next(file for file in artifact["files"] if file["name"] == "video.mp4")
    output = tmp_path / "output.mp4"
    output.write_bytes(read_operator_file(encoded, None))
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    finally:
        capture.release()
