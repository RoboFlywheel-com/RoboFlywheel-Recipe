from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from recipe.common.core import (
    DatasetManifest,
    DatasetTask,
    Episode,
    EpisodeMedia,
    EpisodeRef,
    EpisodeTask,
    SourceRef,
)
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind
from recipe.common.media._artifacts import read_operator_file
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages.datasets.fisheye_calibration import (
    FisheyeCalibrationStage,
    collect_video_stats,
    fit_intrinsics,
)
from recipe.schema import Recipe


def _dataset(root: Path) -> DatasetTask:
    meta = root / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "robot_type": "test",
                "total_episodes": 3,
                "total_frames": 3,
                "chunks_size": 1000,
                "fps": 5,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": (
                    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
                ),
                "features": {"observation.images.ego": {"dtype": "video", "shape": [16, 16, 3]}},
            }
        ),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "tasks": ["test"], "length": 1}) + "\n"
            for index in range(3)
        ),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text('{"task_index": 0, "task": "test"}\n', encoding="utf-8")
    for index in range(3):
        video = root / f"videos/chunk-000/observation.images.ego/episode_{index:06d}.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"video")
    root = root.resolve()
    return DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=root.as_uri(),
            episode_index_uri=(root / "meta/episodes.jsonl").as_uri(),
        )
    )


def test_recipe_registry_binds_video_undistortion_chain() -> None:
    registry = create_builtin_registry()
    stage = registry.create(
        "fisheye_calibration",
        kind=ComponentKind.STAGE,
        parameters={"stream": "observation.images.ego"},
    )
    operator = registry.create(
        "video_undistortion",
        kind=ComponentKind.OPERATOR,
        parameters={"stream": "observation.images.ego"},
    )

    assert stage.name == "fisheye_calibration"
    assert operator.name == "video_undistortion"


def test_recipe_requires_one_calibration_only_when_intrinsics_are_missing(tmp_path: Path) -> None:
    document = {
        "recipe": {"name": "undistortion", "schema_version": "1.0"},
        "govern": {
            "video": {
                "reader": {"type": "lerobot", "paths": [str(tmp_path)]},
                "pipeline": [{"video_undistortion": {"stream": "observation.images.ego"}}],
                "writer": {"type": "governance_sidecar"},
            }
        },
    }
    registry = create_builtin_registry()
    govern = document["govern"]["video"]

    with pytest.raises(ConfigurationError, match="fisheye_calibration"):
        Recipe.from_dict(document).govern[0][1].bind(registry)

    govern["reader"]["dataset_pipeline"] = [
        {"fisheye_calibration": {"stream": "observation.images.ego"}},
        {"fisheye_calibration": {"stream": "observation.images.ego"}},
    ]
    with pytest.raises(ConfigurationError, match="exactly one"):
        Recipe.from_dict(document).govern[0][1].bind(registry)

    govern["reader"].pop("dataset_pipeline")
    govern["pipeline"][0]["video_undistortion"]["intrinsics_path"] = "intrinsics.json"
    assert Recipe.from_dict(document).govern[0][1].bind(registry).dataset_stages == ()


def test_calibration_samples_one_stream_and_publishes_checked_intrinsics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _dataset(tmp_path)
    from recipe.govern.stages.datasets import fisheye_calibration as module

    seen: list[str] = []

    def collect(path: Path) -> dict[str, object]:
        seen.append(path.name)
        return {"width": 16, "height": 16, "circle": {}, "chains": []}

    monkeypatch.setattr(module, "collect_video_stats", collect)
    monkeypatch.setattr(
        module,
        "fit_intrinsics",
        lambda stats, fov_degrees: (
            {"fx": 10.0, "fy": 10.0, "u0": 8.0, "v0": 8.0, "alpha": 0.7, "beta": 1.0},
            {"quality_gate_reasons": [], "n_videos": len(stats), "fov_degrees": fov_degrees},
        ),
    )
    result = FisheyeCalibrationStage(stream="observation.images.ego", max_videos=2).process(task)

    assert seen == ["episode_000000.mp4", "episode_000002.mp4"]
    report = result.operator_results["fisheye_calibration"]
    assert report["success"] is True
    assert report["intrinsics"]["alpha"] == 0.7
    assert report["sampled_episode_indices"] == [0, 2]
    assert task.operator_results == {}


def test_calibration_rejects_failed_quality_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _dataset(tmp_path)
    from recipe.govern.stages.datasets import fisheye_calibration as module

    monkeypatch.setattr(module, "collect_video_stats", lambda path: {"video": str(path)})
    monkeypatch.setattr(
        module,
        "fit_intrinsics",
        lambda stats, fov_degrees: ({"fx": 10.0}, {"quality_gate_reasons": ["too few chains"]}),
    )
    report = FisheyeCalibrationStage(stream="observation.images.ego").process(task)

    assert report.operator_results["fisheye_calibration"]["success"] is False
    assert "intrinsics" not in report.operator_results["fisheye_calibration"]


def test_calibration_reports_explicit_fov_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _dataset(tmp_path)
    from recipe.govern.stages.datasets import fisheye_calibration as module

    monkeypatch.setattr(module, "collect_video_stats", lambda path: {"video": str(path)})
    monkeypatch.setattr(
        module,
        "fit_intrinsics",
        lambda stats, fov_degrees: ({"fx": 10.0}, {"quality_gate_reasons": []}),
    )

    report = FisheyeCalibrationStage(stream="observation.images.ego", fov_degrees=180).process(task)

    assert report.operator_results["fisheye_calibration"]["fov_source"] == "recipe"


def test_fit_intrinsics_recovers_seucm_from_multiple_straight_lines() -> None:
    alpha = 0.7
    focal = 280.0
    center = np.array([320.0, 240.0])
    chains = []
    for angle in np.linspace(0.1, 2.9, 16):
        normal = np.array([np.cos(angle), np.sin(angle), 0.25])
        normal /= np.linalg.norm(normal)
        u = np.cross(normal, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(u, normal)
        rays = np.array([u * t + v for t in np.linspace(-0.8, 0.8, 24)])
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        denominator = alpha + (1 - alpha) * rays[:, 2]
        pixels = rays[:, :2] * focal / denominator[:, None] + center
        chains.append(pixels)
    stats = [
        {
            "width": 640,
            "height": 480,
            "circle": {"cx": 320.0, "cy": 240.0, "r": 400.0, "rms": 0.1, "coverage": 0.5},
            "chains": chains[:8],
        },
        {
            "width": 640,
            "height": 480,
            "circle": {"cx": 320.0, "cy": 240.0, "r": 400.0, "rms": 0.1, "coverage": 0.5},
            "chains": chains[8:],
        },
    ]

    intrinsics, metrics = fit_intrinsics(stats, 180.0)

    assert metrics["quality_gate_reasons"] == []
    assert intrinsics["fx"] == pytest.approx(focal, rel=0.05)
    assert intrinsics["alpha"] == pytest.approx(alpha, abs=0.05)


def test_collect_video_stats_detects_a_visible_image_circle(tmp_path: Path) -> None:
    video = tmp_path / "circle.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (320, 320))
    assert writer.isOpened()
    try:
        for index in range(4):
            frame = np.zeros((320, 320, 3), dtype=np.uint8)
            cv2.circle(frame, (155, 163), 120, (90, 90, 90), -1)
            cv2.line(frame, (50, 120 + index), (260, 120 + index), (220, 220, 220), 2)
            writer.write(frame)
    finally:
        writer.release()

    stats = collect_video_stats(video)

    assert stats["circle"]["cx"] == pytest.approx(155, abs=5)
    assert stats["circle"]["cy"] == pytest.approx(163, abs=5)
    assert stats["circle"]["r"] == pytest.approx(120, abs=5)


def _write_fisheye_video(video: Path) -> None:
    codec = "mp4v" if video.suffix == ".mp4" else "MJPG"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*codec), 5.0, (640, 640))
    assert writer.isOpened()
    try:
        for angle in np.linspace(0.1, 2.9, 16):
            frame = np.zeros((640, 640, 3), dtype=np.uint8)
            cv2.circle(frame, (320, 320), 250, (90, 90, 90), -1)
            normal = np.array([np.cos(angle), np.sin(angle), 0.35])
            normal /= np.linalg.norm(normal)
            u = np.cross(normal, [0.0, 0.0, 1.0])
            u /= np.linalg.norm(u)
            v = np.cross(u, normal)
            rays = np.array([u * t + v for t in np.linspace(-0.8, 0.8, 400)])
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            pixels = rays[:, :2] * 175 / (0.7 + 0.3 * rays[:, 2])[:, None] + 320
            cv2.polylines(frame, [pixels.astype(np.int32)], False, (230, 230, 230), 2)
            writer.write(frame)
    finally:
        writer.release()


def test_video_statistics_can_drive_calibration(tmp_path: Path) -> None:
    video = tmp_path / "fisheye.avi"
    _write_fisheye_video(video)

    stats = collect_video_stats(video)
    intrinsics, metrics = fit_intrinsics([stats], 180.0)

    assert metrics["quality_gate_reasons"] == []
    assert intrinsics["fx"] == pytest.approx(175.0, rel=0.1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_dataset_calibration_to_episode_video_artifact(tmp_path: Path) -> None:
    task = _dataset(tmp_path)
    video = tmp_path / "videos/chunk-000/observation.images.ego/episode_000000.mp4"
    _write_fisheye_video(video)
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "undistortion", "schema_version": "1.0"},
            "govern": {
                "video": {
                    "reader": {
                        "type": "lerobot",
                        "paths": [str(tmp_path)],
                        "dataset_pipeline": [
                            {
                                "fisheye_calibration": {
                                    "stream": "observation.images.ego",
                                    "max_videos": 1,
                                }
                            }
                        ],
                    },
                    "pipeline": [
                        {
                            "video_undistortion": {
                                "stream": "observation.images.ego",
                                "output_size": 64,
                            }
                        }
                    ],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )
    bound = recipe.govern[0][1].bind(create_builtin_registry())
    stage = bound.dataset_stages[0]
    operator = bound.operators[0]
    assert stage.name == "govern.video/reader.dataset_pipeline.0.fisheye_calibration"
    assert operator.name == "govern.video/pipeline.0.video_undistortion"
    prepared = stage.process(task)
    assert prepared.operator_results[stage.name]["success"] is True

    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=tmp_path.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=16),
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
        metadata={"dataset_operator_results": prepared.operator_results},
    )
    operator.process(EpisodeTask.from_episodes([episode]))

    report = episode.metadata["operator_results"][operator.name]
    artifact = episode.metadata["operator_artifacts"][operator.name]
    output = tmp_path / "undistorted.mp4"
    output.write_bytes(
        read_operator_file(
            next(file for file in artifact["files"] if file["name"] == "video.mp4"), None
        )
    )
    (tmp_path / "calibration_report.json").write_text(
        json.dumps(prepared.operator_results[stage.name], indent=2), encoding="utf-8"
    )
    (tmp_path / "undistortion_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    assert report["intrinsic_source"] == "fisheye_calibration"
    assert report["output_frames"] == 16
    assert output.stat().st_size > 0
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 16
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 64
    finally:
        capture.release()


def test_calibration_refuses_to_mix_different_camera_circles() -> None:
    stats = [
        {
            "width": 640,
            "height": 480,
            "circle": {"cx": center, "cy": 240.0, "r": 200.0, "rms": 0.1, "coverage": 0.5},
            "chains": [],
        }
        for center in (320.0, 420.0)
    ]

    with pytest.raises(ValueError, match="different camera"):
        fit_intrinsics(stats, 180.0)


def test_calibration_materializes_object_storage_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_task = _dataset(tmp_path)
    uri = "oss://bucket/dataset"
    task = DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=uri,
            episode_index_uri=f"{uri}/meta/episodes.jsonl",
        )
    )
    video = tmp_path / "videos/chunk-000/observation.images.ego/episode_000000.mp4"
    video.unlink()
    calls = []

    def load(dataset_uri: str, relative_path: str) -> Path:
        calls.append((dataset_uri, relative_path))
        video.write_bytes(b"downloaded")
        return video

    from recipe.govern.stages.datasets import fisheye_calibration as module

    monkeypatch.setattr(
        module, "collect_video_stats", lambda path: {"width": 16, "height": 16, "chains": []}
    )
    monkeypatch.setattr(
        module,
        "fit_intrinsics",
        lambda stats, fov_degrees: (
            {"fx": 10.0, "fy": 10.0, "u0": 8.0, "v0": 8.0, "alpha": 0.7, "beta": 1.0},
            {"quality_gate_reasons": []},
        ),
    )
    stage = FisheyeCalibrationStage(
        stream="observation.images.ego",
        max_videos=1,
        dataset_root_resolver=lambda _uri: tmp_path,
        dataset_artifact_loader=load,
    )

    assert stage.process(task).operator_results["fisheye_calibration"]["success"] is True
    assert calls == [(uri, "videos/chunk-000/observation.images.ego/episode_000000.mp4")]
    assert local_task.operator_results == {}
