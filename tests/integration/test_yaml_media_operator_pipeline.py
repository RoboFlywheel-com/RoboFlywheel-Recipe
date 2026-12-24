import json
import shutil
from importlib import import_module
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.media._artifacts import materialize_operator_file, read_operator_file
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.governance.frame_detections import load_frame_index, read_frame_hit
from recipe.govern.registry import create_builtin_registry
from recipe.govern.runner import run_govern_pipeline
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.lerobot_format import LeRobotV21Format

cv2 = import_module("cv2")
np = import_module("numpy")
pa = import_module("pyarrow")
pq = import_module("pyarrow.parquet")


def _write_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (16, 12),
    )
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for value in (40, 40, 80):
            writer.write(np.full((12, 16, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def _write_lerobot_dataset(root: Path) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "total_episodes": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.avi"
        ),
        "fps": 5,
        "features": {
            "action": {"dtype": "float32", "shape": [1]},
            "observation.state": {"dtype": "float32", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "camera": {"dtype": "video", "shape": [24, 32, 3]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        f"{json.dumps({'episode_index': 0, 'tasks': ['test'], 'length': 3})}\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'test'})}\n",
        encoding="utf-8",
    )
    data_path = root / "data/chunk-000/episode_000000.parquet"
    data_path.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": [[0.0], [0.1], [0.2]],
                "observation.state": [[-0.1], [0.0], [0.1]],
                "timestamp": [0.0, 0.2, 0.4],
                "frame_index": [0, 1, 2],
                "episode_index": [0, 0, 0],
                "index": [0, 1, 2],
                "task_index": [0, 0, 0],
            }
        ),
        data_path,
    )
    _write_video(root / "videos/chunk-000/camera/episode_000000.avi")


@pytest.mark.ray
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_yaml_video_undistortion_publishes_playable_artifacts(tmp_path: Path) -> None:
    sources = [tmp_path / name for name in ("first", "second")]
    for source in sources:
        write_lerobot_dataset(source, episode_count=1, video_key="camera")
    intrinsics = tmp_path / "intrinsics.json"
    intrinsics.write_text(
        json.dumps({"fx": 12, "fy": 12, "cx": 8, "cy": 8, "alpha": 0.5, "beta": 1.0}),
        encoding="utf-8",
    )
    recipe_path = tmp_path / "recipe.yaml"
    GovernSpec.from_dict(
        {
            "name": "video-undistortion",
            "reader": {"type": "lerobot", "paths": [str(source) for source in sources]},
            "pipeline": [
                {
                    "video_undistortion": {
                        "stream": "camera",
                        "intrinsics_path": str(intrinsics),
                        "output_size": [24, 24],
                        "output_fps": 30,
                        "rotate_180": True,
                        "crf": 20,
                        "output_projection": "rectilinear",
                    }
                }
            ],
            "writer": {"type": "governance_sidecar", "format": "parquet"},
        }
    ).to_yaml(recipe_path)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    result = run_govern_pipeline(
        recipe_path,
        registry=create_builtin_registry(artifact_store_factory=lambda: store),
        stores=StoreSet({"datasets": store}),
        governance_scratch_root=tmp_path / "governance-scratch",
        run_id="video-undistortion",
        environment={"EC_RUN_DIR": str(tmp_path / "run-control")},
    )

    assert result.total_episodes == 2
    for source in sources:
        _, (row,) = read_governance_file(
            source / "meta/roboflywheel/governance/video-undistortion.parquet",
            storage_format=GovernanceFormat.PARQUET,
        )
        (manifest_ref,) = row.artifact_refs
        with store.open_reader(manifest_ref.location) as reader:
            manifest = json.load(reader)
        assert manifest["operator_name"] == "video_undistortion"
        assert manifest["stream"] == "camera"
        assert manifest["source_ref"]["dataset_uri"] == source.as_uri()
        assert manifest["output_projection"] == "rectilinear"
        files = {item["name"]: item for item in manifest["files"]}
        assert set(files) == {"video.mp4", "intrinsics.txt", "report.json"}
        report = json.loads(read_operator_file(files["report.json"], store))
        assert report["success"] is True
        assert report["output_projection"] == "rectilinear"
        assert report["output_frames"] == 3
        with materialize_operator_file(files["video.mp4"], store) as video:
            capture = cv2.VideoCapture(str(video))
            try:
                assert capture.isOpened()
                assert capture.get(cv2.CAP_PROP_FPS) == 30
                assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
                success, frame = capture.read()
                assert success and frame.shape == (24, 24, 3)
            finally:
                capture.release()


def test_yaml_pipeline_runs_builtin_quality_operators_and_persists_results(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    recipe_path = tmp_path / "recipe.yaml"
    _write_lerobot_dataset(source)
    GovernSpec.from_dict(
        {
            "name": "video_operator_pipeline",
            "reader": {
                "type": "lerobot",
                "paths": [str(source)],
                "semantic_map": {},
                "validators": [],
            },
            "pipeline": [
                {
                    "action_trajectory_quality": {},
                    "outputs": {
                        "scores": [
                            "action_smoothness_score",
                            "action_path_efficiency_score",
                            "action_collision_score",
                            "action_joint_stability_score",
                            "action_gripper_consistency_score",
                            "action_actuator_saturation_score",
                            "action_sudden_change_score",
                            "action_trend_alignment_score",
                            "action_extreme_value_score",
                            "action_static_score",
                            "action_quality_score",
                        ],
                        "tags": [
                            "action_trajectory_evaluated",
                            "action_trajectory_passed",
                            "action_collision_detected",
                            "action_sudden_change_detected",
                            "action_extreme_value_detected",
                            "action_static_detected",
                        ],
                        "attributes": [
                            {"key": "action_quality_frame_count", "type": "int64"},
                            {"key": "action_quality_dimension_count", "type": "int64"},
                            {"key": "action_extreme_value_scope", "type": "string"},
                        ],
                    },
                },
                {
                    "episode_format_validation": {},
                    "outputs": {
                        "tags": ["format_evaluated", "format_passed", "format_has_warning"],
                        "attributes": [
                            {"key": "format_issue_count", "type": "int64"},
                            {"key": "format_error_count", "type": "int64"},
                            {"key": "format_warning_count", "type": "int64"},
                        ],
                    },
                },
                {
                    "video_quality": {
                        "sample_frame_interval": 1,
                        "emit_cpbd_score": True,
                        "emit_frame_change_candidates": True,
                        "frame_change_threshold": 25.0,
                    },
                    "outputs": {
                        "scores": [
                            "video_blur_score",
                            "video_cpbd_score",
                            "video_exposure_score",
                            "video_low_contrast_score",
                            "video_frozen_frame_score",
                            "video_dropped_frame_score",
                            "video_corrupted_frame_score",
                            "video_multiview_sync_offset_seconds",
                        ],
                        "tags": [
                            "video_quality_evaluated",
                            "video_quality_passed",
                            "video_quality_failed",
                            "video_blur_detected",
                            "video_exposure_detected",
                            "video_low_contrast_detected",
                            "video_frozen_frame_detected",
                            "video_dropped_frame_detected",
                            "video_corrupted_frame_detected",
                        ],
                        "attributes": [
                            {"key": "video_quality_stream_count", "type": "int64"},
                            {"key": "video_frame_change_candidate_count", "type": "int64"},
                            {"key": "video_frame_change_candidates_json", "type": "string"},
                        ],
                    },
                },
            ],
            "writer": {
                "type": "governance_sidecar",
                "format": "parquet",
            },
        }
    ).to_yaml(recipe_path)

    artifact_store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    result = run_govern_pipeline(
        recipe_path,
        stores=StoreSet({"datasets": artifact_store}),
        governance_scratch_root=tmp_path / "governance-scratch",
        run_id="video-operator-pipeline",
        environment={"EC_RUN_DIR": str(tmp_path / "run-control")},
    )

    assert result.total_episodes == 1
    assert LeRobotV21Format.is_dataset_root(source)
    assert LeRobotV21Format(source).episode_video_path("camera", 0).is_file()
    governance_path = source / "meta/roboflywheel/governance/video-operator-pipeline.parquet"
    assert "video_cpbd_score" in pq.read_schema(governance_path).names
    _, (row,) = read_governance_file(
        governance_path,
        storage_format=GovernanceFormat.PARQUET,
    )
    outputs = row.output_mapping
    assert outputs["action_trajectory_passed"] is True
    assert outputs["action_path_efficiency_score"] == pytest.approx(1.0)
    assert outputs["action_actuator_saturation_score"] == pytest.approx(1.0)
    assert 0.0 <= outputs["action_static_score"] <= 1.0
    assert outputs["format_passed"] is True
    assert outputs["format_has_warning"] is True
    assert outputs["format_error_count"] == 0
    assert outputs["format_warning_count"] == 1
    assert outputs["video_quality_passed"] is True
    assert outputs["video_quality_stream_count"] == 1
    assert outputs["video_cpbd_score"] == pytest.approx(1.0)
    assert outputs["video_frame_change_candidate_count"] == 1
    frame_changes = json.loads(str(outputs["video_frame_change_candidates_json"]))
    assert frame_changes["threshold"] == 25.0
    assert frame_changes["static_diff_downsample_factor"] == 4
    (candidate,) = frame_changes["streams"]["camera"]
    assert candidate["before_frame"] == 1 and candidate["after_frame"] == 2
    assert candidate["pixel_diff"] > 25.0
    assert candidate["pts_before_seconds"] == pytest.approx(0.2)
    assert candidate["pts_after_seconds"] == pytest.approx(0.4)
    assert not row.artifact_refs
    index = load_frame_index(artifact_store, source.resolve().as_uri(), "video-operator-pipeline")
    assert index["expected_episode_count"] == 1
    assert len(index["blocks"]) == 1
    assert result.datasets[0].frame_detection_index_ref is not None
    assert (
        len(
            list(
                (source / "meta/roboflywheel/frame-detections/video-operator-pipeline/tasks").glob(
                    "*.bin"
                )
            )
        )
        == 1
    )
    assert (
        read_frame_hit(
            index,
            row.episode_uid,
            "camera",
            0,
            "video.black",
            artifact_store,
            source.resolve().as_uri(),
        )
        is False
    )
    assert (
        read_frame_hit(
            index,
            row.episode_uid,
            None,
            0,
            "action.sudden_change",
            artifact_store,
            source.resolve().as_uri(),
        )
        is False
    )
    assert isinstance(
        read_frame_hit(
            index,
            row.episode_uid,
            None,
            0,
            "action.static",
            artifact_store,
            source.resolve().as_uri(),
        ),
        bool,
    )
