from __future__ import annotations

import base64
import json
import time
import tracemalloc
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import pytest
from tests.lerobot_test_data import corrupt_middle_video_packet, write_lerobot_dataset

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.media import LocalMediaFileStore, MediaAccessor
from recipe.common.media.downsample import VideoDownsampleConfig
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.executor.ray_data import is_actor_stage
from recipe.govern.stages import operators
from recipe.govern.stages.operators import video_quality
from recipe.govern.stages.operators._dataset_semantics import (
    semantic_camera_roles,
    semantic_streams,
)
from recipe.govern.stages.operators.action_trajectory_quality import _best_lag, _smooth_trend
from recipe.govern.stages.semantic_mapping import (
    flat_indices,
    motion_indices,
    motion_sides,
    semantic_components,
)

av = import_module("av")
cv2 = import_module("cv2")
np = import_module("numpy")


class _FakeLease:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.video_content_box = None

    def __enter__(self) -> _FakeLease:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeMediaAccessor:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[str, str, bool]] = []

    def acquire(self, episode: Episode, stream: str, *, source_only: bool = False) -> _FakeLease:
        self.calls.append((episode.episode_uid, stream, source_only))
        return _FakeLease(self.path)


def _write_video(path: Path, values: list[int]) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (16, 12),
    )
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for value in values:
            writer.write(np.full((12, 16, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def _write_lossless_video(path: Path, frames: list[Any], pts: list[int]) -> None:
    container = av.open(str(path), "w")
    stream = container.add_stream("ffv1", rate=5)
    stream.width = frames[0].shape[1]
    stream.height = frames[0].shape[0]
    stream.pix_fmt = "gray"
    try:
        for array, timestamp in zip(frames, pts, strict=True):
            frame = av.VideoFrame.from_ndarray(array, format="gray")
            frame.pts = timestamp
            frame.time_base = Fraction(1, 5)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def _video_task(path: Path) -> EpisodeTask:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=path.parent.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    episode = Episode(
        EpisodeRef.from_source(source_ref, frame_count=6),
        media={
            "camera": EpisodeMedia(
                source_ref=ArtifactRef(
                    location=StorageLocation(
                        uri=path.resolve().as_uri(),
                        backend=StorageBackend.POSIX,
                        scope=StorageScope.NODE_LOCAL,
                        role=StorageRole.ARTIFACT,
                    ),
                    kind="media",
                    size_bytes=path.stat().st_size,
                    state=ArtifactState.PRESENT_UNVERIFIED,
                )
            )
        },
    )
    return EpisodeTask.from_episodes([episode])


@pytest.mark.parametrize(("source_has_black_borders", "expected"), [(False, 1.0), (True, 0.0)])
def test_video_quality_exposure_ignores_only_downsample_padding(
    tmp_path: Path, source_has_black_borders: bool, expected: float
) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    path = source_dir / "camera.mkv"
    frame = np.full((80, 240), 84, dtype=np.uint8)
    if source_has_black_borders:
        frame[:28] = frame[-28:] = 0
    _write_lossless_video(path, [frame, frame], [0, 1])
    task = _video_task(path)
    accessor = MediaAccessor(
        sources=StoreSet({"source": PosixArtifactStore(source_dir, scope=StorageScope.NODE_LOCAL)}),
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node"),
        video_downsample=VideoDownsampleConfig(
            enabled=True, threshold=60, target_resolution=(96, 96)
        ),
    )
    operator = operators.VideoQualityOperator(
        emit_stream_scores=True, media_accessor_factory=lambda: accessor
    )
    operator.process(task)
    episode = task.episodes[0]
    assert {score.name: score.value for score in episode.scores}["video_exposure_score"] == expected


def _field_task(
    fields: dict[str, object],
    *,
    metadata: dict[str, object] | None = None,
) -> EpisodeTask:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key="0",
        source_order=0,
    )
    return EpisodeTask.from_episodes(
        [
            Episode(
                EpisodeRef.from_source(source_ref),
                fields=fields,
                metadata=dict(metadata or {}),
            )
        ]
    )


def _frame_artifact(episode: Episode, operator: str, store: PosixArtifactStore) -> dict[str, Any]:
    assert operator not in episode.metadata.get("operator_artifacts", {})
    return episode.metadata["_frame_detections"][operator]


def _bitmap_positions(encoded: str, frame_count: int) -> list[int]:
    bitmap = base64.b64decode(encoded, validate=True)
    assert len(bitmap) == (frame_count + 7) // 8
    return [index for index in range(frame_count) if bitmap[index // 8] & (1 << (index % 8))]


def _semantic_metadata(mapping: dict[str, object]) -> dict[str, object]:
    for groups in mapping.values():
        if not isinstance(groups, list):
            continue
        for group in groups:
            if not isinstance(group, dict):
                continue
            for role in ("action", "observation"):
                entries = group.get(role, [])
                if entries and "data" not in entries[0]:
                    group[role] = [{"pair_id": "arm", "data": entries}]
    return {
        "dataset_operator_results": {"dataset_semantic_parsing": mapping},
        "source_to_episode_fields": {
            "raw_action": "action",
            "raw_state": "observation.state",
            "raw_camera": "camera",
        },
    }


def test_semantic_mapping_expands_half_open_indices_in_declared_order() -> None:
    entry = {"shape": [3], "col_arr_idx": [0, 3]}
    assert flat_indices(entry) == (0, 1, 2)
    assert flat_indices({"shape": [2, 3], "col_arr_idx": [[0, 2], [1, 3]]}) == (1, 2, 4, 5)
    assert flat_indices({"shape": [1], "col_arr_idx": 0}) == (0,)

    semantics = {
        "arm_joint": [
            {
                "action": [
                    {
                        "pair_id": "arm",
                        "data": [
                            {"col_name": "raw_action", "shape": [3], "col_arr_idx": [2, 3]},
                            {"col_name": "raw_action", "shape": [3], "col_arr_idx": [0, 2]},
                        ],
                    },
                ]
            }
        ],
        "ee_pose": [
            {
                "action": [
                    {
                        "pair_id": "ee",
                        "data": [{"col_name": "raw_action", "shape": [3], "col_arr_idx": [2, 3]}],
                    }
                ]
            }
        ],
    }
    assert motion_indices(
        semantics,
        role="action",
        field="action",
        source_to_field={"raw_action": "action"},
    ) == (2, 0, 1)

    episode = _field_task({"action": []}, metadata=_semantic_metadata(semantics)).episodes[0]
    assert semantic_components(episode, semantics["arm_joint"][0], "action") == (
        ("action", 2),
        ("action", 0),
        ("action", 1),
    )


def test_motion_sides_selects_group_and_per_side_source_components() -> None:
    semantics = {
        "arm_joint": [
            {
                "side": "left",
                "action": [
                    {
                        "pair_id": "left_arm",
                        "data": [
                            {"col_name": "raw_action", "shape": [3], "col_arr_idx": [2, 3]},
                            {"col_name": "raw_action", "shape": [3], "col_arr_idx": [0, 2]},
                        ],
                    }
                ],
            },
            {
                "side": "right",
                "action": [
                    {
                        "pair_id": "right_arm",
                        "data": [
                            {
                                "col_name": "action.right_arm",
                                "shape": [2],
                                "col_arr_idx": [0, 2],
                            }
                        ],
                    }
                ],
            },
        ],
        "ee_pose": [
            {
                "side": "right",
                "action": [
                    {
                        "pair_id": "ee",
                        "data": [{"col_name": "raw_action", "shape": [3], "col_arr_idx": [0, 1]}],
                    }
                ],
            }
        ],
    }

    selection = motion_sides(semantics, role="action")

    assert selection is not None
    assert selection.group_name == "arm_joint"
    assert [(side.side, side.components) for side in selection.sides] == [
        ("left", (("raw_action", 2), ("raw_action", 0), ("raw_action", 1))),
        ("right", (("action.right_arm", 0), ("action.right_arm", 1))),
    ]
    assert motion_sides({"ee_pose": semantics["ee_pose"]}, role="action") is not None
    assert motion_sides({}, role="action") is None
    assert motion_sides({"arm_joint": []}, role="action") is None
    ee_only = motion_sides(
        {"arm_joint": [{"side": "left", "action": []}], "ee_pose": semantics["ee_pose"]},
        role="action",
    )
    assert ee_only is not None
    assert ee_only.group_name == "ee_pose"


def test_video_quality_reports_invalid_temporal_and_visual_metrics(tmp_path: Path) -> None:
    video_path = tmp_path / "quality.avi"
    _write_video(video_path, [0, 0, 0, 255, 255])
    task = _video_task(video_path)

    operators.VideoQualityOperator(
        streams=["camera"],
        frozen_frame_min_consecutive=2,
    ).process(task)

    result = cast(dict[str, Any], task.episodes[0].metadata["operator_results"])["video_quality"]
    assert result["success"] is True
    (report,) = result["streams"]
    assert report["success"] is True
    assert report["stream"] == "camera"
    assert report["frame_metrics"]["black_frame_count"] >= 1
    assert report["temporal_metrics"]["frozen_frame_count"] >= 1
    assert "blur_frame_count" in report["visual_metrics"]
    assert report["visual_metrics"]["avg_brightness"] == pytest.approx(102.0, abs=3.0)
    assert report["encoding"]["has_audio_track"] is False
    assert isinstance(report["encoding"]["bit_depth"], int)
    assert task.episodes[0].is_active


def test_video_quality_artifact_keeps_every_black_and_frozen_frame(tmp_path: Path) -> None:
    video_path = tmp_path / "long-black.avi"
    _write_video(video_path, [0] * 80)
    task = _video_task(video_path)
    store = PosixArtifactStore(
        tmp_path / "artifacts", scope=StorageScope.CLUSTER_SHARED, create=True
    )

    operators.VideoQualityOperator(
        streams=["camera"],
        frozen_frame_min_consecutive=2,
    ).process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["video_quality"]["streams"][0]
    document = _frame_artifact(episode, "video_quality", store)
    (stream,) = document["streams"]
    assert stream["stream"] == "camera"
    assert stream["frame_count"] == 80
    assert _bitmap_positions(stream["black_frames"], 80) == list(range(80))
    assert _bitmap_positions(stream["frozen_frames"], 80) == list(range(8, 73))
    assert report["frame_metrics"]["black_frame_count"] == 80
    assert report["temporal_metrics"]["frozen_frame_count"] == 65
    assert len(report["anomaly_positions"]["black_frames"]) == 50
    assert len(report["anomaly_positions"]["frozen_frames"]) == 20


def test_video_quality_decode_failure_with_episode_media_stores_uri(tmp_path: Path) -> None:
    video_path = tmp_path / "corrupt.mp4"
    video_path.write_bytes(b"not a video")
    task = _video_task(video_path)
    store = PosixArtifactStore(
        tmp_path / "artifacts", scope=StorageScope.CLUSTER_SHARED, create=True
    )

    operators.VideoQualityOperator(streams=["camera"]).process(task)

    result = task.episodes[0].metadata["operator_results"]["video_quality"]
    assert result["success"] is False
    assert result["streams"][0]["video_uri"] == video_path.resolve().as_uri()
    assert _frame_artifact(task.episodes[0], "video_quality", store)["streams"] == [
        {"stream": "camera", "success": False}
    ]


def test_format_and_quality_operators_materialize_remote_media(tmp_path: Path) -> None:
    path = tmp_path / "remote.avi"
    _write_video(path, [20, 40, 60, 80, 100, 120])
    task = _video_task(path)
    task.episodes[0].media = {"camera": "oss://dataset/video.avi"}  # type: ignore[dict-item]
    accessor = _FakeMediaAccessor(path)

    def factory() -> MediaAccessor:
        return cast(MediaAccessor, accessor)

    format_operator = operators.EpisodeFormatValidationOperator(media_accessor_factory=factory)
    quality_operator = operators.VideoQualityOperator(
        streams=["camera"],
        media_accessor_factory=factory,
    )
    assert not is_actor_stage(format_operator)
    assert not is_actor_stage(quality_operator)
    format_operator.setup_on_node()
    quality_operator.setup_on_node()

    format_operator.process(task)
    quality_operator.process(task)

    results = task.episodes[0].metadata["operator_results"]
    assert results["episode_format_validation"]["video_frame_counts"] == {"camera": 6}
    assert results["video_quality"]["success"] is True
    assert accessor.calls == [
        (task.episodes[0].episode_uid, "camera", True),
        (task.episodes[0].episode_uid, "camera", False),
    ]


def test_video_quality_annotates_semantic_camera_roles(tmp_path: Path) -> None:
    video_path = tmp_path / "quality.avi"
    _write_video(video_path, [20, 40, 60])
    task = _video_task(video_path)
    task.episodes[0].metadata = _semantic_metadata(
        {
            "main_video_view": [{"key_name": "raw_camera", "type": "image", "distort": "fisheye"}],
            "wrist_video_view": [],
            "other_video_view": [],
        }
    )

    operators.VideoQualityOperator(streams=["camera"]).process(task)

    result = cast(dict[str, Any], task.episodes[0].metadata["operator_results"])["video_quality"]
    assert result["streams"][0]["semantic_roles"] == ["main", "fisheye"]


def test_video_quality_main_view_only_uses_first_schema_view(tmp_path: Path) -> None:
    path = tmp_path / "main.avi"
    _write_video(path, [40, 80, 120])
    task = _video_task(path)
    episode = task.episodes[0]
    media = episode.media.pop("camera")
    episode.media = {"z_front": media, "a_top": media, "wrist": media}
    episode.metadata = _semantic_metadata(
        {
            "main_video_view": [{"key_name": "raw_front"}, {"key_name": "a_top"}],
            "wrist_video_view": [{"key_name": "wrist"}],
        }
    )
    episode.metadata["source_to_episode_fields"]["raw_front"] = "z_front"
    accessor = _FakeMediaAccessor(path)

    with pytest.warns(DeprecationWarning, match="main_view_only"):
        operator = operators.VideoQualityOperator(
            main_view_only=True,
            emit_cpbd_score=True,
            emit_stream_scores=True,
            media_accessor_factory=lambda: cast(MediaAccessor, accessor),
        )
    operator.process(task)

    report = episode.metadata["operator_results"]["video_quality"]
    assert report["success"] is True
    assert [item["stream"] for item in report["streams"]] == ["z_front"]
    assert accessor.calls == [(episode.episode_uid, "z_front", False)]
    attributes = {item.name: item.value for item in episode.attributes}
    scores = {item.name: item.value for item in episode.scores}
    assert attributes["video_quality_stream_count"] == 1
    stream_scores = json.loads(str(attributes["video_quality_stream_scores_json"]))
    assert set(stream_scores) == {"z_front"}
    assert stream_scores["z_front"]["success"] is True
    assert stream_scores["z_front"]["scores"]["video_cpbd_score"] == pytest.approx(
        scores["video_cpbd_score"], abs=1e-6
    )


def test_video_quality_main_view_only_never_falls_back(tmp_path: Path) -> None:
    path = tmp_path / "secondary.avi"
    _write_video(path, [40, 80, 120])
    task = _video_task(path)
    episode = task.episodes[0]
    episode.metadata = _semantic_metadata(
        {"main_video_view": [{"key_name": "missing"}, {"key_name": "raw_camera"}]}
    )

    operators.VideoQualityOperator(main_view_only=True, emit_stream_scores=True).process(task)

    report = episode.metadata["operator_results"]["video_quality"]
    assert report["success"] is False
    assert [item["stream"] for item in report["streams"]] == ["missing"]
    attributes = {item.name: item.value for item in episode.attributes}
    assert json.loads(str(attributes["video_quality_stream_scores_json"])) == {
        "missing": {"success": False, "scores": None}
    }
    assert "video_cpbd_score" not in {item.name for item in episode.scores}


def test_video_quality_main_view_only_requires_schema(tmp_path: Path) -> None:
    from recipe.common.core.errors import EpisodeDataError

    path = tmp_path / "no-schema.avi"
    _write_video(path, [40, 80, 120])
    episode = _video_task(path).episodes[0]

    with pytest.raises(EpisodeDataError, match="main_video_view"):
        operators.VideoQualityOperator(main_view_only=True).process_episode(episode)


@pytest.mark.parametrize(
    "parameters",
    [
        {"main_view_only": 1},
        {"main_view_only": "true"},
        {"main_view_only": True, "streams": ["camera"]},
    ],
)
def test_video_quality_rejects_invalid_main_view_selection(parameters: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="main_view_only"):
        operators.VideoQualityOperator.validate_configuration(**parameters)


def test_semantic_video_views_preserve_priority_and_derive_roles(tmp_path: Path) -> None:
    path = tmp_path / "views.avi"
    _write_video(path, [20])
    episode = _video_task(path).episodes[0]
    episode.media = {
        name: path.resolve().as_uri() for name in ("front", "top", "wrist", "depth", "touch")
    }  # type: ignore[dict-item]
    episode.metadata = _semantic_metadata(
        {
            "main_video_view": [
                {"key_name": "raw_front", "type": "image", "distort": "common"},
                {"key_name": "top", "type": "image", "distort": "pinhole"},
            ],
            "wrist_video_view": [
                {"key_name": "wrist", "type": "image", "distort": "fisheye"},
            ],
            "other_video_view": [
                {"key_name": "depth", "type": "depth", "distort": "common"},
                {"key_name": "touch", "type": "tactile", "distort": "common"},
            ],
        }
    )
    episode.metadata["source_to_episode_fields"]["raw_front"] = "front"

    assert semantic_streams(episode, "main") == ("front", "top")
    assert semantic_streams(episode, "fisheye") == ("wrist",)
    assert semantic_camera_roles(episode, "front") == ("main",)
    assert semantic_camera_roles(episode, "wrist") == ("fisheye",)
    assert semantic_camera_roles(episode, "depth") == ("depth",)
    assert semantic_camera_roles(episode, "touch") == ("tactile",)


def test_video_quality_reports_counts_rates_and_full_frame_histograms(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "v31-quality.mkv"
    checker = (np.indices((64, 64)).sum(axis=0) % 2 * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(
        np.hstack(
            [
                np.full((64, 32), 100, dtype=np.uint8),
                np.full((64, 32), 130, dtype=np.uint8),
            ]
        ),
        (5, 5),
        0,
    )
    _write_lossless_video(
        video_path,
        [
            checker,
            np.full((64, 64), 255, dtype=np.uint8),
            blurred,
            np.zeros((64, 64), dtype=np.uint8),
            checker,
        ],
        [0, 1, 3, 4, 5],
    )

    task = _video_task(video_path)
    operators.VideoQualityOperator(streams=["camera"], sample_frame_interval=2).process(task)

    (report,) = task.episodes[0].metadata["operator_results"]["video_quality"]["streams"]
    assert report["frame_metrics"] == {
        "decoded_frame_count": 5,
        "black_frame_count": 1,
        "black_frame_rate": pytest.approx(0.2),
        "solid_color_frame_count": 1,
        "solid_color_frame_rate": pytest.approx(0.2),
        "corrupted_frame_count": 3,
        "corrupted_frame_rate": pytest.approx(0.6),
        "decode_error_packet_count": 0,
    }
    assert report["temporal_metrics"]["dropped_frame_count"] == 1
    assert report["temporal_metrics"]["dropped_frame_rate"] == pytest.approx(0.2)
    assert report["temporal_metrics"]["timestamp_jump_count"] == 0
    visual = report["visual_metrics"]
    assert visual["sampled_frame_count"] == 3
    assert visual["avg_cpbd"] == pytest.approx(0.8175489359)
    assert visual["blur_frame_count"] == 1
    assert visual["blur_frame_rate"] == pytest.approx(0.2)
    assert visual["exposure_abnormal_frame_count"] == 0
    assert visual["exposure_abnormal_frame_rate"] == pytest.approx(0.0)
    assert visual["low_contrast_frame_count"] == 1
    assert visual["low_contrast_frame_rate"] == pytest.approx(0.2)
    assert visual["avg_highlight_ratio"] == pytest.approx(0.4)
    assert visual["avg_shadow_ratio"] == pytest.approx(0.4)
    expected_brightness = np.mean([checker.mean(), 255.0, blurred.mean(), 0.0, checker.mean()])
    assert visual["avg_brightness"] == pytest.approx(expected_brightness)
    assert report["encoding"]["has_audio_track"] is False
    assert isinstance(report["encoding"]["bit_depth"], int)


def _naive_loop_cpbd(gray: Any) -> float:
    """aidata V2/V3 CPBD reference without the broadcast gather."""

    gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_rows, edge_cols = np.where(np.sqrt(gradient_x**2 + gradient_y**2) > 20.0)
    valid = (
        (edge_rows >= 5)
        & (edge_rows < gray.shape[0] - 5)
        & (edge_cols >= 5)
        & (edge_cols < gray.shape[1] - 5)
    )
    if not np.any(valid):
        return 1.0
    sharpness = []
    for row, col in zip(edge_rows[valid], edge_cols[valid], strict=True):
        block = gray[row - 5 : row + 6, col - 5 : col + 6].astype(np.float64)
        sharpness.append(float(np.abs(block - gray[row, col]).max()))
    values = np.asarray(sharpness)
    return float(np.mean(1.0 - np.exp(-((values / 30.0) ** 2.5))))


def test_video_quality_emits_worst_stream_cpbd_score_when_requested(tmp_path: Path) -> None:
    sharp = np.random.default_rng(7).integers(0, 256, (48, 64), dtype=np.uint8)
    smooth = cv2.GaussianBlur(sharp, (9, 9), 2)
    sharp_path = tmp_path / "sharp.mkv"
    smooth_path = tmp_path / "smooth.mkv"
    _write_lossless_video(sharp_path, [sharp], [0])
    _write_lossless_video(smooth_path, [smooth], [0])
    task = _video_task(sharp_path)
    task.episodes[0].media["smooth"] = _video_task(smooth_path).episodes[0].media["camera"]

    operators.VideoQualityOperator(emit_cpbd_score=True, emit_stream_scores=True).process(task)

    scores = {score.name: score.value for score in task.episodes[0].scores}
    assert scores["video_cpbd_score"] == pytest.approx(
        min(_naive_loop_cpbd(sharp), _naive_loop_cpbd(smooth))
    )
    stream_scores = json.loads(
        next(
            str(attribute.value)
            for attribute in task.episodes[0].attributes
            if attribute.name == "video_quality_stream_scores_json"
        )
    )
    assert stream_scores["camera"]["scores"]["video_cpbd_score"] == pytest.approx(
        _naive_loop_cpbd(sharp), abs=1e-6
    )
    assert stream_scores["smooth"]["scores"]["video_cpbd_score"] == pytest.approx(
        _naive_loop_cpbd(smooth), abs=1e-6
    )


def test_video_quality_stream_scores_keep_successful_camera_when_another_fails(
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.mkv"
    _write_lossless_video(path, [np.zeros((16, 16), dtype=np.uint8)], [0])
    task = _video_task(path)

    operators.VideoQualityOperator(streams=["missing", "camera"], emit_stream_scores=True).process(
        task
    )

    episode = task.episodes[0]
    streams = json.loads(
        next(
            str(attribute.value)
            for attribute in episode.attributes
            if attribute.name == "video_quality_stream_scores_json"
        )
    )
    assert streams["camera"]["scores"]["video_low_contrast_score"] == 0.0
    assert streams["camera"]["scores"]["video_cpbd_score"] is None
    assert streams["missing"]["success"] is False
    assert streams["missing"]["scores"] is None
    assert "video_quality_failed" in episode.tags
    assert not episode.scores


@pytest.mark.parametrize("interval", [1, 10])
def test_video_quality_frame_change_threshold_preserves_legacy_results(
    tmp_path: Path, interval: int
) -> None:
    path = tmp_path / "changes.mkv"
    values = [40, 90, 141, 30, 30]
    _write_lossless_video(
        path, [np.full((24, 32), value, dtype=np.uint8) for value in values], list(range(5))
    )
    legacy, extended = _video_task(path), _video_task(path)
    operators.VideoQualityOperator(sample_frame_interval=interval).process(legacy)
    operators.VideoQualityOperator(
        sample_frame_interval=interval, emit_frame_change_candidates=True
    ).process(extended)

    before, after = legacy.episodes[0], extended.episodes[0]
    attributes = {item.name: item.value for item in after.attributes}
    assert attributes["video_frame_change_candidate_count"] == 2
    raw = attributes["video_frame_change_candidates_json"]
    assert isinstance(raw, str)
    document = json.loads(raw)
    assert raw == json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert document["threshold"] == 50.0
    assert document["static_diff_downsample_factor"] == 4
    candidates = document["streams"]["camera"]
    assert [item["after_frame"] for item in candidates] == [2, 3]
    assert [item["before_frame"] for item in candidates] == [1, 2]
    assert [item["pixel_diff"] for item in candidates] == [51.0, 111.0]
    assert [item["pts_before_seconds"] for item in candidates] == pytest.approx([0.2, 0.4])
    assert [item["pts_after_seconds"] for item in candidates] == pytest.approx([0.4, 0.6])
    result = after.metadata["operator_results"]["video_quality"]
    (report,) = result["streams"]
    assert report.pop("frame_change_threshold") == 50.0
    assert report["anomaly_positions"].pop("frame_change_candidates") == candidates
    assert report["temporal_metrics"].pop("frame_change_candidate_count") == 2
    assert result == before.metadata["operator_results"]["video_quality"]
    assert after.scores == before.scores
    assert after.tags == before.tags
    base_attributes = [
        item for item in after.attributes if not item.name.startswith("video_frame_change_")
    ]
    assert base_attributes == before.attributes


@pytest.mark.parametrize(
    ("values", "expected"),
    [([40, 140], [1]), ([40, 140] * 16, list(range(1, 32))), ([40] * 100 + [140], [100])],
)
def test_video_quality_retains_first_long_and_sparse_frame_change_candidates(
    tmp_path: Path, values: list[int], expected: list[int]
) -> None:
    path = tmp_path / "complete.mkv"
    _write_lossless_video(
        path,
        [np.full((24, 32), value, dtype=np.uint8) for value in values],
        list(range(len(values))),
    )
    task = _video_task(path)
    operators.VideoQualityOperator(
        emit_frame_change_candidates=True, sample_frame_interval=10
    ).process(task)
    attrs = {item.name: item.value for item in task.episodes[0].attributes}
    document = json.loads(str(attrs["video_frame_change_candidates_json"]))
    assert [item["after_frame"] for item in document["streams"]["camera"]] == expected
    assert attrs["video_frame_change_candidate_count"] == len(expected)


@pytest.mark.parametrize("threshold", [0, 25.0, 255])
def test_video_quality_frame_change_zero_and_multiple_streams(
    tmp_path: Path, threshold: float
) -> None:
    path = tmp_path / "two-frames.mkv"
    _write_lossless_video(
        path, [np.full((24, 32), value, dtype=np.uint8) for value in [40, 65]], [0, 1]
    )
    task = _video_task(path)
    episode = task.episodes[0]
    media = episode.media.pop("camera")
    episode.media.update({"z_wrist": media, "a_wrist": media})
    operators.VideoQualityOperator(
        streams=["z_wrist", "a_wrist"],
        emit_frame_change_candidates=True,
        frame_change_threshold=threshold,
    ).process(task)
    attrs = {item.name: item.value for item in episode.attributes}
    document = json.loads(str(attrs["video_frame_change_candidates_json"]))
    assert list(document["streams"]) == ["a_wrist", "z_wrist"]
    count = 1 if threshold < 25 else 0
    assert attrs["video_frame_change_candidate_count"] == count * 2
    assert [len(items) for items in document["streams"].values()] == [count, count]


@pytest.mark.parametrize(
    "failure", ["no_media", "auxiliary_only", "missing_stream", "invalid_stream"]
)
def test_video_quality_frame_change_unknown_never_emits_partial_attributes(
    tmp_path: Path, failure: str
) -> None:
    path = tmp_path / "valid.mkv"
    _write_lossless_video(
        path, [np.full((24, 32), value, dtype=np.uint8) for value in [40, 140]], [0, 1]
    )
    task = _video_task(path)
    streams = None
    if failure == "no_media":
        task.episodes[0].media.clear()
    elif failure == "auxiliary_only":
        media = task.episodes[0].media.pop("camera")
        task.episodes[0].media["camera.depth"] = media
    elif failure == "missing_stream":
        streams = ["camera", "missing"]
    else:
        invalid = tmp_path / "invalid.mp4"
        invalid.write_bytes(b"not a video")
        task.episodes[0].media["invalid"] = _video_task(invalid).episodes[0].media["camera"]
    operators.VideoQualityOperator(streams=streams, emit_frame_change_candidates=True).process(task)
    episode = task.episodes[0]
    assert not any(item.name.startswith("video_frame_change_") for item in episode.attributes)
    if failure not in {"no_media", "auxiliary_only"}:
        assert episode.terminal_outcome.value == "failed"
        healthy = next(
            report
            for report in episode.metadata["operator_results"]["video_quality"]["streams"]
            if report["stream"] == "camera"
        )
        assert healthy["temporal_metrics"]["frame_change_candidate_count"] == 1


@pytest.mark.parametrize("missing_gray", [False, True])
def test_video_quality_frame_change_handles_missing_pts_and_gray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_gray: bool
) -> None:
    path = tmp_path / "missing-values.mkv"
    _write_lossless_video(
        path,
        [np.full((24, 32), value, dtype=np.uint8) for value in [40, 140, 40, 140]],
        [0, 1, 2, 3],
    )
    original_decode = video_quality._decode_packets

    class MissingValueFrame:
        pts = None

        def __init__(self, frame: Any) -> None:
            self.frame = frame

        def to_ndarray(self, *, format: str) -> Any:
            if missing_gray:
                raise ValueError("gray conversion failed")
            return self.frame.to_ndarray(format=format)

    def decode(container: Any, stream: Any) -> Any:
        for index, frame in enumerate(original_decode(container, stream)):
            yield MissingValueFrame(frame) if index == 1 else frame

    monkeypatch.setattr(video_quality, "_decode_packets", decode)
    task = _video_task(path)
    operators.VideoQualityOperator(emit_frame_change_candidates=True).process(task)
    attrs = {item.name: item.value for item in task.episodes[0].attributes}
    candidates = json.loads(str(attrs["video_frame_change_candidates_json"]))["streams"]["camera"]
    assert [item["after_frame"] for item in candidates] == ([3] if missing_gray else [1, 2, 3])
    if not missing_gray:
        assert candidates[0]["pts_after_seconds"] is None
        assert candidates[1]["pts_before_seconds"] is None


@pytest.mark.parametrize(
    "threshold", [True, "25", None, -1, 256, float("nan"), float("inf"), 10**1000]
)
def test_video_quality_rejects_invalid_frame_change_threshold(threshold: Any) -> None:
    with pytest.raises(ValueError, match="frame_change_threshold"):
        operators.VideoQualityOperator.validate_configuration(frame_change_threshold=threshold)


def test_video_quality_rejects_non_boolean_frame_change_enablement() -> None:
    with pytest.raises(ValueError, match="emit_frame_change_candidates"):
        operators.VideoQualityOperator.validate_configuration(emit_frame_change_candidates=1)


@pytest.mark.parametrize("emit_frame_change_candidates", [False, True])
@pytest.mark.parametrize("use_allowlist", [False, True])
def test_video_quality_never_reads_auxiliary_videos(
    tmp_path: Path, use_allowlist: bool, emit_frame_change_candidates: bool
) -> None:
    dataset = tmp_path / "semantic"
    dataset.mkdir()
    rgb = dataset / "depthwise.avi"
    _write_video(rgb, [64, 96, 128, 160, 192, 224])
    invalid = tmp_path / "auxiliary.mp4"
    invalid.write_bytes(b"auxiliary media must never be decoded")
    task = _video_task(rgb)
    episode = task.episodes[0]
    selected = ("video.base_view", "video.base_view_2", "video.ego_view")
    rgb_media = episode.media.pop("camera")
    auxiliary_media = _video_task(invalid).episodes[0].media["camera"]
    episode.media.update({stream: rgb_media for stream in selected})
    episode.media.update(
        {
            stream + suffix: auxiliary_media
            for stream in selected
            for suffix in (".semantic", ".depth")
        }
    )
    episode.media["camera_4"] = "oss://test-data/dataset/videos/DePtH/episode_000000.mp4"  # type: ignore[assignment]
    episode.media["camera_5"] = "oss://test-data/dataset/videos/episode_000000%5Fsemantic.mp4"  # type: ignore[assignment]
    episode.media["video.leftDepth"] = auxiliary_media
    episode.media["camera_6"] = "oss://test-data/dataset/videos/wristDepth/episode_000000.mp4"  # type: ignore[assignment]
    episode.media["camera_7"] = auxiliary_media
    episode.metadata.update(
        _semantic_metadata({"other_video_view": [{"key_name": "camera_7", "type": "depth"}]})
    )
    streams = tuple(episode.media) if use_allowlist else None

    operators.VideoQualityOperator(
        streams=streams,
        emit_cpbd_score=True,
        emit_frame_change_candidates=emit_frame_change_candidates,
        frame_change_threshold=25.0,
    ).process(task)

    report = episode.metadata["operator_results"]["video_quality"]
    assert report["success"] is True
    assert [stream["stream"] for stream in report["streams"]] == list(selected)
    findings = episode.metadata["_frame_detections"]["video_quality"]
    assert [stream["stream"] for stream in findings["streams"]] == list(selected)
    assert {attribute.name: attribute.value for attribute in episode.attributes}[
        "video_quality_stream_count"
    ] == len(selected)
    assert {score.name for score in episode.scores} == {
        "video_blur_score",
        "video_exposure_score",
        "video_low_contrast_score",
        "video_frozen_frame_score",
        "video_dropped_frame_score",
        "video_corrupted_frame_score",
        "video_cpbd_score",
        "video_multiview_sync_offset_seconds",
    }
    assert "video_quality_passed" in episode.tags
    if emit_frame_change_candidates:
        attrs = {item.name: item.value for item in episode.attributes}
        document = json.loads(str(attrs["video_frame_change_candidates_json"]))
        assert set(document["streams"]) == set(selected)
        assert attrs["video_frame_change_candidate_count"] == 15


def test_video_quality_cpbd_matches_naive_loop_reference() -> None:
    rng = np.random.default_rng(7)
    textured = rng.integers(0, 256, (48, 64), dtype=np.uint8)
    smooth = cv2.GaussianBlur(textured, (7, 7), 0)
    empty = np.full((48, 64), 128, dtype=np.uint8)

    for gray in (textured, smooth, empty):
        assert video_quality._compute_cpbd(gray, cv2, np) == _naive_loop_cpbd(gray)


def test_video_quality_cpbd_matches_aidata_v31_gray_path(tmp_path: Path) -> None:
    path = tmp_path / "color-cpbd.avi"
    rng = np.random.default_rng(23)
    textured = rng.integers(60, 110, (72, 96, 3), dtype=np.uint8)
    frames = [textured, np.full_like(textured, 80), cv2.GaussianBlur(textured, (9, 9), 1)]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (96, 72))
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    with av.open(str(path)) as container:
        decoded = list(container.decode(video=0))
    sampled = decoded[::2]
    expected = [_naive_loop_cpbd(frame.to_ndarray(format="gray")) for frame in sampled]

    task = _video_task(path)
    operators.VideoQualityOperator(streams=["camera"], sample_frame_interval=2).process(task)
    visual = task.episodes[0].metadata["operator_results"]["video_quality"]["streams"][0][
        "visual_metrics"
    ]
    blur_count = sum(value < 0.55 for value in expected)
    assert visual["sampled_frame_count"] == len(sampled)
    assert visual["avg_cpbd"] == sum(expected) / len(expected)
    assert visual["blur_frame_count"] == blur_count
    assert visual["blur_frame_rate"] == blur_count / len(decoded)
    assert visual["avg_brightness"] == pytest.approx(
        sum(float(frame.to_ndarray(format="gray").mean()) for frame in decoded) / len(decoded)
    )


def test_video_quality_v31_gray_conversion_failure_marks_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bad-gray.mkv"
    checker = (np.indices((64, 64)).sum(axis=0) % 2 * 100 + 50).astype(np.uint8)
    _write_lossless_video(path, [checker, checker], [0, 1])

    class BadGrayFrame:
        pts = 0
        time_base = Fraction(1, 5)

        def to_ndarray(self, *, format: str) -> None:
            assert format == "gray"
            raise ValueError("gray conversion failed")

    monkeypatch.setattr(video_quality, "_decode_packets", lambda *_: iter([BadGrayFrame()] * 2))
    task = _video_task(path)
    operators.VideoQualityOperator(streams=["camera"], emit_cpbd_score=True).process(task)

    (report,) = task.episodes[0].metadata["operator_results"]["video_quality"]["streams"]
    assert report["frame_metrics"]["corrupted_frame_count"] == 2
    assert report["visual_metrics"]["sampled_frame_count"] == 0
    assert report["visual_metrics"]["avg_cpbd"] == 0.0
    assert all(score.name != "video_cpbd_score" for score in task.episodes[0].scores)
    assert report["visual_metrics"]["avg_brightness"] == 0.0
    assert report["visual_metrics"]["exposure_abnormal_frame_count"] == 0
    assert report["visual_metrics"]["low_contrast_frame_count"] == 0
    assert report["temporal_metrics"]["pixel_diff_count"] == 0
    assert report["temporal_metrics"]["avg_pixel_diff"] == 0.0


def test_video_quality_cpbd_dense_edges_meets_vectorized_budget() -> None:
    # 640x480 white noise makes nearly every pixel an edge; the morphology
    # (dilate/erode) implementation must avoid the per-pixel Python loop. The
    # naive loop needs ~0.36s here; the budget only fits the vectorized form.
    gray = np.random.default_rng(13).integers(0, 256, (480, 640), dtype=np.uint8)

    started = time.perf_counter()
    value = video_quality._compute_cpbd(gray, cv2, np)
    elapsed = time.perf_counter() - started

    assert 0.0 <= value <= 1.0
    assert elapsed < 0.15


def test_video_quality_v31_accepts_near_duplicates_but_checks_pixels() -> None:
    hashes = [bytes([index]) * 256 for index in range(27)]
    hashes[23:26] = hashes[0:3]
    hashes[23] = bytes([255]) + hashes[0][1:]
    thumbs = [np.full((64, 64), index * 8, dtype=np.uint8) for index in range(27)]
    thumbs[23:26] = [thumbs[index].copy() for index in range(3)]

    segments = video_quality._detect_duplicate_segments(hashes, thumbs, [10.0] * 26)

    assert segments == [[0, 2, 23, 25]]
    hashes[23] = bytes([1]) * 30 + hashes[0][30:]
    assert video_quality._detect_duplicate_segments(hashes, thumbs, [10.0] * 26) == segments
    hashes[23] = bytes([1]) * 31 + hashes[0][31:]
    assert video_quality._detect_duplicate_segments(hashes, thumbs, [10.0] * 26) == []
    hashes[23] = bytes([255]) + hashes[0][1:]
    thumbs[24][:] = 255
    assert video_quality._detect_duplicate_segments(hashes, thumbs, [10.0] * 26) == []


def test_video_quality_does_not_run_duplicate_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "repeated.mkv"
    frames = [np.zeros((12, 16), dtype=np.uint8) for _ in range(39)]
    frames.append(np.full((12, 16), 255, dtype=np.uint8))
    _write_lossless_video(video_path, frames, list(range(40)))
    task = _video_task(video_path)
    monkeypatch.setattr(
        video_quality,
        "_compute_frame_hash",
        lambda *_: pytest.fail("video_quality computed a duplicate-frame hash"),
    )
    monkeypatch.setattr(
        video_quality,
        "_detect_duplicate_segments",
        lambda *_: pytest.fail("video_quality ran duplicate detection"),
    )

    operators.VideoQualityOperator(streams=["camera"]).process(task)

    episode = task.episodes[0]
    (report,) = episode.metadata["operator_results"]["video_quality"]["streams"]
    temporal = report["temporal_metrics"]
    assert report["frame_metrics"]["decoded_frame_count"] == 40
    assert report["success"] is True
    assert not any(key.startswith("duplicate_") for key in temporal)
    assert "duplicate_segments" not in report["anomaly_positions"]
    assert all(score.name != "video_duplicate_frame_score" for score in episode.scores)
    assert "video_duplicate_frame_detected" not in episode.tags


def test_video_quality_duplicate_scan_bounds_memory_for_repeated_frames() -> None:
    count = 1000
    thumbnail = np.zeros((64, 64), dtype=np.uint8)
    hashes = [bytes(256)] * count
    thumbs = [thumbnail] * count

    tracemalloc.start()
    try:
        segments = video_quality._detect_duplicate_segments(hashes, thumbs, [0.0] * (count - 1))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert segments
    assert segments[0][0] == 0
    assert peak_bytes < 20 * 1024 * 1024


def test_video_quality_uses_center_weighted_exposure(tmp_path: Path) -> None:
    video_path = tmp_path / "center-exposure.mkv"
    frame = np.zeros((64, 64), dtype=np.uint8)
    frame[12:52, 12:52] = 127
    _write_lossless_video(video_path, [frame], [0])

    task = _video_task(video_path)
    operators.VideoQualityOperator(streams=["camera"]).process(task)

    (report,) = task.episodes[0].metadata["operator_results"]["video_quality"]["streams"]
    assert report["visual_metrics"]["exposure_abnormal_frame_count"] == 0


def test_video_quality_counts_sampled_exposure_anomaly(tmp_path: Path) -> None:
    video_path = tmp_path / "exposure-anomaly.mkv"
    _write_lossless_video(video_path, [np.zeros((64, 64), dtype=np.uint8)], [0])

    task = _video_task(video_path)
    operators.VideoQualityOperator(streams=["camera"]).process(task)

    (report,) = task.episodes[0].metadata["operator_results"]["video_quality"]["streams"]
    assert report["visual_metrics"]["exposure_abnormal_frame_count"] == 1
    assert report["visual_metrics"]["exposure_abnormal_frame_rate"] == pytest.approx(1.0)


def test_video_quality_reads_v31_stream_fps_fallbacks() -> None:
    class Stream:
        average_rate = None
        guessed_rate = Fraction(25, 1)
        base_rate = Fraction(20, 1)

    assert video_quality._read_stream_fps(Stream()) == pytest.approx(25.0)


def test_video_quality_v31_invalid_frame_classification_uses_gray_stride() -> None:
    dark_texture = (np.indices((10, 10)).sum(axis=0) % 2 * 10).astype(np.uint8)
    paired_rows = np.vstack(
        [
            np.tile(np.arange(10, dtype=np.uint8) * 20, (2, 1)),
            np.tile(np.arange(9, -1, -1, dtype=np.uint8) * 20, (2, 1)),
            np.tile(np.arange(10, dtype=np.uint8) * 20, (2, 1)),
            np.tile(np.arange(9, -1, -1, dtype=np.uint8) * 20, (2, 1)),
            np.tile(np.arange(10, dtype=np.uint8) * 20, (2, 1)),
        ]
    )

    assert video_quality._classify_invalid_frame(dark_texture, cv2, np, 1) == (
        False,
        False,
        False,
    )
    black = np.zeros((10, 10), dtype=np.uint8)
    assert video_quality._classify_invalid_frame(black, cv2, np, 1) == (
        True,
        False,
        False,
    )
    solid = np.full((10, 10), 50, dtype=np.uint8)
    assert video_quality._classify_invalid_frame(solid, cv2, np, 1) == (
        False,
        True,
        False,
    )
    assert video_quality._classify_invalid_frame(paired_rows, cv2, np, 1) == (
        False,
        False,
        True,
    )


def test_video_quality_v31_static_diff_uses_downsampled_gray(tmp_path: Path) -> None:
    video_path = tmp_path / "downsampled-static.mkv"
    checker = (np.indices((64, 64)).sum(axis=0) % 2 * 255).astype(np.uint8)
    _write_lossless_video(video_path, [checker, 255 - checker], [0, 1])

    task = _video_task(video_path)
    operators.VideoQualityOperator(streams=["camera"], frozen_frame_min_consecutive=1).process(task)

    (report,) = task.episodes[0].metadata["operator_results"]["video_quality"]["streams"]
    assert report["temporal_metrics"]["avg_pixel_diff"] == pytest.approx(0.0)


def test_video_quality_frozen_detection_excludes_video_edges() -> None:
    edge_only = [0.0, 0.0] + [10.0] * 16 + [0.0, 0.0]
    middle_run = [10.0, 10.0, 0.0, 0.0, 0.0] + [10.0] * 15

    edge_metrics = video_quality._temporal_metrics(edge_only, 2, np)
    middle_metrics = video_quality._temporal_metrics(middle_run, 2, np)

    assert edge_metrics["frozen_frame_count"] == 0
    assert middle_metrics["frozen_frame_count"] == 3
    assert middle_metrics["max_static_segment_length"] == 3
    assert middle_metrics["frozen_frame_positions"] == [3, 4, 5]


def test_video_quality_gray_decode_gap_does_not_shift_or_join_frozen_runs() -> None:
    metrics = video_quality._temporal_metrics([0.0, 0.0, None, None, 0.0, 0.0], 2, np)

    assert metrics["frozen_frame_positions"] == [1, 2, 5, 6]
    assert metrics["frozen_frame_count"] == 4
    assert metrics["pixel_diff_count"] == 4


def test_video_quality_artifact_uses_decoded_indices_across_gray_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "gray-failure.avi"
    _write_video(video_path, [0] * 8)
    task = _video_task(video_path)
    store = PosixArtifactStore(
        tmp_path / "artifacts", scope=StorageScope.CLUSTER_SHARED, create=True
    )
    decode_packets = video_quality._decode_packets

    class GrayFailure:
        def __init__(self, frame: Any) -> None:
            self.pts = frame.pts

        def to_ndarray(self, *, format: str) -> Any:
            assert format == "gray"
            raise ValueError("gray decode failed")

    def decode_with_one_failure(container: Any, stream: Any) -> Any:
        for index, frame in enumerate(decode_packets(container, stream)):
            yield GrayFailure(frame) if index == 3 else frame

    monkeypatch.setattr(video_quality, "_decode_packets", decode_with_one_failure)
    operators.VideoQualityOperator(
        streams=["camera"],
        frozen_frame_min_consecutive=2,
    ).process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["video_quality"]["streams"][0]
    (stream,) = _frame_artifact(episode, "video_quality", store)["streams"]
    assert report["frame_metrics"]["corrupted_frame_count"] == 1
    assert report["temporal_metrics"]["frozen_frame_count"] == 5
    assert _bitmap_positions(stream["black_frames"], 8) == [0, 1, 2, 4, 5, 6, 7]
    assert _bitmap_positions(stream["frozen_frames"], 8) == [1, 2, 5, 6, 7]


def test_video_quality_packet_decode_errors_are_countable() -> None:
    class Packet:
        def __init__(self, frames: list[object] | None = None) -> None:
            self.frames = frames

        def decode(self) -> list[object]:
            if self.frames is None:
                raise av.error.InvalidDataError(1094995529, "broken packet")
            return self.frames

    class Container:
        @staticmethod
        def demux(stream: object) -> list[Packet]:
            del stream
            return [Packet(None), Packet(["frame"])]

    assert list(video_quality._decode_packets(Container(), object())) == [None, "frame"]


def test_video_quality_invalid_demux_ends_the_stream() -> None:
    class Container:
        calls = 0

        def demux(self, stream: object) -> Any:
            del stream
            return self

        def __iter__(self) -> Any:
            return self

        def __next__(self) -> Any:
            self.calls += 1
            raise av.error.InvalidDataError(1094995529, "broken demux")

    container = Container()
    assert list(video_quality._decode_packets(container, object())) == [None]
    assert container.calls == 1


@pytest.mark.parametrize("where", ["demux", "decode"])
@pytest.mark.parametrize("error_type", [ValueError, PermissionError, TimeoutError, MemoryError])
def test_video_quality_does_not_count_other_errors_as_bad_packets(
    where: str, error_type: type[Exception]
) -> None:
    error = error_type("not a known corrupt packet")

    class Packet:
        def decode(self) -> Any:
            raise error

    class Container:
        def demux(self, stream: object) -> Any:
            del stream
            if where == "demux":
                raise error
            return iter([Packet()])

    with pytest.raises(error_type) as caught:
        list(video_quality._decode_packets(Container(), object()))
    assert caught.value is error


@pytest.mark.parametrize("error_type", [ValueError, PermissionError, TimeoutError, MemoryError])
def test_video_quality_propagates_non_media_open_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    path = tmp_path / "healthy.avi"
    _write_video(path, [20, 40, 60])
    task = _video_task(path)
    operator = operators.VideoQualityOperator()
    error = error_type("non-media open error")

    def fail_open(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(operator._av, "open", fail_open)
    with pytest.raises(error_type) as caught:
        operator.process(task)
    assert caught.value is error
    assert task.episodes[0].is_active and not task.episodes[0].governance


@pytest.mark.parametrize("decode_threads", [0, 1])
def test_video_quality_midstream_corruption_fails_episode_and_preserves_stream_evidence(
    tmp_path: Path, decode_threads: int
) -> None:
    root = tmp_path / "input"
    write_lerobot_dataset(root, episode_count=2, frames_per_episode=12, video_key="camera")
    media = root / "videos/chunk-000/camera"
    bad, healthy = media / "episode_000001.mp4", media / "episode_000000.mp4"
    corrupt_middle_video_packet(bad)
    decoded = 0
    with av.open(str(bad)) as container:
        assert container.streams.video[0].frames == 12
        with pytest.raises(av.error.InvalidDataError):
            for _ in container.decode(video=0):
                decoded += 1
    assert 0 < decoded < 12
    task = _video_task(bad)
    task.episodes[0].media["healthy_camera"] = _video_task(healthy).episodes[0].media["camera"]
    operators.VideoQualityOperator(decode_threads=decode_threads).process(task)

    episode = task.episodes[0]
    assert episode.terminal_outcome.value == "failed" and not episode.is_active
    assert len(episode.governance) == 1
    assert "decode_error_packet_count=1" in episode.governance[0].message
    result = episode.metadata["operator_results"]["video_quality"]
    assert not result["success"]
    bad_report, healthy_report = result["streams"]
    assert not bad_report["success"] and healthy_report["success"]
    assert bad_report["video_uri"] == bad.resolve().as_uri()
    assert bad_report["frame_metrics"]["decode_error_packet_count"] == 1
    assert 0 <= bad_report["frame_metrics"]["decoded_frame_count"] < 12
    if decode_threads == 1:
        assert bad_report["frame_metrics"]["decoded_frame_count"] == 11
    assert "video_quality_failed" in episode.tags
    assert "video_quality_passed" not in episode.tags
    assert "video_corrupted_frame_score" not in episode.scores
    store = PosixArtifactStore(
        tmp_path / "artifacts", scope=StorageScope.CLUSTER_SHARED, create=True
    )
    findings = _frame_artifact(episode, "video_quality", store)["streams"]
    assert findings[0] == {"stream": "camera", "success": False}
    assert findings[1]["success"]


def test_action_trajectory_quality_reports_action_dimensions_without_state() -> None:
    values = [[0.0] for _ in range(101)]
    values[50] = [10.0]
    task = _field_task(
        {
            "action": values,
            "timestamp": [index / 30 for index in range(101)],
        }
    )

    operators.ActionTrajectoryQualityOperator(smoothness_k=1.0).process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is True
    assert result["compared_dimensions"] == 1
    assert result["smoothness_score"] < 1.0
    assert result["collision_score"] < 1.0
    assert 50 in result["sudden_change_frames"]
    assert result["sudden_change_score"] < 1.0
    assert result["extreme_value_frames"] == [50]
    assert result["extreme_value_score"] == pytest.approx(100 / 101)
    assert result["path_efficiency_score"] == pytest.approx(0.0)
    assert result["joint_stability_score"] is not None
    assert result["gripper_consistency_score"] is not None
    assert result["actuator_saturation_score"] is None
    assert result["trend_alignment_score"] is None
    assert result["extreme_value_scope"] == "episode"
    assert task.episodes[0].is_active


@pytest.mark.parametrize(
    ("is_simulation", "include_gripper", "expected_frames"),
    [
        (True, False, [60]),
        (True, True, [30, 60]),
        (False, False, [30, 60]),
    ],
)
def test_action_extreme_value_excludes_only_simulation_gripper_by_default(
    is_simulation: bool, include_gripper: bool, expected_frames: list[int]
) -> None:
    action = [[10.0 if frame == 60 else 0.0, 10.0 if frame == 30 else 0.0] for frame in range(101)]
    task = _field_task(
        {"action": action},
        metadata={
            "dataset_operator_results": {
                "dataset_format_validation": {"is_simulation": is_simulation}
            }
        },
    )
    options = {"exclude_simulation_gripper_from_extreme_value": False} if include_gripper else {}

    operators.ActionTrajectoryQualityOperator(**options).process(task)

    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_frames"] == expected_frames
    assert report["extreme_value_score"] == pytest.approx(1 - len(expected_frames) / 101)
    assert report["gripper_indices"] == [1]


def test_action_extreme_value_uses_semantic_gripper_not_last_dimension() -> None:
    metadata = _semantic_metadata(
        {
            "arm_joint": [
                {
                    "action": [
                        {
                            "pair_id": "arm",
                            "data": [
                                {"col_name": "raw_action", "shape": [2], "col_arr_idx": [1, 2]}
                            ],
                        }
                    ]
                }
            ],
            "gripper": [
                {
                    "action": [
                        {
                            "pair_id": "gripper",
                            "data": [
                                {"col_name": "raw_action", "shape": [2], "col_arr_idx": [0, 1]}
                            ],
                        }
                    ]
                }
            ],
        }
    )
    metadata["dataset_operator_results"]["dataset_format_validation"] = {"is_simulation": True}
    action = [[10.0 if frame == 30 else 0.0, 10.0 if frame == 60 else 0.0] for frame in range(101)]
    task = _field_task({"action": action}, metadata=metadata)

    operators.ActionTrajectoryQualityOperator(motion_start=0, motion_end=2).process(task)

    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["gripper_indices"] == [0]
    assert report["extreme_value_frames"] == [60]


@pytest.mark.parametrize(
    ("exclude_gripper", "expected_frames"),
    [(True, [60]), (False, [30, 60])],
)
def test_action_extreme_value_option_controls_semantic_simulation_gripper(
    exclude_gripper: bool, expected_frames: list[int]
) -> None:
    metadata = _semantic_metadata(
        {
            "arm_joint": [
                {
                    "side": "left",
                    "action": [
                        {
                            "pair_id": "arm",
                            "data": [
                                {"col_name": "raw_action", "shape": [2], "col_arr_idx": [0, 1]}
                            ],
                        }
                    ],
                }
            ],
            "gripper": [
                {
                    "side": "left",
                    "action": [
                        {
                            "pair_id": "gripper",
                            "data": [
                                {"col_name": "raw_action", "shape": [2], "col_arr_idx": [1, 2]}
                            ],
                        }
                    ],
                }
            ],
        }
    )
    metadata["dataset_operator_results"]["dataset_format_validation"] = {"is_simulation": True}
    action = [[10.0 if frame == 60 else 0.0, 10.0 if frame == 30 else 0.0] for frame in range(101)]
    task = _field_task({"action": action}, metadata=metadata)

    operators.ActionTrajectoryQualityOperator(
        exclude_simulation_gripper_from_extreme_value=exclude_gripper,
        external_quantile_bounds={
            "arm_joint": [{"side": "left", "source": "action", "stat": [{"q01": 0.0, "q99": 0.1}]}]
        },
    ).process(task)

    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_frames"] == expected_frames
    assert report["extreme_value_scope"] == ("dataset" if exclude_gripper else "episode")


def test_action_extreme_value_preserves_dataset_bounds_for_simulation_arm() -> None:
    action = [[5.0 if frame == 20 else 0.0, 5.0 if frame == 10 else 0.0] for frame in range(30)]
    task = _field_task(
        {"action": action},
        metadata={
            "dataset_operator_results": {
                "dataset_format_validation": {"is_simulation": True},
                "action_trajectory_statistics": {
                    "success": True,
                    "action_key": "action",
                    "action_indices": [0, 1],
                    "lower_bound": [-1.0, -1.0],
                    "upper_bound": [1.0, 1.0],
                },
            }
        },
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_frames"] == [20]
    assert report["extreme_value_scope"] == "dataset"
    assert report["extreme_value_score"] == pytest.approx(29 / 30)
    bitmap = episode.metadata["_frame_detections"]["action_trajectory_quality"]
    assert _bitmap_positions(bitmap["extreme_value_frames"], 30) == [20]


def test_action_extreme_value_is_unavailable_when_simulation_has_only_gripper() -> None:
    task = _field_task(
        {"action": [[10.0 if frame == 50 else 0.0] for frame in range(101)]},
        metadata={
            "dataset_operator_results": {"dataset_format_validation": {"is_simulation": True}}
        },
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_frames"] == []
    assert report["extreme_value_score"] is None
    assert "extreme_value" in report["skipped_dimensions"]
    assert "action_extreme_value_detected" not in episode.tags


def test_action_extreme_value_requires_boolean_simulation_gripper_option() -> None:
    with pytest.raises(TypeError, match="exclude_simulation_gripper_from_extreme_value"):
        operators.ActionTrajectoryQualityOperator.validate_configuration(
            exclude_simulation_gripper_from_extreme_value="false"  # type: ignore[arg-type]
        )


def test_action_trajectory_quality_scores_static_keyframe_and_records_bitmap() -> None:
    position = 0.0
    action = []
    for index in range(40):
        if not 12 <= index < 30:
            position += 1.0
        action.append([position, 1.0])
    task = _field_task({"action": action})

    operators.ActionTrajectoryQualityOperator().process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["success"] is True
    assert len(report["static_frames"]) == 1
    assert 16 <= report["static_frames"][0] <= 26
    assert report["static_score"] == pytest.approx(39 / 40)
    assert report["static_score"] in [score.value for score in episode.scores]
    facts = episode.metadata["_frame_detections"]["action_trajectory_quality"]
    assert _bitmap_positions(facts["static_frames"], 40) == report["static_frames"]
    assert report["aggregate_score"] == pytest.approx(
        np.mean(
            [
                report[key]
                for key in (
                    "smoothness_score",
                    "path_efficiency_score",
                    "collision_score",
                    "joint_stability_score",
                    "gripper_consistency_score",
                    "sudden_change_score",
                    "extreme_value_score",
                    "static_score",
                )
            ]
        )
    )


def test_action_trajectory_quality_reports_all_aidata_t1_to_t9_dimensions() -> None:
    positions = [float(min(index, 24)) for index in range(30)]
    state_positions = [positions[0], *positions[:-1]]
    task = _field_task(
        {
            "action": [
                [position, 2.0 * position, float(index % 2)]
                for index, position in enumerate(positions)
            ],
            "observation.state": [[position, 2.0 * position] for position in state_positions],
        },
        metadata=_semantic_metadata(
            {
                "arm_joint": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "shape": [3],
                                "col_arr_idx": [0, 2],
                            }
                        ],
                        "observation": [
                            {
                                "col_name": "raw_state",
                                "shape": [2],
                                "col_arr_idx": [0, 2],
                            }
                        ],
                    }
                ],
                "gripper": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "shape": [3],
                                "col_arr_idx": [2, 3],
                            }
                        ],
                        "observation": [],
                    }
                ],
            }
        ),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    score_names = (
        "smoothness_score",
        "path_efficiency_score",
        "collision_score",
        "joint_stability_score",
        "gripper_consistency_score",
        "actuator_saturation_score",
        "sudden_change_score",
        "trend_alignment_score",
        "extreme_value_score",
        "static_score",
    )
    assert result["success"] is True
    assert result["action_indices"] == [0, 1]
    assert result["observation_indices"] == [0, 1]
    assert result["gripper_indices"] == [2]
    assert result["path_efficiency_score"] == pytest.approx(1.0)
    assert result["joint_stability_score"] == pytest.approx(1.0)
    assert result["gripper_consistency_score"] == pytest.approx(0.0)
    assert result["actuator_saturation_score"] == pytest.approx(1.0)
    assert result["trend_alignment_score"] == pytest.approx(25 / 27)
    assert result["trend_alignment_lags"] == [2, 2]
    assert result["skipped_dimensions"] == []
    assert "gripper_consistency" in result["low_score_dimensions"]
    assert result["aggregate_score"] == pytest.approx(
        sum(result[name] for name in score_names) / 10
    )
    episode = task.episodes[0]
    recorded_scores = {score.name: score.value for score in episode.scores}
    assert recorded_scores["action_path_efficiency_score"] == pytest.approx(1.0)
    assert recorded_scores["action_trend_alignment_score"] == pytest.approx(25 / 27)


def test_action_trajectory_quality_uses_scipy_filter_edge_behavior() -> None:
    signal = np.asarray([9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    scipy_signal = import_module("scipy.signal")
    expected = scipy_signal.savgol_filter(
        scipy_signal.medfilt(scipy_signal.medfilt(signal, 5), 5),
        window_length=7,
        polyorder=3,
    )

    assert np.allclose(_smooth_trend(signal, np), expected)


def test_action_trajectory_quality_keeps_available_scores_for_three_frames() -> None:
    task = _field_task({"action": [[0.0], [1.0], [2.0]]})

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is True
    assert result["smoothness_score"] == pytest.approx(1.0)
    assert result["collision_score"] == pytest.approx(1.0)
    assert result["sudden_change_score"] is None
    assert result["extreme_value_score"] == pytest.approx(1.0)
    assert result["path_efficiency_score"] == pytest.approx(1.0)
    assert result["actuator_saturation_score"] is None
    assert result["trend_alignment_score"] is None
    assert result["aggregate_score"] == pytest.approx(
        np.mean(
            [
                result[key]
                for key in (
                    "smoothness_score",
                    "path_efficiency_score",
                    "collision_score",
                    "joint_stability_score",
                    "gripper_consistency_score",
                    "extreme_value_score",
                    "static_score",
                )
            ]
        )
    )


def test_action_trajectory_quality_uses_semantic_motion_dimensions() -> None:
    task = _field_task(
        {
            "action": [
                [float(index % 2), float(index), float(index % 3), float(-index)]
                for index in range(30)
            ]
        },
        metadata=_semantic_metadata(
            {
                "arm_joint": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [4],
                                "col_arr_idx": [0, 1],
                            }
                        ],
                        "observation": [],
                    }
                ],
                "ee_pose": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [4],
                                "col_arr_idx": [1, 2],
                            },
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [4],
                                "col_arr_idx": [3, 4],
                            },
                        ],
                        "observation": [],
                    }
                ],
            }
        ),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is True
    assert result["selection_source"] == "dataset_semantic_parsing"
    assert result["action_indices"] == [0]
    assert result["compared_dimensions"] == 1
    assert "action_trajectory_quality" in task.episodes[0].metadata["_frame_detections"]


def test_action_trajectory_quality_merges_arm_scores_by_side_and_pair_id() -> None:
    action = [[float(i), float(i % 2)] for i in range(30)]
    state = [[float(i), float(i % 2)] for i in range(30)]
    metadata = _semantic_metadata(
        {
            "arm_joint": [
                {
                    "side": side,
                    "action": [
                        {
                            "pair_id": side,
                            "data": [
                                {
                                    "col_name": "raw_action",
                                    "shape": [2],
                                    "col_arr_idx": [index, index + 1],
                                }
                            ],
                        }
                    ],
                    "observation": [
                        {
                            "pair_id": side,
                            "data": [
                                {
                                    "col_name": "raw_state",
                                    "shape": [2],
                                    "col_arr_idx": [index, index + 1],
                                }
                            ],
                        }
                    ],
                }
                for index, side in enumerate(("left", "right"))
            ]
        }
    )
    task_min = _field_task({"action": action, "observation.state": state}, metadata=metadata)
    task_avg = _field_task({"action": action, "observation.state": state}, metadata=metadata)
    operators.ActionTrajectoryQualityOperator(dual_arm_policy="min").process(task_min)
    operators.ActionTrajectoryQualityOperator(dual_arm_policy="avg").process(task_avg)
    minimum = task_min.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    average = task_avg.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert minimum["success"] and average["success"]
    assert minimum["smoothness_score"] < average["smoothness_score"]
    assert minimum["observation_indices"] == [0, 1]
    assert [report["side"] for report in minimum["side_reports"]] == ["left", "right"]


def test_action_trajectory_quality_unions_static_hits_across_arms() -> None:
    left = 0.0
    action = []
    for index in range(40):
        if not 12 <= index < 30:
            left += 1.0
        action.append([left, float(index)])
    groups = [
        {
            "side": side,
            "action": [
                {
                    "pair_id": side,
                    "data": [
                        {
                            "col_name": "raw_action",
                            "shape": [2],
                            "col_arr_idx": [offset, offset + 1],
                        }
                    ],
                }
            ],
        }
        for offset, side in enumerate(("left", "right"))
    ]
    task = _field_task({"action": action}, metadata=_semantic_metadata({"arm_joint": groups}))

    operators.ActionTrajectoryQualityOperator().process(task)

    episode = task.episodes[0]
    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["success"] is True
    assert [side["static_score"] for side in report["side_reports"]] == [39 / 40, 1.0]
    assert report["static_score"] == 39 / 40
    assert len(report["static_frames"]) == 1
    facts = episode.metadata["_frame_detections"]["action_trajectory_quality"]
    assert _bitmap_positions(facts["static_frames"], 40) == report["static_frames"]


def test_action_trajectory_quality_pairs_single_arm_by_pair_id() -> None:
    action = [[float(i), float(i % 2)] for i in range(30)]
    state = [[float(i % 2), float(i)] for i in range(30)]

    def pair(pair_id: str, column: str, index: int) -> dict[str, object]:
        return {
            "pair_id": pair_id,
            "data": [{"col_name": column, "shape": [2], "col_arr_idx": [index, index + 1]}],
        }

    task = _field_task(
        {"action": action, "observation.state": state},
        metadata=_semantic_metadata(
            {
                "arm_joint": [
                    {
                        "action": [pair("ramp", "raw_action", 0), pair("toggle", "raw_action", 1)],
                        "observation": [
                            pair("toggle", "raw_state", 0),
                            pair("ramp", "raw_state", 1),
                        ],
                    }
                ]
            }
        ),
    )
    operators.ActionTrajectoryQualityOperator().process(task)
    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["observation_indices"] == [1, 0]
    assert report["trend_alignment_score"] == pytest.approx(1.0)


def test_action_trajectory_quality_reads_v3_semantic_columns_independently() -> None:
    def pair(pair_id: str, column: str, size: int = 1) -> dict[str, object]:
        return {
            "pair_id": pair_id,
            "data": [
                {"col_name": column, "shape": [size], "col_arr_idx": 0 if size == 1 else [0, size]}
            ],
        }

    fields = {
        "action.joint_position": [[float(i), float(i % 2)] for i in range(30)],
        "action.joint_velocity": [[float(i * 10)] for i in range(30)],
        "observation.state.joint_position": [[-1.0, -1.0]]
        + [[float(i), float(i % 2)] for i in range(29)],
        "action.gripper_position": [float(i % 2) for i in range(30)],
        "timestamp": [i / 30 for i in range(30)],
    }
    semantics = {
        "arm_joint": [
            {
                "side": "right",
                "action": [
                    pair("joint", "action.joint_position", 2),
                    pair("velocity", "action.joint_velocity"),
                ],
                "observation": [pair("joint", "observation.state.joint_position", 2)],
            }
        ],
        "gripper": [
            {
                "side": "right",
                "action": [pair("gripper", "action.gripper_position")],
            }
        ],
    }
    task = _field_task(
        fields,
        metadata={"dataset_operator_results": {"dataset_semantic_parsing": semantics}},
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["success"] is True
    assert report["selection_source"] == "dataset_semantic_parsing"
    assert report["compared_dimensions"] == 3
    assert report["gripper_consistency_score"] == pytest.approx(0.0)
    assert report["actuator_saturation_score"] == pytest.approx(1.0)
    assert report["trend_alignment_score"] is not None
    assert report["observation_indices"] == [0, 1]
    scores = {score.name: score.value for score in task.episodes[0].scores}
    assert scores["action_gripper_consistency_score"] == report["gripper_consistency_score"]
    assert scores["action_actuator_saturation_score"] == report["actuator_saturation_score"]
    assert scores["action_trend_alignment_score"] == report["trend_alignment_score"]


def test_action_trajectory_quality_uses_external_side_quantiles() -> None:
    task = _field_task(
        {"action": [[0.0] for _ in range(29)] + [[10.0]]},
        metadata=_semantic_metadata(
            {
                "arm_joint": [
                    {
                        "side": "right",
                        "action": [
                            {
                                "pair_id": "arm",
                                "data": [
                                    {"col_name": "raw_action", "shape": [1], "col_arr_idx": [0, 1]}
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
    )
    operators.ActionTrajectoryQualityOperator(
        external_quantile_bounds={
            "arm_joint": [{"side": "right", "source": "action", "stat": [{"q01": 0.0, "q99": 0.1}]}]
        }
    ).process(task)
    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_frames"] == [29]
    assert report["extreme_value_scope"] == "dataset"


def test_action_trajectory_quality_unions_multi_arm_t7_t9_events(tmp_path: Path) -> None:
    action = [[100.0 if i == 10 else 0.0, 100.0 if i == 20 else 0.0] for i in range(30)]
    groups = [
        {
            "side": side,
            "action": [
                {
                    "pair_id": side,
                    "data": [
                        {"col_name": "raw_action", "shape": [2], "col_arr_idx": [index, index + 1]}
                    ],
                }
            ],
        }
        for index, side in enumerate(("left", "right"))
    ]
    task = _field_task({"action": action}, metadata=_semantic_metadata({"arm_joint": groups}))
    bounds = {
        "arm_joint": [
            {"side": side, "source": "action", "stat": [{"q01": 0.0, "q99": 0.1}]}
            for side in ("left", "right")
        ]
    }
    store = PosixArtifactStore(
        tmp_path / "artifacts", scope=StorageScope.CLUSTER_SHARED, create=True
    )
    operators.ActionTrajectoryQualityOperator(
        external_quantile_bounds=bounds,
    ).process(task)
    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["sudden_change_frames"] == [10, 20]
    assert report["extreme_value_frames"] == [10, 20]
    assert report["extreme_value_scope"] == "dataset"
    document = _frame_artifact(task.episodes[0], "action_trajectory_quality", store)
    assert document["action_key"] == "action"
    assert document["frame_count"] == 30
    assert _bitmap_positions(document["sudden_change_frames"], 30) == [10, 20]
    assert _bitmap_positions(document["extreme_value_frames"], 30) == [10, 20]


def test_action_trajectory_quality_uses_external_quantile_entry_order_within_side() -> None:
    action = [[10.0 if i == 10 else 0.0, 10.0 if i == 20 else 0.0] for i in range(30)]
    groups = [
        {
            "side": "right",
            "action": [
                {
                    "pair_id": f"part{index}",
                    "data": [
                        {"col_name": "raw_action", "shape": [2], "col_arr_idx": [index, index + 1]}
                    ],
                }
            ],
        }
        for index in range(2)
    ]
    task = _field_task({"action": action}, metadata=_semantic_metadata({"arm_joint": groups}))
    bounds = {
        "arm_joint": [
            {"side": "right", "stat": [{"q01": 0.0, "q99": 100.0}]},
            {"side": "right", "stat": [{"q01": 0.0, "q99": 0.1}]},
        ]
    }
    operators.ActionTrajectoryQualityOperator(external_quantile_bounds=bounds).process(task)
    report = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_frames"] == [20]


def _split_arm_metadata(
    left_dim: int,
    right_dim: int,
    *,
    report: dict[str, Any],
) -> dict[str, object]:
    metadata = _semantic_metadata(
        {
            "arm_joint": [
                {
                    "side": side,
                    "action": [
                        {
                            "pair_id": f"{side}_arm",
                            "data": [
                                {
                                    "col_name": f"action.{side}_arm",
                                    "shape": [dim],
                                    "col_arr_idx": [0, dim],
                                }
                            ],
                        }
                    ],
                }
                for side, dim in (("left", left_dim), ("right", right_dim))
            ]
        }
    )
    results = cast(dict[str, Any], metadata["dataset_operator_results"])
    results["action_trajectory_statistics"] = report
    return metadata


def _statistics_report(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "success": True,
        "action_key": "action",
        "selection_source": "dataset_semantic_parsing",
        "action_indices": [0, 1],
        "num_episodes_used": 2,
        "num_frames_used": 16,
        "lower_bound": [-1000.0, -1000.0],
        "upper_bound": [1000.0, 1000.0],
        "group_name": "arm_joint",
        "source": "action",
        "sides": [
            {"side": "left", "action_indices": [0, 1], "columns": ["action.left_arm"]},
            {"side": "right", "action_indices": [0, 1], "columns": ["action.right_arm"]},
        ],
        "pooled_across_sides": True,
        "motion_dim": 2,
        "num_episodes_skipped": 0,
        "quantile_bounds": {},
    }
    report.update(overrides)
    return report


def test_action_trajectory_quality_prefers_per_side_dataset_quantile_bounds() -> None:
    left = [[5.0, 5.0] if index == 10 else [0.0, 0.0] for index in range(30)]
    right = [[0.0, 0.0] for _ in range(30)]
    report = _statistics_report(
        quantile_bounds={
            "arm_joint": [
                {
                    "side": "left",
                    "source": "action",
                    "stat": [{"q01": 0.0, "q99": 0.1}, {"q01": 0.0, "q99": 0.1}],
                },
                {
                    "side": "right",
                    "source": "action",
                    "stat": [{"q01": 0.0, "q99": 100.0}, {"q01": 0.0, "q99": 100.0}],
                },
            ]
        }
    )
    task = _field_task(
        {"action.left_arm": left, "action.right_arm": right},
        metadata=_split_arm_metadata(2, 2, report=report),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["extreme_value_frames"] == [10]
    assert result["extreme_value_scope"] == "dataset"


def test_action_trajectory_quality_rejects_dataset_bounds_with_mismatched_motion_dim() -> None:
    left = [[5.0] * 4 if index == 10 else [0.0] * 4 for index in range(30)]
    right = [[0.5] * 3 if index == 20 else [0.0] * 3 for index in range(30)]
    report = _statistics_report(
        action_indices=[0, 1, 2, 3],
        lower_bound=[-0.1] * 4,
        upper_bound=[0.2] * 4,
        sides=[
            {"side": "left", "action_indices": [0, 1, 2, 3], "columns": ["action.left_arm"]},
            {"side": "right", "action_indices": [0, 1, 2], "columns": ["action.right_arm"]},
        ],
        pooled_across_sides=False,
        motion_dim=4,
        quantile_bounds={
            "arm_joint": [
                {
                    "side": "left",
                    "source": "action",
                    "stat": [{"q01": 0.0, "q99": 0.1}] * 4,
                }
            ]
        },
    )
    task = _field_task(
        {"action.left_arm": left, "action.right_arm": right},
        metadata=_split_arm_metadata(4, 3, report=report),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["extreme_value_frames"] == [10]
    assert result["extreme_value_scope"] == "episode"


def test_action_scores_flatten_nd_semantic_dimensions_consistently() -> None:
    values = [
        [
            [float(index), float(index + 1), float(index + 2)],
            [
                float(index + 3),
                float(index + 4),
                float(index + 5),
            ],
        ]
        for index in range(30)
    ]
    task = _field_task(
        {"action": values, "observation.state": values},
        metadata=_semantic_metadata(
            {
                "arm_joint": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "shape": [2, 3],
                                "col_arr_idx": [[0, 2], [1, 3]],
                            }
                        ],
                        "observation": [
                            {
                                "col_name": "raw_state",
                                "shape": [2, 3],
                                "col_arr_idx": [[0, 2], [1, 3]],
                            }
                        ],
                    }
                ]
            }
        ),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    quality = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert quality["action_indices"] == [1, 2, 4, 5]
    assert quality["observation_indices"] == [1, 2, 4, 5]
    assert quality["compared_dimensions"] == 4


def test_action_trajectory_quality_compares_shared_semantic_dimensions() -> None:
    task = _field_task(
        {
            "action": [[float(index), float(index + 1)] for index in range(30)],
            "observation.state": [[float(index), float(index + 1)] for index in range(30)],
        },
        metadata=_semantic_metadata(
            {
                "arm_joint": [
                    {
                        "action": [{"col_name": "raw_action", "shape": [2], "col_arr_idx": [0, 2]}],
                        "observation": [
                            {"col_name": "raw_state", "shape": [2], "col_arr_idx": [0, 1]}
                        ],
                    }
                ]
            }
        ),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is True
    assert result["action_indices"] == [0, 1]
    assert result["observation_indices"] == [0]
    assert result["compared_dimensions"] == 2


def test_action_trajectory_quality_reports_unordered_semantic_index_overflow() -> None:
    task = _field_task(
        {"action": [[0.0, 1.0] for _ in range(3)]},
        metadata=_semantic_metadata(
            {
                "ee_pose": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [6],
                                "col_arr_idx": [5, 6],
                            },
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [6],
                                "col_arr_idx": [0, 1],
                            },
                        ]
                    }
                ]
            }
        ),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is False
    assert "exceeds field width" in result["error_message"]


def test_action_trajectory_quality_reports_t6_and_t8_state_metrics() -> None:
    task = _field_task(
        {
            "action": [[float(index), float(-index)] for index in range(30)],
            "observation.state": [[-1.0, 0.0]]
            + [[float(index), float(index)] for index in range(29)],
        }
    )

    operators.ActionTrajectoryQualityOperator(motion_end=1).process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is True
    assert result["compared_dimensions"] == 1
    assert result["trend_alignment_score"] == pytest.approx(1.0)
    assert result["actuator_saturation_score"] == pytest.approx(1.0)
    assert task.episodes[0].is_active


def test_action_trajectory_quality_preserves_static_alignment_dimension_positions() -> None:
    task = _field_task(
        {
            "action": [[0.0, float(index)] for index in range(30)],
            "observation.state": [[0.0, -1.0]] + [[0.0, float(index)] for index in range(29)],
        }
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["trend_alignment_score"] == pytest.approx(1.0)
    assert result["trend_alignment_da"][0] == -1.0
    assert result["trend_alignment_lags"][0] == 0
    assert len(result["trend_alignment_da"]) == 2
    assert len(result["trend_alignment_lags"]) == 2


def test_action_trajectory_quality_ignores_lag_with_fewer_than_four_samples() -> None:
    action = np.asarray([3.0, -2.0, 3.0, -3.0, 0.0, -2.0])
    state = np.asarray([-2.0, 1.0, -1.0, 0.0, -2.0, -2.0])

    assert _best_lag(action, state, np=np, max_lag=3) == -1


def test_action_trajectory_quality_uses_paired_semantic_dimensions() -> None:
    task = _field_task(
        {
            "action": [
                [float(index % 2), float(index), float(index % 3), float(-index)]
                for index in range(30)
            ],
            "observation.state": [
                [float(-index), float(index % 5), float(index), float(index % 2)]
                for index in range(30)
            ],
        },
        metadata=_semantic_metadata(
            {
                "ee_pose": [
                    {
                        "action": [
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [4],
                                "col_arr_idx": [1, 2],
                            },
                            {
                                "col_name": "raw_action",
                                "col_idx": 0,
                                "shape": [4],
                                "col_arr_idx": [3, 4],
                            },
                        ],
                        "observation": [
                            {
                                "col_name": "raw_state",
                                "col_idx": 1,
                                "shape": [4],
                                "col_arr_idx": [2, 3],
                            },
                            {
                                "col_name": "raw_state",
                                "col_idx": 1,
                                "shape": [4],
                                "col_arr_idx": [0, 1],
                            },
                        ],
                    }
                ]
            }
        ),
    )

    operators.ActionTrajectoryQualityOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["action_trajectory_quality"]
    assert result["success"] is True
    assert result["selection_source"] == "dataset_semantic_parsing"
    assert result["action_indices"] == [1, 3]
    assert result["observation_indices"] == [2, 0]
    assert result["compared_dimensions"] == 2
    assert result["trend_alignment_score"] == pytest.approx(1.0)


def test_episode_format_validation_records_issues_without_filtering_episode(tmp_path: Path) -> None:
    video_path = tmp_path / "format.avi"
    _write_video(video_path, [0, 20, 40, 60, 80, 100])
    task = _video_task(video_path)
    episode = task.episodes[0]
    episode.fields = {
        "action": [[0.0], [1.0], [2.0], [3.0], [4.0]],
        "observation.state": [[0.0], [1.0], [float("nan")], [3.0], [4.0], [5.0]],
    }

    operators.EpisodeFormatValidationOperator(emit_format_report=True).process(task)

    result = task.episodes[0].metadata["operator_results"]["episode_format_validation"]
    assert result["passed"] is False
    assert {issue["category"] for issue in result["issues"]} == {"data", "consistency"}
    report = result["qc_format_report"]
    assert report["passed"] is False
    assert report["issues"] == result["issues"]
    assert report["video_frame_counts"] == {"camera": 6}
    assert task.episodes[0].is_active


def test_episode_format_validation_matches_v21_index_and_timestamp_rules(tmp_path: Path) -> None:
    video_path = tmp_path / "format.avi"
    _write_video(video_path, [0, 20, 40, 60, 80, 100])
    task = _video_task(video_path)
    episode = task.episodes[0]
    episode.fields = {
        "action.arm": [[0.0]] * 6,
        "observation.state": [[0.0]] * 6,
        "timestamp": [0.0, 0.2, 0.4, 0.65, 0.85, 1.05],
        "frame_index": list(range(6)),
        "episode_index": [0] * 6,
        "index": list(range(6)),
        "task_index": [0] * 6,
    }
    episode.metadata.update(
        {
            "fps": 5.0,
            "media_metadata": {
                "camera": {
                    "shape": [12, 16, 3],
                    "names": ["height", "width", "channels"],
                    "video_info": {"video.fps": 5.0},
                }
            },
        }
    )

    operators.EpisodeFormatValidationOperator().process(task)

    result = episode.metadata["operator_results"]["episode_format_validation"]
    assert result["passed"] is True
    assert result["video_resolutions"] == {"camera": [12, 16]}
    assert result["video_fps"] == {"camera": pytest.approx(5.0)}
    assert [(issue["level"], issue["category"]) for issue in result["issues"]] == [
        ("warning", "data")
    ]


def test_episode_format_validation_accepts_declared_resolution_mismatch(tmp_path: Path) -> None:
    video_path = tmp_path / "format.avi"
    _write_video(video_path, [0, 20, 40, 60, 80, 100])
    task = _video_task(video_path)
    episode = task.episodes[0]
    episode.fields = {
        "action.arm": [[0.0]] * 6,
        "observation.state": [[0.0]] * 6,
        "timestamp": [index / 5 for index in range(6)],
        "frame_index": list(range(6)),
        "episode_index": [0] * 6,
        "index": list(range(6)),
        "task_index": [0] * 6,
    }
    episode.metadata.update(
        {
            "fps": 5.0,
            "media_metadata": {
                "camera": {
                    "shape": [24, 32, 3],
                    "names": ["height", "width", "channels"],
                    "video_info": {"video.fps": 5.0},
                }
            },
        }
    )

    operators.EpisodeFormatValidationOperator().process(task)

    result = episode.metadata["operator_results"]["episode_format_validation"]
    assert result["passed"] is True
    assert result["video_resolutions"] == {"camera": [12, 16]}
    assert len(result["issues"]) == 1
    assert result["issues"][0]["level"] == "warning"
    assert "resolution (12, 16) does not match declared (24, 32)" in result["issues"][0]["message"]
    assert episode.is_active
    assert "format_passed" in episode.tags
    assert "format_has_warning" in episode.tags


def test_episode_format_validation_rejects_discontinuous_indices_and_timestamps() -> None:
    task = _field_task(
        {
            "action.arm": [[0.0], [1.0], [2.0]],
            "observation.state": [[0.0], [1.0], [2.0]],
            "timestamp": [0.0, 0.1, 0.1],
            "frame_index": [0, 2, 3],
            "episode_index": [0, 0, 0],
            "index": [0, 1, 2],
            "task_index": [0, 0, 0],
        },
        metadata={"fps": 10.0, "frame_count": 3},
    )

    operators.EpisodeFormatValidationOperator().process(task)

    result = task.episodes[0].metadata["operator_results"]["episode_format_validation"]
    assert result["passed"] is False
    messages = [issue["message"] for issue in result["issues"]]
    assert any("frame_index" in message for message in messages)
    assert any("timestamp" in message and "monotonically" in message for message in messages)


@pytest.mark.parametrize(
    ("is_ego", "with_media", "expected_passed"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_episode_format_validation_recognizes_separate_ego_media(
    tmp_path: Path, is_ego: bool, with_media: bool, expected_passed: bool
) -> None:
    video = tmp_path / "ego.avi"
    _write_video(video, [0, 30, 60, 90, 120, 150])
    task = _video_task(video)
    episode = task.episodes[0]
    media = episode.media.pop("camera")
    if with_media:
        episode.media["observation.images.ego"] = media
    episode.fields.update(
        {
            "timestamp": [index / 5 for index in range(6)],
            "frame_index": list(range(6)),
            "episode_index": [0] * 6,
            "index": list(range(6)),
            "task_index": [0] * 6,
        }
    )
    episode.metadata.update(fps=5.0, frame_count=6)

    operators.EpisodeFormatValidationOperator(is_ego=is_ego).process(task)

    report = episode.metadata["operator_results"]["episode_format_validation"]
    assert report["passed"] is expected_passed
    messages = [issue["message"] for issue in report["issues"]]
    assert any("missing observation" in message for message in messages) is not with_media
    if not is_ego:
        assert "missing required action.* field" in messages
    elif with_media:
        assert any(
            issue["level"] == "warning" and "action" in issue["message"]
            for issue in report["issues"]
        )


def test_episode_format_validation_warns_when_ego_has_no_action_data() -> None:
    task = _field_task(
        {
            "observation.image_feature": [0.0, 1.0],
            "timestamp": [0.0, 0.1],
            "frame_index": [0, 1],
            "episode_index": [0, 0],
            "index": [0, 1],
            "task_index": [0, 0],
        },
        metadata={"fps": 10.0, "frame_count": 2},
    )

    operators.EpisodeFormatValidationOperator(is_ego=True).process(task)

    report = task.episodes[0].metadata["operator_results"]["episode_format_validation"]
    assert report["passed"] is True
    assert any(
        issue["level"] == "warning" and "action" in issue["message"] for issue in report["issues"]
    )


@pytest.mark.parametrize("field_name", ["action.arm", "observation.state"])
def test_episode_format_validation_accepts_simulation_with_either_field(
    field_name: str,
) -> None:
    task = _field_task(
        {
            field_name: [[0.0], [1.0]],
            "timestamp": [0.0, 0.1],
            "frame_index": [0, 1],
            "episode_index": [0, 0],
            "index": [0, 1],
            "task_index": [0, 0],
        },
        metadata={
            "fps": 10.0,
            "frame_count": 2,
            "dataset_operator_results": {"dataset_format_validation": {"is_simulation": True}},
        },
    )

    operators.EpisodeFormatValidationOperator().process(task)

    report = task.episodes[0].metadata["operator_results"]["episode_format_validation"]
    assert report["passed"] is True
    assert not any(issue["category"] == "data" for issue in report["issues"])
