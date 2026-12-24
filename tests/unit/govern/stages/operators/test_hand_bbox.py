from __future__ import annotations

import copy
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import EpisodeDataError
from recipe.common.media._artifacts import read_operator_file
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)

cv2 = pytest.importorskip("cv2")


def _module() -> Any:
    from recipe.govern.stages.operators import hand_bbox

    return hand_bbox


def _episode(tmp_path: Path, *, frames: int = 30, fps: float = 30.0) -> Episode:
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (96, 64))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((64, 96, 3), index * 6 % 240, dtype=np.uint8))
    writer.release()
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="oss://test-data/source-dataset/",
        episode_key="7",
        source_order=7,
    )
    points = np.column_stack((np.linspace(8, 36, 21), np.linspace(8, 28, 21)))
    joints = np.column_stack(((points - [48, 32]) / 100 * 2, np.full(21, 2)))
    return Episode(
        EpisodeRef.from_source(source, frame_count=frames),
        fields={
            "timestamp": np.arange(frames) / fps,
            "left": np.tile(joints.reshape(1, 63), (frames, 1)),
            "right": np.tile(joints.reshape(1, 63), (frames, 1)),
            "camera": np.tile([0, 0, 0, 1, 0, 0, 0], (frames, 1)),
        },
        media={
            "camera": EpisodeMedia(
                source_ref=ArtifactRef(
                    location=StorageLocation(
                        uri=video.as_uri(),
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
        metadata={"fps": fps},
    )


REFERENCE = {
    "camera": {
        "left_key": "left",
        "right_key": "right",
        "camera_pose_key": "camera",
        "intrinsics": [100, 100, 48, 32],
    }
}


class Detector:
    def __init__(self, *, fail_at: int | None = None) -> None:
        self.means: list[float] = []
        self.fail_at = fail_at

    def detect(self, frame: Any) -> list[dict[str, Any]]:
        self.means.append(float(frame.mean()))
        if self.fail_at == len(self.means):
            raise RuntimeError("inference failed")
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[8:28, 8:36] = True
        return [{"side": "left", "xyxy": [8, 8, 36, 28], "confidence": 0.9, "mask": mask}]


def test_sample_rate_preserves_source_indices_without_integer_stride_drift() -> None:
    module = _module()
    assert list(module.sample_frame_indices(30, 30.0, 3)) == [0, 10, 20]
    assert list(module.sample_frame_indices(30, 30.0, None)) == list(range(30))
    assert list(module.sample_frame_indices(4, 10.0, 100)) == [0, 1, 2, 3]
    assert list(module.sample_frame_indices(20, 10.0, 3)) == [0, 4, 7, 10, 14, 17]
    indices = list(module.sample_frame_indices(10000, 29.97, 3))
    assert len(indices) == 1001
    assert indices[-1] == 9990
    for ordinal, index in enumerate(indices):
        assert 0 <= index / 29.97 - ordinal / 3 < 1 / 29.97 + 1e-9


@pytest.mark.parametrize(
    "name,value",
    [
        ("sample_fps", 0),
        ("sample_fps", -1),
        ("sample_fps", True),
        ("sample_fps", float("nan")),
        ("sample_fps", float("inf")),
        ("confidence_threshold", 0),
        ("confidence_threshold", 1.01),
        ("confidence_threshold", True),
        ("streams", "camera"),
        ("streams", ["camera", "camera"]),
        ("source_reference", {"camera": {"left_key": "left"}}),
    ],
)
def test_invalid_configuration_is_rejected(name: str, value: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        _module().HandBBoxOperator(**{name: value})


def test_selection_uses_strict_threshold_and_does_not_guess_duplicate_sides() -> None:
    module = _module()
    mask = np.ones((4, 8), dtype=bool)
    raw = [
        {"side": "left", "xyxy": [0, 0, 3, 4], "confidence": 0.5, "mask": mask},
        {"side": "left", "xyxy": [0, 0, 3, 4], "confidence": 0.8, "mask": mask},
        {"side": "right", "xyxy": [0, 0, 3, 4], "confidence": 0.9, "mask": mask},
    ]
    selected = module.select_hands(raw, 0.5, 8, 4)
    assert len(selected) == 1 and selected[0]["side"] == "unknown"
    assert selected[0]["confidence"] == 0.9
    assert raw[2]["side"] == "right"
    assert module.select_hands(raw, 0.9, 8, 4) == []
    raw.append({"side": "right", "xyxy": [5, 0, 8, 4], "confidence": 0.7, "mask": mask})
    selected = module.select_hands(raw, 0.5, 8, 4)
    assert [(d["side"], d["confidence"]) for d in selected] == [("left", 0.8), ("right", 0.7)]


def test_stage_writes_only_sampled_frames_with_source_identity_masks_and_skeleton(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pycocotools.mask")
    module = _module()
    operator = module.HandBBoxOperator(sample_fps=3, source_reference=REFERENCE)
    detector = Detector()
    operator._detector = detector
    episode = _episode(tmp_path)
    task = operator.process(EpisodeTask.from_episodes([episode]))
    assert task.episodes[0] is episode
    assert detector.means == pytest.approx([0, 60, 120], abs=2)
    result = episode.metadata["operator_results"]["hand_bbox"]
    assert result["sampled_frame_count"] == 3 and result["hand_presence_ratio"] == 1
    artifact = episode.metadata["operator_artifacts"]["hand_bbox"]
    files = {record["name"]: record for record in artifact["files"]}
    assert set(files) == {"view-000/video.mp4", "view-000/parameters.jsonl"}
    rows = [
        json.loads(line)
        for line in read_operator_file(files["view-000/parameters.jsonl"], None).splitlines()
    ]
    assert [row["frame_index"] for row in rows] == [0, 10, 20]
    assert [row["output_frame_index"] for row in rows] == [0, 1, 2]
    assert [row["timestamp"] for row in rows] == pytest.approx([0, 1 / 3, 2 / 3])
    for row in rows:
        assert row["dataset_path"] == "oss://test-data/source-dataset/"
        assert row["episode_index"] == 7
        assert row["left_bbox"] == pytest.approx([8 / 96, 8 / 64, 36 / 96, 28 / 64])
        assert row["right_bbox"] is None and row["right_mask"] is None
        assert row["left_source_iou"] == pytest.approx(1)
        assert row["right_source_iou"] == 0 and row["mean_source_iou"] == pytest.approx(0.5)
        points = np.asarray(row["source_left_keypoints"])
        assert points.shape == (21, 2) and (points >= 0).all() and (points <= 1).all()
        assert len(row["source_hand_edges"]) == 20
        from pycocotools import mask as coco_mask

        rle = row["left_mask"]
        decoded = coco_mask.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})
        assert decoded.shape == (64, 96) and int(decoded.sum()) == 560
    path = tmp_path / "result.mp4"
    path.write_bytes(read_operator_file(files["view-000/video.mp4"], None))
    capture = cv2.VideoCapture(str(path))
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(3)
    decoded_frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded_frames.append(frame)
    capture.release()
    assert len(decoded_frames) == 3
    assert np.count_nonzero(decoded_frames[1].max(axis=2) - decoded_frames[1].min(axis=2)) > 40


def test_missing_reference_is_unknown_and_failures_publish_no_success(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools.mask")
    module = _module()
    episode = _episode(tmp_path, frames=2)
    operator = module.HandBBoxOperator()
    operator._detector = Detector()
    operator.process_episode(episode)
    record = next(
        f
        for f in episode.metadata["operator_artifacts"]["hand_bbox"]["files"]
        if f["name"].endswith(".jsonl")
    )
    row = json.loads(read_operator_file(record, None).splitlines()[0])
    assert row["mean_source_iou"] is None and row["source_left_keypoints"] is None
    failed = _episode(tmp_path, frames=2)
    operator._detector = Detector(fail_at=2)
    with pytest.raises(RuntimeError, match="inference failed"):
        operator.process_episode(failed)
    assert "hand_bbox" not in failed.metadata.get("operator_results", {})
    assert "hand_bbox" not in failed.metadata.get("operator_artifacts", {})


def test_configured_reference_requires_aligned_fields_and_camera_quaternion(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools.mask")
    module = _module()
    operator = module.HandBBoxOperator(source_reference=copy.deepcopy(REFERENCE))
    operator._detector = Detector()
    episode = _episode(tmp_path)
    del episode.fields["right"]
    with pytest.raises(EpisodeDataError, match="right"):
        operator.process_episode(episode)
    episode = _episode(tmp_path)
    episode.fields["camera"][0, 3:] = 0
    with pytest.raises(EpisodeDataError, match="quaternion"):
        operator.process_episode(episode)


def test_hand_bbox_is_registered_without_importing_sam3() -> None:
    from recipe.common.core.registry import ComponentKind
    from recipe.govern.registry import create_builtin_registry

    registry = create_builtin_registry()
    bbox = registry.resolve("hand_bbox", kind=ComponentKind.OPERATOR).runtime
    pose = registry.resolve("dynhamer_hand_pose", kind=ComponentKind.OPERATOR).runtime
    assert bbox is not None and pose is not None
    assert bbox.models == pose.models
    assert bbox.models[0].files[0].name == "sam3.pt"


@pytest.mark.parametrize("include_masks", [False, True])
def test_shared_detector_uses_both_prompts_and_returns_only_requested_masks(
    include_masks: bool,
) -> None:
    from recipe.common.model_assets.sam3_hand import Sam3HandDetector

    class Tensor:
        def __init__(self, values: Any) -> None:
            self.values = values

        def float(self) -> Tensor:
            return self

        def cpu(self) -> Tensor:
            return self

        def tolist(self) -> Any:
            return self.values

    class Processor:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def set_image(self, rgb: Any) -> object:
            assert rgb[0, 0].tolist() == [30, 20, 10]
            return self

        def set_text_prompt(self, *, prompt: str, state: object) -> dict[str, Any]:
            assert state is self
            self.prompts.append(prompt)
            if prompt == "left hand":
                boxes, scores = [[1, 1, 3, 3], [1, 2, 3, 4]], [0.8, 0.75]
            else:
                boxes, scores = [], []
            result = {"boxes": Tensor(boxes), "scores": Tensor(scores)}
            if include_masks:
                result["masks"] = np.ones((len(scores), 1, 4, 3), dtype=bool)
            return result

    detector = Sam3HandDetector.__new__(Sam3HandDetector)
    detector.torch = SimpleNamespace(
        inference_mode=nullcontext,
        autocast=lambda *_args, **_kwargs: nullcontext(),
        bfloat16=object(),
        bool=np.dtype(bool),
    )
    detector.cv2 = cv2
    detector.image = SimpleNamespace(fromarray=lambda rgb: rgb)
    detector.processor = processor = Processor()
    detector.threshold = 0.75
    detector.include_masks = include_masks
    frame = np.full((4, 3, 3), [10, 20, 30], dtype=np.uint8)

    [candidate] = detector.detect(frame)
    assert processor.prompts == ["left hand", "right hand"]
    assert ("mask" in candidate) is include_masks
    if include_masks:
        np.testing.assert_array_equal(candidate.pop("mask"), np.ones((4, 3), dtype=bool))
    assert candidate == {"side": "left", "xyxy": [1, 1, 3, 3], "confidence": 0.8}


@pytest.mark.parametrize("field", ["left", "timestamp"])
def test_nonnumeric_source_reference_is_an_episode_data_error(tmp_path: Path, field: str) -> None:
    pytest.importorskip("pycocotools.mask")
    operator = _module().HandBBoxOperator(source_reference=REFERENCE)
    operator._detector = Detector()
    episode = _episode(tmp_path)
    episode.fields[field] = "not numeric"
    with pytest.raises(EpisodeDataError, match="numeric"):
        operator.process_episode(episode)
