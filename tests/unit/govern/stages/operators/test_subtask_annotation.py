from __future__ import annotations

import base64
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, cast

import av
import cv2
import numpy as np
import pytest

from recipe.common.core import (
    Episode,
    EpisodeMedia,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.media import MediaAccessor
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.executor.ray_data import is_actor_stage
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages.datasets.semantic_parsing import LLMPermanentError
from recipe.govern.stages.operators import DerivationTask
from recipe.govern.stages.operators._video import open_video_capture, sample_uniform_rgb_frames
from recipe.govern.stages.operators.keyframe_detection import VideoKeyframeDetectionOperator
from recipe.govern.stages.operators.subtask_annotation import (
    SubtaskAnnotationOperator,
    _read_rgb_frames,
)

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class _Responses:
    def __init__(self, *responses: dict[str, object] | str) -> None:
        self.responses = iter(responses)
        self.calls: list[list[dict[str, object]]] = []
        self.kwargs: list[dict[str, object]] = []

    def call(self, messages: list[dict[str, object]], **kwargs: object) -> str:
        self.calls.append(messages)
        self.kwargs.append(kwargs)
        response = next(self.responses)
        return response if isinstance(response, str) else json.dumps(response)


class _FakeLease:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> _FakeLease:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeMediaAccessor:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[str, str]] = []

    def acquire(self, episode: Episode, stream: str) -> _FakeLease:
        self.calls.append((episode.episode_uid, stream))
        return _FakeLease(self.path)


def _task(
    tmp_path: Path,
    *,
    frame_count: int = 6,
    fps: float = 5.0,
    codec: str | None = None,
    dataset_uri: str | None = None,
    index: int = 0,
) -> EpisodeTask:
    video = tmp_path / ("episode.mp4" if codec else "episode.avi")
    if codec is None:
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (16, 12))
        assert writer.isOpened()
        try:
            for value in range(frame_count):
                writer.write(np.full((12, 16, 3), value * 20 % 256, dtype=np.uint8))
        finally:
            writer.release()
    else:
        with av.open(str(video), mode="w") as container:
            encoded_stream = container.add_stream(codec, rate=int(fps))
            encoded_stream.width = 16
            encoded_stream.height = 12
            encoded_stream.pix_fmt = "yuv420p"
            for value in range(frame_count):
                frame = av.VideoFrame.from_ndarray(
                    np.full((12, 16, 3), value * 20 % 256, dtype=np.uint8),
                    format="rgb24",
                )
                for packet in encoded_stream.encode(frame):
                    container.mux(packet)
            for packet in encoded_stream.encode():
                container.mux(packet)
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef("lerobot_v21", dataset_uri or tmp_path.as_uri(), str(index), index),
            frame_count=frame_count,
        ),
        fields={"action": [[float(i), 1.0] for i in range(frame_count)]},
        media={
            "camera": EpisodeMedia(
                ArtifactRef(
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
        metadata={"task_description": "put the object into the box", "fps": fps},
    )
    return EpisodeTask.from_episodes([episode])


def _step_action(task: EpisodeTask, at: int) -> None:
    task.episodes[0].fields["action"] = [
        [float(i), 1.0 if i < at else 0.0] for i in range(task.episodes[0].ref.frame_count or 0)
    ]


def _annotator(*responses: dict[str, object] | str, **kwargs: object) -> SubtaskAnnotationOperator:
    return SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        _client_factory=lambda **_kwargs: _Responses(*responses),
        **kwargs,
    )


def test_keyframes_and_subtasks_use_task_pool() -> None:
    assert not is_actor_stage(VideoKeyframeDetectionOperator(stream="camera"))
    assert not is_actor_stage(_annotator())


def test_trajectory_keyframe_drives_parent_annotation(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=16)
    _step_action(task, 8)
    episode = task.episodes[0]
    VideoKeyframeDetectionOperator(stream="camera").process(task)

    keyframes = episode.metadata["operator_results"]["video_keyframe_detection"]
    assert keyframes["gripper_open_frames"] == [6]
    assert keyframes["keyframe_indices"] == [6]
    assert keyframes["events"] == [{"frame_index": 6, "type": "gripper_open"}]
    derived = _annotator(
        {"subaction": "grasp", "instruction": {"en": "grasp", "zh": "抓取"}},
        {"subaction": "place", "instruction": {"en": "place", "zh": "放下"}},
    ).process(task)

    assert isinstance(derived, DerivationTask)
    children = derived.derivations[0].result.children
    assert [(child.view_ref.sample_start, child.view_ref.sample_end) for child in children] == [
        (0, 6),
        (6, 16),
    ]
    assert [child.metadata_patch["annotation"]["subaction"] for child in children] == [
        "grasp",
        "place",
    ]
    assert children[1].metadata_patch["annotation"]["source_range"] == {"start": 6, "end": 15}
    assert episode.tags == {"derived"}
    assert "subtask_annotation" not in episode.metadata["operator_results"]


def test_namespaced_keyframe_result_drives_subtask_annotation(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=16)
    _step_action(task, 8)
    from recipe.schema import Recipe

    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "namespaced", "schema_version": "1.0"},
            "govern": {
                "operators": {
                    "reader": {"type": "lerobot", "paths": [str(tmp_path / "source")]},
                    "pipeline": [
                        *[{"example_tag": {"tag": f"prefix-{i}"}} for i in range(3)],
                        {"video_keyframe_detection": {"stream": "camera"}},
                        {
                            "subtask_annotation": {
                                "stream": "camera",
                                "model": "fixture-model",
                                "base_url": "https://example.invalid",
                            }
                        },
                    ],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )
    operators = (
        recipe.govern[0][1]
        .bind(
            create_builtin_registry(
                dynhamer_runtime_paths=("python", "/opt/Dyn-HaMR", "/models/dynhamer"),
                faiss_index_coordinator=cast(Any, object()),
            )
        )
        .operators
    )
    keyframes = operators[3]
    annotator = operators[4]
    assert isinstance(keyframes, VideoKeyframeDetectionOperator)
    assert isinstance(annotator, SubtaskAnnotationOperator)
    assert keyframes.name == "govern.operators/pipeline.3.video_keyframe_detection"
    assert annotator.name == "govern.operators/pipeline.4.subtask_annotation"
    keyframes.process(task)
    assert keyframes.name in task.episodes[0].metadata["operator_results"]

    annotator._client_factory = lambda **_kwargs: _Responses(
        {"subaction": "grasp", "instruction": {"en": "grasp", "zh": "抓取"}},
        {"subaction": "place", "instruction": {"en": "place", "zh": "放下"}},
    )
    annotated = annotator.process(task)

    assert task.episodes[0].is_active
    assert len(annotated.derivations) == 1
    assert annotated.derivations[0].result.children


def test_adjacent_keyframes_always_sample_a_frame(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=125, fps=30.0)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    keyframes = task.episodes[0].metadata["operator_results"]["video_keyframe_detection"]
    keyframes["keyframe_indices"] = [122, 123]
    keyframes["events"] = []

    derived = _annotator(
        *({"subaction": "move", "instruction": {"en": "move"}} for _ in range(3))
    ).process(task)

    assert [
        (child.view_ref.sample_start, child.view_ref.sample_end)
        for child in derived.derivations[0].result.children
    ] == [(0, 122), (122, 123), (123, 125)]


def test_h264_keyframes_use_trajectory_frame_indices(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=16, codec="libx264")
    _step_action(task, 8)
    with open_video_capture(task.episodes[0], "camera") as capture:
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 16
        assert capture.get(cv2.CAP_PROP_FPS) == 5.0

    VideoKeyframeDetectionOperator(stream="camera").process(task)

    result = task.episodes[0].metadata["operator_results"]["video_keyframe_detection"]
    assert result["frame_count"] == 16
    assert result["fps"] == 5.0
    assert result["gripper_open_frames"] == [6]
    assert result["keyframe_timestamps"] == [1.2]


def test_av1_annotation_decodes_without_opencv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _task(tmp_path, frame_count=16, codec="libaom-av1")
    _step_action(task, 8)

    def reject_opencv(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("AV1 must use PyAV instead of OpenCV")

    monkeypatch.setattr(cv2, "VideoCapture", reject_opencv)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    derived = _annotator(
        {"subaction": "grasp", "instruction": {"en": "grasp", "zh": "抓取"}},
        {"subaction": "place", "instruction": {"en": "place", "zh": "放下"}},
    ).process(task)
    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.PASSED
    assert [
        (child.view_ref.sample_start, child.view_ref.sample_end)
        for child in derived.derivations[0].result.children
    ] == [(0, 6), (6, 16)]


def test_av1_uniform_sampling_can_repeat_a_frame(tmp_path: Path) -> None:
    episode = _task(tmp_path, codec="libaom-av1").episodes[0]
    sampled = sample_uniform_rgb_frames(episode, "camera", count=7)
    assert sampled.total_frames == 6
    assert sampled.frame_indices == (0, 0, 1, 2, 3, 4, 5)
    assert len(sampled.frames) == 7


def test_semantic_hands_change_and_state_fallback(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=16)
    episode = task.episodes[0]
    episode.fields.clear()
    episode.fields["observation.state"] = [[float(i), 1.0 if i < 10 else 0.0] for i in range(16)]
    entry = {"col_name": "observation.state", "shape": [2], "col_arr_idx": [0, 1]}
    hand = {"col_name": "observation.state", "shape": [2], "col_arr_idx": [1, 2]}
    episode.metadata["dataset_operator_results"] = {
        "dataset_semantic_parsing": {
            "arm_joint": [{"observation": [{"pair_id": "arm", "data": [entry]}]}],
            "hands": [{"observation": [{"pair_id": "hand", "data": [hand]}]}],
        }
    }

    VideoKeyframeDetectionOperator(stream="camera").process(task)

    result = episode.metadata["operator_results"]["video_keyframe_detection"]
    assert result["hands_change_frames"] == [8]
    assert result["keyframe_indices"] == [8]
    assert result["gripper_open_frames"] == []


def test_each_gripper_dimension_keeps_its_own_transition(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=20)
    episode = task.episodes[0]
    episode.fields["action"] = [
        [float(i), 1.0 if i < 10 else 0.0, 1.0 if i < 12 else 0.0] for i in range(20)
    ]
    episode.metadata["dataset_operator_results"] = {
        "dataset_semantic_parsing": {
            "arm_joint": [
                {
                    "action": [
                        {
                            "pair_id": "arm",
                            "data": [{"col_name": "action", "shape": [3], "col_arr_idx": [0, 1]}],
                        }
                    ]
                }
            ],
            "gripper": [
                {
                    "action": [
                        {
                            "pair_id": "gripper",
                            "data": [{"col_name": "action", "shape": [3], "col_arr_idx": [1, 3]}],
                        }
                    ]
                }
            ],
        }
    }

    VideoKeyframeDetectionOperator(stream="camera").process(task)

    result = episode.metadata["operator_results"]["video_keyframe_detection"]
    assert result["gripper_open_frames"] == [8, 10]
    assert result["keyframe_indices"] == [8, 10]


def test_single_dimension_action_uses_v2_gripper_default(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=16)
    task.episodes[0].fields["action"] = [[1.0 if i < 8 else 0.0] for i in range(16)]

    VideoKeyframeDetectionOperator(stream="camera").process(task)

    result = task.episodes[0].metadata["operator_results"]["video_keyframe_detection"]
    assert result["gripper_open_frames"] == [6]


def test_static_interval_yields_one_midpoint(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=40)
    position = 0.0
    motion = []
    for index in range(40):
        if not 12 <= index < 30:
            position += 1.0
        motion.append([position, 1.0])
    task.episodes[0].fields["action"] = motion

    VideoKeyframeDetectionOperator(stream="camera").process(task)

    static = task.episodes[0].metadata["operator_results"]["video_keyframe_detection"][
        "static_frames"
    ]
    assert len(static) == 1
    assert 16 <= static[0] <= 26


def test_keyframe_rejects_mismatched_trajectory(tmp_path: Path) -> None:
    task = _task(tmp_path)
    task.episodes[0].fields["action"] = [[0.0, 1.0]]
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_keyframe_detection" not in task.episodes[0].metadata.get("operator_results", {})


def test_action_keyframes_ignore_unused_state_field(tmp_path: Path) -> None:
    task = _task(tmp_path)
    task.episodes[0].fields["observation.state"] = "not a trajectory"

    VideoKeyframeDetectionOperator(stream="camera").process(task)

    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.PASSED


def test_no_keyframes_still_annotates_whole_episode(tmp_path: Path) -> None:
    task = _task(tmp_path)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    derived = _annotator(
        {"subaction": "move", "instruction": {"en": "move arm", "zh": "移动机械臂"}}
    ).process(task)
    assert [
        (c.view_ref.sample_start, c.view_ref.sample_end)
        for c in derived.derivations[0].result.children
    ] == [(0, 6)]


def test_subtask_rejects_stale_video_keyframe_result(tmp_path: Path) -> None:
    task = _task(tmp_path)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    task.episodes[0].metadata["operator_results"]["video_keyframe_detection"]["producer"][
        "version"
    ] = "1"
    client = _Responses({"subaction": "move", "instruction": {"en": "move"}})
    derived = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        _client_factory=lambda **_kwargs: client,
    ).process(task)

    assert derived.derivations == ()
    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.FAILED
    assert client.calls == []


def test_subtask_annotation_initializes_remote_media_accessor_lazily(tmp_path: Path) -> None:
    task = _task(tmp_path)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    local_video = tmp_path / "episode.avi"
    task.episodes[0].media = {"camera": "oss://dataset/episode.avi"}  # type: ignore[dict-item]
    accessor = _FakeMediaAccessor(local_video)
    annotator = _annotator(
        {"subaction": "move", "instruction": {"en": "move arm", "zh": "移动机械臂"}},
        media_accessor_factory=lambda: cast(MediaAccessor, accessor),
    )
    assert len(annotator.process(task).derivations) == 1
    assert accessor.calls == [(task.episodes[0].episode_uid, "camera")]


def test_subtask_annotation_samples_all_views_at_prototype_size(tmp_path: Path) -> None:
    task = _task(tmp_path)
    episode = task.episodes[0]
    episode.media["second_camera"] = episode.media["camera"]
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    client = _Responses('result: {"subaction":"move","instruction":"move arm"}')
    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream=None,
        _client_factory=lambda **_kwargs: client,
    )
    derived = annotator.process(task)
    assert derived.derivations[0].result.children[0].metadata_patch["annotation"]["label"] == {
        "en": "move arm"
    }
    content = client.calls[0][1]["content"]
    images = [item for item in content if item["type"] == "image_url"]
    assert len(images) == 6
    encoded = images[0]["image_url"]["url"].partition(",")[2]
    decoded = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded.shape[:2] == (336, 336)
    assert "Wrist Camera (3 frames)" in content[0]["text"]
    assert "Third-Person Camera (3 frames)" in content[0]["text"]


def test_annotation_producer_tracks_keyframe_config(tmp_path: Path) -> None:
    digests = []
    for threshold in (0.7, 0.8):
        location = tmp_path / str(threshold)
        location.mkdir()
        task = _task(location)
        VideoKeyframeDetectionOperator(stream="camera", gripper_threshold=threshold).process(task)
        derived = _annotator(
            {"subaction": "move", "instruction": {"en": "move arm", "zh": "移动机械臂"}}
        ).process(task)
        digests.append(derived.derivations[0].producer.parameters_sha256)
    assert digests[0] != digests[1]


def test_invalid_second_segment_does_not_publish_partial_annotations(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=16)
    _step_action(task, 8)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    derived = _annotator(
        {"subaction": "grasp", "instruction": {"en": "grasp", "zh": "抓取"}},
        {"subaction": "", "instruction": {"en": "place", "zh": "放下"}},
    ).process(task)
    assert derived.derivations == ()
    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.FAILED
    assert "derived" not in task.episodes[0].tags


def test_annotation_defaults_to_retrying_client(tmp_path: Path) -> None:
    task = _task(tmp_path)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    factory_kwargs: dict[str, object] = {}

    def factory(**kwargs: object) -> _Responses:
        factory_kwargs.update(kwargs)
        return _Responses({"subaction": "move", "instruction": {"en": "move arm"}})

    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        _client_factory=factory,
    )
    annotator.process(task)
    assert factory_kwargs["max_retries"] == 2


def test_annotation_retry_budget_is_configurable(tmp_path: Path) -> None:
    task = _task(tmp_path)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    factory_kwargs: dict[str, object] = {}

    def factory(**kwargs: object) -> _Responses:
        factory_kwargs.update(kwargs)
        return _Responses({"subaction": "move", "instruction": {"en": "move arm"}})

    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        max_retries=3,
        _client_factory=factory,
    )
    annotator.process(task)
    assert factory_kwargs["max_retries"] == 3


@pytest.mark.parametrize("max_retries", [-1, True, 1.5])
def test_annotation_rejects_invalid_retry_budget(max_retries: object) -> None:
    with pytest.raises(ValueError, match="max_retries"):
        SubtaskAnnotationOperator(
            model="test-model",
            base_url="http://localhost:8000/v1",
            stream="camera",
            max_retries=max_retries,  # type: ignore[arg-type]
        )


class _Outcomes:
    def __init__(self, *outcomes: object) -> None:
        self.outcomes = iter(outcomes)
        self.calls = 0

    def call(self, messages: list[dict[str, object]], **kwargs: object) -> str:
        self.calls += 1
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return json.dumps(outcome)


def test_subtask_annotation_caps_images_per_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _task(tmp_path, frame_count=120)
    task.episodes[0].media["second_camera"] = task.episodes[0].media["camera"]
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    client = _Responses({"subaction": "move", "instruction": {"en": "move arm"}})
    sampled_indices: list[list[int]] = []

    def record_indices(
        capture: Any, indices: list[int], stream: str, *, resize: tuple[int, int] | None = None
    ) -> list[Any]:
        sampled_indices.append(indices)
        return _read_rgb_frames(capture, indices, stream, resize=resize)

    monkeypatch.setattr(
        "recipe.govern.stages.operators.subtask_annotation._read_rgb_frames", record_indices
    )
    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream=None,
        max_images_per_request=10,
        _client_factory=lambda **_kwargs: client,
    )

    derived = annotator.process(task)

    content = client.calls[0][1]["content"]
    images = [item for item in content if item["type"] == "image_url"]
    assert len(images) == 10
    assert len(sampled_indices) == 2
    assert all(len(indices) == 5 for indices in sampled_indices)
    assert all(indices == sorted(set(indices)) for indices in sampled_indices)
    assert all(indices[0] == 0 and indices[-1] == 118 for indices in sampled_indices)
    child = derived.derivations[0].result.children[0]
    assert child.metadata_patch["annotation"]["num_frames_per_view"] == [5, 5]


@pytest.mark.parametrize("cap", [0, -1, True, 2.5])
def test_annotation_rejects_invalid_image_budget(cap: object) -> None:
    with pytest.raises(ValueError, match="max_images_per_request"):
        SubtaskAnnotationOperator(
            model="test-model",
            base_url="http://localhost:8000/v1",
            stream="camera",
            max_images_per_request=cap,  # type: ignore[arg-type]
        )


def test_permanent_llm_error_marks_only_the_failing_episode(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    dataset_uri = (tmp_path / "dataset").as_uri()
    first = _task(left, dataset_uri=dataset_uri, index=0)
    second = _task(right, dataset_uri=dataset_uri, index=1)
    task = EpisodeTask.from_episodes([*first.episodes, *second.episodes])
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    client = _Outcomes(
        LLMPermanentError(
            "LLM request failed (non-retryable): HTTP 400 message=bad request",
            status_code=400,
        ),
        {"subaction": "move", "instruction": {"en": "move arm"}},
    )
    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        _client_factory=lambda **_kwargs: client,
    )

    derived = annotator.process(task)

    failing, passing = task.episodes
    assert failing.governance[-1].outcome is GovernanceOutcome.FAILED
    assert failing.governance[-1].message is not None
    assert "HTTP 400" in failing.governance[-1].message
    assert passing.governance[-1].outcome is GovernanceOutcome.PASSED
    assert [d.parent_episode_uid for d in derived.derivations] == [passing.episode_uid]


def test_auth_llm_error_stays_task_fatal(tmp_path: Path) -> None:
    task = _task(tmp_path)
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    client = _Outcomes(LLMPermanentError("HTTP 403", status_code=403))
    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        _client_factory=lambda **_kwargs: client,
    )

    with pytest.raises(LLMPermanentError):
        annotator.process(task)


class _SegmentEcho:
    """Thread-aware stub that answers from request content and records overlap."""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self._lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0

    def call(self, messages: list[dict[str, object]], **kwargs: object) -> str:
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            time.sleep(self.delay)
            content = messages[1]["content"]
            text = next(
                item["text"]
                for item in cast(list[dict[str, object]], content)
                if item["type"] == "text"
            )
            match = re.search(r"\*\*Current Segment:\*\* ([0-9.]+)s to", cast(str, text))
            assert match is not None
            return json.dumps(
                {"subaction": f"seg-{match.group(1)}", "instruction": {"en": "move arm"}}
            )
        finally:
            with self._lock:
                self.in_flight -= 1


def _square_wave(task: EpisodeTask, frame_count: int) -> list[int]:
    task.episodes[0].fields["action"] = [
        [float(i), 1.0 if (i // 8) % 2 == 0 else 0.0] for i in range(frame_count)
    ]
    VideoKeyframeDetectionOperator(stream="camera").process(task)
    keyframes = task.episodes[0].metadata["operator_results"]["video_keyframe_detection"]
    return keyframes["keyframe_indices"]


def test_segment_concurrency_overlaps_requests_and_preserves_order(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=32)
    indices = _square_wave(task, 32)
    assert len(indices) >= 2
    episode = task.episodes[0]
    client = _SegmentEcho()
    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        max_segment_concurrency=3,
        _client_factory=lambda **_kwargs: client,
    )

    derived = annotator.process(task)

    children = derived.derivations[0].result.children
    assert len(children) == len(indices) + 1
    assert client.peak >= 2
    fps = episode.metadata["operator_results"]["video_keyframe_detection"]["fps"]
    assert [child.metadata_patch["annotation"]["subaction"] for child in children] == [
        f"seg-{child.view_ref.sample_start / fps:.2f}" for child in children
    ]
    assert episode.governance[-1].outcome is GovernanceOutcome.PASSED


def test_auth_llm_error_stays_task_fatal_with_segment_concurrency(tmp_path: Path) -> None:
    task = _task(tmp_path, frame_count=32)
    indices = _square_wave(task, 32)
    assert len(indices) >= 2
    client = _Outcomes(*[LLMPermanentError("HTTP 403", status_code=403)] * 8)
    annotator = SubtaskAnnotationOperator(
        model="test-model",
        base_url="http://localhost:8000/v1",
        stream="camera",
        max_segment_concurrency=3,
        _client_factory=lambda **_kwargs: client,
    )

    with pytest.raises(LLMPermanentError):
        annotator.process(task)


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_annotation_rejects_invalid_segment_concurrency(value: object) -> None:
    with pytest.raises(ValueError, match="max_segment_concurrency"):
        SubtaskAnnotationOperator(
            model="test-model",
            base_url="http://localhost:8000/v1",
            stream="camera",
            max_segment_concurrency=value,  # type: ignore[arg-type]
        )
