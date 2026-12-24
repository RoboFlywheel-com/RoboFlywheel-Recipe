from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from recipe.common.core import (
    Episode,
    EpisodeMedia,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.core.errors import DataInvariantError, EpisodeDataError
from recipe.common.media import LocalMediaFileStore, MediaAccessor
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    RetryableStorageError,
    StoragePermissionError,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.executor.ray_data import is_actor_stage
from recipe.govern.stages.operators import DerivationTask, video_caption
from recipe.govern.stages.operators._video import SampledVideoFrames, sample_uniform_rgb_frames
from recipe.govern.stages.operators.video_caption import VideoCaptionOperator

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
TEST_BASE_URL = "https://llm.example/v1"


class FakeLease:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> FakeLease:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class FakeAccessor:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[str, str]] = []

    def acquire(self, episode: Episode, stream: str) -> FakeLease:
        self.calls.append((episode.episode_uid, stream))
        return FakeLease(self.path)


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
        self.calls.append({"messages": messages, **parameters})
        return self.response


class SequenceClient(FakeClient):
    def __init__(self, responses: Sequence[str]) -> None:
        super().__init__("")
        self.responses = list(responses)

    def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
        self.calls.append({"messages": messages, **parameters})
        return self.responses.pop(0)


def _episode(*, description: str = "拿起杯子", episode_key: str = "0") -> Episode:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key=episode_key,
        source_order=0,
    )
    return Episode(
        EpisodeRef.from_source(source, frame_count=10),
        media={
            "head": "file:///dataset/head.mp4",  # type: ignore[dict-item]
            "wrist": "file:///dataset/wrist.mp4",  # type: ignore[dict-item]
        },
        metadata={"task_description": description},
    )


def _operator(
    client: FakeClient,
    *,
    streams: Sequence[str] | None = ("head", "wrist"),
    media_accessor: FakeAccessor | MediaAccessor | None = None,
    max_sampled_frames: int | None = None,
) -> VideoCaptionOperator:
    def factory(**_parameters: object) -> FakeClient:
        return client

    operator = VideoCaptionOperator(
        streams=streams,
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        base_url=TEST_BASE_URL,
        sample_fps=2.0,
        max_sampled_frames=max_sampled_frames,
        media_accessor_factory=(
            (lambda: cast(MediaAccessor, media_accessor)) if media_accessor is not None else None
        ),
        _client_factory=factory,
    )
    operator.setup()
    return operator


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (16, 12),
    )
    assert writer.isOpened()
    try:
        for value in range(6):
            writer.write(np.full((12, 16, 3), value * 30, dtype=np.uint8))
    finally:
        writer.release()


def test_uniform_sampler_uses_media_accessor_for_nonlocal_media(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path)

    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="s3://dataset",
        episode_key="0",
        source_order=0,
    )
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=6),
        media={"camera": "s3://dataset/video.mp4"},  # type: ignore[dict-item]
    )
    accessor = FakeAccessor(path)

    sampled = sample_uniform_rgb_frames(
        episode,
        "camera",
        count=4,
        media_accessor=cast(MediaAccessor, accessor),
    )

    assert accessor.calls == [(episode.episode_uid, "camera")]
    assert sampled.total_frames == 6
    assert sampled.frame_indices == (0, 1, 3, 5)
    assert sampled.fps == pytest.approx(5.0)
    assert len(sampled.frames) == 4


@pytest.fixture
def local_media(tmp_path: Path) -> tuple[PosixArtifactStore, MediaAccessor]:
    source_store = PosixArtifactStore(
        tmp_path / "source", scope=StorageScope.NODE_LOCAL, create=True
    )
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(tmp_path / "cache", store_id="worker-media", node_id="node-a"),
    )
    return source_store, accessor


def _stored_episode(path: Path, source_store: PosixArtifactStore) -> Episode:
    location = source_store.resolve(path.name, role=StorageRole.ARTIFACT)
    observed = source_store.stat(location)
    episode = _episode(episode_key=path.stem)
    episode.media = {
        "head": EpisodeMedia(
            source_ref=ArtifactRef(
                location=location,
                kind="media",
                size_bytes=observed.size_bytes,
                state=ArtifactState.PRESENT_UNVERIFIED,
                version=observed.version,
            )
        )
    }
    return episode


def test_video_caption_missing_source_isolated_before_healthy_sibling(
    tmp_path: Path, local_media: tuple[PosixArtifactStore, MediaAccessor]
) -> None:
    source_store, accessor = local_media
    missing = tmp_path / "source" / "missing.avi"
    _write_video(missing)
    bad = _stored_episode(missing, source_store)
    missing.unlink()
    healthy_path = tmp_path / "source" / "healthy.avi"
    _write_video(healthy_path)
    healthy = _stored_episode(healthy_path, source_store)
    client = FakeClient('{"caption":{"zh":"中文","en":"English"}}')

    _operator(client, streams=["head"], media_accessor=accessor).process(
        EpisodeTask.from_episodes([bad, healthy])
    )

    assert not bad.is_active
    assert bad.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_caption" not in bad.metadata.get("operator_results", {})
    message = bad.governance[-1].message or ""
    assert bad.episode_uid in message
    assert "head" in message
    assert str(tmp_path) not in message
    assert healthy.is_active
    assert healthy.governance[-1].outcome is GovernanceOutcome.PASSED
    assert healthy.metadata["operator_results"]["video_caption"]["segments"][0]["caption"] == {
        "zh": "中文",
        "en": "English",
    }
    assert len(client.calls) == 1


def test_video_caption_unreadable_materialized_source_hides_leased_path(
    tmp_path: Path, local_media: tuple[PosixArtifactStore, MediaAccessor]
) -> None:
    source_store, accessor = local_media
    path = tmp_path / "source" / "empty.avi"
    path.write_bytes(b"")
    episode = _stored_episode(path, source_store)
    client = FakeClient("unused")

    _operator(client, streams=["head"], media_accessor=accessor).process(
        EpisodeTask.from_episodes([episode])
    )

    assert not episode.is_active
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_caption" not in episode.metadata.get("operator_results", {})
    message = episode.governance[-1].message or ""
    materialization = episode.media["head"].materializations[0]
    assert str(tmp_path / "cache") not in message
    assert materialization.locator not in message
    assert episode.episode_uid in message
    assert "head" in message
    assert client.calls == []


@pytest.mark.parametrize("error_type", [StoragePermissionError, RetryableStorageError])
def test_video_caption_other_storage_errors_propagate_unchanged(
    tmp_path: Path,
    local_media: tuple[PosixArtifactStore, MediaAccessor],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    source_store, accessor = local_media
    path = tmp_path / "source" / "healthy.avi"
    _write_video(path)
    episode = _stored_episode(path, source_store)
    error = error_type("storage unavailable")

    def fail_stat(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(source_store, "stat", fail_stat)
    client = FakeClient("unused")
    with pytest.raises(error_type) as caught:
        _operator(client, streams=["head"], media_accessor=accessor).process(
            EpisodeTask.from_episodes([episode])
        )

    assert caught.value is error
    assert episode.is_active
    assert episode.governance == []
    assert "video_caption" not in episode.metadata.get("operator_results", {})
    assert client.calls == []


def test_video_caption_configuration_and_actor_lifetime() -> None:
    operator = VideoCaptionOperator(
        streams=["head", "wrist"],
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        base_url="http://localhost:8000/v1",
        sample_fps=2.0,
    )

    assert operator.streams == ("head", "wrist")
    assert operator.max_sampled_frames is None
    assert is_actor_stage(operator)


@pytest.mark.parametrize(
    "stream_count,limit,expected_counts",
    [(1, 16, [16]), (4, 16, [4, 4, 4, 4]), (4, 17, [5, 4, 4, 4]), (2, None, [151, 151])],
)
def test_video_caption_sends_at_most_configured_frames_for_long_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stream_count: int,
    limit: int | None,
    expected_counts: list[int],
) -> None:
    path = tmp_path / "long.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (16, 12))
    assert writer.isOpened()
    try:
        for index in range(301):
            writer.write(np.full((12, 16, 3), index % 256, dtype=np.uint8))
    finally:
        writer.release()
    episode = _episode()
    streams = [f"camera{index}" for index in range(stream_count)]
    episode.media = {name: path.as_uri() for name in streams}  # type: ignore[misc]
    sampler = video_caption.sample_caption_rgb_frames
    samples: list[SampledVideoFrames] = []

    def track_samples(*args: Any, **kwargs: Any) -> SampledVideoFrames:
        sampled = sampler(*args, **kwargs)
        samples.append(sampled)
        return sampled

    monkeypatch.setattr(video_caption, "sample_caption_rgb_frames", track_samples)
    client = FakeClient('{"caption":{"zh":"中文","en":"English"}}')
    _operator(client, streams=streams, max_sampled_frames=limit).process_episode(episode)
    content = client.calls[0]["messages"][0]["content"]
    assert len([item for item in content if item["type"] == "image_url"]) == sum(expected_counts)
    assert [len(sample.frames) for sample in samples] == expected_counts
    assert all(
        sample.frame_indices[0] == 0 and sample.frame_indices[-1] == 300 for sample in samples
    )
    assert client.calls[0]["max_completion_tokens"] == 512


def test_video_caption_rejects_budget_below_stream_count_before_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("must fail before decoding or creating a model client")

    monkeypatch.setattr(video_caption, "sample_caption_rgb_frames", forbidden)
    operator = VideoCaptionOperator(
        streams=["head", "wrist", "left", "right"],
        model="qwen",
        base_url=TEST_BASE_URL,
        max_sampled_frames=3,
        _client_factory=forbidden,
    )
    operator.setup()
    with pytest.raises(EpisodeDataError, match="max_sampled_frames.*stream"):
        operator.process_episode(_episode())


@pytest.mark.parametrize(
    ("parameters", "error_type", "message"),
    [
        ({"streams": []}, ValueError, "streams"),
        ({"streams": "head"}, ValueError, "streams"),
        ({"streams": ["head", "head"]}, ValueError, "streams"),
        ({"streams": [""]}, ValueError, "streams"),
        ({"model": ""}, ValueError, "model"),
        ({"base_url": "localhost:8000/v1"}, ValueError, "base_url"),
        ({"sample_fps": 0}, ValueError, "sample_fps"),
        ({"max_sampled_frames": 0}, ValueError, "max_sampled_frames"),
        ({"max_sampled_frames": -1}, ValueError, "max_sampled_frames"),
        ({"max_sampled_frames": True}, ValueError, "max_sampled_frames"),
        ({"max_sampled_frames": 1.5}, ValueError, "max_sampled_frames"),
        ({"frame_resize": [336]}, ValueError, "frame_resize"),
        ({"temperature": math.inf}, ValueError, "temperature"),
        ({"max_completion_tokens": 0}, ValueError, "max_completion_tokens"),
        ({"timeout": 0}, ValueError, "timeout"),
        ({"max_retries": -1}, ValueError, "max_retries"),
        ({"enable_thinking": 1}, TypeError, "enable_thinking"),
    ],
)
def test_video_caption_rejects_invalid_configuration(
    parameters: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    values: dict[str, object] = {
        "streams": ["head"],
        "model": "model",
        "base_url": TEST_BASE_URL,
        **parameters,
    }

    with pytest.raises(error_type, match=message):
        VideoCaptionOperator(**cast(Any, values))


def test_video_caption_sends_ordered_views_and_stores_whole_episode_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frames = tuple(np.full((8, 8, 3), value, dtype=np.uint8) for value in (0, 50, 100, 150))
    samples = {
        "head": SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0),
        "wrist": SampledVideoFrames(30, (0, 9, 19, 29), frames, 10.0),
    }
    sample_calls: list[tuple[str, int, object]] = []

    def sample(
        _episode: Episode,
        stream: str,
        *,
        sample_fps: float,
        media_accessor: object,
        max_sampled_frames: int | None = None,
    ) -> SampledVideoFrames:
        sample_calls.append((stream, sample_fps, media_accessor))
        return samples[stream]

    monkeypatch.setattr(video_caption, "sample_caption_rgb_frames", sample, raising=False)
    encoded_shapes: list[tuple[tuple[int, ...], int]] = []

    def encode(frame: Any, *, quality: int = 90) -> str:
        encoded_shapes.append((frame.shape, quality))
        return "data:image/jpeg;base64,ZmFrZQ=="

    monkeypatch.setattr(video_caption, "_jpeg_data_url", encode)
    response = '{"caption":{"zh":" 机器人拿起杯子。 ","en":" The robot picks up the cup. "}}'
    client = FakeClient(response)
    accessor = FakeAccessor(tmp_path / "unused.mp4")
    episode = _episode()

    _operator(client, media_accessor=accessor).process(EpisodeTask.from_episodes([episode]))

    assert [(stream, sample_fps) for stream, sample_fps, _ in sample_calls] == [
        ("head", 2.0),
        ("wrist", 2.0),
    ]
    assert all(passed_accessor is accessor for _, _, passed_accessor in sample_calls)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call | {"messages": None} == {
        "messages": None,
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "temperature": 0.3,
        "max_completion_tokens": 512,
        "enable_thinking": False,
    }
    messages = call["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert content[0]["text"].startswith("# Role\n")
    assert "Delta-from-First-Frame" in content[0]["text"]
    assert '"caption"' in content[0]["text"]
    assert "拿起杯子" not in content[0]["text"]
    images = [item for item in content if item["type"] == "image_url"]
    assert len(images) == 8
    assert all(item["image_url"]["url"].startswith("data:image/jpeg;base64,") for item in images)
    assert encoded_shapes == [((336, 336, 3), 85)] * 8
    assert episode.metadata["operator_results"]["video_caption"] == {
        "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
        "mode": "whole",
        "segment_duration": None,
        "extra_context": "拿起杯子",
        "streams": ["head", "wrist"],
        "total_segments": 1,
        "segments": [
            {
                "segment_index": 0,
                "start_time": 0.0,
                "end_time": 2.0,
                "start_frame": 0,
                "end_frame": 10,
                "caption": {
                    "zh": "机器人拿起杯子。",
                    "en": "The robot picks up the cup.",
                },
                "raw_output": response,
                "num_frames_per_view": [4, 4],
            }
        ],
    }
    assert episode.governance[-1].outcome is GovernanceOutcome.PASSED


def test_video_caption_default_stream_uses_resolved_semantic_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    sample_calls: list[str] = []

    def sample(
        _episode: Episode,
        stream: str,
        *,
        sample_fps: float,
        media_accessor: object,
        max_sampled_frames: int | None = None,
    ) -> SampledVideoFrames:
        sample_calls.append(stream)
        return SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0)

    monkeypatch.setattr(video_caption, "sample_caption_rgb_frames", sample, raising=False)
    episode = _episode()
    episode.metadata["dataset_operator_results"] = {
        "dataset_semantic_parsing": {
            "main_video_view": [{"key_name": "raw_main", "type": "image", "distort": "common"}]
        }
    }
    episode.metadata["source_to_episode_fields"] = {"raw_main": "wrist"}

    _operator(FakeClient('{"caption":{"zh":"中文","en":"English"}}'), streams=None).process(
        EpisodeTask.from_episodes([episode])
    )

    assert sample_calls == ["wrist"]


def test_video_caption_default_stream_falls_back_to_first_sorted_media_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    sample_calls: list[str] = []

    def sample(
        _episode: Episode,
        stream: str,
        *,
        sample_fps: float,
        media_accessor: object,
        max_sampled_frames: int | None = None,
    ) -> SampledVideoFrames:
        sample_calls.append(stream)
        return SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0)

    monkeypatch.setattr(video_caption, "sample_caption_rgb_frames", sample, raising=False)
    episode = _episode()
    episode.media = {
        "wrist": episode.media["wrist"],
        "head": episode.media["head"],
    }

    _operator(FakeClient('{"caption":{"zh":"中文","en":"English"}}'), streams=None).process(
        EpisodeTask.from_episodes([episode])
    )

    assert sample_calls == ["head"]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("not json", "valid JSON"),
        ('{"caption":{"zh":"中文"}}', "en"),
        ('{"caption":{"zh":"","en":"English"}}', "non-empty"),
        ('{"caption":{"zh":"中文","en":"English"},"extra":1}', "fields"),
    ],
)
def test_invalid_caption_response_marks_only_episode_failed(
    response: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        video_caption,
        "sample_caption_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0),
    )
    episode = _episode()
    client = FakeClient(response)
    _operator(client).process(EpisodeTask.from_episodes([episode]))

    assert not episode.is_active
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert message in (episode.governance[-1].message or "")
    assert "video_caption" not in episode.metadata.get("operator_results", {})
    assert len(client.calls) == 1


def _assert_episode_data_failure_without_model_call(
    episode: Episode,
    client: FakeClient,
) -> None:
    _operator(client, streams=None).process(EpisodeTask.from_episodes([episode]))
    assert not episode.is_active
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_caption" not in episode.metadata.get("operator_results", {})
    assert client.calls == []


def test_video_caption_no_media_marks_episode_failed_without_model_call() -> None:
    episode = _episode()
    episode.media.clear()
    _assert_episode_data_failure_without_model_call(episode, FakeClient("unused"))


def test_video_caption_missing_configured_stream_marks_episode_failed_without_model_call() -> None:
    episode = _episode()
    client = FakeClient("unused")
    _operator(client, streams=["missing"]).process(EpisodeTask.from_episodes([episode]))
    assert not episode.is_active
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_caption" not in episode.metadata.get("operator_results", {})
    assert client.calls == []


@pytest.mark.parametrize(
    "sample_error",
    [
        "episode media reports no frames",
        "episode media reports no usable frame rate",
    ],
    ids=["zero-frames", "invalid-fps"],
)
def test_video_caption_invalid_sample_marks_episode_failed_without_model_call(
    sample_error: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sample(*_args: object, **_kwargs: object) -> SampledVideoFrames:
        raise DataInvariantError(sample_error)

    monkeypatch.setattr(
        video_caption,
        "sample_caption_rgb_frames",
        sample,
    )
    episode = _episode()
    _assert_episode_data_failure_without_model_call(episode, FakeClient("unused"))
    assert sample_error in (episode.governance[-1].message or "")


def test_video_caption_second_stream_failure_discards_first_sample_without_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    sample_calls: list[str] = []

    def sample(
        _episode: Episode,
        stream: str,
        *,
        sample_fps: float,
        media_accessor: object,
        max_sampled_frames: int | None = None,
    ) -> SampledVideoFrames:
        sample_calls.append(stream)
        if stream == "wrist":
            raise DataInvariantError("decode failed")
        return SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0)

    monkeypatch.setattr(video_caption, "sample_caption_rgb_frames", sample, raising=False)
    episode = _episode()
    client = FakeClient("unused")
    _operator(client).process(EpisodeTask.from_episodes([episode]))

    assert sample_calls == ["head", "wrist"]
    assert not episode.is_active
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_caption" not in episode.metadata.get("operator_results", {})
    assert client.calls == []


def test_video_caption_processes_healthy_sibling_after_bad_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        video_caption,
        "sample_caption_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0),
    )
    bad = _episode(episode_key="bad")
    healthy = _episode(episode_key="healthy")
    client = SequenceClient(
        [
            "not json",
            '{"caption":{"zh":"中文","en":"English"}}',
        ]
    )

    _operator(client).process(EpisodeTask.from_episodes([bad, healthy]))

    assert not bad.is_active
    assert bad.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "video_caption" not in bad.metadata.get("operator_results", {})
    assert healthy.is_active
    assert healthy.governance[-1].outcome is GovernanceOutcome.PASSED
    assert healthy.metadata["operator_results"]["video_caption"]["segments"][0]["caption"] == {
        "zh": "中文",
        "en": "English",
    }


def test_video_caption_http_failure_bubbles_without_failing_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        video_caption,
        "sample_caption_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(10, (0, 3, 6, 9), frames, 5.0),
    )

    error = RuntimeError("HTTP 401")

    class HttpFailureClient:
        def call(self, *_args: object, **_kwargs: object) -> str:
            raise error

    episode = _episode()
    with pytest.raises(RuntimeError, match="HTTP 401") as caught:
        _operator(cast(FakeClient, HttpFailureClient())).process(
            EpisodeTask.from_episodes([episode])
        )

    assert caught.value is error
    assert episode.is_active
    assert episode.governance == []


def test_video_caption_emits_whole_episode_annotation_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3))
    monkeypatch.setattr(
        video_caption,
        "sample_caption_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(10, (0, 4, 9), frames, 5.0),
    )
    episode = _episode()

    task = _operator(
        FakeClient('{"caption":{"zh":"中文","en":"English"}}'), streams=["head"]
    ).process(EpisodeTask.from_episodes([episode]))

    assert isinstance(task, DerivationTask)
    assert len(task.derivations) == 1
    derivation = task.derivations[0]
    assert derivation.parent_episode_uid == episode.episode_uid
    assert derivation.producer.name == "video_caption"
    assert len(derivation.producer.parameters_sha256) == 64
    (child,) = derivation.result.children
    assert child.child_key == "caption"
    assert child.view_ref is None
    annotation = child.metadata_patch["annotation"]
    assert annotation["track"] == {"kind": "episode", "name": "caption"}
    assert annotation["label"] == {"zh": "中文", "en": "English"}
    assert annotation["fps"] == 5.0
    assert annotation["num_frames"] == 10
    assert annotation["source_range"] == {"start": 0, "end": 9}
    assert annotation["streams"] == ["head"]
    assert annotation["raw_output"] == '{"caption":{"zh":"中文","en":"English"}}'
