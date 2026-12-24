from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, cast

import pytest

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.media import MediaAccessor
from recipe.executor.ray_data import is_actor_stage
from recipe.govern.stages.operators import (
    DerivationTask,
    EpisodeTaggingOperator,
    episode_tagging,
)
from recipe.govern.stages.operators._video import SampledVideoFrames, sample_uniform_rgb_frames

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
TEST_BASE_URL = "https://llm.example/v1"


def _episode(*, description: str = "翻转牛排") -> Episode:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key="0",
        source_order=0,
    )
    return Episode(
        EpisodeRef.from_source(source, frame_count=6),
        media={"camera": "file:///dataset/video.mp4"},  # type: ignore[dict-item]
        metadata={"task_description": description},
    )


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
        self.calls.append({"messages": messages, **parameters})
        return self.response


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


def _operator(
    client: FakeClient,
    *,
    stream: str | None = "camera",
    media_accessor: FakeAccessor | None = None,
) -> EpisodeTaggingOperator:
    def factory(**_: object) -> FakeClient:
        return client

    operator = EpisodeTaggingOperator(
        stream=stream,
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        media_accessor_factory=(
            (lambda: cast(MediaAccessor, media_accessor)) if media_accessor is not None else None
        ),
        _client_factory=factory,
    )
    operator.setup()
    return operator


def test_uniform_sampler_selects_exactly_four_frames_including_edges(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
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
    episode = _episode()
    episode.media["camera"] = path.resolve().as_uri()  # type: ignore[assignment]

    sampled = sample_uniform_rgb_frames(episode, "camera", count=4)

    assert sampled.total_frames == 6
    assert sampled.frame_indices == (0, 1, 3, 5)
    assert sampled.fps == pytest.approx(5.0)
    assert len(sampled.frames) == 4


def test_episode_tagger_calls_vlm_with_description_and_four_base64_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.full((8, 8, 3), value, dtype=np.uint8) for value in (0, 50, 100, 150))
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(8, (0, 2, 4, 7), frames),
    )
    expected = {
        "action_tag": ["翻转（Flip）"],
        "env_tag": ["家居服务-厨房-烹饪与厨房-炒菜"],
        "object_tag": {
            "physical": ["物理特性-刚体-不规则刚体"],
            "functional": ["功能类别-工具-厨具(刀/铲/勺)"],
            "difficulty": [],
        },
    }
    client = FakeClient(__import__("json").dumps(expected, ensure_ascii=False))
    episode = _episode()

    _operator(client).process(EpisodeTask.from_episodes([episode]))

    assert episode.metadata["operator_results"]["episode_tagging"] == expected
    call = client.calls[0]
    assert call["model"] == "qwen3.8-max"
    messages = call["messages"]
    assert "具身数据标注师" in messages[0]["content"]
    content = messages[1]["content"]
    assert content[0]["type"] == "text"
    assert "翻转牛排" in content[0]["text"]
    images = content[1:]
    assert len(images) == 4
    assert all(item["image_url"]["url"].startswith("data:image/jpeg;base64,") for item in images)


def test_episode_tagger_logs_warning_with_raw_response_when_action_tag_empty(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(4, (0, 1, 2, 3), frames),
    )
    response = {
        "action_tag": [],
        "env_tag": ["家居服务-厨房-烹饪与厨房-炒菜"],
        "object_tag": {
            "physical": ["物理特性-刚体-不规则刚体"],
            "functional": [],
            "difficulty": [],
        },
    }
    raw = __import__("json").dumps(response, ensure_ascii=False)
    episode = _episode()

    with caplog.at_level(logging.WARNING, logger="recipe.govern.stages.operators.episode_tagging"):
        _operator(FakeClient(raw)).process(EpisodeTask.from_episodes([episode]))

    assert episode.is_active
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert episode.episode_uid in message
    assert "empty action_tag" in message
    assert raw in message


def test_episode_tagger_does_not_log_warning_when_action_tag_present(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(4, (0, 1, 2, 3), frames),
    )
    response = {
        "action_tag": ["翻转（Flip）"],
        "env_tag": [],
        "object_tag": {"physical": [], "functional": [], "difficulty": []},
    }
    episode = _episode()

    with caplog.at_level(logging.WARNING, logger="recipe.govern.stages.operators.episode_tagging"):
        _operator(FakeClient(__import__("json").dumps(response, ensure_ascii=False))).process(
            EpisodeTask.from_episodes([episode])
        )

    assert episode.is_active
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_episode_tagger_marks_only_episode_failed_for_invalid_tag_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(4, (0, 1, 2, 3), frames),
    )
    episode = _episode()

    _operator(FakeClient('{"action_tag": []}')).process(EpisodeTask.from_episodes([episode]))

    assert not episode.is_active
    assert episode.governance[-1].stage_name == "episode_tagging"
    assert "object_tag" in (episode.governance[-1].message or "")


def test_episode_tagger_uses_ray_actor_lifetime() -> None:
    assert is_actor_stage(
        EpisodeTaggingOperator(stream="camera", model="qwen3.8-max", base_url=TEST_BASE_URL)
    )


def test_episode_tagger_uses_semantic_main_camera_when_stream_is_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    sampled_streams: list[str] = []

    def sample(_episode: Episode, stream: str, **_kwargs: object) -> SampledVideoFrames:
        sampled_streams.append(stream)
        return SampledVideoFrames(4, (0, 1, 2, 3), frames)

    monkeypatch.setattr(episode_tagging, "sample_uniform_rgb_frames", sample)
    episode = _episode()
    episode.media = {
        "fallback_camera": "file:///dataset/fallback.mp4",  # type: ignore[dict-item]
        "main_camera": "file:///dataset/main.mp4",  # type: ignore[dict-item]
    }
    episode.metadata.update(
        {
            "dataset_operator_results": {
                "dataset_semantic_parsing": {
                    "main_video_view": [
                        {"key_name": "raw_main_camera", "type": "image", "distort": "common"}
                    ]
                }
            },
            "source_to_episode_fields": {"raw_main_camera": "main_camera"},
        }
    )
    response = {
        "action_tag": [],
        "env_tag": [],
        "object_tag": {"physical": [], "functional": [], "difficulty": []},
    }

    _operator(
        FakeClient(__import__("json").dumps(response)),
        stream=None,
    ).process(EpisodeTask.from_episodes([episode]))

    assert sampled_streams == ["main_camera"]


def test_episode_tagger_rejects_missing_description_without_calling_vlm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not sample")),
    )
    episode = _episode(description="")
    client = FakeClient("{}")

    _operator(client).process(EpisodeTask.from_episodes([episode]))

    assert not episode.is_active
    assert not client.calls


def test_episode_tagger_configuration_validation() -> None:
    with pytest.raises(TypeError):
        EpisodeTaggingOperator(stream="camera", model="qwen3.8-max")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="stream"):
        EpisodeTaggingOperator(stream="", model="qwen3.8-max", base_url=TEST_BASE_URL)
    with pytest.raises(ValueError, match="temperature"):
        EpisodeTaggingOperator(
            stream="camera",
            model="qwen3.8-max",
            base_url=TEST_BASE_URL,
            temperature=math.inf,
        )
    with pytest.raises(TypeError, match="media_accessor_factory"):
        EpisodeTaggingOperator(
            stream="camera",
            model="qwen3.8-max",
            base_url=TEST_BASE_URL,
            media_accessor_factory="not-callable",  # type: ignore[arg-type]
        )


def test_episode_tagger_materializes_nonlocal_media_via_media_accessor(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path)
    episode = _episode()
    episode.media["camera"] = "oss://dataset-bucket/sample/video.mp4"  # type: ignore[assignment]
    accessor = FakeAccessor(path)
    response = {
        "action_tag": ["翻转（Flip）"],
        "env_tag": [],
        "object_tag": {"physical": [], "functional": [], "difficulty": []},
    }
    client = FakeClient(__import__("json").dumps(response, ensure_ascii=False))

    _operator(client, media_accessor=accessor).process(EpisodeTask.from_episodes([episode]))

    assert accessor.calls == [(episode.episode_uid, "camera")]
    assert episode.is_active
    assert episode.metadata["operator_results"]["episode_tagging"] == response
    assert len(client.calls) == 1


def test_episode_tagger_emits_episode_annotation_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tuple(np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(4))
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(8, (0, 2, 4, 7), frames, 4.0),
    )
    response = {
        "action_tag": ["翻转（Flip）"],
        "env_tag": ["厨房"],
        "object_tag": {
            "physical": ["刚体"],
            "functional": ["厨具"],
            "difficulty": [],
        },
    }
    episode = _episode()

    task = _operator(FakeClient(__import__("json").dumps(response, ensure_ascii=False))).process(
        EpisodeTask.from_episodes([episode])
    )

    assert isinstance(task, DerivationTask)
    assert len(task.derivations) == 1
    derivation = task.derivations[0]
    assert derivation.producer.name == "episode_tagging"
    (child,) = derivation.result.children
    assert child.child_key == "tagging"
    assert child.view_ref is None
    annotation = child.metadata_patch["annotation"]
    assert annotation["track"] == {"kind": "episode", "name": "tagging"}
    assert annotation["tags"] == {
        "action": response["action_tag"],
        "environment": response["env_tag"],
        "object": response["object_tag"],
    }
    assert annotation["fps"] == 4.0
    assert annotation["num_frames"] == 8
    assert annotation["streams"] == ["camera"]
