from pathlib import Path
from typing import cast

import pytest
from tests.unit.govern.stages.operators.test_video_operators import (
    _FakeMediaAccessor,
    _semantic_metadata,
    _video_task,
    _write_video,
)

from recipe.common.core import EpisodeMedia
from recipe.common.media import MediaAccessor
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.stages.operators.episode_format_validation import EpisodeFormatValidationOperator


@pytest.mark.parametrize(
    ("stream", "uri", "declared_depth", "excluded"),
    [
        ("camera.depth", "oss://fixture/videos/aux.mp4", False, True),
        ("camera.semantic", "oss://fixture/videos/aux.mp4", False, True),
        ("camera.semantics", "oss://fixture/videos/aux.mp4", False, True),
        ("camera.leftDepth", "oss://fixture/videos/aux.mkv", False, True),
        ("camera.plain", "oss://fixture/videos/DePtH/episode.mp4", False, True),
        ("camera.plain", "oss://fixture/videos/episode%20semantic.mp4", False, True),
        ("camera.plain", "oss://fixture/videos/wristDepth/episode.mp4", False, True),
        ("camera.plain", "oss://fixture/videos/aux.mkv", True, True),
        ("camera.depthwise", "oss://fixture/videos/rgb.mkv", False, False),
    ],
)
def test_episode_format_validation_selects_only_rgb_media(
    tmp_path: Path, stream: str, uri: str, declared_depth: bool, excluded: bool
) -> None:
    dataset = tmp_path / "semantic"
    dataset.mkdir()
    rgb = dataset / "depthwise.avi"
    _write_video(rgb, [64, 96, 128, 160, 192, 224])
    task = _video_task(rgb)
    episode = task.episodes[0]
    episode.fields.update(
        {
            "timestamp": [i / 5 for i in range(6)],
            "frame_index": list(range(6)),
            "episode_index": [0] * 6,
            "index": list(range(6)),
            "task_index": [0] * 6,
            "action": [[0.0]] * 6,
            "observation.state": [[0.0]] * 6,
        }
    )
    episode.metadata.update(fps=5, frame_count=6)
    if declared_depth:
        episode.metadata.update(
            _semantic_metadata({"other_video_view": [{"key_name": stream, "type": "depth"}]})
        )
    episode.media[stream] = EpisodeMedia(
        source_ref=ArtifactRef(
            location=StorageLocation(
                uri=uri,
                backend=StorageBackend.OBJECT,
                scope=StorageScope.SERVICE_SHARED,
                role=StorageRole.ARTIFACT,
            ),
            kind="media",
            size_bytes=1,
            version="auxiliary-fixture",
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
    )
    accessor = _FakeMediaAccessor(rgb)

    EpisodeFormatValidationOperator(
        is_ego=False, media_accessor_factory=lambda: cast(MediaAccessor, accessor)
    ).process(task)

    report = episode.metadata["operator_results"]["episode_format_validation"]
    assert report["passed"] is True
    assert report["issues"] == []
    if excluded:
        assert report["video_frame_counts"] == {"camera": 6}
        assert accessor.calls == [(episode.episode_uid, "camera", True)]
    else:
        assert report["video_frame_counts"] == {"camera": 6, "camera.depthwise": 6}
        assert accessor.calls == [
            (episode.episode_uid, "camera", True),
            (episode.episode_uid, "camera.depthwise", True),
        ]
