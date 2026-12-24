from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.stage_fixtures.example_media import ExampleMediaOperator
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import (
    Episode,
    EpisodeActivity,
    EpisodeMedia,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.media import (
    DecodedVideoFrame,
    LocalMediaFileStore,
    MediaAccessor,
    VideoStreamInfo,
    VideoWindow,
)
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    OssArtifactStore,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class StubVideoDecoder:
    def __init__(self, *, frames: tuple[DecodedVideoFrame, ...]) -> None:
        self.frames = frames
        self.paths: list[Path] = []
        self.windows: list[VideoWindow] = []

    def probe(self, path: str | Path) -> VideoStreamInfo:
        del path
        return VideoStreamInfo(width=2, height=1)

    def iter_frames(
        self,
        path: str | Path,
        *,
        window: VideoWindow,
    ) -> Iterator[DecodedVideoFrame]:
        self.paths.append(Path(path))
        self.windows.append(window)
        return iter(self.frames)


def _episode(media: dict[str, ArtifactRef] | None = None) -> Episode:
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri="file:///datasets/example",
                episode_key="0",
                source_order=0,
            )
        )
    )
    for key, source_ref in (media or {}).items():
        episode.media[key] = EpisodeMedia(source_ref=source_ref)
    return episode


def _artifact_ref(store: PosixArtifactStore | OssArtifactStore, uri: str) -> ArtifactRef:
    location = store.parse_location(uri, role=StorageRole.ARTIFACT)
    observed = store.stat(location)
    return ArtifactRef(
        location=location,
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        sha256=observed.sha256,
        version=observed.version,
    )


def _operator(
    accessor: MediaAccessor,
    decoder: StubVideoDecoder,
    *,
    media_key: str | None = None,
) -> ExampleMediaOperator:
    operator = ExampleMediaOperator(
        media_key=media_key,
        media_accessor_factory=lambda: accessor,
        video_decoder_factory=lambda: decoder,
    )
    operator.setup_on_node()
    operator.setup()
    return operator


@pytest.mark.parametrize("media_key", ["", " left_wrist", "left_wrist ", 1])
def test_constructor_rejects_invalid_media_key(media_key: object) -> None:
    with pytest.raises((TypeError, ValueError), match="media_key"):
        ExampleMediaOperator(media_key=media_key)  # type: ignore[arg-type]


def test_operator_requires_runner_injected_media_accessor() -> None:
    with pytest.raises(RuntimeError, match="MediaAccessor factory"):
        ExampleMediaOperator().setup_on_node()


def test_operator_marks_episode_failed_when_no_media_is_declared(tmp_path: Path) -> None:
    source_store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="test-cache",
            node_id="test-node",
        ),
    )
    decoder = StubVideoDecoder(frames=())
    episode = _episode()

    _operator(accessor, decoder).process(EpisodeTask.from_episodes([episode]))

    assert episode.activity is EpisodeActivity.INACTIVE
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert episode.governance[-1].message == "episode does not declare any media"
    assert decoder.paths == []


def test_operator_lazily_materializes_local_video_and_decodes_only_first_frame(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    source_path = source_root / "video.mp4"
    source_path.write_bytes(b"compressed-video")
    source_store = PosixArtifactStore(source_root, scope=StorageScope.NODE_LOCAL)
    source_ref = _artifact_ref(source_store, source_path.as_uri())
    cache_root = tmp_path / "cache"
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            cache_root,
            store_id="test-cache",
            node_id="test-node",
        ),
    )
    frame = DecodedVideoFrame(ordinal=0, width=2, height=1, data=b"\x00\x01\x02\x03\x04\x05")
    decoder = StubVideoDecoder(frames=(frame,))
    episode = _episode({"left_wrist": source_ref})

    operator = _operator(accessor, decoder)
    operator.process(EpisodeTask.from_episodes([episode]))

    assert decoder.windows == [VideoWindow(start_seconds=0, duration_seconds=1.0, max_frames=1)]
    assert len(decoder.paths) == 1
    assert decoder.paths[0] != source_path
    assert decoder.paths[0].read_bytes() == source_path.read_bytes()
    assert episode.media["left_wrist"].materializations
    summary = episode.metadata["example_media"]
    assert summary["media_key"] == "left_wrist"
    assert summary["first_frame_width"] == 2
    assert summary["first_frame_height"] == 1
    assert summary["first_frame_rgb24_bytes"] == 6
    assert summary["materialization"]["tier"] == "local_file"
    assert summary["materialization"]["identity"]["size_bytes"] == len(b"compressed-video")
    assert json.loads(episode.governance[-1].message or "") == summary
    assert operator.fusion_barrier is True
    assert operator.properties.has_side_effects is True


def test_operator_downloads_oss_video_on_cache_miss_and_reuses_it(tmp_path: Path) -> None:
    remote_root = "oss://example-bucket/data/test-dataset"
    media_uri = f"{remote_root}/videos/chunk-000/camera/episode_000000.mp4"
    transport = FakeOssTransport()
    transport.put_bytes(
        bucket="example-bucket",
        key="data/test-dataset/videos/chunk-000/camera/episode_000000.mp4",
        payload=b"oss-compressed-video",
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    source_store = OssArtifactStore(remote_root, transport=transport, write_prefixes=())
    source_ref = _artifact_ref(source_store, media_uri)
    cache_root = tmp_path / "cache"
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            cache_root,
            store_id="oss-cache",
            node_id="test-node",
        ),
    )
    frame = DecodedVideoFrame(ordinal=0, width=1, height=1, data=b"\x10\x20\x30")
    decoder = StubVideoDecoder(frames=(frame,))

    first = _episode({"camera": source_ref})
    _operator(accessor, decoder).process(EpisodeTask.from_episodes([first]))
    materialized_path = decoder.paths[-1]
    assert materialized_path.read_bytes() == b"oss-compressed-video"
    assert first.media["camera"].materializations

    transport.objects.clear()
    second = _episode({"camera": source_ref})
    _operator(accessor, decoder).process(EpisodeTask.from_episodes([second]))

    assert decoder.paths[-1] == materialized_path
    assert second.governance[-1].outcome is GovernanceOutcome.PASSED


def test_operator_uses_explicit_native_key_without_semantic_normalization(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    left = source_root / "left.mp4"
    left.write_bytes(b"left")
    left_rgb = source_root / "left-rgb.mp4"
    left_rgb.write_bytes(b"left-rgb")
    source_store = PosixArtifactStore(source_root, scope=StorageScope.NODE_LOCAL)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="test-cache",
            node_id="test-node",
        ),
    )
    decoder = StubVideoDecoder(
        frames=(DecodedVideoFrame(ordinal=0, width=1, height=1, data=b"\x00\x00\x00"),)
    )
    episode = _episode(
        {
            "left_wrist": _artifact_ref(source_store, left.as_uri()),
            "left_wrist_rgb": _artifact_ref(source_store, left_rgb.as_uri()),
        }
    )

    _operator(accessor, decoder, media_key="left_wrist_rgb").process(
        EpisodeTask.from_episodes([episode])
    )

    assert episode.metadata["example_media"]["media_key"] == "left_wrist_rgb"
    assert decoder.paths[0].read_bytes() == b"left-rgb"


def test_operator_marks_episode_failed_when_decoder_returns_no_frame(tmp_path: Path) -> None:
    source_path = tmp_path / "video.mp4"
    source_path.write_bytes(b"video")
    source_store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="test-cache",
            node_id="test-node",
        ),
    )
    episode = _episode({"camera": _artifact_ref(source_store, source_path.as_uri())})

    _operator(accessor, StubVideoDecoder(frames=())).process(EpisodeTask.from_episodes([episode]))

    assert episode.activity is EpisodeActivity.INACTIVE
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "did not yield a first frame" in (episode.governance[-1].message or "")
