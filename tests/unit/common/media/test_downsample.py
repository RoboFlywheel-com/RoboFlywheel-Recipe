from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from wave import open as wave_open

import av
import numpy as np
import pytest

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, SourceRef
from recipe.common.core.errors import ConfigurationError
from recipe.common.media import LocalMediaFileStore, MediaAccessor
from recipe.common.media.downsample import DownsampledMediaFileStore, VideoDownsampleConfig
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)


def _video(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream("mpeg4", rate=5)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        for value in (80, 120):
            frame = av.VideoFrame.from_ndarray(
                np.full((height, width, 3), value, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)


def _episode(path: Path) -> tuple[Episode, StoreSet]:
    source = PosixArtifactStore(path.parent, scope=StorageScope.NODE_LOCAL)
    location = source.resolve(path.name, role=StorageRole.ARTIFACT)
    observed = source.stat(location)
    ref = ArtifactRef(
        location=location,
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        version=observed.version,
    )
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri=path.parent.as_uri(),
                episode_key="0",
                source_order=0,
            )
        )
    )
    episode.media["camera"] = EpisodeMedia(source_ref=ref)
    return episode, StoreSet({"source": source})


def test_legacy_downsample_cache_adds_geometry_without_reencoding(tmp_path: Path) -> None:
    source_path = tmp_path / "source" / "video.mp4"
    _video(source_path, 240, 80)
    episode, stores = _episode(source_path)
    accessor = MediaAccessor(
        sources=stores,
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a"),
        video_downsample=VideoDownsampleConfig(
            enabled=True, threshold=60, target_resolution=(96, 96)
        ),
    )
    first = accessor.acquire(episode, "camera")
    metadata = first.path.with_suffix(".mp4.json")
    raw = json.loads(metadata.read_text())
    del raw["video_content_box"]
    metadata.write_text(json.dumps(raw))
    before = first.path.stat()

    second = accessor.acquire(episode, "camera")

    assert second.video_content_box == (0, 32, 96, 64)
    assert second.materialization == first.materialization
    assert second.path.stat() == before
    assert json.loads(metadata.read_text())["video_content_box"] == [0, 32, 96, 64]


def test_downsample_defaults_use_480p_canvas() -> None:
    assert VideoDownsampleConfig().target_resolution == (640, 480)
    assert VideoDownsampleConfig.from_dict(None).target_resolution == (640, 480)
    assert VideoDownsampleConfig.from_dict({}).to_dict()["target_resolution"] == [640, 480]


@pytest.mark.parametrize(
    ("resolution", "content_resolution"),
    [
        ((2560, 1440), (640, 360)),
        ((1920, 1440), (640, 480)),
        ((1440, 1920), (360, 480)),
        ((1440, 1440), (480, 480)),
    ],
)
def test_default_480p_downsample_preserves_aspect_ratio_and_source(
    tmp_path: Path, resolution: tuple[int, int], content_resolution: tuple[int, int]
) -> None:
    source_path = tmp_path / "source" / "video.mp4"
    _video(source_path, *resolution)
    original = source_path.read_bytes()
    episode, stores = _episode(source_path)
    accessor = MediaAccessor(
        sources=stores,
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a"),
        video_downsample=VideoDownsampleConfig.from_dict({"enabled": True}),
    )

    with av.open(str(accessor.acquire(episode, "camera").path)) as reader:
        stream = reader.streams.video[0]
        assert (stream.width, stream.height) == (640, 480)
        frames = list(reader.decode(stream))
        assert len(frames) == 2
        pixels = frames[0].to_ndarray(format="rgb24")
    rows, columns = np.nonzero(np.min(pixels, axis=2) > 40)
    assert int(columns.max() - columns.min() + 1) == pytest.approx(content_resolution[0], abs=2)
    assert int(rows.max() - rows.min() + 1) == pytest.approx(content_resolution[1], abs=2)
    assert abs(int(columns.min()) - (639 - int(columns.max()))) <= 2
    assert abs(int(rows.min()) - (479 - int(rows.max()))) <= 2
    assert source_path.read_bytes() == original


def test_downsample_after_acquisition_reuses_derived_video_and_preserves_source(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source" / "video.mp4"
    _video(source_path, 24, 12)
    episode, stores = _episode(source_path)
    config = VideoDownsampleConfig.from_dict(
        {
            "enabled": True,
            "threshold": 10,
            "target_resolution": [12, 12],
            "path": "downsampled",
        }
    )
    accessor = MediaAccessor(
        sources=stores,
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a"),
        video_downsample=config,
    )

    first = accessor.acquire(episode, "camera")
    assert first.path != source_path
    assert first.path.is_relative_to(tmp_path / "cache" / "downsampled")
    with av.open(str(first.path)) as reader:
        stream = reader.streams.video[0]
        assert (stream.width, stream.height) == (12, 12)
        frames = list(reader.decode(stream))
        assert len(frames) == 2
        pixels = frames[0].to_ndarray(format="rgb24")
        assert np.max(pixels[0]) < 20
        assert np.min(pixels[5, 5]) > 60
    assert episode.media["camera"].source_ref.location.uri == source_path.as_uri()
    assert episode.media["camera"].materializations[-1] == first.materialization
    assert accessor.acquire(episode, "camera").path == first.path
    source_lease = accessor.acquire(episode, "camera", source_only=True)
    with av.open(str(source_lease.path)) as reader:
        assert (reader.streams.video[0].width, reader.streams.video[0].height) == (24, 12)


def test_downsample_threshold_is_strict_and_disabled_keeps_original(tmp_path: Path) -> None:
    source_path = tmp_path / "source" / "video.mp4"
    _video(source_path, 20, 10)
    episode, stores = _episode(source_path)
    files = LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a")
    enabled = MediaAccessor(
        sources=stores,
        files=files,
        video_downsample=VideoDownsampleConfig.from_dict(
            {"enabled": True, "threshold": 10, "target_resolution": [12, 12]}
        ),
    )
    assert enabled.acquire(episode, "camera").path.suffix == ".mp4"
    assert not (tmp_path / "cache" / "downsampled").exists()
    disabled = MediaAccessor(sources=stores, files=files)
    assert disabled.acquire(episode, "camera").path == enabled.acquire(episode, "camera").path


@pytest.mark.parametrize("timestamps", [(0, 200, 600), (0, 1, 3)])
def test_downsample_preserves_frame_timestamps_for_quality_metrics(
    tmp_path: Path, timestamps: tuple[int, ...]
) -> None:
    source_path = tmp_path / "source" / "video.mkv"
    source_path.parent.mkdir(parents=True)
    with av.open(str(source_path), "w") as writer:
        stream = writer.add_stream("ffv1", rate=5)
        stream.width, stream.height = 24, 12
        stream.pix_fmt = "gray"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for index, pts in enumerate(timestamps):
            frame = av.VideoFrame.from_ndarray(
                np.full((12, 24), index * 20, dtype=np.uint8), format="gray"
            )
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    with av.open(str(source_path)) as reader:
        source_seconds = [float(frame.pts * frame.time_base) for frame in reader.decode(video=0)]
    assert source_seconds == pytest.approx([pts / 1000 for pts in timestamps])
    episode, stores = _episode(source_path)
    accessor = MediaAccessor(
        sources=stores,
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a"),
        video_downsample=VideoDownsampleConfig.from_dict(
            {"enabled": True, "threshold": 10, "target_resolution": [12, 12]}
        ),
    )

    with av.open(str(accessor.acquire(episode, "camera").path)) as reader:
        stream = reader.streams.video[0]
        seconds = [float(frame.pts * frame.time_base) for frame in reader.decode(stream)]
    assert seconds == pytest.approx([pts / 1000 for pts in timestamps])


def test_downsample_repairs_backwards_pts_without_dropping_or_reordering_frames(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source" / "backwards.mp4"
    source_path.parent.mkdir(parents=True)
    timestamps = [1, 0, 2, 5, 4, 6, 3, 7, 8, 9, 10, 11]
    with av.open(str(source_path), "w") as writer:
        stream = writer.add_stream("libx264", rate=5)
        stream.width, stream.height = 24, 12
        stream.pix_fmt = "yuv420p"
        stream.options = {"bf": "0", "threads": "1", "crf": "0"}
        packets = []
        for index in range(len(timestamps)):
            frame = av.VideoFrame.from_ndarray(
                np.full((12, 24, 3), 20 + index * 15, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = index, Fraction(1, 5)
            packets.extend(stream.encode(frame))
        packets.extend(stream.encode())
        for index, packet in enumerate(packets):
            packet.pts = timestamps[index]
            packet.dts = index - len(timestamps)
            writer.mux(packet)
    original = source_path.read_bytes()
    with av.open(str(source_path)) as reader:
        source_pts = [frame.pts for frame in reader.decode(video=0)]
    assert source_pts[1] < source_pts[0]
    episode, stores = _episode(source_path)
    accessor = MediaAccessor(
        sources=stores,
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a"),
        video_downsample=VideoDownsampleConfig.from_dict(
            {"enabled": True, "threshold": 10, "target_resolution": [12, 12]}
        ),
    )

    lease = accessor.acquire(episode, "camera")

    with av.open(str(lease.path)) as reader:
        frames = list(reader.decode(video=0))
    assert len(frames) == len(timestamps)
    assert all(left.pts < right.pts for left, right in zip(frames, frames[1:], strict=False))
    values = [int(frame.to_ndarray(format="rgb24")[6, 6, 0]) for frame in frames]
    assert all(left < right for left, right in zip(values, values[1:], strict=False))
    assert source_path.read_bytes() == original
    assert accessor.acquire(episode, "camera").path == lease.path


def test_downsample_leaves_audio_media_unchanged(tmp_path: Path) -> None:
    source_path = tmp_path / "source" / "audio.wav"
    source_path.parent.mkdir(parents=True)
    with wave_open(str(source_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(bytes(1600))
    episode, stores = _episode(source_path)
    accessor = MediaAccessor(
        sources=stores,
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a"),
        video_downsample=VideoDownsampleConfig.from_dict({"enabled": True}),
    )

    lease = accessor.acquire(episode, "camera")
    assert lease.path.suffix == ".wav"
    assert not (tmp_path / "cache" / "downsampled").exists()


@pytest.mark.parametrize(
    "raw",
    [
        {"enabled": 1},
        {"threshold": 0},
        {"target_resolution": [11, 12]},
        {"path": "../other"},
        {"path": "/absolute"},
        {"path": "bad\x00path"},
        {"unknown": True},
    ],
)
def test_downsample_config_rejects_invalid_values(raw: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        VideoDownsampleConfig.from_dict(raw)


def test_downsample_path_cannot_follow_symlink_outside_cache(tmp_path: Path) -> None:
    files = LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node-a")
    outside = tmp_path / "outside"
    outside.mkdir()
    (files.root / "downsampled").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ConfigurationError, match="escapes the media cache"):
        DownsampledMediaFileStore(files, VideoDownsampleConfig.from_dict({"enabled": True}))
