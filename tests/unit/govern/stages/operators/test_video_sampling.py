import subprocess
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import which
from unittest.mock import Mock

import pytest

from recipe.common.core import Episode, EpisodeRef, SourceRef
from recipe.common.core.errors import DataInvariantError
from recipe.govern.stages.operators import _video
from recipe.govern.stages.operators._video import SampledVideoFrames, sample_rgb_frames

cv2 = import_module("cv2")
np = import_module("numpy")


def _write_video(path: Path, values: list[int], *, fps: float = 5.0) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (16, 12),
    )
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for value in values:
            writer.write(np.full((12, 16, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def _episode(path: Path) -> Episode:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=path.parent.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    return Episode(
        EpisodeRef.from_source(source_ref),
        media={"camera": path.resolve().as_uri()},  # type: ignore[dict-item]
    )


@pytest.mark.parametrize("backend", ["opencv", "ffmpeg", "pyav"])
@pytest.mark.parametrize(
    "fps,frame_count,limit", [(5.0, 19, None), (29.97, 71, 2), (1.0, 205, 200)]
)
def test_streamed_samples_match_collected_pixels_and_metadata(
    tmp_path: Path, backend: str, fps: float, frame_count: int, limit: int | None
) -> None:
    if backend == "ffmpeg" and not (which("ffmpeg") and which("ffprobe")):
        pytest.skip("FFmpeg CLI is unavailable")
    path = tmp_path / "streamed.avi"
    _write_video(path, [index % 240 for index in range(frame_count)], fps=fps)
    expected = sample_rgb_frames(
        _episode(path),
        "camera",
        frame_rate=1.0,
        max_duration_seconds=limit,
        backend_order=(backend,),
    )
    hashes: list[str] = []
    streamed = _video.consume_rgb_frames(
        path,
        frame_rate=1.0,
        max_duration_seconds=limit,
        backend=backend,
        consume=lambda frame: hashes.append(sha256(frame.tobytes()).hexdigest()),
    )
    assert hashes == [sha256(frame.tobytes()).hexdigest() for frame in expected.frames]
    assert streamed.frames == ()
    assert streamed.frame_indices == expected.frame_indices
    assert streamed.total_frames == expected.total_frames
    assert streamed.total_frames_known == expected.total_frames_known
    assert streamed.fps == expected.fps
    assert streamed.backend == expected.backend


@pytest.mark.parametrize("backend", ["opencv", "ffmpeg", "pyav"])
def test_streamed_consumer_error_keeps_its_identity(tmp_path: Path, backend: str) -> None:
    if backend == "ffmpeg" and not (which("ffmpeg") and which("ffprobe")):
        pytest.skip("FFmpeg CLI is unavailable")
    path = tmp_path / "failure.avi"
    _write_video(path, [1, 2, 3])
    failure = RuntimeError("consumer failed")

    def fail(_frame):
        raise failure

    with pytest.raises(_video.FrameConsumerError) as caught:
        _video.consume_rgb_frames(
            path, frame_rate=1.0, max_duration_seconds=200, backend=backend, consume=fail
        )
    assert caught.value.__cause__ is failure


def test_sample_rgb_frames_uses_source_fps_deterministically(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path, [0, 20, 40, 60, 80, 100])

    sampled = sample_rgb_frames(_episode(path), "camera", frame_rate=2.0)

    assert sampled.total_frames == 6
    assert sampled.frame_indices == (0, 2, 5)
    assert len(sampled.frames) == 3
    assert sampled.frames[0].shape == (12, 16, 3)
    assert sampled.backend == "opencv"


@pytest.mark.parametrize("backend", ["opencv", "ffmpeg", "pyav"])
@pytest.mark.parametrize("frame_rate", [0.2, 1.0])
def test_sample_rgb_frames_limits_sampling_to_the_first_200_seconds(
    tmp_path: Path, backend: str, frame_rate: float
) -> None:
    if backend == "ffmpeg" and not (which("ffmpeg") and which("ffprobe")):
        pytest.skip("FFmpeg CLI is unavailable")
    short_path = tmp_path / "short.avi"
    long_path = tmp_path / "long.avi"
    _write_video(short_path, [20] * 200, fps=1.0)
    _write_video(long_path, [20] * 200 + [240] * 11, fps=1.0)

    short = sample_rgb_frames(
        _episode(short_path), "camera", frame_rate=frame_rate, backend_order=(backend,)
    )
    clipped = sample_rgb_frames(
        _episode(long_path),
        "camera",
        frame_rate=frame_rate,
        max_duration_seconds=200,
        backend_order=(backend,),
    )

    assert clipped.total_frames == 211
    assert clipped.frame_indices == short.frame_indices == tuple(range(0, 200, int(1 / frame_rate)))
    np.testing.assert_array_equal(clipped.frames, short.frames)


def test_ffmpeg_prefix_does_not_report_samples_as_source_frame_count(tmp_path: Path) -> None:
    if not (which("ffmpeg") and which("ffprobe")):
        pytest.skip("FFmpeg CLI is unavailable")
    source = tmp_path / "source.avi"
    path = tmp_path / "unknown-frame-count.mkv"
    _write_video(source, [20] * 201, fps=1.0)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), "-c", "copy", str(path)], check=True
    )

    sampled = sample_rgb_frames(
        _episode(path),
        "camera",
        frame_rate=1.0,
        max_duration_seconds=200,
        backend_order=("ffmpeg",),
    )

    assert not sampled.total_frames_known
    assert sampled.frame_indices == tuple(range(200))


def test_sample_rgb_frames_falls_back_in_configured_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path, [0, 20, 40])
    calls: list[str] = []

    def fail(_path: Path, _rate: float, limit: int | None) -> SampledVideoFrames:
        assert limit == 200
        calls.append("opencv")
        raise RuntimeError("opencv failed")

    def succeed(_path: Path, _rate: float, limit: int | None) -> SampledVideoFrames:
        assert limit == 200
        calls.append("pyav")
        return SampledVideoFrames(3, (0,), (np.zeros((2, 2, 3)),), 5.0, "pyav")

    monkeypatch.setattr(_video, "_sample_rgb_frames_opencv", fail, raising=False)
    monkeypatch.setattr(_video, "_sample_rgb_frames_pyav", succeed, raising=False)

    sampled = sample_rgb_frames(
        _episode(path),
        "camera",
        frame_rate=1.0,
        max_duration_seconds=200,
        backend_order=("opencv", "pyav"),
    )

    assert calls == ["opencv", "pyav"]
    assert sampled.backend == "pyav"


def test_caption_sampler_uses_integer_frame_step(tmp_path: Path) -> None:
    path = tmp_path / "caption.avi"
    _write_video(path, [0, 20, 40, 60, 80, 100])
    sampler = import_module("recipe.govern.stages.operators._video").sample_caption_rgb_frames

    sampled = sampler(_episode(path), "camera", sample_fps=2.0)

    assert sampled.total_frames == 6
    assert sampled.frame_indices == (0, 2, 4)
    assert sampled.fps == pytest.approx(5.0)


@pytest.mark.parametrize("limit,count", [(16, 16), (1, 1), (None, 151)])
def test_caption_sampler_limits_decode_count_across_whole_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | None, count: int
) -> None:
    path = tmp_path / "long-caption.avi"
    _write_video(path, [index % 256 for index in range(301)])
    original = _video.open_video_capture
    decoders: list[Mock] = []

    @contextmanager
    def track_decoder(*args, **kwargs):
        with original(*args, **kwargs) as capture:
            decoder = Mock(wraps=capture)
            decoders.append(decoder)
            yield decoder

    monkeypatch.setattr(_video, "open_video_capture", track_decoder)
    sampled = _video.sample_caption_rgb_frames(
        _episode(path), "camera", sample_fps=2.0, max_sampled_frames=limit
    )
    assert decoders[0].read.call_count == count
    assert len(sampled.frames) == count
    assert sampled.frame_indices[0] == 0
    if count > 1:
        assert sampled.frame_indices[-1] == 300
    if limit == 16:
        assert sampled.frame_indices == tuple(range(0, 301, 20))
    if limit is None:
        assert sampled.frame_indices == tuple(range(0, 301, 2))


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_caption_sampler_rejects_invalid_limit_before_media_io(limit: object) -> None:
    with pytest.raises(ValueError, match="max_sampled_frames"):
        _video.sample_caption_rgb_frames(
            _episode(Path("missing.avi")),
            "camera",
            sample_fps=2.0,
            max_sampled_frames=limit,  # type: ignore[arg-type]
        )


def test_caption_sampler_matches_aidata_duration_endpoint(tmp_path: Path) -> None:
    path = tmp_path / "caption-fractional.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 7.3, (16, 12))
    for value in range(8):
        writer.write(np.full((12, 16, 3), value * 20, dtype=np.uint8))
    writer.release()

    sampled = import_module("recipe.govern.stages.operators._video").sample_caption_rgb_frames(
        _episode(path), "camera", sample_fps=1.0
    )

    assert sampled.total_frames == 8
    assert sampled.frame_indices == (0,)


def test_sample_rgb_frames_rejects_corrupt_video(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.avi"
    path.write_bytes(b"not a video")

    with pytest.raises(DataInvariantError, match="cannot decode episode media"):
        sample_rgb_frames(_episode(path), "camera", frame_rate=1.0)


@pytest.mark.parametrize("frame_rate", [0, -1, float("inf"), True])
def test_sample_rgb_frames_rejects_invalid_frame_rate(frame_rate: float) -> None:
    with pytest.raises(ValueError, match="frame_rate must be a finite positive number"):
        sample_rgb_frames(_episode(Path("missing.avi")), "camera", frame_rate=frame_rate)


def _write_pixel_format_transition(path: Path) -> list[object]:
    av = import_module("av")
    width, height = 256, 192
    row, column = np.indices((height, width))
    rgb = np.stack(
        ((column * 3 + row) % 256, (row * 2 + 40) % 256, (column + row * 3) % 256), axis=2
    ).astype(np.uint8)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libvpx-vp9", rate=5)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv444p"
        for index, pixel_format in enumerate(("yuv444p", "yuv420p")):
            encoder = av.CodecContext.create("libvpx-vp9", "w")
            encoder.width, encoder.height, encoder.pix_fmt = width, height, pixel_format
            encoder.time_base = Fraction(1, 5)
            encoder.options = {"lossless": "1", "deadline": "realtime", "cpu-used": "8"}
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
                width, height, format=pixel_format
            )
            frame.pts = index
            for packet in (*encoder.encode(frame), *encoder.encode(None)):
                packet.stream = stream
                output.mux(packet)
    with av.open(str(path)) as source:
        frames = list(source.decode(video=0))
        assert [frame.format.name for frame in frames] == ["yuv444p", "yuv420p"]
        return [frame.to_ndarray(format="rgb24") for frame in frames]


def test_capture_samplers_handle_pixel_format_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pixel-format-transition.mp4"
    reference = _write_pixel_format_transition(path)

    def reject_unsafe_capture(*args: object, **kwargs: object) -> None:
        raise AssertionError("capture samplers must not enter OpenCV's unsafe conversion path")

    monkeypatch.setattr(cv2, "VideoCapture", reject_unsafe_capture)
    episode = _episode(path)
    uniform = _video.sample_uniform_rgb_frames(episode, "camera", count=3)
    assert uniform.total_frames == 2
    assert uniform.fps == 5.0
    assert uniform.frame_indices == (0, 0, 1)
    for index, frame in zip(uniform.frame_indices, uniform.frames, strict=True):
        np.testing.assert_array_equal(frame, reference[index])

    caption = _video.sample_caption_rgb_frames(episode, "camera", sample_fps=5.0)
    assert caption.frame_indices == (0, 1)
    assert caption.backend == "pyav"
    with _video.open_video_capture(episode, "camera") as capture:
        streamed = list(
            _video._iter_capture_rgb_frames(
                capture, frame_indices=(0, 1), total_frames=2, fps=5.0, stream="camera"
            )
        )
    for index, expected in enumerate(reference):
        np.testing.assert_array_equal(caption.frames[index], expected)
        np.testing.assert_array_equal(streamed[index].frame, expected)


def test_capture_counts_frames_when_container_has_no_frame_count(tmp_path: Path) -> None:
    av = import_module("av")
    path = tmp_path / "unknown-count.mkv"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("ffv1", rate=5)
        stream.width, stream.height, stream.pix_fmt = 16, 12, "yuv420p"
        for index in range(4):
            frame = av.VideoFrame.from_ndarray(
                np.full((12, 16, 3), index * 20, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    with av.open(str(path)) as source:
        assert source.streams.video[0].frames == 0
        expected = [frame.to_ndarray(format="rgb24") for frame in source.decode(video=0)]
    sampled = _video.sample_uniform_rgb_frames(_episode(path), "camera", count=2)
    assert sampled.total_frames == 4
    assert sampled.frame_indices == (0, 3)
    assert sampled.fps == 5.0
    np.testing.assert_array_equal(sampled.frames[0], expected[0])
    np.testing.assert_array_equal(sampled.frames[1], expected[3])


def test_capture_rejects_corrupt_video_with_episode_context(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"not a video")
    episode = _episode(path)
    with (
        pytest.raises(DataInvariantError, match=f"cannot open episode {episode.episode_uid}"),
        _video.open_video_capture(episode, "camera"),
    ):
        pytest.fail("invalid media must not yield a capture")
