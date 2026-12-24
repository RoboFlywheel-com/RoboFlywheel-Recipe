"""Small local-video helpers shared by built-in media operators."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from threading import Timer
from typing import Any
from urllib.parse import unquote, urlsplit

from recipe.common.core import Episode, EpisodeMedia
from recipe.common.core.errors import (
    ConfigurationError,
    DataInvariantError,
    PermanentEpisodeDataError,
)
from recipe.common.media import FileLease, MediaAccessor
from recipe.common.storage import StorageNotFoundError


@dataclass(frozen=True, slots=True)
class SampledVideoFrames:
    """Deterministic RGB samples and their decoded-frame positions."""

    total_frames: int
    frame_indices: tuple[int, ...]
    frames: tuple[Any, ...]
    fps: float | None = None
    backend: str | None = None
    total_frames_known: bool = True


@dataclass(frozen=True, slots=True)
class SampledVideoFrame:
    """One RGB sample, with source frame metadata, retained only by its consumer."""

    total_frames: int
    frame_index: int
    frame: Any
    fps: float


class FrameConsumerError(Exception):
    """A consumer failure must not be mistaken for a retryable decoder failure."""


def consume_rgb_frames(
    path: Path,
    *,
    frame_rate: float,
    max_duration_seconds: int | None,
    backend: str,
    consume: Callable[[Any], None],
) -> SampledVideoFrames:
    """Visit samples without retaining RGB; return indices and final source metadata.

    The caller owns backend fallback and must discard the failed attempt's output.
    Consumer failures are distinguished so an external service failure is never
    retried under a different decoder. The returned ``frames`` tuple is empty.
    """

    def visit(frame: Any) -> None:
        try:
            consume(frame)
        except FrameConsumerError:
            raise
        except Exception as error:
            raise FrameConsumerError("sample consumer failed") from error

    decoders = {
        "opencv": _sample_rgb_frames_opencv,
        "ffmpeg": _sample_rgb_frames_ffmpeg,
    }
    if backend == "pyav":
        try:
            av = import_module("av")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "video operators require the 'media' extra "
                "(pip install 'roboflywheel-recipe[media]')"
            ) from error
        try:
            return _sample_rgb_frames_pyav(path, frame_rate, max_duration_seconds, _consume=visit)
        except av.error.InvalidDataError as error:
            raise PermanentEpisodeDataError(f"invalid video data: {path}: {error}") from error
    return decoders[backend](path, frame_rate, max_duration_seconds, _consume=visit)


def load_media_dependencies() -> tuple[Any, Any]:
    """Load optional video dependencies without making them core requirements."""
    try:
        return import_module("cv2"), import_module("numpy")
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "video operators require the 'media' extra (pip install 'roboflywheel-recipe[media]')"
        ) from error


def video_uri(episode: Episode, stream: str) -> str:
    try:
        media = episode.media[stream]
    except KeyError as error:
        raise DataInvariantError(
            f"episode {episode.episode_uid} does not provide media stream {stream!r}"
        ) from error
    return media.source_ref.location.uri if isinstance(media, EpisodeMedia) else media


def video_path(episode: Episode, stream: str) -> Path:
    """Resolve one local media stream and verify that its file exists."""

    path = _path_from_file_uri(video_uri(episode, stream))
    if not path.is_file():
        raise DataInvariantError(f"episode media file does not exist: {path}")
    return path


@contextmanager
def acquire_video_path(
    episode: Episode,
    stream: str,
    media_accessor: MediaAccessor | None = None,
    *,
    source_only: bool = False,
) -> Iterator[Path]:
    """Yield a worker-local video path, materializing remote media when configured."""

    with acquire_video(episode, stream, media_accessor, source_only=source_only) as video:
        yield video if isinstance(video, Path) else video.path


@contextmanager
def acquire_video(
    episode: Episode,
    stream: str,
    media_accessor: MediaAccessor | None = None,
    *,
    source_only: bool = False,
) -> Iterator[Path | FileLease]:
    """Yield a local video with the geometry of any synthetic padding."""

    if media_accessor is None:
        yield video_path(episode, stream)
        return
    try:
        lease = (
            media_accessor.acquire(episode, stream, source_only=True)
            if source_only
            else media_accessor.acquire(episode, stream)
        )
    except StorageNotFoundError as error:
        raise DataInvariantError(
            f"episode {episode.episode_uid} media stream {stream!r} source does not exist"
        ) from error
    with lease:
        yield lease


@contextmanager
def open_video_capture(
    episode: Episode,
    stream: str,
    media_accessor: MediaAccessor | None = None,
    *,
    source_only: bool = False,
) -> Iterator[Any]:
    """Open one local media stream with frame-format-aware PyAV conversion."""

    cv2, _ = load_media_dependencies()
    with acquire_video_path(episode, stream, media_accessor, source_only=source_only) as path:
        try:
            av = import_module("av")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "video operators require the 'media' extra "
                "(pip install 'roboflywheel-recipe[media]')"
            ) from error
        try:
            container = av.open(str(path))
        except av.FFmpegError as error:
            raise DataInvariantError(
                f"cannot open episode {episode.episode_uid} media stream {stream!r}"
            ) from error
        with container:
            video_stream = next((item for item in container.streams if item.type == "video"), None)
            if video_stream is None:
                raise DataInvariantError(
                    f"episode {episode.episode_uid} media stream {stream!r} has no video stream"
                )
            try:
                capture = _PyAvVideoCapture(container, video_stream, cv2)
            except av.FFmpegError as error:
                raise DataInvariantError(
                    f"cannot inspect episode {episode.episode_uid} media stream {stream!r}"
                ) from error
            yield capture


class _PyAvVideoCapture:
    """Expose forward-only PyAV decoding through the capture methods used by operators."""

    def __init__(self, container: Any, stream: Any, cv2: Any) -> None:
        self._cv2 = cv2
        self._next_index = 0
        self._target_index = 0
        self._last_index = -1
        self._last_frame: Any | None = None
        self._frame_count = int(stream.frames)
        if self._frame_count < 1:
            self._frame_count = sum(1 for _ in container.decode(stream))
            container.seek(0, stream=stream)
        rate = stream.average_rate or stream.guessed_rate
        self._fps = float(rate) if rate else 0.0
        self._frames = enumerate(container.decode(stream))

    def get(self, property_id: int) -> float:
        if property_id == self._cv2.CAP_PROP_FRAME_COUNT:
            return float(self._frame_count)
        if property_id == self._cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def set(self, property_id: int, value: int) -> bool:
        if property_id != self._cv2.CAP_PROP_POS_FRAMES:
            return False
        target = int(value)
        if target < self._next_index and target != self._last_index:
            raise DataInvariantError("video frame indices must be read in ascending order")
        self._target_index = target
        return True

    def read(self) -> tuple[bool, Any | None]:
        if self._target_index == self._last_index:
            return True, self._last_frame
        try:
            for index, frame in self._frames:
                self._next_index = index + 1
                if index == self._target_index:
                    self._last_index = index
                    self._last_frame = frame.to_ndarray(format="bgr24")
                    self._target_index = index + 1
                    return True, self._last_frame
        except Exception as error:  # noqa: BLE001 - decoder errors are Episode data failures
            raise DataInvariantError("video frame decoding failed") from error
        return False, None


def sample_rgb_frames(
    episode: Episode,
    stream: str,
    *,
    frame_rate: float,
    max_duration_seconds: int | None = None,
    media_accessor: MediaAccessor | None = None,
    backend_order: tuple[str, ...] = ("opencv", "ffmpeg", "pyav"),
) -> SampledVideoFrames:
    """Sample with aidata's OpenCV -> ffmpeg -> PyAV fallback order."""

    if (
        isinstance(frame_rate, bool)
        or not isinstance(frame_rate, (int, float))
        or not math.isfinite(frame_rate)
        or frame_rate <= 0
    ):
        raise ValueError("frame_rate must be a finite positive number")
    if max_duration_seconds is not None and (
        type(max_duration_seconds) is not int or max_duration_seconds <= 0
    ):
        raise ValueError("max_duration_seconds must be a positive integer")
    allowed = {"opencv", "ffmpeg", "pyav"}
    if (
        not backend_order
        or len(set(backend_order)) != len(backend_order)
        or not set(backend_order).issubset(allowed)
    ):
        raise ValueError("backend_order must contain unique opencv, ffmpeg, or pyav names")
    with acquire_video_path(episode, stream, media_accessor) as path:
        backends = {
            "opencv": _sample_rgb_frames_opencv,
            "ffmpeg": _sample_rgb_frames_ffmpeg,
            "pyav": _sample_rgb_frames_pyav,
        }
        last_error: Exception | None = None
        for name in backend_order:
            try:
                return backends[name](path, frame_rate, max_duration_seconds)
            except Exception as error:  # noqa: BLE001 - source-compatible fallback boundary
                last_error = error
        raise DataInvariantError(
            f"cannot decode episode media: {path}: {last_error}"
        ) from last_error


def _sample_rgb_frames_opencv(
    path: Path,
    frame_rate: float,
    max_duration_seconds: int | None,
    *,
    _consume: Callable[[Any], None] | None = None,
) -> SampledVideoFrames:
    cv2, np = load_media_dependencies()
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV cannot open video: {path}")
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        fps = int(source_fps)
        if fps < 1:
            raise RuntimeError(f"OpenCV cannot read video fps: {path}")
        duration_seconds = (total_frames + fps - 1) // fps
        if max_duration_seconds is not None and total_frames > max_duration_seconds * source_fps:
            sample_indices = np.floor(
                np.arange(0, source_fps * max_duration_seconds, source_fps / frame_rate)
            )
        else:
            sample_indices = np.floor(np.arange(0, duration_seconds * fps, fps / frame_rate))
        frames: list[Any] = []
        indices: list[int] = []
        for raw_index in sample_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, raw_index)
            success, frame = capture.read()
            if not success or frame is None:
                break
            if (
                max_duration_seconds is not None
                and capture.get(cv2.CAP_PROP_POS_MSEC) >= max_duration_seconds * 1000
            ):
                break
            indices.append(int(raw_index))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if _consume is None:
                frames.append(rgb)
            else:
                _consume(rgb)
            del frame, rgb
    finally:
        capture.release()
    if not indices:
        raise RuntimeError(f"OpenCV sampled no frames: {path}")
    return SampledVideoFrames(total_frames, tuple(indices), tuple(frames), float(fps), "opencv")


def _sample_rgb_frames_ffmpeg(
    path: Path,
    frame_rate: float,
    max_duration_seconds: int | None,
    *,
    _consume: Callable[[Any], None] | None = None,
) -> SampledVideoFrames:
    cv2, _ = load_media_dependencies()
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if probe.returncode:
        raise RuntimeError(f"ffprobe failed: {probe.stderr.strip()}")
    document = json.loads(probe.stdout)
    stream = document.get("streams", [{}])[0]
    rate_text = str(stream.get("r_frame_rate", "0/1"))
    numerator, denominator = rate_text.split("/", 1)
    fps = float(numerator) / float(denominator)
    filters = f"fps={frame_rate}"
    input_limit: list[str] = []
    if max_duration_seconds is not None:
        input_limit = ["-t", str(max_duration_seconds)]
        filters = f"trim=duration={max_duration_seconds},{filters}"
    if _consume is not None:
        count = _consume_ffmpeg_png_frames(path, input_limit, filters, _consume)
        raw_total = stream.get("nb_frames")
        known = str(raw_total).isdigit()
        return SampledVideoFrames(
            int(raw_total) if known else count,
            tuple(int(math.floor(index * fps / frame_rate)) for index in range(count)),
            (),
            fps,
            "ffmpeg",
            total_frames_known=known,
        )
    with tempfile.TemporaryDirectory(prefix="recipe-video-frames-") as raw_dir:
        directory = Path(raw_dir)
        completed = subprocess.run(
            [
                "ffmpeg",
                "-y",
                *input_limit,
                "-i",
                str(path),
                "-vf",
                filters,
                "-fps_mode",
                "vfr",
                "-q:v",
                "2",
                str(directory / "frame_%06d.png"),
            ],
            capture_output=True,
            timeout=300,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                "ffmpeg frame extraction failed: "
                + completed.stderr.decode(errors="replace").strip()
            )
        frames = []
        for frame_path in sorted(directory.glob("frame_*.png")):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"ffmpeg output cannot be decoded: {frame_path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not frames:
        raise RuntimeError(f"ffmpeg sampled no frames: {path}")
    raw_total = stream.get("nb_frames")
    total_frames_known = str(raw_total).isdigit()
    total_frames = int(raw_total) if total_frames_known else len(frames)
    indices = tuple(int(math.floor(index * fps / frame_rate)) for index in range(len(frames)))
    return SampledVideoFrames(
        total_frames, indices, tuple(frames), fps, "ffmpeg", total_frames_known=total_frames_known
    )


def _consume_ffmpeg_png_frames(
    path: Path,
    input_limit: list[str],
    filters: str,
    consume: Callable[[Any], None],
) -> int:
    # PNG preserves the existing ffmpeg -> OpenCV pixel conversion exactly.
    # Unlike a directory of images, the pipe holds at most the current frame.
    cv2, np = load_media_dependencies()
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                *input_limit,
                "-i",
                str(path),
                "-vf",
                filters,
                "-fps_mode",
                "vfr",
                "-q:v",
                "2",
                "-c:v",
                "png",
                "-f",
                "image2pipe",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=errors,
        )
        timer: Timer | None = None
        count = 0
        try:
            assert process.stdout is not None
            while True:
                # Consumer backpressure is outside the decoder's read timeout.
                timer = Timer(300, process.kill)
                timer.daemon = True
                timer.start()
                signature = process.stdout.read(8)
                if not signature:
                    break
                if signature != b"\x89PNG\r\n\x1a\n":
                    raise RuntimeError("invalid ffmpeg PNG signature")
                image = bytearray(signature)
                while True:
                    header = process.stdout.read(8)
                    if len(header) != 8:
                        raise RuntimeError("truncated ffmpeg PNG header")
                    size = int.from_bytes(header[:4], "big")
                    image.extend(header)
                    payload = process.stdout.read(size + 4)
                    if len(payload) != size + 4:
                        raise RuntimeError("truncated ffmpeg PNG payload")
                    image.extend(payload)
                    if header[4:] == b"IEND":
                        break
                timer.cancel()
                timer.join(timeout=10)
                bgr = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError("ffmpeg PNG cannot be decoded")
                consume(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                count += 1
                del bgr, image
            if process.wait(timeout=10):
                errors.seek(0)
                raise RuntimeError(
                    "ffmpeg frame extraction failed: " + errors.read(8192).decode(errors="replace")
                )
            if not count:
                raise RuntimeError("ffmpeg sampled no frames")
            return count
        finally:
            if timer is not None:
                timer.cancel()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            if process.stdout is not None:
                process.stdout.close()
            if timer is not None:
                timer.join(timeout=10)


def _sample_rgb_frames_pyav(
    path: Path,
    frame_rate: float,
    max_duration_seconds: int | None,
    *,
    _consume: Callable[[Any], None] | None = None,
) -> SampledVideoFrames:
    try:
        av = import_module("av")
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "video operators require the 'media' extra (pip install 'roboflywheel-recipe[media]')"
        ) from error
    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise RuntimeError("media file has no video stream")
        fps = float(stream.average_rate) if stream.average_rate else 25.0
        if fps < 1:
            fps = 25.0
        interval = fps / frame_rate
        frame_counter = 0
        next_sample = 0.0
        indices: list[int] = []
        frames: list[Any] = []
        start_time: float | None = None
        sampling_finished = False
        for frame in container.decode(stream):
            if max_duration_seconds is not None and not sampling_finished:
                timestamp = frame.time
                if start_time is None and timestamp is not None:
                    start_time = timestamp - frame_counter / fps
                elapsed = (
                    timestamp - start_time
                    if timestamp is not None and start_time is not None
                    else frame_counter / fps
                )
                sampling_finished = elapsed >= max_duration_seconds
                if sampling_finished and stream.frames > frame_counter:
                    frame_counter = stream.frames
                    break
            if not sampling_finished and frame_counter >= next_sample:
                indices.append(frame_counter)
                rgb = frame.to_ndarray(format="rgb24")
                if _consume is None:
                    frames.append(rgb)
                else:
                    _consume(rgb)
                del rgb
                next_sample += interval
            frame_counter += 1
    if not indices:
        raise RuntimeError(f"PyAV sampled no frames: {path}")
    return SampledVideoFrames(frame_counter, tuple(indices), tuple(frames), fps, "pyav")


def sample_uniform_rgb_frames(
    episode: Episode,
    stream: str,
    *,
    count: int,
    media_accessor: MediaAccessor | None = None,
) -> SampledVideoFrames:
    """Seek to a fixed number of uniformly spaced frames, including both edges."""

    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("count must be a positive integer")
    cv2, np = load_media_dependencies()
    with open_video_capture(episode, stream, media_accessor) as capture:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise DataInvariantError("episode media reports no frames")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise DataInvariantError("episode media reports no usable frame rate")
        indices = tuple(int(value) for value in np.linspace(0, total_frames - 1, count, dtype=int))
        frames: list[Any] = []
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success or frame is None:
                raise DataInvariantError(
                    f"cannot decode frame {frame_index} from episode media stream {stream!r}"
                )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return SampledVideoFrames(total_frames, indices, tuple(frames), fps)


def sample_caption_rgb_frames(
    episode: Episode,
    stream: str,
    *,
    sample_fps: float,
    max_sampled_frames: int | None = None,
    media_accessor: MediaAccessor | None = None,
) -> SampledVideoFrames:
    """Sample by integer FPS step, optionally capping reads across the full duration."""

    if (
        isinstance(sample_fps, bool)
        or not isinstance(sample_fps, (int, float))
        or not math.isfinite(sample_fps)
        or sample_fps <= 0
    ):
        raise ValueError("sample_fps must be a finite positive number")
    if max_sampled_frames is not None and (
        isinstance(max_sampled_frames, bool)
        or not isinstance(max_sampled_frames, int)
        or max_sampled_frames < 1
    ):
        raise ValueError("max_sampled_frames must be a positive integer or null")
    cv2, _ = load_media_dependencies()
    with open_video_capture(episode, stream, media_accessor) as capture:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise DataInvariantError("episode media reports no frames")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        frame_step = max(1, int(fps / sample_fps))
        end_frame = int((total_frames / fps) * fps)
        candidates = range(0, end_frame, frame_step)
        selected: Sequence[int] = candidates
        if max_sampled_frames is not None and len(candidates) > max_sampled_frames:
            selected = tuple(
                candidates[index * (len(candidates) - 1) // max(1, max_sampled_frames - 1)]
                for index in range(max_sampled_frames)
            )
        indices: list[int] = []
        frames: list[Any] = []
        for frame_index in selected:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success or frame is None:
                continue
            indices.append(frame_index)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not frames:
        raise DataInvariantError("episode media produced no caption frames")
    return SampledVideoFrames(total_frames, tuple(indices), tuple(frames), fps, "pyav")


def _iter_capture_rgb_frames(
    capture: Any,
    *,
    frame_indices: Iterable[int],
    total_frames: int,
    fps: float,
    stream: str,
    strict: bool = True,
) -> Iterator[SampledVideoFrame]:
    """Decode scheduled frames from a leased capture without retaining pixels."""
    cv2, _ = load_media_dependencies()
    sampled_count = 0
    for frame_index in frame_indices:
        positioned = capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        if strict and not positioned:
            raise DataInvariantError(
                f"cannot seek to scheduled frame {frame_index} in media stream {stream!r}"
            )
        success, frame = capture.read()
        if not success or frame is None:
            if strict:
                raise DataInvariantError(
                    f"cannot decode scheduled frame {frame_index} from media stream {stream!r}"
                )
            continue
        sampled_count += 1
        yield SampledVideoFrame(
            total_frames, frame_index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fps
        )
    if not sampled_count:
        raise DataInvariantError("episode media produced no caption frames")


def _path_from_file_uri(uri: str) -> Path:
    parsed = urlsplit(uri)
    if parsed.scheme != "file":
        raise ConfigurationError(
            f"video operators currently support only local file URIs, got {uri!r}"
        )
    if parsed.netloc not in ("", "localhost"):
        raise ConfigurationError("remote file URI authorities are not supported")
    if not parsed.path or parsed.query or parsed.fragment:
        raise ConfigurationError(f"invalid local media URI: {uri!r}")
    return Path(unquote(parsed.path))
