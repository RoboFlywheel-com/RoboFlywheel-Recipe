"""Windowed video decoding contracts and an FFmpeg CPU implementation."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

from recipe.common.core.errors import EpisodeDataError

_RGB24_CHANNELS = 3
_DEFAULT_PROBE_TIMEOUT_SECONDS = 30.0
_PROCESS_SHUTDOWN_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class VideoWindow:
    """Half-open media time window decoded by one consumer."""

    start_seconds: float
    duration_seconds: float
    max_frames: int | None = None

    def __post_init__(self) -> None:
        _require_finite_non_negative(self.start_seconds, "start_seconds")
        _require_finite_positive(self.duration_seconds, "duration_seconds")
        if self.max_frames is not None and (
            not isinstance(self.max_frames, int)
            or isinstance(self.max_frames, bool)
            or self.max_frames <= 0
        ):
            raise ValueError("max_frames must be a positive integer or null")

    @property
    def end_seconds(self) -> float:
        """Return the exclusive window end in seconds."""

        return self.start_seconds + self.duration_seconds


@dataclass(frozen=True, slots=True)
class VideoStreamInfo:
    """Minimal stream metadata needed for bounded raw-frame reads."""

    width: int
    height: int
    frames_per_second: float | None = None
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        for name, value in (("width", self.width), ("height", self.height)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.frames_per_second is not None:
            _require_finite_positive(self.frames_per_second, "frames_per_second")
        if self.duration_seconds is not None:
            _require_finite_non_negative(self.duration_seconds, "duration_seconds")

    @property
    def rgb24_frame_size_bytes(self) -> int:
        """Return the exact byte length of one packed RGB24 frame."""

        return self.width * self.height * _RGB24_CHANNELS


@dataclass(frozen=True, slots=True)
class DecodedVideoFrame:
    """One process-local RGB24 frame yielded inside a consumer Stage."""

    ordinal: int
    width: int
    height: int
    data: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.ordinal, int) or isinstance(self.ordinal, bool) or self.ordinal < 0:
            raise ValueError("ordinal must be a non-negative integer")
        for name, value in (("width", self.width), ("height", self.height)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.data, bytes):
            raise TypeError("data must be bytes")
        expected_size = self.width * self.height * _RGB24_CHANNELS
        if len(self.data) != expected_size:
            raise ValueError(
                f"RGB24 frame requires {expected_size} bytes, received {len(self.data)}"
            )


class VideoDecoder(Protocol):
    """Backend-neutral bounded video decoder owned by the consuming worker."""

    def probe(self, path: str | Path) -> VideoStreamInfo:
        """Read the primary video stream metadata without decoding all frames."""

    def iter_frames(
        self,
        path: str | Path,
        *,
        window: VideoWindow,
    ) -> Iterator[DecodedVideoFrame]:
        """Yield RGB24 frames from one bounded time window."""


class FfmpegVideoDecoder:
    """Decode bounded RGB24 windows through worker-local FFmpeg processes."""

    def __init__(
        self,
        *,
        ffmpeg: str | Path = "ffmpeg",
        ffprobe: str | Path = "ffprobe",
        probe_timeout_seconds: float = _DEFAULT_PROBE_TIMEOUT_SECONDS,
    ) -> None:
        _require_finite_positive(probe_timeout_seconds, "probe_timeout_seconds")
        self._ffmpeg = _resolve_executable(ffmpeg, name="ffmpeg")
        self._ffprobe = _resolve_executable(ffprobe, name="ffprobe")
        self._probe_timeout_seconds = probe_timeout_seconds

    def probe(self, path: str | Path) -> VideoStreamInfo:
        """Read dimensions, average frame rate, and duration with ffprobe."""

        media_path = _resolve_media_path(path)
        command = [
            str(self._ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate:format=duration",
            "-of",
            "json",
            str(media_path),
        ]
        try:
            completed = subprocess.run(  # noqa: S603
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self._probe_timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise EpisodeDataError(f"failed to probe video {media_path}: {error}") from error
        if completed.returncode != 0:
            raise EpisodeDataError(
                f"failed to probe video {media_path}: {_error_detail(completed.stderr)}"
            )
        try:
            payload = json.loads(completed.stdout)
            stream = _primary_stream(payload)
            width = _positive_int(stream.get("width"), "video width")
            height = _positive_int(stream.get("height"), "video height")
            frames_per_second = _parse_rate(stream.get("avg_frame_rate"))
            duration_seconds = _parse_optional_non_negative_float(
                _format_mapping(payload).get("duration"),
                "video duration",
            )
            return VideoStreamInfo(
                width=width,
                height=height,
                frames_per_second=frames_per_second,
                duration_seconds=duration_seconds,
            )
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise EpisodeDataError(
                f"invalid ffprobe output for video {media_path}: {error}"
            ) from error

    def iter_frames(
        self,
        path: str | Path,
        *,
        window: VideoWindow,
    ) -> Iterator[DecodedVideoFrame]:
        """Yield a bounded RGB24 frame stream without retaining the full clip."""

        if not isinstance(window, VideoWindow):
            raise TypeError("window must be a VideoWindow")
        media_path = _resolve_media_path(path)
        stream = self.probe(media_path)
        return self._iter_decoded_frames(media_path, stream=stream, window=window)

    def _iter_decoded_frames(
        self,
        media_path: Path,
        *,
        stream: VideoStreamInfo,
        window: VideoWindow,
    ) -> Iterator[DecodedVideoFrame]:
        command = [
            str(self._ffmpeg),
            "-v",
            "error",
            "-ss",
            _format_seconds(window.start_seconds),
            "-i",
            str(media_path),
            "-t",
            _format_seconds(window.duration_seconds),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
        ]
        if window.max_frames is not None:
            command.extend(("-frames:v", str(window.max_frames)))
        command.extend(("-f", "rawvideo", "pipe:1"))

        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as stderr:
            try:
                process = subprocess.Popen(  # noqa: S603
                    command,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                )
            except OSError as error:
                raise EpisodeDataError(
                    f"failed to start video decoder for {media_path}: {error}"
                ) from error
            assert process.stdout is not None
            completed = False
            try:
                ordinal = 0
                while True:
                    raw = _read_exact_or_eof(process.stdout, stream.rgb24_frame_size_bytes)
                    if raw is None:
                        break
                    yield DecodedVideoFrame(
                        ordinal=ordinal,
                        width=stream.width,
                        height=stream.height,
                        data=raw,
                    )
                    ordinal += 1
                completed = True
            except OSError as error:
                raise EpisodeDataError(
                    f"failed while decoding video {media_path}: {error}"
                ) from error
            finally:
                process.stdout.close()
                if not completed and process.poll() is None:
                    process.terminate()
                try:
                    return_code = process.wait(timeout=_PROCESS_SHUTDOWN_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    return_code = process.wait()

            if return_code != 0:
                stderr.seek(0)
                detail = _error_detail(stderr.read().decode("utf-8", errors="replace"))
                raise EpisodeDataError(f"failed to decode video {media_path}: {detail}")


def _read_exact_or_eof(reader: IO[bytes], size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = reader.read(remaining)
        if not chunk:
            if not chunks:
                return None
            actual = size - remaining
            raise EpisodeDataError(
                f"video decoder emitted a partial RGB24 frame: expected {size} bytes, got {actual}"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _resolve_executable(value: str | Path, *, name: str) -> Path:
    candidate = str(value)
    if not candidate.strip():
        raise ValueError(f"{name} executable must be non-empty")
    resolved = shutil.which(candidate)
    if resolved is None:
        raise ValueError(f"{name} executable was not found: {candidate}")
    return Path(resolved).resolve()


def _resolve_media_path(value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise EpisodeDataError(f"video file is unavailable: {candidate}") from error
    if not resolved.is_file():
        raise EpisodeDataError(f"video path is not a file: {resolved}")
    return resolved


def _primary_stream(payload: object) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise TypeError("ffprobe root must be an object")
    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams:
        raise ValueError("ffprobe did not report a primary video stream")
    stream = streams[0]
    if not isinstance(stream, Mapping):
        raise TypeError("ffprobe primary stream must be an object")
    return stream


def _format_mapping(payload: object) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise TypeError("ffprobe root must be an object")
    value = payload.get("format", {})
    if not isinstance(value, Mapping):
        raise TypeError("ffprobe format must be an object")
    return value


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _parse_rate(value: object) -> float | None:
    if value in (None, "", "0/0", "N/A"):
        return None
    if not isinstance(value, str):
        raise TypeError("video average frame rate must be a string")
    numerator_text, separator, denominator_text = value.partition("/")
    if not separator:
        return _positive_float(value, "video average frame rate")
    numerator = float(numerator_text)
    denominator = float(denominator_text)
    if denominator == 0:
        return None
    return _positive_float(numerator / denominator, "video average frame rate")


def _parse_optional_non_negative_float(value: object, name: str) -> float | None:
    if value in (None, "", "N/A"):
        return None
    parsed = (
        float(value)
        if isinstance(value, (int, float, str)) and not isinstance(value, bool)
        else None
    )
    if parsed is None or not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return parsed


def _positive_float(value: object, name: str) -> float:
    parsed = (
        float(value)
        if isinstance(value, (int, float, str)) and not isinstance(value, bool)
        else None
    )
    if parsed is None or not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return parsed


def _require_finite_non_negative(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")


def _require_finite_positive(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")


def _format_seconds(value: float) -> str:
    return format(value, ".9g")


def _error_detail(stderr: str) -> str:
    detail = " ".join(stderr.strip().split())
    return detail or "decoder returned no diagnostic"
