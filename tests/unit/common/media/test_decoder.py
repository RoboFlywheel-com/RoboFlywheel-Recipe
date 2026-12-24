from __future__ import annotations

import sys
from pathlib import Path

import pytest

from recipe.common.core.errors import EpisodeDataError
from recipe.common.media import DecodedVideoFrame, FfmpegVideoDecoder, VideoStreamInfo, VideoWindow


def test_video_window_validates_bounded_range() -> None:
    window = VideoWindow(start_seconds=1.25, duration_seconds=0.5, max_frames=3)

    assert window.end_seconds == 1.75

    with pytest.raises(ValueError, match="start_seconds"):
        VideoWindow(start_seconds=-1, duration_seconds=1)
    with pytest.raises(ValueError, match="duration_seconds"):
        VideoWindow(start_seconds=0, duration_seconds=0)
    with pytest.raises(ValueError, match="max_frames"):
        VideoWindow(start_seconds=0, duration_seconds=1, max_frames=0)


def test_stream_info_and_frame_require_exact_rgb24_shape() -> None:
    info = VideoStreamInfo(width=2, height=3, frames_per_second=10, duration_seconds=1)

    assert info.rgb24_frame_size_bytes == 18
    assert DecodedVideoFrame(ordinal=0, width=2, height=3, data=b"x" * 18).ordinal == 0

    with pytest.raises(ValueError, match="requires 18 bytes"):
        DecodedVideoFrame(ordinal=0, width=2, height=3, data=b"x" * 17)


def test_ffmpeg_decoder_rejects_missing_media_file(tmp_path: Path) -> None:
    decoder = FfmpegVideoDecoder(ffmpeg=sys.executable, ffprobe=sys.executable)

    with pytest.raises(EpisodeDataError, match="unavailable"):
        decoder.probe(tmp_path / "missing.mp4")
