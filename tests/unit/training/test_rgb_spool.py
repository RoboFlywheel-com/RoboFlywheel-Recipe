"""The strided RGB path must reproduce the original PyAV/Pillow JPEG bytes."""

from __future__ import annotations

import io
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tests.unit.training.test_samples import sample_spec

from recipe.training import sample_encoding
from recipe.training.sample_config import TrainingSampleSpec


@pytest.mark.parametrize(
    "pixel_format",
    ["rgb24", "bgr24", "rgba", "gray", "yuv420p", "yuvj420p", "yuv422p", "yuv444p", "yuv420p10le"],
)
@pytest.mark.parametrize("dimensions", [(17, 13), (192, 108), (640, 480)])
def test_strided_rgb_spool_matches_original_jpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pixel_format: str, dimensions: tuple[int, int]
) -> None:
    av = pytest.importorskip("av")
    Image = pytest.importorskip("PIL.Image")
    width, height = dimensions
    rng = np.random.default_rng(0)
    frames = []
    for index in range(3):
        frame = av.VideoFrame.from_ndarray(
            rng.integers(0, 256, (height, width, 3), dtype=np.uint8), format="rgb24"
        ).reformat(format=pixel_format)
        frame.pts, frame.time_base = index, Fraction(1, 30)
        frames.append(frame)

    @contextmanager
    def source(*args: Any):
        yield tmp_path / "fixture.mp4"

    @contextmanager
    def container(*args: Any):
        yield SimpleNamespace(decode=lambda **kwargs: iter(frames))

    monkeypatch.setattr(sample_encoding, "source_file", source)
    monkeypatch.setattr(av, "open", container)
    spec = TrainingSampleSpec.from_dict({**sample_spec(), "image_size": 224, "jpeg_quality": 90})
    timestamps = [0.0, 0.0, 0.02, 0.04, 0.1, 0.2]
    destination = tmp_path / "jpeg"
    sample_encoding._jpeg_spool({}, timestamps, destination, spec, None)  # type: ignore[arg-type]
    assert [p.name for p in destination.iterdir()] == ["frames.bin"]
    with (destination / "frames.bin").open("rb") as stream:
        for frame_index in [0, 0, 1, 2, 2, 2]:
            expected = io.BytesIO()
            frames[frame_index].to_image().convert("RGB").resize(
                (224, 224), Image.Resampling.BICUBIC
            ).save(expected, format="JPEG", quality=90)
            assert sample_encoding._read_jpeg(stream) == expected.getvalue()
        assert stream.read() == b""


@pytest.mark.parametrize("payload", [b"", b"\x01", b"\x00\x00\x00\x00", b"\x04\x00\x00\x00abc"])
def test_temporary_spool_rejects_truncated_or_empty_records(payload: bytes) -> None:
    with pytest.raises(ValueError, match="temporary JPEG spool"):
        sample_encoding._read_jpeg(io.BytesIO(payload))
