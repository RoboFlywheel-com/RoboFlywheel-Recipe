"""The shared JPEG/label timestamp selection rule, independent of decoding."""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def select_frames(
    frames: Iterable[tuple[int, float, T]],
    timestamps: Iterable[float],
    *,
    timestamp_dtype: str = "float64",
) -> Iterator[tuple[int, float, T]]:
    """Select the first equal-precision or later PTS, clamping only at EOF.

    A float32 data time represents a rounding cell, not a precise float64 instant.
    Distinct video times in the same cell are ambiguous and must not be guessed.
    Real between-frame times retain ceiling semantics, independent of frame rate.
    """
    if timestamp_dtype not in {"float32", "float64"}:
        raise ValueError("timestamp_dtype must be float32 or float64")

    def time_key(value: float) -> float:
        if timestamp_dtype == "float64":
            return value
        try:
            return float(struct.unpack("f", struct.pack("f", value))[0])
        except OverflowError as error:
            raise ValueError("video timestamp exceeds source timestamp precision") from error

    stream = iter(frames)
    previous = float("-inf")
    last_frame = None

    def take() -> tuple[int, float, T] | None:
        nonlocal previous, last_frame
        item = next(stream, None)
        if item is not None:
            if not math.isfinite(item[1]) or item[1] < previous:
                raise ValueError("video frame timestamps are absent or nonmonotonic")
            previous = item[1]
            last_frame = item
        return item

    current = take()
    if current is None:
        raise ValueError("required video contains no frames")
    exhausted = False
    following = None
    previous_data = float("-inf")
    for timestamp in timestamps:
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or timestamp < previous_data:
            raise ValueError("invalid sample timestamps")
        if time_key(timestamp) != timestamp:
            raise ValueError("sample timestamp differs from its declared precision")
        previous_data = timestamp
        while current[1] < timestamp and time_key(current[1]) != timestamp and not exhausted:
            if following is None:
                following = take()
            if following is None:
                exhausted = True
            else:
                current = following
                following = None
        if timestamp_dtype == "float32" and time_key(current[1]) == timestamp:
            if following is None and not exhausted:
                following = take()
            # Equal PTS retain first-frame ownership; inspect the first distinct PTS
            # before accepting a source rounding cell as an unambiguous instant.
            while following is not None and following[1] == current[1]:
                following = take()
            exhausted = following is None
            if (
                following is not None
                and following[1] != current[1]
                and time_key(following[1]) == timestamp
            ):
                raise ValueError("ambiguous video timestamps at source timestamp precision")
        if exhausted and current[1] < timestamp and time_key(current[1]) != timestamp:
            assert last_frame is not None
            current = last_frame
        yield current
