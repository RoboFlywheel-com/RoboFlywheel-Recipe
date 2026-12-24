"""Compact, frame-indexed quality findings carried to the Dataset writer."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Any

from recipe.common.core import Episode

FRAME_DETECTIONS_KEY = "_frame_detections"


def without_frame_detection_positions(
    operator_results: Mapping[str, Any],
) -> dict[str, Any]:
    """Exclude bitmap hit locations from the checkpoint-bound aggregate report."""

    reports = dict(operator_results)
    for name, report in operator_results.items():
        if name.rsplit(".", 1)[-1] == "action_trajectory_quality":
            reports[name] = _without_static_frames(report)
    return reports


def _without_static_frames(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _without_static_frames(item)
            for key, item in value.items()
            if key != "static_frames"
        }
    if isinstance(value, (list, tuple)):
        return [_without_static_frames(item) for item in value]
    return value


def frame_bitmap(frame_count: int, positions: Sequence[int]) -> str:
    """Encode zero-based hits with bit zero of each byte as the first frame."""
    if frame_count < 0:
        raise ValueError("frame_count must be non-negative")
    bitmap = bytearray((frame_count + 7) // 8)
    for index in positions:
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < frame_count:
            raise ValueError("frame hit index is outside the decoded frame range")
        bitmap[index // 8] |= 1 << (index % 8)
    return base64.b64encode(bitmap).decode("ascii")


def store_frame_detections(
    episode: Episode,
    operator_name: str,
    findings: Mapping[str, Any],
) -> None:
    records = episode.metadata.setdefault(FRAME_DETECTIONS_KEY, {})
    if not isinstance(records, dict) or operator_name in records:
        raise ValueError("duplicate or invalid frame detection facts")
    records[operator_name] = dict(findings)
