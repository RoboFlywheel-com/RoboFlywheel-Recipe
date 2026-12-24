"""Shared video sampling and image measurements for external Episode Operators."""

from collections.abc import Sequence
from itertools import pairwise
from typing import TypedDict

from recipe.common.core.errors import EpisodeDataError
from recipe.common.media import MediaAccessor
from recipe.govern.stages.operators._video import (
    _iter_capture_rgb_frames as iter_capture_rgb_frames,
)
from recipe.govern.stages.operators._video import load_media_dependencies, open_video_capture
from recipe.govern.stages.operators.video_quality import (
    _compute_cpbd as compute_cpbd,
)
from recipe.govern.stages.operators.video_quality import (
    _gaussian_weight_mask as gaussian_weight_mask,
)

__all__ = [
    "BoxDetection",
    "MediaAccessor",
    "allocate_sample_budgets",
    "compute_bbox_union_area",
    "compute_cpbd",
    "gaussian_weight_mask",
    "iter_capture_rgb_frames",
    "load_media_dependencies",
    "open_video_capture",
]


class BoxDetection(TypedDict):
    """A detection in source pixel coordinates, with a confidence score."""

    xyxy: list[float]
    confidence: float


def allocate_sample_budgets(candidates: list[int], limit: int) -> list[int]:
    """Keep every selected stream represented within the Episode-wide limit."""
    if any(count < 1 for count in candidates):
        raise EpisodeDataError("each selected stream must have at least one candidate frame")
    if len(candidates) > limit:
        raise EpisodeDataError(
            "max_sampled_frames must cover at least one frame per selected stream"
        )
    total = sum(candidates)
    if total <= limit:
        return candidates
    remaining = limit - len(candidates)
    weights = [count - 1 for count in candidates]
    weight_total = sum(weights)
    budgets = [1 + remaining * weight // weight_total for weight in weights]
    remainders = [remaining * weight % weight_total for weight in weights]
    for index in sorted(range(len(candidates)), key=lambda i: (-remainders[i], i))[
        : limit - sum(budgets)
    ]:
        budgets[index] += 1
    return budgets


def compute_bbox_union_area(detections: Sequence[BoxDetection]) -> float:
    """Measure clipped source-coordinate boxes without double-counting overlaps."""
    boxes = [detection["xyxy"] for detection in detections]
    edges = sorted({box[index] for box in boxes for index in (0, 2)})
    area = 0.0
    for left, right in pairwise(edges):
        intervals = sorted((y1, y2) for x1, y1, x2, y2 in boxes if x1 < right and x2 > left)
        covered = 0.0
        end = 0.0
        for start, stop in intervals:
            covered += max(0.0, stop - max(start, end))
            end = max(end, stop)
        area += (right - left) * covered
    return area
