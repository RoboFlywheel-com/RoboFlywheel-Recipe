import pytest

from recipe.stage import EpisodeDataError
from recipe.stage_media import BoxDetection, allocate_sample_budgets, compute_bbox_union_area


def test_sampling_budget_respects_capacity_and_breaks_ties_in_stream_order():
    assert allocate_sample_budgets([], 2) == []
    assert allocate_sample_budgets([1, 2], 5) == [1, 2]
    assert allocate_sample_budgets([1, 3, 3], 4) == [1, 2, 1]
    assert allocate_sample_budgets([2, 4], 5) == [2, 3]
    with pytest.raises(EpisodeDataError, match="one frame per selected stream"):
        allocate_sample_budgets([2, 2], 1)
    with pytest.raises(EpisodeDataError, match="candidate frame"):
        allocate_sample_budgets([0, 2], 2)


def test_bbox_union_counts_overlapping_pixels_once():
    boxes = [
        BoxDetection(xyxy=[0, 0, 2, 2], confidence=1.0),
        BoxDetection(xyxy=[1, 1, 3, 3], confidence=0.5),
    ]
    assert compute_bbox_union_area([]) == 0.0
    assert compute_bbox_union_area([*boxes, boxes[0]]) == 7.0
