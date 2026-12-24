from __future__ import annotations

import json

import pytest

from recipe.common.core import Episode, EpisodeRef, SourceRef
from recipe.govern.governance.annotation import (
    AnnotationSegment,
    AnnotationTrack,
    DerivationResult,
    EpisodeAnnotation,
)

EXAMPLE = {
    "episode_index": 0,
    "fps": 30,
    "num_frames": 4837,
    "time_ref": {"type": "frame"},
    "tracks": [
        {
            "name": "subtask",
            "kind": "segment",
            "segments": [
                {
                    "label": {"cn": None, "en": "xxxxx."},
                    "start": 0,
                    "end": 2604,
                },
                {
                    "label": {"cn": "锟斤拷烫烫烫", "en": "xxxxxx."},
                    "start": 2604,
                    "end": 4836,
                },
            ],
        }
    ],
}


def _parent(*, source_order: int = 0, frame_count: int | None = 4837) -> Episode:
    return Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri="file:///datasets/example",
                episode_key=str(source_order),
                source_order=source_order,
            ),
            frame_count=frame_count,
        )
    )


def test_compact_annotation_example_round_trips_deterministically() -> None:
    annotation = EpisodeAnnotation.from_dict(EXAMPLE)

    assert annotation.to_dict() == EXAMPLE
    assert EpisodeAnnotation.from_json(annotation.to_json()) == annotation
    assert annotation.segment_count == 2
    assert "锟斤拷烫烫烫" in annotation.to_json()
    assert annotation.to_json() == json.dumps(
        EXAMPLE,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def test_annotation_normalizes_inclusive_end_to_half_open_derivation_view() -> None:
    parent = _parent()
    result = DerivationResult.from_annotation(parent, EpisodeAnnotation.from_dict(EXAMPLE))

    assert [child.order for child in result.children] == [0, 1]
    assert result.children[0].view_ref is not None
    assert result.children[0].view_ref.sample_start == 0
    assert result.children[0].view_ref.sample_end == 2605
    assert result.children[1].view_ref is not None
    assert result.children[1].view_ref.sample_start == 2604
    assert result.children[1].view_ref.sample_end == 4837
    assert result.children[0].child_key.startswith("subtask:")
    assert result.children[0].payload["metadata_patch"] == {
        "annotation": {
            "fps": 30,
            "label": {"cn": None, "en": "xxxxx."},
            "num_frames": 4837,
            "source_range": {"end": 2604, "start": 0},
            "time_ref": {"type": "frame"},
            "track": {"kind": "segment", "name": "subtask"},
        }
    }


def test_annotation_explicit_segment_key_is_preserved() -> None:
    annotation = EpisodeAnnotation(
        episode_index=0,
        fps=30,
        num_frames=10,
        tracks=(
            AnnotationTrack(
                name="subtask",
                kind="segment",
                segments=(
                    AnnotationSegment(
                        key="open-drawer",
                        label={"en": "Open the drawer."},
                        start=0,
                        end=9,
                    ),
                ),
            ),
        ),
    )

    result = DerivationResult.from_annotation(_parent(frame_count=10), annotation)

    assert result.children[0].child_key == "open-drawer"


def test_identical_segments_without_explicit_keys_are_rejected_as_ambiguous() -> None:
    segment = AnnotationSegment(label={"en": "same"}, start=0, end=9)
    annotation = EpisodeAnnotation(
        episode_index=0,
        fps=30,
        num_frames=10,
        tracks=(
            AnnotationTrack(
                name="subtask",
                kind="segment",
                segments=(segment, segment),
            ),
        ),
    )

    with pytest.raises(ValueError, match="child_key must be unique"):
        DerivationResult.from_annotation(_parent(frame_count=10), annotation)


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda raw: raw["time_ref"].update(type="second"), "time_ref.type"),
        (lambda raw: raw["tracks"][0]["segments"][0].update(end=4837), "num_frames"),
        (lambda raw: raw.update(extra=True), "unknown fields"),
    ],
)
def test_annotation_rejects_invalid_or_ambiguous_input(mutator: object, message: str) -> None:
    raw = json.loads(json.dumps(EXAMPLE, ensure_ascii=False))
    assert callable(mutator)
    mutator(raw)

    with pytest.raises(ValueError, match=message):
        EpisodeAnnotation.from_dict(raw)


def test_annotation_identity_must_match_parent() -> None:
    annotation = EpisodeAnnotation.from_dict(EXAMPLE)

    with pytest.raises(ValueError, match="episode_index"):
        DerivationResult.from_annotation(_parent(source_order=1), annotation)

    with pytest.raises(ValueError, match="num_frames"):
        DerivationResult.from_annotation(_parent(frame_count=10), annotation)


def test_zero_segment_annotation_requires_an_explicit_empty_reason() -> None:
    annotation = EpisodeAnnotation(
        episode_index=0,
        fps=30,
        num_frames=10,
        tracks=(),
    )

    with pytest.raises(ValueError, match="empty_reason"):
        DerivationResult.from_annotation(_parent(frame_count=10), annotation)

    result = DerivationResult.from_annotation(
        _parent(frame_count=10),
        annotation,
        empty_reason="no subtask segment detected",
    )
    assert result.children == ()
    assert result.empty_reason == "no subtask segment detected"
