from __future__ import annotations

from typing import Any

import pytest

from recipe.common.core import DatasetManifest
from recipe.govern.governance.annotation import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
    EpisodeViewRef,
    annotation_track,
    query_caption,
    query_episode_annotations,
    query_segment,
    query_tagging,
    rows_from_derivations,
)

DATASET_URI = "file:///dataset"
PARENT_UID = "episode-0000"
FRAME_COUNT = 20


def _manifest() -> DatasetManifest:
    return DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=DATASET_URI,
        episode_index_uri=DATASET_URI,
    )


def _producer(name: str) -> DerivationProducer:
    return DerivationProducer.from_parameters(name=name, version="1", parameters={"name": name})


def _spec(
    child_key: str,
    *,
    track_kind: str,
    track_name: str,
    start: int,
    end: int,
    **annotation: Any,
) -> DerivedEpisodeSpec:
    return DerivedEpisodeSpec(
        child_key=child_key,
        order=0,
        view_ref=(EpisodeViewRef(PARENT_UID, start, end) if track_kind == "segment" else None),
        field_patch={},
        metadata_patch={
            "annotation": {
                "track": {"kind": track_kind, "name": track_name},
                "time_ref": {"type": "frame"},
                "fps": 10,
                "num_frames": FRAME_COUNT,
                "source_range": {"start": start, "end": end - 1},
                **annotation,
            }
        },
        media_patch={},
    )


def _derivation(producer_name: str, *children: DerivedEpisodeSpec) -> EpisodeDerivation:
    return EpisodeDerivation(
        parent_episode_uid=PARENT_UID,
        parent_episode_index=0,
        dataset_uri=DATASET_URI,
        producer=_producer(producer_name),
        result=DerivationResult(children=tuple(children)),
    )


def _rows() -> tuple[Any, ...]:
    derivations = (
        _derivation(
            "subtask_annotation",
            _spec(
                "subtask:00000000-00000010",
                track_kind="segment",
                track_name="subtask",
                start=0,
                end=10,
                label={"zh": "抓取物体", "en": "grasp object"},
                subaction="grasp",
            ),
            _spec(
                "subtask:00000010-00000020",
                track_kind="segment",
                track_name="subtask",
                start=10,
                end=20,
                label={"zh": "移动物体", "en": "transport object"},
                subaction="transport",
            ),
        ),
        _derivation(
            "video_caption",
            _spec(
                "caption",
                track_kind="episode",
                track_name="caption",
                start=0,
                end=FRAME_COUNT,
                label={"zh": "整个视频", "en": "the whole video"},
                raw_output="{}",
            ),
        ),
        _derivation(
            "episode_tagging",
            _spec(
                "tagging",
                track_kind="episode",
                track_name="tagging",
                start=0,
                end=FRAME_COUNT,
                tags={
                    "action": ["翻转（Flip）"],
                    "environment": ["厨房"],
                    "object": {"physical": ["刚体"], "functional": [], "difficulty": []},
                },
                raw_output="{}",
            ),
        ),
    )
    return rows_from_derivations(_manifest(), derivations)


def test_frame_query_returns_the_covering_subtask_segment() -> None:
    rows = _rows()

    early = query_episode_annotations(rows, parent_episode_uid=PARENT_UID, frame=5)
    late = query_episode_annotations(rows, parent_episode_uid=PARENT_UID, frame=15)

    assert [match.track_name for match in early] == ["subtask"]
    assert early[0].label == {"zh": "抓取物体", "en": "grasp object"}
    assert [match.row.child_key for match in early] == ["subtask:00000000-00000010"]
    assert late[0].label == {"zh": "移动物体", "en": "transport object"}
    assert late[0].metadata["subaction"] == "transport"


def test_frame_outside_every_segment_returns_no_match() -> None:
    assert query_episode_annotations(_rows(), parent_episode_uid=PARENT_UID, frame=20) == ()
    assert query_segment(_rows(), parent_episode_uid=PARENT_UID, frame=20) is None


def test_query_without_frame_returns_the_whole_video_caption() -> None:
    rows = _rows()

    assert [
        match.track_name for match in query_episode_annotations(rows, parent_episode_uid=PARENT_UID)
    ] == ["caption"]
    caption = query_caption(rows, parent_episode_uid=PARENT_UID)
    assert caption is not None
    assert caption.track_kind == "episode"
    assert caption.label == {"zh": "整个视频", "en": "the whole video"}
    assert (caption.row.sample_start, caption.row.sample_end) == (None, None)
    assert caption.metadata["source_range"] == {"start": 0, "end": FRAME_COUNT - 1}


def test_tagging_is_queryable_by_its_track() -> None:
    rows = _rows()

    tagged = query_tagging(rows, parent_episode_uid=PARENT_UID)
    assert tagged is not None
    assert tagged.track_name == "tagging"
    assert tagged.tags["action"] == ["翻转（Flip）"]
    assert tagged.tags["object"]["physical"] == ["刚体"]
    explicit = query_episode_annotations(rows, parent_episode_uid=PARENT_UID, track="tagging")
    assert [match.row.child_key for match in explicit] == ["tagging"]


def test_track_kind_is_exposed_for_each_row() -> None:
    rows = _rows()

    assert {(annotation_track(row)) for row in rows} == {
        ("segment", "subtask"),
        ("episode", "caption"),
        ("episode", "tagging"),
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"parent_episode_uid": ""}, "parent_episode_uid"),
        ({"parent_episode_uid": PARENT_UID, "frame": -1}, "frame"),
        ({"parent_episode_uid": PARENT_UID, "frame": True}, "frame"),
        ({"parent_episode_uid": PARENT_UID, "track": ""}, "track"),
    ],
)
def test_query_rejects_invalid_arguments(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        query_episode_annotations(_rows(), **kwargs)  # type: ignore[arg-type]
