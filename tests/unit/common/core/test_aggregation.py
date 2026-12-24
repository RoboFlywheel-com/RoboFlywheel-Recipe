from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from recipe.common.core import (
    AggregateEpisodeRecord,
    ContractError,
    DatasetAggregateTask,
    DatasetManifest,
    Episode,
    EpisodeRef,
    SourceRef,
)
from recipe.govern.stages.aggregates import DatasetAggregateStage


def _record(*, uid: str = "ep-1", order: int = 1) -> AggregateEpisodeRecord:
    return AggregateEpisodeRecord.from_dict(
        {
            "activity": "active",
            "episode_uid": uid,
            "fps": 30.0,
            "frame_count": 10,
            "operator_results": {"quality": {"score": 0.9}},
            "source_ref": {
                "data_path": None,
                "dataset_uri": "file:///dataset",
                "episode_key": uid,
                "format_name": "lerobot_v21",
                "source_order": order,
            },
            "source_to_episode_fields": {"task": "task_description"},
            "task_description": "pick cube",
            "terminal_outcome": "passed",
        }
    )


def test_aggregate_episode_record_round_trips_episode_metadata() -> None:
    episode = Episode(
        ref=EpisodeRef(
            episode_uid="ep-1",
            source_ref=SourceRef("lerobot_v21", "file:///dataset", "one", 1),
        ),
        metadata={
            "frame_count": 10,
            "fps": 30,
            "task_description": "pick cube",
            "source_to_episode_fields": {"task": "task_description"},
            "operator_results": {"quality": {"score": 0.9}},
        },
    )

    record = AggregateEpisodeRecord.from_episode(episode)
    restored = AggregateEpisodeRecord.from_dict(record.to_dict())

    assert restored == record
    payload = record.to_dict()
    payload["operator_results"]["quality"]["score"] = 0.1  # type: ignore[index]
    assert record.operator_results["quality"]["score"] == 0.9


def test_aggregate_episode_record_normalizes_missing_task_description() -> None:
    episode = Episode(
        ref=EpisodeRef(
            episode_uid="ep-1",
            source_ref=SourceRef("lerobot_v21", "file:///dataset", "one", 1),
        ),
        metadata={"frame_count": 10, "fps": 30},
    )

    record = AggregateEpisodeRecord.from_episode(episode)
    from_null = AggregateEpisodeRecord.from_dict({**record.to_dict(), "task_description": None})

    assert record.task_description == ""
    assert record.to_dict()["task_description"] == ""
    assert AggregateEpisodeRecord.from_dict(record.to_dict()) == record
    assert from_null == record
    with pytest.raises(ContractError, match="task_description"):
        AggregateEpisodeRecord.from_dict({**record.to_dict(), "task_description": 1})


def test_aggregate_episode_record_rejects_explicit_empty_data_path() -> None:
    raw = _record().to_dict()
    raw["source_ref"]["data_path"] = ""  # type: ignore[index]

    with pytest.raises(ContractError, match="source_ref.data_path"):
        AggregateEpisodeRecord.from_dict(raw)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("frame_count", True, "frame_count"),
        ("frame_count", -1, "frame_count"),
        ("fps", True, "fps"),
        ("fps", float("nan"), "fps"),
        ("operator_results", {"bad": float("nan")}, "operator_results"),
    ],
)
def test_aggregate_episode_record_rejects_invalid_boundary_values(
    field: str, value: object, message: str
) -> None:
    raw = _record().to_dict()
    raw[field] = value

    with pytest.raises(ContractError, match=message):
        AggregateEpisodeRecord.from_dict(raw)


def test_dataset_aggregate_task_sorts_records_and_copies_results() -> None:
    manifest = DatasetManifest("lerobot_v21", "file:///dataset", "file:///dataset/meta/episodes")
    task = DatasetAggregateTask(
        manifest=manifest,
        episodes=(_record(uid="ep-2", order=2), _record(uid="ep-1", order=1)),
    )

    updated = task.with_operator_result("summary", {"count": 2})

    assert [record.episode_uid for record in task.episodes] == ["ep-1", "ep-2"]
    assert updated.operator_results == {"summary": {"count": 2}}
    with pytest.raises(ContractError, match="duplicate"):
        updated.with_operator_result("summary", {})


def test_aggregate_records_do_not_expose_mutable_result_mappings() -> None:
    record = _record()
    task = DatasetAggregateTask(
        manifest=DatasetManifest("lerobot_v21", "file:///dataset", "file:///dataset/meta/episodes"),
        episodes=(record,),
    ).with_operator_result("summary", {"counts": [1]})

    with pytest.raises(TypeError):
        record.source_to_episode_fields["mutated"] = "value"
    with pytest.raises(TypeError):
        record.operator_results["mutated"] = True
    with pytest.raises(TypeError):
        record.operator_results["quality"]["score"] = 0.1
    with pytest.raises(AttributeError):
        task.operator_results["summary"]["counts"].append(2)


@pytest.mark.parametrize(
    "episodes",
    [
        (_record(), _record()),
        (_record(order=1), _record(uid="ep-2", order=1)),
        (
            _record(),
            AggregateEpisodeRecord.from_dict(
                {
                    **_record(uid="ep-2", order=2).to_dict(),
                    "source_ref": {
                        **_record(uid="ep-2", order=2).to_dict()["source_ref"],
                        "dataset_uri": "file:///other",
                    },
                }
            ),
        ),
    ],
)
def test_dataset_aggregate_task_rejects_invalid_episode_set(
    episodes: tuple[AggregateEpisodeRecord, ...],
) -> None:
    manifest = DatasetManifest("lerobot_v21", "file:///dataset", "file:///dataset/meta/episodes")

    with pytest.raises(ContractError):
        DatasetAggregateTask(manifest=manifest, episodes=episodes)


class _Aggregate(DatasetAggregateStage):
    def aggregate(self, task: DatasetAggregateTask) -> Mapping[str, Any]:
        return {"count": len(task.episodes)}


def test_dataset_aggregate_stage_records_mapping_result() -> None:
    task = DatasetAggregateTask(
        manifest=DatasetManifest("lerobot_v21", "file:///dataset", "file:///dataset/meta/episodes"),
        episodes=(_record(),),
    )

    result = _Aggregate(name="summary").process(task)

    assert result.operator_results == {"summary": {"count": 1}}
