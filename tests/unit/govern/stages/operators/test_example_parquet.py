from __future__ import annotations

import hashlib
import json
from typing import Any

from tests.stage_fixtures.example_parquet import ExampleParquetOperator

from recipe.common.core import (
    Episode,
    EpisodeActivity,
    EpisodeFields,
    EpisodeFieldsRequest,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
    SourceRef,
)


class CountingFieldsLoader:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[EpisodeFieldsRequest] = []

    def load_fields(self, request: EpisodeFieldsRequest) -> dict[str, Any]:
        self.calls.append(request)
        return self.payload


def _episode(
    payload: dict[str, Any], *, frame_count: int = 2
) -> tuple[Episode, CountingFieldsLoader]:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///datasets/example",
        episode_key="0",
        source_order=0,
        data_path="data/chunk-000/episode_000000.parquet",
    )
    ref = EpisodeRef.from_source(source_ref, frame_count=frame_count)
    loader = CountingFieldsLoader(payload)
    fields = EpisodeFields.lazy(
        loader=loader,
        request=EpisodeFieldsRequest(
            data_key=source_ref.data_path or "",
            columns=tuple(payload),
            field_map={name: name for name in payload},
            expected_frame_count=frame_count,
            episode_uid=ref.episode_uid,
        ),
    )
    return Episode(ref=ref, fields=fields), loader


def test_operator_materializes_fields_once_and_records_content_summary() -> None:
    action = [[0.1, 0.2], [0.3, 0.4]]
    episode, loader = _episode(
        {
            "observation.state": [[1.0, 2.0], [3.0, 4.0]],
            "action": action,
        }
    )

    operator = ExampleParquetOperator()
    operator.process(EpisodeTask.from_episodes([episode]))

    assert len(loader.calls) == 1
    assert episode.fields.is_materialized is True
    assert episode.fields.is_promoted is False
    summary = episode.metadata[ExampleParquetOperator.METADATA_KEY]
    assert summary["materialized_before"] is False
    assert summary["materialized_after"] is True
    assert summary["data_path"] == "data/chunk-000/episode_000000.parquet"
    assert summary["row_count"] == 2
    assert summary["column_count"] == 2
    assert summary["columns"]["action"]["first"] == [0.1, 0.2]
    assert summary["columns"]["action"]["last"] == [0.3, 0.4]
    canonical_action = json.dumps(action, separators=(",", ":"), sort_keys=True)
    assert (
        summary["columns"]["action"]["sha256"]
        == hashlib.sha256(canonical_action.encode("utf-8")).hexdigest()
    )
    assert json.loads(episode.governance[-1].message or "") == summary
    assert episode.governance[-1].outcome is GovernanceOutcome.PASSED
    assert operator.fusion_barrier is True
    assert operator.properties.has_side_effects is True


def test_operator_marks_empty_fields_as_episode_failure() -> None:
    episode, loader = _episode({})

    ExampleParquetOperator().process(EpisodeTask.from_episodes([episode]))

    assert len(loader.calls) == 1
    assert episode.activity is EpisodeActivity.INACTIVE
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert episode.governance[-1].message == "episode does not contain any projected Parquet fields"


def test_operator_marks_inconsistent_column_lengths_as_episode_failure() -> None:
    episode, _ = _episode({"action": [[0.1], [0.2]], "index": [0]})

    ExampleParquetOperator().process(EpisodeTask.from_episodes([episode]))

    assert episode.activity is EpisodeActivity.INACTIVE
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert "contains 1 rows, expected 2" in (episode.governance[-1].message or "")
