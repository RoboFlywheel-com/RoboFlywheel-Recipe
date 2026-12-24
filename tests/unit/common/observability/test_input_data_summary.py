from __future__ import annotations

import logging
from pathlib import Path

import pytest

from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.status.input_data import (
    InputDataSummary,
    InputRootDataSummary,
    load_input_data_summary,
    log_input_data_summary,
)


def test_summary_logs_each_root_and_total_with_unknown_duration(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    summary = InputDataSummary(
        (
            InputRootDataSummary("file:///known", 2, 4, 7200.0),
            InputRootDataSummary("file:///partial", 3, 6, 12.5, 1),
        )
    )
    write_json_object_atomic(tmp_path / "input-data-summary.json", summary.to_dict())

    restored = load_input_data_summary(tmp_path)
    with caplog.at_level(logging.INFO):
        log_input_data_summary(logging.getLogger(__name__), restored, run_id="govern-test")

    assert restored == summary
    records = [record for record in caplog.records if hasattr(record, "event")]
    assert [record.event for record in records] == [
        "run.input_data.root",
        "run.input_data.root",
        "run.input_data.total",
    ]
    assert "data_duration_hours=2.000000" in records[0].message
    assert "data_duration_seconds=unknown" in records[1].message
    assert "known_duration_seconds=7212.500 unknown_duration_datasets=1" in records[2].message
    assert all("run_id=govern-test" in record.message for record in records)


def test_legacy_run_without_summary_is_explicitly_unknown(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert load_input_data_summary(tmp_path) is None
    with caplog.at_level(logging.INFO):
        log_input_data_summary(logging.getLogger(__name__), None, run_id="old")
    assert "duration unavailable" in caplog.text


@pytest.mark.parametrize("duration", [-1.0, float("nan"), float("inf"), True])
def test_summary_rejects_invalid_persisted_duration(duration: float) -> None:
    raw = InputDataSummary((InputRootDataSummary("file:///source", 1, 1, 1.0),)).to_dict()
    raw["roots"][0]["known_duration_seconds"] = duration
    with pytest.raises(ValueError, match="finite and non-negative"):
        InputDataSummary.from_dict(raw)
