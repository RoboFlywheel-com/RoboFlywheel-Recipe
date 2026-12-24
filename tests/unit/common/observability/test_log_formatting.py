from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity
from recipe.common.observability.logging.formatting import OperationalJsonFormatter
from recipe.common.observability.logging.models import CheckpointLogFields, OperationalLogRecord


def _log_record(
    *,
    pathname: str,
    msg: str = "processed %s",
    args: tuple[object, ...] = ("batch",),
    exc_info: tuple[type[BaseException], BaseException, object] | None = None,
) -> logging.LogRecord:
    return logging.LogRecord(
        name="recipe.executor.base",
        level=logging.ERROR,
        pathname=pathname,
        lineno=42,
        msg=msg,
        args=args,
        exc_info=exc_info,
        func="execute",
    )


def test_formatter_emits_valid_flattened_json_with_monotonic_sequence(
    tmp_path: Path,
) -> None:
    formatter = OperationalJsonFormatter(
        repository_root=tmp_path,
        clock=lambda: datetime(2026, 9, 9, 10, 0, tzinfo=timezone.utc),
        monotonic_ns=lambda: 123,
    )
    record = _log_record(pathname=str(tmp_path / "recipe/executor/base.py"))
    record.event = "task.attempt_failed"
    record.component = "executor"
    record.logical_stage_name = "quality"
    record.physical_group_name = "fusion[quality+write]"
    record.operation = "snapshot_export"
    record.correlation_context = CorrelationContext(
        run_id="run-1", stage_name="quality", task_id="task-1", attempt=1
    )
    record.failure_identity = FailureIdentity(
        failure_category=FailureCategory.UNKNOWN,
        error_type="RuntimeError",
        failure_signature="unknown:quality:runtime-error",
        failure_action=FailureAction.TERMINATE,
    )

    first = json.loads(formatter.format(record))
    second = json.loads(formatter.format(_log_record(pathname=__file__)))

    assert first["sequence"] == 1
    assert second["sequence"] == 2
    assert first["observed_at"] == "2026-09-09T10:00:00.000Z"
    assert first["monotonic_ns"] == 123
    assert first["message"] == "processed batch"
    assert first["run_id"] == "run-1"
    assert first["failure_action"] == "terminate"
    assert first["logical_stage_name"] == "quality"
    assert first["physical_group_name"] == "fusion[quality+write]"
    assert first["operation"] == "snapshot_export"
    assert first["source_file"] == "recipe/executor/base.py"
    assert OperationalLogRecord.from_dict(first).to_dict() == first


def test_formatter_flattens_typed_checkpoint_fields(tmp_path: Path) -> None:
    formatter = OperationalJsonFormatter(repository_root=tmp_path)
    record = _log_record(pathname=__file__)
    record.event = "checkpoint.resume_accounted"
    record.checkpoint_fields = CheckpointLogFields(
        status="incomplete",
        lmdb_path="/checkpoints/run-1/checkpoint.mdb",
        completion_lmdb_read=True,
        total_episodes=10,
        restored_episodes=7,
        scheduled_episodes=3,
        processed_episodes=3,
    )

    payload = json.loads(formatter.format(record))

    assert payload["schema_version"] == "operational-log/v3"
    assert payload["checkpoint_status"] == "incomplete"
    assert payload["checkpoint_lmdb_path"] == "/checkpoints/run-1/checkpoint.mdb"
    assert payload["completion_lmdb_read"] is True
    assert payload["total_episodes"] == 10
    assert payload["restored_episodes"] == 7
    assert payload["scheduled_episodes"] == 3
    assert payload["processed_episodes"] == 3
    assert OperationalLogRecord.from_dict(payload).to_dict() == payload


def test_formatter_reuses_one_render_for_repeated_format_of_same_record(
    tmp_path: Path,
) -> None:
    clock_readings: list[datetime] = []

    def clock() -> datetime:
        clock_readings.append(datetime(2026, 9, 9, 10, 0, tzinfo=timezone.utc))
        return clock_readings[-1]

    formatter = OperationalJsonFormatter(
        repository_root=tmp_path,
        clock=clock,
        monotonic_ns=lambda: 123,
    )
    record = _log_record(pathname=str(tmp_path / "recipe/executor/base.py"))

    first = formatter.format(record)
    assert len(clock_readings) == 1
    second = formatter.format(record)
    following = json.loads(formatter.format(_log_record(pathname=__file__)))

    assert first == second
    assert len(clock_readings) == 2
    assert json.loads(first)["sequence"] == 1
    assert following["sequence"] == 2


def test_formatter_provides_stable_defaults_for_plain_stdlib_logs(tmp_path: Path) -> None:
    formatter = OperationalJsonFormatter(repository_root=tmp_path)
    record = _log_record(pathname="/outside/site-packages/library.py")

    payload = json.loads(formatter.format(record))

    assert payload["event"] == "log.message"
    assert payload["component"] == "executor"
    assert payload["run_id"] is None
    assert payload["source_file"] == "library.py"


def test_formatter_extracts_exception_chain_and_stack_frames(tmp_path: Path) -> None:
    formatter = OperationalJsonFormatter(repository_root=Path(__file__).parents[4])
    try:
        try:
            raise ValueError("inner")
        except ValueError as error:
            raise RuntimeError("outer") from error
    except RuntimeError:
        exc_info = sys.exc_info()

    record = _log_record(pathname=__file__, msg="failed", args=(), exc_info=exc_info)
    payload = json.loads(formatter.format(record))

    assert payload["exception_chain"] == ["RuntimeError", "ValueError"]
    assert payload["stack_frames"]
    assert payload["stack_frames"][-1]["source_file"].endswith(
        "tests/unit/common/observability/test_log_formatting.py"
    )
    assert payload["stack_frames"][-1]["project_code"] is True


def test_formatter_rejects_invalid_structured_extra(tmp_path: Path) -> None:
    formatter = OperationalJsonFormatter(repository_root=tmp_path)
    record = _log_record(pathname=__file__)
    record.correlation_context = {"run_id": "run-1"}

    with pytest.raises(TypeError, match="correlation_context"):
        formatter.format(record)


def test_formatter_requires_timezone_aware_clock(tmp_path: Path) -> None:
    formatter = OperationalJsonFormatter(
        repository_root=tmp_path,
        clock=lambda: datetime(2026, 9, 9, 10, 0),
    )

    with pytest.raises(ValueError, match="timezone-aware"):
        formatter.format(_log_record(pathname=__file__))


def test_formatter_redacts_and_explicitly_bounds_untrusted_text_and_samples(
    tmp_path: Path,
) -> None:
    formatter = OperationalJsonFormatter(
        repository_root=tmp_path,
        message_limit=80,
        traceback_limit=240,
        episode_uid_limit=40,
        max_episode_uid_samples=2,
        max_exception_chain=1,
        max_stack_frames=1,
    )

    def fail(depth: int) -> None:
        if depth:
            fail(depth - 1)
            return
        try:
            raise ValueError("token=inner-secret")
        except ValueError as error:
            raise RuntimeError("Authorization: Bearer outer-secret") from error

    try:
        fail(3)
    except RuntimeError:
        exc_info = sys.exc_info()

    record = _log_record(
        pathname=__file__,
        msg="password=message-secret " + "x" * 200,
        args=(),
        exc_info=exc_info,
    )
    record.episode_count = 5
    record.episode_uid_sample = tuple(f"episode-{index}" for index in range(5))
    payload = json.loads(formatter.format(record))

    assert "message-secret" not in payload["message"]
    assert payload["message"].endswith("[truncated original_chars=220]")
    assert len(payload["message"]) == 80
    assert "inner-secret" not in payload["traceback_excerpt"]
    assert "outer-secret" not in payload["traceback_excerpt"]
    assert "\n" in payload["traceback_excerpt"]
    assert len(payload["traceback_excerpt"]) <= 240
    assert payload["episode_uid_sample"] == ["episode-0", "episode-1"]
    assert payload["episode_uids_omitted"] == 3
    assert len(payload["exception_chain"]) == 1
    assert payload["exception_chain_omitted"] == 1
    assert len(payload["stack_frames"]) == 1
    assert payload["stack_frames_omitted"] >= 3


@pytest.mark.parametrize(
    "field_name",
    [
        "message_limit",
        "traceback_limit",
        "text_field_limit",
        "episode_uid_limit",
        "max_episode_uid_samples",
        "max_exception_chain",
        "max_stack_frames",
    ],
)
def test_formatter_rejects_non_positive_bounds(tmp_path: Path, field_name: str) -> None:
    with pytest.raises(ValueError, match=field_name):
        OperationalJsonFormatter(repository_root=tmp_path, **{field_name: 0})
