from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity
from recipe.common.observability.logging.models import (
    OPERATIONAL_LOG_SCHEMA_V2,
    OPERATIONAL_LOG_SCHEMA_VERSION,
    CheckpointLogFields,
    OperationalLogRecord,
    StackFrame,
)


def _record() -> OperationalLogRecord:
    return OperationalLogRecord(
        schema_version=OPERATIONAL_LOG_SCHEMA_VERSION,
        sequence=1,
        observed_at="2026-09-09T10:00:00.000Z",
        monotonic_ns=12,
        level="ERROR",
        logger="recipe.executor",
        event="task.attempt_failed",
        message="task failed",
        component="executor",
        correlation=CorrelationContext(
            run_id="run-1",
            stage_name="quality",
            task_id="task-1",
            attempt=2,
            flow_generation=0,
            worker_id="worker-a",
        ),
        failure=FailureIdentity(
            failure_category=FailureCategory.TRANSIENT_IO,
            error_type="TimeoutError",
            failure_signature="transient_io:quality:timeout",
            failure_action=FailureAction.RETRY,
        ),
        failure_occurrence_count=3,
        failure_suppressed_count=2,
        checkpoint=CheckpointLogFields(
            status="incomplete",
            lmdb_path="/checkpoints/run-1/checkpoint.mdb",
            completion_lmdb_read=True,
            total_episodes=5,
            restored_episodes=2,
            scheduled_episodes=3,
            processed_episodes=1,
            failure_affected_episodes=1,
            task_skipped_episodes=1,
            unresolved_episodes=0,
        ),
        pid=123,
        thread_name="MainThread",
        episode_count=2,
        episode_uid_sample=("episode-1",),
        episode_uid_digest="sha256:episodes",
        exception_chain=("TimeoutError",),
        exception_chain_omitted=1,
        traceback_excerpt="Traceback: TimeoutError",
        stack_frames=(
            StackFrame(
                source_file="recipe/executor/base.py",
                source_function="execute",
                source_line=150,
                project_code=True,
            ),
        ),
        stack_frames_omitted=2,
        episode_uids_omitted=1,
        source_module="base",
        source_function="execute",
        source_file="recipe/executor/base.py",
        source_line=150,
        runtime_code_digest="sha256:code",
    )


def test_operational_log_record_round_trip_flattens_shared_identities() -> None:
    record = _record()

    payload = record.to_dict()

    assert payload["run_id"] == "run-1"
    assert payload["attempt"] == 2
    assert payload["failure_category"] == "transient_io"
    assert payload["failure_action"] == "retry"
    assert payload["checkpoint_status"] == "incomplete"
    assert payload["restored_episodes"] == 2
    assert payload["scheduled_episodes"] == 3
    assert OperationalLogRecord.from_dict(payload) == record


def test_operational_log_record_allows_uncorrelated_non_failure_event() -> None:
    record = _record()
    payload = record.to_dict()
    for field in (
        "run_id",
        "stage_name",
        "segment_name",
        "task_id",
        "attempt",
        "flow_generation",
        "node_id",
        "worker_id",
        "actor_id",
        "failure_category",
        "error_type",
        "failure_signature",
        "failure_action",
    ):
        payload[field] = None
    payload["failure_occurrence_count"] = 0
    payload["failure_suppressed_count"] = 0

    restored = OperationalLogRecord.from_dict(payload)

    assert restored.correlation is None
    assert restored.failure is None


@pytest.mark.parametrize(
    ("field_name", "value", "error_type"),
    [
        ("sequence", 0, ValueError),
        ("sequence", True, TypeError),
        ("monotonic_ns", -1, ValueError),
        ("pid", 0, ValueError),
        ("source_line", False, TypeError),
        ("observed_at", "2026-09-09T10:00:00", ValueError),
    ],
)
def test_operational_log_record_rejects_invalid_scalar_fields(
    field_name: str,
    value: object,
    error_type: type[Exception],
) -> None:
    payload = _record().to_dict()
    payload[field_name] = value

    with pytest.raises(error_type, match=field_name):
        OperationalLogRecord.from_dict(payload)


def test_operational_log_record_requires_complete_failure_identity() -> None:
    payload = _record().to_dict()
    payload["failure_action"] = None

    with pytest.raises(ValueError, match="all present or all null"):
        OperationalLogRecord.from_dict(payload)


def test_operational_log_record_requires_run_id_for_correlation() -> None:
    payload = _record().to_dict()
    payload["run_id"] = None

    with pytest.raises(ValueError, match="run_id is required"):
        OperationalLogRecord.from_dict(payload)


def test_operational_log_record_bounds_episode_sample_by_count() -> None:
    payload = _record().to_dict()
    payload["episode_count"] = 0

    with pytest.raises(ValueError, match="must not exceed"):
        OperationalLogRecord.from_dict(payload)


def test_operational_log_record_rejects_unknown_fields() -> None:
    payload = _record().to_dict()
    payload["unexpected"] = True

    with pytest.raises(ValueError, match="unknown fields: unexpected"):
        OperationalLogRecord.from_dict(payload)


def test_operational_log_record_reads_legacy_v1_without_checkpoint_fields() -> None:
    payload = _record().to_dict()
    payload["schema_version"] = "operational-log/v1"
    for field_name in (
        "checkpoint_status",
        "checkpoint_lmdb_path",
        "completion_lmdb_read",
        "total_episodes",
        "restored_episodes",
        "scheduled_episodes",
        "processed_episodes",
        "failure_affected_episodes",
        "task_skipped_episodes",
        "unresolved_episodes",
        "logical_stage_name",
        "physical_group_name",
        "operation",
    ):
        payload.pop(field_name)

    restored = OperationalLogRecord.from_dict(payload)

    assert restored.schema_version == "operational-log/v1"
    assert restored.checkpoint is None
    assert restored.to_dict() == payload


def test_operational_log_record_reads_legacy_v2_with_checkpoint_fields() -> None:
    payload = _record().to_dict()
    payload["schema_version"] = OPERATIONAL_LOG_SCHEMA_V2
    for field_name in ("logical_stage_name", "physical_group_name", "operation"):
        payload.pop(field_name)

    restored = OperationalLogRecord.from_dict(payload)

    assert restored.schema_version == OPERATIONAL_LOG_SCHEMA_V2
    assert restored.checkpoint is not None
    assert restored.to_dict() == payload


@pytest.mark.parametrize(
    "changes",
    [
        {"restored_episodes": 3, "scheduled_episodes": 3},
        {"processed_episodes": 4},
        {"checkpoint_status": "unknown"},
    ],
)
def test_operational_log_record_rejects_invalid_checkpoint_accounting(
    changes: dict[str, object],
) -> None:
    payload = _record().to_dict()
    payload.update(changes)

    with pytest.raises(ValueError):
        OperationalLogRecord.from_dict(payload)


def test_stack_frame_and_log_record_are_immutable() -> None:
    frame = _record().stack_frames[0]
    record = _record()

    with pytest.raises(FrozenInstanceError):
        frame.source_line = 1
    with pytest.raises(FrozenInstanceError):
        record.sequence = 2


def test_operational_log_record_validates_visible_omission_counts() -> None:
    payload = _record().to_dict()
    payload["stack_frames_omitted"] = -1

    with pytest.raises(ValueError, match="stack_frames_omitted"):
        OperationalLogRecord.from_dict(payload)

    payload = _record().to_dict()
    payload["episode_count"] = None
    payload["episode_uid_sample"] = []

    with pytest.raises(ValueError, match="episode_uids_omitted requires episode_count"):
        OperationalLogRecord.from_dict(payload)


def test_operational_log_record_requires_consistent_failure_counters() -> None:
    payload = _record().to_dict()
    payload["failure_occurrence_count"] = 0

    with pytest.raises(ValueError, match="must be positive for a failure"):
        OperationalLogRecord.from_dict(payload)

    payload = _record().to_dict()
    payload["failure_suppressed_count"] = 3

    with pytest.raises(ValueError, match="less than failure_occurrence_count"):
        OperationalLogRecord.from_dict(payload)
