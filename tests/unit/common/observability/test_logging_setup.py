from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest

from recipe.common.observability.common.context import CorrelationContext
from recipe.common.observability.logging.models import OperationalLogRecord
from recipe.common.observability.logging.setup import bootstrap_operational_logging


def test_bootstrap_writes_console_and_driver_jsonl(tmp_path: Path) -> None:
    output = io.StringIO()
    log_file = tmp_path / "run" / "logs" / "driver.jsonl"
    logger = logging.getLogger("recipe.test.bootstrap")

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=output,
    ):
        logger.info(
            "started %s",
            "stage",
            extra={
                "event": "stage.started",
                "component": "runtime",
                "correlation_context": CorrelationContext(run_id="run-1", stage_name="quality"),
            },
        )

    console = output.getvalue()
    assert "INFO recipe.test.bootstrap stage.started" in console
    assert "run_id=run-1" in console
    assert "stage=quality" in console
    payload = json.loads(log_file.read_text(encoding="utf-8"))
    assert payload["event"] == "stage.started"
    assert payload["message"] == "started stage"
    assert OperationalLogRecord.from_dict(payload).to_dict() == payload


def test_bootstrap_honors_independent_console_and_file_levels(tmp_path: Path) -> None:
    output = io.StringIO()
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.levels")

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=output,
        console_level=logging.WARNING,
        file_level=logging.DEBUG,
    ):
        logger.debug("detail")
        logger.warning("attention")

    assert "detail" not in output.getvalue()
    assert "attention" in output.getvalue()
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [record["message"] for record in records] == ["detail", "attention"]


def test_driver_log_sequences_stay_contiguous_for_every_record(tmp_path: Path) -> None:
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.sequence")

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
    ):
        for index in range(5):
            logger.info("record-%d", index)

    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [record["sequence"] for record in records] == [1, 2, 3, 4, 5]


def test_session_restores_logger_without_mutating_root(tmp_path: Path) -> None:
    root = logging.getLogger()
    root_state = (root.level, tuple(root.handlers), root.propagate)
    logger = logging.getLogger("recipe.test.restore")
    logger.setLevel(logging.ERROR)
    logger.propagate = True
    existing = logging.NullHandler()
    logger.addHandler(existing)

    session = bootstrap_operational_logging(
        log_file=tmp_path / "driver.jsonl",
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
    )
    assert existing in logger.handlers
    assert all(handler in logger.handlers for handler in session.handlers)

    session.close()
    session.close()

    assert logger.level == logging.ERROR
    assert logger.propagate is True
    assert logger.handlers == [existing]
    assert (root.level, tuple(root.handlers), root.propagate) == root_state
    logger.removeHandler(existing)


def test_bootstrap_preserves_existing_propagation_during_session(tmp_path: Path) -> None:
    logger = logging.getLogger("recipe.test.propagation")
    logger.propagate = True
    captured: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record)

    root = logging.getLogger()
    handler = _CaptureHandler()
    root.addHandler(handler)
    try:
        with bootstrap_operational_logging(
            log_file=tmp_path / "driver.jsonl",
            repository_root=tmp_path,
            logger_name=logger.name,
            console_stream=io.StringIO(),
        ):
            assert logger.propagate is True
            logger.error("visible to embedding logger")
    finally:
        root.removeHandler(handler)

    assert [record.getMessage() for record in captured] == ["visible to embedding logger"]


def test_bootstrap_accepts_empty_human_message(tmp_path: Path) -> None:
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.empty-message")

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
    ):
        logger.info("", extra={"event": "run.heartbeat"})

    payload = json.loads(log_file.read_text(encoding="utf-8"))
    assert payload["message"] == ""


def test_bootstrap_defers_run_directory_creation_until_first_record(tmp_path: Path) -> None:
    log_file = tmp_path / "run" / "logs" / "driver.jsonl"
    session = bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name="recipe.test.deferred",
        console_stream=io.StringIO(),
    )

    assert not log_file.parent.exists()

    logging.getLogger("recipe.test.deferred").info("started")
    session.close()

    assert log_file.is_file()


def test_run_filter_keeps_concurrent_run_files_isolated(tmp_path: Path) -> None:
    logger = logging.getLogger("recipe.test.concurrent")
    first_file = tmp_path / "first.jsonl"
    second_file = tmp_path / "second.jsonl"

    with (
        bootstrap_operational_logging(
            log_file=first_file,
            repository_root=tmp_path,
            logger_name=logger.name,
            console_stream=io.StringIO(),
            run_id="run-1",
        ),
        bootstrap_operational_logging(
            log_file=second_file,
            repository_root=tmp_path,
            logger_name=logger.name,
            console_stream=io.StringIO(),
            run_id="run-2",
        ),
    ):
        logger.info(
            "first",
            extra={"correlation_context": CorrelationContext(run_id="run-1")},
        )
        logger.info(
            "second",
            extra={"correlation_context": CorrelationContext(run_id="run-2")},
        )

    assert json.loads(first_file.read_text(encoding="utf-8"))["message"] == "first"
    assert json.loads(second_file.read_text(encoding="utf-8"))["message"] == "second"


def test_driver_log_rotates_by_bytes_and_retains_fixed_backups(tmp_path: Path) -> None:
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.rotation")

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
        max_bytes=500,
        backup_count=2,
    ):
        for index in range(12):
            logger.info("record-%02d-%s", index, "x" * 80)

    rotated = sorted(tmp_path.glob("driver.jsonl.*"))
    assert log_file.is_file()
    assert [path.name for path in rotated] == ["driver.jsonl.1", "driver.jsonl.2"]
    assert all(path.stat().st_size > 0 for path in (log_file, *rotated))

    ordered = [tmp_path / "driver.jsonl.2", tmp_path / "driver.jsonl.1", log_file]
    sequences = [
        json.loads(line)["sequence"]
        for path in ordered
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert sequences == list(range(sequences[0], sequences[0] + len(sequences)))
    assert sequences[-1] == 12


def test_bootstrap_rejects_invalid_rotation_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_bytes must be positive"):
        bootstrap_operational_logging(
            log_file=tmp_path / "driver.jsonl",
            repository_root=tmp_path,
            max_bytes=0,
        )
    with pytest.raises(ValueError, match="backup_count must be non-negative"):
        bootstrap_operational_logging(
            log_file=tmp_path / "driver.jsonl",
            repository_root=tmp_path,
            backup_count=-1,
        )


def test_bootstrap_suppresses_repeated_failures_and_flushes_visible_summary(
    tmp_path: Path,
) -> None:
    from recipe.common.core.errors import FailureAction, FailureCategory
    from recipe.common.observability.common.context import FailureIdentity

    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.rate-limit")
    extra = {
        "event": "task.retry_scheduled",
        "correlation_context": CorrelationContext(run_id="run-1", task_id="task-1"),
        "failure_identity": FailureIdentity(
            failure_category=FailureCategory.TRANSIENT_IO,
            error_type="TimeoutError",
            failure_signature="transient_io:read:timeout",
            failure_action=FailureAction.RETRY,
        ),
    }

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
        run_id="run-1",
        failure_rate_limit_window_seconds=60,
    ):
        logger.warning("retry", extra=extra)
        logger.warning("retry", extra=extra)
        logger.warning("retry", extra=extra)

    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [record["event"] for record in records] == [
        "task.retry_scheduled",
        "failure.repeat_summary",
    ]
    assert records[0]["failure_occurrence_count"] == 1
    assert records[1]["failure_occurrence_count"] == 3
    assert records[1]["failure_suppressed_count"] == 2


def test_bootstrap_rejects_invalid_failure_rate_limit_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="failure_rate_limit_window_seconds"):
        bootstrap_operational_logging(
            log_file=tmp_path / "driver.jsonl",
            repository_root=tmp_path,
            failure_rate_limit_window_seconds=0,
        )


def test_file_write_failure_is_reported_once_counted_and_does_not_raise(
    tmp_path: Path,
) -> None:
    blocked_parent = tmp_path / "not-a-directory"
    blocked_parent.write_text("blocked", encoding="utf-8")
    error_output = io.StringIO()
    degraded = []
    logger = logging.getLogger("recipe.test.write-degradation")

    session = bootstrap_operational_logging(
        log_file=blocked_parent / "driver.jsonl",
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
        error_stream=error_output,
        on_degraded=degraded.append,
    )
    with session:
        logger.info("first")
        logger.info("second")

    assert session.health.degraded
    assert session.health.dropped_records == 2
    assert session.health.first_error_type == "FileExistsError"
    assert error_output.getvalue().count("operational logging degraded") == 1
    assert len(degraded) == 1
