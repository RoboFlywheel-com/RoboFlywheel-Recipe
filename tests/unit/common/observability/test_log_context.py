from __future__ import annotations

import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity
from recipe.common.observability.logging.context import (
    bind_log_context,
    current_correlation_context,
    current_failure_identity,
)
from recipe.common.observability.logging.setup import bootstrap_operational_logging


def test_bound_context_is_attached_and_restored(tmp_path: Path) -> None:
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.bound")
    outer = CorrelationContext(run_id="run-1")
    inner = CorrelationContext(run_id="run-1", stage_name="quality", attempt=1)
    failure = FailureIdentity(
        failure_category=FailureCategory.EPISODE_DATA,
        error_type="EpisodeDataError",
        failure_signature="episode_data:quality:invalid",
        failure_action=FailureAction.SKIP,
    )

    with bootstrap_operational_logging(
        log_file=log_file,
        repository_root=tmp_path,
        logger_name=logger.name,
        console_stream=io.StringIO(),
    ):
        assert current_correlation_context() is None
        with bind_log_context(outer):
            logger.info("outer")
            with bind_log_context(inner, failure=failure):
                assert current_failure_identity() == failure
                logger.warning("inner")
            assert current_correlation_context() == outer
            assert current_failure_identity() is None
            logger.info("outer again")
        logger.info("unbound")

    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [record["run_id"] for record in records] == ["run-1", "run-1", "run-1", None]
    assert records[1]["stage_name"] == "quality"
    assert records[1]["failure_signature"] == "episode_data:quality:invalid"
    assert records[2]["failure_signature"] is None


def test_explicit_log_extra_overrides_bound_context(tmp_path: Path) -> None:
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.explicit")

    with (
        bootstrap_operational_logging(
            log_file=log_file,
            repository_root=tmp_path,
            logger_name=logger.name,
            console_stream=io.StringIO(),
        ),
        bind_log_context(CorrelationContext(run_id="ambient")),
    ):
        logger.info(
            "explicit",
            extra={"correlation_context": CorrelationContext(run_id="explicit")},
        )

    assert json.loads(log_file.read_text())["run_id"] == "explicit"


def test_contextvars_do_not_mix_concurrent_thread_scopes(tmp_path: Path) -> None:
    log_file = tmp_path / "driver.jsonl"
    logger = logging.getLogger("recipe.test.concurrent")

    def emit(run_id: str) -> None:
        with bind_log_context(CorrelationContext(run_id=run_id)):
            logger.info("from %s", run_id)

    with (
        bootstrap_operational_logging(
            log_file=log_file,
            repository_root=tmp_path,
            logger_name=logger.name,
            console_stream=io.StringIO(),
        ),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        list(pool.map(emit, ("run-a", "run-b")))

    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert {(record["run_id"], record["message"]) for record in records} == {
        ("run-a", "from run-a"),
        ("run-b", "from run-b"),
    }


def test_bind_log_context_rejects_unvalidated_values() -> None:
    try:
        with bind_log_context({"run_id": "run-1"}):  # type: ignore[arg-type]
            raise AssertionError("unreachable")
    except TypeError as error:
        assert "CorrelationContext" in str(error)
