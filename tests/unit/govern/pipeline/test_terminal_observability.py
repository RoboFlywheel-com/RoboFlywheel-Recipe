"""Operator-level episode.mark_failed must surface in run-level errors/status."""

from __future__ import annotations

from pathlib import Path

from recipe.common.core.models import EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.storage import load_error_records, load_status_snapshot
from recipe.common.observability.status.models import RunHealth
from recipe.govern.governance.schema import (
    GovernanceEpisodeState,
    GovernanceErrorSummary,
    GovernanceFileIdentity,
    GovernanceRow,
    GovernanceStageRecord,
)
from recipe.govern.observability.observer import RunStatusObserver
from recipe.govern.pipeline.runtime import _observe_terminal_item
from recipe.govern.stages.writers.governance import GovernanceTaskResult


def _paths(tmp_path: Path) -> RunControlPaths:
    logs_directory = tmp_path / "logs"
    return RunControlPaths(
        directory=tmp_path,
        status_file=tmp_path / "status.json",
        errors_file=tmp_path / "errors.jsonl",
        logs_directory=logs_directory,
        driver_log_file=logs_directory / "driver.jsonl",
        log_manifest_file=logs_directory / "manifest.json",
    )


def _identity() -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        run_id="run-1",
        dataset_id="dataset",
        dataset_uri="oss://bucket/dataset",
        format_name="lerobot",
        source_dataset_fingerprint="a" * 64,
        governance_plan_fingerprint="b" * 64,
    )


def _row(
    source_order: int,
    records: tuple[GovernanceStageRecord, ...],
    *,
    failed: bool = True,
) -> GovernanceRow:
    source_ref = SourceRef(
        format_name="lerobot",
        dataset_uri="oss://bucket/dataset",
        episode_key=f"episode_{source_order}",
        source_order=source_order,
    )
    return GovernanceRow(
        identity=_identity(),
        episode_uid=EpisodeRef.from_source(source_ref).episode_uid,
        source_ref=source_ref,
        episode_state=GovernanceEpisodeState.FAILED if failed else GovernanceEpisodeState.ACTIVE,
        records=records,
        error=(
            GovernanceErrorSummary(
                code="operator_failure",
                message="vipe infer failed: exit 1",
                stage_name="vipe_camera_pose",
            )
            if failed
            else None
        ),
    )


def _result(rows: tuple[GovernanceRow, ...]) -> GovernanceTaskResult:
    return GovernanceTaskResult(
        dataset_uri="oss://bucket/dataset",
        task_id="task-1",
        rows=rows,
    )


def test_terminal_observation_surfaces_operator_mark_failed_records(tmp_path: Path) -> None:
    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0)
    observer.start()
    observer.set_total(2)
    rows = (
        _row(
            0,
            (
                GovernanceStageRecord(
                    stage_index=3,
                    stage_name="vipe_camera_pose",
                    outcome=GovernanceOutcome.FAILED,
                    message="vipe infer failed: exit 1",
                ),
            ),
        ),
        _row(
            1,
            (
                GovernanceStageRecord(
                    stage_index=3,
                    stage_name="vipe_camera_pose",
                    outcome=GovernanceOutcome.FAILED,
                    message="vipe infer failed: exit 1",
                ),
                GovernanceStageRecord(
                    stage_index=4,
                    stage_name="dynhamer_hand_pose",
                    outcome=GovernanceOutcome.SKIPPED,
                    message="episode is inactive",
                ),
            ),
        ),
    )

    _observe_terminal_item(observer, _result(rows))

    records = load_error_records(tmp_path / "errors.jsonl")
    assert len(records) == 1
    record = records[0]
    assert record.stage_name == "vipe_camera_pose"
    assert record.episode_count == 2
    assert record.episode_uids == tuple(row.episode_uid for row in rows)
    assert record.action == "skip"
    assert "vipe infer failed" in record.message

    snapshot = load_status_snapshot(tmp_path / "status.json")
    assert snapshot.health is RunHealth.DEGRADED
    # 失败集已写进治理产物，按 processed 计数；不得双重计入 failure_affected。
    assert snapshot.progress.processed_episodes == 2
    assert snapshot.progress.failure_affected_episodes == 0


def test_terminal_observation_ignores_passed_and_skipped_records(tmp_path: Path) -> None:
    observer = RunStatusObserver("run-1", _paths(tmp_path), refresh_interval_seconds=0)
    observer.start()
    observer.set_total(1)
    rows = (
        _row(
            0,
            (
                GovernanceStageRecord(
                    stage_index=0,
                    stage_name="video_quality",
                    outcome=GovernanceOutcome.PASSED,
                ),
                GovernanceStageRecord(
                    stage_index=1,
                    stage_name="dynhamer_hand_pose",
                    outcome=GovernanceOutcome.SKIPPED,
                    message="episode is inactive",
                ),
            ),
            failed=False,
        ),
    )

    _observe_terminal_item(observer, _result(rows))

    assert load_error_records(tmp_path / "errors.jsonl") == ()
    snapshot = load_status_snapshot(tmp_path / "status.json")
    assert snapshot.health is RunHealth.HEALTHY
    assert snapshot.progress.processed_episodes == 1
