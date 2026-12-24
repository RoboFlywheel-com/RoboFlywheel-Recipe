# ruff: noqa: E402, I001
from __future__ import annotations

from tests.collection_fixtures import load_test_collection

import json
import logging
import shutil
import threading
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.common.core import ConfigurationError
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.status.models import RunHealth, RunOutcome, RunPhase
from recipe.common.observability.common.storage import load_error_records, load_status_snapshot
from recipe.govern.pipeline.accounting import ResumeAccounting
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader

SOURCE_DATASET = load_test_collection() / "lerobot_sample_dataset"


def _committed_episode_count(checkpoint_path: Path, *, run_id: str) -> int:
    from recipe.govern.checkpoint.result_shards import ResultShardCommitStore
    from recipe.govern.checkpoint.run import load_run_checkpoint

    record = load_run_checkpoint(checkpoint_path, run_id=run_id)
    assert record is not None
    with ResultShardCommitStore(
        checkpoint_path,
        run_id=run_id,
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=record.source_fingerprint,
        map_size=1_073_741_824,
    ) as store:
        return sum(task.episode_count for shard in store.iter_shards() for task in shard.tasks)


def _governance_recipe(
    *,
    source_path: Path = SOURCE_DATASET,
    catalog_enabled: bool = False,
) -> GovernSpec:
    writer: dict[str, object] = {"type": "governance_sidecar"}
    if catalog_enabled:
        writer["catalog"] = {"enabled": True}
    return GovernSpec.from_dict(
        {
            "name": "governance",
            "reader": {
                "type": "lerobot",
                "paths": [str(source_path)],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [],
            "writer": writer,
        }
    )


def _stage_source_dataset(tmp_path: Path) -> Path:
    source_path = tmp_path / "datasets" / "source"
    meta = source_path / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "chunks_size": 1000,
                "codebase_version": "v2.1",
                "data_path": ("data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"),
                "features": {},
                "fps": 30,
                "splits": {},
                "total_chunks": 0,
                "total_episodes": 0,
                "total_frames": 0,
                "total_tasks": 0,
                "total_videos": 0,
                "video_path": None,
            }
        ),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text("", encoding="utf-8")
    (meta / "tasks.jsonl").write_text("", encoding="utf-8")
    return source_path


def _governance_runtime(
    tmp_path: Path,
    *,
    environment: dict[str, str] | None = None,
) -> Runtime:
    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet

    return Runtime(
        stores=StoreSet(
            {
                "workspace": PosixArtifactStore(
                    tmp_path.resolve(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        governance_scratch_root=tmp_path / "governance-scratch",
        environment={"EC_RUN_DIR": str(tmp_path / "workspace"), **(environment or {})},
    )


def _catalog_stores(tmp_path: Path, source_path: Path):
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage import (
        CatalogStorageProfile,
        DatasetRoute,
        OssArtifactStore,
        PosixArtifactStore,
        StorageProfile,
        StorageScope,
        StoreProfile,
        StoreSet,
    )

    publish_root = "oss://runtime-catalog-bucket/dataset"
    transport = FakeOssTransport()
    stores = StoreSet(
        {
            "workspace": PosixArtifactStore(
                tmp_path,
                scope=StorageScope.CLUSTER_SHARED,
            ),
            "published": OssArtifactStore(
                publish_root,
                transport=transport,
                write_prefixes=(
                    "meta/roboflywheel/governance",
                    "meta/roboflywheel/annotations",
                    "roboflywheel/catalogs",
                ),
            ),
        },
        profile=StorageProfile(
            stores={
                "workspace": StoreProfile(
                    provider="posix",
                    root_uri=tmp_path.resolve().as_uri(),
                    scope=StorageScope.CLUSTER_SHARED,
                ),
                "published": StoreProfile(
                    provider="aliyun_oss",
                    root_uri=publish_root,
                    credential_profile="unused",
                ),
            },
            datasets=(
                DatasetRoute(
                    source_root_uri=source_path.resolve().as_uri(),
                    publish_root_uri=publish_root,
                ),
            ),
            catalog=CatalogStorageProfile(
                local_root=tmp_path / "catalog-local",
                max_bytes=1024**3,
            ),
        ),
    )
    return stores, transport


def test_governance_runtime_requires_explicit_run_identity() -> None:
    with pytest.raises(
        ConfigurationError,
        match="requires an explicit run_id or EC_JOB_ID",
    ):
        Runtime(environment={}).run(_governance_recipe())


def test_governance_runtime_validates_writer_dependencies_before_reader_enumeration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_enumerated(self: LeRobotReader) -> None:
        raise AssertionError("Reader must not be enumerated before dependency validation")

    monkeypatch.setattr(LeRobotReader, "build_task_plans", fail_if_enumerated)

    with pytest.raises(ConfigurationError, match="requires explicit stores"):
        Runtime(environment={"EC_RUN_DIR": str(tmp_path / "workspace")}).run(
            _governance_recipe(), run_id="missing-dependencies"
        )


def test_runtime_uses_job_id_and_prepares_compatible_checkpoint(tmp_path: Path) -> None:
    source_path = _stage_source_dataset(tmp_path)
    checkpoint_path = tmp_path / "checkpoint"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_path),
        "EC_JOB_ID": "job-1",
        "EC_RUN_DIR": str(tmp_path / "workspace"),
    }
    recipe = _governance_recipe(source_path=source_path)

    first = _governance_runtime(tmp_path, environment=environment).run(recipe)
    second = _governance_runtime(tmp_path, environment=environment).run(recipe)

    assert first.run_id == second.run_id == "job-1"
    record = json.loads(
        (checkpoint_run_directory(checkpoint_path, run_id="job-1") / "run.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["run_id"] == "job-1"
    assert record["plan_fingerprint"] == first.plan.fingerprint == second.plan.fingerprint
    assert len(record["source_fingerprint"]) == 64
    assert record["status"] == "finalized"
    assert record["output_summary"] == first.output.to_dict() == second.output.to_dict()
    status = load_status_snapshot(
        resolve_run_control_paths("job-1", run_root=tmp_path / "workspace").status_file
    )
    assert status.phase is RunPhase.TERMINAL
    assert status.outcome is RunOutcome.SUCCEEDED
    assert status.health is RunHealth.HEALTHY
    assert status.progress.completion_ratio == 1.0
    assert status.completed_at is not None


def test_checkpoint_execution_tracks_dataset_completion_without_admission_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.executor.flow_control import RayDataExecutionProfile
    from recipe.executor.ray_data import RayDataExecutor
    from recipe.govern.observability.observer import RunStatusObserver
    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet

    source_root = tmp_path / "datasets"
    shutil.copytree(SOURCE_DATASET, source_root / "alpha")
    shutil.copytree(SOURCE_DATASET, source_root / "beta")
    run_id = "checkpoint-dataset-window"
    run_root = tmp_path / "workspace"
    task_progress: list[int] = []
    original_record = RunStatusObserver.record_resume_accounting

    def record_task_progress(
        self: RunStatusObserver,
        accounting: ResumeAccounting,
        **kwargs: object,
    ) -> None:
        if kwargs.get("stage_name") == "checkpoint.task":
            task_progress.append(accounting.processed_episodes)
        original_record(self, accounting, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(RunStatusObserver, "record_resume_accounting", record_task_progress)
    result = Runtime(
        executor=RayDataExecutor(ray_data_profile=RayDataExecutionProfile()),
        stores=StoreSet(
            {
                "workspace": PosixArtifactStore(
                    tmp_path.resolve(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(run_root),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint"),
        },
    ).run(_governance_recipe(source_path=source_root), run_id=run_id)

    report_path = (
        resolve_run_control_paths(
            run_id,
            environment={"EC_RUN_DIR": str(run_root)},
        ).directory
        / "dataset-window.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(result.output.datasets) == 2
    assert report["schema_version"] == "4"
    assert report["dataset_count"] == 2
    assert "max_active_datasets" not in report
    assert "max_inflight_tasks" not in report
    assert report["completed_dataset_count"] == report["dataset_count"]
    assert "canonical_dataset_ids" not in report
    ingestion = json.loads(
        (run_root / "runs" / run_id / "batch-ingestion.json").read_text(encoding="utf-8")
    )
    assert ingestion["mode"] == "checkpoint_result_shards"
    assert ingestion["task_count"] == 2
    assert ingestion["result_shard_count"] >= 1
    profile = json.loads(
        (run_root / "runs" / run_id / "finalization-profile.json").read_text(encoding="utf-8")
    )
    assert profile["schema_version"] == "finalization-profile/v1"
    assert profile["run_id"] == run_id
    assert profile["operations"]["governance.spool_batch.completed"]["rows"] == 4
    assert profile["operations"]["writer.finalization.completed"]["count"] == 1
    assert "publication-queue" in profile["resource_reports"]
    assert task_progress == sorted(task_progress)
    assert list(dict.fromkeys(task_progress)) == [2, 4]


def test_runtime_explicit_run_id_takes_precedence_over_job_id(tmp_path: Path) -> None:
    source_path = _stage_source_dataset(tmp_path)
    result = _governance_runtime(
        tmp_path,
        environment={"EC_JOB_ID": "job-1"},
    ).run(
        _governance_recipe(source_path=source_path),
        run_id="explicit-run",
    )

    assert result.run_id == "explicit-run"


def test_result_shard_resume_reuses_committed_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.checkpoint.result_shards import ResultShardCommitStore
    from recipe.govern.checkpoint.run import load_run_checkpoint
    from recipe.govern.stages.writers import GovernanceFinalizationSession

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets" / "source"
    shutil.copytree(SOURCE_DATASET, source_path)
    checkpoint_path = tmp_path / "checkpoint"
    run_id = "result-shard-resume"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_path),
    }
    recipe = _governance_recipe(source_path=source_path)
    original = GovernanceFinalizationSession.finish
    calls = 0

    def fail_once(self: GovernanceFinalizationSession):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected finalization interruption")
        return original(self)

    monkeypatch.setattr(GovernanceFinalizationSession, "finish", fail_once)
    with pytest.raises(RuntimeError, match="finalization interruption"):
        _governance_runtime(tmp_path, environment=environment).run(recipe, run_id=run_id)

    assert not (checkpoint_path / run_id / "result-spool").exists()
    assert list((checkpoint_path / run_id / "results").glob("*.parquet"))
    resumed = _governance_runtime(tmp_path, environment=environment).run(recipe, run_id=run_id)
    assert resumed.resume is not None
    assert resumed.resume.restored_episodes == resumed.output.total_episodes
    assert resumed.resume.processed_episodes == 0
    record = load_run_checkpoint(checkpoint_path, run_id=run_id)
    assert record is not None
    with ResultShardCommitStore(
        checkpoint_path,
        run_id=run_id,
        plan_fingerprint=resumed.plan.fingerprint,
        source_fingerprint=record.source_fingerprint,
        map_size=1_073_741_824,
    ) as store:
        assert tuple(store.iter_shards()) == ()
    assert not (checkpoint_path / run_id / "results").exists()


def test_result_shard_transfer_overlaps_next_task_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.executor.ray_data.object_transport import NodeResultReference
    from recipe.govern.stages.writers import GovernanceSidecarWriter

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    write_lerobot_dataset(source_path, episode_count=2, frames_per_episode=1)
    document = _governance_recipe(source_path=source_path).to_dict()
    document["reader"]["max_episodes_per_task"] = 1
    recipe = GovernSpec.from_dict(document)
    second_transfer_started = threading.Event()
    original_load = NodeResultReference.load
    transfer_count = 0
    lock = threading.Lock()

    def delayed_transfer(self, cancelled):
        nonlocal transfer_count
        with lock:
            transfer_count += 1
            index = transfer_count
        if index == 2:
            second_transfer_started.set()
        if index == 1:
            assert second_transfer_started.wait(timeout=10), "independent transfers stayed serial"
        return original_load(self, cancelled)

    monkeypatch.setattr(NodeResultReference, "load", delayed_transfer)
    runtime = _governance_runtime(
        tmp_path,
        environment={"EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint")},
    )
    components = (
        recipe.with_component_defaults(runtime.registry)
        .with_execution_settings()
        .bind(runtime.registry)
    )
    assert isinstance(components.writer, GovernanceSidecarWriter)
    # One node reserves capacity for one terminal batch until its results are released.
    components.writer.batch_size = 2
    runtime.components = components
    result = runtime.run(recipe, run_id="shard-async-transfer")

    assert result.output.total_episodes == 2
    assert transfer_count == 2


def test_committed_result_shard_updates_status_without_next_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    write_lerobot_dataset(source_path, episode_count=4, frames_per_episode=1)
    document = _governance_recipe(source_path=source_path).to_dict()
    document["reader"]["max_episodes_per_task"] = 1
    recipe = GovernSpec.from_dict(document)
    from recipe.govern.observability.observer import RunStatusObserver
    from recipe.govern.pipeline.result_handoff import ResultHandoff

    committed_status = threading.Event()
    original_record = RunStatusObserver.record_resume_accounting
    original_prepare = ResultHandoff.prepare
    received_count = 0

    def record_committed(self, accounting, **kwargs):
        original_record(self, accounting, **kwargs)
        if kwargs.get("stage_name") == "checkpoint.task" and accounting.processed_episodes == 2:
            committed_status.set()

    def interrupt_before_next_descriptor(self, item):
        nonlocal received_count
        received_count += 1
        if received_count == 3:
            assert committed_status.wait(timeout=20), "durable Tasks did not update status"
            raise RuntimeError("interrupt before next Task result")
        return original_prepare(self, item)

    monkeypatch.setattr(RunStatusObserver, "record_resume_accounting", record_committed)
    monkeypatch.setattr(ResultHandoff, "prepare", interrupt_before_next_descriptor)
    run_id = "status-after-shard-commit"
    checkpoint_path = tmp_path / "checkpoint"
    with pytest.raises(RuntimeError, match="interrupt before next Task result"):
        _governance_runtime(
            tmp_path,
            environment={"EC_CHECKPOINT_DIR": str(checkpoint_path)},
        ).run(recipe, run_id=run_id)

    status = json.loads((tmp_path / "workspace/runs" / run_id / "status.json").read_text())
    assert _committed_episode_count(checkpoint_path, run_id=run_id) == 2
    assert status["progress"]["processed_episodes"] == 2
    assert status["progress"]["terminal_episodes"] == 2


def test_runtime_rejects_plan_change_for_same_checkpoint(tmp_path: Path) -> None:
    source_path = _stage_source_dataset(tmp_path)
    checkpoint_path = tmp_path / "checkpoint"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_path),
        "EC_JOB_ID": "job-1",
    }
    recipe = _governance_recipe(source_path=source_path)
    _governance_runtime(tmp_path, environment=environment).run(recipe)
    changed_document = recipe.to_dict()
    changed_document["reader"]["max_episodes_per_task"] = 1

    with pytest.raises(ConfigurationError, match="plan_fingerprint"):
        _governance_runtime(tmp_path, environment=environment).run(
            GovernSpec.from_dict(changed_document)
        )


def test_finalized_runtime_does_not_reenumerate_changed_source(tmp_path: Path) -> None:
    source_path = _stage_source_dataset(tmp_path)
    checkpoint_path = tmp_path / "checkpoint"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_path),
        "EC_JOB_ID": "job-1",
    }
    recipe = _governance_recipe(source_path=source_path)
    first = _governance_runtime(tmp_path, environment=environment).run(recipe)
    shutil.rmtree(source_path)

    resumed = _governance_runtime(tmp_path, environment=environment).run(recipe)

    assert resumed.run_id == first.run_id
    assert resumed.execution.outputs == ()
    assert resumed.output == first.output
    log_path = resolve_run_control_paths("job-1", run_root=tmp_path / "workspace").driver_log_file
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    repeated = [item for item in records if item["event"] == "checkpoint.finalized_reused"]
    assert len(repeated) == 1
    assert repeated[0]["checkpoint_status"] == "finalized"
    assert repeated[0]["checkpoint_lmdb_path"] == str(checkpoint_path / "job-1" / "checkpoint.mdb")
    assert repeated[0]["completion_lmdb_read"] is False
    assert repeated[0]["total_episodes"] == 0
    assert repeated[0]["restored_episodes"] == 0
    assert repeated[0]["scheduled_episodes"] == 0
    assert repeated[0]["processed_episodes"] == 0
    assert repeated[0]["failure_affected_episodes"] == 0
    assert repeated[0]["task_skipped_episodes"] == 0
    assert repeated[0]["unresolved_episodes"] == 0


def test_prepare_failure_does_not_publish_run_record_or_enable_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.stages.writers import GovernanceSidecarWriter

    source_path = _stage_source_dataset(tmp_path)
    checkpoint_path = tmp_path / "checkpoint"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_path),
        "EC_JOB_ID": "prepare-failure-run",
    }
    run_record = (
        checkpoint_run_directory(checkpoint_path, run_id="prepare-failure-run") / "run.json"
    )
    prepare_calls = 0

    def fail_prepare(self: GovernanceSidecarWriter, *args: object, **kwargs: object) -> None:
        del self, args, kwargs
        nonlocal prepare_calls
        prepare_calls += 1
        raise RuntimeError("injected Governance prepare failure")

    monkeypatch.setattr(GovernanceSidecarWriter, "prepare_sealed_source", fail_prepare)
    recipe = _governance_recipe(source_path=source_path)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="injected Governance prepare failure"):
            _governance_runtime(tmp_path, environment=environment).run(recipe)
        assert not run_record.exists()

    assert prepare_calls == 2


def test_record_incomplete_governance_run_preserves_checkpoint_and_summary(
    tmp_path: Path,
) -> None:
    from recipe.govern.checkpoint import RunCheckpointRecord, create_run_checkpoint
    from recipe.govern.checkpoint.run import load_run_checkpoint
    from recipe.govern.pipeline.runtime import _record_incomplete_governance_run
    from recipe.govern.stages.writers import (
        GovernanceDatasetFinalizationFailure,
        GovernanceFinalizationError,
    )

    checkpoint_path = tmp_path / "checkpoint"
    record = RunCheckpointRecord(
        run_id="governance-run",
        plan_fingerprint="plan-1",
        source_fingerprint="source-1",
        result_protocol="result-shard/v1",
    )
    create_run_checkpoint(checkpoint_path, record=record)
    error = GovernanceFinalizationError(
        (),
        (
            GovernanceDatasetFinalizationFailure(
                dataset_id="dataset-a",
                source_dataset_uri="file:///dataset-a",
                run_id=record.run_id,
                expected_row_count=2,
                error_type="OSError",
                message="injected",
            ),
        ),
    )

    _record_incomplete_governance_run(checkpoint_path, record=record, error=error)

    incomplete = load_run_checkpoint(checkpoint_path, run_id=record.run_id)
    assert incomplete is not None
    assert incomplete.status == "incomplete"
    assert incomplete.output_summary == error.to_output_summary()


def test_record_incomplete_catalog_run_preserves_checkpoint_and_logs_diagnostic(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from recipe.govern.checkpoint import RunCheckpointRecord, create_run_checkpoint
    from recipe.govern.checkpoint.run import load_run_checkpoint
    from recipe.govern.governance import CatalogPublicationError
    from recipe.govern.pipeline.runtime import _record_incomplete_catalog_run

    checkpoint_path = tmp_path / "checkpoint"
    record = RunCheckpointRecord(
        run_id="catalog-run",
        plan_fingerprint="plan-1",
        source_fingerprint="source-1",
        result_protocol="result-shard/v1",
    )
    create_run_checkpoint(checkpoint_path, record=record)

    with caplog.at_level(logging.ERROR, logger="recipe.govern.pipeline.runtime"):
        _record_incomplete_catalog_run(
            checkpoint_path,
            record=record,
            error=CatalogPublicationError("catalog unavailable"),
        )

    incomplete = load_run_checkpoint(checkpoint_path, run_id=record.run_id)
    assert incomplete is not None
    assert incomplete.status == "incomplete"
    runtime_messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "recipe.govern.pipeline.runtime"
    ]
    assert runtime_messages == [
        "Catalog finalization incomplete run_id=catalog-run "
        "error_type=CatalogPublicationError error=catalog unavailable"
    ]


def test_catalog_projection_failure_resumes_without_episode_recomputation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from recipe.govern.checkpoint.run import load_run_checkpoint
    from recipe.govern.governance import CatalogProjectionError
    from recipe.govern.governance.catalog.projection import CatalogSpoolPrebuilder
    from recipe.govern.stages.writers import GovernanceCollectionWriteResult

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    shutil.copytree(SOURCE_DATASET, source_path)
    checkpoint_path = tmp_path / "checkpoint"
    run_id = "catalog-projection-recovery-run"
    recipe = _governance_recipe(source_path=source_path, catalog_enabled=True)
    stores, transport = _catalog_stores(tmp_path, source_path)
    original_finish = CatalogSpoolPrebuilder.finish
    finish_calls = 0

    def fail_once(self: CatalogSpoolPrebuilder, *args: object, **kwargs: object):
        nonlocal finish_calls
        finish_calls += 1
        if finish_calls == 1:
            raise CatalogProjectionError("injected Catalog projection failure")
        return original_finish(self, *args, **kwargs)

    monkeypatch.setattr(CatalogSpoolPrebuilder, "finish", fail_once)
    runtime = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(checkpoint_path),
        },
    )

    with (
        caplog.at_level(logging.ERROR, logger="recipe.govern.pipeline.runtime"),
        pytest.raises(CatalogProjectionError, match="injected"),
    ):
        runtime.run(recipe, run_id=run_id)

    run_directory = resolve_run_control_paths(
        run_id,
        environment={"EC_RUN_DIR": str(tmp_path / "workspace")},
    ).directory
    failed_status = load_status_snapshot(run_directory / "status.json")
    assert failed_status.phase is RunPhase.TERMINAL
    assert failed_status.outcome is RunOutcome.INCOMPLETE
    assert failed_status.health is RunHealth.NEEDS_ATTENTION
    assert failed_status.errors.terminate_events == 1
    failed_errors = load_error_records(run_directory / "errors.jsonl")
    assert len(failed_errors) == 1
    assert failed_errors[0].error_type == "CatalogProjectionError"
    assert failed_errors[0].action == "terminate"
    assert failed_errors[0].stage_name == "writer.finalize"

    incomplete = load_run_checkpoint(checkpoint_path, run_id=run_id)
    assert incomplete is not None
    assert incomplete.status == "incomplete"
    results_path = checkpoint_run_directory(checkpoint_path, run_id=run_id) / "results"
    assert tuple(results_path.glob("*.parquet"))
    completion_count = _committed_episode_count(checkpoint_path, run_id=run_id)
    assert completion_count > 0
    assert any(
        f"run_id={run_id}" in record.getMessage()
        and "error_type=CatalogProjectionError" in record.getMessage()
        and "injected Catalog projection failure" in record.getMessage()
        for record in caplog.records
    )

    resumed = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(checkpoint_path),
        },
    ).run(recipe, run_id=run_id)

    assert isinstance(resumed.output, GovernanceCollectionWriteResult)
    assert resumed.resume is not None
    assert resumed.resume.restored_episodes == completion_count
    assert resumed.resume.processed_episodes == 0
    assert resumed.output.catalog is not None
    assert resumed.output.catalog.row_count == completion_count
    local_catalog = Path(resumed.output.catalog.local_catalog_uri.removeprefix("file://"))
    assert tuple(local_catalog.glob(f"generations/*/catalog-{run_id}-0000.parquet"))
    assert transport.delete_attempts == 0
    finalized = load_run_checkpoint(checkpoint_path, run_id=run_id)
    assert finalized is not None
    assert finalized.status == "finalized"
    resumed_status = load_status_snapshot(run_directory / "status.json")
    assert resumed_status.phase is RunPhase.TERMINAL
    assert resumed_status.outcome is RunOutcome.SUCCEEDED
    assert resumed_status.progress.completion_ratio == 1.0
    assert resumed_status.progress.restored_episodes == completion_count
    assert resumed_status.progress.processed_episodes == 0
    assert load_error_records(run_directory / "errors.jsonl") == ()


def test_result_shards_project_catalog_from_final_rows_without_sidecar_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.governance import GovernancePublisher

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    shutil.copytree(SOURCE_DATASET, source_path)
    recipe = _governance_recipe(source_path=source_path, catalog_enabled=True)
    stores, _ = _catalog_stores(tmp_path, source_path)

    def reject_sidecar_reread(*args: object, **kwargs: object) -> None:
        raise AssertionError("fresh Catalog projection reread the published Sidecar")

    monkeypatch.setattr(GovernancePublisher, "stream_published_rows", reject_sidecar_reread)
    result = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint"),
        },
    ).run(recipe, run_id="shard-catalog")

    assert result.output.total_episodes == 2
    assert result.output.catalog is not None
    assert result.output.catalog.row_count == 2
    checkpoint = checkpoint_run_directory(tmp_path / "checkpoint", run_id="shard-catalog")
    assert not (checkpoint / "results").exists()
    assert not (checkpoint / "result-spool").exists()


def test_result_shards_preseal_formal_parts_before_dataset_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.governance import GovernanceFormat, GovernancePublisher

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    shutil.copytree(SOURCE_DATASET, source_path)
    stores, _ = _catalog_stores(tmp_path, source_path)
    original_init = GovernancePublisher.__init__
    original_seal = GovernancePublisher.seal_part
    sealed: list[str] = []

    def small_parts(self: GovernancePublisher, *args: object, **kwargs: object) -> None:
        kwargs["single_file_row_limit"] = 1
        kwargs["part_row_limit"] = 1
        original_init(self, *args, **kwargs)  # type: ignore[arg-type]

    def track_seal(self: GovernancePublisher, **kwargs: object):
        ref = original_seal(self, **kwargs)  # type: ignore[arg-type]
        assert stores["published"].stat(ref.location).size_bytes == ref.size_bytes
        assert not self.formal_output_exists(
            kwargs["manifest"],
            kwargs["identity"].run_id,
            GovernanceFormat.PARQUET,
            target=kwargs["target"],
        )  # type: ignore[union-attr]
        sealed.append(ref.location.uri)
        return ref

    monkeypatch.setattr(GovernancePublisher, "__init__", small_parts)
    monkeypatch.setattr(GovernancePublisher, "seal_part", track_seal)
    result = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint"),
        },
    ).run(_governance_recipe(source_path=source_path), run_id="shard-preseal")

    assert result.output.total_episodes == 2
    assert result.output.datasets[0].output_form == "sharded"
    assert len(sealed) == result.output.datasets[0].part_count == 2
    assert sorted(sealed) == sorted(
        ref.location.uri for ref in result.output.datasets[0].part_artifact_refs
    )
    assert stores["published"].stat(result.output.datasets[0].artifact_ref.location)


def test_missing_unused_result_shard_keeps_durable_sql_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.stages.writers import GovernanceFinalizationSession

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    shutil.copytree(SOURCE_DATASET, source_path)
    checkpoint_path = tmp_path / "checkpoint"
    run_id = "missing-result-shard"
    environment = {"EC_CHECKPOINT_DIR": str(checkpoint_path)}
    recipe = _governance_recipe(source_path=source_path)
    original_finish = GovernanceFinalizationSession.finish

    def interrupt(self: GovernanceFinalizationSession):
        raise RuntimeError("injected before finalization")

    monkeypatch.setattr(GovernanceFinalizationSession, "finish", interrupt)
    with pytest.raises(RuntimeError, match="before finalization"):
        _governance_runtime(tmp_path, environment=environment).run(recipe, run_id=run_id)
    monkeypatch.setattr(GovernanceFinalizationSession, "finish", original_finish)

    shard_paths = tuple((checkpoint_path / run_id / "results").glob("*.parquet"))
    assert len(shard_paths) == 1
    shard_paths[0].unlink()

    resumed = _governance_runtime(tmp_path, environment=environment).run(recipe, run_id=run_id)
    assert resumed.resume is not None
    assert resumed.resume.restored_episodes == resumed.output.total_episodes
    assert resumed.resume.processed_episodes == 0


def test_catalog_publication_failure_resumes_without_episode_recomputation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from recipe.govern.checkpoint.run import load_run_checkpoint
    from recipe.govern.governance import CatalogPublicationError, CatalogPublisher
    from recipe.govern.stages.writers import GovernanceCollectionWriteResult

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    shutil.copytree(SOURCE_DATASET, source_path)
    checkpoint_path = tmp_path / "checkpoint"
    run_id = "catalog-recovery-run"
    recipe = _governance_recipe(source_path=source_path, catalog_enabled=True)
    stores, transport = _catalog_stores(tmp_path, source_path)
    runtime = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(checkpoint_path),
        },
    )
    original_publish = CatalogPublisher.publish
    publish_calls = 0
    first_publication = None

    def fail_once(self: CatalogPublisher, *args: object, **kwargs: object):
        nonlocal first_publication, publish_calls
        publish_calls += 1
        if publish_calls == 1:
            first_publication = original_publish(self, *args, **kwargs)
            raise CatalogPublicationError("injected Catalog publication failure")
        return original_publish(self, *args, **kwargs)

    monkeypatch.setattr(CatalogPublisher, "publish", fail_once)

    with (
        caplog.at_level(logging.ERROR, logger="recipe.govern.pipeline.runtime"),
        pytest.raises(CatalogPublicationError, match="injected"),
    ):
        runtime.run(recipe, run_id=run_id)

    incomplete = load_run_checkpoint(checkpoint_path, run_id=run_id)
    assert incomplete is not None
    assert incomplete.status == "incomplete"
    assert first_publication is not None
    assert len(first_publication.shards) == 1
    first_shard = first_publication.shards[0]
    results_path = checkpoint_run_directory(checkpoint_path, run_id=run_id) / "results"
    assert tuple(results_path.glob("*.parquet"))
    completion_count = _committed_episode_count(checkpoint_path, run_id=run_id)
    assert completion_count > 0
    assert any(
        f"run_id={run_id}" in record.getMessage()
        and "error_type=CatalogPublicationError" in record.getMessage()
        and "injected Catalog publication failure" in record.getMessage()
        for record in caplog.records
    )

    from recipe.govern.checkpoint.result_shards import ResultShardFiles
    from recipe.govern.pipeline.replay_decoder import ReplayDecoder

    def reject_shard_replay(*args: object, **kwargs: object):
        raise AssertionError("settled Dataset must not replay committed result rows")

    monkeypatch.setattr(ResultShardFiles, "iter_results", reject_shard_replay)
    monkeypatch.setattr(ReplayDecoder, "submit", reject_shard_replay)

    resumed = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(checkpoint_path),
        },
    ).run(recipe, run_id=run_id)

    assert isinstance(resumed.output, GovernanceCollectionWriteResult)
    assert resumed.resume is not None
    assert resumed.resume.restored_episodes == completion_count
    assert resumed.resume.processed_episodes == 0
    assert resumed.output.catalog is not None
    assert resumed.output.catalog.row_count == completion_count
    assert len(resumed.output.catalog.shards) == 1
    rewritten_shard = resumed.output.catalog.shards[0]
    assert rewritten_shard.file_name == first_shard.file_name
    assert rewritten_shard.artifact_ref.location == first_shard.artifact_ref.location
    assert rewritten_shard.artifact_ref.size_bytes == first_shard.artifact_ref.size_bytes
    assert rewritten_shard.artifact_ref.sha256 == first_shard.artifact_ref.sha256
    local_catalog = Path(resumed.output.catalog.local_catalog_uri.removeprefix("file://"))
    assert tuple(local_catalog.glob(f"generations/*/catalog-{run_id}-0000.parquet"))
    assert transport.delete_attempts == 0
    finalized = load_run_checkpoint(checkpoint_path, run_id=run_id)
    assert finalized is not None
    assert finalized.status == "finalized"
    assert finalized.output_summary == resumed.output.to_dict()
    log_path = resolve_run_control_paths(run_id, run_root=tmp_path / "workspace").driver_log_file
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    detected = [item for item in records if item["event"] == "checkpoint.resume_detected"]
    accounted = [item for item in records if item["event"] == "checkpoint.resume_accounted"]
    assert len(detected) == 1
    assert detected[0]["checkpoint_status"] == "incomplete"
    assert detected[0]["checkpoint_lmdb_path"] == str(checkpoint_path / run_id / "checkpoint.mdb")
    assert len(accounted) == 1
    resumed_accounting = accounted[-1]
    assert resumed_accounting["checkpoint_status"] == "incomplete"
    assert resumed_accounting["completion_lmdb_read"] is False
    assert resumed_accounting["total_episodes"] == completion_count
    assert resumed_accounting["restored_episodes"] == completion_count
    assert resumed_accounting["scheduled_episodes"] == 0
    assert resumed_accounting["processed_episodes"] == 0
    assert resumed_accounting["failure_affected_episodes"] == 0
    assert resumed_accounting["task_skipped_episodes"] == 0
    assert resumed_accounting["unresolved_episodes"] == 0
    # Every Dataset was settled in the failed attempt, so the resume reused the
    # verified contributions instead of replaying committed result shards.
    reused = [item for item in records if item["event"] == "governance.scratch.reused"]
    assert len(reused) == 1
    assert "settled_datasets=1" in reused[0]["message"]


def test_checkpoint_task_stream_restarts_after_worker_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.common.core.errors import WorkerExecutionError
    from recipe.executor.ray_data import RayDataExecutor

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    shutil.copytree(SOURCE_DATASET, source_path)
    original = RayDataExecutor.execute_dataset_task_stream
    calls = 0

    def fail_once(self: RayDataExecutor, *args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise WorkerExecutionError("injected worker loss")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RayDataExecutor, "execute_dataset_task_stream", fail_once)
    runtime = _governance_runtime(
        tmp_path,
        environment={"EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint")},
    )
    result = runtime.run(_governance_recipe(source_path=source_path), run_id="worker-retry")
    assert calls == 2
    assert result.output.total_episodes > 0


def test_required_contribution_failure_resumes_committed_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_path = tmp_path / "datasets/source"
    write_lerobot_dataset(source_path, episode_count=2)
    checkpoint_path = tmp_path / "checkpoint"
    run_id = "contribution-failure-resume"
    environment = {
        "EC_RUN_DIR": str(tmp_path / "workspace"),
        "EC_CHECKPOINT_DIR": str(checkpoint_path),
    }
    recipe = _governance_recipe(source_path=source_path, catalog_enabled=True)
    stores, _ = _catalog_stores(tmp_path, source_path)
    runtime = Runtime(
        stores=stores, governance_scratch_root=tmp_path / "scratch", environment=environment
    )
    original = SegmentedGovernanceSpool.prepare_contribution
    failed = False

    def fail_once(self, *args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("injected contribution failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SegmentedGovernanceSpool, "prepare_contribution", fail_once)
    with pytest.raises(OSError, match="injected contribution failure"):
        runtime.run(recipe, run_id=run_id)
    assert _committed_episode_count(checkpoint_path, run_id=run_id) == 2
    resumed = Runtime(
        stores=stores, governance_scratch_root=tmp_path / "scratch", environment=environment
    ).run(recipe, run_id=run_id)
    assert resumed.output.total_episodes == 2
    assert resumed.resume is not None
    assert resumed.resume.restored_episodes == 2
    assert resumed.resume.processed_episodes == 0
    assert resumed.output.catalog is not None
    assert resumed.output.catalog.row_count == 2
