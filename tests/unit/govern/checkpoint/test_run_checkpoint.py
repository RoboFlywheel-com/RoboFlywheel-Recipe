from __future__ import annotations

import json
import stat
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.checkpoint._paths import checkpoint_run_directory, checkpoint_run_key
from recipe.common.core import (
    ConfigurationError,
    DataInvariantError,
    DatasetManifest,
    DatasetTaskPlan,
    EpisodeRef,
    EpisodeRefTask,
    SourceRef,
)
from recipe.deployment.checkpoint import CheckpointConfig
from recipe.govern.checkpoint import (
    RunCheckpointRecord,
    compute_source_fingerprint,
    compute_task_source_fingerprint,
    create_run_checkpoint,
    finalize_run_checkpoint,
    load_run_checkpoint,
    mark_run_checkpoint_incomplete,
    validate_run_checkpoint,
    validate_run_plan,
)
from recipe.govern.pipeline.task_plan_store import TaskPlanStore


def _dataset_plan(
    root: Path,
    *,
    episode_key: str = "0",
    frame_count: int = 10,
) -> DatasetTaskPlan:
    dataset_uri = root.resolve().as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21",
            dataset_uri=dataset_uri,
            episode_key=episode_key,
            source_order=0,
            data_path=f"data/{episode_key}.parquet",
        ),
        frame_count=frame_count,
    )
    return DatasetTaskPlan(manifest=manifest, tasks=(EpisodeRefTask((ref,)),))


def _record() -> RunCheckpointRecord:
    return RunCheckpointRecord(
        run_id="run-1",
        plan_fingerprint="plan-1",
        source_fingerprint="source-1",
    )


def _record_path(root: Path, *, run_id: str = "run-1") -> Path:
    return checkpoint_run_directory(root, run_id=run_id) / "run.json"


def test_checkpoint_directory_uses_readable_run_id_without_hashing(tmp_path: Path) -> None:
    assert checkpoint_run_key("manual-ray-jsonl-inplace") == "manual-ray-jsonl-inplace"
    assert (
        checkpoint_run_directory(
            tmp_path,
            run_id="manual-ray-jsonl-inplace",
        )
        == (tmp_path / "manual-ray-jsonl-inplace").absolute()
    )


def test_checkpoint_directory_rejects_legacy_only_layout(tmp_path: Path) -> None:
    (tmp_path / ".curator_metadata" / "runs" / "run-1").mkdir(parents=True)

    with pytest.raises(ValueError, match="legacy checkpoint layout detected"):
        checkpoint_run_directory(tmp_path, run_id="run-1")


def test_checkpoint_directory_rejects_split_brain_layout(tmp_path: Path) -> None:
    (tmp_path / "run-1").mkdir()
    (tmp_path / ".curator_metadata" / "runs" / "run-1").mkdir(parents=True)

    with pytest.raises(ValueError, match="checkpoint layout conflict"):
        checkpoint_run_directory(tmp_path, run_id="run-1")


@pytest.mark.parametrize("run_id", ["", ".hidden", "nested/run", "contains space"])
def test_checkpoint_directory_rejects_unsafe_run_id(run_id: str) -> None:
    with pytest.raises(ValueError, match="path-safe"):
        checkpoint_run_key(run_id)


def test_checkpoint_config_reads_only_explicit_environment() -> None:
    assert CheckpointConfig.from_environment({}) == CheckpointConfig()
    assert CheckpointConfig().result_protocol == "result-shard/v1"
    config = CheckpointConfig.from_environment({"EC_CHECKPOINT_DIR": "runs/run-1/checkpoint"})

    assert config.enabled is True
    assert config.path == Path("runs/run-1/checkpoint")

    with pytest.raises(ValueError, match="must be result-shard/v1"):
        CheckpointConfig(result_protocol="completion-v2")


@pytest.mark.parametrize("value", ["", "  "])
def test_checkpoint_config_rejects_empty_path(value: str) -> None:
    with pytest.raises(ConfigurationError, match="EC_CHECKPOINT_DIR must not be empty"):
        CheckpointConfig.from_environment({"EC_CHECKPOINT_DIR": value})


def test_checkpoint_config_rejects_uri() -> None:
    with pytest.raises(ConfigurationError, match="local filesystem path"):
        CheckpointConfig.from_environment({"EC_CHECKPOINT_DIR": "s3://bucket/checkpoint"})


def test_checkpoint_config_reads_lmdb_map_size_outside_recipe() -> None:
    with pytest.raises(ConfigurationError, match="retired"):
        CheckpointConfig.from_environment({"EC_CHECKPOINT_LMDB_MAP_SIZE_BYTES": "8192"})


def test_source_fingerprint_is_deterministic_and_order_independent(tmp_path: Path) -> None:
    first = _dataset_plan(tmp_path / "a")
    second = _dataset_plan(tmp_path / "b", episode_key="1", frame_count=20)

    assert compute_source_fingerprint((first, second)) == compute_source_fingerprint(
        (second, first)
    )

    changed_ref = replace(second.episode_refs[0], frame_count=21)
    changed = DatasetTaskPlan(
        manifest=second.manifest,
        tasks=(EpisodeRefTask((changed_ref,)),),
    )
    assert compute_source_fingerprint((first, second)) != compute_source_fingerprint(
        (first, changed)
    )


def test_task_source_fingerprint_matches_materialized_checkpoint_identity(
    tmp_path: Path,
) -> None:
    first = _dataset_plan(tmp_path / "a")
    second = _dataset_plan(tmp_path / "b", episode_key="1", frame_count=20)
    ordered = tuple(sorted((first, second), key=lambda plan: plan.manifest.dataset_id))
    source = type(
        "Source",
        (),
        {
            "manifests": (second.manifest, first.manifest),
            "source_identity": None,
            "iter_dataset_tasks": lambda self, manifest: iter(
                next(plan.tasks for plan in ordered if plan.manifest == manifest)
            ),
        },
    )()
    store = TaskPlanStore(tmp_path / "plans")
    frozen = store.prepare(source, memory_budget_bytes=1).source

    assert compute_task_source_fingerprint(frozen) == compute_source_fingerprint((second, first))


def test_task_source_fingerprint_includes_empty_dataset_manifest(tmp_path: Path) -> None:
    empty_uri = (tmp_path / "empty").resolve().as_uri()
    empty = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=empty_uri,
        episode_index_uri=f"{empty_uri}/meta/episodes.jsonl",
        expected_episode_count=0,
    )
    source = type(
        "EmptySource",
        (),
        {
            "manifests": (empty,),
            "source_identity": None,
            "iter_dataset_tasks": lambda self, manifest: iter(()),
        },
    )()
    store = TaskPlanStore(tmp_path / "plans")
    frozen = store.prepare(source, memory_budget_bytes=1).source
    empty_plan = DatasetTaskPlan(manifest=empty, tasks=())

    assert compute_task_source_fingerprint(frozen) == compute_source_fingerprint((empty_plan,))


def test_run_checkpoint_validation_does_not_create_first_run_record(tmp_path: Path) -> None:
    record = _record()

    assert validate_run_checkpoint(tmp_path, record=record) is False
    path = _record_path(tmp_path)
    assert not path.exists()

    assert create_run_checkpoint(tmp_path, record=record) == path
    assert validate_run_checkpoint(tmp_path, record=record) is True


def test_create_run_checkpoint_creates_and_reuses_running_record(tmp_path: Path) -> None:
    record = _record()

    first_path = create_run_checkpoint(tmp_path, record=record)
    second_path = create_run_checkpoint(tmp_path, record=record)

    assert first_path == second_path == _record_path(tmp_path)
    assert stat.S_IMODE(first_path.stat().st_mode) == 0o644
    assert json.loads(first_path.read_text(encoding="utf-8")) == record.to_dict()
    assert load_run_checkpoint(tmp_path, run_id=record.run_id) == record
    assert not list(first_path.parent.glob("*.tmp"))


def test_finalize_run_checkpoint_persists_small_output_summary(tmp_path: Path) -> None:
    record = _record()
    create_run_checkpoint(tmp_path, record=record)
    summary = {
        "output_path": "/output",
        "datasets": [
            {
                "dataset_id": "dataset-1",
                "source_dataset_uri": "file:///source",
                "output_path": "/output/dataset-1",
                "total_episodes": 2,
                "total_frames": 20,
                "total_tasks": 2,
                "ignored": False,
            }
        ],
    }

    path = finalize_run_checkpoint(tmp_path, record=record, output_summary=summary)
    finalized = load_run_checkpoint(tmp_path, run_id=record.run_id)

    assert path == _record_path(tmp_path)
    assert finalized is not None
    assert finalized.status == "finalized"
    assert finalized.output_summary == summary


def test_incomplete_checkpoint_can_preserve_finalization_diagnostics(tmp_path: Path) -> None:
    record = _record()
    create_run_checkpoint(tmp_path, record=record)
    summary = {
        "kind": "governance_sidecar",
        "status": "incomplete",
        "datasets": [{"dataset_id": "dataset-1", "status": "incomplete"}],
    }

    mark_run_checkpoint_incomplete(tmp_path, record=record, output_summary=summary)
    incomplete = load_run_checkpoint(tmp_path, run_id=record.run_id)

    assert incomplete is not None
    assert incomplete.status == "incomplete"
    assert incomplete.output_summary == summary


def test_incomplete_checkpoint_requires_explicit_resume_transition(tmp_path: Path) -> None:
    record = _record()
    create_run_checkpoint(tmp_path, record=record)

    mark_run_checkpoint_incomplete(tmp_path, record=record)
    incomplete = load_run_checkpoint(tmp_path, run_id=record.run_id)
    assert incomplete is not None
    assert incomplete.status == "incomplete"
    assert incomplete.output_summary is None

    create_run_checkpoint(tmp_path, record=record)
    resumed = load_run_checkpoint(tmp_path, run_id=record.run_id)
    assert resumed == record


@pytest.mark.parametrize(
    ("field_name", "replacement"),
    [
        ("plan_fingerprint", "plan-2"),
        ("source_fingerprint", "source-2"),
        ("framework_version", "other-version"),
    ],
)
def test_validate_run_checkpoint_rejects_incompatible_reuse(
    tmp_path: Path,
    field_name: str,
    replacement: str,
) -> None:
    record = _record()
    create_run_checkpoint(tmp_path, record=record)

    incompatible = replace(record, plan_fingerprint=replacement)
    if field_name == "source_fingerprint":
        incompatible = replace(record, source_fingerprint=replacement)
    elif field_name == "framework_version":
        incompatible = replace(record, framework_version=replacement)

    with pytest.raises(ConfigurationError, match=field_name) as captured:
        validate_run_checkpoint(tmp_path, record=incompatible)

    message = str(captured.value)
    assert f"checkpoint_location={_record_path(tmp_path)}" in message
    assert f"checkpoint={getattr(record, field_name)!r}" in message
    assert f"current={getattr(incompatible, field_name)!r}" in message
    assert "Recovery:" in message
    assert "existing checkpoint was not modified" in message


def test_validate_run_plan_rejects_different_logical_identity() -> None:
    record = _record()

    with pytest.raises(ConfigurationError, match="run_id") as run_error:
        validate_run_plan(record, run_id="run-2", plan_fingerprint=record.plan_fingerprint)
    assert "checkpoint='run-1', current='run-2'" in str(run_error.value)

    checkpoint_path = Path("/tmp/example-checkpoint/run.json")
    with pytest.raises(ConfigurationError, match="plan_fingerprint") as plan_error:
        validate_run_plan(
            record,
            run_id=record.run_id,
            plan_fingerprint="plan-2",
            checkpoint_path=checkpoint_path,
        )
    message = str(plan_error.value)
    assert "checkpoint='plan-1', current='plan-2'" in message
    assert "Recipe, Reader dataset path" in message
    assert f"checkpoint_location={checkpoint_path}" in message
    assert "use a new run_id/checkpoint directory" in message


def test_validate_run_checkpoint_rejects_corrupt_record(tmp_path: Path) -> None:
    path = _record_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")

    with pytest.raises(DataInvariantError, match="failed to read run checkpoint"):
        validate_run_checkpoint(tmp_path, record=_record())


def test_validate_run_checkpoint_rejects_unknown_schema(tmp_path: Path) -> None:
    record = _record()
    path = create_run_checkpoint(tmp_path, record=record)
    payload = record.to_dict()
    payload["schema_version"] = "99"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DataInvariantError, match="unsupported run checkpoint schema_version"):
        create_run_checkpoint(tmp_path, record=record)
