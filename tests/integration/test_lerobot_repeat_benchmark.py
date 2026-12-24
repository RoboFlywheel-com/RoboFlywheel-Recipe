from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import load_deployment_fixture, load_repeat_fixture
from tests.lerobot_test_data import write_lerobot_dataset

from recipe import run
from recipe.common.core.errors import WorkerExecutionError
from recipe.deployment import load_deployment_profile
from recipe.executor.ray_data import RayDataExecutor
from recipe.executor.ray_data.dataset_admission import DatasetTaskAdmission
from recipe.govern.checkpoint import load_run_checkpoint
from recipe.govern.checkpoint.result_shards import ResultShardCommitStore
from recipe.govern.pipeline import distributed_result_runtime
from recipe.govern.pipeline.replay_decoder import ReplayDecoder
from recipe.govern.stages.writers import GovernanceFinalizationSession

pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]


def test_repeated_dataset_completes_writer_catalog_and_resume(tmp_path: Path) -> None:
    source = tmp_path / "source" / "sample"
    write_lerobot_dataset(source, episode_count=2, frames_per_episode=1)
    workspace = tmp_path / "workspace"
    recipe = yaml.safe_load((load_repeat_fixture()).read_text(encoding="utf-8"))
    recipe["govern"]["repeat_benchmark"]["reader"]["paths"] = [source.as_uri()] * 3
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")

    deployment = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    deployment["paths"]["local_root"] = str(workspace)
    deployment["paths"]["worker_root"] = str(Path(str(workspace / "cache")).parent)
    deployment["storage"]["sources"][0]["root_uri"] = source.as_uri()
    deployment["storage"]["publication"]["root_uri"] = (workspace / "publication").as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")

    first = run(recipe_path, deployment_path, execution_id="repeat-benchmark-test")
    assert first.status == "executed"
    assert first.modules["govern.repeat_benchmark"] == "executed"
    receipt_root = workspace / "publication/receipts/govern"
    receipt = json.loads(
        (receipt_root / f"{first.receipts['govern.repeat_benchmark']}.json").read_text()
    )
    assert receipt["coverage"] == 6
    assert len(receipt["catalogs"]) == 1
    catalog_path = next((workspace / "publication/collections").rglob("catalog_manifest.json"))
    catalog = json.loads(catalog_path.read_text())
    assert len(catalog["query_profile"]["outputs"]) == 101

    resumed = run(recipe_path, deployment_path, execution_id="repeat-benchmark-reuse")
    assert resumed.status == "executed"
    assert resumed.modules["govern.repeat_benchmark"] == "executed"
    assert resumed.receipts != first.receipts
    same_execution = run(recipe_path, deployment_path, execution_id="repeat-benchmark-reuse")
    assert same_execution.status == "executed"
    assert same_execution.receipts == resumed.receipts


@pytest.mark.parametrize("interruption_point", ["finalization", "lost_commit_ack"])
def test_batched_ray_writer_preserves_rows_and_recovers_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interruption_point: str
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=9, frames_per_episode=1)
    recipe = yaml.safe_load(load_repeat_fixture().read_text())
    recipe["govern"]["repeat_benchmark"]["reader"]["paths"] = [source.as_uri()]
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    module = "govern.repeat_benchmark"

    def deployment_path(name: str, writer_batch_size: int | None = None) -> Path:
        workspace = tmp_path / name
        deployment = load_deployment_profile(str(load_deployment_fixture())).to_dict()
        deployment["paths"].update(
            local_root=str(workspace / "local"),
            worker_root=str(workspace / "worker"),
            shared_root=str(workspace / "shared"),
            workspace="shared",
        )
        deployment["storage"]["sources"][0]["root_uri"] = source.as_uri()
        deployment["storage"]["publication"]["root_uri"] = (workspace / "publication").as_uri()
        deployment["execution"]["max_episodes_per_task"] = 1
        if writer_batch_size is not None:
            deployment["execution"]["stage_overrides"] = {
                f"{module}/governance_writer": {"task_batch_size": writer_batch_size}
            }
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(deployment))
        return path

    def read_governance(name: str, receipt_id: str):
        receipt_path = tmp_path / name / "publication/receipts/govern" / f"{receipt_id}.json"
        receipt = json.loads(receipt_path.read_text())
        assert receipt["coverage"] == 9
        (dataset,) = receipt["datasets"]
        uri = urlsplit(dataset["artifact_ref"]["location"]["uri"])
        assert uri.scheme == "file"
        return pq.read_table(Path(unquote(uri.path)))

    def read_writer_metrics(directory: Path):
        timing = json.loads((directory / "status.json").read_text())["timing"]
        (writer,) = (stage for stage in timing["stages"] if stage["name"] == "governance_writer")
        processing = json.loads((directory / "batch-ingestion.json").read_text())[
            "result_processing"
        ]
        return timing, writer, processing

    baseline = run(recipe_path, deployment_path("baseline"), execution_id="baseline")
    assert baseline.status == "executed"
    baseline_rows = read_governance("baseline", baseline.receipts[module])
    baseline_directory = tmp_path / "baseline/shared/runs/baseline.repeat_benchmark"
    _, writer, processing = read_writer_metrics(baseline_directory)
    assert (writer["batch_count"], writer["attempt_count"], writer["retry_count"]) == (9, 9, 0)
    assert processing["checkpoint_transactions"] == processing["committed_tasks"] == 9
    assert processing["largest_checkpoint_commit_batch"] == 1

    batched = deployment_path("batched", 4)
    run_id = "batched.repeat_benchmark"
    run_directory = tmp_path / "batched/shared/runs" / run_id
    failure = f"test interruption at {interruption_point}"
    wait_for_commit = distributed_result_runtime.get_with_cancellation

    def interrupt_before_run_finalization(self):
        raise RuntimeError(failure)

    def interrupt_after_durable_commit(reference, cancelled):
        wait_for_commit(reference, cancelled)
        raise RuntimeError(failure)

    with monkeypatch.context() as interruption:
        if interruption_point == "finalization":
            interruption.setattr(
                GovernanceFinalizationSession, "finish", interrupt_before_run_finalization
            )
        else:
            interruption.setattr(
                distributed_result_runtime, "get_with_cancellation", interrupt_after_durable_commit
            )
        first = run(recipe_path, batched, execution_id="batched")
    assert first.status == "failed"
    errors = tmp_path / "batched/shared/executions/batched/errors.jsonl"
    assert failure in errors.read_text()
    assert not tuple((tmp_path / "batched/publication/receipts/govern").glob("*.json"))

    checkpoint = tmp_path / "batched/local/checkpoints"
    record = load_run_checkpoint(checkpoint, run_id=run_id)
    assert record is not None
    with ResultShardCommitStore(
        checkpoint,
        run_id=run_id,
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=record.source_fingerprint,
        map_size=16 * 1024**2,
    ) as store:
        committed_ids = [task.task_id for shard in store.iter_shards() for task in shard.tasks]
    assert len(committed_ids) == len(set(committed_ids))
    assert 0 < len(committed_ids) <= 9

    status_path = run_directory / "status.json"
    timing = json.loads(status_path.read_text())["timing"]
    if interruption_point == "finalization":
        _, writer, processing = read_writer_metrics(run_directory)
        assert (writer["batch_count"], writer["attempt_count"], writer["retry_count"]) == (3, 9, 0)
        assert processing["committed_tasks"] == len(committed_ids) == 9
        assert 1 < processing["largest_checkpoint_commit_batch"] <= 4
        assert 3 <= processing["checkpoint_transactions"] < 9
    else:
        assert len(committed_ids) < 9

    resumed = run(recipe_path, batched, execution_id="batched")
    assert resumed.status == "executed"
    status = json.loads(status_path.read_text())
    assert status["timing"]["attempt_id"] != timing["attempt_id"]
    progress = status["progress"]
    assert progress["restored_episodes"] == len(committed_ids)
    assert progress["processed_episodes"] == 9 - len(committed_ids)
    assert progress["unresolved_episodes"] == 0
    rows = read_governance("batched", resumed.receipts[module])
    assert len(rows["episode_uid"].unique()) == 9
    assert rows["source_order"].to_pylist() == list(range(9))
    assert rows["run_id"].unique().to_pylist() == ["batched.repeat_benchmark"]
    assert rows.drop(["run_id"]).equals(baseline_rows.drop(["run_id"]))


@pytest.mark.parametrize(
    ("annotation", "worker_retry"),
    [
        ("none", False),
        ("existing", False),
        ("missing", False),
        ("existing", True),
        ("subtask_existing", False),
        ("subtask_missing", False),
        ("unavailable", False),
        ("verification_missing", False),
    ],
)
def test_shared_workspace_resumes_complete_tasks_with_local_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, annotation: str, worker_retry: bool
) -> None:
    source = tmp_path / "source"
    for name in ("first", "second"):
        write_lerobot_dataset(source / name, episode_count=2, frames_per_episode=1)
    recipe = yaml.safe_load((load_repeat_fixture()).read_text())
    recipe["govern"]["repeat_benchmark"]["reader"]["paths"] = [
        (source / name).as_uri() for name in ("first", "second")
    ]
    if annotation.startswith("subtask_"):
        import recipe.govern.registry as registry
        from recipe.common.core.registry import ComponentKind, component
        from recipe.govern.governance.annotation import DerivationResult, DerivedEpisodeSpec
        from recipe.govern.stages.operators.subtask_annotation import SubtaskAnnotationOperator

        @component(
            name="subtask_annotation",
            kind=ComponentKind.OPERATOR,
            inject=("media_accessor_factory",),
        )
        class StubSubtaskAnnotationOperator(SubtaskAnnotationOperator):
            def _annotate_episode(self, episode):
                # Keep the real task/derivation contract, replacing only VLM work.
                episode.metadata.setdefault("operator_results", {})["video_keyframe_detection"] = {
                    "producer": {"name": "test-keyframes"}
                }
                return DerivationResult(
                    children=(
                        DerivedEpisodeSpec(
                            child_key="segment-0",
                            order=0,
                            view_ref=None,
                            field_patch={},
                            media_patch={},
                            metadata_patch={"annotation": {"streams": ["camera"]}},
                        ),
                    )
                )

        original_discover = registry.discover_components

        def discover_with_stub(packages):
            return tuple(
                StubSubtaskAnnotationOperator if factory is SubtaskAnnotationOperator else factory
                for factory in original_discover(packages)
            )

        monkeypatch.setattr(registry, "discover_components", discover_with_stub)
        recipe["govern"]["repeat_benchmark"]["pipeline"].append(
            {
                "subtask_annotation": {"model": "stub", "base_url": "http://localhost:8000/v1"},
                "outputs": {"tags": ["derived"]},
            }
        )
    elif annotation != "none":
        recipe["govern"]["repeat_benchmark"]["pipeline"].append(
            {"example_derivation": {}, "outputs": {"tags": ["derived"]}}
        )
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    local = tmp_path / "local"
    shared = tmp_path / "shared"
    publication = tmp_path / "publication"
    deployment = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    deployment["paths"].update(
        local_root=str(local),
        worker_root=str(tmp_path / "worker"),
        shared_root=str(shared),
        workspace="shared",
    )
    deployment["storage"]["sources"][0]["root_uri"] = source.as_uri()
    deployment["storage"]["publication"]["root_uri"] = publication.as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment))

    admission_paths = []
    real_init = DatasetTaskAdmission.__init__

    def record_admission(self, **kwargs):
        real_init(self, **kwargs)
        path = kwargs["index_path"]
        assert path.is_relative_to(local)
        assert not path.is_relative_to(shared)
        with sqlite3.connect(path) as database:
            tables = database.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        assert ("uid",) not in tables
        admission_paths.append(str(path))

    monkeypatch.setattr(DatasetTaskAdmission, "__init__", record_admission)
    real_finish = GovernanceFinalizationSession.finish

    def interrupt_before_finalization(self):
        raise RuntimeError("interrupt after Task commits before Run finalization")

    from recipe.govern.checkpoint.result_shards import ResultShardFiles

    def reject_shard_replay(*args, **kwargs):
        raise AssertionError("settled Dataset must not replay committed result rows")

    expected_admissions = 2
    if worker_retry:
        real_execute = RayDataExecutor.execute_dataset_task_stream
        attempts = 0

        def interrupt_after_commits(self, *args, **kwargs):
            nonlocal attempts
            attempts += 1
            result = real_execute(self, *args, **kwargs)
            if attempts == 1:
                monkeypatch.setattr(ResultShardFiles, "iter_results", reject_shard_replay)
                monkeypatch.setattr(ReplayDecoder, "submit", reject_shard_replay)
                raise WorkerExecutionError("interrupt after committed Tasks")
            return result

        monkeypatch.setattr(RayDataExecutor, "execute_dataset_task_stream", interrupt_after_commits)
    else:
        monkeypatch.setattr(GovernanceFinalizationSession, "finish", interrupt_before_finalization)
        first = run(recipe_path, deployment_path, execution_id="shared-workspace-recovery")
        assert first.status == "failed"
        errors = shared / "executions/shared-workspace-recovery/errors.jsonl"
        assert json.loads(errors.read_text().splitlines()[-1])["message"] == (
            "interrupt after Task commits before Run finalization"
        )
        assert len(admission_paths) == 1
        monkeypatch.setattr(GovernanceFinalizationSession, "finish", real_finish)
        monkeypatch.setattr(ResultShardFiles, "iter_results", reject_shard_replay)
        monkeypatch.setattr(ReplayDecoder, "submit", reject_shard_replay)
        if annotation in {"missing", "subtask_missing"}:
            annotation_files = list(publication.rglob("annotations/*.parquet"))
            assert len(annotation_files) == 2
            missing = annotation_files[0]
            remaining_annotations = {path: path.read_bytes() for path in annotation_files[1:]}
            backup = missing.rename(tmp_path / "saved-annotation.parquet")
            incomplete = run(recipe_path, deployment_path, execution_id="shared-workspace-recovery")
            assert incomplete.status == "failed" and incomplete.receipts == {}
            error = json.loads(errors.read_text().splitlines()[-1])
            assert error["error_type"] == "StorageNotFoundError"
            assert missing.resolve().as_uri() in error["message"]
            assert not missing.exists()
            assert not (errors.parent / "modules/govern/repeat_benchmark/result.json").exists()
            assert all(
                path.read_bytes() == content for path, content in remaining_annotations.items()
            )
            backup.rename(missing)
            expected_admissions = len(admission_paths) + 1

    if annotation in {"unavailable", "verification_missing"}:
        from recipe.common.storage import PosixArtifactStore, VerificationLevel
        from recipe.common.storage.models import VerificationResult, VerificationStatus

        verify = PosixArtifactStore.verify
        before = {path: path.read_bytes() for path in publication.rglob("annotations/*.parquet")}

        def unavailable(self, ref, *, level=VerificationLevel.IDENTITY):
            if "/annotations/" in ref.location.uri:
                return VerificationResult(
                    valid=False,
                    level=level,
                    status=VerificationStatus.UNAVAILABLE
                    if annotation == "unavailable"
                    else VerificationStatus.MISSING,
                    message="temporary annotation verification failure",
                )
            return verify(self, ref, level=level)

        with monkeypatch.context() as context:
            context.setattr(PosixArtifactStore, "verify", unavailable)
            admitted_before = len(admission_paths)
            failed = run(recipe_path, deployment_path, execution_id="shared-workspace-recovery")
        assert failed.status == "failed"
        assert len(admission_paths) == admitted_before
        error = json.loads(errors.read_text().splitlines()[-1])
        assert (
            "Annotation recovery verification unavailable"
            if annotation == "unavailable"
            else "Annotation recovery file missing"
        ) in error["message"]
        assert "temporary annotation verification failure" in error["message"]
        assert all(path.read_bytes() == content for path, content in before.items())
    resumed = run(recipe_path, deployment_path, execution_id="shared-workspace-recovery")
    assert resumed.status == "executed"
    if worker_retry:
        assert attempts == 2
    status_path = shared / "runs/shared-workspace-recovery.repeat_benchmark/status.json"
    status = json.loads(status_path.read_text())
    progress = status["progress"]
    assert progress["restored_episodes"] == 4
    assert progress["processed_episodes"] == 0
    assert progress["unresolved_episodes"] == 0
    receipt = json.loads(
        (
            publication / "receipts/govern" / f"{resumed.receipts['govern.repeat_benchmark']}.json"
        ).read_text()
    )
    assert receipt["coverage"] == 4
    if annotation != "none":
        assert len(receipt["annotations"]) == 2
        assert len({item["dataset_id"] for item in receipt["annotations"]}) == 2
        assert sum(item["row_count"] for item in receipt["annotations"]) == 4
    assert len(admission_paths) == expected_admissions
    assert all(not Path(path).exists() for path in admission_paths)
    (tmp_path / "admission-recovery.json").write_text(
        json.dumps(
            {"admission_paths": admission_paths, "progress": progress, "receipt": receipt}, indent=2
        )
    )
