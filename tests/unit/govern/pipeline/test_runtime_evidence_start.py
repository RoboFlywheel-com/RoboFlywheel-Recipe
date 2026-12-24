from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import cast

import pytest

from recipe.common.core import ConfigurationError
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.evidence.models import EvidenceBundleManifest, EvidenceCompleteness
from recipe.common.observability.evidence.recorder import RunEvidenceRecorder
from recipe.common.observability.evidence.run_models import RunEvidenceManifest, RunEvidenceSummary
from recipe.common.storage import (
    PosixArtifactStore,
    StorageScope,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
)
from recipe.govern.observability.evidence.runtime import RuntimeEvidenceSession
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec


class _RecordingIncidentRecorder:
    def __init__(self) -> None:
        self.incidents: list[IncidentRecord] = []

    def trigger_incident(self, incident: IncidentRecord) -> None:
        self.incidents.append(incident)


def _empty_dataset(root: Path) -> Path:
    dataset = root / "dataset"
    metadata = dataset / "meta"
    metadata.mkdir(parents=True)
    (metadata / "info.json").write_text(
        json.dumps(
            {
                "chunks_size": 1000,
                "codebase_version": "v2.1",
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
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
    (metadata / "episodes.jsonl").write_text("", encoding="utf-8")
    (metadata / "tasks.jsonl").write_text("", encoding="utf-8")
    return dataset


def _recipe(dataset: Path) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "runtime-evidence",
            "reader": {
                "type": "lerobot",
                "paths": [str(dataset)],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )


def _runtime(tmp_path: Path, environment: dict[str, str]) -> Runtime:
    return Runtime(
        stores=StoreSet(
            {
                "workspace": PosixArtifactStore(
                    tmp_path.resolve(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            },
            transfer_budget=TransferBudget(TransferStorageProfile()),
        ),
        governance_scratch_root=tmp_path / "scratch",
        environment=environment,
    )


def test_cleanup_failure_freezes_warning_incident_without_terminating(tmp_path: Path) -> None:
    recorder = _RecordingIncidentRecorder()
    session = RuntimeEvidenceSession(
        run_id="cleanup-warning-run",
        recorder=cast(RunEvidenceRecorder, recorder),
        source_root=tmp_path,
        deployment_profile={},
        cpu_count=None,
        object_store_memory_bytes=None,
        started_at="2026-09-09T00:00:00Z",
        started_monotonic=time.monotonic(),
        _started=True,
    )

    session.record_cleanup_failure(RuntimeError("cleanup failed token=super-secret"))

    assert len(recorder.incidents) == 1
    incident = recorder.incidents[0]
    assert incident.trigger == "cleanup.failure"
    assert incident.severity.value == "warning"
    assert incident.failure_signature.category == "cleanup_failure"
    assert incident.stage_name == "post_writer_cleanup"
    assert incident.action == "continue"
    assert "super-secret" not in incident.message


def test_runtime_starts_evidence_after_source_identity_is_frozen(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    dataset = _empty_dataset(tmp_path)
    result = _runtime(
        tmp_path,
        {
            "EC_RUN_DIR": str(run_root),
            "EC_EVIDENCE_SAMPLE_SECONDS": "60",
        },
    ).run(_recipe(dataset), run_id="evidence-run")

    evidence = resolve_run_control_paths("evidence-run", run_root=run_root).directory / "evidence"
    manifest = RunEvidenceManifest.from_dict(
        json.loads((evidence / "run-manifest.json").read_text(encoding="utf-8"))
    )
    summary = RunEvidenceSummary.from_dict(
        json.loads((evidence / "run-summary.json").read_text(encoding="utf-8"))
    )
    bundle = EvidenceBundleManifest.from_dict(
        json.loads((evidence / "bundle-manifest.json").read_text(encoding="utf-8"))
    )

    assert result.run_id == manifest.run_id == summary.run_id == "evidence-run"
    assert manifest.plan.execution_plan_digest.endswith(result.plan.fingerprint)
    assert len(manifest.datasets) == 1
    assert manifest.datasets[0].episode_count == 0
    assert summary.outcome == "succeeded"
    assert summary.stages[0].stage_name == "run.total"
    assert summary.stages[0].input_count == 0
    assert [stage.stage_name for stage in summary.stages[1:]] == [
        stage.name for stage in result.plan.stages
    ]
    assert all(stage.wall_time_seconds is None for stage in summary.stages[1:])
    assert summary.resource_high_watermarks
    assert bundle.completeness is EvidenceCompleteness.COMPLETE
    assert bundle.missing == ()
    qualification = json.loads(
        (evidence / "storage-qualification.json").read_text(encoding="utf-8")
    )
    assert qualification["schema_version"] == "storage-qualification/v1"
    assert qualification["run_id"] == "evidence-run"
    assert qualification["stores"][0]["store_name"] == "workspace"
    assert qualification["stores"][0]["exact_key_verified"] is True
    assert str(tmp_path) not in json.dumps(qualification)
    assert all(
        item.path != "storage-qualification.json"
        or item.schema_version == "storage-qualification/v1"
        for item in bundle.files
    )
    assert any(item.path == "storage-qualification.json" for item in bundle.files)
    effective_plan = json.loads(
        (run_root / "runs/evidence-run/runtime-plan.json").read_text(encoding="utf-8")
    )
    assert effective_plan["resolved_output_plan"]["datasets"][0]["dataset_uri"] == (
        dataset.resolve().as_uri()
    )
    transfer_report = json.loads(
        (run_root / "runs/evidence-run/transfer-budget.json").read_text(encoding="utf-8")
    )
    publication_report = json.loads(
        (run_root / "runs/evidence-run/publication-queue.json").read_text(encoding="utf-8")
    )
    plan_store_visibility = json.loads(
        (run_root / "runs/evidence-run/plan-store-visibility.json").read_text(encoding="utf-8")
    )
    assert transfer_report["profile"]["max_concurrent_requests"] == 16
    assert transfer_report["metrics"]["peak_active_requests"] == 0
    assert transfer_report["limits_satisfied"] is True
    assert transfer_report["limits"] == {
        "pending_transfers": True,
        "requests": True,
        "upload_requests": True,
    }
    assert transfer_report["environment"]["python_version"]
    assert publication_report["metrics"] == {
        "completed_datasets": 1,
        "dataset_count": 1,
        "failed_datasets": 0,
        "max_active_datasets_observed": 1,
    }
    assert publication_report["limits_satisfied"] is True
    assert plan_store_visibility["status"] == "not_required"
    assert plan_store_visibility["scope"] == "node_local"


def test_finalized_checkpoint_short_circuit_recreates_complete_evidence(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "checkpoints"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_root),
        "EC_RUN_DIR": str(tmp_path / "runs"),
        "EC_EVIDENCE_SAMPLE_SECONDS": "60",
    }
    recipe = _recipe(_empty_dataset(tmp_path))
    runtime = _runtime(tmp_path, environment)

    first = runtime.run(recipe, run_id="finalized-evidence-run")
    evidence = (
        resolve_run_control_paths("finalized-evidence-run", environment=environment).directory
        / "evidence"
    )
    shutil.rmtree(evidence)

    resumed = runtime.run(recipe, run_id="finalized-evidence-run")

    summary = RunEvidenceSummary.from_dict(
        json.loads((evidence / "run-summary.json").read_text(encoding="utf-8"))
    )
    bundle = EvidenceBundleManifest.from_dict(
        json.loads((evidence / "bundle-manifest.json").read_text(encoding="utf-8"))
    )
    assert resumed.output.to_dict() == first.output.to_dict()
    assert resumed.execution.outputs == ()
    assert summary.outcome == "succeeded"
    assert bundle.completeness is EvidenceCompleteness.COMPLETE


def test_runtime_evidence_can_be_disabled_without_creating_directory(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    result = _runtime(
        tmp_path,
        {
            "EC_RUN_DIR": str(run_root),
            "EC_EVIDENCE_ENABLED": "off",
        },
    ).run(_recipe(_empty_dataset(tmp_path)), run_id="disabled-run")

    assert result.run_id == "disabled-run"
    assert not (
        resolve_run_control_paths("disabled-run", run_root=run_root).directory / "evidence"
    ).exists()


def test_runtime_rejects_invalid_evidence_environment_at_boundary(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"

    with pytest.raises(ConfigurationError, match="retired Evidence"):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_EVIDENCE_RING_SLOTS": "999",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="invalid-evidence-config")

    assert not resolve_run_control_paths(
        "invalid-evidence-config", run_root=run_root
    ).directory.exists()


def test_runtime_continues_when_evidence_identity_creation_fails(
    tmp_path: Path, monkeypatch
) -> None:
    from recipe.govern.observability.evidence import runtime as runtime_evidence

    def fail_manifest(**_kwargs: object) -> RunEvidenceManifest:
        raise OSError("injected evidence identity failure")

    monkeypatch.setattr(runtime_evidence, "build_frozen_run_evidence_manifest", fail_manifest)
    run_root = tmp_path / "runs"

    result = _runtime(
        tmp_path,
        {"EC_RUN_DIR": str(run_root)},
    ).run(_recipe(_empty_dataset(tmp_path)), run_id="degraded-run")

    assert result.output.total_episodes == 0
    assert not (
        resolve_run_control_paths("degraded-run", run_root=run_root).directory
        / "evidence/run-manifest.json"
    ).exists()


def test_runtime_failure_freezes_generic_incident_before_partial_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.pipeline import runtime as runtime_module

    def fail_finalize(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("injected failure token=super-secret")

    monkeypatch.setattr(runtime_module, "_finalize_writer", fail_finalize)
    run_root = tmp_path / "runs"

    with pytest.raises(RuntimeError, match="injected failure"):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_EVIDENCE_SAMPLE_SECONDS": "60",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="failed-run")

    evidence = resolve_run_control_paths("failed-run", run_root=run_root).directory / "evidence"
    incident_directories = tuple((evidence / "incidents").iterdir())
    assert len(incident_directories) == 1
    incident = IncidentRecord.from_dict(
        json.loads((incident_directories[0] / "incident.json").read_text(encoding="utf-8"))
    )
    incident_bundle = EvidenceBundleManifest.from_dict(
        json.loads((incident_directories[0] / "bundle-manifest.json").read_text(encoding="utf-8"))
    )
    run_bundle = EvidenceBundleManifest.from_dict(
        json.loads((evidence / "bundle-manifest.json").read_text(encoding="utf-8"))
    )

    assert incident.run_id == "failed-run"
    assert incident.trigger == "runtime.exception"
    assert incident.failure_signature.category == "runtime_exception"
    assert incident.stage_name == "runtime"
    assert incident.action == "terminate"
    assert incident.exception_type == "RuntimeError"
    assert incident.message == "injected failure token=<redacted>"
    assert incident.missing == (
        "episode_samples",
        "load_context",
        "log_pointers",
        "topology_context",
    )
    assert incident_bundle.completeness is EvidenceCompleteness.PARTIAL
    assert "repro_manifest" in incident_bundle.missing
    assert run_bundle.completeness is EvidenceCompleteness.PARTIAL
    assert "run_failed_before_summary" in run_bundle.missing
    assert not (evidence / "run-summary.json").exists()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MemoryError("allocation failed"), ("cpu_oom", "oom.cpu")),
        (
            RuntimeError(
                "Ray memory monitor killed this worker because the node was low on memory"
            ),
            ("ray_memory_monitor_oom", "oom.ray_memory_monitor"),
        ),
        (RuntimeError("ordinary failure"), ("runtime_exception", "runtime.exception")),
    ],
)
def test_runtime_exception_classification_distinguishes_oom_types(
    error: BaseException, expected: tuple[str, str]
) -> None:
    from recipe.executor.oom import extract_oom_evidence
    from recipe.govern.observability.evidence.runtime import _classify_runtime_exception

    assert _classify_runtime_exception(error, oom_evidence=extract_oom_evidence(error)) == expected


def test_runtime_cuda_oom_incident_keeps_stage_and_worker_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.executor.oom import OomExecutionError
    from recipe.govern.pipeline import runtime as runtime_module

    def fail_finalize(*_args: object, **_kwargs: object) -> object:
        raise OomExecutionError(
            "CUDA out of memory",
            stage_name="embedding",
            episode_uids=("episode-1",),
            worker_id="worker-7",
        )

    monkeypatch.setattr(runtime_module, "_finalize_writer", fail_finalize)
    run_root = tmp_path / "runs"

    with pytest.raises(OomExecutionError, match="CUDA out of memory"):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_EVIDENCE_SAMPLE_SECONDS": "60",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="cuda-oom-run")

    evidence = resolve_run_control_paths("cuda-oom-run", run_root=run_root).directory / "evidence"
    incident_directory = next((evidence / "incidents").iterdir())
    incident = IncidentRecord.from_dict(
        json.loads((incident_directory / "incident.json").read_text(encoding="utf-8"))
    )

    assert incident.trigger == "oom.cuda"
    assert incident.failure_signature.category == "cuda_oom"
    assert incident.stage_name == "embedding"
    assert incident.topology.worker_ids == ("worker-7",)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            RuntimeError("worker exited (backend_error=WorkerCrashedError)"),
            ("worker_loss", "worker.loss"),
        ),
        (RuntimeError("the actor died unexpectedly"), ("worker_loss", "worker.loss")),
        (RuntimeError("cluster node lost during execution"), ("node_loss", "node.loss")),
    ],
)
def test_runtime_exception_classification_distinguishes_worker_and_node_loss(
    error: BaseException, expected: tuple[str, str]
) -> None:
    from recipe.govern.observability.evidence.runtime import _classify_runtime_exception

    assert _classify_runtime_exception(error, oom_evidence=None) == expected


def test_runtime_worker_loss_is_persisted_as_specific_incident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.pipeline import runtime as runtime_module

    class WorkerCrashedError(RuntimeError):
        pass

    def fail_finalize(*_args: object, **_kwargs: object) -> object:
        raise WorkerCrashedError("worker crashed while finalizing")

    monkeypatch.setattr(runtime_module, "_finalize_writer", fail_finalize)
    run_root = tmp_path / "runs"

    with pytest.raises(WorkerCrashedError):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_EVIDENCE_SAMPLE_SECONDS": "60",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="worker-loss-run")

    evidence = (
        resolve_run_control_paths("worker-loss-run", run_root=run_root).directory / "evidence"
    )
    incident_directory = next((evidence / "incidents").iterdir())
    incident = IncidentRecord.from_dict(
        json.loads((incident_directory / "incident.json").read_text(encoding="utf-8"))
    )

    assert incident.trigger == "worker.loss"
    assert incident.failure_signature.category == "worker_loss"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            __import__(
                "recipe.executor.oom", fromlist=["OomCircuitBreakerError"]
            ).OomCircuitBreakerError(
                "OOM Stage circuit breaker is open",
                backend_error_type="OutOfMemory",
                run_id="run-1",
                stage_names=("embedding",),
                max_attempts=4,
            ),
            ("oom_breaker", "breaker.oom"),
        ),
        (
            __import__(
                "recipe.common.core.errors", fromlist=["WorkerExecutionError"]
            ).WorkerExecutionError(
                "backend recovery exhausted",
                backend_error_type="InfrastructureError",
                stage_names=("decode",),
                max_attempts=3,
            ),
            ("retry_exhausted", "retry.exhausted"),
        ),
    ],
)
def test_runtime_exception_classification_distinguishes_retry_and_breaker(
    error: BaseException, expected: tuple[str, str]
) -> None:
    from recipe.executor.oom import extract_oom_evidence
    from recipe.govern.observability.evidence.runtime import _classify_runtime_exception

    assert _classify_runtime_exception(error, oom_evidence=extract_oom_evidence(error)) == expected


def test_runtime_oom_breaker_incident_keeps_stage_and_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.executor.oom import OomCircuitBreakerError
    from recipe.govern.pipeline import runtime as runtime_module

    def fail_finalize(*_args: object, **_kwargs: object) -> object:
        raise OomCircuitBreakerError(
            "OOM Stage circuit breaker is open",
            backend_error_type="OutOfMemory",
            run_id="breaker-run",
            stage_names=("embedding",),
            max_attempts=4,
        )

    monkeypatch.setattr(runtime_module, "_finalize_writer", fail_finalize)
    run_root = tmp_path / "runs"

    with pytest.raises(OomCircuitBreakerError, match="circuit breaker"):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_EVIDENCE_SAMPLE_SECONDS": "60",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="breaker-run")

    evidence = resolve_run_control_paths("breaker-run", run_root=run_root).directory / "evidence"
    incident_directory = next((evidence / "incidents").iterdir())
    incident = IncidentRecord.from_dict(
        json.loads((incident_directory / "incident.json").read_text(encoding="utf-8"))
    )

    assert incident.trigger == "breaker.oom"
    assert incident.failure_signature.category == "oom_breaker"
    assert incident.stage_name == "embedding"
    assert incident.attempt == 4


def test_runtime_exception_classification_recognizes_checkpoint_failure() -> None:
    from recipe.govern.checkpoint import CheckpointBatchLimitError
    from recipe.govern.observability.evidence.runtime import _classify_runtime_exception

    error = CheckpointBatchLimitError("commit", "bytes", 2, 1)

    assert _classify_runtime_exception(error, oom_evidence=None) == (
        "checkpoint_failure",
        "checkpoint.failure",
    )


def test_runtime_checkpoint_failure_is_persisted_with_checkpoint_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.checkpoint import CheckpointBatchLimitError
    from recipe.govern.pipeline import runtime as runtime_module

    def fail_checkpoint(*_args: object, **_kwargs: object) -> None:
        raise CheckpointBatchLimitError("commit", "bytes", 2, 1)

    monkeypatch.setattr(runtime_module, "create_run_checkpoint", fail_checkpoint)
    run_root = tmp_path / "runs"

    with pytest.raises(CheckpointBatchLimitError, match="exceeds bytes"):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
                "EC_EVIDENCE_SAMPLE_SECONDS": "60",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="checkpoint-failure-run")

    evidence = (
        resolve_run_control_paths(
            "checkpoint-failure-run",
            environment={
                "EC_RUN_DIR": str(run_root),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).directory
        / "evidence"
    )
    incident_directory = next((evidence / "incidents").iterdir())
    incident = IncidentRecord.from_dict(
        json.loads((incident_directory / "incident.json").read_text(encoding="utf-8"))
    )

    assert incident.trigger == "checkpoint.failure"
    assert incident.failure_signature.category == "checkpoint_failure"
    assert incident.stage_name == "checkpoint"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            __import__(
                "recipe.govern.governance", fromlist=["CatalogProjectionError"]
            ).CatalogProjectionError("catalog projection failed"),
            ("catalog_projection_failure", "catalog.projection.failure"),
        ),
        (
            __import__(
                "recipe.govern.governance", fromlist=["CatalogPublicationError"]
            ).CatalogPublicationError("catalog publication failed"),
            ("catalog_publication_failure", "catalog.publish.failure"),
        ),
        (
            __import__(
                "recipe.govern.governance", fromlist=["AnnotationPublicationError"]
            ).AnnotationPublicationError("annotation publication failed", failed_format="jsonl"),
            ("annotation_publication_failure", "annotation.publish.failure"),
        ),
    ],
)
def test_runtime_exception_classification_distinguishes_output_boundaries(
    error: BaseException, expected: tuple[str, str]
) -> None:
    from recipe.govern.observability.evidence.runtime import _classify_runtime_exception

    assert _classify_runtime_exception(error, oom_evidence=None) == expected


def test_runtime_catalog_publication_failure_is_persisted_with_boundary_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.governance import CatalogPublicationError
    from recipe.govern.pipeline import runtime as runtime_module

    def fail_finalize(*_args: object, **_kwargs: object) -> object:
        raise CatalogPublicationError("catalog publication failed")

    monkeypatch.setattr(runtime_module, "_finalize_writer", fail_finalize)
    run_root = tmp_path / "runs"

    with pytest.raises(CatalogPublicationError, match="publication failed"):
        _runtime(
            tmp_path,
            {
                "EC_RUN_DIR": str(run_root),
                "EC_EVIDENCE_SAMPLE_SECONDS": "60",
            },
        ).run(_recipe(_empty_dataset(tmp_path)), run_id="catalog-failure-run")

    evidence = (
        resolve_run_control_paths("catalog-failure-run", run_root=run_root).directory / "evidence"
    )
    incident_directory = next((evidence / "incidents").iterdir())
    incident = IncidentRecord.from_dict(
        json.loads((incident_directory / "incident.json").read_text(encoding="utf-8"))
    )

    assert incident.trigger == "catalog.publish.failure"
    assert incident.failure_signature.category == "catalog_publication_failure"
    assert incident.stage_name == "catalog.publish"


def test_disabled_evidence_session_carries_real_observations_and_persists_nothing(
    tmp_path: Path,
) -> None:
    before = time.monotonic()
    session = RuntimeEvidenceSession.disabled(run_id="degraded-run", source_root=tmp_path)

    assert session.enabled is False
    assert session.has_persisted_manifest is False
    assert session.started_at != "1970-01-01T00:00:00Z"
    assert session.started_monotonic >= before
    session.finish(total_episodes=3, failures=[], skipped=[])
    assert list(tmp_path.iterdir()) == []
