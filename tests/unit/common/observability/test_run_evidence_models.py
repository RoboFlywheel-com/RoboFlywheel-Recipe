from __future__ import annotations

import pytest

from recipe.common.observability.evidence.run_models import (
    RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION,
    DatasetIdentity,
    DeploymentIdentity,
    PlanIdentity,
    ResourceHighWatermark,
    RunEvidenceManifest,
    RunEvidenceSummary,
    RuntimeCodeIdentity,
    StageIdentity,
    StageRunSummary,
)
from recipe.common.observability.metrics import (
    PhysicalGroupMetricSnapshot,
    StageMetricAccumulator,
    StageMetricBatch,
)
from recipe.govern.observability.evidence.runtime import build_stage_metric_summaries

DIGEST = "sha256:" + "a" * 64


def _stage() -> StageIdentity:
    return StageIdentity(
        index=0,
        name="reader",
        role="reader",
        component_kind="reader",
        component_name="lerobot",
        component_implementation="recipe.reader.LeRobotReader",
        configuration_digest=DIGEST,
        cpus=1.0,
        gpus=0.0,
        max_task_memory_gb=None,
        batch_size=8,
        resumable=True,
        deterministic=True,
        idempotent=True,
        allows_retry=True,
        allows_task_skip=False,
    )


def _code() -> RuntimeCodeIdentity:
    return RuntimeCodeIdentity(
        package_version="0.1.0.dev0",
        git_commit="abc123",
        git_dirty=True,
        runtime_code_digest=DIGEST,
        digest_algorithm="sha256(path-length,path,content)",
        digest_exclusions=(".git",),
    )


def _deployment() -> DeploymentIdentity:
    return DeploymentIdentity(
        backend="local",
        deployment_profile_digest=DIGEST,
        python_version="3.13.7",
        ray_version=None,
        platform="macOS",
        architecture="arm64",
        cpu_count=8,
        gpu_count=0,
        memory_limit_bytes=None,
        object_store_memory_bytes=None,
    )


def test_run_manifest_round_trip_and_strict_schema() -> None:
    raw = RunEvidenceManifest(
        run_id="run-1",
        started_at="2026-09-09T12:00:00Z",
        code=_code(),
        plan=PlanIdentity(DIGEST, DIGEST, DIGEST, (_stage(),)),
        datasets=(
            DatasetIdentity(
                dataset_id="dataset-1",
                dataset_uri="oss://bucket/data",
                format_name="lerobot",
                source_enumeration_digest=DIGEST,
                episode_count=2,
                source_ref_schema="episode-source-ref/v1",
            ),
        ),
        deployment=_deployment(),
        missing=("image_digest",),
    ).to_dict()

    assert RunEvidenceManifest.from_dict(raw).to_dict() == raw
    raw["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        RunEvidenceManifest.from_dict(raw)


def test_run_manifest_accepts_large_dataset_collections() -> None:
    datasets = tuple(
        DatasetIdentity(
            dataset_id=f"dataset-{index}",
            dataset_uri=f"oss://bucket/dataset-{index}",
            format_name="lerobot",
            source_enumeration_digest=DIGEST,
            episode_count=1,
            source_ref_schema="episode-source-ref/v1",
        )
        for index in range(8_193)
    )
    manifest = RunEvidenceManifest(
        run_id="large-collection",
        started_at="2026-09-09T12:00:00Z",
        code=_code(),
        plan=PlanIdentity(DIGEST, DIGEST, DIGEST, (_stage(),)),
        datasets=datasets,
        deployment=_deployment(),
    )
    assert len(RunEvidenceManifest.from_dict(manifest.to_dict()).datasets) == len(datasets)


def test_run_summary_round_trip_and_rejects_negative_counts() -> None:
    stage = StageRunSummary(
        stage_name="reader",
        input_count=2,
        output_count=2,
        processed_count=2,
        failed_count=0,
        skipped_count=0,
        retry_count=1,
        wall_time_seconds=1.5,
        throughput_per_second=1.3,
        effective_parallelism_high_watermark=2,
        in_flight_high_watermark=4,
    )
    summary = RunEvidenceSummary(
        run_id="run-1",
        outcome="succeeded",
        finished_at="2026-09-09T12:01:00Z",
        wall_time_seconds=60.0,
        stages=(stage,),
        resource_high_watermarks=(ResourceHighWatermark("rss", 1024, "bytes"),),
        incident_count=1,
        failure_signatures=("oom:ray",),
    )

    assert RunEvidenceSummary.from_dict(summary.to_dict()) == summary
    with pytest.raises(ValueError, match="failed_count"):
        StageRunSummary(
            stage_name="reader",
            input_count=1,
            output_count=0,
            processed_count=1,
            failed_count=-1,
            skipped_count=0,
            retry_count=0,
            wall_time_seconds=1,
            throughput_per_second=None,
            effective_parallelism_high_watermark=None,
            in_flight_high_watermark=None,
        )


def test_stage_summary_preserves_unavailable_metrics_as_null() -> None:
    stage = StageRunSummary(
        stage_name="operator",
        input_count=None,
        output_count=None,
        processed_count=None,
        failed_count=2,
        skipped_count=1,
        retry_count=None,
        wall_time_seconds=None,
        throughput_per_second=None,
        effective_parallelism_high_watermark=None,
        in_flight_high_watermark=None,
    )

    assert StageRunSummary.from_dict(stage.to_dict()) == stage


def test_runtime_identity_requires_actual_code_digest() -> None:
    with pytest.raises(ValueError, match="runtime_code_digest"):
        RuntimeCodeIdentity(
            package_version="0.1",
            git_commit=None,
            git_dirty=None,
            runtime_code_digest="unknown",
            digest_algorithm="sha256",
        )


def _metric_batch(
    stage: str,
    *,
    started_at: str,
    finished_at: str,
    processed: int,
) -> StageMetricBatch:
    return StageMetricBatch(
        run_id="run-1",
        logical_stage_name=stage,
        physical_group_name="fusion[a+b]",
        segment_name="segment-0",
        flow_generation=0,
        started_at=started_at,
        finished_at=finished_at,
        input_count=processed,
        output_count=processed,
        processed_count=processed,
        failed_count=0,
        skipped_count=0,
        batch_count=1,
        attempt_count=processed,
        retry_count=0,
        retry_backoff_seconds=0,
        attempt_service_duration_count=processed,
        attempt_service_duration_seconds=float(processed),
        attempt_service_durations_seconds=tuple(("success", 1.0) for _ in range(processed)),
        batch_elapsed_seconds=2,
        outcome_counts=(("success", processed),),
        attempt_outcome_counts=(("success", processed),),
        failure_category_counts=(),
        retry_category_counts=(),
    )


def test_evidence_v2_projects_stage_snapshot_with_overlapping_active_walls() -> None:
    accumulator = StageMetricAccumulator()
    accumulator.record(
        _metric_batch(
            "a",
            started_at="2026-09-20T00:00:00+00:00",
            finished_at="2026-09-20T00:00:04+00:00",
            processed=8,
        )
    )
    accumulator.record(
        _metric_batch(
            "b",
            started_at="2026-09-20T00:00:02+00:00",
            finished_at="2026-09-20T00:00:06+00:00",
            processed=4,
        )
    )
    accumulator.record_physical_group(PhysicalGroupMetricSnapshot("fusion[a+b]", 4, 2, (0,)))

    stages = build_stage_metric_summaries(
        accumulator.snapshot(expected_stage_names=("a", "b")),
        stage_names=("a", "b"),
    )

    assert [stage.wall_time_seconds for stage in stages] == [4, 4]
    assert [stage.throughput_per_second for stage in stages] == [2, 1]
    assert all(stage.physical_group_names == ("fusion[a+b]",) for stage in stages)
    assert all(stage.metrics_complete is True for stage in stages)


def test_run_evidence_v1_remains_strictly_readable_with_new_fields_unavailable() -> None:
    summary = RunEvidenceSummary(
        run_id="run-legacy",
        outcome="succeeded",
        finished_at="2026-09-20T00:00:00Z",
        wall_time_seconds=1,
        stages=(
            StageRunSummary(
                stage_name="legacy",
                input_count=None,
                output_count=None,
                processed_count=None,
                failed_count=0,
                skipped_count=0,
                retry_count=None,
                wall_time_seconds=None,
                throughput_per_second=None,
                effective_parallelism_high_watermark=None,
                in_flight_high_watermark=None,
            ),
        ),
        schema_version=RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION,
    )

    restored = RunEvidenceSummary.from_dict(summary.to_dict())

    assert restored.schema_version == RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION
    assert restored.stages[0].batch_count is None
    assert restored.stages[0].metrics_complete is None
