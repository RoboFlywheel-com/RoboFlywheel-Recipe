from __future__ import annotations

from recipe.common.observability.metrics import (
    InMemoryMetricSink,
    PhysicalGroupMetricSnapshot,
    StageMetricAccumulator,
    StageMetricBatch,
    emit_stage_metric_batch,
    emit_stage_metric_snapshot,
)


def _batch(stage: str = "decode") -> StageMetricBatch:
    return StageMetricBatch(
        run_id="run-1",
        logical_stage_name=stage,
        physical_group_name="fusion[decode+score]",
        segment_name="segment-0",
        flow_generation=1,
        started_at="2026-09-20T00:00:00+00:00",
        finished_at="2026-09-20T00:00:02+00:00",
        input_count=2,
        output_count=2,
        processed_count=2,
        failed_count=0,
        skipped_count=0,
        batch_count=1,
        attempt_count=3,
        retry_count=1,
        retry_backoff_seconds=0.5,
        attempt_service_duration_count=3,
        attempt_service_duration_seconds=1.5,
        attempt_service_durations_seconds=(
            ("retry", 0.25),
            ("success", 0.5),
            ("success", 0.75),
        ),
        batch_elapsed_seconds=2,
        outcome_counts=(("success", 2),),
        attempt_outcome_counts=(("retry", 1), ("success", 2)),
        failure_category_counts=(("transient_io", 1),),
        retry_category_counts=(("transient_io", 1),),
    )


def test_accumulator_is_bounded_and_derives_active_wall_throughput() -> None:
    accumulator = StageMetricAccumulator(stage_limit=1)

    assert accumulator.record(_batch()) is True
    assert accumulator.record(_batch("extra")) is False
    snapshot = accumulator.snapshot(expected_stage_names=("decode", "missing"))

    assert snapshot.rejected_batches == 1
    assert snapshot.missing_stage_names == ("missing",)
    assert snapshot.transport_issues == ("stage_limit",)
    assert snapshot.stages[0].active_wall_time_seconds == 2
    assert snapshot.stages[0].throughput_per_second == 1


def test_stage_batches_and_terminal_snapshot_project_to_metric_sink() -> None:
    batch = _batch()
    accumulator = StageMetricAccumulator()
    accumulator.record(batch)
    accumulator.record_physical_group(
        PhysicalGroupMetricSnapshot("fusion[decode+score]", 2, 4, (1,))
    )
    snapshot = accumulator.snapshot(expected_stage_names=("decode",))
    sink = InMemoryMetricSink(series_limit=64)

    emit_stage_metric_batch(batch, sink, monotonic_ns=1)
    emit_stage_metric_snapshot(snapshot, sink, run_id="run-1", monotonic_ns=2)

    by_name = {series.metric_name: series for series in sink.snapshot().series}
    assert by_name["stage.input_episodes_total"].value == 2
    assert by_name["stage.active_wall_time_seconds"].value == 2
    assert by_name["physical_group.parallelism"].value == 4
    durations = [
        series
        for series in sink.snapshot().series
        if series.metric_name == "stage.attempt.service_duration_seconds"
    ]
    assert sum(series.count or 0 for series in durations) == 3
    assert sum(float(series.sum or 0) for series in durations) == 1.5
