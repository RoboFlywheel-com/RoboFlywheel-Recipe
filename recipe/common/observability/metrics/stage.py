"""Bounded logical-Stage metric batches and deterministic aggregation."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime

from recipe.common.observability.metrics.catalog import DEFAULT_METRIC_CATALOG, MetricCatalog
from recipe.common.observability.metrics.sinks import MetricSink

STAGE_METRIC_BATCH_SCHEMA_VERSION = "stage-metric-batch/v1"
STAGE_METRIC_SNAPSHOT_SCHEMA_VERSION = "stage-metric-snapshot/v1"
MAX_STAGE_METRIC_OUTCOMES = 16
MAX_STAGE_METRIC_MISSING_REASONS = 16


@dataclass(frozen=True, slots=True)
class StageMetricBatch:
    """One worker-local StageAdapter batch aggregate.

    Durations are measured by one process-local monotonic clock. UTC values are
    used only to form the cross-worker active-wall span.
    """

    run_id: str | None
    logical_stage_name: str
    physical_group_name: str
    segment_name: str | None
    flow_generation: int | None
    started_at: str
    finished_at: str
    input_count: int | None
    output_count: int | None
    processed_count: int | None
    failed_count: int | None
    skipped_count: int | None
    batch_count: int
    attempt_count: int
    retry_count: int
    retry_backoff_seconds: float
    attempt_service_duration_count: int
    attempt_service_duration_seconds: float
    attempt_service_durations_seconds: tuple[tuple[str, float], ...]
    batch_elapsed_seconds: float
    outcome_counts: tuple[tuple[str, int], ...]
    attempt_outcome_counts: tuple[tuple[str, int], ...]
    failure_category_counts: tuple[tuple[str, int], ...]
    retry_category_counts: tuple[tuple[str, int], ...]
    complete: bool = True
    missing_reasons: tuple[str, ...] = ()
    schema_version: str = STAGE_METRIC_BATCH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != STAGE_METRIC_BATCH_SCHEMA_VERSION:
            raise ValueError(f"unsupported Stage metric batch schema: {self.schema_version!r}")
        for name in ("logical_stage_name", "physical_group_name"):
            _require_text(getattr(self, name), name)
        if self.run_id is not None:
            _require_text(self.run_id, "run_id")
        if self.segment_name is not None:
            _require_text(self.segment_name, "segment_name")
        if self.flow_generation is not None:
            _non_negative_int(self.flow_generation, "flow_generation")
        _timestamp(self.started_at, "started_at")
        _timestamp(self.finished_at, "finished_at")
        if _parse_timestamp(self.finished_at) < _parse_timestamp(self.started_at):
            raise ValueError("finished_at must not precede started_at")
        for name in (
            "input_count",
            "output_count",
            "processed_count",
            "failed_count",
            "skipped_count",
        ):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        for name in (
            "batch_count",
            "attempt_count",
            "retry_count",
            "attempt_service_duration_count",
        ):
            _non_negative_int(getattr(self, name), name)
        if self.batch_count != 1:
            raise ValueError("a StageMetricBatch must describe exactly one adapter batch")
        if self.retry_count > self.attempt_count:
            raise ValueError("retry_count must not exceed attempt_count")
        for name in (
            "retry_backoff_seconds",
            "attempt_service_duration_seconds",
            "batch_elapsed_seconds",
        ):
            _non_negative_number(getattr(self, name), name)
        if self.attempt_service_duration_count > self.attempt_count:
            raise ValueError("service duration count must not exceed attempt_count")
        if len(self.attempt_service_durations_seconds) != self.attempt_service_duration_count:
            raise ValueError("service duration samples must match their count")
        if len(self.attempt_service_durations_seconds) > 65536:
            raise ValueError("service duration samples exceed the bounded batch limit")
        for outcome, value in self.attempt_service_durations_seconds:
            _require_text(outcome, "attempt duration outcome")
            _non_negative_number(value, "attempt_service_durations_seconds")
        _bounded_counts(self.outcome_counts, "outcome_counts", MAX_STAGE_METRIC_OUTCOMES)
        _bounded_counts(
            self.attempt_outcome_counts,
            "attempt_outcome_counts",
            MAX_STAGE_METRIC_OUTCOMES,
        )
        _bounded_counts(
            self.failure_category_counts,
            "failure_category_counts",
            MAX_STAGE_METRIC_OUTCOMES,
        )
        _bounded_counts(
            self.retry_category_counts,
            "retry_category_counts",
            MAX_STAGE_METRIC_OUTCOMES,
        )
        _bounded_reasons(self.missing_reasons)
        if self.complete and self.missing_reasons:
            raise ValueError("complete Stage metric batches cannot have missing reasons")


@dataclass(frozen=True, slots=True)
class PhysicalGroupMetricSnapshot:
    name: str
    batch_size: int
    parallelism: int
    flow_generations: tuple[int, ...]
    quality: str = "allocated"

    def __post_init__(self) -> None:
        _require_text(self.name, "physical group name")
        if self.batch_size <= 0 or self.parallelism <= 0:
            raise ValueError("physical group batch_size and parallelism must be positive")
        if tuple(sorted(set(self.flow_generations))) != self.flow_generations:
            raise ValueError("flow_generations must be unique and sorted")
        if self.quality not in {"declared", "allocated"}:
            raise ValueError("physical group quality must be declared or allocated")


@dataclass(frozen=True, slots=True)
class StageMetricSummary:
    logical_stage_name: str
    physical_group_names: tuple[str, ...]
    flow_generations: tuple[int, ...]
    active_started_at: str | None
    active_finished_at: str | None
    active_wall_time_seconds: float | None
    input_count: int | None
    output_count: int | None
    processed_count: int | None
    failed_count: int | None
    skipped_count: int | None
    batch_count: int
    attempt_count: int
    retry_count: int
    retry_backoff_seconds: float
    attempt_service_duration_count: int
    attempt_service_duration_seconds: float
    batch_duration_count: int
    batch_duration_seconds: float
    throughput_per_second: float | None
    complete: bool
    missing_reasons: tuple[str, ...]
    outcome_counts: tuple[tuple[str, int], ...]
    attempt_outcome_counts: tuple[tuple[str, int], ...]
    failure_category_counts: tuple[tuple[str, int], ...]
    retry_category_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class StageMetricSnapshot:
    stages: tuple[StageMetricSummary, ...]
    physical_groups: tuple[PhysicalGroupMetricSnapshot, ...] = ()
    rejected_batches: int = 0
    missing_stage_names: tuple[str, ...] = ()
    transport_issues: tuple[str, ...] = ()
    schema_version: str = STAGE_METRIC_SNAPSHOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != STAGE_METRIC_SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"unsupported Stage metric snapshot schema: {self.schema_version!r}")
        _non_negative_int(self.rejected_batches, "rejected_batches")
        _bounded_reasons(self.missing_stage_names)
        _bounded_reasons(self.transport_issues)


@dataclass(slots=True)
class _MutableStage:
    physical_groups: set[str] = field(default_factory=set)
    flow_generations: set[int] = field(default_factory=set)
    active_started_at: str | None = None
    active_finished_at: str | None = None
    input_count: int = 0
    output_count: int = 0
    processed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    batch_count: int = 0
    attempt_count: int = 0
    retry_count: int = 0
    retry_backoff_seconds: float = 0.0
    attempt_service_duration_count: int = 0
    attempt_service_duration_seconds: float = 0.0
    batch_duration_count: int = 0
    batch_duration_seconds: float = 0.0
    complete: bool = True
    missing_reasons: set[str] = field(default_factory=set)
    outcome_counts: dict[str, int] = field(default_factory=dict)
    attempt_outcome_counts: dict[str, int] = field(default_factory=dict)
    failure_category_counts: dict[str, int] = field(default_factory=dict)
    retry_category_counts: dict[str, int] = field(default_factory=dict)

    def add(self, batch: StageMetricBatch) -> None:
        self.physical_groups.add(batch.physical_group_name)
        if batch.flow_generation is not None:
            self.flow_generations.add(batch.flow_generation)
        if self.active_started_at is None or _parse_timestamp(batch.started_at) < _parse_timestamp(
            self.active_started_at
        ):
            self.active_started_at = batch.started_at
        if self.active_finished_at is None or _parse_timestamp(
            batch.finished_at
        ) > _parse_timestamp(self.active_finished_at):
            self.active_finished_at = batch.finished_at
        for name in (
            "input_count",
            "output_count",
            "processed_count",
            "failed_count",
            "skipped_count",
        ):
            value = getattr(batch, name)
            if value is None:
                self.complete = False
            else:
                setattr(self, name, getattr(self, name) + value)
        self.batch_count += batch.batch_count
        self.attempt_count += batch.attempt_count
        self.retry_count += batch.retry_count
        self.retry_backoff_seconds += batch.retry_backoff_seconds
        self.attempt_service_duration_count += batch.attempt_service_duration_count
        self.attempt_service_duration_seconds += batch.attempt_service_duration_seconds
        self.batch_duration_count += 1
        self.batch_duration_seconds += batch.batch_elapsed_seconds
        self.complete = self.complete and batch.complete
        self.missing_reasons.update(batch.missing_reasons)
        for name, count in batch.outcome_counts:
            self.outcome_counts[name] = self.outcome_counts.get(name, 0) + count
        for name, count in batch.attempt_outcome_counts:
            self.attempt_outcome_counts[name] = self.attempt_outcome_counts.get(name, 0) + count
        for name, count in batch.failure_category_counts:
            self.failure_category_counts[name] = self.failure_category_counts.get(name, 0) + count
        for name, count in batch.retry_category_counts:
            self.retry_category_counts[name] = self.retry_category_counts.get(name, 0) + count

    def freeze(self, logical_stage_name: str) -> StageMetricSummary:
        started = self.active_started_at
        finished = self.active_finished_at
        wall = None
        if started is not None and finished is not None:
            wall = max(
                0.0,
                (_parse_timestamp(finished) - _parse_timestamp(started)).total_seconds(),
            )
        throughput = None
        if self.complete and wall is not None and wall > 0:
            throughput = self.processed_count / wall
        return StageMetricSummary(
            logical_stage_name=logical_stage_name,
            physical_group_names=tuple(sorted(self.physical_groups)),
            flow_generations=tuple(sorted(self.flow_generations)),
            active_started_at=started,
            active_finished_at=finished,
            active_wall_time_seconds=wall,
            input_count=self.input_count if self.complete else None,
            output_count=self.output_count if self.complete else None,
            processed_count=self.processed_count if self.complete else None,
            failed_count=self.failed_count if self.complete else None,
            skipped_count=self.skipped_count if self.complete else None,
            batch_count=self.batch_count,
            attempt_count=self.attempt_count,
            retry_count=self.retry_count,
            retry_backoff_seconds=self.retry_backoff_seconds,
            attempt_service_duration_count=self.attempt_service_duration_count,
            attempt_service_duration_seconds=self.attempt_service_duration_seconds,
            batch_duration_count=self.batch_duration_count,
            batch_duration_seconds=self.batch_duration_seconds,
            throughput_per_second=throughput,
            complete=self.complete,
            missing_reasons=tuple(sorted(self.missing_reasons)),
            outcome_counts=tuple(sorted(self.outcome_counts.items())),
            attempt_outcome_counts=tuple(sorted(self.attempt_outcome_counts.items())),
            failure_category_counts=tuple(sorted(self.failure_category_counts.items())),
            retry_category_counts=tuple(sorted(self.retry_category_counts.items())),
        )

    def add_summary(self, summary: StageMetricSummary) -> None:
        self.physical_groups.update(summary.physical_group_names)
        self.flow_generations.update(summary.flow_generations)
        if summary.active_started_at is not None and (
            self.active_started_at is None
            or _parse_timestamp(summary.active_started_at)
            < _parse_timestamp(self.active_started_at)
        ):
            self.active_started_at = summary.active_started_at
        if summary.active_finished_at is not None and (
            self.active_finished_at is None
            or _parse_timestamp(summary.active_finished_at)
            > _parse_timestamp(self.active_finished_at)
        ):
            self.active_finished_at = summary.active_finished_at
        for name in (
            "input_count",
            "output_count",
            "processed_count",
            "failed_count",
            "skipped_count",
        ):
            value = getattr(summary, name)
            if value is None:
                self.complete = False
            else:
                setattr(self, name, getattr(self, name) + value)
        for name in (
            "batch_count",
            "attempt_count",
            "retry_count",
            "attempt_service_duration_count",
            "batch_duration_count",
        ):
            setattr(self, name, getattr(self, name) + getattr(summary, name))
        self.retry_backoff_seconds += summary.retry_backoff_seconds
        self.attempt_service_duration_seconds += summary.attempt_service_duration_seconds
        self.batch_duration_seconds += summary.batch_duration_seconds
        self.complete = self.complete and summary.complete
        self.missing_reasons.update(summary.missing_reasons)
        for field_name in (
            "outcome_counts",
            "attempt_outcome_counts",
            "failure_category_counts",
            "retry_category_counts",
        ):
            target = getattr(self, field_name)
            for key, count in getattr(summary, field_name):
                target[key] = target.get(key, 0) + count


class StageMetricAccumulator:
    """Fixed-stage accumulator that never retains raw attempt observations."""

    def __init__(self, *, stage_limit: int = 512) -> None:
        if stage_limit <= 0:
            raise ValueError("stage_limit must be positive")
        self._stage_limit = stage_limit
        self._stages: dict[str, _MutableStage] = {}
        self._groups: dict[str, PhysicalGroupMetricSnapshot] = {}
        self._rejected_batches = 0
        self._transport_issues: set[str] = set()

    def record(self, batch: object) -> bool:
        if not isinstance(batch, StageMetricBatch):
            self._rejected_batches += 1
            self._transport_issues.add("malformed_batch")
            return False
        state = self._stages.get(batch.logical_stage_name)
        if state is None:
            if len(self._stages) >= self._stage_limit:
                self._rejected_batches += 1
                self._transport_issues.add("stage_limit")
                return False
            state = _MutableStage()
            self._stages[batch.logical_stage_name] = state
        state.add(batch)
        return True

    def record_physical_group(self, group: PhysicalGroupMetricSnapshot) -> None:
        existing = self._groups.get(group.name)
        if existing is not None and existing != group:
            self._transport_issues.add("physical_group_conflict")
            return
        self._groups[group.name] = group

    def record_transport_issue(self, issue: str) -> None:
        _require_text(issue, "transport issue")
        if len(self._transport_issues) < MAX_STAGE_METRIC_MISSING_REASONS:
            self._transport_issues.add(issue)

    def merge_snapshot(self, snapshot: StageMetricSnapshot) -> None:
        for summary in snapshot.stages:
            state = self._stages.setdefault(summary.logical_stage_name, _MutableStage())
            state.add_summary(summary)
        for group in snapshot.physical_groups:
            existing = self._groups.get(group.name)
            if existing is None:
                self._groups[group.name] = group
            else:
                self._groups[group.name] = PhysicalGroupMetricSnapshot(
                    name=group.name,
                    batch_size=group.batch_size,
                    parallelism=max(existing.parallelism, group.parallelism),
                    flow_generations=tuple(
                        sorted(set(existing.flow_generations) | set(group.flow_generations))
                    ),
                    quality=group.quality,
                )
        self._rejected_batches += snapshot.rejected_batches
        self._transport_issues.update(snapshot.transport_issues)
        if snapshot.missing_stage_names:
            self._transport_issues.add("missing_stage_batches")

    def snapshot(self, *, expected_stage_names: Iterable[str] = ()) -> StageMetricSnapshot:
        expected = tuple(dict.fromkeys(expected_stage_names))
        missing = tuple(sorted(name for name in expected if name not in self._stages))
        return StageMetricSnapshot(
            stages=tuple(self._stages[name].freeze(name) for name in sorted(self._stages)),
            physical_groups=tuple(self._groups[name] for name in sorted(self._groups)),
            rejected_batches=self._rejected_batches,
            missing_stage_names=missing,
            transport_issues=tuple(sorted(self._transport_issues)),
        )


def emit_stage_metric_snapshot(
    snapshot: StageMetricSnapshot,
    sink: MetricSink,
    *,
    run_id: str,
    catalog: MetricCatalog = DEFAULT_METRIC_CATALOG,
    monotonic_ns: int,
) -> None:
    """Best-effort Driver projection; callers isolate all sink failures."""

    for stage in snapshot.stages:
        for physical_group in stage.physical_group_names:
            labels = {
                "run_id": run_id,
                "stage": stage.logical_stage_name,
                "physical_group": physical_group,
            }
            if stage.active_wall_time_seconds is not None:
                sink.record(
                    catalog.create_observation(
                        "stage.active_wall_time_seconds",
                        stage.active_wall_time_seconds,
                        monotonic_ns=monotonic_ns,
                        labels=labels,
                    )
                )
    for group in snapshot.physical_groups:
        sink.record(
            catalog.create_observation(
                "physical_group.parallelism",
                group.parallelism,
                monotonic_ns=monotonic_ns,
                labels={"run_id": run_id, "physical_group": group.name},
            )
        )


def emit_stage_metric_batch(
    batch: StageMetricBatch,
    sink: MetricSink,
    *,
    catalog: MetricCatalog = DEFAULT_METRIC_CATALOG,
    monotonic_ns: int,
) -> None:
    """Project one worker aggregate without serializing a Driver-local sink."""

    if batch.run_id is None:
        return
    labels = {
        "run_id": batch.run_id,
        "stage": batch.logical_stage_name,
        "physical_group": batch.physical_group_name,
    }
    if batch.complete and batch.input_count is not None:
        sink.record(
            catalog.create_observation(
                "stage.input_episodes_total",
                batch.input_count,
                monotonic_ns=monotonic_ns,
                labels=labels,
            )
        )
    if batch.complete:
        for outcome, count in batch.outcome_counts:
            sink.record(
                catalog.create_observation(
                    "stage.output_episodes_total",
                    count,
                    monotonic_ns=monotonic_ns,
                    labels={**labels, "outcome": outcome},
                )
            )
    attempt_outcomes = dict(batch.attempt_outcome_counts)
    batch_outcome = (
        "failed"
        if attempt_outcomes.get("failed", 0) > 0
        else ("skipped" if attempt_outcomes.get("skipped", 0) > 0 else "success")
    )
    sink.record(
        catalog.create_observation(
            "stage.batches_total",
            1,
            monotonic_ns=monotonic_ns,
            labels={**labels, "outcome": batch_outcome},
        )
    )
    sink.record(
        catalog.create_observation(
            "stage.batch.elapsed_seconds",
            batch.batch_elapsed_seconds,
            monotonic_ns=monotonic_ns,
            labels={**labels, "outcome": batch_outcome},
        )
    )
    for outcome, count in batch.attempt_outcome_counts:
        sink.record(
            catalog.create_observation(
                "stage.attempts_total",
                count,
                monotonic_ns=monotonic_ns,
                labels={**labels, "outcome": outcome},
            )
        )
    for category, count in batch.retry_category_counts:
        sink.record(
            catalog.create_observation(
                "stage.retries_total",
                count,
                monotonic_ns=monotonic_ns,
                labels={**labels, "category": category},
            )
        )
    for outcome, duration in batch.attempt_service_durations_seconds:
        sink.record(
            catalog.create_observation(
                "stage.attempt.service_duration_seconds",
                duration,
                monotonic_ns=monotonic_ns,
                labels={**labels, "outcome": outcome},
            )
        )


def _bounded_counts(values: tuple[tuple[str, int], ...], name: str, maximum: int) -> None:
    if len(values) > maximum or tuple(sorted(values)) != values:
        raise ValueError(f"{name} must be sorted and contain at most {maximum} entries")
    if len({key for key, _ in values}) != len(values):
        raise ValueError(f"{name} must not contain duplicate keys")
    for key, count in values:
        _require_text(key, name)
        _non_negative_int(count, name)


def _bounded_reasons(values: tuple[str, ...]) -> None:
    if len(values) > MAX_STAGE_METRIC_MISSING_REASONS:
        raise ValueError("missing reasons exceed limit")
    if tuple(sorted(set(values))) != values:
        raise ValueError("missing reasons must be unique and sorted")
    for value in values:
        _require_text(value, "missing reason")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{name} must be a bounded non-empty string")


def _non_negative_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _non_negative_number(value: object, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _timestamp(value: object, name: str) -> None:
    _require_text(value, name)
    parsed = _parse_timestamp(str(value))
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")


__all__ = [
    "STAGE_METRIC_BATCH_SCHEMA_VERSION",
    "STAGE_METRIC_SNAPSHOT_SCHEMA_VERSION",
    "PhysicalGroupMetricSnapshot",
    "StageMetricAccumulator",
    "StageMetricBatch",
    "StageMetricSnapshot",
    "StageMetricSummary",
    "emit_stage_metric_snapshot",
    "emit_stage_metric_batch",
]
