from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest

from recipe.common.core import (
    ContractError,
    EpisodeDataError,
    FailureAction,
    FailureCategory,
    FailurePolicy,
)
from recipe.common.core.tasks import FailedTask, SkippedTask
from recipe.common.observability import (
    CorrelationContext,
    bind_log_context,
    current_correlation_context,
)
from recipe.executor import StageAdapter
from recipe.govern.checkpoint import CompletionCommit
from recipe.govern.stages import Stage, StageRole
from recipe.govern.stages.operators import OperatorProperties


class FakeMetricClock:
    def __init__(self) -> None:
        self.elapsed = 0.0
        self.origin = datetime(2026, 9, 20, tzinfo=timezone.utc)

    def monotonic_ns(self) -> int:
        return int(self.elapsed * 1_000_000_000)

    def utc_now(self) -> datetime:
        return self.origin + timedelta(seconds=self.elapsed)

    def advance(self, seconds: float) -> None:
        self.elapsed += seconds


@dataclass(slots=True)
class MutableTask:
    task_id: str
    history: list[str] = field(default_factory=list)


class MutatingRetryStage(Stage[MutableTask, MutableTask]):
    def __init__(self) -> None:
        super().__init__(name="mutating_retry", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
        )
        self.process_calls = 0

    def process(self, task: MutableTask) -> MutableTask:
        self.process_calls += 1
        task.history.append("processed")
        if self.process_calls == 1:
            raise TimeoutError("temporary failure after mutation")
        return task


class SkippableFailureStage(Stage[MutableTask, MutableTask]):
    def __init__(self) -> None:
        super().__init__(name="skippable_failure", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=False,
            allows_task_skip=True,
        )

    def process(self, task: MutableTask) -> MutableTask:
        raise EpisodeDataError(f"invalid task: {task.task_id}")


@dataclass(slots=True)
class UncopyableTask:
    task_id: str

    def __deepcopy__(self, memo: dict[int, object]) -> UncopyableTask:
        del memo
        raise TypeError("copy disabled")


class RetryableNoopStage(Stage[UncopyableTask, UncopyableTask]):
    def __init__(self) -> None:
        super().__init__(name="retryable_noop", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
        )
        self.process_calls = 0

    def process(self, task: UncopyableTask) -> UncopyableTask:
        self.process_calls += 1
        return task


def _completion(episode_uid: str) -> CompletionCommit:
    return CompletionCommit(
        episode_uid=episode_uid,
        dataset_id="dataset-a",
        artifacts=(),
        governance_row_digest=b"g" * 32,
        restore_payload={"episode_uid": episode_uid},
    )


def test_retry_uses_a_clean_task_copy_after_partial_mutation() -> None:
    task = MutableTask(task_id="input")
    stage = MutatingRetryStage()
    adapter = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=2, jitter_ratio=0),
        sleep=lambda _: None,
    )

    result = adapter.process_batch([task])

    assert result.outputs == (MutableTask(task_id="input", history=["processed"]),)
    assert result.failures == ()
    assert task.history == []
    assert stage.process_calls == 2


def test_retryable_stage_requires_copyable_task_input() -> None:
    stage = RetryableNoopStage()
    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=2),
    ).process_batch([UncopyableTask(task_id="input")])

    assert result.outputs == ()
    assert len(result.failures) == 1
    assert result.failures[0].category is FailureCategory.CONTRACT
    assert result.failures[0].error_type == ContractError.__name__
    assert "cannot be copied into an isolated attempt" in result.failures[0].message
    assert stage.process_calls == 0


def test_task_skip_permission_comes_from_execution_properties() -> None:
    result = StageAdapter(
        SkippableFailureStage(),
        failure_policy=FailurePolicy(
            max_attempts=1,
            allow_skip=True,
            exhausted_action=FailureAction.SKIP,
        ),
    ).process_batch([MutableTask(task_id="input")])

    assert result.outputs == ()
    assert result.failures == ()
    assert len(result.skipped) == 1
    assert result.skipped[0].task_id == "input"
    assert result.skipped[0].stage_name == "skippable_failure"


def test_stage_without_completion_records_does_not_call_reporter() -> None:
    @dataclass(slots=True)
    class SourceTask:
        task_id: str
        episode_uids: tuple[str, ...]

    class ReportingStage(Stage[SourceTask, SourceTask]):
        def __init__(self) -> None:
            super().__init__(name="reporting", role=StageRole.SINK)

        def process(self, input_task: SourceTask) -> SourceTask:
            return input_task

    reports: list[tuple[CompletionCommit, ...]] = []
    task = SourceTask(task_id="input", episode_uids=("ep-1",))

    result = StageAdapter(
        ReportingStage(),
        completion_reporter=reports.append,
    ).process_batch([task])

    assert result.outputs == (task,)
    assert reports == []


def test_sink_reports_completion_records() -> None:
    @dataclass(slots=True)
    class SourceTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(slots=True)
    class SinkResult:
        episode_uids: tuple[str, ...]

        def checkpoint_completion_records(self) -> tuple[CompletionCommit, ...]:
            return tuple(_completion(episode_uid) for episode_uid in self.episode_uids)

    class CompletionStage(Stage[SourceTask, SinkResult]):
        def __init__(self) -> None:
            super().__init__(name="completion_sink", role=StageRole.SINK)

        def process(self, input_task: SourceTask) -> SinkResult:
            return SinkResult(episode_uids=input_task.episode_uids)

    reports: list[tuple[CompletionCommit, ...]] = []
    task = SourceTask(task_id="task", episode_uids=("episode-a",))

    result = StageAdapter(
        CompletionStage(),
        completion_reporter=reports.append,
    ).process_batch([task])

    assert result.failures == ()
    assert result.outputs == (SinkResult(episode_uids=("episode-a",)),)
    assert len(reports) == 1
    assert reports[0][0].episode_uid == "episode-a"


def test_sink_attaches_durable_completion_credentials_to_output() -> None:
    @dataclass(frozen=True, slots=True)
    class SourceTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(frozen=True, slots=True)
    class SinkResult:
        episode_uids: tuple[str, ...]
        completion_credentials: tuple[tuple[str, str], ...] = ()

        def checkpoint_completion_records(self) -> tuple[CompletionCommit, ...]:
            return tuple(_completion(episode_uid) for episode_uid in self.episode_uids)

        def with_completion_credentials(self, credentials: dict[str, str]) -> SinkResult:
            return SinkResult(
                self.episode_uids,
                tuple((uid, credentials[uid]) for uid in self.episode_uids),
            )

    class CompletionStage(Stage[SourceTask, SinkResult]):
        def __init__(self) -> None:
            super().__init__(name="completion_sink", role=StageRole.SINK)

        def process(self, input_task: SourceTask) -> SinkResult:
            return SinkResult(episode_uids=input_task.episode_uids)

    digest = "a" * 64
    result = StageAdapter(
        CompletionStage(),
        completion_reporter=lambda records: {record.episode_uid: digest for record in records},
    ).process_batch([SourceTask(task_id="task", episode_uids=("episode-a",))])

    assert result.failures == ()
    assert result.outputs == (
        SinkResult(
            episode_uids=("episode-a",),
            completion_credentials=(("episode-a", digest),),
        ),
    )


def test_sink_completion_reporting_failure_becomes_failed_task() -> None:
    @dataclass(slots=True)
    class SourceTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(slots=True)
    class SinkResult:
        episode_uids: tuple[str, ...]

        def checkpoint_completion_records(self) -> tuple[CompletionCommit, ...]:
            return tuple(_completion(episode_uid) for episode_uid in self.episode_uids)

    class CompletionStage(Stage[SourceTask, SinkResult]):
        def __init__(self) -> None:
            super().__init__(name="completion_sink", role=StageRole.SINK)

        def process(self, input_task: SourceTask) -> SinkResult:
            return SinkResult(episode_uids=input_task.episode_uids)

    def failing_reporter(_records: tuple[CompletionCommit, ...]) -> None:
        raise OSError("checkpoint disk full")

    result = StageAdapter(
        CompletionStage(),
        run_id="run-1",
        completion_reporter=failing_reporter,
    ).process_batch([SourceTask(task_id="task", episode_uids=("episode-a",))])

    assert result.outputs == ()
    assert result.skipped == ()
    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.task_id == "task"
    assert failure.episode_uids == ("episode-a",)
    assert failure.action is FailureAction.TERMINATE
    assert failure.error_type == "OSError"
    assert failure.message == "checkpoint disk full"
    assert failure.run_id == "run-1"


def test_sink_mixed_result_reports_only_successful_completion_records() -> None:
    @dataclass(slots=True)
    class SourceTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(slots=True)
    class SinkResult:
        episode_uid: str

        def checkpoint_completion_records(self) -> tuple[CompletionCommit, ...]:
            return (_completion(self.episode_uid),)

    failed = FailedTask(
        task_id="failed",
        stage_name="previous",
        episode_uids=("episode-failed",),
        category=FailureCategory.UNKNOWN,
        action=FailureAction.TERMINATE,
        error_type="RuntimeError",
        message="failed upstream",
        attempts=1,
    )
    skipped = SkippedTask(
        task_id="skipped",
        stage_name="previous",
        episode_uids=("episode-skipped",),
        reason="skipped upstream",
    )

    class MixedCompletionStage(Stage[SourceTask, object]):
        def __init__(self) -> None:
            super().__init__(name="mixed_completion_sink", role=StageRole.SINK)

        def process(self, input_task: SourceTask) -> tuple[object, ...]:
            return SinkResult(input_task.episode_uids[0]), failed, skipped

    reports: list[tuple[CompletionCommit, ...]] = []
    success = SinkResult("episode-success")
    result = StageAdapter(
        MixedCompletionStage(),
        completion_reporter=reports.append,
    ).process_batch([SourceTask(task_id="task", episode_uids=(success.episode_uid,))])

    assert result.outputs == (success,)
    assert result.failures == (failed,)
    assert result.skipped == (skipped,)
    assert len(reports) == 1
    assert tuple(record.episode_uid for record in reports[0]) == ("episode-success",)


class OomProbeStage(Stage[MutableTask, MutableTask]):
    def __init__(self, *, fail: bool = True) -> None:
        super().__init__(name="oom_probe", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
        )
        self.fail = fail
        self.process_calls = 0

    def process(self, task: MutableTask) -> MutableTask:
        self.process_calls += 1
        if self.fail:
            raise MemoryError("allocation failed")
        return task


def test_oom_is_not_retried_by_generic_failure_policy() -> None:
    from recipe.executor import OomExecutionError, extract_oom_evidence

    stage = OomProbeStage()
    with pytest.raises(OomExecutionError) as captured:
        StageAdapter(
            stage,
            run_id="run-1",
            failure_policy=FailurePolicy(max_attempts=3),
            sleep=lambda _: None,
        ).process_batch([MutableTask("episode-1")])

    evidence = extract_oom_evidence(captured.value)
    assert stage.process_calls == 1
    assert evidence is not None
    assert evidence.stage_name == "oom_probe"
    assert evidence.episode_uids == ("episode-1",)


def test_non_oom_retry_still_uses_failure_policy() -> None:
    stage = MutatingRetryStage()

    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=2),
        sleep=lambda _: None,
    ).process_batch([MutableTask("episode-1")])

    assert result.failures == ()
    assert stage.process_calls == 2


class ContextProbeStage(Stage[MutableTask, MutableTask]):
    def __init__(self, *, fail_first_attempt: bool = False) -> None:
        super().__init__(name="context_probe", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
        )
        self.fail_first_attempt = fail_first_attempt
        self.contexts: list[CorrelationContext | None] = []

    def process(self, task: MutableTask) -> MutableTask:
        self.contexts.append(current_correlation_context())
        if self.fail_first_attempt and len(self.contexts) == 1:
            raise TimeoutError("retry me")
        return task


def test_stage_adapter_binds_stage_task_and_attempt_context_for_each_retry() -> None:
    parent = CorrelationContext(
        run_id="parent-run",
        segment_name="segment-a",
        flow_generation=2,
        node_id="node-a",
        worker_id="worker-a",
        actor_id="actor-a",
    )
    stage = ContextProbeStage(fail_first_attempt=True)
    adapter = StageAdapter(
        stage,
        run_id="adapter-run",
        failure_policy=FailurePolicy(max_attempts=2, jitter_ratio=0),
        sleep=lambda _: None,
    )

    with bind_log_context(parent):
        result = adapter.process_batch([MutableTask("task-a")])
        assert current_correlation_context() == parent

    assert result.failures == ()
    assert stage.contexts == [
        CorrelationContext(
            run_id="adapter-run",
            stage_name="context_probe",
            segment_name="segment-a",
            task_id="task-a",
            attempt=1,
            flow_generation=2,
            node_id="node-a",
            worker_id="worker-a",
            actor_id="actor-a",
        ),
        CorrelationContext(
            run_id="adapter-run",
            stage_name="context_probe",
            segment_name="segment-a",
            task_id="task-a",
            attempt=2,
            flow_generation=2,
            node_id="node-a",
            worker_id="worker-a",
            actor_id="actor-a",
        ),
    ]
    assert current_correlation_context() is None


def test_completion_reporter_runs_in_task_context_without_attempt() -> None:
    @dataclass(slots=True)
    class SourceTask:
        task_id: str
        episode_uids: tuple[str, ...]

    @dataclass(slots=True)
    class SinkResult:
        episode_uid: str

        def checkpoint_completion_records(self) -> tuple[CompletionCommit, ...]:
            return (_completion(self.episode_uid),)

    class CompletionStage(Stage[SourceTask, SinkResult]):
        def __init__(self) -> None:
            super().__init__(name="completion_context", role=StageRole.SINK)

        def process(self, input_task: SourceTask) -> SinkResult:
            return SinkResult(input_task.episode_uids[0])

    observed: list[CorrelationContext | None] = []

    def reporter(_records: tuple[CompletionCommit, ...]) -> None:
        observed.append(current_correlation_context())

    StageAdapter(
        CompletionStage(),
        run_id="run-1",
        completion_reporter=reporter,
    ).process_batch([SourceTask("task-1", ("episode-1",))])

    assert observed == [
        CorrelationContext(
            run_id="run-1",
            stage_name="completion_context",
            task_id="task-1",
        )
    ]
    assert current_correlation_context() is None


def test_stage_adapter_without_any_run_identity_leaves_context_unbound() -> None:
    stage = ContextProbeStage()

    result = StageAdapter(stage).process_batch([MutableTask("task-a")])

    assert result.failures == ()
    assert stage.contexts == [None]
    assert current_correlation_context() is None


@dataclass(frozen=True, slots=True)
class EpisodeCountTask:
    task_id: str
    episode_uids: tuple[str, ...]


class TimedFanoutStage(Stage[EpisodeCountTask, EpisodeCountTask]):
    def __init__(self, clock: FakeMetricClock, *, fail_first: bool = False) -> None:
        super().__init__(name="timed_fanout", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
        )
        self.clock = clock
        self.fail_first = fail_first
        self.calls = 0

    def process(self, task: EpisodeCountTask) -> tuple[EpisodeCountTask, EpisodeCountTask]:
        self.calls += 1
        self.clock.advance(1)
        if self.fail_first and self.calls == 1:
            raise TimeoutError("retry")
        uid = task.episode_uids[0]
        return (
            EpisodeCountTask(f"{task.task_id}:a", (f"{uid}:a",)),
            EpisodeCountTask(f"{task.task_id}:b", (f"{uid}:b",)),
        )


def test_stage_metrics_count_episode_fanout_and_monotonic_durations() -> None:
    clock = FakeMetricClock()
    result = StageAdapter(
        TimedFanoutStage(clock),
        run_id="run-metrics",
        physical_group_name="fusion[timed_fanout+next]",
        flow_generation=2,
        monotonic_ns=clock.monotonic_ns,
        utc_now=clock.utc_now,
    ).process_batch([EpisodeCountTask("task", ("episode-1",))])

    assert len(result.outputs) == 2
    assert result.metrics is not None
    metrics = result.metrics
    assert metrics.input_count == 1
    assert metrics.output_count == 2
    assert metrics.processed_count == 1
    assert metrics.attempt_count == 1
    assert metrics.retry_count == 0
    assert metrics.attempt_service_duration_seconds == 1
    assert metrics.batch_elapsed_seconds == 1
    assert metrics.physical_group_name == "fusion[timed_fanout+next]"
    assert metrics.outcome_counts == (("success", 2),)


def test_stage_metrics_separate_retry_service_and_actual_backoff() -> None:
    clock = FakeMetricClock()

    def sleep(seconds: float) -> None:
        assert seconds == 1
        clock.advance(seconds)

    result = StageAdapter(
        TimedFanoutStage(clock, fail_first=True),
        failure_policy=FailurePolicy(max_attempts=2, jitter_ratio=0),
        sleep=sleep,
        monotonic_ns=clock.monotonic_ns,
        utc_now=clock.utc_now,
    ).process_batch([EpisodeCountTask("task", ("episode-1",))])

    assert result.metrics is not None
    metrics = result.metrics
    assert metrics.attempt_count == 2
    assert metrics.retry_count == 1
    assert metrics.attempt_service_duration_count == 2
    assert metrics.attempt_service_duration_seconds == 2
    assert metrics.retry_backoff_seconds == 1
    assert metrics.batch_elapsed_seconds == 3
    assert metrics.attempt_outcome_counts == (("retry", 1), ("success", 1))
    assert metrics.failure_category_counts == (("transient_io", 1),)


def test_stage_metrics_report_unknown_episode_identity_as_incomplete() -> None:
    result = StageAdapter(ContextProbeStage()).process_batch([MutableTask("task")])

    assert result.metrics is not None
    assert result.metrics.complete is False
    assert result.metrics.input_count is None
    assert result.metrics.processed_count is None
    assert "input_episode_identity_unavailable" in result.metrics.missing_reasons


def test_stage_metric_recorder_failure_cannot_change_business_result() -> None:
    clock = FakeMetricClock()

    def fail_recorder(_batch: object) -> None:
        raise RuntimeError("metrics unavailable")

    task = EpisodeCountTask("task", ("episode-1",))
    result = StageAdapter(
        TimedFanoutStage(clock),
        metrics_recorder=fail_recorder,
        monotonic_ns=clock.monotonic_ns,
        utc_now=clock.utc_now,
    ).process_batch([task])

    assert len(result.outputs) == 2
    assert result.failures == ()
    assert result.metrics is not None


def test_stage_metric_clock_failure_cannot_change_business_result() -> None:
    task = EpisodeCountTask("task", ("episode-1",))

    def fail_clock() -> int:
        raise RuntimeError("clock unavailable")

    result = StageAdapter(
        TimedFanoutStage(FakeMetricClock()),
        monotonic_ns=fail_clock,
    ).process_batch([task])

    assert len(result.outputs) == 2
    assert result.failures == ()
    assert result.metrics is None
