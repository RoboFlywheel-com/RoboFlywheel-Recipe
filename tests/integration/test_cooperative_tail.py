from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import ray
from tests.cooperative_tail_fixtures import cooperative_ray_environment
from tests.stage_fixtures.example_derivation import ExampleDerivationOperator

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, FailurePolicy, SourceRef
from recipe.common.core.dataset_outputs import EpisodePublicationResult
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.stage import Stage, StageRole
from recipe.executor import ActorPoolProfile, RayDataExecutionProfile
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.stages.operators import DerivationTask

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module", autouse=True)
def cluster() -> Iterator[None]:
    with cooperative_ray_environment() as (directory, runtime_env):
        ray.init(
            address="local",
            num_cpus=4,
            object_store_memory=128 * 1024**2,
            include_dashboard=False,
            _temp_dir=directory,
            runtime_env=runtime_env,
        )
        try:
            assert ray.cluster_resources()["CPU"] == 4
            yield
        finally:
            ray.shutdown()


def parent(count: int = 30) -> EpisodeTask:
    return EpisodeTask.from_episodes(
        Episode(
            EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot_v21",
                    dataset_uri="oss://source/data",
                    episode_key=str(index),
                    source_order=index,
                ),
                frame_count=30,
            )
        )
        for index in range(count)
    )


def stages(tracker, *, stateful: bool = False, fail: bool = False):
    class Pass(Stage[EpisodeTask, EpisodeTask]):
        def process(self, item: EpisodeTask) -> EpisodeTask:
            return item

    class Observe(Operator):
        def __init__(self) -> None:
            super().__init__(
                name="observed",
                properties=OperatorProperties(
                    deterministic=False,
                    idempotent=False,
                    has_side_effects=True,
                    allows_retry=False,
                ),
            )

        def process_episode(self, episode: Episode) -> None:
            ray.get(tracker.enter.remote(episode.episode_uid))
            try:
                # Latency makes ownership/cancellation observable, not a performance benchmark.
                time.sleep(0.2)
                if fail and episode.source_ref.source_order == 15:
                    raise TimeoutError("external result uncertain")
                episode.metadata["computed"] = episode.source_ref.source_order * 2
            finally:
                ray.get(tracker.exit.remote())

    class StatefulObserve(Observe):
        def setup(self) -> None:
            self.ready = True

        def process_episode(self, episode: Episode) -> None:
            assert self.ready
            super().process_episode(episode)

    return (
        Pass(name="source", role=StageRole.SOURCE),
        StatefulObserve() if stateful else Observe(),
        Pass(name="sink", role=StageRole.SINK),
    )


def tracker():
    @ray.remote(num_cpus=0)
    class Tracker:
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0
            self.visits: list[str] = []
            self.overlap = asyncio.Event()

        def enter(self, uid: str) -> None:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.visits.append(uid)
            if self.active > 1:
                self.overlap.set()

        async def wait_for_overlap(self) -> None:
            await asyncio.wait_for(self.overlap.wait(), 30)

        def exit(self) -> None:
            self.active -= 1

        def snapshot(self):
            return self.active, self.peak, self.visits

    return Tracker.remote()


@pytest.mark.parametrize("stateful", [False, True])
def test_episode_ownership_with_remote_tasks_and_pooled_actors(
    tmp_path: Path,
    stateful: bool,
) -> None:
    from recipe.common.core.pipeline import Pipeline

    observed = tracker()
    original = parent()
    executor = RayDataExecutor(
        # Leave one helper CPU and the drain CPU outside Actor residency.
        ray_data_profile=RayDataExecutionProfile(actor_pool=ActorPoolProfile.fixed(2)),
        driver_scratch_root=tmp_path,
    )
    pipeline = Pipeline.from_stages(stages(observed, stateful=stateful), name="tail")
    result = executor.execute_pipeline(
        pipeline, initial_tasks=[original], failure_policy=FailurePolicy(max_attempts=1)
    )
    assert not result.failures
    assert len(result.outputs) == 1
    (output,) = result.outputs
    assert output.task_id == original.task_id
    assert [ep.metadata["computed"] for ep in output.episodes] == list(range(0, 60, 2))
    assert all(len(ep.governance) == 1 for ep in output.episodes)
    active, peak, visits = ray.get(observed.snapshot.remote())
    assert active == 0
    assert len(visits) == len(set(visits)) == 30
    assert 1 < peak <= (2 if stateful else 4)
    report = executor.last_cooperative_tail_report
    assert report["completed_helpers"] > 0
    assert report["active_helpers"] == report["reserved_bytes"] == 0
    resources = executor.last_run_resource_report
    assert resources["grant_count"] == 0
    assert resources["issued_by_phase_kind"]["stage1/helper"] > 0
    assert executor.resource_scope is None


def test_idle_actor_residency_cannot_be_borrowed_by_helpers(tmp_path: Path) -> None:
    from recipe.common.core.pipeline import Pipeline

    observed = tracker()
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(actor_pool=ActorPoolProfile.fixed(3)),
        driver_scratch_root=tmp_path,
    )
    try:
        result = executor.execute_pipeline(
            Pipeline.from_stages(stages(observed, stateful=True), name="reserved"),
            initial_tasks=[parent(8)],
            failure_policy=FailurePolicy(max_attempts=1),
        )
        assert not result.failures and len(result.outputs) == 1
        active, peak, visits = ray.get(observed.snapshot.remote())
        assert active == 0 and peak == 1 and len(set(visits)) == 8
        assert executor.last_cooperative_tail_report["granted_helpers"] == 0
        assert executor.last_run_resource_report["grant_count"] == 0
    finally:
        ray.kill(observed)


def test_nonretry_helper_failure_fails_original_task_without_reissue(tmp_path: Path) -> None:
    from recipe.common.core.pipeline import Pipeline

    observed = tracker()
    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    original = parent()
    pipeline = Pipeline.from_stages(stages(observed, fail=True), name="failed-tail")
    result = executor.execute_pipeline(
        pipeline, initial_tasks=[original], failure_policy=FailurePolicy(max_attempts=3)
    )
    assert not result.outputs
    assert len(result.failures) == 1
    assert result.failures[0].task_id == original.task_id
    assert result.failures[0].attempts == 1
    _, _, visits = ray.get(observed.snapshot.remote())
    assert len(visits) == len(set(visits))


@pytest.mark.parametrize("carried", [False, True])
def test_derivation_helpers_keep_parent_identity_through_receiver(
    tmp_path: Path, carried: bool
) -> None:
    from recipe.common.core.pipeline import Pipeline

    observed = tracker()

    class SlowDerivation(ExampleDerivationOperator):
        def derive_episode(self, episode):
            ray.get(observed.enter.remote(episode.episode_uid))
            try:
                if episode.source_ref.source_order == 0:
                    ray.get(observed.wait_for_overlap.remote())
                time.sleep(0.2)
                return super().derive_episode(episode)
            finally:
                ray.get(observed.exit.remote())

    class Pass(Stage):
        def process(self, task):
            return task

    original = parent(16)
    original.publication_results = tuple(
        EpisodePublicationResult(
            run_id="run",
            dataset_id="data",
            dataset_uri=ep.source_ref.dataset_uri,
            episode_uid=ep.episode_uid,
            plan_fingerprint="a" * 64,
            status="failed",
            expected_paths=("data/episode.parquet",),
            error="prior publication failed",
        )
        for ep in original.episodes
    )
    if carried:
        previous = ExampleDerivationOperator()
        previous.name = "previous"
        previous.producer = type(previous.producer).from_parameters(
            name="previous", version="1", parameters={}
        )
        original = previous.process(original)
    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    pipeline = Pipeline.from_stages(
        (
            Pass(name="source", role=StageRole.SOURCE),
            SlowDerivation(),
            Pass(name="sink", role=StageRole.SINK),
        ),
        name="derive-receiver",
    )
    try:
        result = executor.execute_pipeline(
            pipeline, initial_tasks=[original], failure_policy=FailurePolicy(max_attempts=1)
        )
        assert not result.failures
        (output,) = result.outputs
        assert isinstance(output, DerivationTask)
        assert output.task_id == original.task_id
        assert tuple(ep.ref for ep in output.episodes) == tuple(ep.ref for ep in original.episodes)
        assert output.publication_results == original.publication_results
        assert len(output.derivations) == 16 * (2 if carried else 1)
        assert all(len(ep.governance) == (2 if carried else 1) for ep in output.episodes)
        assert {d.parent_episode_uid for d in output.derivations} == {
            ep.episode_uid for ep in original.episodes
        }
        active, peak, visits = ray.get(observed.snapshot.remote())
        assert active == 0 and peak > 1
        assert len(visits) == len(set(visits)) == 16
        report = executor.last_cooperative_tail_report
        assert report["completed_helpers"] > 0
        assert (
            report["active_helpers"] == report["retained_results"] == report["reserved_bytes"] == 0
        )
    finally:
        ray.kill(observed)


@pytest.mark.parametrize(
    ("allows_retry", "crash_once", "succeeds", "attempts"),
    [(True, True, True, 2), (False, True, False, 1), (True, False, False, 2)],
)
def test_helper_crash_preserves_retry_and_exhaustion_policy(
    tmp_path: Path,
    allows_retry: bool,
    crash_once: bool,
    succeeds: bool,
    attempts: int,
) -> None:
    import os

    from recipe.common.core.pipeline import Pipeline

    @ray.remote(num_cpus=0)
    class Visits:
        def __init__(self):
            self.visits = {}
            self.target_visits = {}

        def visit(self, index):
            self.visits[index] = self.visits.get(index, 0) + 1
            if index == 15:
                self.target_visits.setdefault(self.visits[index], asyncio.Event()).set()
            return self.visits[index]

        async def wait_for_target(self, attempt):
            reached = self.target_visits.setdefault(attempt, asyncio.Event())
            await asyncio.wait_for(reached.wait(), 30)

        def snapshot(self):
            return self.visits

    visits = Visits.remote()

    class Crash(Operator):
        def __init__(self):
            super().__init__(
                name="crash",
                properties=OperatorProperties(
                    deterministic=True,
                    idempotent=allows_retry,
                    has_side_effects=not allows_retry,
                    allows_retry=allows_retry,
                ),
            )

        def process_episode(self, episode):
            count = ray.get(visits.visit.remote(episode.source_ref.source_order))
            if episode.source_ref.source_order == 0:
                ray.get(visits.wait_for_target.remote(count))
            time.sleep(0.15)
            if episode.source_ref.source_order == 15 and (not crash_once or count == 1):
                assert "_remote_fragment" in ray.get_runtime_context().get_task_name()
                os._exit(1)
            episode.metadata["computed"] = True

    class Pass(Stage):
        def process(self, task):
            return task

    pipeline = Pipeline.from_stages(
        (
            Pass(name="source", role=StageRole.SOURCE),
            Crash(),
            Pass(name="sink", role=StageRole.SINK),
        ),
        name="crash-retry",
    )
    executor = RayDataExecutor(driver_scratch_root=tmp_path, collect_stage_metrics=True)
    try:
        result = executor.execute_pipeline(
            pipeline,
            initial_tasks=[parent()],
            failure_policy=FailurePolicy(max_attempts=2, initial_backoff_seconds=0),
        )
        recorded = ray.get(visits.snapshot.remote())
        assert recorded[15] == attempts
        if succeeds:
            assert len(result.outputs) == 1
            assert not result.failures
            assert all(ep.metadata["computed"] for ep in result.outputs[0].episodes)
            assert all(len(ep.governance) == 1 for ep in result.outputs[0].episodes)
        else:
            assert not result.outputs
            assert len(result.failures) == 1
            assert result.failures[0].category.value == "worker"
            assert result.failures[0].attempts == attempts
            if not allows_retry:
                assert all(count == 1 for count in recorded.values())
        report = executor.last_cooperative_tail_report
        assert report["started_helpers"] > 0
        assert report["active_helpers"] == report["reserved_bytes"] == 0
    finally:
        ray.kill(visits)


def test_helpers_redistribute_before_their_running_episode_finishes(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from recipe.common.core.pipeline import Pipeline

    @ray.remote(num_cpus=1)
    class OccupiedCPU:
        def ready(self):
            return True

    @ray.remote(num_cpus=0)
    class Events:
        def __init__(self, count):
            self.events = []
            self.first_helper = None
            self.started = 0
            self.expected = count
            self.first_started = asyncio.Event()
            self.all_started = asyncio.Event()

        def enter(self, uid, helper):
            first = helper and self.first_helper is None
            if first:
                self.first_helper = uid
                self.first_started.set()
            self.started += 1
            if self.started == self.expected:
                self.all_started.set()
            self.events.append(("enter", uid, helper, time.monotonic()))
            return first

        async def wait_for_first(self):
            await asyncio.wait_for(self.first_started.wait(), 30)

        async def wait_for_all(self):
            await asyncio.wait_for(self.all_started.wait(), 30)

        def exit(self, uid):
            self.events.append(("exit", uid, False, time.monotonic()))

        def snapshot(self):
            return self.first_helper, self.events

    original = parent(24)
    observed = Events.remote(len(original.episodes))

    class Uneven(Operator):
        def __init__(self):
            super().__init__(
                name="uneven",
                properties=OperatorProperties(True, True, False, True),
            )

        def process_episode(self, episode):
            helper = "_remote_fragment" in ray.get_runtime_context().get_task_name()
            first_helper = ray.get(observed.enter.remote(episode.episode_uid, helper))
            if first_helper:
                # Its queued Episodes must transfer while this Episode still owns the helper.
                ray.get(observed.wait_for_all.remote())
            elif episode.source_ref.source_order == 0:
                ray.get(observed.wait_for_first.remote())
            else:
                time.sleep(0.1)
            episode.metadata["computed"] = True
            ray.get(observed.exit.remote(episode.episode_uid))

    class Pass(Stage):
        def process(self, task):
            return task

    executor = RayDataExecutor(driver_scratch_root=tmp_path)
    pipeline = Pipeline.from_stages(
        (
            Pass(name="source", role=StageRole.SOURCE),
            Uneven(),
            Pass(name="sink", role=StageRole.SINK),
        ),
        name="redistribution",
    )
    blocker = OccupiedCPU.remote()
    ray.get(blocker.ready.remote())
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                executor.execute_pipeline,
                pipeline,
                initial_tasks=[original],
                failure_policy=FailurePolicy(max_attempts=1),
            )
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                first, _ = ray.get(observed.snapshot.remote())
                if first is not None:
                    break
                assert not future.done(), future.result() if future.done() else None
                time.sleep(0.1)
            else:
                pytest.fail("first helper did not start under limited resources")
            ray.kill(blocker)
            blocker = None
            result = future.result(timeout=30)
        assert not result.failures
        assert len(result.outputs) == 1
        output = result.outputs[0]
        assert output.task_id == original.task_id
        assert all(ep.metadata["computed"] and len(ep.governance) == 1 for ep in output.episodes)
        first, events = ray.get(observed.snapshot.remote())
        entries = [event for event in events if event[0] == "enter"]
        assert len(entries) == len({event[1] for event in entries}) == 24
        first_exit = next(event[3] for event in events if event[0] == "exit" and event[1] == first)
        assert sum(event[2] and event[3] < first_exit for event in entries) > 1
        report = executor.last_cooperative_tail_report
        assert report["redistributed_helpers"] > 0
        assert report["max_split_depth"] >= 2
        assert report["active_helpers"] == report["reserved_bytes"] == 0
    finally:
        if blocker is not None:
            ray.kill(blocker)
        ray.kill(observed)


@pytest.mark.parametrize(
    "stateful,cooperative,fused",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, True, True),
    ],
)
@pytest.mark.parametrize("failed", [5, 6])
def test_original_task_budget_across_execution_paths(
    tmp_path: Path,
    stateful: bool,
    cooperative: bool,
    fused: bool,
    failed: int,
) -> None:
    from recipe.common.core import EpisodeExecutionError, ExecutionContext, GovernanceOutcome
    from recipe.common.core.pipeline import Pipeline

    class Pass(Stage):
        def process(self, task):
            return task

    class Budget(Operator):
        def __init__(self):
            super().__init__(
                name="budget",
                properties=OperatorProperties(
                    deterministic=True,
                    idempotent=True,
                    has_side_effects=False,
                    allows_retry=False,
                ),
            )

        def process_episode(self, episode):
            time.sleep(0.03 if cooperative else 0)
            if int(episode.source_ref.episode_key) >= 100 - failed:
                raise EpisodeExecutionError(
                    "temporary exhausted",
                    context=ExecutionContext(
                        stage_name=self.name,
                        episode_uid=episode.episode_uid,
                    ),
                )

    class StatefulBudget(Budget):
        def setup(self):
            self.ready = True

        def process_episode(self, episode):
            assert self.ready
            return super().process_episode(episode)

    class Downstream(Operator):
        def __init__(self):
            super().__init__(
                name="next",
                properties=OperatorProperties(
                    deterministic=True,
                    idempotent=True,
                    has_side_effects=False,
                    allows_retry=False,
                ),
            )

        def process_episode(self, episode):
            episode.metadata["continued"] = True

    original = parent(100)
    steps = [Pass(name="source", role=StageRole.SOURCE), StatefulBudget() if stateful else Budget()]
    if fused:
        steps.append(Downstream())
    steps.append(Pass(name="sink", role=StageRole.SINK))
    executor = RayDataExecutor(
        driver_scratch_root=tmp_path,
        ray_data_profile=RayDataExecutionProfile(
            cooperative_tail=cooperative,
            actor_pool=ActorPoolProfile.fixed(2),
        ),
    )
    result = executor.execute_pipeline(
        Pipeline.from_stages(steps, name="budget-paths"),
        initial_tasks=[original],
        failure_policy=FailurePolicy(max_attempts=1, max_failed_episode_ratio=0.05),
    )
    if failed == 6:
        assert not result.outputs and len(result.failures) == 1
        assert result.failures[0].task_id == original.task_id
        assert result.failures[0].error_type == "TaskStageFailureBudgetError"
        assert '"eligible": 100' in result.failures[0].message
        assert '"failed": 6' in result.failures[0].message
    else:
        assert not result.failures and len(result.outputs) == 1
        episodes = result.outputs[0].episodes
        assert sum(e.terminal_outcome is GovernanceOutcome.FAILED for e in episodes) == 5
        if fused:
            assert sum(e.metadata.get("continued", False) for e in episodes) == 95
            assert all(e.governance[-1].outcome is GovernanceOutcome.SKIPPED for e in episodes[-5:])
    if cooperative:
        assert executor.last_cooperative_tail_report["completed_helpers"] > 0
    if executor.last_run_resource_report is not None:
        assert executor.last_run_resource_report["grant_count"] == 0
