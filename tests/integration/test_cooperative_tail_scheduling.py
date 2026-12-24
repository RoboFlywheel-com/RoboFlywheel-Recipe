from __future__ import annotations

import copy
import time
from collections.abc import Iterator
from unittest.mock import patch

import pytest
import ray
from ray.cluster_utils import Cluster
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from tests.cooperative_tail_fixtures import cooperative_ray_environment

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.executor.ray_data.cooperative_tail import (
    TailCoordinator,
    TailRuntime,
    shutdown_coordinator,
)
from recipe.executor.ray_data.run_resources import (
    close_run_resource_scope,
    create_run_resource_scope,
)

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module")
def fragmented_cluster() -> Iterator[tuple[Cluster, str]]:
    with cooperative_ray_environment() as (directory, runtime_env):
        cluster = Cluster()
        try:
            head = cluster.add_node(
                num_cpus=2,
                resources={"model": 1},
                object_store_memory=80 * 1024**2,
                include_dashboard=False,
                temp_dir=directory,
            )
            cluster.add_node(num_cpus=1, resources={"model": 1}, object_store_memory=80 * 1024**2)
            cluster.add_node(num_cpus=2, object_store_memory=80 * 1024**2)
            ray.init(address=cluster.address, log_to_driver=False, runtime_env=runtime_env)
            try:
                cluster.wait_for_nodes()
                assert ray.cluster_resources()["CPU"] == 5
                yield cluster, head.node_id
            finally:
                ray.shutdown()
        finally:
            cluster.shutdown()


def input_task(count=12) -> EpisodeTask:
    return EpisodeTask.from_episodes(
        Episode(
            EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot_v21",
                    dataset_uri="file:///source",
                    episode_key=str(i),
                    source_order=i,
                ),
                frame_count=1,
            )
        )
        for i in range(count)
    )


@ray.remote(num_cpus=0)
class Visits:
    def __init__(self):
        self.visits = []

    def visit(self, uid):
        self.visits.append(uid)

    def snapshot(self):
        return self.visits


class Observe(Operator):
    def __init__(self, visits):
        super().__init__(
            name="observe",
            properties=OperatorProperties(
                deterministic=False,
                idempotent=False,
                has_side_effects=True,
                allows_retry=False,
            ),
        )
        self.visits = visits

    def process_episode(self, episode):
        ray.get(self.visits.visit.remote(episode.episode_uid))
        time.sleep(0.2)
        episode.metadata["computed"] = True


@ray.remote(num_cpus=2, resources={"model": 1})
class Parent:
    def run(self, owner, stage, task, enabled, memory_pressure=False, recovery=False):
        if not enabled:
            return stage.process(task)
        runtime = TailRuntime(
            coordinator=owner,
            group="tail",
            cap=4,
            resources={"num_cpus": 2, "resources": {"model": 1}},
            blueprints={stage.name: ray.cloudpickle.dumps(stage)},
        )
        from recipe.executor.ray_data import cooperative_tail as tail

        fragment = pressured_fragment if memory_pressure else tail._FRAGMENT_TASK
        if recovery:
            fragment = recovering_fragment
        with (
            patch.object(tail, "_FRAGMENT_TASK", fragment),
            runtime.batch(1),
        ):
            return runtime.process(stage, task)


@ray.remote(max_retries=0, retry_exceptions=False)
def pressured_fragment(*args):
    from recipe.executor.memory_pressure import MemoryHeadroom
    from recipe.executor.ray_data import cooperative_tail as tail

    with patch.object(tail, "read_memory_headroom", return_value=MemoryHeadroom(10000, 1)):
        return tail._remote_fragment(*args)


@ray.remote(max_retries=0, retry_exceptions=False)
def recovering_fragment(blueprint, payload, token, owner, *args):
    from recipe.executor.memory_pressure import MemoryHeadroom
    from recipe.executor.ray_data import cooperative_tail as tail

    if not ray.get(owner.allow_helper.remote()):
        with patch.object(tail, "read_memory_headroom", return_value=MemoryHeadroom(10000, 1)):
            return tail._remote_fragment(blueprint, payload, token, owner, *args)
    return tail._remote_fragment(blueprint, payload, token, owner, *args)


class HealthyCoordinator(TailCoordinator):
    def __init__(self, scope):
        super().__init__(
            expected_tasks=1, workspace_budget_bytes=16 * 1024**2, resource_scope=scope
        )


class RecoveryCoordinator(HealthyCoordinator):
    def __init__(self, scope):
        super().__init__(scope)
        self.recovery_open = False
        self.declines = 0
        self.recovered_tokens = set()
        self.recovered_completed = 0

    def allow_helper(self):
        if not self.recovery_open:
            self.declines += 1
        return self.recovery_open

    def claim(self, parent, token, index):
        claimed = super().claim(parent, token, index)
        if token == "reclaimed" and claimed:
            self.recovery_open = True
        return claimed

    def assign(self, parent, donor, indices, amount):
        grant = super().assign(parent, donor, indices, amount)
        if donor == "reclaimed" and grant is not None:
            self.recovered_tokens.add(grant[0])
        return grant

    def received(self, token, episodes):
        super().received(token, episodes)
        if token in self.recovered_tokens:
            self.recovered_completed += 1

    def recovery_stats(self):
        return self.declines, self.recovered_completed


@ray.remote(num_cpus=2, resources={"model": 1})
class Blocker:
    def ready(self):
        return True


class ContendedCoordinator(HealthyCoordinator):
    """Another workload takes the selected node immediately after the idle snapshot."""

    def __init__(self, scope):
        super().__init__(scope)
        self.blocker = None

    def reserve(self, *args):
        grant = super().reserve(*args)
        if grant is not None and self.blocker is None:
            self.blocker = Blocker.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(grant[1], soft=False)
            ).remote()
            ray.get(self.blocker.ready.remote(), timeout=10)
        return grant

    def stop_blocker(self):
        if self.blocker is not None:
            ray.kill(self.blocker)


def reserved_parent_scope(node):
    scope = create_run_resource_scope("scheduling-test")
    identity = scope.for_group("tail").as_dict()
    ray.get(
        scope.broker.register_group.remote(identity, 4, {"num_cpus": 2, "resources": {"model": 1}})
    )
    ray.get(
        scope.broker.register_group.remote(
            scope.for_group("drain").as_dict(), 1, {"num_cpus": 1}, role="drain"
        )
    )
    grant = ray.get(scope.broker.request.remote(identity, "parent", "task", node_hint=node))
    ray.get(scope.broker.submitted.remote(grant["token"]))
    ray.get(scope.broker.started.remote(grant["token"]))
    return scope


def test_fragmented_cluster_keeps_original_task_local(fragmented_cluster):
    _, node = fragmented_cluster
    scope = reserved_parent_scope(node)
    owner = ray.remote(num_cpus=0)(HealthyCoordinator).remote(scope)
    actor = Parent.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
    ).remote()
    trackers = []
    try:
        original = input_task()
        for enabled in (False, True):
            visits = Visits.remote()
            trackers.append(visits)
            output = ray.get(
                actor.run.remote(owner, Observe(visits), copy.deepcopy(original), enabled),
                timeout=12,
            )
            assert output.task_id == original.task_id
            assert all(ep.metadata["computed"] for ep in output.episodes)
            recorded = ray.get(visits.snapshot.remote())
            assert len(recorded) == len(set(recorded)) == 12
        snapshot = ray.get(owner.snapshot.remote())
        assert snapshot["granted_helpers"] == 0
        assert snapshot["active_helpers"] == snapshot["reserved_bytes"] == 0
    finally:
        ray.get(owner.close.remote())
        shutdown_coordinator(owner)
        ray.kill(actor)
        for tracker in trackers:
            ray.kill(tracker)
        close_run_resource_scope(scope)


def test_lost_node_capacity_reclaims_only_unstarted_work(fragmented_cluster):
    cluster, node = fragmented_cluster
    spare = cluster.add_node(num_cpus=2, resources={"model": 1}, object_store_memory=80 * 1024**2)
    cluster.wait_for_nodes()
    scope = reserved_parent_scope(node)
    owner = ray.remote(num_cpus=0)(ContendedCoordinator).remote(scope)
    actor = Parent.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
    ).remote()
    visits = Visits.remote()
    try:
        original = input_task()
        output = ray.get(actor.run.remote(owner, Observe(visits), original, True), timeout=25)
        assert output.task_id == original.task_id
        assert all(ep.metadata["computed"] for ep in output.episodes)
        recorded = ray.get(visits.snapshot.remote())
        assert len(recorded) == len(set(recorded)) == 12
        assert all(len(ep.governance) == 1 for ep in output.episodes)
        snapshot = ray.get(owner.snapshot.remote())
        assert snapshot["granted_helpers"] == snapshot["revoked_unstarted_helpers"] == 1
        assert snapshot["started_helpers"] == 0
    finally:
        ray.get(owner.stop_blocker.remote())
        ray.get(owner.close.remote())
        shutdown_coordinator(owner)
        ray.kill(actor)
        ray.kill(visits)
        cluster.remove_node(spare)
        close_run_resource_scope(scope)


def test_helper_memory_pressure_completes_original_task_once_on_parent(fragmented_cluster):
    cluster, node = fragmented_cluster
    spare = cluster.add_node(num_cpus=2, resources={"model": 1}, object_store_memory=80 * 1024**2)
    cluster.wait_for_nodes()
    scope = reserved_parent_scope(node)
    owner = ray.remote(num_cpus=0)(HealthyCoordinator).remote(scope)
    actor = Parent.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
    ).remote()
    visits = Visits.remote()
    try:
        original = input_task()
        output = ray.get(actor.run.remote(owner, Observe(visits), original, True, True), timeout=25)
        assert output.task_id == original.task_id
        assert tuple(ep.ref for ep in output.episodes) == tuple(ep.ref for ep in original.episodes)
        assert all(ep.metadata["computed"] and len(ep.governance) == 1 for ep in output.episodes)
        recorded = ray.get(visits.snapshot.remote())
        assert len(recorded) == len(set(recorded)) == 12
        snapshot = ray.get(owner.snapshot.remote())
        assert snapshot["granted_helpers"] > 0
        assert snapshot["started_helpers"] == snapshot["completed_helpers"] == 0
        assert snapshot["active_helpers"] == snapshot["reserved_bytes"] == 0
        resources = ray.get(scope.broker.snapshot.remote())
        assert resources["grant_count"] == 1  # Only the original parent reservation remains.
    finally:
        ray.get(owner.close.remote())
        shutdown_coordinator(owner)
        ray.kill(actor)
        ray.kill(visits)
        cluster.remove_node(spare)
        close_run_resource_scope(scope)


def test_reclaimed_work_rejoins_helpers_after_memory_recovers(fragmented_cluster):
    cluster, node = fragmented_cluster
    spare = cluster.add_node(num_cpus=2, resources={"model": 1}, object_store_memory=80 * 1024**2)
    cluster.wait_for_nodes()
    scope = reserved_parent_scope(node)
    owner = ray.remote(num_cpus=0)(RecoveryCoordinator).remote(scope)
    actor = Parent.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
    ).remote()
    visits = Visits.remote()
    try:
        original = input_task(24)
        output = ray.get(
            actor.run.remote(owner, Observe(visits), original, True, False, True), timeout=30
        )
        assert output.task_id == original.task_id
        assert tuple(ep.ref for ep in output.episodes) == tuple(ep.ref for ep in original.episodes)
        assert all(ep.metadata["computed"] and len(ep.governance) == 1 for ep in output.episodes)
        recorded = ray.get(visits.snapshot.remote())
        assert len(recorded) == len(set(recorded)) == 24
        declines, recovered_completed = ray.get(owner.recovery_stats.remote())
        assert declines > 0 and recovered_completed > 0
        snapshot = ray.get(owner.snapshot.remote())
        assert snapshot["active_helpers"] == snapshot["reserved_bytes"] == 0
        assert ray.get(scope.broker.snapshot.remote())["grant_count"] == 1
    finally:
        ray.get(owner.close.remote())
        shutdown_coordinator(owner)
        ray.kill(actor)
        ray.kill(visits)
        cluster.remove_node(spare)
        close_run_resource_scope(scope)
