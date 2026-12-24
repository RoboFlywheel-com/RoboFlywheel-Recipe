from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from recipe.common.storage.config import TransferStorageProfile
from recipe.common.storage.transfer import TransferBudget
from recipe.executor.cluster import client as cluster
from recipe.training import sample_runtime as runtime


@pytest.mark.parametrize("used", [False, True])
def test_lazy_cluster_context_retains_only_its_started_client(monkeypatch, used):
    events = []

    class Client:
        state = cluster.ClusterState.NEW

        def __init__(self, **kwargs):
            pass

        def start(self):
            events.append("start")
            self.state = cluster.ClusterState.CONNECTED

        def close(self):
            events.append("close")
            self.state = cluster.ClusterState.CLOSED

    monkeypatch.setattr(cluster, "ClusterClient", Client)
    resources = SimpleNamespace(
        deployment=SimpleNamespace(
            thaw=lambda: SimpleNamespace(memory=SimpleNamespace(ray_spill_directory=None))
        )
    )
    with (
        pytest.raises(ValueError, match="caller failed"),
        runtime.sample_execution_context(resources, {}) as context,
    ):
        if used:
            with context:
                pass
            with context:
                pass
        raise ValueError("caller failed")
    # A never-acquired context must not disconnect an existing caller-owned Ray session.
    assert events == (["start", "close"] if used else [])


@pytest.mark.parametrize("exit_mode", ["read_failure", "submit_failure", "early_close"])
def test_recovery_drains_inflight_reads_before_checkpoint_owner_can_exit(monkeypatch, exit_mode):
    budget = TransferBudget(TransferStorageProfile(max_transfer_workers=2, max_pending_transfers=2))
    artifacts = SimpleNamespace(stores=SimpleNamespace(transfer_budget=budget))
    slow_started, release, consumer_done = threading.Event(), threading.Event(), threading.Event()
    completed = []
    errors = []

    def recover(checkpoint, job, identity, artifacts):
        if job == "slow":
            slow_started.set()
            assert release.wait(5), "test did not release the in-flight read"
            completed.append(job)
            return {"job": job}
        assert slow_started.wait(5)
        if exit_mode == "read_failure":
            raise ValueError("original read failure")
        return {"job": job}

    monkeypatch.setattr(runtime, "recovered_episode", recover)
    jobs = ["slow", "fast"] if exit_mode == "submit_failure" else ["fast", "slow"]
    if exit_mode == "submit_failure":
        submit = budget.submit_task
        submissions = 0

        def submit_with_failure(*args, **kwargs):
            nonlocal submissions
            submissions += 1
            if submissions == 2:
                assert slow_started.wait(5)
                raise ValueError("original submit failure")
            return submit(*args, **kwargs)

        monkeypatch.setattr(budget, "submit_task", submit_with_failure)

    def consume():
        iterator = runtime.recovered_episodes(jobs, object(), object(), artifacts)
        try:
            if exit_mode == "early_close":
                assert next(iterator)[0] == "fast"
                iterator.close()
            else:
                list(iterator)
        except BaseException as error:
            errors.append(error)
        finally:
            consumer_done.set()

    consumer = threading.Thread(target=consume)
    consumer.start()
    try:
        assert slow_started.wait(5)
        # The enclosing checkpoint owner must not be allowed to close while this read runs.
        assert not consumer_done.wait(0.1)
        release.set()
        assert consumer_done.wait(5)
        consumer.join(timeout=5)
        assert completed == ["slow"]
        assert budget.snapshot().pending_transfers == 0
        if exit_mode == "early_close":
            assert not errors
        else:
            assert len(errors) == 1
            assert str(errors[0]) == f"original {exit_mode.split('_')[0]} failure"
    finally:
        release.set()
        consumer.join(timeout=5)
        budget.close()


def test_parallel_recovery_yields_canonical_jobs_order(monkeypatch):
    budget = TransferBudget(TransferStorageProfile(max_transfer_workers=2, max_pending_transfers=2))
    second_finished = threading.Event()
    artifacts = SimpleNamespace(stores=SimpleNamespace(transfer_budget=budget))

    def recover(checkpoint, job, identity, artifacts):
        if job == "first":
            assert second_finished.wait(5)
        else:
            second_finished.set()
        return {"job": job}

    monkeypatch.setattr(runtime, "recovered_episode", recover)
    try:
        result = list(
            runtime.recovered_episodes(["first", "second"], object(), object(), artifacts)
        )
        assert [job for job, _ in result] == ["first", "second"]
        assert budget.snapshot().pending_transfers == 0
    finally:
        budget.close()
