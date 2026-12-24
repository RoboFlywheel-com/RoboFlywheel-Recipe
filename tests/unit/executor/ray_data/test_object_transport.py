from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.executor.ray_data.object_transport import NodeResultOwner, ResultTransport


def test_head_envelope_does_not_allocate_object_store_capacity_twice(monkeypatch):
    from recipe.executor import memory_pressure

    monkeypatch.setattr(
        memory_pressure, "read_memory_headroom", lambda: memory_pressure.MemoryHeadroom(1000, 900)
    )
    owner = NodeResultOwner(budget_bytes=300, driver_budget_bytes=400)
    assert owner.budget_bytes == 100  # 1000 - 200 margin - 300 Plasma - 400 Driver.
    with pytest.raises(ValueError, match="no node result capacity"):
        NodeResultOwner(budget_bytes=300, driver_budget_bytes=500)


def test_output_transfer_conserves_quota_and_many_small_results_have_no_count_cap():
    owner = NodeResultOwner(budget_bytes=32 * 1024**2)
    owner.pressure.pressured = lambda: False
    token, amount = owner.reserve_work(1)
    results = [owner.take_result_lease(token, 1) for _ in range(5000)]
    assert owner.snapshot()["total_reserved_bytes"] == amount
    assert owner.snapshot()["entries"] == 5000
    owner.release_work(token)
    owner.release_work(token)
    assert owner.snapshot()["total_reserved_bytes"] == 5000
    for result in results:
        owner.release(result)
        owner.release(result)
    assert owner.snapshot()["total_reserved_bytes"] == 0


def test_blocked_put_does_not_block_release_or_resurrect_late_result(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import ray

    entered, release = Event(), Event()

    def put(value):
        entered.set()
        assert release.wait(2)
        return value

    monkeypatch.setattr(ray, "put", put)
    owner = NodeResultOwner(budget_bytes=100)
    token = owner.reserve(10)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(owner.store, "late", token)
        try:
            assert entered.wait(1)
            owner.release(token)
            assert owner.snapshot()["total_reserved_bytes"] == 0
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="released before publication"):
            pending.result(timeout=1)
    assert owner.snapshot()["retained_objects"] == 0


def test_cancelled_memory_get_exits_between_bounded_rpc_waits(monkeypatch):
    from threading import Event

    import ray

    from recipe.executor.ray_data.object_transport import get_with_cancellation

    cancelled = Event()

    def timeout(reference, *, timeout):
        assert timeout == 1
        cancelled.set()
        raise ray.exceptions.GetTimeoutError("still waiting")

    monkeypatch.setattr(ray, "get", timeout)
    with pytest.raises(RuntimeError, match="cancelled"):
        get_with_cancellation(object(), cancelled)


def test_node_result_owner_bounds_and_releases_refs(monkeypatch):
    import ray

    monkeypatch.setattr(ray, "put", lambda value: ("object", value))
    owner = NodeResultOwner(budget_bytes=20)
    token = owner.reserve(20)
    assert owner.reserve(1) is None
    assert owner.store("payload", token) is None
    assert owner.borrow(token) == (("object", "payload"),)
    with pytest.raises(ValueError, match="already been published"):
        owner.store("duplicate", token)
    assert owner.snapshot()["retained_objects"] == 1
    owner.release(token)
    owner.release(token)
    assert owner.snapshot()["reserved_bytes"] == 0
    assert owner.snapshot()["retained_objects"] == 0
    token = owner.reserve(10)
    owner.store("payload", token)
    owner.close()
    assert owner.snapshot()["entries"] == owner.snapshot()["retained_objects"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        owner.store("late", token)


def test_checkpoint_bytes_share_bounded_token_without_filesystem(tmp_path, monkeypatch):
    import tempfile

    import ray

    monkeypatch.setattr(ray, "put", lambda value: ("object", value))
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **k: pytest.fail("Worker checkpoint directory")
    )
    owner = NodeResultOwner(budget_bytes=64 * 1024**2)
    token = owner.reserve(100)
    owner.store("payload", token, checkpoint=b"checkpoint")
    assert owner.read(token, 1, 4) == b"heck"
    assert owner.snapshot()["checkpoint_reserved_bytes"] == 10
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="invalid checkpoint block"):
        owner.read(token, 10, 1)
    owner.release(token)
    assert owner.snapshot()["checkpoint_reserved_bytes"] == 0
    assert owner.snapshot()["retained_objects"] == 0
    with pytest.raises(RuntimeError, match="no longer owned"):
        owner.read(token, 0, 1)
    owner.close()
    owner.close()


def test_checkpoint_bytes_cannot_exceed_combined_memory_reservation(monkeypatch):
    import ray

    monkeypatch.setattr(ray, "put", lambda value: pytest.fail("oversize payload reached Ray"))
    owner = NodeResultOwner(budget_bytes=100)
    token = owner.reserve(20)
    with pytest.raises(ValueError, match="memory reservation"):
        owner.store("payload", token, checkpoint=b"x" * 11)
    assert owner.snapshot()["checkpoint_reserved_bytes"] == 0
    assert owner.snapshot()["reserved_bytes"] == 20
    owner.release(token)
    owner.close()


def test_transport_close_cleans_every_owner_when_first_rpc_fails(monkeypatch):
    import ray

    calls = []

    class Owner:
        def __init__(self, name):
            self.name = name
            self.close = SimpleNamespace(remote=lambda: name)
            self.snapshot = SimpleNamespace(remote=lambda: {"total_reserved_bytes": 0})

    first, second = Owner("first"), Owner("second")
    transport = object.__new__(ResultTransport)
    transport.owners = {"a": first, "b": second}
    transport._closed_snapshots = {}

    def get(value, **kwargs):
        calls.append(("close", value))
        if value == "first":
            raise RuntimeError("first owner unavailable")
        return value

    monkeypatch.setattr(ray, "get", get)
    monkeypatch.setattr(ray, "kill", lambda owner, **kwargs: calls.append(("kill", owner.name)))
    transport.close()
    assert ("close", "second") in calls
    assert ("kill", "second") in calls
    assert not transport.owners
    assert transport.snapshot() == {"a": {"cleanup_verified": 0}, "b": {"total_reserved_bytes": 0}}


def test_worker_work_lease_bounds_expansion_and_pressure(tmp_path: Path, monkeypatch):
    import recipe.executor.ray_data.object_transport as module

    pressured = False
    gate = SimpleNamespace(
        latest=SimpleNamespace(limit_bytes=256 * 1024**2),
        pressured=lambda: pressured,
    )
    monkeypatch.setattr(module, "MemoryPressureGate", lambda: gate)
    owner = NodeResultOwner(budget_bytes=64 * 1024**2)
    try:
        initial, _ = owner.reserve_work(1)
        owner.observe_work(initial, 128 * 1024, 1)
        owner.release_work(initial)
        token, _ = owner.reserve_work(1)
        assert owner.reserve_work(1) is None
        assert owner.snapshot()["work_reserved_bytes"] == 64 * 1024**2
        with pytest.raises(ValueError, match="work lease"):
            owner.observe_work(token, 65 * 1024**2, 1)
        assert owner.snapshot()["work_reserved_bytes"] == 64 * 1024**2
        owner.observe_work(token, 20 * 1024**2, 1)
        assert owner.snapshot()["work_reserved_bytes"] == 64 * 1024**2
        owner.release_work(token)
        pressured = True
        assert owner.reserve_work(1) is None
        pressured = False
        assert owner.reserve_work(1) is not None
        assert owner.snapshot()["work_peak_bytes"] <= owner.work_budget_bytes
        with pytest.raises(ValueError, match="batch exceeds"):
            owner.reserve_work(1000000)
    finally:
        owner.close()
    assert owner.snapshot()["work_reserved_bytes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        owner.reserve_work(1)


def test_each_output_can_grow_without_competing_with_another_work_batch():
    mib = 1024**2
    owner = NodeResultOwner(budget_bytes=256 * mib)
    owner.pressure.pressured = lambda: False
    first, reserved = owner.reserve_work(20)
    assert owner.reserve_work(20) is None
    owner.observe_work(first, 20 * mib, 20)
    result = owner.take_result_lease(first, 14 * mib)
    owner.release_work(first)
    owner.release(result)

    for size in (5 * mib, 20 * mib, 60 * mib):
        token, _ = owner.reserve_work(20)
        assert owner.reserve_work(20) is None
        owner.observe_work(token, size, 20)
        owner.release_work(token)
    assert owner.snapshot()["work_peak_bytes"] <= reserved
    assert owner.snapshot()["total_reserved_bytes"] == 0
    owner.close()


def test_warm_result_growth_waits_for_prior_results_to_be_consumed():
    mib = 1024**2
    owner = NodeResultOwner(budget_bytes=128 * mib)
    owner.pressure.pressured = lambda: False
    try:
        first, _ = owner.reserve_work(1)
        owner.observe_work(first, 5 * mib, 1)
        retained = owner.take_result_lease(first, 5 * mib)
        owner.release_work(first)
        assert owner.reserve_work(1) is None
        owner.release(retained)
        next_work, _ = owner.reserve_work(1)
        owner.observe_work(next_work, 20 * mib, 1)
        assert owner.snapshot()["total_reserved_bytes"] <= 128 * mib
        owner.release_work(next_work)
        assert owner.snapshot()["total_reserved_bytes"] == 0
    finally:
        owner.close()


def test_cancelled_first_work_does_not_leave_an_unusable_cold_reservation():
    owner = NodeResultOwner(budget_bytes=64 * 1024**2)
    owner.pressure.pressured = lambda: False
    first, _ = owner.reserve_work(20)
    owner.release_work(first)
    retry, _ = owner.reserve_work(20)
    owner.observe_work(retry, 20 * 1024**2, 20)
    owner.release_work(retry)
    assert owner.snapshot()["total_reserved_bytes"] == 0
    owner.close()


def test_terminal_stage_acquires_work_lease_before_computation_and_keeps_until_yield():
    from contextlib import contextmanager

    from tests.contract.executor.test_ray_data_adapter import ProbeStage, ProbeTask

    from recipe.common.core.errors import FailurePolicy
    from recipe.executor.ray_data.adapter import create_stage_task

    events = []

    class GuardedStage(ProbeStage):
        def process(self, task):
            assert events[0] == "acquired"
            assert "released" not in events
            events.append("computed")
            return super().process(task)

    class Transform:
        @contextmanager
        def processing_scope(self, items):
            assert len(items) == 2
            events.append("acquired")
            try:
                yield
            finally:
                events.append("released")

        def __call__(self, item):
            assert "released" not in events
            events.append("encoded")
            return item

    fn = create_stage_task(
        GuardedStage(),
        failure_policy=FailurePolicy(),
        run_id="guarded",
        terminal_transform=Transform(),
    )
    outputs = fn({"item": [ProbeTask("a", 1), ProbeTask("b", 2)]})
    first = next(outputs)
    assert len(first["item"]) == 1 and "released" not in events
    outputs.close()
    assert events[-1] == "released"
