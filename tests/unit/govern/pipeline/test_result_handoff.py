from concurrent.futures import ThreadPoolExecutor, TimeoutError

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.govern.pipeline.result_handoff import ResultHandoff, ResultReference


def assert_shared(box):
    state = box.snapshot()
    total = sum(
        state[key]
        for key in (
            "source_control_bytes",
            "metadata_queued_bytes",
            "completion_control_bytes",
            "reserved_bytes",
            "advance_reserved_bytes",
        )
    )
    assert state["total_reserved_bytes"] == total <= state["budget_bytes"]
    assert state["available_bytes"] == state["budget_bytes"] - total
    assert state["pending_source_control_bytes"] <= state["source_control_bytes"]
    return state


@pytest.mark.parametrize("prefetched", [False, True])
def test_shared_source_and_consumption_window_rejects_unfillable_batch(prefetched):
    box = ResultHandoff(budget_bytes=150000, run_id="batch-budget")
    if prefetched:
        assert box.task_payload_admitted("first", 1, "d", 1)
        with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
            box.configure_source_batches((("operator", 2),))
    else:
        box.configure_source_batches((("operator", 2),))
        with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
            box.task_payload_admitted("first", 1, "d", 1)


def test_old_partition_insufficient_shared_pool_can_fill_batch():
    box = ResultHandoff(budget_bytes=2 * 1024**2, run_id="batch-budget")
    box.configure_source_batches((("operator", 2),))
    assert box.task_payload_admitted("first", 1, "d", 1)
    assert box.task_payload_admitted("second", 1, "d", 1)
    assert_shared(box)


def test_unfused_window_includes_consumption_and_converts_without_double_charge():
    size, workspace = 64 * 1024 + 9, 32000
    box = ResultHandoff(
        budget_bytes=4 * size + workspace,
        run_id="multi",
        estimate_workspace=lambda rows, payload: workspace,
    )
    box.configure_source_batches((("first", 2), ("second", 3)))
    for i in range(4):
        assert box.can_admit()
        assert box.task_payload_admitted(str(i), 1, "d", 1)
        assert assert_shared(box)["total_reserved_bytes"] == box.budget_bytes
    assert not box.can_admit()
    assert box.try_acquire(workspace)
    assert assert_shared(box)["advance_reserved_bytes"] == 0
    assert box.try_receive(ResultReference("0", "d", None, live=object()))
    item = box.take()
    box.completed(item, 1)
    box.release(workspace)
    assert box.can_admit()
    assert box.task_payload_admitted("next", 1, "d", 1)
    assert_shared(box)


def test_larger_source_checks_joint_window_before_retaining_pending():
    box = ResultHandoff(budget_bytes=200000, run_id="growth")
    box.configure_source_batches((("operator", 2),))
    assert box.task_payload_admitted("a", 1, "d", 1)
    with pytest.raises(DataInvariantError, match="task_id=b"):
        box.task_payload_admitted("b", 1, "d", 20000)
    assert box.snapshot()["pending_source_control_bytes"] == 0


def test_larger_pending_is_charged_and_release_allows_retry():
    box = ResultHandoff(budget_bytes=400000, run_id="pending")
    assert box.task_payload_admitted("a", 1, "d", 1)
    assert not box.task_payload_admitted("b", 1, "d", 20000)
    assert assert_shared(box)["pending_source_control_bytes"] == 4096 + 8 * 20000
    assert not box.task_payload_admitted("b", 1, "d", 20000)
    box.completed(ResultReference("a", "d", None, live=object()), 1)
    assert box.task_payload_admitted("b", 1, "d", 20000)
    assert assert_shared(box)["pending_source_control_bytes"] == 0


def test_pending_that_cannot_fit_waits_without_unaccounted_buffer():
    box = ResultHandoff(budget_bytes=400000, run_id="pending")
    for name in ("a", "b", "c"):
        assert box.task_payload_admitted(name, 1, "d", 1)
    assert not box.task_payload_admitted("d", 1, "d", 20000)
    assert assert_shared(box)["pending_source_control_bytes"] == 0
    for name in ("a", "b", "c"):
        box.completed(ResultReference(name, "d", None, live=object()), 1)
    assert box.task_payload_admitted("d", 1, "d", 20000)
    assert_shared(box)


def test_processing_waits_before_consumption_then_uses_freed_shared_credit():
    box = ResultHandoff(budget_bytes=100, run_id="consumer")
    assert box.try_acquire(80)
    assert not box.try_acquire(30)
    assert box.snapshot()["processing_capacity_waits"] == 1
    box.release(80)
    assert box.try_acquire(100)
    assert not box.try_acquire(1)
    with pytest.raises(DataInvariantError, match="budget"):
        box.try_acquire(101)
    box.release(100)
    assert assert_shared(box)["total_reserved_bytes"] == 0


def test_replay_queue_backpressure_wakes_on_owner_and_failure():
    box = ResultHandoff(budget_bytes=9000, run_id="independent")
    first = ResultReference("a", "d", None, workspace_bytes=1000)
    second = ResultReference("b", "d", None, workspace_bytes=1000)
    box.restore(first)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(box.restore, second)
        with pytest.raises(TimeoutError):
            waiting.result(timeout=0.05)
        assert box.take() is first
        assert not waiting.done()
        box.completed(first, 1)
        waiting.result(timeout=1)
        waiting = pool.submit(box.restore, first)
        with pytest.raises(TimeoutError):
            waiting.result(timeout=0.05)
        box.fail(RuntimeError("owner failed"))
        with pytest.raises(RuntimeError, match="owner failed"):
            waiting.result(timeout=1)


def test_completion_is_reserved_before_empty_dataset_and_converts_even_when_full():
    box = ResultHandoff(budget_bytes=20000, run_id="empty")
    assert box.dataset_admitted("empty")
    before = assert_shared(box)
    assert box.try_acquire(before["available_bytes"])
    assert not box.dataset_admitted("other")
    future = box.complete_dataset("empty")
    assert assert_shared(box)["total_reserved_bytes"] == box.budget_bytes
    notice = box.take(allow_results=False)
    notice.future.set_result(None)
    assert future.done()
    assert box.dataset_admitted("other")
    box.release(before["available_bytes"])
    box.complete_dataset("other").set_result(None)
    assert assert_shared(box)["total_reserved_bytes"] == 0


def test_control_notification_preserves_dependency_and_failure_wakes_future():
    box = ResultHandoff(budget_bytes=1024**2, run_id="control")
    assert box.dataset_admitted("active")
    reference = ResultReference("restored", "active", None)
    box.restore(reference)
    future = box.complete_dataset("active")
    notification = box.take(allow_results=False)
    assert notification.future is future
    assert box.has_pending("active")
    assert box.take() is reference
    assert box.has_pending("active")
    box.completed(reference, 1)
    assert not box.has_pending("active")
    notification.future.set_result(None)
    assert box.dataset_admitted("other")
    pending = box.complete_dataset("other")
    box.fail(RuntimeError("publication failed"))
    with pytest.raises(RuntimeError, match="publication failed"):
        pending.result()
    box.close()
    assert assert_shared(box)["total_reserved_bytes"] == 0
    with pytest.raises(RuntimeError, match="publication failed"):
        box.task_payload_admitted("late", 1, "d", 1)


def test_pressure_stops_new_source_but_admitted_consumption_can_use_entire_pool():
    box = ResultHandoff(budget_bytes=1024**2, run_id="pressure", pressured=lambda: True)
    assert not box.can_admit()
    assert box.try_acquire(box.budget_bytes)
    box.release(box.budget_bytes)
    assert_shared(box)


def test_oversize_descriptor_rejected_before_queueing():
    from types import SimpleNamespace

    box = ResultHandoff(budget_bytes=65536, run_id="metadata")
    with pytest.raises(DataInvariantError, match="shared Driver budget"):
        box.prepare(SimpleNamespace(task_id="x" * 10000))
    assert box.empty and box.snapshot()["metadata_queued_bytes"] == 0


@pytest.mark.parametrize("queued", [False, True])
def test_completed_work_does_not_sleep_or_pop_unadmitted_results(queued, monkeypatch):
    box = ResultHandoff(budget_bytes=1024**2, run_id="completed")
    reference = ResultReference("a", "d", None)
    if queued:
        box.restore(reference)
    monkeypatch.setattr(box._condition, "wait", lambda _: pytest.fail("completed work must drain"))
    assert box.take(allow_results=False, completed_work=lambda: True) is None
    if queued:
        assert box.take() is reference


def test_async_completion_wakes_owner_waiting_with_full_admission(monkeypatch):
    from concurrent.futures import Future
    from threading import Event

    box = ResultHandoff(budget_bytes=1024**2, run_id="wakeup")
    reference = ResultReference("a", "d", None)
    box.restore(reference)
    completed = Future()
    completed.add_done_callback(lambda _: box.notify_progress())
    waiting = Event()
    original_wait = box._condition.wait

    def wait(_timeout):
        waiting.set()
        return original_wait(5)

    monkeypatch.setattr(box._condition, "wait", wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        taken = pool.submit(box.take, allow_results=False, completed_work=completed.done)
        assert waiting.wait(1)
        completed.set_result(None)
        assert taken.result(timeout=1) is None
    assert box.take() is reference


def test_variable_task_sizes_return_credit_without_growing_total_reservation():
    size = 64 * 1024 + 9 * 1000
    box = ResultHandoff(
        budget_bytes=3 * size + 32000,
        run_id="variable",
        estimate_workspace=lambda rows, payload: 32000,
    )
    box.configure_source_batches((("batch", 3),))
    for key, payload in (("small", 1), ("large", 1000), ("other", 1)):
        assert box.task_payload_admitted(key, 1, "d", payload)
    assert_shared(box)
    for key in ("small", "other", "large"):
        assert box.try_receive(ResultReference(key, "d", None, live=object()))
        entry = box.take()
        before = assert_shared(box)["total_reserved_bytes"]
        box.completed(entry, 1)
        assert assert_shared(box)["total_reserved_bytes"] <= before
        box.completed(entry, 1)
        assert_shared(box)
    assert box.snapshot()["total_reserved_bytes"] == 0


def test_replay_does_not_hide_live_producer_that_can_still_return_a_result():
    box = ResultHandoff(budget_bytes=1024**2, run_id="mixed")
    assert box.task_payload_admitted("live", 1, "d", 1)
    box.restore(ResultReference("restored", "d", None))
    assert box.has_unreceived_sources()
    assert box.try_receive(ResultReference("live", "d", None, live=object()))
    assert not box.has_unreceived_sources()
    for _ in range(2):
        box.completed(box.take(), 1)
    assert box.snapshot()["live_pending_results"] == 0
    box.close()
    with pytest.raises(RuntimeError, match="closed"):
        box.task_admitted(1, "late")
    assert box.snapshot()["inflight_tasks"] == 0


def test_descriptor_wait_signals_retained_consumer_to_flush():
    box = ResultHandoff(budget_bytes=20000, run_id="descriptor")
    assert box.try_acquire(19000)
    item = ResultReference("a", "", None)
    assert not box.try_receive(item)
    assert box.control_waiting
    box.release(19000)
    assert box.try_receive(item)
    assert not box.control_waiting
    box.completed(box.take(), 1)
    assert box.snapshot()["total_reserved_bytes"] == 0


def test_cross_dataset_batch_reserves_notices_for_the_whole_source_window():
    size, workspace = 64 * 1024 + 9, 32000
    notice = 4096 + 8
    box = ResultHandoff(
        budget_bytes=2 * size + workspace + 2 * notice,
        run_id="cross-dataset",
        estimate_workspace=lambda rows, payload: workspace,
    )
    box.configure_source_datasets(("a", "b"))
    box.configure_source_batches((("batch", 2),))
    assert box.dataset_admitted("a")
    assert box.task_payload_admitted("first", 1, "a", 1)
    assert_shared(box)
    assert box.dataset_admitted("b")
    assert box.can_admit()
    assert box.task_payload_admitted("second", 1, "b", 1)
    assert_shared(box)

    insufficient = ResultHandoff(
        budget_bytes=box.budget_bytes - 1,
        run_id="cross-dataset-insufficient",
        estimate_workspace=lambda rows, payload: workspace,
    )
    insufficient.configure_source_datasets(("a", "b"))
    insufficient.configure_source_batches((("batch", 2),))
    assert insufficient.dataset_admitted("a")
    with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
        insufficient.task_payload_admitted("first", 1, "a", 1)


def test_replay_refusal_keeps_the_incomplete_source_batch_window_available():
    size, workspace = 64 * 1024 + 9, 32000
    box = ResultHandoff(
        budget_bytes=2 * size + workspace + 2 * (4096 + 8),
        run_id="live-replay-live",
        estimate_workspace=lambda rows, payload: workspace,
    )
    box.configure_source_datasets(("d",))
    box.configure_source_batches((("batch", 2),))
    assert box.dataset_admitted("d")
    assert box.task_payload_admitted("first", 1, "d", 1)
    replay = ResultReference("replay", "d", None, workspace_bytes=70000)
    assert not box.try_restore(replay)
    assert box.task_payload_admitted("second", 1, "d", 1)
    assert_shared(box)


def test_other_task_workspace_is_temporary_pressure_for_source_admission():
    box = ResultHandoff(
        budget_bytes=200000,
        run_id="temporary-workspace",
        estimate_workspace=lambda rows, payload: 100000 if rows == 2 else 50000,
    )
    assert box.dataset_admitted("d")
    assert box.task_payload_admitted("old", 2, "d", 1)
    assert not box.task_payload_admitted("new", 1, "d", 1)
    assert_shared(box)
    box.completed(ResultReference("old", "d", None, live=object()), 2)
    assert box.task_payload_admitted("new", 1, "d", 1)
    assert_shared(box)


def test_other_publication_notices_are_temporary_pressure_for_replay():
    box = ResultHandoff(budget_bytes=20000, run_id="temporary-publications")
    for name in ("a", "b", "c", "d"):
        assert box.dataset_admitted(name)
    first = box.complete_dataset("a")
    second = box.complete_dataset("b")
    replay = ResultReference("replay", "d", None, workspace_bytes=4000)
    assert not box.try_restore(replay)
    first.set_result(None)
    second.set_result(None)
    assert box.try_restore(replay)
    assert_shared(box)


def test_old_publication_notice_does_not_make_a_new_source_permanently_oversized():
    size, workspace, notice = 64 * 1024 + 9, 32000, 4096 + 8
    box = ResultHandoff(
        budget_bytes=size + workspace + notice,
        run_id="source-publication",
        estimate_workspace=lambda rows, payload: workspace,
    )
    box.configure_source_datasets(("a", "b"))
    assert box.dataset_admitted("a")
    publication = box.complete_dataset("a")
    assert box.dataset_admitted("b")
    assert not box.task_payload_admitted("new", 1, "b", 1)
    assert_shared(box)
    publication.set_result(None)
    assert box.task_payload_admitted("new", 1, "b", 1)
    assert_shared(box)


@pytest.mark.parametrize("cancelled", [False, True])
def test_batch_window_change_waits_for_temporary_processing_credit(cancelled):
    from threading import Event

    box = ResultHandoff(
        budget_bytes=200000,
        run_id="batch-reconfigure",
        estimate_workspace=lambda rows, payload: 32000,
    )
    assert box.try_acquire(100000)
    assert box.task_payload_admitted("source", 1, "d", 1)
    waiting = Event()
    original_wait = box._condition.wait

    def wait(timeout):
        waiting.set()
        return original_wait(timeout)

    box._condition.wait = wait
    with ThreadPoolExecutor(max_workers=1) as pool:
        configured = pool.submit(box.configure_source_batches, (("batch", 2),))
        assert waiting.wait(1)
        assert not configured.done()
        assert assert_shared(box)["source_window_tasks"] == 1
        if cancelled:
            box.fail(RuntimeError("cancel batch configuration"))
            with pytest.raises(RuntimeError, match="cancel batch configuration"):
                configured.result(timeout=1)
        else:
            box.release(100000)
            configured.result(timeout=1)
            assert assert_shared(box)["source_window_tasks"] == 2


def test_larger_pending_waits_for_previous_workspace_with_same_budget():
    box = ResultHandoff(
        budget_bytes=420000,
        run_id="transient-pending",
        estimate_workspace=lambda rows, size: 280000 if rows == 100 else 65000,
    )
    assert box.task_payload_admitted("old", 100, "", 1)
    assert box.can_admit()
    assert not box.task_payload_admitted("new", 1, "", 10000)
    assert assert_shared(box)["pending_source_control_bytes"] == 0
    box.completed(ResultReference("old", "", None, live=object()), 100)
    assert box.task_payload_admitted("new", 1, "", 10000)
    assert_shared(box)


def test_capacity_revision_ignores_refused_requests_and_diagnostic_timers():
    box = ResultHandoff(budget_bytes=100, run_id="revision")
    assert box.try_acquire(90)
    revision = box.capacity_revision
    assert not box.try_acquire(20)
    box.snapshot()
    box.snapshot()
    box.notify_progress()
    assert box.capacity_revision == revision
    box.release(90)
    assert box.capacity_revision > revision


def test_fenced_unreceived_source_releases_full_and_pending_credit():
    box = ResultHandoff(budget_bytes=400000, run_id="fenced")
    assert box.task_payload_admitted("a", 1, "d", 1)
    assert not box.task_payload_admitted("b", 1, "d", 20000)
    assert box.snapshot()["pending_source_control_bytes"] > 0
    box.discard_source("b", 1)
    assert box.snapshot()["pending_source_control_bytes"] == 0
    assert box.snapshot()["inflight_tasks"] == 1
    box.discard_source("a", 1)
    state = assert_shared(box)
    assert state["inflight_tasks"] == 0
    assert state["inflight_rows"] == 0
    assert state["source_control_bytes"] == 0
    assert box.task_payload_admitted("next", 1, "other", 1)


def test_intrinsic_source_window_validation_fails_without_mutating_shared_capacity():
    box = ResultHandoff(budget_bytes=1024 * 1024, run_id="invalid-batch")
    before = box.snapshot()
    with pytest.raises(DataInvariantError, match="cannot fill execution batches"):
        box.validate_source_batch_capacity((("physical", 512),))
    assert box.snapshot() == before
    box.validate_source_batch_capacity((("single", 160),))
    assert box.snapshot() == before
    assert not box.can_configure_source_batches((("old", 160), ("new", 160)))
    assert box.snapshot() == before


def test_intrinsic_window_ignores_other_generation_workspace_and_temporary_usage():
    box = ResultHandoff(
        budget_bytes=1024 * 1024,
        run_id="other-generation",
        estimate_workspace=lambda rows, size: 900_000,
    )
    box.configure_source_datasets(("d",))
    assert box.task_payload_admitted("old", 1, "d", 1)
    before = box.snapshot()
    box.validate_source_batch_capacity((("new", 4),))
    assert box.snapshot() == before
    with pytest.raises(DataInvariantError, match="task_id=old"):
        box.validate_source_batch_capacity((("new", 4),), task_ids=("old",))
    assert not box.can_configure_source_batches((("new", 4),))
    box.discard_source("old", 1)
    assert box.can_configure_source_batches((("new", 4),))


def test_retiring_sealed_namespace_only_shrinks_guard_and_keeps_actual_leases():
    box = ResultHandoff(budget_bytes=16 * 1024 * 1024, run_id="retire")
    box.configure_source_datasets(("d",))
    box.configure_source_batches((("1:old-shape", 8), ("10:healthy", 4)))
    assert box.task_payload_admitted("old-task", 1, "d", 128)
    assert box.try_acquire(1000)
    before = box.snapshot()
    sources, workspaces = dict(box._source_sizes), dict(box._workspaces)
    box.retire_source_batches("1:")
    after = box.snapshot()
    assert after["source_window_tasks"] == 4
    assert after["advance_reserved_bytes"] < before["advance_reserved_bytes"]
    for key in (
        "source_control_bytes",
        "metadata_queued_bytes",
        "reserved_bytes",
        "inflight_tasks",
    ):
        assert after[key] == before[key]
    assert box._source_sizes == sources
    assert box._workspaces == workspaces
    assert box._source_batches == (("10:healthy", 4),)
    revision = box.capacity_revision
    box.retire_source_batches("1:")
    assert box.capacity_revision == revision
    with pytest.raises(ValueError, match="namespace"):
        box.retire_source_batches("1")
    box.retire_source_batches("10:")
    assert box.snapshot()["source_window_tasks"] == 1
    box.release(1000)
