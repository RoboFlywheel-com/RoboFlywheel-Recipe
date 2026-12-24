from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from time import sleep

import pytest

from recipe.common.storage import TransferBudget, TransferStorageProfile


def _profile(**overrides: int) -> TransferStorageProfile:
    values = TransferStorageProfile().to_dict()
    values.update(overrides)
    return TransferStorageProfile(**values)


def test_request_caps_are_hard_across_concurrent_callers() -> None:
    budget = TransferBudget(
        _profile(
            max_concurrent_requests=4,
            max_concurrent_upload_requests=2,
            multipart_upload_threads=2,
        )
    )
    release = Event()

    def request(*, upload: bool) -> None:
        with budget.request(upload=upload):
            release.wait(timeout=2)

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(request, upload=index % 2 == 0) for index in range(12)]
        for _ in range(100):
            snapshot = budget.snapshot()
            if snapshot.peak_active_requests == 4 and snapshot.peak_active_upload_requests == 2:
                break
            sleep(0.01)
        release.set()
        for future in futures:
            future.result(timeout=2)

    snapshot = budget.snapshot()
    assert snapshot.peak_active_requests == 4
    assert snapshot.peak_active_upload_requests == 2


def test_weighted_request_acquires_atomically_without_partial_capacity() -> None:
    budget = TransferBudget(
        _profile(
            max_concurrent_requests=4,
            max_concurrent_upload_requests=4,
            multipart_upload_threads=4,
        )
    )
    heavy_started = Event()
    release_heavy = Event()
    weighted_acquired = Event()
    light_acquired = Event()

    def hold_three() -> None:
        with budget.request(upload=True, weight=3):
            heavy_started.set()
            release_heavy.wait(timeout=2)

    def wait_for_two() -> None:
        with budget.request(upload=True, weight=2):
            weighted_acquired.set()

    holder = Thread(target=hold_three)
    holder.start()
    assert heavy_started.wait(timeout=1)
    waiter = Thread(target=wait_for_two)
    waiter.start()
    sleep(0.05)

    with budget.request(upload=True):
        light_acquired.set()
        assert budget.snapshot().active_requests == 4

    assert light_acquired.is_set()
    assert not weighted_acquired.is_set()
    release_heavy.set()
    holder.join(timeout=1)
    waiter.join(timeout=1)
    assert weighted_acquired.is_set()


def test_submit_applies_pending_backpressure_and_records_failures() -> None:
    budget = TransferBudget(_profile(max_transfer_workers=1, max_pending_transfers=1))
    release = Event()
    producer_returned = Event()

    first = budget.submit(lambda: release.wait(timeout=2))

    def submit_second() -> None:
        budget.submit(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        producer_returned.set()

    producer = Thread(target=submit_second)
    producer.start()
    sleep(0.05)
    assert not producer_returned.is_set()
    assert budget.snapshot().peak_pending_transfers == 1

    release.set()
    assert first.result(timeout=1) is True
    assert producer_returned.wait(timeout=1)
    producer.join(timeout=1)
    budget.close()

    snapshot = budget.snapshot()
    assert snapshot.submitted_transfers == 2
    assert snapshot.completed_transfers == 1
    assert snapshot.failed_transfers == 1
    assert snapshot.pending_transfers == 0


def test_submit_task_leaves_request_capacity_to_nested_store_operations() -> None:
    budget = TransferBudget(
        _profile(
            max_concurrent_requests=1,
            max_concurrent_upload_requests=1,
            max_transfer_workers=1,
            max_pending_transfers=1,
            max_download_parts_per_object=1,
            multipart_upload_threads=1,
        )
    )

    def nested_request() -> int:
        assert budget.snapshot().active_requests == 0
        with budget.request():
            return budget.snapshot().active_requests

    assert budget.submit_task(nested_request).result(timeout=1) == 1
    budget.close()
    snapshot = budget.snapshot()
    assert snapshot.completed_transfers == 1
    assert snapshot.failed_transfers == 0
    assert snapshot.pending_transfers == 0


def test_close_rejects_new_requests_and_submissions() -> None:
    budget = TransferBudget(_profile())
    budget.close()

    with pytest.raises(RuntimeError, match="closed"), budget.request():
        pass
    with pytest.raises(RuntimeError, match="closed"):
        budget.submit(lambda: None)


def test_snapshot_records_attempts_retries_statuses_and_payload_bytes() -> None:
    budget = TransferBudget(_profile())

    with budget.request():
        budget.record_downloaded_bytes(13)
    with budget.request(upload=True, weight=2):
        budget.record_uploaded_bytes(21)
    budget.record_retry()
    budget.record_response_status(429)
    budget.record_response_status(503)
    budget.record_response_status(404)

    snapshot = budget.snapshot()
    assert snapshot.request_attempts == 3
    assert snapshot.upload_request_attempts == 2
    assert snapshot.retry_attempts == 1
    assert snapshot.throttled_responses == 1
    assert snapshot.server_error_responses == 1
    assert snapshot.downloaded_bytes == 13
    assert snapshot.uploaded_bytes == 21
    assert snapshot.wall_time_seconds >= 0
    assert snapshot.to_dict()["effective_bytes_per_second"] >= 0


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_transfer_byte_metrics_reject_invalid_values(value: object) -> None:
    budget = TransferBudget(_profile())

    with pytest.raises(ValueError, match="non-negative integer"):
        budget.record_downloaded_bytes(value)  # type: ignore[arg-type]


def test_ordered_map_refills_without_waiting_for_the_batch_tail() -> None:
    budget = TransferBudget(_profile(max_transfer_workers=2, max_pending_transfers=2))
    release, tail_started, replacement_started = Event(), Event(), Event()
    consumed = []

    def items():
        for item in range(4):
            consumed.append(item)
            yield item

    def read(item):
        with budget.request():
            if item == 1:
                tail_started.set()
                assert release.wait(5)
            if item == 2:
                replacement_started.set()
            return item * 10

    iterator = budget.map_ordered(read, items())
    try:
        assert next(iterator) == (0, 0)
        assert tail_started.wait(2)
        assert consumed == [0, 1]
        with ThreadPoolExecutor(max_workers=1) as pool:
            tail = pool.submit(list, iterator)
            try:
                assert replacement_started.wait(2)
                assert not tail.done()
                assert consumed == [0, 1, 2]
            finally:
                release.set()
            assert tail.result(timeout=5) == [(1, 10), (2, 20), (3, 30)]
        assert budget.snapshot().peak_pending_transfers <= 2
        assert budget.snapshot().peak_active_requests <= 2
    finally:
        release.set()
        iterator.close()
        budget.close()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_ordered_map_rejects_invalid_window_before_reading(limit) -> None:
    budget = TransferBudget(_profile())
    try:
        with pytest.raises(ValueError, match="positive integer"):
            list(budget.map_ordered(lambda x: x, [1], max_pending=limit))
        assert budget.snapshot().submitted_transfers == 0
    finally:
        budget.close()


def test_ordered_map_closes_input_after_submission_failure(monkeypatch) -> None:
    budget = TransferBudget(_profile(max_transfer_workers=2, max_pending_transfers=2))
    started, release, input_closed = Event(), Event(), Event()

    def source():
        try:
            yield 1
            yield 2
        finally:
            input_closed.set()

    def read(item):
        started.set()
        assert release.wait(5)
        return item

    submit = budget.submit_task

    def fail_second(operation, item):
        if item == 2:
            assert started.wait(2)
            raise RuntimeError("submission failed")
        return submit(operation, item)

    monkeypatch.setattr(budget, "submit_task", fail_second)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(list, budget.map_ordered(read, source()))
            try:
                assert started.wait(2)
                assert not input_closed.is_set()
                assert not result.done()
            finally:
                release.set()
            with pytest.raises(RuntimeError, match="submission failed"):
                result.result(timeout=5)
        assert input_closed.is_set()
        assert budget.snapshot().pending_transfers == 0
    finally:
        release.set()
        budget.close()


@pytest.mark.parametrize("prefetch,expected", [(False, 2), (True, 4)])
def test_publication_prefetch_bounds_completed_results_while_head_is_slow(prefetch, expected):
    budget = TransferBudget(_profile(max_transfer_workers=2, max_pending_transfers=8))
    release, ready = Event(), Event()
    consumed = []
    completed = []

    def source():
        for item in range(20):
            consumed.append(item)
            yield item

    def read(item):
        with budget.request():
            if item == 0:
                assert release.wait(5)
            else:
                completed.append(item)
                if item == expected - 1:
                    ready.set()
        return item

    iterator = budget.map_ordered(read, source(), prefetch=prefetch)
    try:
        with ThreadPoolExecutor(1) as pool:
            head = pool.submit(next, iterator)
            try:
                assert ready.wait(2)
                assert consumed == list(range(expected))
                assert completed == list(range(1, expected))
                assert not head.done()
            finally:
                release.set()
            assert head.result(timeout=2) == (0, 0)
        assert list(iterator) == [(i, i) for i in range(1, 20)]
        snapshot = budget.snapshot()
        assert snapshot.peak_active_requests <= 2
        assert snapshot.peak_pending_transfers <= expected
    finally:
        release.set()
        iterator.close()
        budget.close()
