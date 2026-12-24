"""Bounded result ownership, durable tail completion and error propagation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from recipe.training.sample_runtime import SampleCompletion, _SampleCommitReceiver


def item(index):
    return SampleCompletion((str(index),), {"episode_uid": str(index)})


def finish(receiver):
    future = receiver.complete_dataset("stream")
    while not future.done():
        receiver.wait_for_progress()
    future.result()


def test_slow_writer_keeps_receiving_bounded_and_tail_is_durable():
    entered, release = Event(), Event()
    batches = []

    def commit(batch):
        entered.set()
        assert release.wait(5)
        batches.append([value.episode_uids[0] for value in batch])

    with _SampleCommitReceiver(commit) as receiver:
        try:
            for index in range(32):
                assert receiver.try_receive(item(index))
            assert entered.wait(5)
            assert receiver.can_acknowledge()
            assert not receiver.can_admit()
            assert not receiver.try_receive(item(32))
            future = receiver.complete_dataset("stream")
            assert not future.done() and not batches
        finally:
            release.set()
        while not future.done():
            receiver.wait_for_progress()
        assert batches == [[str(i) for i in range(16)], [str(i) for i in range(16, 32)]]


def test_partial_tail_and_empty_stream_complete():
    batches = []
    with _SampleCommitReceiver(batches.append) as receiver:
        assert receiver.try_receive(item(0))
        assert receiver.try_receive(item(1))
        finish(receiver)
    assert [[v.episode_uids for v in batch] for batch in batches] == [[("0",), ("1",)]]
    with _SampleCommitReceiver(batches.append) as receiver:
        finish(receiver)
    assert len(batches) == 1


def test_idle_partial_batch_flushes_before_input_exhaustion(monkeypatch):
    from recipe.training import sample_runtime

    clock = [1.0]
    monkeypatch.setattr(sample_runtime.time, "monotonic", lambda: clock[0])
    committed = Event()
    with _SampleCommitReceiver(lambda _: committed.set()) as receiver:
        assert receiver.try_receive(item(0))
        assert not committed.is_set()
        clock[0] += 1.01
        receiver.poll()
        assert committed.wait(5)
        finish(receiver)


def test_commit_failure_stops_admission_and_never_completes():
    def fail(batch):
        raise OSError("checkpoint failure")

    with (
        pytest.raises(OSError, match="checkpoint failure"),
        _SampleCommitReceiver(fail) as receiver,
    ):
        assert receiver.try_receive(item(0))
        finish(receiver)
    assert not receiver._completion.done()


def test_failure_waits_for_writer_before_checkpoint_owner_closes():
    entered, release, closed = Event(), Event(), Event()

    def commit(batch):
        entered.set()
        assert release.wait(5)

    def run():
        with (
            pytest.raises(ValueError, match="input failed"),
            _SampleCommitReceiver(commit) as receiver,
        ):
            for i in range(16):
                assert receiver.try_receive(item(i))
            assert entered.wait(5)
            raise ValueError("input failed")
        closed.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run)
        try:
            assert entered.wait(5)
            assert not closed.wait(0.02)
        finally:
            release.set()
        future.result(timeout=5)
    assert closed.is_set()


def test_byte_backpressure_flushes_and_large_single_result_is_not_rejected():
    big = SampleCompletion(("large",), {"payload": "x" * (16 * 1024 * 1024)})
    sizes = []
    with _SampleCommitReceiver(lambda batch: sizes.append(len(batch))) as receiver:
        assert receiver.try_receive(item(0))
        assert not receiver.try_receive(big)
        assert receiver.try_receive(big)
        finish(receiver)
    assert sizes == [1, 1]


def test_noncompletion_and_late_results_rejected():
    with _SampleCommitReceiver(lambda _: None) as receiver:
        with pytest.raises(ValueError, match="Episode failed"):
            receiver.prepare(object())
        finish(receiver)
        with pytest.raises(ValueError, match="after stream completion"):
            receiver.try_receive(item(0))


def test_early_successful_exit_cannot_discard_a_tail_and_fake_durable_completion():
    entered, release = Event(), Event()
    committed = []

    def commit(batch):
        entered.set()
        assert release.wait(5)
        committed.extend(batch)

    with (
        pytest.raises(ValueError, match="did not complete durably"),
        _SampleCommitReceiver(commit) as receiver,
    ):
        try:
            for i in range(32):
                assert receiver.try_receive(item(i))
            assert entered.wait(5)
            future = receiver.complete_dataset("stream")
            assert not future.done()
        finally:
            release.set()
    assert len(committed) == 16
    assert not future.done()


def test_early_exit_preserves_background_error():
    def fail(batch):
        raise OSError("background write failed")

    with (
        pytest.raises(OSError, match="background write failed"),
        _SampleCommitReceiver(fail) as receiver,
    ):
        assert receiver.try_receive(item(0))
        receiver.complete_dataset("stream")


def test_byte_full_pending_batch_stops_new_admission():
    entered, release = Event(), Event()
    batches = []

    def commit(batch):
        entered.set()
        assert release.wait(5)
        batches.append(batch)

    large = SampleCompletion(("large",), {"payload": "x" * (8 * 1024 * 1024)})
    with _SampleCommitReceiver(commit) as receiver:
        try:
            for i in range(16):
                assert receiver.try_receive(item(i))
            assert entered.wait(5)
            assert receiver.try_receive(large)
            assert not receiver.try_receive(large)
            assert not receiver.can_admit()
        finally:
            release.set()
        finish(receiver)
    assert [len(batch) for batch in batches] == [16, 1]
