"""Transport disposal must not replenish the native prefetch window."""

from queue import Empty
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("torch")
from recipe.training import _loader_lifecycle as lifecycle


def iterator(monkeypatch, pending=2):
    item = object.__new__(lifecycle._TransportSafeIterator)
    item._shutdown = False
    item._tasks_outstanding = pending
    item._data_queue = Mock()
    item._data_queue.get.side_effect = [(0, "first"), (1, "second")]
    thread = Mock()
    thread.is_alive.return_value = False
    queue = Mock(_thread=thread)
    item._index_queues = [queue]
    item._workers = [SimpleNamespace(exitcode=0, is_alive=lambda: True)]
    item._try_put_index = Mock(side_effect=AssertionError("must not dispatch during disposal"))

    def native_close(self):
        self._shutdown = True

    monkeypatch.setattr(lifecycle._MultiProcessingDataLoaderIter, "_shutdown_workers", native_close)
    return item, queue


def test_worker_completion_returns_capacity_to_the_originating_worker(monkeypatch):
    item, _ = iterator(monkeypatch, pending=0)
    item._workers_num_tasks = [2, 1]
    item._try_put_index = Mock()
    assert item._process_data("batch", 1) == "batch"
    assert item._workers_num_tasks == [2, 0]
    item._try_put_index.assert_called_once_with()
    item._shutdown_workers()


def test_cleanup_receives_only_dispatched_results_and_joins_queue(monkeypatch):
    item, queue = iterator(monkeypatch)
    item._shutdown_workers()
    assert item._data_queue.get.call_count == 2
    item._try_put_index.assert_not_called()
    queue.close.assert_called_once()
    queue._thread.join.assert_called_once()
    item._shutdown_workers()
    assert item._data_queue.get.call_count == 2


def test_cleanup_timeout_is_visible_and_still_stops_native_workers(monkeypatch):
    item, queue = iterator(monkeypatch)
    item._data_queue.get.side_effect = Empty
    monkeypatch.setattr(lifecycle, "_CLOSE_SECONDS", 0)
    with pytest.raises(RuntimeError, match="timed out"):
        item._shutdown_workers()
    assert item._shutdown
    queue.close.assert_called_once()
    item._try_put_index.assert_not_called()


def test_cleanup_rejects_abnormal_worker_exit(monkeypatch):
    item, _ = iterator(monkeypatch, pending=0)
    item._workers[0].exitcode = -6
    with pytest.raises(RuntimeError, match="did not exit normally"):
        item._shutdown_workers()


def test_worker_error_closes_before_propagation_and_cannot_continue(monkeypatch):
    item, queue = iterator(monkeypatch)
    error = IndexError("invalid record")
    native_next = Mock(side_effect=error)
    monkeypatch.setattr(lifecycle._MultiProcessingDataLoaderIter, "__next__", native_next)
    with pytest.raises(IndexError) as caught:
        next(item)
    assert caught.value is error
    assert item._shutdown
    queue._thread.join.assert_called_once()
    with pytest.raises(RuntimeError, match="closed after an earlier error"):
        next(item)
    native_next.assert_called_once()


def test_zero_worker_error_stops_only_current_iterator():
    sampler = [0, 2]
    loader = lifecycle._TrainingDataLoader(["a", "b"], sampler=sampler, batch_size=1)
    item = iter(loader)
    assert next(item) == ["a"]
    with pytest.raises(IndexError):
        next(item)
    with pytest.raises(RuntimeError, match="closed after an earlier error"):
        next(item)
    sampler[:] = [1, 0]
    assert list(loader) == [["b"], ["a"]]


class StopRows:
    def __getitem__(self, index):
        if index == 1:
            raise StopIteration("getitem stopped")
        return index


def stop_collate(rows):
    if rows == [1]:
        raise StopIteration("collate stopped")
    return rows


@pytest.mark.parametrize("source", ["getitem", "collate"])
@pytest.mark.parametrize("workers,persistent", [(0, False), (2, False), (2, True)])
def test_callback_stop_iteration_is_fail_stop_but_sampler_exhaustion_is_normal(
    source, workers, persistent
):
    sampler = [0, 1, 2]
    loader = lifecycle._TrainingDataLoader(
        StopRows() if source == "getitem" else [0, 1, 2],
        sampler=sampler,
        batch_size=1,
        collate_fn=stop_collate,
        num_workers=workers,
        persistent_workers=persistent,
        multiprocessing_context="spawn" if workers else None,
    )
    item = iter(loader)
    children = list(item._workers) if workers else []
    assert next(item) == [0]
    with pytest.raises(StopIteration, match=f"{source} stopped") as error:
        next(item)
    # Retaining the exception and iterator must not retain this round's workers.
    assert error.value.__traceback__ is not None
    assert all(child.exitcode == 0 for child in children)
    with pytest.raises(RuntimeError, match="closed after an earlier error"):
        next(item)
    sampler[:] = [2, 0]
    assert list(loader) == [[2], [0]]
    assert list(loader) == [[2], [0]]  # Normal exhaustion permits another epoch.
    if persistent:
        loader._iterator._shutdown_workers()
