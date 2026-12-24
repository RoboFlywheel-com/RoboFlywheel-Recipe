"""Fail-stop iteration and transport cleanup for PyTorch 2.13.

Successful delivery, dispatch, sampling and callbacks use PyTorch's implementations.
Errors terminate the current iterator; disposal drains only already issued results.
"""

from __future__ import annotations

import time
from queue import Empty
from typing import Any

from torch.utils.data import DataLoader, _utils
from torch.utils.data.dataloader import (
    _MultiProcessingDataLoaderIter,
    _SingleProcessDataLoaderIter,
)

_CLOSE_SECONDS = 10.0


class _FailStopSingleIterator(_SingleProcessDataLoaderIter):  # type: ignore[misc]
    def _next_data(self) -> Any:
        # Sampler exhaustion is normal; StopIteration from a callback is failure.
        index = self._next_index()
        try:
            data = self._dataset_fetcher.fetch(index)
            if self._pin_memory:
                data = _utils.pin_memory.pin_memory(data, self._pin_memory_device)
            return data
        except StopIteration:
            self._iteration_failed = True
            raise

    def __next__(self) -> Any:
        if getattr(self, "_iteration_failed", False):
            raise RuntimeError("DataLoader iteration is closed after an earlier error")
        try:
            return super().__next__()
        except StopIteration:
            raise
        except BaseException:
            self._iteration_failed = True
            raise


class _TransportSafeIterator(_MultiProcessingDataLoaderIter):  # type: ignore[misc]
    def __init__(self, loader: DataLoader[Any]) -> None:
        try:
            super().__init__(loader)
        except BaseException as error:
            self._stop_after_error(error)
            raise

    def _reset(self, loader: DataLoader[Any], first_iter: bool = False) -> None:
        try:
            super()._reset(loader, first_iter)
        except BaseException as error:
            self._stop_after_error(error)
            raise

    def _stop_after_error(self, error: BaseException) -> None:
        self._iteration_failed = True
        # Sampler initialization can fail before native _reset creates statuses.
        if not hasattr(self, "_workers_status"):
            self._workers_status = [True] * len(getattr(self, "_workers", []))
        try:
            self._shutdown_workers()
        except Exception as cleanup_error:
            raise error from cleanup_error

    def __next__(self) -> Any:
        if getattr(self, "_iteration_failed", False):
            raise RuntimeError("DataLoader iteration is closed after an earlier error")
        try:
            return super().__next__()
        except StopIteration:
            raise
        except BaseException as error:
            # An exception traceback can keep this iterator alive after the
            # caller releases it. Stop its workers before returning that error.
            self._stop_after_error(error)
            raise

    def _process_data(self, data: Any, worker_idx: int) -> Any:
        try:
            return super()._process_data(data, worker_idx)
        except StopIteration as error:
            # Here StopIteration came from a worker, not native sampler exhaustion.
            self._stop_after_error(error)
            raise

    def _shutdown_workers(self) -> None:
        if not hasattr(self, "_shutdown"):
            return  # Native construction failed before workers were created.
        if (
            getattr(self, "_shutdown", True)
            or _utils.python_exit_status is not False
            or not hasattr(self, "_tasks_outstanding")
        ):
            super()._shutdown_workers()
            return

        # Keep queue endpoints alive until their feeder threads finish. In cyclic
        # GC, cancelling join alone can otherwise close an endpoint still in use.
        queues = list(self._index_queues)
        deadline = time.monotonic() + _CLOSE_SECONDS
        try:
            # Do not call next()/process_data(): they dispatch replacement work
            # and advance the caller's sampler/RNG. These results were issued
            # already, and are discarded without exposing prefetched exceptions.
            for _ in range(self._tasks_outstanding):
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError("DataLoader pending-result cleanup timed out")
                    try:
                        result = self._data_queue.get(timeout=min(0.1, remaining))
                        del result
                        break
                    except Empty:
                        if any(not worker.is_alive() for worker in self._workers):
                            raise RuntimeError("DataLoader worker exited during cleanup") from None
        finally:
            try:
                super()._shutdown_workers()
            finally:
                for queue in queues:
                    queue.close()
                    thread = queue._thread
                    if thread is not None:
                        thread.join(_CLOSE_SECONDS)
                        if thread.is_alive():
                            raise RuntimeError("DataLoader index queue cleanup timed out")
        if any(worker.exitcode != 0 for worker in self._workers):
            raise RuntimeError("DataLoader worker did not exit normally during cleanup")


class _TrainingDataLoader(DataLoader[Any]):  # type: ignore[misc]
    _iterator: Any

    def __iter__(self) -> Any:
        if self._iterator is not None and getattr(self._iterator, "_shutdown", False):
            self._iterator = None
        return super().__iter__()

    def _get_iterator(self) -> Any:
        if self.num_workers == 0:
            return _FailStopSingleIterator(self)
        self.check_worker_number_rationality()
        return _TransportSafeIterator(self)
