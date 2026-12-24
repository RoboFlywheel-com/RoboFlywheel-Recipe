"""Attempt-local cancellation of a Ray Data stream, including its first output."""

from __future__ import annotations

import itertools
import time
from concurrent.futures import Future
from contextlib import suppress
from threading import Lock
from typing import Any

from ray.data._internal.block_batching.iter_batches import BatchIterator
from ray.data._internal.iterator.iterator_impl import DataIteratorImpl


class PullStreamCancellation:
    """Retain only this attempt's executor and stop it when its owner fails."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._executor: Any = None
        self._error: BaseException | None = None
        self._acknowledgements: set[Future[None]] = set()

    def raise_if_cancelled(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise error

    def register_acknowledgement(self) -> Future[None]:
        """Atomically reject late callbacks or enroll their confirmation wait."""
        with self._lock:
            if self._error is not None:
                raise self._error
            acknowledgement: Future[None] = Future()
            self._acknowledgements.add(acknowledgement)
        return acknowledgement

    def acknowledge(
        self, acknowledgement: Future[None], error: BaseException | None = None
    ) -> None:
        with self._lock:
            if acknowledgement not in self._acknowledgements:
                return
            self._acknowledgements.remove(acknowledgement)
        if error is None:
            acknowledgement.set_result(None)
        else:
            acknowledgement.set_exception(error)

    def register(self, executor: Any) -> None:
        with self._lock:
            self._executor = executor
            error = self._error
        if error is not None:
            executor.shutdown(force=True, exception=error)
            raise error

    def cancel(self, error: BaseException) -> None:
        with self._lock:
            if self._error is not None:
                return
            self._error = error
            executor = self._executor
            acknowledgements = tuple(self._acknowledgements)
            self._acknowledgements.clear()
        # Release Python callbacks before SDK shutdown can wait for them.
        for acknowledgement in acknowledgements:
            acknowledgement.set_exception(error)
        if executor is not None:
            executor.shutdown(force=True, exception=error)


class CancellableDataIterator(DataIteratorImpl):  # type: ignore[misc]
    """Keep Ray's batching path but expose execution before waiting for row one.

    Ray 2.58's Dataset._execute_to_iterator captures _current_executor only after
    fetching the first bundle. A long first Task would otherwise hide the only
    cancellation handle from the Driver that is aborting the attempt.
    """

    def __init__(self, dataset: Any, cancellation: PullStreamCancellation) -> None:
        super().__init__(dataset)
        self._cancellation = cancellation

    def _create_batch_iterator(self, ref_bundles_iter: Any, **kwargs: Any) -> Any:
        if kwargs.get("prefetch_batches", 1) != 0:
            return super()._create_batch_iterator(ref_bundles_iter, **kwargs)
        return _SynchronousTerminalBatchIterator(ref_bundles_iter, **kwargs)

    def _to_ref_bundle_iterator(self) -> Any:
        dataset = self._base_dataset
        cached_bundle = dataset._cache.get_bundle(dataset._logical_plan.dag)
        if cached_bundle is not None:
            dataset._current_executor = None
            return iter([cached_bundle]), dataset._cache.get_stats(), False, None
        executor = dataset._create_executor()
        dataset._current_executor = executor
        try:
            bundles = dataset._build_bundle_iterator(executor)
            self._cancellation.register(executor)
            # Preserve Ray's first-bundle priming and populated stats, after
            # exposing the handle needed to cancel that potentially long wait.
            remaining = iter(bundles)
            with suppress(StopIteration):
                bundles = itertools.chain([next(remaining)], remaining)
        except BaseException:
            executor.shutdown(force=True)
            raise
        stats = executor.get_stats()
        dataset._cache.set_stats(stats)
        return bundles, stats, False, executor


class _SynchronousTerminalBatchIterator(BatchIterator):  # type: ignore[misc]
    """Own zero-prefetch terminal iteration inside the joined consumer thread.

    Ray 2.58's BatchIterator uses iter_threaded even with prefetch_batches=0.
    Closing its generator only signals the worker, so a failed Driver callback
    can reach ray.shutdown while that worker still accesses the core worker.
    Keep Ray's formatting and timing contexts, with deterministic iterator and
    idle-prefetcher cleanup before the consumer Future becomes complete.
    """

    def _iter_batches(self) -> Any:
        batches = iter(self._pipeline(self._ref_bundles))
        self.before_epoch_start()
        try:
            while True:
                with self.get_next_batch_context():
                    blocked_start = time.perf_counter()
                    try:
                        batch = next(batches)
                    except StopIteration:
                        break
                    blocked_end = time.perf_counter()
                self._attribute_blocked_time(batch, blocked_start, blocked_end)
                with self.yield_batch_context(batch):
                    yield batch.data
        finally:
            try:
                close = getattr(batches, "close", None)
                if callable(close):
                    close()
            finally:
                self._prefetcher.stop()
                # Zero-prefetch uses WaitBlockPrefetcher, whose thread is idle;
                # stop() wakes its condition but does not join it in Ray 2.58.
                thread = getattr(self._prefetcher, "_thread", None)
                if thread is not None:
                    thread.join()
                self.after_epoch_end()
