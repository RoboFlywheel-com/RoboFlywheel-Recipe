"""Process-wide file construction through upload, with request-derived backpressure."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from threading import BoundedSemaphore, local
from typing import TypeVar

_T = TypeVar("_T")


class FileWorkQueue:
    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.capacity = 2 * workers
        self._pending = BoundedSemaphore(self.capacity)
        self._building = BoundedSemaphore(workers)
        self._local = local()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="publication-file")

    @contextmanager
    def permit(self) -> Iterator[None]:
        if getattr(self._local, "inside", False):
            yield
            return
        with self._building:
            self._local.inside = True
            try:
                yield
            finally:
                self._local.inside = False

    def submit(
        self, operation: Callable[..., _T], /, *args: object, **kwargs: object
    ) -> Future[_T]:
        self._pending.acquire()
        context = copy_context()

        def work() -> _T:
            with self.permit():
                return context.run(operation, *args, **kwargs)

        try:
            future = self._pool.submit(work)
            future.add_done_callback(lambda _: self._pending.release())
            return future
        except BaseException:
            self._pending.release()
            raise

    def close(self) -> None:
        self._pool.shutdown(wait=True)
