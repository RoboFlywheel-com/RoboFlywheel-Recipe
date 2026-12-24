"""Resume Dataset sessions on one owner thread without retaining waiting threads."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future, wait
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, TypeVar

T = TypeVar("T")


def run_steps(steps: Generator[Future[Any], None, T]) -> T:
    """Synchronous compatibility driver; failures are consumed inside the session."""
    try:
        while True:
            try:
                pending = next(steps)
            except StopIteration as stopped:
                return stopped.value  # type: ignore[no-any-return]
            wait((pending,))
    finally:
        steps.close()


@dataclass
class _Session:
    factory: Callable[[], Generator[Future[Any], None, Any]]
    result: Future[Any]
    steps: Generator[Future[Any], None, Any] | None = None
    pending: Future[Any] | None = None


class DatasetSessions(AbstractContextManager["DatasetSessions"]):
    """SQLite and iterator lifetimes stay on the single session owner thread."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._incoming: deque[_Session] = deque()
        self._sessions: list[_Session] = []
        self._closing = False
        self._cancel = False
        self._thread = threading.Thread(target=self._run, name="multipass-datasets", daemon=True)
        self._thread.start()

    def submit(self, factory: Callable[[], Generator[Future[Any], None, T]]) -> Future[T]:
        result: Future[T] = Future()
        with self._condition:
            if self._closing:
                raise RuntimeError("Dataset sessions are closed")
            self._incoming.append(_Session(factory, result))
            self._condition.notify_all()
        return result

    def _notify(self, _: Future[Any]) -> None:
        with self._condition:
            self._condition.notify_all()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._sessions.extend(self._incoming)
                self._incoming.clear()
                cancelled = tuple(self._sessions) if self._cancel else None
                if cancelled is not None:
                    self._sessions.clear()
                ready = [
                    session
                    for session in self._sessions
                    if session.pending is None or session.pending.done()
                ]
                if cancelled is None and not ready:
                    if self._closing and not self._sessions:
                        return
                    self._condition.wait()
                    continue
            if cancelled is not None:
                for session in cancelled:
                    try:
                        if session.steps is not None:
                            session.steps.close()
                    except BaseException as error:
                        session.result.set_exception(error)
                    else:
                        session.result.cancel()
                return
            for session in ready:
                try:
                    if session.steps is None:
                        session.steps = session.factory()
                    session.pending = next(session.steps)
                except StopIteration as stopped:
                    session.result.set_result(stopped.value)
                    self._sessions.remove(session)
                except BaseException as error:
                    session.result.set_exception(error)
                    self._sessions.remove(session)
                else:
                    session.pending.add_done_callback(self._notify)

    def __exit__(self, *exception: object) -> None:
        with self._condition:
            self._closing = True
            self._cancel = bool(exception and exception[0] is not None)
            self._condition.notify_all()
        self._thread.join()
