from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import Future

import pytest

from recipe.govern.pipeline.multipass.cooperative import DatasetSessions, run_steps


def test_waiting_datasets_do_not_occupy_threads_or_change_sqlite_owner():
    release: Future[None] = Future()
    all_ready = threading.Event()
    owners = []
    entered = []

    def session(index):
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE TABLE result(value INTEGER)")
            db.execute("INSERT INTO result VALUES (?)", (index,))
            owners.append(threading.get_ident())
            entered.append(index)
            if len(entered) == 64:
                all_ready.set()
            yield release
            assert threading.get_ident() == owners[0]
            return db.execute("SELECT value FROM result").fetchone()[0]
        finally:
            db.close()

    with DatasetSessions() as sessions:
        futures = [sessions.submit(lambda i=i: session(i)) for i in range(64)]
        try:
            assert all_ready.wait(5), "waiting Dataset sessions prevented later admission"
        finally:
            release.set_result(None)
        assert [future.result(timeout=5) for future in futures] == list(range(64))
    assert len(set(owners)) == 1


def test_cancellation_closes_sessions_on_their_owner_thread():
    entered = threading.Event()
    pending: Future[None] = Future()
    closed = []

    def session():
        owner = threading.get_ident()
        try:
            entered.set()
            yield pending
        finally:
            closed.append((owner, threading.get_ident()))

    with pytest.raises(RuntimeError, match="cancel"), DatasetSessions() as sessions:
        future = sessions.submit(session)
        assert entered.wait(5)
        raise RuntimeError("cancel")
    assert future.cancelled()
    assert closed and closed[0][0] == closed[0][1]


def test_synchronous_driver_lets_session_handle_future_failure():
    pending: Future[None] = Future()
    pending.set_exception(ValueError("expected"))

    def session():
        yield pending
        with pytest.raises(ValueError, match="expected"):
            pending.result()
        return "handled"

    assert run_steps(session()) == "handled"


def test_cancellation_does_not_hold_coordinator_lock_during_generator_cleanup():
    service_lock = threading.Lock()
    entered = threading.Event()
    locked = threading.Event()
    cleanup = threading.Event()
    pending: Future[None] = Future()

    def session():
        try:
            entered.set()
            yield pending
        finally:
            cleanup.set()
            with service_lock:
                pass

    sessions = DatasetSessions()
    result = sessions.submit(session)
    assert entered.wait(5)

    def service_progress():
        with service_lock:
            locked.set()
            assert cleanup.wait(5)
            pending.set_result(None)

    waker = threading.Thread(target=service_progress, daemon=True)
    waker.start()
    assert locked.wait(5)
    closer = threading.Thread(
        target=sessions.__exit__, args=(RuntimeError, RuntimeError("cancel"), None), daemon=True
    )
    closer.start()
    closer.join(5)
    waker.join(5)
    assert not closer.is_alive() and not waker.is_alive()
    assert result.cancelled()
