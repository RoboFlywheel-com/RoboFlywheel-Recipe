from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from recipe.common.storage.file_work import FileWorkQueue


def test_slow_upload_applies_shared_backpressure_until_operation_completes() -> None:
    queue = FileWorkQueue(1)
    building = Event()
    release_upload = Event()

    def file_job() -> str:
        with queue.permit():
            building.set()
            assert release_upload.wait(timeout=5)
        return "published"

    try:
        first = queue.submit(file_job)
        assert building.wait(timeout=5)
        second = queue.submit(lambda: "second")
        with ThreadPoolExecutor(1) as callers:
            third_submit = callers.submit(queue.submit, lambda: "third")
            assert not third_submit.done()
            release_upload.set()
            assert first.result(timeout=5) == "published"
            assert second.result(timeout=5) == "second"
            assert third_submit.result(timeout=5).result(timeout=5) == "third"
    finally:
        release_upload.set()
        queue.close()


def test_failed_file_job_releases_build_and_queue_permits() -> None:
    queue = FileWorkQueue(1)
    try:

        def fail() -> None:
            raise OSError("upload failed")

        with pytest.raises(OSError, match="upload failed"):
            queue.submit(fail).result(timeout=5)
        assert queue.submit(lambda: "retry").result(timeout=5) == "retry"
    finally:
        queue.close()


def test_cancelled_queued_file_releases_capacity_before_active_upload_finishes() -> None:
    queue = FileWorkQueue(1)
    started = Event()
    release = Event()

    def upload() -> None:
        started.set()
        assert release.wait(timeout=5)

    try:
        active = queue.submit(upload)
        assert started.wait(timeout=5)
        cancelled = queue.submit(lambda: "cancelled")
        assert cancelled.cancel()
        with ThreadPoolExecutor(1) as callers:
            replacement = callers.submit(queue.submit, lambda: "replacement").result(timeout=2)
        assert not active.done()
        release.set()
        active.result(timeout=5)
        assert replacement.result(timeout=5) == "replacement"
    finally:
        release.set()
        queue.close()
