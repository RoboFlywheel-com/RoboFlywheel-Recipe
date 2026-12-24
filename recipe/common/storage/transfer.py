"""Process-local transfer concurrency and queue budgets."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition
from time import monotonic
from typing import TypeVar

from recipe.common.storage.config import TransferStorageProfile
from recipe.common.storage.file_work import FileWorkQueue

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class TransferBudgetSnapshot:
    """One bounded, JSON-compatible observation of transfer resource usage."""

    active_requests: int
    active_upload_requests: int
    pending_transfers: int
    peak_active_requests: int
    peak_active_upload_requests: int
    peak_pending_transfers: int
    submitted_transfers: int
    completed_transfers: int
    failed_transfers: int
    request_attempts: int
    upload_request_attempts: int
    retry_attempts: int
    throttled_responses: int
    server_error_responses: int
    downloaded_bytes: int
    uploaded_bytes: int
    wall_time_seconds: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "active_requests": self.active_requests,
            "active_upload_requests": self.active_upload_requests,
            "pending_transfers": self.pending_transfers,
            "peak_active_requests": self.peak_active_requests,
            "peak_active_upload_requests": self.peak_active_upload_requests,
            "peak_pending_transfers": self.peak_pending_transfers,
            "submitted_transfers": self.submitted_transfers,
            "completed_transfers": self.completed_transfers,
            "failed_transfers": self.failed_transfers,
            "request_attempts": self.request_attempts,
            "upload_request_attempts": self.upload_request_attempts,
            "retry_attempts": self.retry_attempts,
            "throttled_responses": self.throttled_responses,
            "server_error_responses": self.server_error_responses,
            "downloaded_bytes": self.downloaded_bytes,
            "uploaded_bytes": self.uploaded_bytes,
            "wall_time_seconds": self.wall_time_seconds,
            "effective_bytes_per_second": (
                0.0
                if self.wall_time_seconds == 0
                else (self.downloaded_bytes + self.uploaded_bytes) / self.wall_time_seconds
            ),
        }


class TransferBudget:
    """Enforce one hard request cap and one bounded transfer queue per process/run."""

    def __init__(self, profile: TransferStorageProfile) -> None:
        if not isinstance(profile, TransferStorageProfile):
            raise TypeError("profile must be a TransferStorageProfile")
        self.profile = profile
        self.file_work = FileWorkQueue(profile.max_concurrent_requests)
        self._condition = Condition()
        self._active_requests = 0
        self._active_upload_requests = 0
        self._pending_transfers = 0
        self._peak_active_requests = 0
        self._peak_active_upload_requests = 0
        self._peak_pending_transfers = 0
        self._submitted_transfers = 0
        self._completed_transfers = 0
        self._failed_transfers = 0
        self._request_attempts = 0
        self._upload_request_attempts = 0
        self._retry_attempts = 0
        self._throttled_responses = 0
        self._server_error_responses = 0
        self._downloaded_bytes = 0
        self._uploaded_bytes = 0
        self._started_monotonic = monotonic()
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False

    @contextmanager
    def request(self, *, upload: bool = False, weight: int = 1) -> Iterator[None]:
        """Acquire actual remote-request capacity, blocking without partial acquisition."""

        self._validate_weight(upload=upload, weight=weight)
        with self._condition:
            if self._closed:
                raise RuntimeError("transfer budget is closed")
            self._condition.wait_for(
                lambda: self._request_capacity_available(upload, weight) or self._closed
            )
            if self._closed:
                raise RuntimeError("transfer budget is closed")
            self._active_requests += weight
            self._request_attempts += weight
            if upload:
                self._active_upload_requests += weight
                self._upload_request_attempts += weight
            self._peak_active_requests = max(self._peak_active_requests, self._active_requests)
            self._peak_active_upload_requests = max(
                self._peak_active_upload_requests, self._active_upload_requests
            )
        try:
            yield
        finally:
            with self._condition:
                self._active_requests -= weight
                if upload:
                    self._active_upload_requests -= weight
                self._condition.notify_all()

    def submit(
        self,
        operation: Callable[..., _R],
        /,
        *args: object,
        upload: bool = False,
        request_weight: int = 1,
        **kwargs: object,
    ) -> Future[_R]:
        """Submit one bounded transfer; producers block when the pending limit is full."""

        if not callable(operation):
            raise TypeError("operation must be callable")
        self._validate_weight(upload=upload, weight=request_weight)
        return self._submit_pending(
            operation,
            args,
            kwargs,
            upload=upload,
            request_weight=request_weight,
        )

    def submit_task(
        self,
        operation: Callable[..., _R],
        /,
        *args: object,
        **kwargs: object,
    ) -> Future[_R]:
        """Submit bounded work whose nested Store calls acquire request permits."""

        if not callable(operation):
            raise TypeError("operation must be callable")
        return self._submit_pending(operation, args, kwargs, upload=False, request_weight=None)

    def map_ordered(
        self,
        operation: Callable[[_T], _R],
        items: Iterable[_T],
        *,
        max_pending: int | None = None,
        prefetch: bool = False,
    ) -> Iterator[tuple[_T, _R]]:
        """Refill a bounded read window while preserving input and error order.

        Operations acquire their own Store request permits. Closing or failing the
        iterator drains submitted operations before their owners can close Stores.
        """

        if max_pending is not None and (type(max_pending) is not int or max_pending <= 0):
            raise ValueError("max_pending must be a positive integer")
        # Publication consumers do CPU work between reads. A second bounded window
        # keeps workers occupied without changing request concurrency or yield order.
        width = min(
            self.profile.max_transfer_workers * (2 if prefetch else 1),
            self.profile.max_pending_transfers,
        )
        if max_pending is not None:
            width = min(width, max_pending)
        source = iter(items)
        pending: deque[tuple[_T, Future[_R]]] = deque()
        try:
            for _ in range(width):
                try:
                    item = next(source)
                except StopIteration:
                    break
                pending.append((item, self.submit_task(operation, item)))
            while pending:
                item, future = pending[0]
                result = future.result()
                pending.popleft()
                yield item, result
                try:
                    item = next(source)
                except StopIteration:
                    continue
                pending.append((item, self.submit_task(operation, item)))
        finally:
            try:
                wait([future for _, future in pending])
            finally:
                close = getattr(source, "close", None)
                if close is not None:
                    close()

    def snapshot(self) -> TransferBudgetSnapshot:
        with self._condition:
            return TransferBudgetSnapshot(
                active_requests=self._active_requests,
                active_upload_requests=self._active_upload_requests,
                pending_transfers=self._pending_transfers,
                peak_active_requests=self._peak_active_requests,
                peak_active_upload_requests=self._peak_active_upload_requests,
                peak_pending_transfers=self._peak_pending_transfers,
                submitted_transfers=self._submitted_transfers,
                completed_transfers=self._completed_transfers,
                failed_transfers=self._failed_transfers,
                request_attempts=self._request_attempts,
                upload_request_attempts=self._upload_request_attempts,
                retry_attempts=self._retry_attempts,
                throttled_responses=self._throttled_responses,
                server_error_responses=self._server_error_responses,
                downloaded_bytes=self._downloaded_bytes,
                uploaded_bytes=self._uploaded_bytes,
                wall_time_seconds=max(0.0, monotonic() - self._started_monotonic),
            )

    def record_retry(self) -> None:
        """Record one provider-level retry that will reacquire a request permit."""

        with self._condition:
            self._retry_attempts += 1

    def record_response_status(self, status: int | None) -> None:
        """Record provider throttling/server errors without storing request payloads."""

        with self._condition:
            if status == 429:
                self._throttled_responses += 1
            elif status is not None and 500 <= status <= 599:
                self._server_error_responses += 1

    def record_downloaded_bytes(self, value: int) -> None:
        self._record_bytes(value, upload=False)

    def record_uploaded_bytes(self, value: int) -> None:
        self._record_bytes(value, upload=True)

    def close(self, *, wait: bool = True) -> None:
        with self._condition:
            self._closed = True
            executor = self._executor
            self._condition.notify_all()
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=False)
        self.file_work.close()

    def _run_submitted(
        self,
        operation: Callable[..., _R],
        args: tuple[object, ...],
        kwargs: dict[str, object],
        upload: bool,
        request_weight: int,
    ) -> _R:
        failed = False
        try:
            with self.request(upload=upload, weight=request_weight):
                return operation(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            with self._condition:
                self._pending_transfers -= 1
                if failed:
                    self._failed_transfers += 1
                else:
                    self._completed_transfers += 1
                self._condition.notify_all()

    def _submit_pending(
        self,
        operation: Callable[..., _R],
        args: tuple[object, ...],
        kwargs: dict[str, object],
        *,
        upload: bool,
        request_weight: int | None,
    ) -> Future[_R]:
        with self._condition:
            if self._closed:
                raise RuntimeError("transfer budget is closed")
            self._condition.wait_for(
                lambda: self._pending_transfers < self.profile.max_pending_transfers or self._closed
            )
            if self._closed:
                raise RuntimeError("transfer budget is closed")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.profile.max_transfer_workers,
                    thread_name_prefix="recipe-transfer",
                )
            self._pending_transfers += 1
            self._submitted_transfers += 1
            self._peak_pending_transfers = max(
                self._peak_pending_transfers, self._pending_transfers
            )
            executor = self._executor
        try:
            if request_weight is None:
                return executor.submit(self._run_task, operation, args, kwargs)
            return executor.submit(
                self._run_submitted,
                operation,
                args,
                kwargs,
                upload,
                request_weight,
            )
        except BaseException:
            with self._condition:
                self._pending_transfers -= 1
                self._failed_transfers += 1
                self._condition.notify_all()
            raise

    def _run_task(
        self,
        operation: Callable[..., _R],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> _R:
        failed = False
        try:
            return operation(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            with self._condition:
                self._pending_transfers -= 1
                if failed:
                    self._failed_transfers += 1
                else:
                    self._completed_transfers += 1
                self._condition.notify_all()

    def _request_capacity_available(self, upload: bool, weight: int) -> bool:
        if self._active_requests + weight > self.profile.max_concurrent_requests:
            return False
        return not upload or (
            self._active_upload_requests + weight <= self.profile.max_concurrent_upload_requests
        )

    def _validate_weight(self, *, upload: bool, weight: int) -> None:
        if not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0:
            raise ValueError("request weight must be a positive integer")
        if weight > self.profile.max_concurrent_requests:
            raise ValueError("request weight exceeds max_concurrent_requests")
        if upload and weight > self.profile.max_concurrent_upload_requests:
            raise ValueError("upload request weight exceeds max_concurrent_upload_requests")

    def _record_bytes(self, value: int, *, upload: bool) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("transfer byte count must be a non-negative integer")
        with self._condition:
            if upload:
                self._uploaded_bytes += value
            else:
                self._downloaded_bytes += value
