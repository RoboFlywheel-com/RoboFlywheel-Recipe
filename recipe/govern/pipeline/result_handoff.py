"""One shared Driver budget with advance reservations for pipeline progress."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.govern.pipeline.result_processing import DatasetCompletion


@dataclass(frozen=True)
class ResultReference:
    task_id: str
    dataset_id: str
    descriptor: Any | None
    live: Any | None = None
    workspace_bytes: int = 0
    local_inputs: Mapping[str, object] | None = None


class ReplayAdmissionError(DataInvariantError):
    """The reference's minimum replay window cannot fit, even after draining."""


class ResultHandoff:
    """No wide objects in this mailbox, including replay and the collector handoff."""

    def __init__(
        self,
        *,
        budget_bytes: int,
        run_id: str,
        estimate_workspace: Callable[[int, int], int] | None = None,
        pressured: Callable[[], bool] | None = None,
    ) -> None:
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("result processing budget must be a positive integer")
        self.budget_bytes = budget_bytes
        self.run_id = run_id
        self._estimate_workspace = estimate_workspace or (lambda rows, size: 64 * 1024 + 4 * size)
        self._workspaces: dict[str, int] = {}
        self._completion_sizes: dict[str, int] = {}
        self._completion_hint = 0
        self._closed = False
        self._descriptor_waiting = False
        self._control_waiters: set[str] = set()
        self._peak_total = 0
        self._capacity_revision = 0
        self._metadata_sizes: dict[int, int] = {}
        self._source_sizes: dict[str, int] = {}
        self._source_bytes = 0
        self._preparation_sizes: dict[str, int] = {}
        self._preparation_loans: dict[str, int] = {}
        self._pending_source: tuple[str, int] | None = None
        self._next_source_bytes = 4096
        self._source_batches: tuple[tuple[str, int], ...] = ()
        self._source_window_tasks = 1
        self._completion_bytes = 0
        self._completion_futures: set[Future[None]] = set()
        self._metadata_bytes = 0
        self._pressured = pressured or (lambda: False)
        self._condition = threading.Condition()
        self._queue: deque[object] = deque()
        self._datasets: Counter[str] = Counter()
        self._error: BaseException | None = None
        self._live_pending = 0
        self._inflight = 0
        self._inflight_rows = 0
        self._used = self._peak = self._received = self._restored = 0
        self._dispatch_waits = self._lease_waits = 0
        self._dispatch_wait_seconds = self._lease_wait_seconds = 0.0
        self._dispatch_since: float | None = None
        self._lease_since: float | None = None
        self._peak_entries = 0

    def _metadata_size(self, item: object) -> int:
        descriptor = getattr(item, "descriptor", None)
        raw = (
            descriptor.to_dict()
            if descriptor is not None
            else {
                "task_id": getattr(item, "task_id", ""),
                "dataset_id": getattr(item, "dataset_id", ""),
                "episode_uids": getattr(item, "episode_uids", ()),
                "message": getattr(item, "message", ""),
            }
        )
        proof = getattr(item, "local_inputs", None)
        if proof is not None:
            raw = {**raw, "local_inputs": dict(proof)}
        size = 4096 + 8 * len(json.dumps(raw).encode("utf-8"))
        if size > self.budget_bytes:
            raise DataInvariantError("result descriptor exceeds shared Driver budget")
        return size

    def poll(self) -> None:
        with self._condition:
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("result handoff is closed")

    def fail(self, error: BaseException) -> None:
        with self._condition:
            self._error = error
            self._source_bytes -= sum(self._preparation_sizes.values()) - sum(
                self._preparation_loans.values()
            )
            self._preparation_sizes.clear()
            self._preparation_loans.clear()
            for future in tuple(self._completion_futures):
                if not future.done():
                    future.set_exception(error)
            self._condition.notify_all()

    def prepare(self, item: object) -> None:
        self.poll()
        self._metadata_size(item)

    def try_receive(self, item: object) -> bool:
        from recipe.govern.pipeline.result_transport import StagedTaskResult

        with self._condition:
            self.poll()
            size = self._metadata_size(item)
            task_id = getattr(item, "task_id", "")
            converted = min(size, self._source_sizes.get(task_id, 0))
            if self._total() + size - converted > self.budget_bytes:
                self._descriptor_waiting = True
                if not self._used and not self._metadata_sizes:
                    raise DataInvariantError("descriptor cannot fit shared Driver progress window")
                return False
            self._descriptor_waiting = False
            if converted:
                self._source_bytes -= converted
            if isinstance(item, StagedTaskResult):
                dataset_id = item.dataset_id
                entry: object = ResultReference(item.task_id, dataset_id, item.descriptor, item)
                self._datasets[dataset_id] += 1
            else:
                entry = item
                self._datasets[""] += 1
            self._queue.append(entry)
            self._metadata_sizes[id(entry)] = size
            self._metadata_bytes += size
            self._record_peak()
            if isinstance(item, StagedTaskResult) or getattr(item, "live", None) is not None:
                self._live_pending += 1
            self._received += 1
            self._peak_entries = max(self._peak_entries, len(self._queue))
            self._condition.notify_all()
            return True

    def try_restore(self, reference: ResultReference) -> bool:
        with self._condition:
            self.poll()
            try:
                size = self._metadata_size(reference)
            except DataInvariantError as error:
                raise ReplayAdmissionError(str(error)) from error
            workspace = reference.workspace_bytes
            notice = self._completion_sizes.get(reference.dataset_id, 0)
            if workspace + size + notice > self.budget_bytes:
                raise ReplayAdmissionError(
                    "replay minimum window exceeds shared Driver budget "
                    f"task_id={reference.task_id} "
                    f"requested_bytes={workspace + size + notice} "
                    f"budget_bytes={self.budget_bytes}"
                )
            if (
                self._total() + size + self._advance(workspace=workspace) - self._advance()
                > self.budget_bytes
            ):
                self._control_waiters.add("replay_descriptor")
                self._condition.notify_all()
                return False
            self._control_waiters.discard("replay_descriptor")
            self.poll()
            self._workspaces[reference.task_id] = workspace
            self._queue.append(reference)
            self._metadata_sizes[id(reference)] = size
            self._metadata_bytes += size
            self._datasets[reference.dataset_id] += 1
            self._record_peak()
            self._restored += 1
            self._peak_entries = max(self._peak_entries, len(self._queue))
            self._condition.notify_all()

            return True

    def restore(self, reference: ResultReference) -> None:
        with self._condition:
            while not self.try_restore(reference):
                self.poll()
                self._condition.wait(0.05)

    @staticmethod
    def _completion_size(dataset_id: str) -> int:
        return 4096 + len(dataset_id.encode("utf-8")) * 8

    def configure_source_datasets(self, dataset_ids: Iterable[str]) -> None:
        """Freeze the largest notice before sources can retain a partial batch."""
        hint = max((self._completion_size(key) for key in dataset_ids), default=0)
        with self._condition:
            self.poll()
            self._completion_hint = hint

    def dataset_admitted(self, dataset_id: str, *, prepare_extra: bool = False) -> bool:
        """Reserve the notice and bound speculative pulls by the observed source size."""
        size = self._completion_size(dataset_id)
        with self._condition:
            self.poll()
            admitted = dataset_id in self._completion_sizes
            if admitted and not prepare_extra:
                self._control_waiters.discard("dataset_completion")
                self._control_waiters.discard("source_preparation")
                return True
            if size > self.budget_bytes:
                raise DataInvariantError("Dataset completion exceeds shared Driver budget")
            hint = max(self._completion_hint, size)
            notices = self._completion_bytes + (0 if admitted else size)
            projected = (
                self._source_bytes
                + self._metadata_bytes
                + notices
                + self._used
                + self._advance(
                    completion_bytes=notices, completion_hint=hint, preparing=prepare_extra
                )
            )
            if projected > self.budget_bytes:
                self._control_waiters.add("dataset_completion")
                self._condition.notify_all()
                return False
            extra = self._next_source_bytes if prepare_extra else 0
            if projected + extra > self.budget_bytes:
                self._control_waiters.add("source_preparation")
                return False
            self._control_waiters.discard("source_preparation")
            self._control_waiters.discard("dataset_completion")
            if not admitted:
                self._completion_hint = hint
                self._completion_sizes[dataset_id] = size
                self._completion_bytes += size
            if extra:
                if dataset_id in self._preparation_sizes:
                    raise DataInvariantError(
                        "Dataset already owns a source preparation reservation"
                    )
                self._preparation_sizes[dataset_id] = extra
                self._source_bytes += extra
            self._record_peak()
            return True

    def release_preparation(self, dataset_id: str) -> bool:
        with self._condition:
            size = self._preparation_sizes.pop(dataset_id, 0)
            if size:
                self._source_bytes -= size
                self._capacity_revision += 1
                self._condition.notify_all()
            return bool(size)

    def preparation_lent(self, dataset_id: str) -> bool:
        with self._condition:
            return dataset_id in self._preparation_loans

    def try_preparation_codec(
        self,
        minimum: int,
        preferred: int,
        dataset_id: str,
        waiting: set[str],
        *,
        idle_notices: Iterable[str] = (),
    ) -> tuple[int | None, dict[str, int]]:
        """Convert idle preparation credit to one finite source operation."""
        with self._condition:
            credits: dict[str, int] = {}
            if not self._preparation_loans:
                remaining = minimum
                for owner in waiting:
                    contribution = min(self._preparation_sizes.get(owner, 0), remaining)
                    if contribution:
                        credits[owner] = contribution
                        remaining -= contribution
                    if not remaining:
                        break
            # Return idle notices only if doing so admits this operation. An
            # unsuccessful cooperative probe must not wake another identical probe.
            notices = {
                owner: self._completion_sizes[owner]
                for owner in idle_notices
                if owner in self._completion_sizes
            }
            if not credits and not notices:
                return None, {}
            borrowed = sum(credits.values())
            self._source_bytes -= borrowed
            for owner in notices:
                del self._completion_sizes[owner]
            self._completion_bytes -= sum(notices.values())
            amount = None
            try:
                amount = self.try_acquire_up_to(minimum, preferred, dataset_id=dataset_id)
            finally:
                if amount is None:
                    self._source_bytes += borrowed
                    self._completion_sizes.update(notices)
                    self._completion_bytes += sum(notices.values())
            if amount is None:
                return None, {}
            if credits:
                self._preparation_loans = credits
            return amount, credits

    def release_codec(self, amount: int, credits: dict[str, int]) -> None:
        with self._condition:
            if self._closed:
                return
            self.release(amount)
            if credits:
                self._source_bytes += sum(self._preparation_loans.values())
                self._preparation_loans.clear()

    def complete_dataset(self, dataset_id: str) -> Future[None]:
        with self._condition:
            self.poll()
            if dataset_id not in self._completion_sizes:
                raise DataInvariantError("Dataset completion was not reserved at admission")
            future: Future[None] = Future()
            self._completion_futures.add(future)
            self._queue.append(DatasetCompletion(dataset_id, future))

            def released(_future: Future[None]) -> None:
                with self._condition:
                    self._completion_bytes -= self._completion_sizes.pop(dataset_id, 0)
                    self._completion_futures.discard(future)
                    self._capacity_revision += 1
                    self._condition.notify_all()

            future.add_done_callback(released)
            self._condition.notify_all()
            return future

    def suspend_dataset_admission(self, dataset_id: str) -> bool:
        """The source owner may return notice credit only for a wholly idle open cursor."""
        with self._condition:
            self.poll()
            if self._datasets[dataset_id] or any(
                isinstance(item, DatasetCompletion) and item.dataset_id == dataset_id
                for item in self._queue
            ):
                raise DataInvariantError(
                    "cannot suspend a Dataset with pending result or completion"
                )
            size = self._completion_sizes.pop(dataset_id, 0)
            self._completion_bytes -= size
            if size:
                self._capacity_revision += 1
                self._condition.notify_all()
            return bool(size)

    def notify_progress(self) -> None:
        """Wake the owner when an already admitted asynchronous job completes."""
        with self._condition:
            self._condition.notify_all()

    def take(
        self,
        *,
        allow_results: bool = True,
        completed_work: Callable[[], bool] | None = None,
    ) -> object | None:
        with self._condition:
            self.poll()
            for item in self._queue:
                if isinstance(item, DatasetCompletion):
                    self._queue.remove(item)
                    return item
            if self._queue and allow_results:
                item = self._queue.popleft()
                self._condition.notify_all()
                return item
            # Check under the same condition used by completion callbacks so a
            # Future finishing between this check and wait cannot lose its wakeup.
            if completed_work is None or not completed_work():
                self._condition.wait(0.01)
            return None

    def completed(self, item: ResultReference, rows: int) -> None:
        with self._condition:
            if id(item) not in self._metadata_sizes and item.task_id not in self._source_sizes:
                return
            metadata = self._metadata_sizes.pop(id(item), 0)
            self._metadata_bytes -= metadata
            self._source_bytes -= max(0, self._source_sizes.pop(item.task_id, 0) - metadata)
            self._workspaces.pop(item.task_id, None)
            self._capacity_revision += 1
            self._datasets[item.dataset_id] -= 1
            if item.live is not None:
                if metadata:
                    self._live_pending -= 1
                self._inflight -= 1
                self._inflight_rows -= rows
            self._condition.notify_all()

    def has_pending(self, dataset_id: str) -> bool:
        with self._condition:
            return bool(self._datasets[dataset_id] or self._datasets[""])

    def try_acquire(self, amount: int, *, task_id: str | None = None) -> bool:
        if not 0 < amount <= self.budget_bytes:
            raise DataInvariantError(
                f"result completion lease exceeds budget run_id={self.run_id} "
                f"estimated_bytes={amount} budget_bytes={self.budget_bytes}"
            )
        with self._condition:
            self.poll()
            fits = self._total(processing=self._used + amount) <= self.budget_bytes
            if not fits:
                if self._lease_since is None:
                    self._lease_since = time.monotonic()
                    self._lease_waits += 1
                return False
            self._used += amount
            if task_id is not None:
                self._workspaces[task_id] = amount
            self._peak = max(self._peak, self._used)
            self._record_peak()
            if self._lease_since is not None:
                self._lease_wait_seconds += time.monotonic() - self._lease_since
                self._lease_since = None
            return True

    def release(self, amount: int) -> None:
        with self._condition:
            if not 0 <= amount <= self._used:
                raise ValueError("invalid result completion lease release")
            self._used -= amount
            if amount:
                self._capacity_revision += 1
            self._condition.notify_all()

    def try_acquire_up_to(
        self, minimum: int, preferred: int, *, dataset_id: str | None = None
    ) -> int | None:
        """Admit a finite codec operation using available shared processing credit."""
        if not 0 < minimum <= preferred <= self.budget_bytes:
            raise DataInvariantError(
                f"state codec exceeds Driver budget run_id={self.run_id} "
                f"minimum_bytes={minimum} budget_bytes={self.budget_bytes}"
            )
        with self._condition:
            self.poll()
            own_notice = self._completion_sizes.get(dataset_id or "", 0)
            if minimum + own_notice > self.budget_bytes:
                raise DataInvariantError(
                    f"state codec and Dataset completion exceed Driver budget run_id={self.run_id} "
                    f"dataset_id={dataset_id} minimum_bytes={minimum} "
                    f"completion_bytes={own_notice} budget_bytes={self.budget_bytes}"
                )
            completion_guard = max(0, max(self._workspaces.values(), default=0) - self._used)
            available = self.budget_bytes - self._total() + completion_guard
            amount = min(preferred, available)
            if amount < minimum or not self.try_acquire(amount):
                return None
            return amount

    def discard_source(self, task_id: str, rows: int) -> None:
        """Release an unreceived Task after its execution generation was fenced."""
        with self._condition:
            size = self._source_sizes.pop(task_id, 0)
            if size:
                self._source_bytes -= size
                self._inflight -= 1
                self._inflight_rows -= rows
            if self._pending_source is not None and self._pending_source[0] == task_id:
                self._source_bytes -= self._pending_source[1]
                self._pending_source = None
            self._workspaces.pop(task_id, None)
            self._capacity_revision += 1
            self._condition.notify_all()

    def can_admit(self) -> bool:
        with self._condition:
            self.poll()
            pending_size = 0 if self._pending_source is None else self._pending_source[1]
            # Before a batch is complete, advance credit already covers its inputs.
            admitted = (
                self._source_projection(self._next_source_bytes, pending_size) <= self.budget_bytes
                and not self._pressured()
            )
            if admitted:
                self._control_waiters.discard("source")
            else:
                self._control_waiters.add("source")
            if not admitted and self._dispatch_since is None:
                self._dispatch_since = time.monotonic()
                self._dispatch_waits += 1
            elif admitted and self._dispatch_since is not None:
                self._dispatch_wait_seconds += time.monotonic() - self._dispatch_since
                self._dispatch_since = None
            return admitted

    def can_acknowledge(self) -> bool:
        self.poll()
        return True

    def task_admitted(self, episode_count: int, dataset_id: str = "") -> None:
        with self._condition:
            self.poll()
            self._inflight += 1
            self._inflight_rows += episode_count

    def retire_source_batches(self, namespace: str) -> None:
        """Retire only a sealed source's published future-fill reservation."""
        if not isinstance(namespace, str) or not namespace or not namespace.endswith(":"):
            raise ValueError("source batch namespace must end with ':'")
        with self._condition:
            remaining = tuple(
                (name, size)
                for name, size in self._source_batches
                if not name.startswith(namespace)
            )
            if remaining == self._source_batches:
                return
            window = 1 + sum(size - 1 for _, size in remaining)
            if window > self._source_window_tasks:
                raise DataInvariantError(
                    "retiring source batches cannot expand the progress window"
                )
            self._source_batches = remaining
            self._source_window_tasks = window
            self._record_peak()
            self._condition.notify_all()

    def validate_source_batch_capacity(
        self, batches: tuple[tuple[str, int], ...], *, task_ids: Iterable[str] = ()
    ) -> None:
        """Reject an intrinsically impossible window, ignoring temporary occupancy."""
        if any(type(size) is not int or size <= 0 for _, size in batches):
            raise ValueError("source batch sizes must be positive integers")
        with self._condition:
            self.poll()
            previous = self._source_batches, self._source_window_tasks
            self._source_batches = batches
            self._source_window_tasks = 1 + sum(size - 1 for _, size in batches)
            try:
                self._validate_source_capacity(self._next_source_bytes)
                for task_id in task_ids:
                    self._validate_source_capacity(
                        self._source_sizes[task_id], task_id, self._workspaces[task_id]
                    )
            finally:
                self._source_batches, self._source_window_tasks = previous

    def can_configure_source_batches(self, batches: tuple[tuple[str, int], ...]) -> bool:
        """Probe one combined physical window without reserving a second budget."""
        if any(type(size) is not int or size <= 0 for _, size in batches):
            raise ValueError("source batch sizes must be positive integers")
        with self._condition:
            previous = self._source_batches, self._source_window_tasks
            self._source_batches = batches
            self._source_window_tasks = 1 + sum(size - 1 for _, size in batches)
            try:
                self._validate_source_capacity(self._next_source_bytes)
                for task_id, size in self._source_sizes.items():
                    self._validate_source_capacity(size, task_id, self._workspaces[task_id])
                return self._total() <= self.budget_bytes
            except DataInvariantError:
                return False
            finally:
                self._source_batches, self._source_window_tasks = previous

    def configure_source_batches(self, batches: tuple[tuple[str, int], ...]) -> None:
        if any(type(size) is not int or size <= 0 for _, size in batches):
            raise ValueError("source batch sizes must be positive integers")
        with self._condition:
            while True:
                self.poll()
                previous = self._source_batches, self._source_window_tasks
                self._source_batches = batches
                # Every idle physical group can retain batch_size - 1 inputs.
                self._source_window_tasks = 1 + sum(size - 1 for _, size in batches)
                try:
                    self._validate_source_capacity(self._next_source_bytes)
                    for task_id, size in self._source_sizes.items():
                        self._validate_source_capacity(size, task_id, self._workspaces[task_id])
                    fits = self._total() <= self.budget_bytes
                except BaseException:
                    self._source_batches, self._source_window_tasks = previous
                    raise
                if fits:
                    self._control_waiters.discard("source_batches")
                    self._record_peak()
                    return
                # Do not publish an enlarged guard while older work owns credit.
                self._source_batches, self._source_window_tasks = previous
                self._control_waiters.add("source_batches")
                self._condition.wait(0.05)

    def _advance(
        self,
        *,
        processing: int | None = None,
        sources: int | None = None,
        source_size: int | None = None,
        source_credit: int | None = None,
        workspace: int = 0,
        pending: int | None = None,
        completion_bytes: int | None = None,
        completion_hint: int | None = None,
        preparing: bool = False,
    ) -> int:
        count = len(self._source_sizes) if sources is None else sources
        size = self._next_source_bytes if source_size is None else source_size
        pending_size = (
            (0 if self._pending_source is None else self._pending_source[1])
            if pending is None
            else pending
        )
        credit = sum(self._source_sizes.values()) if source_credit is None else source_credit
        inputs = (
            max(0, self._source_window_tasks * size - credit - pending_size)
            if count or pending_size
            else 0
        )
        notices = self._completion_bytes if completion_bytes is None else completion_bytes
        hint = self._completion_hint if completion_hint is None else completion_hint
        notice_guard = (
            max(0, self._source_window_tasks * hint - notices) if count or pending_size else 0
        )
        if preparing or self._preparation_sizes:
            # A parked cursor may lend its idle notice to a codec. Preserve one
            # notice so a ready head can atomically reacquire it on its next pull.
            notice_guard = max(notice_guard, hint - notices)
        completion = max(workspace, max(self._workspaces.values(), default=0))
        return (
            inputs
            + notice_guard
            + max(0, completion - (self._used if processing is None else processing))
        )

    def _total(self, *, processing: int | None = None) -> int:
        return (
            self._source_bytes
            + self._metadata_bytes
            + self._completion_bytes
            + (self._used if processing is None else processing)
            + self._advance(processing=processing)
        )

    @property
    def capacity_revision(self) -> int:
        """Identify actual credit changes without retrying on elapsed wait timers."""
        with self._condition:
            return self._capacity_revision

    def _record_peak(self) -> None:
        self._capacity_revision += 1
        self._peak_total = max(self._peak_total, self._total())

    def _source_projection(self, size: int, pending: int, workspace: int = 0) -> int:
        return (
            self._source_bytes
            + self._metadata_bytes
            + self._completion_bytes
            + self._used
            + size
            - pending
            + self._advance(
                sources=len(self._source_sizes) + 1,
                source_size=max(size, self._next_source_bytes),
                source_credit=sum(self._source_sizes.values()) + size,
                workspace=workspace,
                pending=0,
            )
        )

    def _validate_source_capacity(self, size: int, task_id: str = "", workspace: int = 0) -> None:
        required = (
            size * self._source_window_tasks
            + workspace
            + self._source_window_tasks * self._completion_hint
        )
        if required > self.budget_bytes:
            raise DataInvariantError(
                f"source control budget cannot fill execution batches and consumption window "
                f"run_id={self.run_id} task_id={task_id} "
                f"source_window_tasks={self._source_window_tasks} "
                f"per_task_control_bytes={size} required_bytes={required} "
                f"budget_bytes={self.budget_bytes} stage_batches={self._source_batches!r}"
            )

    def task_payload_admitted(
        self, task_id: str, rows: int, dataset_id: str, payload_bytes: int
    ) -> bool:
        size = 64 * 1024 + 9 * payload_bytes
        workspace = self._estimate_workspace(rows, payload_bytes)
        with self._condition:
            self.poll()
            size_hint = max(size, self._next_source_bytes)
            self._validate_source_capacity(size_hint, task_id, workspace)
            pending_size = 0 if self._pending_source is None else self._pending_source[1]
            if self._pending_source is not None and self._pending_source[0] != task_id:
                raise DataInvariantError("source advanced before its pending Task was admitted")
            if self._source_projection(size, pending_size, workspace) > self.budget_bytes:
                self._control_waiters.add("source_payload")
                if self._pending_source is None:
                    pending_size = 4096 + 8 * payload_bytes
                    required = (
                        self._source_bytes
                        + self._metadata_bytes
                        + self._completion_bytes
                        + self._used
                        + pending_size
                        + self._advance(pending=pending_size)
                    )
                    if required > self.budget_bytes:
                        # The admission owner retains this one payload in its
                        # existing local scratch, not an uncharged RAM buffer.
                        self._condition.notify_all()
                        return False
                    self._source_bytes += pending_size
                    self._pending_source = task_id, pending_size
                    self._record_peak()
                return False
            self._control_waiters.discard("source_payload")
            self._source_bytes -= pending_size
            self._pending_source = None
            self._next_source_bytes = size_hint
            self._source_sizes[task_id] = size
            self._workspaces[task_id] = workspace
            self._source_bytes += size
            self.task_admitted(rows, dataset_id)
            self._record_peak()
            return True

    @property
    def control_waiting(self) -> bool:
        with self._condition:
            return bool(self._control_waiters) or self._descriptor_waiting

    def has_unreceived_sources(self) -> bool:
        with self._condition:
            return self._inflight > self._live_pending

    def close(self) -> None:
        """Retire the attempt only after all producers and admitted jobs are joined."""
        with self._condition:
            self._closed = True
            self._queue.clear()
            self._metadata_sizes.clear()
            self._source_sizes.clear()
            self._preparation_sizes.clear()
            self._preparation_loans.clear()
            self._workspaces.clear()
            self._completion_sizes.clear()
            self._completion_futures.clear()
            self._datasets.clear()
            self._pending_source = None
            self._source_bytes = self._metadata_bytes = self._completion_bytes = self._used = 0
            self._inflight = self._inflight_rows = self._live_pending = 0
            self._descriptor_waiting = False
            self._control_waiters.clear()
            self._condition.notify_all()

    def wait_for_progress(self, timeout: float = 0.01) -> None:
        with self._condition:
            self.poll()
            self._condition.wait(timeout)

    @property
    def empty(self) -> bool:
        with self._condition:
            return not self._queue

    def snapshot(self) -> dict[str, object]:
        with self._condition:
            loaned = sum(self._preparation_loans.values())
            preparing = sum(self._preparation_sizes.values()) - loaned
            return {
                "budget_bytes": self.budget_bytes,
                "reserved_bytes": self._used,
                "metadata_queued_bytes": self._metadata_bytes,
                "peak_reserved_bytes": self._peak,
                "total_reserved_bytes": self._total(),
                "advance_reserved_bytes": self._advance(),
                "available_bytes": self.budget_bytes - self._total(),
                "peak_total_reserved_bytes": self._peak_total,
                "source_window_tasks": self._source_window_tasks,
                "progress_workspace_bytes": max(self._workspaces.values(), default=0),
                "per_task_control_hint_bytes": self._next_source_bytes,
                "descriptor_capacity_waiting": self._descriptor_waiting,
                "control_capacity_waiting": sorted(self._control_waiters),
                "source_control_bytes": self._source_bytes - preparing,
                "source_preparation_bytes": preparing,
                "source_preparation_codec_bytes": loaned,
                "pending_source_control_bytes": 0
                if self._pending_source is None
                else self._pending_source[1],
                "completion_control_bytes": self._completion_bytes,
                "completion_notice_hint_bytes": self._completion_hint,
                "peak_result_entries": self._peak_entries,
                "inflight_tasks": self._inflight,
                "live_pending_results": self._live_pending,
                "inflight_rows": self._inflight_rows,
                "received_tasks": self._received,
                "restored_tasks": self._restored,
                "dispatch_capacity_waits": self._dispatch_waits,
                "dispatch_capacity_wait_seconds": self._dispatch_wait_seconds,
                "processing_capacity_waits": self._lease_waits,
                "processing_capacity_wait_seconds": self._lease_wait_seconds,
            }
