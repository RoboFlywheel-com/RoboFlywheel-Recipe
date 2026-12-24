"""Bounded node-owned Ray results; only admitted objects reach the Driver heap."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from functools import wraps
from threading import Event, RLock
from typing import Any

from recipe.executor.ray_data.memory_pressure import MemoryPressureGate

MAX_CHECKPOINT_BYTES = 1024**3
CHUNK_BYTES = 2 * 1024**2


def release_object_references(references: list[Any]) -> None:
    """Release attempt-local objects also pinned by serialized source lookahead."""
    if references:
        from ray._private.internal_api import free

        free(references)


def get_with_cancellation(reference: Any, cancelled: Event) -> Any:
    import ray

    while not cancelled.is_set():
        try:
            return ray.get(reference, timeout=1)
        except ray.exceptions.GetTimeoutError:
            continue
    raise RuntimeError("result transport was cancelled")


def _locked(method: Any) -> Any:
    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return call


class NodeResultOwner:
    """Create and retain Actor-owned objects, independently of producer lifetime."""

    def __init__(self, *, budget_bytes: int, driver_budget_bytes: int = 0) -> None:
        self.checkpoints: dict[str, bytes] = {}
        self.checkpoint_peak_bytes = self.checkpoint_transferred_bytes = 0
        self.checkpoint_encode_seconds = 0.0
        self.budget_bytes = budget_bytes
        self._lock = RLock()
        self.leases: dict[str, int] = {}
        self.references: dict[str, object] = {}
        self.closed = False
        self.peak_bytes = self.peak_entries = 0
        self.reserve_waits = 0
        self.pressure = MemoryPressureGate()
        memory = self.pressure.latest
        margin = getattr(memory, "margin_bytes", memory.limit_bytes // 5)
        heap_capacity = memory.limit_bytes - margin - budget_bytes - driver_budget_bytes
        if heap_capacity <= 0:
            raise ValueError(
                "no node result capacity remains after object store and Driver budgets"
            )
        self.budget_bytes = min(budget_bytes, heap_capacity)
        self.work_budget_bytes = self.budget_bytes
        self.work: dict[str, int] = {}
        self.work_peak_bytes = self.work_waits = 0
        self.bytes_per_row = 128 * 1024

    @_locked
    def reserve_work(self, rows: int) -> tuple[str, int] | None:
        if self.closed:
            raise RuntimeError("result transport is closed")
        amount = 2 * max(8 * 1024**2, rows * self.bytes_per_row)
        if amount > self.work_budget_bytes:
            raise ValueError(
                f"terminal batch exceeds node memory budget rows={rows} "
                f"requested_bytes={amount} budget_bytes={self.work_budget_bytes}; "
                "reduce Task/batch size"
            )
        # Samples cannot bound later output growth; keep its capacity until
        # this batch and its handed-off results have both been released.
        amount = self.work_budget_bytes
        used = sum(self.work.values()) + sum(self.leases.values())
        if used + amount > self.work_budget_bytes or self.pressure.pressured():
            self.work_waits += 1
            return None
        token = uuid.uuid4().hex
        self.work[token] = amount
        self.work_peak_bytes = max(self.work_peak_bytes, used + amount)
        return token, amount

    @_locked
    def observe_work(self, token: str, amount: int, rows: int) -> None:
        if self.closed or token not in self.work:
            raise RuntimeError("result work lease is no longer owned")
        required = max(self.work[token], amount)
        if (
            sum(self.work.values()) + sum(self.leases.values()) - self.work[token] + required
            > self.work_budget_bytes
        ):
            raise ValueError(
                f"terminal result exceeds node work lease requested_bytes={required} "
                f"budget_bytes={self.work_budget_bytes}; reduce Task/batch size"
            )
        self.work[token] = required
        self.work_peak_bytes = max(self.work_peak_bytes, sum(self.work.values()))
        if rows:
            observed = max(16 * 1024, (amount * 5 // 4 + rows - 1) // rows)
            self.bytes_per_row = max(observed, (self.bytes_per_row + observed) // 2)

    @_locked
    def release_work(self, token: str) -> None:
        self.work.pop(token, None)

    @_locked
    def reserve(self, amount: int) -> str | None:
        if self.closed:
            raise RuntimeError("result transport is closed")
        if not 0 < amount <= self.budget_bytes:
            raise ValueError("one result exceeds node memory transport budget")
        used = sum(self.leases.values()) + sum(self.work.values())
        if used + amount > self.budget_bytes:
            self.reserve_waits += 1
            return None
        token = uuid.uuid4().hex
        self.leases[token] = amount
        self.peak_bytes = max(self.peak_bytes, used + amount)
        self.peak_entries = max(self.peak_entries, len(self.leases))
        return token

    @_locked
    def take_result_lease(self, work_token: str, amount: int) -> str:
        if self.closed or work_token not in self.work:
            raise RuntimeError("result work lease is no longer owned")
        if amount > self.work[work_token]:
            self.observe_work(work_token, amount, 0)
        self.work[work_token] -= amount
        token = uuid.uuid4().hex
        self.leases[token] = amount
        self.peak_bytes = max(self.peak_bytes, sum(self.leases.values()))
        self.peak_entries = max(self.peak_entries, len(self.leases))
        return token

    def store(
        self,
        result: object,
        token: str,
        *,
        checkpoint: bytes = b"",
        encoding_seconds: float = 0.0,
    ) -> None:
        import ray

        with self._lock:
            if self.closed:
                raise RuntimeError("result transport is closed")
            if token not in self.leases:
                raise RuntimeError("result memory lease is no longer owned")
            if token in self.references:
                raise ValueError("result token has already been published")
            if not isinstance(checkpoint, bytes) or len(checkpoint) > min(
                MAX_CHECKPOINT_BYTES, self.leases[token] // 2
            ):
                raise ValueError("checkpoint exceeds node memory reservation")
        # put may block on object-store pressure. Control RPCs use another
        # concurrency group and must remain able to release/cancel leases.
        reference = ray.put(result)
        with self._lock:
            if self.closed or token not in self.leases:
                raise RuntimeError("result lease released before publication")
            self.checkpoints[token] = checkpoint
            self.checkpoint_peak_bytes = max(
                self.checkpoint_peak_bytes, sum(map(len, self.checkpoints.values()))
            )
            self.checkpoint_encode_seconds += encoding_seconds
            self.references[token] = reference

    @_locked
    def borrow(self, token: str) -> tuple[object, ...]:
        if self.closed or token not in self.references:
            raise RuntimeError("result memory object is no longer owned")
        return (self.references[token],)

    @_locked
    def read(self, token: str, offset: int, length: int) -> bytes:
        if self.closed or token not in self.checkpoints:
            raise RuntimeError("checkpoint object is no longer owned")
        payload = self.checkpoints[token]
        if not 0 <= offset < len(payload) or not 0 < length <= CHUNK_BYTES:
            raise ValueError("invalid checkpoint block request")
        block = payload[offset : offset + length]
        self.checkpoint_transferred_bytes += len(block)
        return block

    @_locked
    def release(self, token: str) -> None:
        self.checkpoints.pop(token, None)
        self.references.pop(token, None)
        self.leases.pop(token, None)

    @_locked
    def snapshot(self) -> dict[str, int | float]:
        return {
            "work_budget_bytes": self.work_budget_bytes,
            "work_reserved_bytes": sum(self.work.values()),
            "work_peak_bytes": self.work_peak_bytes,
            "work_waits": self.work_waits,
            "estimated_work_bytes_per_row": self.bytes_per_row,
            "budget_bytes": self.budget_bytes,
            "reserved_bytes": sum(self.leases.values()),
            "total_reserved_bytes": sum(self.leases.values()) + sum(self.work.values()),
            "entries": len(self.leases),
            "retained_objects": len(self.references),
            "peak_bytes": self.peak_bytes,
            "peak_entries": self.peak_entries,
            "reserve_waits": self.reserve_waits,
            "checkpoint_reserved_bytes": sum(map(len, self.checkpoints.values())),
            "checkpoint_peak_bytes": self.checkpoint_peak_bytes,
            "checkpoint_transferred_bytes": self.checkpoint_transferred_bytes,
            "checkpoint_encode_seconds": self.checkpoint_encode_seconds,
        }

    @_locked
    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.checkpoints.clear()
        self.references.clear()
        self.leases.clear()
        self.work.clear()


@dataclass(frozen=True)
class NodeResultReference:
    owner: Any
    token: str

    def load(self, cancelled: Event) -> object:
        refs = get_with_cancellation(self.owner.borrow.remote(self.token), cancelled)
        if not isinstance(refs, tuple) or len(refs) != 1:
            raise ValueError("result reference must contain one complete Task")
        return get_with_cancellation(refs[0], cancelled)

    def blocks(
        self, size_bytes: int, cancelled: Event, chunk_bytes: int = CHUNK_BYTES
    ) -> Iterator[bytes]:
        if not 0 < chunk_bytes <= CHUNK_BYTES:
            raise ValueError("checkpoint chunk size exceeds transport bound")
        offset = 0
        while offset < size_bytes:
            block = get_with_cancellation(
                self.owner.read.remote(self.token, offset, chunk_bytes), cancelled
            )
            if not isinstance(block, bytes) or not 0 < len(block) <= size_bytes - offset:
                raise ValueError("checkpoint transport differs from declared length")
            offset += len(block)
            yield block

    def release(self, cancelled: Event) -> None:
        get_with_cancellation(self.owner.release.remote(self.token), cancelled)


class ResultTransport:
    """Driver owns the Actors through durable commit and ingestion, or abort."""

    def __init__(self, *, driver_budget_bytes: int = 0) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        self.owners: dict[str, Any] = {}
        self._closed_snapshots: dict[str, dict[str, int | float]] = {}
        try:
            for node in ray.nodes():
                if not node["Alive"] or node["Resources"].get("CPU", 0) <= 0:
                    continue
                self.owners[node["NodeID"]] = (
                    ray.remote(concurrency_groups={"store": 1})(NodeResultOwner)
                    .options(
                        num_cpus=0,
                        max_concurrency=1,
                        max_restarts=0,
                        scheduling_strategy=NodeAffinitySchedulingStrategy(
                            node["NodeID"], soft=False
                        ),
                    )
                    .remote(
                        budget_bytes=max(1, int(node["Resources"]["object_store_memory"])),
                        driver_budget_bytes=driver_budget_bytes
                        if node["NodeID"] == ray.get_runtime_context().get_node_id()
                        else 0,
                    )
                )
            ray.get([owner.snapshot.remote() for owner in self.owners.values()])
        except BaseException:
            self.close()
            raise

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        import ray

        return {
            **self._closed_snapshots,
            **{node: ray.get(owner.snapshot.remote()) for node, owner in self.owners.items()},
        }

    def close(self) -> None:
        import ray

        for node, owner in self.owners.items():
            try:
                ray.get(owner.close.remote(), timeout=10)
                self._closed_snapshots[node] = ray.get(owner.snapshot.remote(), timeout=10)
            except Exception:
                self._closed_snapshots[node] = {"cleanup_verified": 0}
                logging.getLogger(__name__).warning(
                    "result memory owner cleanup failed", exc_info=True
                )
            finally:
                try:
                    ray.kill(owner, no_restart=True)
                except Exception:
                    logging.getLogger(__name__).warning(
                        "result memory owner termination failed", exc_info=True
                    )
        self.owners.clear()
