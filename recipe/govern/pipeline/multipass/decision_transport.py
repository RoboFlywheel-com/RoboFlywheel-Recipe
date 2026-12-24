"""Attempt-local access to committed decision rows from any Pass 2 Worker."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from threading import Lock
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.executor.ray_data.object_transport import release_object_references
from recipe.govern.pipeline.multipass.decision_parquet import iter_decision_rows
from recipe.govern.pipeline.multipass.models import (
    ControlShard,
    ConvergeOutputs,
    DecisionRecord,
    DecisionsManifest,
    Pass2PlanRecord,
)
from recipe.govern.pipeline.multipass.storage import CommittedControlStore


@dataclass(frozen=True, slots=True)
class DecisionShardReference:
    index: int
    shard: ControlShard
    reference: Any

    def iter_rows(self, indices: Sequence[int]) -> Iterator[DecisionRecord]:
        import ray

        data = memoryview(ray.get(self.reference))
        if data.nbytes != self.shard.byte_count:
            raise DataInvariantError("transported Pass 2 decision shard length differs")
        yield from iter_decision_rows(data, self.shard, indices)


@dataclass(frozen=True, slots=True)
class LocalDecisionShardReference:
    """A directly composed Reader can open its own committed decision store."""

    index: int
    shard: ControlShard
    store: CommittedControlStore

    def iter_rows(self, indices: Sequence[int]) -> Iterator[DecisionRecord]:
        yield from self.store.iter_decision_shard(self.shard, row_indices=indices)


def iter_task_outputs(
    records: tuple[Pass2PlanRecord, ...],
    references: tuple[DecisionShardReference | LocalDecisionShardReference, ...],
) -> Iterator[ConvergeOutputs]:
    """Resolve selected rows and check their identity for both local and Ray readers."""
    shards = {item.index: item for item in references}
    for index, group in groupby(
        records, key=lambda row: None if row.decision_ref is None else row.decision_ref[0]
    ):
        if index is None:
            yield from (row.outputs for row in group)
            continue
        ref = shards.get(index)
        if ref is None:
            raise DataInvariantError(
                "Pass 2 decision shard reference is missing. For direct reading, "
                "bind the decisions store with Pass2RefSource.from_committed_plan()."
            )
        batch = tuple(group)
        indices = [row.decision_ref[1] for row in batch if row.decision_ref is not None]
        for row, decision in zip(batch, ref.iter_rows(indices), strict=True):
            if decision.key != (row.dataset_id, row.source_order, row.episode_uid) or (
                row.decision != decision.decision or row.reason_code != decision.reason_code
            ):
                raise DataInvariantError("referenced decision differs from the frozen Pass 2 row")
            yield decision.outputs


class TaskDecisionTransport:
    """Share a verified shard until its input cursor and its last in-flight Task release it."""

    def __init__(self, store: CommittedControlStore, manifest: DecisionsManifest) -> None:
        self.store = store
        self.manifest = manifest
        self._shards: dict[int, DecisionShardReference] = {}
        self._users: Counter[int] = Counter()
        self._tasks: dict[str, tuple[int, ...]] = {}
        self._cursor: int | None = None
        self._closed = False
        self._lock = Lock()

    def publish(
        self, task_id: str, records: tuple[Pass2PlanRecord, ...]
    ) -> tuple[DecisionShardReference, ...]:
        indices = tuple(dict.fromkeys(row.decision_ref[0] for row in records if row.decision_ref))
        with self._lock:
            self._require_open()
            previous = self._tasks.get(task_id)
            if previous is not None and previous != indices:
                raise DataInvariantError("Pass 2 Task decision shards changed during retry")
            if previous is None:
                self._tasks[task_id] = indices
                self._users.update(indices)
        try:
            for index in indices:
                if index >= len(self.manifest.shards):
                    raise DataInvariantError("Pass 2 decision shard index exceeds its manifest")
                with self._lock:
                    if index in self._shards:
                        continue
                # The Dataset's single preparation cursor owns publication. Never hold the
                # ownership lock during IO or ray.put: durable ACKs must remain able to free
                # earlier objects while the object store is under pressure.
                ref = self._publish_shard(index)
                with self._lock:
                    if self._closed:
                        release_object_references([ref.reference])
                        raise DataInvariantError("Pass 2 decision transport is closed")
                    if self._shards.setdefault(index, ref) is not ref:
                        release_object_references([ref.reference])
            with self._lock:
                self._require_open()
                if indices:
                    old_cursor, self._cursor = self._cursor, indices[-1]
                    if old_cursor is not None:
                        self._release_unused(old_cursor)
                return tuple(self._shards[index] for index in indices)
        except BaseException:
            if previous is None:
                self.release(task_id)
            raise

    def _require_open(self) -> None:
        if self._closed:
            raise DataInvariantError("Pass 2 decision transport is closed")

    def _publish_shard(self, index: int) -> DecisionShardReference:
        import numpy as np
        import ray

        shard = self.manifest.shards[index]
        path = self.store.shard_path(shard)
        # Map the immutable checkpoint into the Driver, then publish an array that Ray
        # exposes as shared memory on each consuming node, even across Python processes.
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != shard.byte_count:
                raise DataInvariantError(f"committed decision shard differs: {path}")
            data = np.memmap(stream, dtype=np.uint8, mode="r")
            if hashlib.sha256(data).hexdigest() != shard.sha256:
                raise DataInvariantError(f"committed decision shard differs: {path}")
            return DecisionShardReference(index, shard, ray.put(np.asarray(data)))

    def finish_input(self) -> None:
        with self._lock:
            previous, self._cursor = self._cursor, None
            if previous is not None:
                self._release_unused(previous)

    def release(self, task_id: str) -> None:
        with self._lock:
            for index in self._tasks.pop(task_id, ()):
                self._users[index] -= 1
                self._release_unused(index)

    def _release_unused(self, index: int) -> None:
        if index != self._cursor and not self._users[index] and index in self._shards:
            release_object_references([self._shards.pop(index).reference])
            del self._users[index]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            release_object_references([item.reference for item in self._shards.values()])
            self._shards.clear()
            self._users.clear()
            self._tasks.clear()
