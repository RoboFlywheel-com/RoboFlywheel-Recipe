"""Attempt-local object-store state; durable local/NAS files stay Driver-owned."""

from __future__ import annotations

import hashlib
import io
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from recipe.common.core.errors import DataInvariantError
from recipe.executor.ray_data.object_transport import release_object_references
from recipe.govern.pipeline.multipass.models import canonical_json_bytes
from recipe.govern.pipeline.multipass.task_state import decode_state_columns, state_workspace_bytes

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.task_state import TaskStateStore


class _IpcWorkspaceExceeded(Exception):
    """The current codec lease cannot hold IPC's encoded buffers."""


class _BoundedIpcBuffer(io.BytesIO):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    def write(self, payload: Any) -> int:
        if self.tell() + memoryview(payload).nbytes > self._limit:
            raise _IpcWorkspaceExceeded
        return super().write(payload)


def _encode_ipc(batch: Any, schema: Any, limit: int) -> bytes | None:
    import pyarrow as pa

    try:
        with _BoundedIpcBuffer(limit) as sink:
            with pa.ipc.new_stream(
                sink, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
            ) as writer:
                writer.write_batch(batch)
            return sink.getvalue()
    except _IpcWorkspaceExceeded:
        # An explicit representation fallback retains the existing memory floor.
        return None


def _encode_json_batch(batch: Any, capacity: int, task_id: str) -> bytes:
    try:
        rows = []
        required = 0
        for row in batch.to_pylist():
            position = row.pop("episode_position_in_task")
            decode_state_columns(row)
            required += state_workspace_bytes(len(canonical_json_bytes(row)))
            rows.append({"position": position, "state": row})
        if required > capacity:
            raise DataInvariantError(
                f"transported Task state exceeds codec lease task_id={task_id}"
            )
        return canonical_json_bytes({"rows": rows})
    except (KeyError, TypeError, ValueError) as error:
        raise DataInvariantError(
            f"cannot encode transported Task state task_id={task_id}: {error}"
        ) from error


@dataclass(frozen=True, slots=True)
class StateBatchReference:
    reference: Any
    sha256: str
    size_bytes: int
    row_count: int
    codec: str = "json"
    decoded_max_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class TaskStateReference:
    task_id: str
    source_task_id: str
    task_digest: str
    positions: tuple[int, ...]
    batches: tuple[StateBatchReference, ...]

    def iter_states(self) -> Iterator[tuple[int, dict[str, Any]]]:
        import ray

        wanted = set(self.positions)
        seen: set[int] = set()
        for batch in self.batches:
            payload = ray.get(batch.reference)
            if (
                not isinstance(payload, bytes)
                or len(payload) != batch.size_bytes
                or hashlib.sha256(payload).hexdigest() != batch.sha256
            ):
                raise DataInvariantError(
                    f"transported Task state content differs task_id={self.task_id}"
                )
            for position, state in _decode_reference(batch, payload, self.task_id):
                if type(position) is not int or position not in wanted or position in seen:
                    raise DataInvariantError(
                        f"transported Task state coverage differs task_id={self.task_id}"
                    )
                if not isinstance(state, dict):
                    raise DataInvariantError(
                        f"invalid transported Episode state task_id={self.task_id}"
                    )
                if batch.codec == "arrow-ipc-zstd/v1":
                    try:
                        decode_state_columns(state)
                    except (KeyError, TypeError, ValueError) as error:
                        raise DataInvariantError(
                            f"cannot decode transported Episode state "
                            f"task_id={self.task_id}: {error}"
                        ) from error
                seen.add(position)
                yield position, state
            del payload
        if seen != wanted:
            raise DataInvariantError(f"incomplete transported Task state task_id={self.task_id}")


def _decode_reference(
    reference: StateBatchReference, payload: bytes, task_id: str
) -> Iterator[tuple[int, dict[str, Any]]]:
    import pyarrow as pa

    try:
        if reference.codec == "json":
            raw = json.loads(payload)
            rows = raw.get("rows") if isinstance(raw, dict) else None
            if not isinstance(rows, list) or len(rows) != reference.row_count:
                raise DataInvariantError(f"transported Task state rows differ task_id={task_id}")
            for row in rows:
                if not isinstance(row, dict) or set(row) != {"position", "state"}:
                    raise DataInvariantError(f"invalid transported Task state task_id={task_id}")
                yield row["position"], row["state"]
            return
        if reference.codec != "arrow-ipc-zstd/v1":
            raise DataInvariantError(f"unsupported transported Task state codec task_id={task_id}")
        if type(reference.decoded_max_bytes) is not int or reference.decoded_max_bytes <= 0:
            raise DataInvariantError(f"invalid transported Task state size task_id={task_id}")
        with pa.ipc.open_stream(payload) as reader:
            columnar = reader.read_next_batch()
            try:
                reader.read_next_batch()
            except StopIteration:
                pass
            else:
                raise DataInvariantError(f"extra transported Task state batch task_id={task_id}")
            if (
                columnar.num_rows != reference.row_count
                or columnar.nbytes > reference.decoded_max_bytes
            ):
                raise DataInvariantError(
                    f"transported Task state rows or size differ task_id={task_id}"
                )
            for row in columnar.to_pylist():
                position = row.pop("episode_position_in_task")
                yield position, row
    except (OSError, KeyError, ValueError, StopIteration, pa.ArrowException) as error:
        raise DataInvariantError(
            f"cannot decode transported Task state task_id={task_id}: {error}"
        ) from error


class TaskStateTransport:
    """Retain only in-flight Task references; release after durable commit or shutdown."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, TaskStateReference] = {}

    def publish(
        self,
        store: TaskStateStore,
        *,
        task_id: str,
        source_task_id: str,
        task_digest: str,
        positions: tuple[int, ...],
    ) -> TaskStateReference:
        import ray

        identity = task_id, source_task_id, task_digest, positions
        with self._lock:
            existing = self._tasks.get(task_id)
        if existing is not None:
            if (
                existing.task_id,
                existing.source_task_id,
                existing.task_digest,
                existing.positions,
            ) != identity:
                raise DataInvariantError(f"conflicting transported Task state task_id={task_id}")
            return existing
        wanted = set(positions)
        seen: set[int] = set()
        batches: list[StateBatchReference] = []
        try:
            for leased in store.iter_column_batches(source_task_id, task_digest=task_digest):
                import pyarrow as pa

                batch = leased.batch
                positions_in_batch = batch.column("episode_position_in_task").to_pylist()
                selected = [
                    index for index, position in enumerate(positions_in_batch) if position in wanted
                ]
                if not selected:
                    del batch, leased, positions_in_batch, selected
                    continue
                seen.update(positions_in_batch[index] for index in selected)
                chosen = (
                    batch if len(selected) == batch.num_rows else batch.take(pa.array(selected))
                )
                schema = chosen.schema.remove_metadata()
                # Retain input buffers plus IPC sink and its bytes copy. Unlike
                # decoded dictionaries, these buffers do not expand per value.
                workspace = (
                    batch.nbytes
                    + (chosen.nbytes if chosen is not batch else 0)
                    + 2 * (chosen.nbytes + schema.serialize().size)
                )
                codec, decoded_size = "json", None
                payload = None
                if workspace <= leased.workspace_bytes:
                    inputs = batch.nbytes + (chosen.nbytes if chosen is not batch else 0)
                    payload = _encode_ipc(chosen, schema, (leased.workspace_bytes - inputs) // 2)
                    if payload is not None:
                        codec, decoded_size = "arrow-ipc-zstd/v1", leased.workspace_bytes
                if payload is None:
                    # Tiny codec leases retain the existing JSON representation;
                    # IPC's schema/buffers must not increase the Run memory floor.
                    payload = _encode_json_batch(chosen, leased.workspace_bytes, task_id)
                reference = ray.put(payload)
                batches.append(
                    StateBatchReference(
                        reference,
                        hashlib.sha256(payload).hexdigest(),
                        len(payload),
                        len(selected),
                        codec,
                        decoded_size,
                    )
                )
                del payload, chosen, batch, leased, positions_in_batch, selected
            if seen != wanted:
                raise DataInvariantError("Pass 2 original position exceeds first-stage Task state")
            result = TaskStateReference(*identity, tuple(batches))
            with self._lock:
                if task_id in self._tasks:
                    raise DataInvariantError(f"duplicate Task state publisher task_id={task_id}")
                self._tasks[task_id] = result
            return result
        except BaseException:
            release_object_references([batch.reference for batch in batches])
            raise

    def release(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.pop(task_id, None)
        if task is not None:
            release_object_references([batch.reference for batch in task.batches])

    def close(self) -> None:
        for task_id in tuple(self._tasks):
            self.release(task_id)
