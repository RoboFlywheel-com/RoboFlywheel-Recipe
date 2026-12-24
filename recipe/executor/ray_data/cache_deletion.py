"""Best-effort Task deletion: nonblocking handoff, fixed quotas, bounded reports."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any, TextIO

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from recipe.common.storage import StorageScope
from recipe.common.storage.cache.deletion import (
    delete_complete_file,
    delete_private_file,
    finish_closed_work,
    validate_mirror_root,
)
from recipe.common.storage.cache.task_deletion import (
    MAX_DESCRIPTOR_BYTES,
    CacheDeletionTask,
    ClosedWorkDeletionTask,
    DeletionTask,
    prepare_paths,
)

_LOGGER = logging.getLogger(__name__)
_TASK_CAPACITY = 4096
_ACTOR_MEMORY_BYTES = 64 * 1024 * 1024
_DISPATCH_CAPACITY = 256
_HANDOFF_EPISODES = 65536
_RPC_TIMEOUT_SECONDS = 1.0
_STOP_WINDOW_SECONDS = 2.0
_ACTOR_READY_TIMEOUT_SECONDS = 30.0
_PAGE_SIZE = 128
_PAGE_BYTES = 1024 * 1024
_REPORT_POLL_SECONDS = 0.01


class _DeletionActorImpl:
    """RPC methods only touch memory; I/O threads own actual file deletion."""

    def __init__(
        self,
        node_id: str,
        concurrency: int,
        allowed_roots: dict[str, str],
        work_root: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.node_id = node_id
        self._allowed_roots = dict(allowed_roots)
        self.work_root, self.run_id = work_root, run_id
        self.concurrency = concurrency
        self._condition = threading.Condition()
        self._stopping = threading.Event()
        self._queue: deque[tuple[str, str]] = deque()
        self._tasks: dict[tuple[str, str], dict[str, Any]] = {}
        self._memory_bytes = 0
        self._candidate_count = 0
        self._active = 0
        self._active_tasks = 0
        self._preparing = 0
        self._completed_keys: deque[tuple[str, str]] = deque(maxlen=_TASK_CAPACITY)
        self._completed = 0
        self._deleted_files = 0
        self._deleted_bytes = 0
        self._snapshot: tuple[dict[str, Any], ...] | None = None
        self._work_inventory_started = False
        self._work_inventory_invalidated = False
        self._work_inventory_complete = work_root is None
        self._work_inventory_error: str | None = (
            "no deletion worker available for Work root verification"
            if work_root is not None and concurrency == 0
            else None
        )
        self._remaining_work_directories = 0
        self._work_directory_preview: list[dict[str, str]] = []
        self._threads = tuple(
            threading.Thread(target=self._consume, name="recipe-cache-delete", daemon=True)
            for _ in range(concurrency)
        )
        for thread in self._threads:
            thread.start()

    def ready(self) -> str:
        actual = str(ray.get_runtime_context().get_node_id())
        if actual != self.node_id:
            raise RuntimeError(f"cache deletion Actor moved from {self.node_id} to {actual}")
        return actual

    def work_binding(self) -> tuple[str | None, str | None, int]:
        return self.work_root, self.run_id, self.concurrency

    def load(self) -> dict[str, Any]:
        with self._condition:
            result = self._load_locked()
            result["completed_keys"] = tuple(self._completed_keys)
            self._completed_keys.clear()
            return result

    def _load_locked(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "work_root": self.work_root,
            "run_id": self.run_id,
            "work_inventory_complete": self._work_inventory_complete,
            "work_inventory_error": self._work_inventory_error,
            "remaining_work_directories": self._remaining_work_directories,
            "work_directory_preview": list(self._work_directory_preview),
            "work_directory_preview_complete": (
                self._work_inventory_complete
                and self._remaining_work_directories == len(self._work_directory_preview)
            ),
            "quota": self.concurrency,
            "unfinished_tasks": len(self._tasks),
            "active_tasks": sum(
                bool(s["active_candidates"] or s["enumerating"] or s["finishing"])
                for s in self._tasks.values()
            ),
            "unknown_candidate_tasks": sum(
                s["unclaimed_candidates"] is None for s in self._tasks.values()
            ),
            "active_candidates": self._active,
            "candidate_count": self._candidate_count,
            "memory_bytes": self._memory_bytes,
            "completed_tasks": self._completed,
            "deleted_files": self._deleted_files,
            "deleted_bytes": self._deleted_bytes,
            "stopping": self._stopping.is_set(),
            "stopped": self._stopping.is_set() and self._active == 0 and self._preparing == 0,
        }

    def enqueue(self, work: DeletionTask) -> str:
        authorized = (
            (work.root, work.run_id) == (self.work_root, self.run_id)
            if isinstance(work, ClosedWorkDeletionTask)
            else self._allowed_roots.get(work.root) == work.dataset_uri
        )
        if not authorized:
            raise ValueError("cache deletion Task is outside frozen Dataset roots")
        key = (work.root, work.task_id)
        with self._condition:
            if self._stopping.is_set():
                if isinstance(work, ClosedWorkDeletionTask):
                    self._invalidate_work_inventory()
                return "stopped"
            if key in self._tasks:
                return "duplicate"
            if work.memory_bytes > MAX_DESCRIPTOR_BYTES:
                return "oversized"
            if (
                len(self._tasks) >= _TASK_CAPACITY
                or self._memory_bytes + work.memory_bytes > _ACTOR_MEMORY_BYTES
                or self.concurrency == 0
            ):
                return "full"
            self._tasks[key] = {
                "work": work,
                "status": "unexecuted",
                "processed_candidates": 0,
                "deleted_files": 0,
                "deleted_bytes": 0,
                "error": None,
                "iterator": None,
                "active_candidates": 0,
                "active_paths": set(),
                "unclaimed_candidates": work.candidate_count,
                "failed_candidates": 0,
                "enumerating": False,
                "exhausted": False,
                "finishing": False,
                "pruned_candidates": 0,
            }
            self._memory_bytes += work.memory_bytes
            self._candidate_count += work.candidate_count or 0
            self._queue.append(key)
            self._condition.notify()
            return "accepted"

    def _consume(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._queue or self._stopping.is_set())
                if self._stopping.is_set():
                    break
                key = self._queue.popleft()
                state = self._tasks[key]
                if state["status"] == "failed" or state["exhausted"]:
                    continue
                state["enumerating"] = True
                state["status"] = "preparing"
                self._preparing += 1
            relative = None
            error_message = None
            exhausted = False
            try:
                if state["iterator"] is None:
                    iterator, pruned = prepare_paths(state["work"])
                    with self._condition:
                        state["iterator"] = iterator
                        state["pruned_candidates"] = pruned
                        self._candidate_count -= pruned
                        if state["unclaimed_candidates"] is not None:
                            state["unclaimed_candidates"] -= pruned
                relative = next(state["iterator"])
            except StopIteration:
                exhausted = True
            except Exception as error:
                error_message = str(error)[:2048]
            with self._condition:
                self._preparing -= 1
                state["enumerating"] = False
                if error_message is not None or state["status"] == "failed":
                    state.update(status="failed", error=error_message or state["error"])
                elif exhausted:
                    state["exhausted"] = True
                elif self._stopping.is_set():
                    state["status"] = "unexecuted"
                else:
                    state["active_candidates"] += 1
                    state["active_paths"].add(relative)
                    self._active += 1
                    if state["unclaimed_candidates"] is None:
                        self._candidate_count += 1
                    else:
                        state["unclaimed_candidates"] -= 1
                    state["status"] = "in_progress"
                    self._queue.append(key)
                    self._condition.notify_all()
                should_delete = (
                    relative is not None
                    and not self._stopping.is_set()
                    and state["status"] != "failed"
                )
            if should_delete:
                assert isinstance(relative, str)
                files = size = 0
                try:
                    delete = (
                        delete_private_file
                        if isinstance(state["work"], ClosedWorkDeletionTask)
                        else delete_complete_file
                    )
                    files, size = delete(Path(state["work"].root), relative)
                except Exception as error:
                    error_message = str(error)[:2048]
                with self._condition:
                    state["active_candidates"] -= 1
                    state["active_paths"].remove(relative)
                    self._active -= 1
                    if error_message is None:
                        state["processed_candidates"] += 1
                        state["deleted_files"] += files
                        state["deleted_bytes"] += size
                        self._deleted_files += files
                        self._deleted_bytes += size
                        self._candidate_count -= 1
                    else:
                        state.update(status="failed", error=error_message)
                        state["failed_candidates"] += 1
            self._finish_if_ready(key, state)
        self._scan_remaining_work()

    def _scan_remaining_work(self) -> None:
        with self._condition:
            if self.work_root is None or self._work_inventory_started:
                return
            self._work_inventory_started = True
            self._preparing += 1
        complete, error = False, None
        try:
            root = Path(self.work_root)
            validate_mirror_root(root)
            try:
                entries = os.scandir(root)
            except FileNotFoundError:
                complete = True
            else:
                with entries:
                    for entry in entries:
                        # Count all remaining private entries, including failed sealing/handoff.
                        with self._condition:
                            self._remaining_work_directories += 1
                            if len(self._work_directory_preview) < _PAGE_SIZE:
                                self._work_directory_preview.append(
                                    {
                                        "work_id": entry.name,
                                        "path": entry.path,
                                    }
                                )
                complete = True
        except Exception as exc:
            error = str(exc)[:2048]
        finally:
            with self._condition:
                if not self._work_inventory_invalidated:
                    self._work_inventory_complete = complete
                    self._work_inventory_error = error
                self._preparing -= 1
                self._condition.notify_all()

    def _finish_if_ready(self, key: tuple[str, str], state: dict[str, Any]) -> None:
        with self._condition:
            if (
                state["status"] == "failed"
                or not state["exhausted"]
                or state["active_candidates"]
                or state["enumerating"]
                or state["finishing"]
                or key not in self._tasks
            ):
                return
            state["finishing"] = True
            self._preparing += 1
        error_message = None
        try:
            work = state["work"]
            if isinstance(work, ClosedWorkDeletionTask):
                finish_closed_work(Path(work.root), work.task_id, work.run_id, work.owner_token)
        except Exception as error:
            error_message = str(error)[:2048]
        with self._condition:
            self._preparing -= 1
            state["finishing"] = False
            if error_message is not None:
                state.update(status="failed", error=error_message)
            else:
                self._completed += 1
                self._completed_keys.append(key)
                self._memory_bytes -= state["work"].memory_bytes
                del self._tasks[key]
            self._condition.notify_all()

    def stop(self) -> dict[str, Any]:
        with self._condition:
            if self._stopping.is_set() and self.work_root is not None:
                self._invalidate_work_inventory()
            self._stopping.set()
            self._condition.notify_all()
            return self._load_locked()

    def _invalidate_work_inventory(self) -> None:
        self._work_inventory_invalidated = True
        self._work_inventory_complete = False
        self._work_inventory_error = "stopped service cannot verify a later Work invocation"

    def snapshot_page(self, offset: int, limit: int = _PAGE_SIZE) -> dict[str, Any]:
        if not self._stopping.is_set() or offset < 0 or not 0 < limit <= _PAGE_SIZE:
            raise ValueError("snapshot requires stopped admission and bounded pagination")
        with self._condition:
            if self._snapshot is None:
                self._snapshot = tuple(
                    {
                        **{
                            key: value
                            for key, value in state.items()
                            if key not in {"iterator", "active_paths"}
                        },
                        "active_paths": tuple(state["active_paths"]),
                    }
                    for state in self._tasks.values()
                )
            page: list[dict[str, Any]] = []
            size = 0
            for state in self._snapshot[offset : offset + limit]:
                work = state["work"]
                if page and size + work.memory_bytes > _PAGE_BYTES:
                    break
                size += work.memory_bytes
                page.append(
                    {
                        **work.to_dict(),
                        **{key: value for key, value in state.items() if key != "work"},
                        "status": "unconfirmed"
                        if state["status"] in {"in_progress", "preparing"}
                        else state["status"],
                        "node_id": self.node_id,
                    }
                )
            return {
                "items": page,
                "next_offset": offset + len(page),
                "done": offset + len(page) >= len(self._snapshot),
            }


_DeletionActor = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(_DeletionActorImpl)

_SERVICE_NAMESPACE = "roboflywheel-cache-deletion"


def _service_name(run_id: str, node_id: str) -> str:
    digest = hashlib.sha256(f"{run_id}:{node_id}".encode()).hexdigest()
    return "delete-" + digest


def get_node_deletion_service(
    *,
    run_id: str,
    node_id: str,
    work_root: str,
    concurrency: int,
    mirror_roots: dict[str, str] | None = None,
    verify_binding: bool = True,
) -> Any:
    """Both producers share the same Run/node service and file quota."""
    actor = _DeletionActor.options(
        name=_service_name(run_id, node_id),
        namespace=_SERVICE_NAMESPACE,
        get_if_exists=True,
        lifetime="detached",
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
    ).remote(node_id, concurrency, mirror_roots or {}, work_root, run_id)
    if verify_binding:
        binding = ray.get(actor.work_binding.remote(), timeout=_ACTOR_READY_TIMEOUT_SECONDS)
        if tuple(binding) != (work_root, run_id, concurrency):
            raise RuntimeError("node deletion service differs from frozen Work binding")
    return actor


def submit_work_cleanup(task: ClosedWorkDeletionTask, concurrency: int) -> str:
    node_id = str(ray.get_runtime_context().get_node_id())
    deadline = time.monotonic() + _RPC_TIMEOUT_SECONDS
    try:
        actor = get_node_deletion_service(
            run_id=task.run_id,
            node_id=node_id,
            work_root=task.root,
            concurrency=concurrency,
            verify_binding=False,
        )
        return str(ray.get(actor.enqueue.remote(task), timeout=max(0, deadline - time.monotonic())))
    except ray.exceptions.GetTimeoutError:
        # The queued call may still succeed. Its private directory is never reused.
        return "unknown"


@dataclass(frozen=True)
class _WorkCleanupCallback:
    run_id: str
    report_path: Path
    work_root: Path | None

    def __call__(self) -> None:
        finish_work_cleanup(self.run_id, self.report_path, work_root=self.work_root)


def bind_work_cleanup(
    client: Any,
    run_id: str,
    report_path: Path,
    *,
    work_root: Path | None = None,
) -> None:
    from recipe.executor.cluster import ClusterClient

    if isinstance(client, ClusterClient):
        callback = _WorkCleanupCallback(run_id, report_path, work_root)
        if callback not in client.before_close:
            client.before_close = (*client.before_close, callback)


@dataclass
class _TaskReportWriter:
    """Preserve a confirmed JSONL prefix across node snapshots and partial writes."""

    stream: TextIO
    usable: bool = True

    def write_record(self, item: dict[str, Any]) -> None:
        if not self.usable:
            raise OSError("cache deletion detail stream is disabled after a failed rollback")
        encoded = json.dumps(item, ensure_ascii=False) + "\n"
        try:
            position = self.stream.tell()
        except Exception:
            self.usable = False
            raise
        try:
            if self.stream.write(encoded) != len(encoded):
                raise OSError("cache deletion report record was only partially written")
            self.stream.flush()
        except Exception as error:
            try:
                self.stream.seek(position)
                self.stream.truncate()
                self.stream.flush()
            except Exception as rollback_error:
                self.usable = False
                raise OSError(
                    f"cache deletion detail rollback failed: {rollback_error}; "
                    f"original write error: {error}"
                ) from error
            raise


def _collect_actor_snapshot(
    actor: Any,
    *,
    node_id: str,
    stop_ref: Any,
    deadline: float,
    writer: _TaskReportWriter,
    roots: dict[str, str],
) -> dict[str, Any]:
    """Persist every page within the stop window, retaining the unknown root scope."""
    record: dict[str, Any] = {
        "node_id": node_id,
        "stop_confirmed": False,
        "status": "unknown",
        "details_complete": False,
        "reported_tasks": 0,
        "next_offset": 0,
        "offset_semantics": "complete_flushed_records",
        "tasks": [],
    }
    frozen_roots = dict(roots)

    def remaining() -> float:
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError("cache deletion report stop window exhausted")
        return budget

    try:
        load = ray.get(stop_ref, timeout=remaining())
        if not load["stopped"]:
            load = ray.get(actor.load.remote(), timeout=remaining())
        record.update(load, stop_confirmed=load["stopped"], status="snapshot")
        if load.get("work_root") is not None:
            frozen_roots[load["work_root"]] = "work:" + str(load["run_id"])
        while True:
            offset = record["next_offset"]
            page = ray.get(actor.snapshot_page.remote(offset, _PAGE_SIZE), timeout=remaining())
            for item in page["items"]:
                writer.write_record(item)
                record["reported_tasks"] += 1
                record["next_offset"] += 1
                if offset == 0 and len(record["tasks"]) < _PAGE_SIZE:
                    record["tasks"].append(item)
            if page.get("next_offset", record["next_offset"]) != record["next_offset"]:
                raise ValueError("cache deletion report pagination offset differs from records")
            if page["done"]:
                record["details_complete"] = True
                break
            if record["next_offset"] <= offset:
                raise ValueError("cache deletion report pagination did not advance")
        while not load.get("work_inventory_complete", True) and not load.get(
            "work_inventory_error"
        ):
            threading.Event().wait(min(_REPORT_POLL_SECONDS, remaining()))
            load = ray.get(actor.load.remote(), timeout=remaining())
        for name in (
            "work_inventory_complete",
            "work_inventory_error",
            "remaining_work_directories",
            "work_directory_preview",
            "work_directory_preview_complete",
        ):
            if name in load:
                record[name] = load[name]
        if not record.get("work_inventory_complete", True):
            record["remaining_work_unknown"] = True
        record.update(stopped=load["stopped"], stop_confirmed=load["stopped"])
    except Exception as error:
        record.update(remaining_work_unknown=True, error=str(error)[:2048])
    record["details_file_usable"] = writer.usable
    record["task_preview_complete"] = record["details_complete"] and (
        len(record["tasks"]) == record["reported_tasks"]
    )
    record["residual_ranges"] = [
        {
            "node_id": node_id,
            "root": root,
            "dataset_uri": dataset_uri,
            "range": ("all pending and unreported Tasks under the frozen root; no file inventory"),
            "stop_confirmed": record["stop_confirmed"],
        }
        for root, dataset_uri in frozen_roots.items()
        if not record["details_complete"]
        or record.get("unfinished_tasks", 0)
        or not record.get("work_inventory_complete", True)
        or record.get("remaining_work_directories", 0)
    ]
    return record


def finish_work_cleanup(
    run_id: str,
    report_path: Path,
    *,
    work_root: Path | None = None,
) -> None:
    """Collect bounded cleanup evidence; never start Ray for a finalized replay."""
    if not ray.is_initialized():
        return
    reports: list[dict[str, Any]] = []
    actors: dict[str, Any] = {}
    for node in ray.nodes():
        node_id = str(node["NodeID"])
        try:
            actor = ray.get_actor(_service_name(run_id, node_id), namespace=_SERVICE_NAMESPACE)
        except ValueError:
            if work_root is not None:
                reports.append(
                    {
                        "node_id": node_id,
                        "status": "unknown",
                        "unfinished_tasks": None,
                        "remaining_work_unknown": True,
                        "details_complete": False,
                        "error": "Work deletion service unavailable at shutdown",
                        "residual_ranges": [
                            {
                                "node_id": node_id,
                                "root": str(work_root),
                                "dataset_uri": "work:" + run_id,
                                "range": "all Work directories; admission and deletion unconfirmed",
                            }
                        ],
                    }
                )
            continue
        actors[node_id] = actor
    if not actors and not reports:
        return
    deadline = time.monotonic() + _STOP_WINDOW_SECONDS
    stop_refs = {node: actor.stop.remote() for node, actor in actors.items()}
    detail_path = report_path.with_suffix(".tasks.jsonl")
    try:
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        with detail_path.open("w", encoding="utf-8") as stream:
            writer = _TaskReportWriter(stream)
            for node_id, actor in actors.items():
                record = _collect_actor_snapshot(
                    actor,
                    node_id=node_id,
                    stop_ref=stop_refs[node_id],
                    deadline=deadline,
                    writer=writer,
                    roots={} if work_root is None else {str(work_root): "work:" + run_id},
                )
                if record["status"] == "snapshot":
                    record["status"] = (
                        "complete"
                        if not record["unfinished_tasks"]
                        and record["details_complete"]
                        and record["stop_confirmed"]
                        and record.get("work_inventory_complete", True)
                        and not record.get("remaining_work_directories", 0)
                        and not record.get("remaining_work_unknown", False)
                        else "pending"
                    )
                reports.append(record)
        from recipe.common.observability.common.storage import write_json_object_atomic

        write_json_object_atomic(
            report_path,
            {
                "run_id": run_id,
                "actors": reports,
                "remaining_tasks_file": str(detail_path),
                "details_file_usable": writer.usable,
            },
        )
    finally:
        for actor in actors.values():
            ray.kill(actor, no_restart=True)


class CacheDeletionCoordinator:
    """Driver callbacks offer existing Task refs without filesystem or Ray I/O."""

    def __init__(
        self,
        *,
        node_ids: tuple[str, ...],
        scope: StorageScope,
        concurrency: int,
        run_id: str,
        roots: dict[str, str],
        work_root: str | None = None,
    ) -> None:
        if not node_ids or concurrency <= 0:
            raise ValueError("cache deletion needs nodes and positive concurrency")
        self.run_id = run_id
        self.scope = scope
        self.node_ids = node_ids
        self._actors: dict[str, Any] = {}
        self._quotas: dict[str, int] = {}
        self._queue: Queue[tuple[Any, Any, Any]] = Queue(maxsize=_DISPATCH_CAPACITY)
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._manual: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._unknown_nodes: set[str] = set()
        self._roots = dict(roots)
        self._work_root = work_root
        self._owners: dict[tuple[str, str, str], bool] = {}
        self.report: dict[str, Any] = {}
        self._handoff_episodes = 0
        self._stopped = False
        self.errors: list[str] = []
        self.failure_count = 0
        self.dispatched_tasks = 0
        for index, node_id in enumerate(node_ids):
            quota = (
                concurrency
                if scope is StorageScope.NODE_LOCAL
                else (concurrency // len(node_ids) + int(index < concurrency % len(node_ids)))
            )
            self._quotas[node_id] = quota
            self._actors[node_id] = (
                _DeletionActor.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
                ).remote(node_id, quota, roots)
                if work_root is None
                else get_node_deletion_service(
                    run_id=run_id,
                    node_id=node_id,
                    work_root=work_root,
                    concurrency=quota,
                    mirror_roots=roots,
                )
            )
        try:
            actual = ray.get(
                [actor.ready.remote() for actor in self._actors.values()],
                timeout=_ACTOR_READY_TIMEOUT_SECONDS,
            )
            if tuple(actual) != node_ids:
                raise RuntimeError("cache deletion Actors are not on qualified nodes")
        except Exception:
            for actor in self._actors.values():
                ray.kill(actor, no_restart=True)
            raise
        self._thread = threading.Thread(
            target=self._dispatch, daemon=True, name="recipe-cache-dispatch"
        )
        self._thread.start()

    def offer_task(self, candidates: Any, task: Any, manifest: Any) -> None:
        root = candidates.root_for_dataset(manifest.dataset_uri)
        if root is None:
            return
        reason = None
        with self._lock:
            self._roots[str(root)] = manifest.dataset_uri
            if self._stopping.is_set():
                reason = "handoff_stopped"
            elif self._handoff_episodes + len(task.episode_refs) > _HANDOFF_EPISODES:
                reason = "handoff_memory_full"
            else:
                try:
                    self._queue.put_nowait((candidates, task, manifest))
                    self._handoff_episodes += len(task.episode_refs)
                except Full:
                    reason = "dispatch_buffer_full"
        if reason is not None:
            self._record_manual(str(root), manifest.dataset_uri, task.task_id, "*", reason)

    def _record_manual(self, root: str, dataset: str, task: str, node: str, reason: str) -> None:
        with self._lock:
            key = (root, dataset, node, reason)
            record = self._manual.setdefault(
                key,
                {
                    "root": root,
                    "dataset_uri": dataset,
                    "node_id": node,
                    "reason": reason,
                    "task_count": 0,
                    "task_id_samples": [],
                    "range": "Dataset root; samples are not an exhaustive Task list",
                },
            )
            record["task_count"] += 1
            if len(record["task_id_samples"]) < 32:
                record["task_id_samples"].append(task)

    def record_error(self, message: str) -> None:
        with self._lock:
            self.failure_count += 1
            if len(self.errors) < 32:
                self.errors.append(message[:2048])

    def _dispatch(self) -> None:
        while not self._stopping.is_set():
            try:
                candidates, task, manifest = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                work = candidates.for_task(task, manifest)
                if work is not None:
                    self._dispatch_work(work)
            except Exception as error:
                root = candidates.root_for_dataset(manifest.dataset_uri)
                self._record_manual(
                    str(root),
                    manifest.dataset_uri,
                    task.task_id,
                    "*",
                    "descriptor_or_dispatch_failed",
                )
                self.record_error(str(error))
            finally:
                with self._lock:
                    self._handoff_episodes -= len(task.episode_refs)
                self._queue.task_done()

    def _dispatch_work(self, work: CacheDeletionTask) -> None:
        nodes = tuple(node for node in self.node_ids if self._quotas[node] > 0)
        refs = {node: self._actors[node].load.remote() for node in nodes}
        ready, _ = ray.wait(
            list(refs.values()), num_returns=len(refs), timeout=_RPC_TIMEOUT_SECONDS
        )
        loads: dict[str, Any] = {}
        for node, ref in refs.items():
            if ref not in ready:
                if self.scope is StorageScope.NODE_LOCAL:
                    self._record_manual(
                        work.root, work.dataset_uri, work.task_id, node, "load_unavailable"
                    )
                continue
            try:
                loads[node] = ray.get(ref)
                for root, task_id in loads[node].get("completed_keys", ()):
                    self._owners.pop((node, root, task_id), None)
            except Exception as error:
                self.record_error(f"node_id={node} load: {error}")
                if self.scope is StorageScope.NODE_LOCAL:
                    self._record_manual(
                        work.root, work.dataset_uri, work.task_id, node, "load_unavailable"
                    )
        if self.scope is StorageScope.CLUSTER_SHARED and any(
            (node, work.root, work.task_id) in self._owners for node in nodes
        ):
            return
        if len(self._owners) >= _TASK_CAPACITY * len(self.node_ids):
            self._record_manual(work.root, work.dataset_uri, work.task_id, "*", "ownership_full")
            return
        available = [
            node
            for node, load in loads.items()
            if not load["stopping"]
            and load["unfinished_tasks"] < _TASK_CAPACITY
            and load["memory_bytes"] + work.memory_bytes <= _ACTOR_MEMORY_BYTES
        ]
        targets: tuple[str, ...]
        if self.scope is StorageScope.CLUSTER_SHARED:
            targets = (
                (
                    min(
                        available,
                        key=lambda node: (
                            loads[node]["candidate_count"] / self._quotas[node],
                            node,
                        ),
                    ),
                )
                if available
                else ()
            )
            if not targets:
                self._record_manual(
                    work.root, work.dataset_uri, work.task_id, "*", "no_available_actor"
                )
        else:
            targets = tuple(available)
            for node in loads.keys() - set(available):
                self._record_manual(work.root, work.dataset_uri, work.task_id, node, "actor_full")
        for node in targets:
            owner_key = (node, work.root, work.task_id)
            if owner_key in self._owners:
                continue
            if self._stopping.is_set():
                self._record_manual(
                    work.root, work.dataset_uri, work.task_id, node, "dispatch_stopped"
                )
                continue
            self._owners[owner_key] = True
            try:
                result = ray.get(
                    self._actors[node].enqueue.remote(work), timeout=_RPC_TIMEOUT_SECONDS
                )
                if result in {"accepted", "duplicate"}:
                    self.dispatched_tasks += int(result == "accepted")
                else:
                    self._owners.pop(owner_key, None)
                    self._record_manual(work.root, work.dataset_uri, work.task_id, node, result)
            except Exception as error:
                # Acceptance may have happened: never reassign shared work after response loss.
                self._record_manual(
                    work.root, work.dataset_uri, work.task_id, node, "enqueue_unconfirmed"
                )
                self.record_error(f"node_id={node} enqueue: {error}")

    def stop_and_report(
        self, path: Path, *, roots: dict[str, str] | None = None, replay_skipped: bool = False
    ) -> dict[str, Any]:
        """Stop admission immediately; write paginated work without draining deletion."""
        if self._stopped:
            return self.report
        with self._lock:
            self._stopping.set()
        started = time.monotonic()
        stop_refs = {node: actor.stop.remote() for node, actor in self._actors.items()}
        self._thread.join(timeout=_STOP_WINDOW_SECONDS)
        if self._thread.is_alive():
            self.record_error("dispatch thread stop unconfirmed")
        while True:
            try:
                candidates, task, manifest = self._queue.get_nowait()
            except Empty:
                break
            self._record_manual(
                str(candidates.root_for_dataset(manifest.dataset_uri)),
                manifest.dataset_uri,
                task.task_id,
                "*",
                "not_dispatched",
            )
            self._queue.task_done()
        actor_reports: list[dict[str, Any]] = []
        detail_path = path.with_suffix(".tasks.jsonl")
        try:
            detail_path.parent.mkdir(parents=True, exist_ok=True)
            with detail_path.open("w", encoding="utf-8") as stream:
                writer = _TaskReportWriter(stream)
                for node, actor in self._actors.items():
                    report_roots = {**self._roots, **(roots or {})}
                    if self._work_root is not None:
                        report_roots[self._work_root] = "work:" + self.run_id
                    try:
                        actor_report = _collect_actor_snapshot(
                            actor,
                            node_id=node,
                            stop_ref=stop_refs[node],
                            deadline=started + _STOP_WINDOW_SECONDS,
                            writer=writer,
                            roots=report_roots,
                        )
                        if actor_report.get("remaining_work_unknown"):
                            self._unknown_nodes.add(node)
                        actor_reports.append(actor_report)
                    finally:
                        ray.kill(actor, no_restart=True)
            with self._lock:
                all_roots = {**self._roots, **(roots or {})}
                manual_ranges = [dict(item) for item in self._manual.values()]
                errors = list(self.errors)
                failure_count = self.failure_count
            self.report = {
                "schema_version": "2",
                "run_id": self.run_id,
                "policy": "best_effort_manual_remainder",
                "scope": self.scope.value,
                "dispatched_tasks": self.dispatched_tasks,
                "actors": actor_reports,
                "deleted_files": sum(item.get("deleted_files", 0) for item in actor_reports),
                "deleted_bytes": sum(item.get("deleted_bytes", 0) for item in actor_reports),
                "completed_tasks": sum(item.get("completed_tasks", 0) for item in actor_reports),
                "remaining_tasks_file": str(detail_path),
                "details_file_usable": writer.usable,
                "manual_ranges": manual_ranges,
                "dispatch_stop_confirmed": not self._thread.is_alive(),
                "residual_ranges": [
                    {
                        "node_id": node,
                        "root": root,
                        "dataset_uri": dataset,
                        "range": (
                            "metadata, residual objects and unreported Task ranges; "
                            "no filesystem inventory performed"
                        ),
                        "stop_confirmed": next(
                            (
                                item.get("stop_confirmed", False)
                                for item in actor_reports
                                if item["node_id"] == node
                            ),
                            False,
                        ),
                    }
                    for node in self.node_ids
                    for root, dataset in all_roots.items()
                ],
                "errors": errors,
                "failure_count": failure_count,
                "replay_skipped": replay_skipped,
                "inventory_exact": False,
            }
            from recipe.common.observability.common.storage import write_json_object_atomic

            write_json_object_atomic(path, self.report)
            return self.report
        finally:
            for actor in self._actors.values():
                ray.kill(actor, no_restart=True)
            self._stopped = True

    def stop(self) -> None:
        """Failure-path bounded stop, without reporting or waiting for filesystem calls."""
        if self._stopped:
            return
        self._stopping.set()
        for actor in self._actors.values():
            actor.stop.remote()
        self._thread.join(timeout=_STOP_WINDOW_SECONDS)
        for actor in self._actors.values():
            ray.kill(actor, no_restart=True)
        self._stopped = True
