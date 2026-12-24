from __future__ import annotations

# ruff: noqa: E402
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.storage import StorageScope
from recipe.common.storage.cache.task_deletion import CacheDeletionTask, ClosedWorkDeletionTask
from recipe.executor.ray_data import cache_deletion as module


def work(root: Path, task_id: str = "task-1", count: int = 300) -> CacheDeletionTask:
    (root / "data").mkdir(exist_ok=True)
    (root / "videos").mkdir(exist_ok=True)
    return CacheDeletionTask(
        str(root),
        "oss://bucket/dataset",
        task_id,
        ((0, count),),
        "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        ("camera",),
        1000,
    )


def until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true")
        time.sleep(0.005)


def closed_work(root: Path, task_id: str = "work", count: int = 10) -> ClosedWorkDeletionTask:
    target = root / task_id
    target.mkdir(parents=True)
    identity = {"run_id": "run", "work_id": task_id, "owner_token": "owner"}
    for name in (".work-owner.json", ".work-closed.json"):
        (target / name).write_text(json.dumps(identity))
    for index in range(count):
        (target / f"file-{index}.download").write_bytes(b"data")
    return ClosedWorkDeletionTask(str(root), "run", task_id, "owner")


def test_both_sources_share_one_pool_and_directory_enumeration_does_not_block_rpc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    active = peak = 0
    lock = threading.Lock()
    original = module.delete_private_file

    def delete(root, relative):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        entered.set()
        release.wait(3)
        try:
            return original(root, relative)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(module, "delete_private_file", delete)
    monkeypatch.setattr(module, "delete_complete_file", lambda *_: (0, 0))
    media = tmp_path / "media"
    request = closed_work(media, count=20)
    actor = module._DeletionActorImpl(
        "node", 2, {str(tmp_path): "oss://bucket/dataset"}, str(media), "run"
    )
    try:
        assert actor.enqueue(request) == "accepted"
        assert entered.wait(1)
        until(lambda: peak == 2)
        assert actor.enqueue(work(tmp_path, count=3)) == "accepted"
        assert actor.load()["unfinished_tasks"] == 2
        assert (media / "work").exists()
        release.set()
        until(lambda: actor.load()["unfinished_tasks"] == 0)
        assert not (media / "work").exists()
        assert peak == 2
        assert actor.enqueue(request) == "accepted"
        until(lambda: actor.load()["unfinished_tasks"] == 0)
    finally:
        actor.stop()
        release.set()
        for thread in actor._threads:
            thread.join(2)


def test_closed_work_authorization_does_not_weaken_marker_or_root_checks(tmp_path: Path) -> None:
    root = tmp_path / "media"
    request = closed_work(root)
    actor = module._DeletionActorImpl("node", 1, {}, str(root), "run")
    try:
        forged = ClosedWorkDeletionTask(str(root), "run", "work", "another-owner")
        assert actor.enqueue(forged) == "accepted"
        until(lambda: any(s["status"] == "failed" for s in actor._tasks.values()))
        assert (root / "work/file-0.download").exists()
        with pytest.raises(ValueError, match="outside"):
            actor.enqueue(ClosedWorkDeletionTask(str(tmp_path), "run", "work", "owner"))
        (root / "work/.work-closed.json").unlink()
        # A new request cannot gain authority merely from being a normal file.
        assert request.owner_token == "owner"
    finally:
        actor.stop()
        for thread in actor._threads:
            thread.join(2)


@pytest.mark.parametrize("violation", ["unsealed", "symlink", "partial_failure"])
def test_closed_work_failed_or_unauthorized_paths_remain_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    violation: str,
) -> None:
    root = tmp_path / "media"
    request = closed_work(root)
    outside = tmp_path / "outside"
    outside.write_bytes(b"source")
    if violation == "unsealed":
        (root / "work/.work-closed.json").unlink()
    elif violation == "symlink":
        (root / "work/symlink").symlink_to(outside)
    else:
        original = module.delete_private_file

        def failed(root, relative):
            if relative.endswith("file-1.download"):
                raise OSError("disk unavailable")
            return original(root, relative)

        monkeypatch.setattr(module, "delete_private_file", failed)
    actor = module._DeletionActorImpl("node", 2, {}, str(root), "run")
    try:
        assert actor.enqueue(request) == "accepted"
        until(lambda: any(s["status"] == "failed" for s in actor._tasks.values()))
        assert actor.load()["completed_tasks"] == 0
        assert outside.read_bytes() == b"source"
        assert (root / "work/.work-owner.json").is_file()
        actor.stop()
        page = actor.snapshot_page(0)
        assert page["items"][0]["status"] == "failed"
        assert page["items"][0]["error"]
        assert page["items"][0]["source"] == "closed_work"
    finally:
        actor.stop()
        for thread in actor._threads:
            thread.join(2)


def test_unknown_directory_total_does_not_complete_or_block_rpc_during_enumeration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    root = tmp_path / "media"
    request = closed_work(root, count=1)
    original = module.prepare_paths

    def slow(work):
        entered.set()
        release.wait(3)
        return original(work)

    monkeypatch.setattr(module, "prepare_paths", slow)
    actor = module._DeletionActorImpl("node", 1, {}, str(root), "run")
    try:
        assert actor.enqueue(request) == "accepted"
        assert entered.wait(1)
        started = time.monotonic()
        snapshot = actor.load()
        assert time.monotonic() - started < 0.2
        assert snapshot["candidate_count"] == 0
        assert snapshot["unknown_candidate_tasks"] == 1
        assert snapshot["completed_tasks"] == 0
        assert snapshot["unfinished_tasks"] == 1
        assert (root / "work/file-0.download").is_file()
        release.set()
        until(lambda: actor.load()["completed_tasks"] == 1)
        assert not (root / "work").exists()
    finally:
        release.set()
        actor.stop()
        for thread in actor._threads:
            thread.join(2)


@pytest.mark.parametrize("failure", [None, "page_rpc", "deadline", "stop_rpc"])
def test_work_shutdown_persists_all_pages_or_complete_frozen_residual_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
) -> None:
    entered, release = threading.Event(), threading.Event()
    root = tmp_path / "media"
    clock = [0.0]

    def blocked(_work):
        entered.set()
        release.wait(3)
        return iter(()), 0

    monkeypatch.setattr(module, "prepare_paths", blocked)
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    actor = module._DeletionActorImpl("node", 1, {}, str(root), "run")
    offsets, killed = [], []

    def page(offset, limit):
        offsets.append(offset)
        if offset:
            if failure == "page_rpc":
                return Ref(ConnectionError("page unavailable"))
            if failure == "deadline":
                clock[0] = module._STOP_WINDOW_SECONDS + 1
        return Ref(actor.snapshot_page(offset, limit))

    handle = SimpleNamespace(
        stop=SimpleNamespace(
            remote=lambda: Ref(
                ConnectionError("node lost") if failure == "stop_rpc" else actor.stop()
            )
        ),
        load=SimpleNamespace(remote=lambda: Ref(actor.load())),
        snapshot_page=SimpleNamespace(remote=page),
    )

    def get(ref, **_kwargs):
        if isinstance(ref.value, Exception):
            raise ref.value
        return ref.value

    monkeypatch.setattr(
        module,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True,
            nodes=lambda: [{"NodeID": "node"}],
            get_actor=lambda *_args, **_kwargs: handle,
            get=get,
            kill=lambda *_args, **_kwargs: killed.append(True),
        ),
    )
    try:
        expected = {f"work-{index:03d}" for index in range(130)}
        for task_id in sorted(expected):
            assert (
                actor.enqueue(ClosedWorkDeletionTask(str(root), "run", task_id, "owner"))
                == "accepted"
            )
        assert entered.wait(1)
        path = tmp_path / "report.json"
        module.finish_work_cleanup("run", path, work_root=root)
        report = json.loads(path.read_text())
        record = report["actors"][0]
        persisted = [
            json.loads(line)
            for line in Path(report["remaining_tasks_file"]).read_text().splitlines()
        ]
        assert killed == [True]
        if failure is None:
            assert offsets == [0, 128]
            assert record["details_complete"]
            assert record["reported_tasks"] == 130
            assert {item["task_id"] for item in persisted} == expected
            assert len(record["tasks"]) == 128 and not record["task_preview_complete"]
            assert record["status"] == "pending"
        else:
            assert not record["details_complete"]
            assert record["remaining_work_unknown"]
            assert record["error"]
            assert record["next_offset"] == (0 if failure == "stop_rpc" else 128)
            assert record["reported_tasks"] == len(persisted)
        assert record["residual_ranges"][0]["root"] == str(root)
        assert record["residual_ranges"][0]["dataset_uri"] == "work:run"
    finally:
        release.set()
        actor.stop()
        for thread in actor._threads:
            thread.join(2)


@pytest.mark.parametrize("failure", ["write", "flush", "short_write"])
def test_partial_page_write_keeps_confirmed_record_offset_and_residual_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    items = [{"task_id": f"work-{index:03d}"} for index in range(130)]

    def page(offset, limit):
        subset = items[offset : offset + limit]
        return {
            "items": subset,
            "next_offset": offset + len(subset),
            "done": offset + len(subset) == 130,
        }

    actor = SimpleNamespace(snapshot_page=SimpleNamespace(remote=page))
    monkeypatch.setattr(module.ray, "get", lambda ref, **_kwargs: ref)

    class InterruptedStream:
        def __init__(self, stream):
            self.stream, self.records = stream, 0

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def write(self, value):
            if self.records == 129:
                if failure == "write":
                    raise OSError("disk unavailable")
                if failure == "short_write":
                    return self.stream.write(value[:-1])
            written = self.stream.write(value)
            self.records += 1
            return written

        def flush(self):
            if self.records == 130 and failure == "flush":
                raise OSError("flush unavailable")
            self.stream.flush()

    path = tmp_path / "pending.jsonl"
    root = str(tmp_path / "media")
    with path.open("w") as stream:
        record = module._collect_actor_snapshot(
            actor,
            node_id="node",
            stop_ref={"stopped": True, "unfinished_tasks": 130},
            deadline=time.monotonic() + module._STOP_WINDOW_SECONDS,
            writer=module._TaskReportWriter(InterruptedStream(stream)),
            roots={root: "work:run"},
        )
    assert record["reported_tasks"] == record["next_offset"] == 129
    assert record["offset_semantics"] == "complete_flushed_records"
    assert not record["details_complete"] and record["remaining_work_unknown"]
    assert record["residual_ranges"][0]["root"] == root
    confirmed = path.read_text().splitlines()[:129]
    assert [json.loads(line) for line in confirmed] == items[:129]


def test_report_preview_stays_in_first_byte_bounded_page(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    items = [{"task_id": f"work-{index}"} for index in range(4)]

    def page(offset, _limit):
        subset = items[offset : offset + 2]
        return {
            "items": subset,
            "next_offset": offset + len(subset),
            "done": offset + len(subset) == 4,
        }

    monkeypatch.setattr(module.ray, "get", lambda ref, **_kwargs: ref)
    stream = io.StringIO()
    record = module._collect_actor_snapshot(
        SimpleNamespace(snapshot_page=SimpleNamespace(remote=page)),
        node_id="node",
        stop_ref={"stopped": True, "unfinished_tasks": 4},
        deadline=time.monotonic() + module._STOP_WINDOW_SECONDS,
        writer=module._TaskReportWriter(stream),
        roots={},
    )
    assert record["reported_tasks"] == 4 and record["details_complete"]
    assert record["tasks"] == items[:2] and not record["task_preview_complete"]
    assert [json.loads(line) for line in stream.getvalue().splitlines()] == items


@pytest.mark.parametrize("failure", ["short_write", "write_raises", "flush", "rollback"])
def test_shared_report_writer_recovers_record_or_disables_later_node_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    monkeypatch.setattr(module.ray, "get", lambda ref, **_kwargs: ref)

    class InterruptedStream:
        def __init__(self, stream):
            self.stream = stream
            self.faulted = self.fail_flush = False
            self.later_writes = 0

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def write(self, text):
            if not self.faulted:
                self.faulted = True
                if failure == "flush":
                    self.fail_flush = True
                    return self.stream.write(text)
                self.stream.write(text[:-1])
                if failure == "write_raises":
                    raise OSError("write failed after partial output")
                return len(text) - 1
            self.later_writes += 1
            return self.stream.write(text)

        def flush(self):
            if self.fail_flush:
                self.fail_flush = False
                raise OSError("flush failed")
            self.stream.flush()

        def truncate(self):
            if failure == "rollback":
                raise OSError("rollback failed")
            return self.stream.truncate()

    path = tmp_path / "pending.jsonl"
    with path.open("w") as stream:
        interrupted = InterruptedStream(stream)
        writer = module._TaskReportWriter(interrupted)
        reports = []
        for node in ("first", "second"):
            item = {"task_id": node, "node_id": node}
            actor = SimpleNamespace(
                snapshot_page=SimpleNamespace(
                    remote=lambda *_, item=item: {
                        "items": [item],
                        "next_offset": 1,
                        "done": True,
                    }
                )
            )
            reports.append(
                module._collect_actor_snapshot(
                    actor,
                    node_id=node,
                    stop_ref={"stopped": True, "unfinished_tasks": 1},
                    deadline=time.monotonic() + module._STOP_WINDOW_SECONDS,
                    writer=writer,
                    roots={str(tmp_path / node): "work:run"},
                )
            )
        assert not reports[0]["details_complete"]
        assert reports[0]["reported_tasks"] == 0
        assert reports[0]["residual_ranges"][0]["node_id"] == "first"
        if failure == "rollback":
            assert not writer.usable
            assert interrupted.later_writes == 0
            assert not reports[1]["details_complete"]
            assert reports[1]["reported_tasks"] == 0
            assert reports[1]["remaining_work_unknown"]
            assert reports[1]["residual_ranges"][0]["node_id"] == "second"
        else:
            assert writer.usable and reports[1]["details_complete"]
            assert reports[1]["reported_tasks"] == 1
    if failure != "rollback":
        assert [json.loads(line) for line in path.read_text().splitlines()] == [
            {"task_id": "second", "node_id": "second"},
        ]


def test_rejected_full_work_is_pending_even_after_admitted_queue_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = threading.Event(), threading.Event()
    root = tmp_path / "media"
    first, second = closed_work(root, "first", 1), closed_work(root, "second", 1)
    original = module.delete_private_file

    def blocked(*args):
        entered.set()
        release.wait(3)
        return original(*args)

    monkeypatch.setattr(module, "_TASK_CAPACITY", 1)
    monkeypatch.setattr(module, "delete_private_file", blocked)
    actor = module._DeletionActorImpl("node", 1, {}, str(root), "run")
    handle = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(actor, name))
            for name in ("stop", "load", "snapshot_page")
        }
    )
    monkeypatch.setattr(
        module,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True,
            nodes=lambda: [{"NodeID": "node"}],
            get_actor=lambda *_args, **_kw: handle,
            get=lambda value, **_kw: value,
            kill=lambda *_args, **_kw: None,
        ),
    )
    try:
        assert actor.enqueue(first) == "accepted"
        assert entered.wait(1)
        assert actor.enqueue(second) == "full"
        release.set()
        until(lambda: actor.load()["unfinished_tasks"] == 0)
        path = tmp_path / "report.json"
        module.finish_work_cleanup("run", path, work_root=root)
        record = json.loads(path.read_text())["actors"][0]
        assert record["unfinished_tasks"] == 0 and record["status"] == "pending"
        assert record["remaining_work_directories"] == 1 and record["work_inventory_complete"]
        assert record["work_directory_preview"] == [
            {"work_id": "second", "path": str(root / "second")}
        ]
        assert record["residual_ranges"][0]["root"] == str(root)
        assert (root / "second/file-0.download").is_file()
    finally:
        release.set()
        actor.stop()
        for thread in actor._threads:
            thread.join(2)


def test_missing_work_service_is_unknown_instead_of_empty_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(*_args, **_kwargs):
        raise ValueError("missing actor")

    monkeypatch.setattr(
        module,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True,
            nodes=lambda: [{"NodeID": "node"}],
            get_actor=missing,
            kill=lambda *_args, **_kw: None,
        ),
    )
    path, root = tmp_path / "report.json", tmp_path / "media"
    module.finish_work_cleanup("run", path, work_root=root)
    record = json.loads(path.read_text())["actors"][0]
    assert record["status"] == "unknown" and record["remaining_work_unknown"]
    assert record["residual_ranges"][0]["root"] == str(root)


def test_work_census_error_prevents_complete_and_retains_root(tmp_path, monkeypatch):
    root = tmp_path / "media"
    root.mkdir()

    def unavailable(_root):
        raise PermissionError("cannot verify Work root")

    monkeypatch.setattr(module, "os", SimpleNamespace(scandir=unavailable))
    actor = module._DeletionActorImpl("node", 1, {}, str(root), "run")
    actor.stop()
    for thread in actor._threads:
        thread.join(2)
    record = actor.load()
    assert not record["work_inventory_complete"]
    assert "cannot verify Work root" in record["work_inventory_error"]
    assert record["unfinished_tasks"] == 0


@pytest.mark.parametrize("valid", [True, False])
def test_historical_empty_report_does_not_prove_current_root_empty(tmp_path, monkeypatch, valid):
    root, path = tmp_path / "media", tmp_path / "report.json"
    new_work = closed_work(root, "new-work", 1)
    prior = {
        "node_id": "node",
        "work_root": str(root),
        "work_inventory_complete": True,
        "stop_confirmed": True,
        "details_complete": True,
        "unfinished_tasks": 0,
        "remaining_work_directories": 0,
        "reported_tasks": 0,
    }
    (tmp_path / "cache-runtime-deletion.json").write_text(
        json.dumps({"run_id": "run" if valid else "another-run", "actors": [prior]})
    )

    def missing(*_args, **_kw):
        raise ValueError("service already stopped")

    monkeypatch.setattr(
        module,
        "ray",
        SimpleNamespace(
            is_initialized=lambda: True,
            nodes=lambda: [{"NodeID": "node"}],
            get_actor=missing,
            kill=lambda *_a, **_kw: None,
        ),
    )
    module.finish_work_cleanup("run", path, work_root=root)
    record = json.loads(path.read_text())["actors"][0]
    assert record["status"] == "unknown"
    assert (root / new_work.task_id / "file-0.download").is_file()


@pytest.mark.parametrize("submit", [True, False])
def test_stopped_service_cannot_reuse_old_census_for_new_work(tmp_path, submit):
    root = tmp_path / "media"
    actor = module._DeletionActorImpl("node", 1, {}, str(root), "run")
    actor.stop()
    for thread in actor._threads:
        thread.join(2)
    assert actor.load()["work_inventory_complete"]
    request = closed_work(root, "new-work", 1)
    if submit:
        assert actor.enqueue(request) == "stopped"
    actor.stop()
    state = actor.load()
    assert not state["work_inventory_complete"]
    assert state["work_inventory_error"]
    assert (root / "new-work/file-0.download").is_file()


def test_actor_queries_enqueue_and_stop_do_not_wait_for_slow_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    active = 0
    peak = 0
    lock = threading.Lock()

    def delete(_root, _path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        entered.set()
        release.wait(3)
        with lock:
            active -= 1
        return 1, 1

    monkeypatch.setattr(module, "delete_complete_file", delete)
    actor = module._DeletionActorImpl("a", 2, {str(tmp_path): "oss://bucket/dataset"})
    try:
        assert actor.enqueue(work(tmp_path, "one")) == "accepted"
        assert actor.enqueue(work(tmp_path, "two")) == "accepted"
        assert entered.wait(1)
        until(lambda: peak == 2)
        started = time.monotonic()
        assert actor.load()["unfinished_tasks"] == 2
        assert actor.enqueue(work(tmp_path, "three")) == "accepted"
        assert actor.enqueue(work(tmp_path, "one")) == "duplicate"
        assert actor.stop()["stopped"] is False
        assert time.monotonic() - started < 0.1
        page = actor.snapshot_page(0)
        assert {item["status"] for item in page["items"]} == {"unconfirmed", "unexecuted"}
        assert peak == 2
    finally:
        actor.stop()
        release.set()
        for thread in actor._threads:
            thread.join(timeout=2)
    assert actor.load()["stopped"]
    assert actor.load()["unfinished_tasks"] == 3
    assert actor.load()["deleted_files"] == 2


def test_actor_capacity_counts_executing_queued_and_failed_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def delete(_root, _path):
        release.wait(3)
        raise PermissionError("denied")

    monkeypatch.setattr(module, "delete_complete_file", delete)
    actor = module._DeletionActorImpl("a", 1, {str(tmp_path): "oss://bucket/dataset"})
    try:
        for index in range(4096):
            assert actor.enqueue(work(tmp_path, str(index), 1)) == "accepted"
        assert actor.enqueue(work(tmp_path, "overflow", 1)) == "full"
        assert actor.load()["unfinished_tasks"] == 4096
        release.set()
        until(lambda: any(item["status"] == "failed" for item in actor._tasks.values()))
        assert actor.enqueue(work(tmp_path, "failed-still-occupies", 1)) == "full"
        actor.stop()
        page = actor.snapshot_page(0, 128)
        assert len(page["items"]) == 128 and not page["done"]
    finally:
        actor.stop()
        release.set()
        for thread in actor._threads:
            thread.join(timeout=2)


def test_natural_task_expands_lazily_beyond_previous_path_and_message_limits(
    tmp_path: Path,
) -> None:
    description = work(tmp_path, count=100000)
    assert description.memory_bytes < 8192
    paths = description.iter_paths()
    assert next(paths) == "data/chunk-000/episode_000000.parquet"
    assert next(paths) == "videos/chunk-000/camera/episode_000000.mp4"
    assert description.candidate_count == 200000


@dataclass(eq=False)
class Ref:
    value: object


class Actor:
    def __init__(self, node: str, quota: int) -> None:
        self.node = node
        self.quota = quota
        self.tasks: list[CacheDeletionTask] = []
        self.full = False
        self.fail_enqueue = False
        self.ready = SimpleNamespace(remote=lambda: Ref(node))
        self.load = SimpleNamespace(remote=lambda: Ref(self._load()))
        self.enqueue = SimpleNamespace(remote=self._enqueue)
        self.stop = SimpleNamespace(remote=lambda: Ref({**self._load(), "stopped": True}))
        self.snapshot_page = SimpleNamespace(
            remote=lambda *_args: Ref(
                {
                    "items": [
                        {**task.to_dict(), "node_id": node, "status": "unexecuted"}
                        for task in self.tasks
                    ],
                    "done": True,
                }
            )
        )

    def _load(self):
        return {
            "node_id": self.node,
            "quota": self.quota,
            "unfinished_tasks": 4096 if self.full else len(self.tasks),
            "memory_bytes": 0,
            "candidate_count": sum(task.candidate_count for task in self.tasks),
            "stopping": False,
            "stopped": False,
            "deleted_files": 0,
            "deleted_bytes": 0,
            "completed_tasks": 0,
        }

    def _enqueue(self, task):
        self.tasks.append(task)
        return Ref(TimeoutError("reply lost") if self.fail_enqueue else "accepted")


class Factory:
    def __init__(self):
        self.actors: dict[str, Actor] = {}

    def options(self, **_kwargs):
        return self

    def remote(self, node, quota, _roots):
        actor = Actor(node, quota)
        self.actors[node] = actor
        return actor


@pytest.fixture
def fake_ray(monkeypatch):
    factory = Factory()

    def get(ref, **_kwargs):
        if isinstance(ref, list):
            return [get(item) for item in ref]
        if isinstance(ref.value, Exception):
            raise ref.value
        return ref.value

    monkeypatch.setattr(module, "_DeletionActor", factory)
    monkeypatch.setattr(module, "NodeAffinitySchedulingStrategy", lambda **_kwargs: None)
    monkeypatch.setattr(
        module,
        "ray",
        SimpleNamespace(
            get=get,
            wait=lambda refs, **_kwargs: (refs, []),
            kill=lambda *_args, **_kwargs: None,
        ),
    )
    return factory


@pytest.mark.parametrize("scope", (StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED))
def test_fixed_quotas_load_selection_and_node_specific_manual_ranges(
    tmp_path: Path,
    fake_ray: Factory,
    scope: StorageScope,
) -> None:
    coordinator = module.CacheDeletionCoordinator(
        node_ids=("a", "b", "c"),
        scope=scope,
        concurrency=2,
        run_id="run-1",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    fake_ray.actors["a"].full = True
    coordinator._dispatch_work(work(tmp_path))
    coordinator._dispatch_work(work(tmp_path))
    report = coordinator.stop_and_report(tmp_path / "cache-runtime-deletion.json")
    if scope is StorageScope.CLUSTER_SHARED:
        assert [actor.quota for actor in fake_ray.actors.values()] == [1, 1, 0]
        assert len(fake_ray.actors["b"].tasks) == 1
        assert not fake_ray.actors["a"].tasks and not fake_ray.actors["c"].tasks
    else:
        assert all(actor.quota == 2 for actor in fake_ray.actors.values())
        assert len(fake_ray.actors["b"].tasks) == len(fake_ray.actors["c"].tasks) == 1
        assert report["manual_ranges"][0]["node_id"] == "a"
    assert report["inventory_exact"] is False
    assert (
        json.loads((tmp_path / "cache-runtime-deletion.json").read_text())["schema_version"] == "2"
    )


def test_unknown_nas_acceptance_is_not_reassigned(tmp_path: Path, fake_ray: Factory) -> None:
    coordinator = module.CacheDeletionCoordinator(
        node_ids=("a", "b"),
        scope=StorageScope.CLUSTER_SHARED,
        concurrency=2,
        run_id="run-1",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    fake_ray.actors["a"].fail_enqueue = True
    coordinator._dispatch_work(work(tmp_path))
    coordinator._dispatch_work(work(tmp_path))
    report = coordinator.stop_and_report(tmp_path / "cache-runtime-deletion.json")
    assert len(fake_ray.actors["a"].tasks) == 1
    assert not fake_ray.actors["b"].tasks
    assert report["manual_ranges"][0]["reason"] == "enqueue_unconfirmed"


def test_handoff_does_not_call_candidate_expansion_or_rpc_and_overflow_is_manual(
    tmp_path: Path,
    fake_ray: Factory,
) -> None:
    coordinator = module.CacheDeletionCoordinator(
        node_ids=("a",),
        scope=StorageScope.NODE_LOCAL,
        concurrency=1,
        run_id="run-1",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    entered, release = threading.Event(), threading.Event()

    class Candidates:
        def root_for_dataset(self, _dataset):
            return tmp_path

        def for_task(self, _task, _manifest):
            entered.set()
            release.wait(3)
            return work(tmp_path)

    task = SimpleNamespace(task_id="task-1", episode_refs=(1,))
    manifest = SimpleNamespace(dataset_uri="oss://bucket/dataset")
    coordinator.offer_task(Candidates(), task, manifest)
    assert entered.wait(1)
    started = time.monotonic()
    for _ in range(257):
        coordinator.offer_task(Candidates(), task, manifest)
    assert time.monotonic() - started < 0.1
    assert coordinator._queue.qsize() == 256
    assert any(item["reason"] == "dispatch_buffer_full" for item in coordinator._manual.values())
    release.set()
    coordinator.stop_and_report(tmp_path / "cache-runtime-deletion.json")


def test_load_rpc_failure_and_report_write_failure_are_visible(
    tmp_path: Path,
    fake_ray: Factory,
) -> None:
    coordinator = module.CacheDeletionCoordinator(
        node_ids=("a",),
        scope=StorageScope.NODE_LOCAL,
        concurrency=1,
        run_id="run-1",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    fake_ray.actors["a"].load = SimpleNamespace(remote=lambda: Ref(PermissionError("lost node")))
    coordinator._dispatch_work(work(tmp_path))
    report = coordinator.stop_and_report(tmp_path / "cache-runtime-deletion.json")
    assert report["manual_ranges"][0]["node_id"] == "a"
    assert report["manual_ranges"][0]["reason"] == "load_unavailable"
    second = module.CacheDeletionCoordinator(
        node_ids=("a",),
        scope=StorageScope.NODE_LOCAL,
        concurrency=1,
        run_id="run-2",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    with pytest.raises(OSError):
        second.stop_and_report(tmp_path)  # A directory cannot be the report file.
    assert second._stopped


def test_metadata_only_task_is_pruned_without_expansion_and_later_files_are_rechecked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        module, "delete_complete_file", lambda _root, path: (calls.append(path) or 1, 1)
    )
    actor = module._DeletionActorImpl("a", 1, {str(tmp_path): "oss://bucket/dataset"})
    description = CacheDeletionTask(
        str(tmp_path),
        "oss://bucket/dataset",
        "metadata-only",
        ((0, 100000),),
        "data/episode_{episode_index:06d}.parquet",
        None,
        (),
        1000,
    )
    try:
        assert actor.enqueue(description) == "accepted"
        until(lambda: actor.load()["completed_tasks"] == 1)
        assert not calls
        assert actor.load()["candidate_count"] == 0
        (tmp_path / "data").mkdir()
        later = CacheDeletionTask(
            str(tmp_path),
            "oss://bucket/dataset",
            "later",
            ((0, 1),),
            "data/episode_{episode_index:06d}.parquet",
            None,
            (),
            1000,
        )
        assert actor.enqueue(later) == "accepted"
        until(lambda: actor.load()["completed_tasks"] == 2)
        assert calls == ["data/episode_000000.parquet"]
    finally:
        actor.stop()
        for thread in actor._threads:
            thread.join(timeout=2)


def test_slow_load_queries_do_not_block_governance_handoff(
    tmp_path: Path,
    fake_ray: Factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    original_wait = module.ray.wait

    def slow_wait(refs, **kwargs):
        entered.set()
        release.wait(3)
        return original_wait(refs, **kwargs)

    monkeypatch.setattr(module.ray, "wait", slow_wait)
    coordinator = module.CacheDeletionCoordinator(
        node_ids=("a",),
        scope=StorageScope.NODE_LOCAL,
        concurrency=1,
        run_id="run-1",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    description = work(tmp_path)
    candidates = SimpleNamespace(
        root_for_dataset=lambda _dataset: tmp_path, for_task=lambda _task, _manifest: description
    )
    task = SimpleNamespace(task_id="one", episode_refs=(1,))
    manifest = SimpleNamespace(dataset_uri=description.dataset_uri)
    coordinator.offer_task(candidates, task, manifest)
    assert entered.wait(1)
    started = time.monotonic()
    coordinator.offer_task(candidates, task, manifest)
    assert time.monotonic() - started < 0.1
    release.set()
    coordinator.stop_and_report(tmp_path / "cache-runtime-deletion.json")


def test_lost_actor_reports_only_unknown_root_scope(
    tmp_path: Path,
    fake_ray: Factory,
) -> None:
    coordinator = module.CacheDeletionCoordinator(
        node_ids=("a",),
        scope=StorageScope.NODE_LOCAL,
        concurrency=1,
        run_id="run-1",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    fake_ray.actors["a"].stop = SimpleNamespace(remote=lambda: Ref(ConnectionError("node lost")))
    report = coordinator.stop_and_report(
        tmp_path / "cache-runtime-deletion.json",
        roots={str(tmp_path): "oss://bucket/dataset"},
    )
    assert report["actors"][0]["status"] == "unknown"
    assert report["residual_ranges"][0]["stop_confirmed"] is False
    assert report["residual_ranges"][0]["root"] == str(tmp_path)
    assert Path(report["remaining_tasks_file"]).read_text() == ""


def test_one_natural_task_uses_file_quota_and_out_of_order_stop_retains_full_range(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    lock = threading.Lock()
    entered: list[str] = []

    def delete(_root, path):
        with lock:
            entered.append(path)
        if path.endswith("episode_000000.parquet"):
            release.wait(3)
        else:
            time.sleep(0.005)
        return 1, 1

    monkeypatch.setattr(module, "delete_complete_file", delete)
    actor = module._DeletionActorImpl("a", 3, {str(tmp_path): "oss://bucket/dataset"})
    description = work(tmp_path, count=20)
    try:
        assert actor.enqueue(description) == "accepted"
        until(lambda: len(entered) >= 5)
        assert len(actor._threads) == 3
        assert any(path.endswith("episode_000001.parquet") for path in entered)
        stop = actor.stop()
        assert stop["stopped"] is False and stop["active_candidates"] >= 1
        item = actor.snapshot_page(0)["items"][0]
        assert item["index_ranges"] == ((0, 20),)
        assert item["processed_candidates"] > 0
        assert "data/chunk-000/episode_000000.parquet" in item["active_paths"]
        assert item["status"] == "unconfirmed"
        assert item["unclaimed_candidates"] > 0
    finally:
        actor.stop()
        release.set()
        for thread in actor._threads:
            thread.join(timeout=2)
