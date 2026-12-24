from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from tests.unit.govern.pipeline.multipass.test_task_state import _state

from recipe.common.core.errors import DataInvariantError
from recipe.deployment.multipass import MultiPassStorageConfig
from recipe.govern.pipeline.multipass import state_storage
from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage
from recipe.govern.pipeline.multipass.task_state import TaskStateStore


def _storage(tmp_path: Path, *, limit: int | None = None, nas: bool = True) -> TaskStateStorage:
    return TaskStateStorage(
        MultiPassStorageConfig(
            local_root=tmp_path / "local",
            nas_root=tmp_path / "nas-simulation" if nas else None,
            local_max_bytes=limit,
            reserve_free_bytes=0,
            read_batch_rows=2,
        )
    )


def _store(tmp_path: Path, manager: TaskStateStorage, name: str = "dataset") -> TaskStateStore:
    return TaskStateStore(
        tmp_path / "local" / name,
        run_id="run",
        segment="pass1",
        plan_digest=f"plan-{name}",
        storage=manager,
    )


def test_spill_preserves_logical_manifest_and_restores_on_restart(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    expected = (_state(0), _state(1))
    descriptor = store.write("task", task_digest="refs", states=expected)
    manifest = store.commit()
    assert manager.payload_path(store, descriptor) == store.root / descriptor.path
    assert manager.spill(store, "task")
    assert not (store.root / descriptor.path).exists()
    assert manager.payload_path(store, descriptor).is_relative_to(tmp_path / "nas-simulation")
    assert store.descriptor("task") == descriptor
    assert store.validate() == manifest
    assert store.load("task") == expected
    restarted = _store(tmp_path, _storage(tmp_path))
    assert restarted.load("task", task_digest="refs") == expected
    assert restarted.validate() == manifest


def test_single_task_larger_than_local_quota_writes_directly_to_spill(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    assert not (store.root / descriptor.path).exists()
    assert store.load("task") == (_state(0),)
    assert manager._local_bytes == 0


def test_capacity_without_spill_errors_without_a_success_descriptor(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1, nas=False)
    store = _store(tmp_path, manager)
    with pytest.raises(DataInvariantError, match="capacity exhausted"):
        store.write("task", task_digest="refs", states=(_state(0),))
    assert not list(store.root.glob("tasks/*/*.json"))
    assert not list(store.root.glob("tasks/*/*.parquet"))


def test_next_write_spills_cold_committed_task_and_before_admit_releases_quota(
    tmp_path: Path,
) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    first = store.write("first", task_digest="first", states=(_state(0),))
    object.__setattr__(manager.config, "local_max_bytes", first.size_bytes)
    manager.before_admit()
    assert not (store.root / first.path).exists()
    second = store.write("second", task_digest="second", states=(_state(1),))
    assert manager._local_bytes <= first.size_bytes
    assert store.load("first") == (_state(0),)
    assert store.load("second") == (_state(1),)
    assert second.sha256


@pytest.mark.parametrize("boundary", ["copy", "verify", "publish", "publish_location", "release"])
def test_spill_faults_always_leave_a_valid_committed_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    states = (_state(0),)
    store.write("task", task_digest="refs", states=states)
    store.commit()
    with monkeypatch.context() as patch:

        def fail(*args: object, **kwargs: object) -> None:
            raise OSError("injected spill interruption")

        if boundary == "copy":
            patch.setattr(state_storage.shutil, "copyfileobj", fail)
        elif boundary == "verify":
            original = state_storage._verify_payload

            def fail_destination(path: Path, descriptor: object) -> None:
                if path.is_relative_to(tmp_path / "nas-simulation"):
                    raise OSError("injected destination verify interruption")
                original(path, descriptor)

            patch.setattr(state_storage, "_verify_payload", fail_destination)
        elif boundary == "publish":
            original_replace = state_storage.os.replace

            def fail_publish(source: object, target: object) -> None:
                if Path(target).is_relative_to(tmp_path / "nas-simulation"):
                    raise OSError("injected NAS publish interruption")
                original_replace(source, target)

            patch.setattr(state_storage.os, "replace", fail_publish)
        elif boundary == "publish_location":
            patch.setattr(manager, "_publish_location", fail)
        else:
            patch.setattr(manager, "_release_local", fail)
        with pytest.raises(DataInvariantError, match="interruption"):
            manager.spill(store, "task")
    restarted = _store(tmp_path, _storage(tmp_path))
    assert restarted.load("task") == states
    restarted.storage.spill(restarted, "task")
    assert restarted.load("task") == states


def test_read_lease_protects_payload_and_cleanup_is_scoped_and_idempotent(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    first = _store(tmp_path, manager, "first")
    second = _store(tmp_path, manager, "second")
    descriptor = first.write("task", task_digest="refs", states=(_state(0),))
    first.commit()
    second.write("other", task_digest="refs", states=(_state(1),))
    second.commit()
    iterator = first.iter_states("task", batch_rows=1)
    assert next(iterator)[0] == 0
    assert not manager.spill(first, "task")
    with pytest.raises(DataInvariantError, match="in-flight"):
        manager.cleanup_store(first)
    iterator.close()
    assert manager.spill(first, "task")
    spilled = manager.payload_path(first, descriptor)
    manager.cleanup_store(first)
    manager.cleanup_store(first)
    assert not spilled.exists()
    assert first.descriptor("task") == descriptor
    assert (first.root / "manifest.json").is_file()
    assert list(first.root.glob("locations/*/*.json"))
    assert second.load("other") == (_state(1),)


def test_cleanup_failure_is_retryable_without_deleting_control_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    store.commit()
    manager.spill(store, "task")
    path = manager.payload_path(store, descriptor)
    original = Path.unlink
    with monkeypatch.context() as patch:

        def interrupted(self: Path, *args: object, **kwargs: object) -> None:
            if self == path:
                raise OSError("injected cleanup interruption")
            original(self, *args, **kwargs)

        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(DataInvariantError, match="cleanup interruption"):
            manager.cleanup_store(store)
    manager.cleanup_store(store)
    assert not path.exists()
    assert store.descriptor("task") == descriptor


def test_spill_read_is_batched_without_full_task_read_or_local_recopy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=tuple(_state(i) for i in range(9)))
    batches: list[int] = []
    original = pq.ParquetFile.iter_batches

    def observed(self: pq.ParquetFile, *args: object, **kwargs: object):
        for batch in original(self, *args, **kwargs):
            batches.append(batch.num_rows)
            yield batch

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("whole Task read is forbidden")

    monkeypatch.setattr(pq.ParquetFile, "read", forbidden)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", observed)
    assert [position for position, _ in store.iter_states("task")] == list(range(9))
    assert max(batches) <= 2
    assert not (store.root / descriptor.path).exists()


def test_location_tamper_and_same_size_payload_tamper_are_fatal(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    location = next(store.root.glob("locations/*/*.json"))
    payload = location.read_bytes()
    raw = json.loads(payload)
    raw["nas_path"] = "../../unrelated"
    location.write_text(json.dumps(raw))
    with pytest.raises(DataInvariantError, match="location identity"):
        store.load("task")
    location.write_bytes(payload)
    path = manager.payload_path(store, descriptor)
    corrupt = bytearray(path.read_bytes())
    corrupt[len(corrupt) // 2] ^= 1
    path.write_bytes(corrupt)
    with pytest.raises(DataInvariantError, match="content mismatch"):
        store.load("task")


def test_unreachable_spill_does_not_delete_local_unique_copy(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    (tmp_path / "nas-simulation").write_text("not a directory")
    with pytest.raises(DataInvariantError):
        manager.spill(store, "task")
    assert (store.root / descriptor.path).exists()
    assert store.load("task") == (_state(0),)


def test_read_started_during_spill_keeps_local_copy_until_lease_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    original = manager._publish_location
    leases = []

    def acquire_before_publication(
        current_store: TaskStateStore, current_descriptor: object
    ) -> None:
        lease = manager.read_payload(current_store, current_descriptor)
        assert lease.__enter__() == store.root / descriptor.path
        leases.append(lease)
        original(current_store, current_descriptor)

    monkeypatch.setattr(manager, "_publish_location", acquire_before_publication)
    assert manager.spill(store, "task")
    assert (store.root / descriptor.path).exists()
    assert store.load("task") == (_state(0),)
    leases[0].__exit__(None, None, None)
    assert not (store.root / descriptor.path).exists()


def test_cleanup_removes_uncommitted_and_previous_content_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.pipeline.multipass import task_state

    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    first = store.write("task", task_digest="refs", states=(_state(0),))
    first_payload = manager.payload_path(store, first)
    second = store.write("task", task_digest="refs", states=(_state(1),), replace=True)
    assert first.sha256 != second.sha256
    assert first_payload.exists()
    second_payload = manager.payload_path(store, second)
    with monkeypatch.context() as patch:
        original = task_state._write_atomic

        def fail_descriptor(path: Path, payload: bytes) -> None:
            if path.suffix == ".json":
                raise OSError("injected descriptor commit interruption")
            original(path, payload)

        patch.setattr(task_state, "_write_atomic", fail_descriptor)
        with pytest.raises(OSError, match="descriptor commit"):
            store.write("orphan", task_digest="refs", states=(_state(2),))
    assert len(list((tmp_path / "nas-simulation").rglob("*.parquet"))) == 3
    manager.cleanup_store(store)
    assert not first_payload.exists()
    assert not second_payload.exists()
    assert not list((tmp_path / "nas-simulation").rglob("*.parquet"))
    assert store.descriptor("task") == second


def test_corrupt_orphan_is_preserved_with_diagnostic(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    unknown = store.root / "tasks" / "00" / "unknown.parquet"
    unknown.parent.mkdir(parents=True)
    unknown.write_bytes(b"truncated orphan")
    with pytest.raises(DataInvariantError, match="ownership; preserved"):
        manager.cleanup_store(store)
    assert unknown.read_bytes() == b"truncated orphan"


def test_orphan_with_other_store_owner_is_preserved(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    first = _store(tmp_path, manager, "first")
    second = _store(tmp_path, manager, "second")
    descriptor = second.write("other", task_digest="refs", states=(_state(0),))
    foreign = first.root / descriptor.path
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes((second.root / descriptor.path).read_bytes())
    with pytest.raises(DataInvariantError, match="different owner; preserved"):
        manager.cleanup_store(first)
    assert foreign.exists()
    assert second.load("other") == (_state(0),)


def test_residency_statistics_do_not_read_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("statistics must not read payloads")

    monkeypatch.setattr(pq, "ParquetFile", forbidden)
    assert list(manager.iter_payload_stats(store)) == [
        {
            "task_id": "task",
            "row_count": 1,
            "logical_bytes": descriptor.size_bytes,
            "local_bytes": 0,
            "nas_bytes": descriptor.size_bytes,
        }
    ]


def test_direct_nas_writes_do_not_scan_growing_nas_only_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    original = Path.glob

    def reject_residency_scan(self: Path, pattern: object, **kwargs: object):
        if self == store.root and str(pattern).startswith("tasks/"):
            raise AssertionError("direct NAS writes must not scan historical Tasks")
        return original(self, pattern, **kwargs)

    monkeypatch.setattr(Path, "glob", reject_residency_scan)
    for index in range(12):
        manager.before_admit()
        store.write(f"task-{index}", task_digest="refs", states=(_state(index),))
    assert manager._local_bytes == 0
    assert len(list((tmp_path / "nas-simulation").rglob("*.parquet"))) == 12


def test_oversized_task_keeps_existing_hot_local_file_without_useless_spill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    first = store.write("first", task_digest="refs", states=(_state(0),))
    object.__setattr__(manager.config, "local_max_bytes", first.size_bytes + 1)
    large_state = _state(1)
    large_state["metadata_patch"]["set"]["business"]["payload"] = (
        random.Random(7).randbytes(30_000).hex()
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no local eviction can accommodate an oversized Task")

    monkeypatch.setattr(manager, "spill", forbidden)
    second = store.write("second", task_digest="refs", states=(large_state,))
    assert second.size_bytes > manager.config.local_max_bytes
    assert (store.root / first.path).exists()
    assert not (store.root / second.path).exists()
    assert store.load("second") == (large_state,)


def test_no_local_payloads_skip_candidate_scan_when_free_space_is_low(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    monkeypatch.setattr(manager, "_available", lambda additional: False)
    original = Path.glob

    def reject_residency_scan(self: Path, pattern: object, **kwargs: object):
        if self == store.root and str(pattern).startswith("tasks/"):
            raise AssertionError("empty local residency has nothing to evict")
        return original(self, pattern, **kwargs)

    monkeypatch.setattr(Path, "glob", reject_residency_scan)
    for index in range(3):
        store.write(f"task-{index}", task_digest="refs", states=(_state(index),))
    assert manager._local_bytes == 0
    assert store.load("task-2") == (_state(2),)


def test_eviction_only_considers_tasks_with_local_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    for index in range(4):
        task_id = f"nas-only-{index}"
        store.write(task_id, task_digest="refs", states=(_state(index),))
        manager.spill(store, task_id)
    descriptor = store.write("local", task_digest="refs", states=(_state(9),))
    object.__setattr__(manager.config, "local_max_bytes", descriptor.size_bytes)
    calls: list[str] = []
    original = manager.spill

    def record(current: TaskStateStore, task_id: str) -> bool:
        calls.append(task_id)
        return original(current, task_id)

    monkeypatch.setattr(manager, "spill", record)
    manager.before_admit()
    assert calls == ["local"]
    assert manager._local_bytes == 0


@pytest.mark.parametrize("control", [[], {"task_id": []}, {"task_id": ""}])
def test_cleanup_malformed_descriptor_reports_typed_error(tmp_path: Path, control: object) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    path = store.root / "tasks" / "00" / "bad.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(control))
    with pytest.raises(DataInvariantError, match="Task identity"):
        manager.cleanup_store(store)
    assert path.exists()


def test_cleanup_prunes_empty_nas_parents_only_within_own_dataset_scope(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1)
    first = _store(tmp_path, manager, "first")
    second = _store(tmp_path, manager, "second")
    first_descriptor = first.write("first-task", task_digest="refs", states=(_state(0),))
    second_descriptor = second.write("second-task", task_digest="refs", states=(_state(1),))
    first_payload = manager.payload_path(first, first_descriptor)
    second_payload = manager.payload_path(second, second_descriptor)
    nas_root = tmp_path / "nas-simulation"
    first_scope = nas_root / first_payload.relative_to(nas_root).parts[0]
    second_scope = nas_root / second_payload.relative_to(nas_root).parts[0]
    manager.cleanup_store(first)
    manager.cleanup_store(first)
    assert not first_scope.exists()
    assert second_scope.is_dir()
    assert second.load("second-task") == (_state(1),)
    assert nas_root.is_dir()
    assert list(first.root.glob("locations/*/*.json"))
    assert list(first.root.glob("tasks/*/*.json"))


def test_cleanup_keeps_nas_directory_containing_unrelated_file(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    payload = manager.payload_path(store, descriptor)
    unknown = payload.parent / "operator-note.txt"
    unknown.write_text("retain unknown contents")
    manager.cleanup_store(store)
    manager.cleanup_store(store)
    assert not payload.exists()
    assert payload.parent.is_dir()
    assert unknown.read_text() == "retain unknown contents"
    assert (tmp_path / "nas-simulation").is_dir()


def test_cleanup_prunes_orphaned_previous_nas_content_directories(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    first = store.write("task", task_digest="refs", states=(_state(0),))
    first_payload = manager.payload_path(store, first)
    store.write("task", task_digest="refs", states=(_state(1),), replace=True)
    nas_root = tmp_path / "nas-simulation"
    scope = nas_root / first_payload.relative_to(nas_root).parts[0]
    assert len(list(scope.glob("*"))) == 2
    manager.cleanup_store(store)
    manager.cleanup_store(store)
    assert not scope.exists()
    assert nas_root.is_dir()


def test_directory_cleanup_retries_after_orphan_payload_was_already_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    first = store.write("task", task_digest="refs", states=(_state(0),))
    first_payload = manager.payload_path(store, first)
    store.write("task", task_digest="refs", states=(_state(1),), replace=True)
    original = manager._prune_nas_parents
    with monkeypatch.context() as patch:

        def interrupted(current_store: TaskStateStore, payload: Path) -> None:
            if payload == first_payload:
                raise OSError("injected directory cleanup interruption")
            original(current_store, payload)

        patch.setattr(manager, "_prune_nas_parents", interrupted)
        with pytest.raises(DataInvariantError, match="directory cleanup interruption"):
            manager.cleanup_store(store)
    assert not first_payload.exists()
    assert first_payload.parent.exists()
    nas_root = tmp_path / "nas-simulation"
    scope = nas_root / first_payload.relative_to(nas_root).parts[0]
    manager.cleanup_store(store)
    assert not scope.exists()
    assert nas_root.is_dir()


def test_directory_cleanup_preserves_unknown_empty_directories(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=1)
    store = _store(tmp_path, manager)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    payload = manager.payload_path(store, descriptor)
    nas_root = tmp_path / "nas-simulation"
    scope = nas_root / payload.relative_to(nas_root).parts[0]
    unknown = scope / "user-owned-empty"
    unknown.mkdir()
    manager.cleanup_store(store)
    manager.cleanup_store(store)
    assert unknown.is_dir()
    assert nas_root.is_dir()


def test_concurrent_uncommitted_streams_share_local_disk_capacity(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=100)
    store = _store(tmp_path, manager)
    with manager.open_payload(store, "first") as first:
        first.write(b"a" * 80)
        assert manager._pending_local_bytes == 80
        with manager.open_payload(store, "second") as second:
            second.write(b"b" * 80)
            assert not second.local
            assert first.local
            assert manager._pending_local_bytes == 80
            assert manager._local_bytes == 0
        assert manager._pending_local_bytes == 80
    assert manager._pending_local_bytes == 0
    assert not list(store.root.glob("tasks/*/*parquet*"))


def test_replacement_reserves_both_old_file_and_new_temporary(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    first = store.write("task", task_digest="refs", states=(_state(0),))
    object.__setattr__(manager.config, "local_max_bytes", first.size_bytes)
    second = store.write("task", task_digest="refs", states=(_state(1),), replace=True)
    assert manager.payload_path(store, second).is_relative_to(tmp_path / "nas-simulation")
    assert store.load("task") == (_state(1),)
    assert manager._pending_local_bytes == 0
    assert manager._local_bytes == 0


def test_stream_migrates_to_nas_mid_write_and_preserves_bytes(tmp_path: Path) -> None:
    manager = _storage(tmp_path, limit=100)
    store = _store(tmp_path, manager)
    with manager.open_payload(store, "task") as stream:
        stream.write(b"a" * 80)
        assert stream.local
        stream.write(b"b" * 80)
        assert not stream.local
        stream.flush()
        assert stream.path.read_bytes() == b"a" * 80 + b"b" * 80
        assert manager._pending_local_bytes == 0
    assert manager._pending_local_bytes == 0


def test_default_capacity_policy_has_no_fixed_reserve_or_read_batch() -> None:
    config = MultiPassStorageConfig()
    assert config.reserve_free_bytes == 0
    assert config.read_batch_rows is None


def test_cleanup_rejects_a_new_task_stream_before_its_descriptor_exists(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    with manager.open_payload(store, "uncommitted") as stream:
        stream.write(b"partial parquet")
        with pytest.raises(DataInvariantError, match="in-flight write"):
            manager.cleanup_store(store)
        assert stream.path.exists()
    assert manager._pending_local_bytes == 0


def test_restart_counts_uncommitted_temporary_files_in_local_quota(tmp_path: Path) -> None:
    manager = _storage(tmp_path)
    store = _store(tmp_path, manager)
    partial = store.root / "tasks" / "00" / ".orphan.parquet.interrupted"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"uncommitted bytes")
    restarted = _storage(tmp_path)
    _store(tmp_path, restarted)
    assert restarted._local_bytes == partial.stat().st_size
