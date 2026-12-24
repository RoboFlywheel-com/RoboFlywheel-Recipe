import sqlite3
from pathlib import Path

import pytest
from tests.unit.govern.pipeline.test_task_plan_store import _input

from recipe.common.core.errors import ContractError
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.pipeline.task_plan_store import TaskPlanStore


def test_task_accounting_updates_each_terminal_uid_and_deduplicates_replay(
    tmp_path: Path,
) -> None:
    with TaskStreamAccounting(tmp_path / "accounting.sqlite3", total_episodes=3) as state:
        state.expect(("slow", "fast", "late"))
        assert state.account("processed", ("fast",)) == 1
        assert state.snapshot().processed_episodes == 1
        assert state.snapshot().unresolved_episodes == 2
        assert state.account("processed", ("fast",)) == 0
        state.account("restored", ("late",))
        state.account("failed", ("slow",))
        assert state.verify_complete().failure_affected_episodes == 1
        with pytest.raises(ContractError, match="conflicting category"):
            state.account("processed", ("slow",))


def test_task_accounting_rejects_missing_and_unknown_uid(tmp_path: Path) -> None:
    with TaskStreamAccounting(tmp_path / "accounting.sqlite3", total_episodes=2) as state:
        state.expect(("first",), dataset_id="dataset-a")
        with pytest.raises(ContractError, match="outside frozen plan"):
            state.account("processed", ("unknown",))
        with pytest.raises(ContractError, match="crosses Dataset"):
            state.account("processed", ("first",), dataset_id="dataset-b")
        with pytest.raises(ContractError, match="complete Episode partition"):
            state.verify_complete()
        with pytest.raises(ContractError, match="exceeds"):
            state.expect(("second", "third"))
        assert state.expected_count == 1


def test_task_accounting_batches_large_terminal_sets_and_keeps_constant_snapshots(
    tmp_path: Path,
) -> None:
    uids = tuple(f"episode-{index:05d}" for index in range(2_000))
    with TaskStreamAccounting(tmp_path / "accounting.sqlite3", total_episodes=len(uids)) as state:
        state.expect(uids, dataset_id="dataset-a")
        assert state.account("processed", uids, dataset_id="dataset-a") == len(uids)
        assert state.account("processed", uids, dataset_id="dataset-a") == 0
        snapshot = state.verify_complete()
        assert snapshot.processed_episodes == len(uids)
        assert snapshot.unresolved_episodes == 0


def test_dataset_completion_uses_dataset_index(tmp_path: Path) -> None:
    path = tmp_path / "accounting.sqlite3"
    with TaskStreamAccounting(path, total_episodes=2) as state:
        state.expect(("first",), dataset_id="a")
        state.expect(("second",), dataset_id="b")
        state.account("processed", ("first",), dataset_id="a")
        state.verify_dataset_complete("a", expected_episodes=1)
        with sqlite3.connect(path) as db:
            plan = db.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM episode WHERE dataset_id=?", ("a",)
            ).fetchall()
        assert any("SEARCH" in row[3] and "episode_dataset" in row[3] for row in plan)


def test_complete_task_accounting_reuses_plan_and_deduplicates_categories(tmp_path: Path) -> None:
    original = _input()
    source = TaskPlanStore(tmp_path / "plan").prepare(original, memory_budget_bytes=1).source
    path = tmp_path / "accounting.sqlite3"
    with TaskStreamAccounting(path, total_episodes=4, source=source) as state:
        assert state.expected_count == 4
        assert list(state.iter_task_ids(original.manifests[0].dataset_id)) == [
            task.task_id for task in original._tasks
        ]
        for task in original._tasks:
            assert state.load_task(task.task_id) == (task, original.manifests[0])
            assert state.account_task("restored", task.task_id) == 1
            assert state.account_task("restored", task.task_id) == 0
        assert state.verify_complete().restored_episodes == 4
        state.verify_dataset_complete(original.manifests[0].dataset_id, expected_episodes=4)
        with pytest.raises(ContractError, match="conflicting"):
            state.account_task("processed", original._tasks[0].task_id)
        with pytest.raises(ContractError, match="outside"):
            state.account_task("processed", "unknown")
        with sqlite3.connect(path) as db:
            assert (
                db.execute("SELECT name FROM sqlite_master WHERE name='episode'").fetchone() is None
            )
            columns = [row[1] for row in db.execute("PRAGMA table_info(task)")]
            assert "payload" not in columns


def test_complete_task_accounting_rejects_missing_or_nonpublishable_tasks(tmp_path: Path) -> None:
    original = _input(2)
    source = TaskPlanStore(tmp_path / "plan").prepare(original, memory_budget_bytes=0).source
    with TaskStreamAccounting(tmp_path / "state", total_episodes=2, source=source) as state:
        state.account_task("processed", original._tasks[0].task_id)
        with pytest.raises(ContractError, match="publishable"):
            state.verify_dataset_complete(original.manifests[0].dataset_id, expected_episodes=2)
        with pytest.raises(ContractError, match="complete Episode partition"):
            state.verify_complete()
        state.account_task("failed", original._tasks[1].task_id)
        assert state.verify_complete().failure_affected_episodes == 1
        with pytest.raises(ContractError, match="publishable"):
            state.verify_dataset_complete(original.manifests[0].dataset_id, expected_episodes=2)


def test_complete_task_index_does_not_grow_with_uid_count(tmp_path: Path) -> None:
    sizes = []
    for count in (10, 2000):
        original = _input(count)
        original._tasks = (
            EpisodeRefTask.from_refs(task.episode_refs[0] for task in original._tasks),
        )
        root = tmp_path / str(count)
        source = TaskPlanStore(root / "plan").prepare(original, memory_budget_bytes=1).source
        path = root / "accounting.sqlite3"
        with TaskStreamAccounting(path, total_episodes=count, source=source) as state:
            state.account_task("restored", original._tasks[0].task_id)
            assert state.verify_complete().restored_episodes == count
        sizes.append(path.stat().st_size)
    assert sizes[0] == sizes[1]


@pytest.mark.parametrize("durable", [True, False])
def test_attempt_accounting_rebuilds_categories_and_keeps_transaction_rollback(tmp_path, durable):
    original = _input(2)
    source = TaskPlanStore(tmp_path / "plan").prepare(original, memory_budget_bytes=1).source
    first, second = original._tasks
    path = tmp_path / "state.sqlite3"
    with TaskStreamAccounting(path, total_episodes=2, source=source, durable=durable) as state:
        state.account_task("processed", first.task_id)
        state._connection.execute(
            "CREATE TRIGGER reject_accounting BEFORE UPDATE ON task "
            "BEGIN SELECT RAISE(ABORT, 'injected accounting failure'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="injected accounting failure"):
            state.account_task("restored", second.task_id)
        assert state.snapshot().processed_episodes == 1
        assert state.snapshot().restored_episodes == 0
        assert state.snapshot().unresolved_episodes == 1
        state._connection.execute("DROP TRIGGER reject_accounting")
    with TaskStreamAccounting(path, total_episodes=2, source=source, durable=durable) as rebuilt:
        assert rebuilt.snapshot().unresolved_episodes == 2
        for task in original._tasks:
            assert rebuilt.load_task(task.task_id) == (task, original.manifests[0])
            rebuilt.account_task("restored", task.task_id)
        assert rebuilt.verify_complete().restored_episodes == 2
