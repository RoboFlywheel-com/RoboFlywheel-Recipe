"""External-memory Episode accounting for a single Task-stream attempt."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from recipe.common.core.errors import ContractError
from recipe.common.core.models import DatasetManifest
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.pipeline.accounting import ResumeAccounting
from recipe.govern.pipeline.task_plan_store import TaskPlanSource

_CATEGORIES = ("restored", "processed", "failed", "skipped")


class TaskStreamAccounting:
    """Keep diagnostic status mutually exclusive without retaining all UIDs in RAM."""

    def __init__(
        self,
        path: str | Path,
        *,
        total_episodes: int,
        source: TaskPlanSource | None = None,
        durable: bool = True,
    ) -> None:
        if not isinstance(total_episodes, int) or total_episodes < 0:
            raise ValueError("total_episodes must be non-negative")
        if not isinstance(durable, bool):
            raise TypeError("durable must be a boolean")
        self.total_episodes = total_episodes
        self._source = source
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(target)
        self._connection.execute(f"PRAGMA synchronous={'FULL' if durable else 'OFF'}")
        if source is not None:
            if source.collection.episode_count != total_episodes:
                raise ContractError("Task plan count differs from checkpoint accounting")
            self._connection.executescript(
                "PRAGMA cache_size=-2048; PRAGMA temp_store=FILE; "
                "DROP TABLE IF EXISTS task; DROP TABLE IF EXISTS dataset; "
                "DROP TABLE IF EXISTS episode; "
                "CREATE TABLE dataset(id TEXT PRIMARY KEY, payload TEXT NOT NULL); "
                "CREATE TABLE task(id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, "
                "path TEXT NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL, "
                "episode_count INTEGER NOT NULL, category TEXT, "
                "replay_deferred INTEGER NOT NULL DEFAULT 0); "
                "CREATE INDEX task_replay_deferred ON task(replay_deferred) "
                "WHERE replay_deferred=1; "
                "CREATE INDEX task_dataset ON task(dataset_id);"
            )
            self._expected_count = total_episodes
            self._counts = dict.fromkeys(_CATEGORIES, 0)
            for seal in source.collection.datasets:
                self.register_manifest(seal.manifest)
                locations = source.iter_task_locations(seal.manifest)
                try:
                    with self._connection:
                        self._connection.executemany(
                            "INSERT INTO task "
                            "(id,dataset_id,path,offset,length,episode_count,category) "
                            "VALUES (?,?,?,?,?,?,NULL)",
                            (
                                (task_id, seal.manifest.dataset_id, path, offset, length, count)
                                for task_id, path, offset, length, count in locations
                            ),
                        )
                except sqlite3.IntegrityError as error:
                    raise ContractError("Task plan repeats a Task identity") from error
            return
        self._connection.executescript(
            "PRAGMA cache_size=-2048; PRAGMA temp_store=FILE; "
            "DROP TABLE IF EXISTS task; DROP TABLE IF EXISTS dataset; "
            "CREATE TABLE task(id TEXT PRIMARY KEY, "
            "dataset_id TEXT NOT NULL, payload TEXT NOT NULL); "
            "CREATE TABLE dataset(id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        )
        self._connection.execute("DROP TABLE IF EXISTS episode")
        self._connection.execute(
            "CREATE TABLE episode (uid TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, category TEXT)"
        )
        self._connection.execute("CREATE INDEX episode_dataset ON episode(dataset_id)")
        self._connection.execute("CREATE TEMP TABLE incoming_uid (uid TEXT PRIMARY KEY)")
        self._connection.commit()
        self._expected_count = 0
        self._counts = dict.fromkeys(_CATEGORIES, 0)

    def __enter__(self) -> TaskStreamAccounting:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def expect(self, episode_uids: Iterable[str], *, dataset_id: str = "") -> None:
        if self._source is not None:
            raise ContractError("complete-Task accounting uses the frozen plan")
        uids = tuple(episode_uids)
        if any(not isinstance(uid, str) or not uid for uid in uids):
            raise ContractError("expected Episode UIDs must be non-empty strings")
        if len(set(uids)) != len(uids):
            raise ContractError("Task stream repeats an expected Episode UID")
        if self._expected_count + len(uids) > self.total_episodes:
            raise ContractError("Task stream exceeds the expected Episode count")
        try:
            with self._connection:
                self._connection.executemany(
                    "INSERT INTO episode(uid, dataset_id, category) VALUES (?, ?, NULL)",
                    ((uid, dataset_id) for uid in uids),
                )
        except sqlite3.IntegrityError as error:
            raise ContractError("Task stream repeats an expected Episode UID") from error
        self._expected_count += len(uids)

    @property
    def expected_count(self) -> int:
        return self._expected_count

    def account(
        self, category: str, episode_uids: Iterable[str], *, dataset_id: str | None = None
    ) -> int:
        if self._source is not None:
            raise ContractError("complete-Task accounting requires a Task identity")
        if category not in _CATEGORIES:
            raise ValueError(f"invalid Task stream accounting category: {category}")
        uids = tuple(episode_uids)
        if not uids or len(set(uids)) != len(uids):
            raise ContractError("terminal Episode UIDs must be non-empty and unique")
        with self._connection:
            self._connection.execute("DELETE FROM incoming_uid")
            self._connection.executemany(
                "INSERT INTO incoming_uid(uid) VALUES (?)",
                ((uid,) for uid in uids),
            )
            rows = self._connection.execute(
                "SELECT incoming.uid, episode.dataset_id, episode.category "
                "FROM incoming_uid AS incoming "
                "LEFT JOIN episode ON episode.uid=incoming.uid"
            ).fetchall()
            for uid, actual_dataset_id, existing_category in rows:
                if actual_dataset_id is None:
                    raise ContractError(f"terminal Episode UID is outside frozen plan: {uid}")
                if dataset_id is not None and actual_dataset_id != dataset_id:
                    raise ContractError(f"terminal Episode UID crosses Dataset boundary: {uid}")
                if existing_category is not None and existing_category != category:
                    raise ContractError(f"terminal Episode UID has conflicting category: {uid}")
            cursor = self._connection.execute(
                "UPDATE episode SET category=? "
                "WHERE category IS NULL AND uid IN (SELECT uid FROM incoming_uid)",
                (category,),
            )
            added = cursor.rowcount
        self._counts[category] += added
        return added

    def account_task(self, category: str, task_id: str) -> int:
        """Account one complete, plan-validated Task without a second UID ledger."""
        if self._source is None or category not in _CATEGORIES:
            raise ValueError("complete-Task accounting requires a source and valid category")
        row = self._connection.execute(
            "SELECT episode_count,category FROM task WHERE id=?", (task_id,)
        ).fetchone()
        if row is None:
            raise ContractError("Task is outside the frozen plan")
        count, previous = row
        if previous is not None:
            if previous != category:
                raise ContractError("terminal Task has conflicting category")
            return 0
        with self._connection:
            self._connection.execute("UPDATE task SET category=? WHERE id=?", (category, task_id))
        self._counts[category] += count
        return int(count)

    def iter_task_ids(self, dataset_id: str) -> Iterable[str]:
        if self._source is None:
            raise ContractError("Task iteration requires a frozen source")
        yield from (
            row[0]
            for row in self._connection.execute(
                "SELECT id FROM task WHERE dataset_id=? ORDER BY path,offset", (dataset_id,)
            )
        )

    def register_manifest(self, manifest: DatasetManifest) -> None:
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO dataset VALUES (?,?)",
                (manifest.dataset_id, json.dumps(manifest.to_dict())),
            )

    def register_task(self, task: EpisodeRefTask, manifest: DatasetManifest) -> None:
        if self._source is not None:
            raise ContractError("complete Tasks are registered from the frozen plan")
        from recipe.govern.pipeline.task_plan_store import task_to_dict

        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO dataset VALUES (?,?)",
                (manifest.dataset_id, json.dumps(manifest.to_dict())),
            )
            self._connection.execute(
                "INSERT INTO task VALUES (?,?,?)",
                (
                    task.task_id,
                    manifest.dataset_id,
                    json.dumps(task_to_dict(task, manifest=manifest)),
                ),
            )

    def load_manifest(self, dataset_id: str) -> DatasetManifest:
        from recipe.govern.pipeline.task_plan_store import _manifest_from_dict

        row = self._connection.execute(
            "SELECT payload FROM dataset WHERE id=?", (dataset_id,)
        ).fetchone()
        if row is None:
            raise ContractError("Dataset is outside the frozen Task plan")
        return _manifest_from_dict(json.loads(row[0]))

    def load_task(self, task_id: str) -> tuple[EpisodeRefTask, DatasetManifest]:
        if self._source is not None:
            row = self._connection.execute(
                "SELECT dataset_id,path,offset,length,episode_count FROM task WHERE id=?",
                (task_id,),
            ).fetchone()
            if row is None:
                raise ContractError("Task is outside the frozen plan")
            manifest = self.load_manifest(row[0])
            task = self._source.load_task_at(manifest, path=row[1], offset=row[2], length=row[3])
            if task.task_id != task_id or len(task.episode_refs) != row[4]:
                raise ContractError("Task differs from the frozen plan location")
            return task, manifest
        from recipe.govern.pipeline.task_plan_store import _task_from_dict

        row = self._connection.execute(
            "SELECT dataset_id,payload FROM task WHERE id=?", (task_id,)
        ).fetchone()
        if row is None:
            raise ContractError("Task is outside the frozen plan")
        manifest = self.load_manifest(row[0])
        return _task_from_dict(json.loads(row[1]), manifest), manifest

    def snapshot(self) -> ResumeAccounting:
        restored = self._counts["restored"]
        processed = self._counts["processed"]
        failed = self._counts["failed"]
        skipped = self._counts["skipped"]
        return ResumeAccounting(
            total_episodes=self.total_episodes,
            restored_episodes=restored,
            processed_episodes=processed,
            failure_affected_episodes=failed,
            task_skipped_episodes=skipped,
            unresolved_episodes=self.total_episodes - restored - processed - failed - skipped,
        )

    def verify_complete(self) -> ResumeAccounting:
        snapshot = self.snapshot()
        if self.expected_count != self.total_episodes or snapshot.unresolved_episodes:
            raise ContractError(
                "Task stream ended without a complete Episode partition: "
                f"expected={self.expected_count}, total={self.total_episodes}, "
                f"unresolved={snapshot.unresolved_episodes}"
            )
        return snapshot

    def next_deferred_replay(self, *, after_task_id: str | None = None) -> tuple[str, str] | None:
        """Read the next deferred position in one bounded, non-wrapping sweep."""
        row = self._connection.execute(
            "SELECT id,dataset_id FROM task WHERE replay_deferred=1 AND rowid>"
            "COALESCE((SELECT rowid FROM task WHERE id=?),0) ORDER BY rowid LIMIT 1",
            (after_task_id,),
        ).fetchone()
        return None if row is None else (row[0], row[1])

    def replay_admitted(self, task_id: str) -> None:
        with self._connection:
            self._connection.execute("UPDATE task SET replay_deferred=0 WHERE id=?", (task_id,))

    def has_unaccounted_tasks(self, dataset_id: str) -> bool:
        return (
            self._connection.execute(
                "SELECT 1 FROM task WHERE dataset_id=? AND category IS NULL LIMIT 1", (dataset_id,)
            ).fetchone()
            is not None
        )

    def verify_dataset_complete(self, dataset_id: str, *, expected_episodes: int) -> None:
        if self._source is not None:
            statement = (
                "SELECT SUM(episode_count), "
                "SUM(CASE WHEN category IS NOT NULL THEN episode_count ELSE 0 END), "
                "SUM(CASE WHEN category IN ('failed','skipped') THEN episode_count ELSE 0 END) "
                "FROM task WHERE dataset_id=?"
            )
        else:
            statement = (
                "SELECT COUNT(*), SUM(CASE WHEN category IS NOT NULL THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN category IN ('failed', 'skipped') THEN 1 ELSE 0 END) "
                "FROM episode WHERE dataset_id=?"
            )
        row = self._connection.execute(statement, (dataset_id,)).fetchone()
        assert row is not None
        expected, terminal, nonpublishable = (int(value or 0) for value in row)
        if expected != expected_episodes or terminal != expected or nonpublishable:
            raise ContractError(
                "Dataset Task stream is not publishable: "
                f"dataset_id={dataset_id}, expected={expected_episodes}, "
                f"registered={expected}, terminal={terminal}, "
                f"failed_or_skipped={nonpublishable}"
            )
