"""Rebuildable, bounded-cache ownership for multi-pass terminal results."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from recipe.common.core.errors import ContractError


class TaskOwnershipIndex:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(
            "PRAGMA cache_size=-2048; PRAGMA temp_store=FILE; DROP TABLE IF EXISTS owner; "
            "CREATE TABLE owner(id TEXT PRIMARY KEY, task_id TEXT NOT NULL, payload TEXT NOT NULL);"
            "CREATE INDEX owner_task ON owner(task_id);"
        )

    def register(self, identity: str, *, task_id: str, payload: object) -> None:
        try:
            with self._db:
                self._db.execute(
                    "INSERT INTO owner VALUES (?,?,?)", (identity, task_id, json.dumps(payload))
                )
        except sqlite3.IntegrityError as error:
            raise ContractError("frozen plan repeats a Task ownership identity") from error

    def get(self, identity: str) -> object:
        row = self._db.execute("SELECT payload FROM owner WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ContractError("terminal result has no admitted Task owner")
        return json.loads(row[0])

    def remove_task(self, task_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM owner WHERE task_id=?", (task_id,))

    def clear(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM owner")

    def verify_complete(self) -> None:
        if self._db.execute("SELECT 1 FROM owner LIMIT 1").fetchone():
            raise ContractError("Task stream ended with unreceived planned results")

    def close(self) -> None:
        self._db.close()
