"""Disk-backed Dataset publication inputs and result enrichment."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Collection, ItemsView, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

from recipe.common.core.dataset_outputs import (
    DatasetOutputValue,
    DerivedArtifactRecord,
    EpisodePublicationResult,
)
from recipe.common.core.errors import DataInvariantError
from recipe.govern.stages.writers.governance import GovernanceTaskResult


def _encode(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


class _DatasetOutputs(Mapping[str, tuple[DatasetOutputValue, ...]]):
    def __init__(self, connection: sqlite3.Connection, dataset_uri: str) -> None:
        self._connection = connection
        self._dataset_uri = dataset_uri

    def __getitem__(self, episode_uid: str) -> tuple[DatasetOutputValue, ...]:
        row = self._connection.execute(
            "SELECT payload FROM outputs WHERE dataset_uri=? AND episode_uid=?",
            (self._dataset_uri, episode_uid),
        ).fetchone()
        if row is None:
            raise KeyError(episode_uid)
        return tuple(DatasetOutputValue.from_dict(item) for item in json.loads(row[0]))

    def __iter__(self) -> Iterator[str]:
        for (uid,) in self._connection.execute(
            "SELECT episode_uid FROM outputs WHERE dataset_uri=? ORDER BY episode_uid",
            (self._dataset_uri,),
        ):
            yield str(uid)

    def __len__(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM outputs WHERE dataset_uri=?", (self._dataset_uri,)
        ).fetchone()
        assert row is not None
        return int(row[0])

    def items(self) -> ItemsView[str, tuple[DatasetOutputValue, ...]]:
        return _DatasetOutputItems(self)


class _DatasetOutputItems(ItemsView[str, tuple[DatasetOutputValue, ...]]):
    def __init__(self, outputs: _DatasetOutputs) -> None:
        super().__init__(outputs)
        self._outputs = outputs

    def __iter__(self) -> Iterator[tuple[str, tuple[DatasetOutputValue, ...]]]:
        outputs = self._outputs
        for uid, payload in outputs._connection.execute(
            "SELECT episode_uid, payload FROM outputs WHERE dataset_uri=? ORDER BY episode_uid",
            (outputs._dataset_uri,),
        ):
            yield (
                str(uid),
                tuple(DatasetOutputValue.from_dict(item) for item in json.loads(payload)),
            )


class _FailedEpisodes(Collection[str]):
    def __init__(self, connection: sqlite3.Connection, dataset_uri: str) -> None:
        self._connection = connection
        self._dataset_uri = dataset_uri

    def __contains__(self, uid: object) -> bool:
        return (
            self._connection.execute(
                "SELECT 1 FROM failed WHERE dataset_uri=? AND episode_uid=?",
                (self._dataset_uri, uid),
            ).fetchone()
            is not None
        )

    def __iter__(self) -> Iterator[str]:
        for (uid,) in self._connection.execute(
            "SELECT episode_uid FROM failed WHERE dataset_uri=?", (self._dataset_uri,)
        ):
            yield str(uid)

    def __len__(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM failed WHERE dataset_uri=?", (self._dataset_uri,)
        ).fetchone()
        assert row is not None
        return int(row[0])


class DatasetPublicationIndex:
    """Keep Task results and per-Episode publication inputs off the Driver heap."""

    def __init__(self, scratch_root: Path, *, path: Path | None = None) -> None:
        self._directory = (
            tempfile.TemporaryDirectory(prefix=".dataset-publication-", dir=scratch_root)
            if path is None
            else None
        )
        if path is None:
            assert self._directory is not None
            path = Path(self._directory.name) / "index.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._durable = self._directory is None
        self._connection = sqlite3.connect(path)
        self._connection.execute(f"PRAGMA journal_mode={'WAL' if self._durable else 'MEMORY'}")
        self._connection.execute(f"PRAGMA synchronous={'FULL' if self._durable else 'OFF'}")
        self._connection.executescript(
            "CREATE TABLE IF NOT EXISTS results (ordinal INTEGER PRIMARY KEY, task_id TEXT UNIQUE, "
            "dataset_uri TEXT, payload TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS outputs (dataset_uri TEXT NOT NULL, episode_uid "
            "TEXT NOT NULL, "
            "payload TEXT NOT NULL, PRIMARY KEY(dataset_uri, episode_uid));"
            "CREATE TABLE IF NOT EXISTS failed (dataset_uri TEXT NOT NULL, episode_uid "
            "TEXT NOT NULL, "
            "PRIMARY KEY(dataset_uri, episode_uid));"
            "CREATE TABLE IF NOT EXISTS publications (dataset_uri TEXT NOT NULL, "
            "episode_uid TEXT NOT NULL, "
            "payload TEXT NOT NULL, PRIMARY KEY(dataset_uri, episode_uid));"
            "CREATE TABLE IF NOT EXISTS derived (episode_uid TEXT NOT NULL, ordinal "
            "INTEGER PRIMARY KEY, "
            "payload TEXT NOT NULL);"
            "CREATE INDEX IF NOT EXISTS derived_uid ON derived(episode_uid);"
        )
        # Enrichment is derived from the durable original Task inputs each attempt.
        self._connection.execute("DELETE FROM derived")
        self._connection.execute("PRAGMA user_version=1")
        self._connection.commit()
        self._count = 0
        self._closed = False

    def append(self, result: GovernanceTaskResult) -> None:
        committed = {
            item.episode_uid for item in result.publication_results if item.status == "committed"
        }
        if committed and result.dataset_outputs:
            # The finalizer uses committed receipts, media lineage and fallback facts.
            remaining = (
                (
                    uid,
                    tuple(
                        output
                        for output in outputs
                        if uid not in committed or output.is_media or output.fallback is not None
                    ),
                )
                for uid, outputs in result.dataset_outputs
            )
            result = replace(
                result,
                dataset_outputs=tuple((uid, outputs) for uid, outputs in remaining if outputs),
            )
        self._connection.execute(
            "INSERT INTO results(task_id,dataset_uri,payload) VALUES (?,?,?)",
            (result.task_id, result.dataset_uri, _encode(result.to_dict())),
        )
        for row in result.rows:
            if row.episode_state.value == "failed":
                self._connection.execute(
                    "INSERT OR IGNORE INTO failed VALUES (?, ?)",
                    (result.dataset_uri, row.episode_uid),
                )
        try:
            self._connection.executemany(
                "INSERT INTO outputs VALUES (?, ?, ?)",
                (
                    (result.dataset_uri, uid, _encode([item.to_dict() for item in outputs]))
                    for uid, outputs in result.dataset_outputs
                ),
            )
        except sqlite3.IntegrityError as error:
            raise DataInvariantError("duplicate Dataset runtime outputs for Episode") from error
        try:
            self._connection.executemany(
                "INSERT INTO publications VALUES (?, ?, ?)",
                (
                    (result.dataset_uri, item.episode_uid, _encode(item.to_dict()))
                    for item in result.publication_results
                ),
            )
        except sqlite3.IntegrityError as error:
            raise DataInvariantError("duplicate Episode publication result") from error
        self._count += 1
        if self._durable or self._count % 256 == 0:
            self._connection.commit()

    def discard_task_inputs(self, task_id: str, dataset_uri: str, uids: Collection[str]) -> None:
        with self._connection:
            self._connection.execute("DELETE FROM results WHERE task_id=?", (task_id,))
            for table in ("outputs", "failed", "publications"):
                self._connection.executemany(
                    f"DELETE FROM {table} WHERE dataset_uri=? AND episode_uid=?",
                    ((dataset_uri, uid) for uid in uids),
                )

    def outputs(self, dataset_uri: str) -> Mapping[str, tuple[DatasetOutputValue, ...]]:
        return _DatasetOutputs(self._connection, dataset_uri)

    def failed(self, dataset_uri: str) -> Collection[str]:
        return _FailedEpisodes(self._connection, dataset_uri)

    def publication(self, dataset_uri: str, episode_uid: str) -> EpisodePublicationResult:
        row = self._connection.execute(
            "SELECT payload FROM publications WHERE dataset_uri=? AND episode_uid=?",
            (dataset_uri, episode_uid),
        ).fetchone()
        if row is None:
            raise DataInvariantError(f"Episode publication result is missing: {episode_uid}")
        return EpisodePublicationResult.from_dict(json.loads(row[0]))

    def add_derived(self, records: Collection[tuple[str, DerivedArtifactRecord]]) -> None:
        self._connection.executemany(
            "INSERT INTO derived(episode_uid, payload) VALUES (?, ?)",
            ((uid, _encode(record.to_dict())) for uid, record in records),
        )
        self._connection.commit()

    def iter_results(self, dataset_uri: str | None = None) -> Iterator[GovernanceTaskResult]:
        self._connection.commit()
        if dataset_uri is None:
            rows = self._connection.execute("SELECT payload FROM results ORDER BY ordinal")
        else:
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS result_dataset ON results(dataset_uri,ordinal)"
            )
            rows = self._connection.execute(
                "SELECT payload FROM results WHERE dataset_uri=? ORDER BY ordinal", (dataset_uri,)
            )
        for (payload,) in rows:
            yield GovernanceTaskResult.from_dict(cast(Mapping[str, object], json.loads(payload)))

    def iter_enriched_results(self) -> Iterator[GovernanceTaskResult]:
        try:
            self._connection.commit()
            for (payload,) in self._connection.execute(
                "SELECT payload FROM results ORDER BY ordinal"
            ):
                result = GovernanceTaskResult.from_dict(
                    cast(Mapping[str, object], json.loads(payload))
                )
                derived: list[tuple[str, DerivedArtifactRecord]] = []
                uids = result.episode_uids
                for start in range(0, len(uids), 900):
                    batch = uids[start : start + 900]
                    placeholders = ",".join("?" for _ in batch)
                    derived.extend(
                        (str(uid), DerivedArtifactRecord.from_dict(json.loads(raw)))
                        for uid, raw in self._connection.execute(
                            "SELECT episode_uid, payload FROM derived "
                            f"WHERE episode_uid IN ({placeholders}) ORDER BY ordinal",
                            batch,
                        )
                    )
                yield result.with_derived_artifacts(derived)
        finally:
            self.close()

    def close(self) -> None:
        if not self._closed:
            self._connection.close()
            if self._directory is not None:
                self._directory.cleanup()
            self._closed = True
