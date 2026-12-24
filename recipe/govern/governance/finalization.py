"""Disk-backed, replayable Governance rows for bounded finalization."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core.contracts import canonical_text
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.governance.errors import GovernanceCoverageError, GovernanceSchemaError
from recipe.govern.governance.replay_records import PreparedGovernanceRow
from recipe.govern.governance.schema import (
    GovernanceCounts,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceRow,
    _parquet_record,
    governance_arrow_schema,
)

_SQLITE_BATCH_ROW_LIMIT = 10_000
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GovernanceDatasetStats:
    """Compact per-dataset accounting retained outside the row payload."""

    row_count: int
    counts: GovernanceCounts
    payload_size_bytes: int


class GovernanceRowSpool:
    """SQLite-backed canonical row index reusable by Catalog and publication.

    SQLite provides the external sort and uniqueness constraints needed by the
    Driver without retaining a Python list or set proportional to Episode count.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        durable: bool = True,
        read_only: bool = False,
        catalog_projection: Callable[[GovernanceRow], Mapping[str, object]] | None = None,
        on_batch_committed: Callable[[Mapping[str, int]], None] | None = None,
    ) -> None:
        if not isinstance(durable, bool):
            raise TypeError("durable must be a boolean")
        self.path = Path(path)
        self._catalog_projection = catalog_projection
        self._catalog_payload_bytes = 0
        self._on_batch_committed = on_batch_committed
        if read_only:
            self._connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            self._connection.execute("PRAGMA query_only=ON")
            self._has_payload_digest = any(
                column[1] == "payload_digest"
                for column in self._connection.execute("PRAGMA table_info(governance_rows)")
            )
            self._has_context = _has_row_context(self._connection)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.path.exists()
        self._connection = sqlite3.connect(self.path)
        if not existing and not durable:
            # Wide canonical payloads otherwise spill out of 4 KiB index pages.
            # Configure only new scratch files, before WAL fixes the page size.
            self._connection.execute("PRAGMA page_size=32768")
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute(f"PRAGMA synchronous={'FULL' if durable else 'OFF'}")
        if not existing:
            self._connection.executescript(
                """
            CREATE TABLE governance_rows (
                dataset_uri TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                episode_key TEXT NOT NULL,
                episode_uid TEXT NOT NULL,
                episode_state TEXT NOT NULL,
                source_ref_json TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_digest BLOB NOT NULL,
                payload_size_bytes INTEGER NOT NULL,
                PRIMARY KEY (dataset_uri, source_order, episode_uid),
                UNIQUE (dataset_uri, episode_uid),
                UNIQUE (dataset_uri, episode_key)
            ) WITHOUT ROWID;
            CREATE TABLE dataset_row_context (
                dataset_uri TEXT PRIMARY KEY,
                identity_json TEXT NOT NULL,
                descriptor_json TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE catalog_rows (
                dataset_uri TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                episode_uid TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (dataset_uri, source_order, episode_uid)
            ) WITHOUT ROWID;
            CREATE TABLE expected_refs (
                dataset_uri TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                episode_key TEXT NOT NULL,
                episode_uid TEXT NOT NULL,
                source_ref_json TEXT NOT NULL,
                PRIMARY KEY (dataset_uri, episode_uid),
                UNIQUE (dataset_uri, episode_key)
            ) WITHOUT ROWID;
            """
            )
            self._connection.execute("PRAGMA user_version=2")
        elif self._connection.execute("PRAGMA user_version").fetchone() != (2,):
            raise GovernanceSchemaError("Governance spool layout is incompatible")
        self._has_payload_digest = True
        self._has_context = True

    def close(self) -> None:
        self._connection.close()

    def task_input_paths(self, task: EpisodeRefTask) -> tuple[Path, ...]:
        return (self.path,)

    def discard_task_inputs(self, task: EpisodeRefTask) -> None:
        with self._connection:
            for table in ("governance_rows", "catalog_rows", "expected_refs"):
                self._connection.executemany(
                    f"DELETE FROM {table} WHERE dataset_uri=? AND episode_uid=?",
                    ((ref.source_ref.dataset_uri, ref.episode_uid) for ref in task.episode_refs),
                )

    @property
    def catalog_payload_bytes(self) -> int:
        """UTF-8 bytes of projected rows committed through this connection."""
        return self._catalog_payload_bytes

    def __enter__(self) -> GovernanceRowSpool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def append_rows(
        self,
        rows: Iterable[GovernanceRow],
        *,
        dataset_uri: str,
        identity: GovernanceFileIdentity | None = None,
    ) -> int:
        return self.append_batches(((dataset_uri, identity, rows),))

    def append_batches(
        self,
        batches: Iterable[
            tuple[
                str, GovernanceFileIdentity | None, Iterable[GovernanceRow | PreparedGovernanceRow]
            ]
        ],
    ) -> int:
        """Validate and insert several task results in one SQLite transaction."""

        inserted = 0
        payload_bytes_total = 0
        catalog_payload_bytes = 0
        payload_bytes_by_dataset: dict[str, int] = {}
        serialize_seconds = 0.0
        catalog_seconds = 0.0
        sqlite_execute_seconds = 0.0
        started = time.monotonic()
        cpu_started = time.thread_time()
        current_dataset_uri: str | None = None
        parameters: list[tuple[object, ...]] = []
        catalog_parameters: list[tuple[object, ...]] = []
        contexts_seen: set[str] = set()
        statement = """
            INSERT INTO governance_rows(
                dataset_uri, source_order, episode_key, episode_uid,
                episode_state, source_ref_json, payload_json, payload_digest,
                payload_size_bytes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._connection:
                for dataset_uri, identity, rows in batches:
                    current_dataset_uri = dataset_uri
                    for row in rows:
                        if not isinstance(row, (GovernanceRow, PreparedGovernanceRow)):
                            raise GovernanceSchemaError(
                                "Governance spool requires GovernanceRow values"
                            )
                        if row.source_ref.dataset_uri != dataset_uri:
                            raise GovernanceSchemaError(
                                "Governance spool row belongs to another dataset"
                            )
                        if identity is not None and row.identity != identity:
                            raise GovernanceSchemaError(
                                "Governance spool row belongs to another file identity"
                            )
                        if dataset_uri not in contexts_seen:
                            self._ensure_row_context(dataset_uri, row)
                            contexts_seen.add(dataset_uri)
                        serialize_started = time.monotonic()
                        payload = (
                            row.payload_json
                            if isinstance(row, PreparedGovernanceRow)
                            else canonical_text(row.to_file_dict())
                        )
                        payload_bytes = payload.encode("utf-8")
                        payload_digest = hashlib.sha256(payload_bytes).digest()
                        if isinstance(row, PreparedGovernanceRow) and (
                            payload_digest != row.payload_digest
                            or len(payload_bytes) != row.payload_size_bytes
                        ):
                            raise GovernanceSchemaError("prepared replay payload digest differs")
                        source_ref = (
                            row.source_ref_json
                            if isinstance(row, PreparedGovernanceRow)
                            else canonical_text(row.source_ref.to_dict())
                        )
                        serialize_seconds += time.monotonic() - serialize_started
                        catalog_started = time.monotonic()
                        if isinstance(row, PreparedGovernanceRow):
                            catalog_payload = row.catalog_json
                            if (catalog_payload is None) != (self._catalog_projection is None):
                                raise GovernanceSchemaError("prepared replay Catalog scope differs")
                        else:
                            catalog_payload = (
                                canonical_text(dict(self._catalog_projection(row)))
                                if self._catalog_projection is not None
                                else None
                            )
                        catalog_seconds += time.monotonic() - catalog_started
                        payload_bytes_total += len(payload_bytes)
                        payload_bytes_by_dataset[dataset_uri] = payload_bytes_by_dataset.get(
                            dataset_uri, 0
                        ) + len(payload_bytes)
                        parameters.append(
                            (
                                dataset_uri,
                                row.source_ref.source_order,
                                row.source_ref.episode_key,
                                row.episode_uid,
                                row.episode_state.value,
                                source_ref,
                                payload,
                                payload_digest,
                                len(payload_bytes),
                            )
                        )
                        if catalog_payload is not None:
                            catalog_payload_bytes += len(catalog_payload.encode("utf-8"))
                            catalog_parameters.append(
                                (
                                    dataset_uri,
                                    row.source_ref.source_order,
                                    row.episode_uid,
                                    catalog_payload,
                                )
                            )
                        inserted += 1
                        if len(parameters) >= _SQLITE_BATCH_ROW_LIMIT:
                            execute_started = time.monotonic()
                            self._connection.executemany(statement, parameters)
                            if catalog_parameters:
                                self._connection.executemany(
                                    "INSERT INTO catalog_rows VALUES (?, ?, ?, ?)",
                                    catalog_parameters,
                                )
                            sqlite_execute_seconds += time.monotonic() - execute_started
                            parameters.clear()
                            catalog_parameters.clear()
                if parameters:
                    execute_started = time.monotonic()
                    self._connection.executemany(statement, parameters)
                    if catalog_parameters:
                        self._connection.executemany(
                            "INSERT INTO catalog_rows VALUES (?, ?, ?, ?)", catalog_parameters
                        )
                    sqlite_execute_seconds += time.monotonic() - execute_started
        except sqlite3.IntegrityError as error:
            raise GovernanceCoverageError(
                f"duplicate Governance row in dataset {current_dataset_uri!r}"
            ) from error
        self._catalog_payload_bytes += catalog_payload_bytes
        if inserted and self._on_batch_committed is not None:
            self._on_batch_committed(payload_bytes_by_dataset)
        if inserted:
            wal_path = Path(f"{self.path}-wal")
            _LOGGER.info(
                "Governance spool batch last_dataset_uri=%s datasets=%d rows=%d "
                "payload_bytes=%d "
                "serialize_seconds=%.3f catalog_seconds=%.3f sqlite_execute_seconds=%.3f "
                "commit_and_other_seconds=%.3f elapsed_seconds=%.3f cpu_seconds=%.3f "
                "sqlite_bytes=%d wal_bytes=%d",
                current_dataset_uri,
                len(payload_bytes_by_dataset),
                inserted,
                payload_bytes_total,
                serialize_seconds,
                catalog_seconds,
                sqlite_execute_seconds,
                max(
                    0.0,
                    time.monotonic()
                    - started
                    - serialize_seconds
                    - catalog_seconds
                    - sqlite_execute_seconds,
                ),
                time.monotonic() - started,
                time.thread_time() - cpu_started,
                self.path.stat().st_size,
                wal_path.stat().st_size if wal_path.exists() else 0,
                extra={"event": "governance.spool_batch.completed"},
            )
        return inserted

    def _ensure_row_context(
        self, dataset_uri: str, row: GovernanceRow | PreparedGovernanceRow
    ) -> None:
        identity_json = canonical_text(row.identity.to_dict())
        descriptor_json = canonical_text(row.schema_descriptor.to_dict())
        inserted = self._connection.execute(
            """
            INSERT OR IGNORE INTO dataset_row_context(
                dataset_uri, identity_json, descriptor_json
            ) VALUES (?, ?, ?)
            """,
            (dataset_uri, identity_json, descriptor_json),
        )
        if inserted.rowcount:
            return
        existing = self._connection.execute(
            """
            SELECT identity_json, descriptor_json
            FROM dataset_row_context WHERE dataset_uri = ?
            """,
            (dataset_uri,),
        ).fetchone()
        if existing != (identity_json, descriptor_json):
            raise GovernanceSchemaError("Governance spool Dataset identity or schema differs")

    def _row_context(
        self, dataset_uri: str
    ) -> tuple[GovernanceFileIdentity, GovernanceSchemaDescriptor] | None:
        if not self._has_context:
            return None
        raw = self._connection.execute(
            """
            SELECT identity_json, descriptor_json
            FROM dataset_row_context WHERE dataset_uri = ?
            """,
            (dataset_uri,),
        ).fetchone()
        if raw is None:
            if self._connection.execute(
                "SELECT 1 FROM governance_rows WHERE dataset_uri = ? LIMIT 1", (dataset_uri,)
            ).fetchone():
                raise GovernanceSchemaError("Governance spool Dataset row context is missing")
            return None
        return (
            GovernanceFileIdentity.from_dict(json.loads(raw[0])),
            GovernanceSchemaDescriptor.from_dict(json.loads(raw[1])),
        )

    def append_expected_refs(
        self,
        refs: Iterable[EpisodeRef],
        *,
        dataset_uri: str,
    ) -> int:
        inserted = 0
        parameters: list[tuple[object, ...]] = []
        statement = """
            INSERT INTO expected_refs(
                dataset_uri, source_order, episode_key, episode_uid,
                source_ref_json
            ) VALUES (?, ?, ?, ?, ?)
        """
        try:
            with self._connection:
                for ref in refs:
                    if not isinstance(ref, EpisodeRef):
                        raise GovernanceCoverageError("frozen input must contain EpisodeRef values")
                    if ref.source_ref.dataset_uri != dataset_uri:
                        raise GovernanceCoverageError(
                            "frozen input EpisodeRef belongs to another dataset"
                        )
                    parameters.append(
                        (
                            dataset_uri,
                            ref.source_ref.source_order,
                            ref.source_ref.episode_key,
                            ref.episode_uid,
                            canonical_text(ref.source_ref.to_dict()),
                        )
                    )
                    inserted += 1
                    if len(parameters) >= _SQLITE_BATCH_ROW_LIMIT:
                        self._connection.executemany(statement, parameters)
                        parameters.clear()
                if parameters:
                    self._connection.executemany(statement, parameters)
        except sqlite3.IntegrityError as error:
            raise GovernanceCoverageError(
                f"frozen input contains duplicate Episode refs for {dataset_uri!r}"
            ) from error
        return inserted

    def rewrite_dataset_rows(
        self,
        dataset_uri: str,
        transform: Callable[[GovernanceRow], GovernanceRow],
    ) -> int:
        return sum(self.rewrite_dataset_rows_batches(dataset_uri, transform))

    def rewrite_dataset_rows_batches(
        self, dataset_uri: str, transform: Callable[[GovernanceRow], GovernanceRow]
    ) -> Generator[int, None, None]:
        """Commit one bounded rewrite batch per owner-loop step."""

        context = self._row_context(dataset_uri)
        rows = self._connection.execute(
            """
            SELECT episode_uid, payload_json
            FROM governance_rows
            WHERE dataset_uri = ?
            ORDER BY source_order, episode_uid
            """,
            (dataset_uri,),
        )
        while batch := rows.fetchmany(_SQLITE_BATCH_ROW_LIMIT):
            with self._connection:
                updates: list[tuple[object, ...]] = []
                catalog_updates: list[tuple[object, ...]] = []
                for episode_uid, payload_json in batch:
                    original = _decode_row(payload_json, context)
                    row = transform(original)
                    if (
                        row.episode_uid != episode_uid
                        or row.source_ref != original.source_ref
                        or row.identity != original.identity
                        or row.schema_descriptor != original.schema_descriptor
                    ):
                        raise GovernanceSchemaError(
                            "Governance row rewrite must preserve Dataset and source identity"
                        )
                    payload = canonical_text(row.to_file_dict())
                    payload_bytes = payload.encode("utf-8")
                    updates.append(
                        (
                            row.episode_state.value,
                            payload,
                            hashlib.sha256(payload_bytes).digest(),
                            len(payload_bytes),
                            dataset_uri,
                            episode_uid,
                        )
                    )
                    if self._catalog_projection is not None:
                        catalog_updates.append(
                            (
                                canonical_text(dict(self._catalog_projection(row))),
                                dataset_uri,
                                row.source_ref.source_order,
                                episode_uid,
                            )
                        )
                self._connection.executemany(
                    """
                    UPDATE governance_rows
                    SET episode_state = ?, payload_json = ?, payload_digest = ?,
                        payload_size_bytes = ?
                    WHERE dataset_uri = ? AND episode_uid = ?
                    """,
                    updates,
                )
                if catalog_updates:
                    self._connection.executemany(
                        """
                        UPDATE catalog_rows SET payload_json = ?
                        WHERE dataset_uri = ? AND source_order = ? AND episode_uid = ?
                        """,
                        catalog_updates,
                    )
            yield len(updates)

    def validate_coverage(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
    ) -> GovernanceDatasetStats:
        dataset_uri = manifest.dataset_uri
        if identity.dataset_id != manifest.dataset_id or identity.dataset_uri != dataset_uri:
            raise GovernanceCoverageError(
                "Governance file identity differs from the source manifest"
            )
        missing = self._sample_join_mismatch(
            """
            SELECT expected.episode_uid
            FROM expected_refs AS expected
            LEFT JOIN governance_rows AS actual
              ON actual.dataset_uri = expected.dataset_uri
             AND actual.episode_uid = expected.episode_uid
            WHERE expected.dataset_uri = ? AND actual.episode_uid IS NULL
            ORDER BY expected.source_order, expected.episode_uid
            LIMIT 11
            """,
            dataset_uri,
        )
        unexpected = self._sample_join_mismatch(
            """
            SELECT actual.episode_uid
            FROM governance_rows AS actual
            LEFT JOIN expected_refs AS expected
              ON expected.dataset_uri = actual.dataset_uri
             AND expected.episode_uid = actual.episode_uid
            WHERE actual.dataset_uri = ? AND expected.episode_uid IS NULL
            ORDER BY actual.source_order, actual.episode_uid
            LIMIT 11
            """,
            dataset_uri,
        )
        if missing or unexpected:
            raise GovernanceCoverageError(
                "Governance coverage mismatch: "
                f"missing={_format_sample(missing)}, unexpected={_format_sample(unexpected)}"
            )
        source_mismatch = self._connection.execute(
            """
            SELECT actual.episode_uid
            FROM governance_rows AS actual
            JOIN expected_refs AS expected
              ON expected.dataset_uri = actual.dataset_uri
             AND expected.episode_uid = actual.episode_uid
            WHERE actual.dataset_uri = ?
              AND actual.source_ref_json != expected.source_ref_json
            ORDER BY actual.source_order, actual.episode_uid
            LIMIT 1
            """,
            (dataset_uri,),
        ).fetchone()
        if source_mismatch is not None:
            raise GovernanceCoverageError(
                f"Governance source_ref differs for episode {source_mismatch[0]}"
            )
        stats = self.dataset_stats(dataset_uri)
        expected_count = self._connection.execute(
            "SELECT COUNT(*) FROM expected_refs WHERE dataset_uri = ?",
            (dataset_uri,),
        ).fetchone()[0]
        if stats.row_count != expected_count:
            raise GovernanceCoverageError(
                "Governance row count differs from frozen input Episode count"
            )
        if (
            manifest.expected_episode_count is not None
            and stats.row_count != manifest.expected_episode_count
        ):
            raise GovernanceCoverageError(
                "Governance row count differs from manifest expected_episode_count"
            )
        return stats

    def validate_ordered_coverage(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
        expected_episode_refs: Iterable[EpisodeRef],
    ) -> GovernanceDatasetStats:
        """Compare an already sorted row index with the frozen source in one scan."""

        dataset_uri = manifest.dataset_uri
        if identity.dataset_id != manifest.dataset_id or identity.dataset_uri != dataset_uri:
            raise GovernanceCoverageError("Governance file identity differs from source manifest")
        actual = self._connection.execute(
            """
            SELECT source_order, episode_uid, source_ref_json
            FROM governance_rows
            WHERE dataset_uri = ?
            ORDER BY source_order, episode_uid
            """,
            (dataset_uri,),
        )
        previous_order = -1
        expected_count = 0
        compare_started = time.monotonic()
        for ref in expected_episode_refs:
            if not isinstance(ref, EpisodeRef) or ref.source_ref.dataset_uri != dataset_uri:
                raise GovernanceCoverageError("frozen input contains an invalid EpisodeRef")
            order = ref.source_ref.source_order
            if order <= previous_order:
                raise GovernanceCoverageError(
                    "frozen Episode refs must have increasing source_order"
                )
            previous_order = order
            row = actual.fetchone()
            if row is None or row != (
                order,
                ref.episode_uid,
                canonical_text(ref.source_ref.to_dict()),
            ):
                raise GovernanceCoverageError(
                    f"Governance coverage differs from frozen Episode {ref.episode_uid}"
                )
            expected_count += 1
        if actual.fetchone() is not None:
            raise GovernanceCoverageError("Governance rows exceed frozen Episode coverage")
        compare_seconds = time.monotonic() - compare_started
        stats_started = time.monotonic()
        stats = self.dataset_stats(dataset_uri)
        stats_seconds = time.monotonic() - stats_started
        if stats.row_count != expected_count or (
            manifest.expected_episode_count is not None
            and stats.row_count != manifest.expected_episode_count
        ):
            raise GovernanceCoverageError(
                "Governance row count differs from frozen input Episode count"
            )
        _LOGGER.info(
            "Governance coverage validated dataset_uri=%s rows=%d payload_bytes=%d "
            "compare_seconds=%.3f stats_seconds=%.3f",
            dataset_uri,
            stats.row_count,
            stats.payload_size_bytes,
            compare_seconds,
            stats_seconds,
            extra={"event": "governance.coverage.completed"},
        )
        return stats

    def dataset_part_ranges(
        self, dataset_uri: str, *, row_limit: int
    ) -> Iterator[
        tuple[tuple[int, str] | None, tuple[int, str], tuple[int, str], GovernanceDatasetStats]
    ]:
        """Yield keyset ranges covering at most ``row_limit`` canonical rows."""

        if row_limit <= 0:
            raise ValueError("row_limit must be positive")
        after: tuple[int, str] | None = None
        boundary_seconds = 0.0
        stats_seconds = 0.0
        part_count = 0
        while True:
            boundary_started = time.monotonic()
            where, parameters = _after_clause(dataset_uri, after)
            first = self._connection.execute(
                f"""
                SELECT source_order, episode_uid
                FROM governance_rows
                WHERE {where}
                ORDER BY source_order, episode_uid
                LIMIT 1
                """,
                parameters,
            ).fetchone()
            if first is None:
                _LOGGER.info(
                    "Governance part ranges dataset_uri=%s parts=%d "
                    "boundary_seconds=%.3f stats_seconds=%.3f",
                    dataset_uri,
                    part_count,
                    boundary_seconds + time.monotonic() - boundary_started,
                    stats_seconds,
                    extra={"event": "governance.part_ranges.completed"},
                )
                return
            boundary = self._connection.execute(
                f"""
                SELECT source_order, episode_uid
                FROM governance_rows
                WHERE {where}
                ORDER BY source_order, episode_uid
                LIMIT 1 OFFSET ?
                """,
                (*parameters, row_limit - 1),
            ).fetchone()
            if boundary is None:
                boundary = self._connection.execute(
                    f"""
                    SELECT source_order, episode_uid
                    FROM governance_rows
                    WHERE {where}
                    ORDER BY source_order DESC, episode_uid DESC
                    LIMIT 1
                    """,
                    parameters,
                ).fetchone()
            assert boundary is not None
            boundary_seconds += time.monotonic() - boundary_started
            start = (int(first[0]), str(first[1]))
            end = (int(boundary[0]), str(boundary[1]))
            stats_started = time.monotonic()
            stats = self._range_stats(dataset_uri, after=after, end=end)
            stats_seconds += time.monotonic() - stats_started
            part_count += 1
            yield after, start, end, stats
            after = end

    def dataset_rows_range(
        self,
        dataset_uri: str,
        *,
        after: tuple[int, str] | None,
        end: tuple[int, str],
    ) -> Iterator[GovernanceRow]:
        context = self._row_context(dataset_uri)
        after_where, after_parameters = _after_clause(dataset_uri, after)
        cursor = self._connection.execute(
            f"""
            SELECT payload_json
            FROM governance_rows
            WHERE {after_where}
              AND (source_order, episode_uid) <= (?, ?)
            ORDER BY source_order, episode_uid
            """,
            (*after_parameters, *end),
        )
        for (payload,) in cursor:
            yield _decode_row(payload, context)

    def _range_stats(
        self,
        dataset_uri: str,
        *,
        after: tuple[int, str] | None,
        end: tuple[int, str],
    ) -> GovernanceDatasetStats:
        after_where, parameters = _after_clause(dataset_uri, after)
        values = {
            state: (count, size_bytes)
            for state, count, size_bytes in self._connection.execute(
                f"""
                SELECT episode_state, COUNT(*), COALESCE(SUM(payload_size_bytes), 0)
                FROM governance_rows
                WHERE {after_where}
                  AND (source_order, episode_uid) <= (?, ?)
                GROUP BY episode_state
                """,
                (*parameters, *end),
            )
        }
        counts = GovernanceCounts(
            active=values.get(GovernanceEpisodeState.ACTIVE.value, (0, 0))[0],
            filtered=values.get(GovernanceEpisodeState.FILTERED.value, (0, 0))[0],
            failed=values.get(GovernanceEpisodeState.FAILED.value, (0, 0))[0],
            skipped=values.get(GovernanceEpisodeState.SKIPPED.value, (0, 0))[0],
        )
        return GovernanceDatasetStats(
            row_count=counts.total,
            counts=counts,
            payload_size_bytes=sum(size for _, size in values.values()),
        )

    def range_stats(
        self,
        dataset_uri: str,
        *,
        after: tuple[int, str] | None,
        end: tuple[int, str],
    ) -> GovernanceDatasetStats:
        return self._range_stats(dataset_uri, after=after, end=end)

    def source_order_range_complete(self, dataset_uri: str, *, start: int, end: int) -> bool:
        if start < 0 or end < start:
            raise ValueError("invalid source_order range")
        count, distinct_orders, minimum, maximum = self._connection.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT source_order),
                   MIN(source_order), MAX(source_order)
            FROM governance_rows
            WHERE dataset_uri = ? AND source_order BETWEEN ? AND ?
            """,
            (dataset_uri, start, end),
        ).fetchone()
        expected = end - start + 1
        return (count, distinct_orders, minimum, maximum) == (
            expected,
            expected,
            start,
            end,
        )

    def dataset_rows(self, dataset_uri: str) -> Iterator[GovernanceRow]:
        context = self._row_context(dataset_uri)
        cursor = self._connection.execute(
            """
            SELECT payload_json
            FROM governance_rows
            WHERE dataset_uri = ?
            ORDER BY source_order, episode_uid
            """,
            (dataset_uri,),
        )
        for (payload,) in cursor:
            yield _decode_row(payload, context)

    def dataset_records(
        self,
        dataset_uri: str,
        *,
        identity: GovernanceFileIdentity,
        schema_descriptor: GovernanceSchemaDescriptor,
        after: tuple[int, str] | None = None,
        end: tuple[int, str] | None = None,
    ) -> Iterator[dict[str, object]]:
        """Read checked canonical columns without rebuilding already validated rows."""
        context = self._row_context(dataset_uri)
        if context is not None and context != (identity, schema_descriptor):
            raise GovernanceSchemaError("Governance spool Dataset identity or schema differs")
        if after is not None and end is None:
            raise ValueError("record range with after requires end")
        if context is None or not self._has_payload_digest:
            rows = (
                self.dataset_rows(dataset_uri)
                if end is None
                else self.dataset_rows_range(dataset_uri, after=after, end=end)
            )
            for row in rows:
                if row.identity != identity or row.schema_descriptor != schema_descriptor:
                    raise GovernanceSchemaError(
                        "Governance spool Dataset identity or schema differs"
                    )
                yield row.to_file_dict()
            return
        where, parameters = _after_clause(dataset_uri, after)
        if end is not None:
            where += " AND (source_order, episode_uid) <= (?, ?)"
            parameters = (*parameters, *end)
        cursor = self._connection.execute(
            "SELECT payload_json, payload_digest, source_order, episode_uid "
            "FROM governance_rows WHERE " + where + " ORDER BY source_order, episode_uid",
            parameters,
        )
        for payload, digest, order, uid in cursor:
            if hashlib.sha256(payload.encode("utf-8")).digest() != digest:
                raise GovernanceSchemaError("Governance spool row digest differs")
            raw = json.loads(payload)
            if not isinstance(raw, dict):
                raise GovernanceSchemaError("Governance spool payload must be a mapping")
            if (
                raw.get("episode_uid") != uid
                or raw.get("source_order") != order
                or raw.get("dataset_uri") != dataset_uri
                or raw.get("dataset_id") != identity.dataset_id
                or raw.get("run_id") != identity.run_id
            ):
                raise GovernanceSchemaError("Governance spool payload differs from row index")
            yield raw

    def dataset_parquet_batches(
        self,
        dataset_uri: str,
        *,
        identity: GovernanceFileIdentity,
        schema_descriptor: GovernanceSchemaDescriptor,
        after: tuple[int, str] | None = None,
        end: tuple[int, str] | None = None,
        row_batch_size: int = 1024,
    ) -> Iterator[Any]:
        """Decode checked scratch JSON in bounded native batches for Parquet."""
        if type(row_batch_size) is not int or row_batch_size <= 0:
            raise ValueError("row_batch_size must be a positive integer")
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.json as paj

        context = self._row_context(dataset_uri)
        if context is not None and context != (identity, schema_descriptor):
            raise GovernanceSchemaError("Governance spool Dataset identity or schema differs")
        if after is not None and end is None:
            raise ValueError("record range with after requires end")
        schema = governance_arrow_schema(schema_descriptor)
        if context is None or not self._has_payload_digest:
            pending: list[dict[str, object]] = []
            for record in self.dataset_records(
                dataset_uri,
                identity=identity,
                schema_descriptor=schema_descriptor,
                after=after,
                end=end,
            ):
                pending.append(_parquet_record(record))
                if len(pending) == row_batch_size:
                    yield pa.Table.from_pylist(pending, schema=schema)
                    pending.clear()
            if pending:
                yield pa.Table.from_pylist(pending, schema=schema)
            return
        where, parameters = _after_clause(dataset_uri, after)
        if end is not None:
            where += " AND (source_order, episode_uid) <= (?, ?)"
            parameters = (*parameters, *end)
        cursor = self._connection.execute(
            "SELECT payload_json, payload_digest, source_order, episode_uid "
            "FROM governance_rows WHERE " + where + " ORDER BY source_order, episode_uid",
            parameters,
        )

        def decode(payloads: list[bytes], orders: list[int], uids: list[str]) -> Any:
            data = b"\n".join(payloads) + b"\n"
            try:
                table = paj.read_json(
                    pa.BufferReader(data),
                    read_options=paj.ReadOptions(use_threads=False, block_size=len(data)),
                    parse_options=paj.ParseOptions(
                        explicit_schema=schema, unexpected_field_behavior="error"
                    ),
                ).cast(schema, safe=True)
            except pa.ArrowInvalid:
                # Artifact structs need their canonical JSON string columns;
                # the ordinary codec also handles older legal JSON encodings.
                records = [_parquet_record(json.loads(payload)) for payload in payloads]
                table = pa.Table.from_pylist(records, schema=schema)
            for name, value in (
                ("dataset_uri", dataset_uri),
                ("dataset_id", identity.dataset_id),
                ("run_id", identity.run_id),
            ):
                column = table.column(name)
                if column.null_count or pc.all(pc.equal(column, value)).as_py() is not True:
                    raise GovernanceSchemaError("Governance spool payload differs from row index")
            for name, values in (("source_order", orders), ("episode_uid", uids)):
                expected = pa.chunked_array([pa.array(values, type=schema.field(name).type)])
                if not table.column(name).equals(expected):
                    raise GovernanceSchemaError("Governance spool payload differs from row index")
            return table

        payloads: list[bytes] = []
        orders: list[int] = []
        uids: list[str] = []
        size = 0
        for payload, digest, order, uid in cursor:
            encoded = payload.encode("utf-8")
            if hashlib.sha256(encoded).digest() != digest:
                raise GovernanceSchemaError("Governance spool row digest differs")
            if payloads and size + len(encoded) > 8 * 1024**2:
                yield decode(payloads, orders, uids)
                payloads.clear()
                orders.clear()
                uids.clear()
                size = 0
            payloads.append(encoded)
            orders.append(order)
            uids.append(uid)
            size += len(encoded)
            if len(payloads) == row_batch_size or size >= 8 * 1024**2:
                yield decode(payloads, orders, uids)
                payloads.clear()
                orders.clear()
                uids.clear()
                size = 0
        if payloads:
            yield decode(payloads, orders, uids)

    def dataset_row_digests(self, dataset_uri: str) -> Iterator[bytes]:
        return self._row_digests(dataset_uri, after=None, end=None)

    def dataset_row_digests_range(
        self,
        dataset_uri: str,
        *,
        after: tuple[int, str] | None,
        end: tuple[int, str],
    ) -> Iterator[bytes]:
        return self._row_digests(dataset_uri, after=after, end=end)

    def _row_digests(
        self,
        dataset_uri: str,
        *,
        after: tuple[int, str] | None,
        end: tuple[int, str] | None,
    ) -> Iterator[bytes]:
        after_where, parameters = _after_clause(dataset_uri, after)
        column = (
            "payload_digest" if self._has_context and self._has_payload_digest else "payload_json"
        )
        end_where = ""
        if end is not None:
            end_where = "AND (source_order, episode_uid) <= (?, ?)"
            parameters = (*parameters, *end)
        cursor = self._connection.execute(
            f"""
            SELECT {column}
            FROM governance_rows
            WHERE {after_where} {end_where}
            ORDER BY source_order, episode_uid
            """,
            parameters,
        )
        for (value,) in cursor:
            if self._has_context and self._has_payload_digest:
                yield value
            else:
                yield governance_row_digest(_decode_row(value, None))

    @staticmethod
    def persisted_dataset_catalog_rows(
        path: str | Path, dataset_uri: str
    ) -> Iterator[Mapping[str, object]]:
        """Read the thin projection created alongside final Governance rows."""

        connection = sqlite3.connect(Path(path))
        try:
            connection.execute("PRAGMA query_only=ON")
            cursor = connection.execute(
                """
                SELECT payload_json
                FROM catalog_rows
                WHERE dataset_uri = ?
                ORDER BY source_order, episode_uid
                """,
                (dataset_uri,),
            )
            for (payload,) in cursor:
                if payload is None:
                    raise GovernanceSchemaError("Governance spool has no Catalog projection")
                raw = json.loads(payload)
                if not isinstance(raw, dict):
                    raise GovernanceSchemaError("Catalog spool payload must be a mapping")
                yield raw
        finally:
            connection.close()

    @staticmethod
    def persisted_dataset_rows(path: str | Path, dataset_uri: str) -> Iterator[GovernanceRow]:
        """Read canonical rows through a caller-thread-owned SQLite connection."""

        with GovernanceRowSpool(path, read_only=True) as spool:
            yield from spool.dataset_rows(dataset_uri)

    def all_rows(self) -> Iterator[GovernanceRow]:
        cursor = self._connection.execute(
            """
            SELECT dataset_uri, payload_json
            FROM governance_rows
            ORDER BY dataset_uri, source_order, episode_uid
            """
        )
        previous_dataset_uri: str | None = None
        context: tuple[GovernanceFileIdentity, GovernanceSchemaDescriptor] | None = None
        for dataset_uri, payload in cursor:
            if dataset_uri != previous_dataset_uri:
                context = self._row_context(dataset_uri)
                previous_dataset_uri = dataset_uri
            yield _decode_row(payload, context)

    def dataset_stats(self, dataset_uri: str) -> GovernanceDatasetStats:
        values = {
            state: (count, size_bytes)
            for state, count, size_bytes in self._connection.execute(
                """
                SELECT episode_state, COUNT(*), COALESCE(SUM(payload_size_bytes), 0)
                FROM governance_rows
                WHERE dataset_uri = ?
                GROUP BY episode_state
                """,
                (dataset_uri,),
            )
        }
        counts = GovernanceCounts(
            active=values.get(GovernanceEpisodeState.ACTIVE.value, (0, 0))[0],
            filtered=values.get(GovernanceEpisodeState.FILTERED.value, (0, 0))[0],
            failed=values.get(GovernanceEpisodeState.FAILED.value, (0, 0))[0],
            skipped=values.get(GovernanceEpisodeState.SKIPPED.value, (0, 0))[0],
        )
        return GovernanceDatasetStats(
            row_count=counts.total,
            counts=counts,
            payload_size_bytes=sum(size for _, size in values.values()),
        )

    def _sample_join_mismatch(self, query: str, dataset_uri: str) -> tuple[str, ...]:
        return tuple(row[0] for row in self._connection.execute(query, (dataset_uri,)))


def governance_row_digest(row: GovernanceRow) -> bytes:
    """Digest canonical row columns; Dataset identity and schema live in spool context."""

    return hashlib.sha256(canonical_text(row.to_file_dict()).encode("utf-8")).digest()


def _has_row_context(connection: sqlite3.Connection) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dataset_row_context'"
        ).fetchone()
        is not None
    )


def _decode_row(
    payload: str,
    context: tuple[GovernanceFileIdentity, GovernanceSchemaDescriptor] | None,
) -> GovernanceRow:
    raw = json.loads(payload)
    if not isinstance(raw, dict):
        raise GovernanceSchemaError("Governance spool payload must be a mapping")
    if context is None:
        return GovernanceRow.from_dict(raw)
    return GovernanceRow.from_file_dict(raw, identity=context[0], schema_descriptor=context[1])


def _format_sample(values: tuple[str, ...]) -> list[str]:
    if len(values) <= 10:
        return list(values)
    return [*values[:10], "..."]


def _after_clause(
    dataset_uri: str, after: tuple[int, str] | None
) -> tuple[str, tuple[object, ...]]:
    if after is None:
        return "dataset_uri = ?", (dataset_uri,)
    return (
        "dataset_uri = ? AND (source_order, episode_uid) > (?, ?)",
        (dataset_uri, *after),
    )
