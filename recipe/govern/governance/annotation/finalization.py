"""Disk-backed annotation derivations and canonical rows for bounded finalization."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, cast

from recipe.common.core.contracts import canonical_text
from recipe.common.core.models import DatasetManifest
from recipe.govern.governance.annotation.errors import AnnotationSchemaError
from recipe.govern.governance.annotation.materialization import (
    AnnotationCounts,
    AnnotationFileSummary,
    AnnotationRow,
    _verify_parquet_records,
    _write_parquet_records,
    rows_from_derivations,
)
from recipe.govern.governance.annotation.models import EpisodeDerivation
from recipe.govern.governance.replay_records import PreparedTaskReplay

AnnotationSortKey: TypeAlias = tuple[int, str, str, str, str, int, str]
_SQLITE_BATCH_ROW_LIMIT = 10_000


@dataclass(frozen=True, slots=True)
class AnnotationDatasetStats:
    """Compact accounting retained outside annotation row payloads."""

    row_count: int
    counts: AnnotationCounts
    payload_size_bytes: int


class AnnotationDerivationSpool:
    """SQLite-backed multi-dataset derivation spool used by Runtime finalization."""

    def __init__(self, path: str | Path, *, durable: bool = True) -> None:
        if not isinstance(durable, bool):
            raise TypeError("durable must be a boolean")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        # Dataset publication reads committed rows while other Datasets keep arriving.
        if self._connection.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
            self._connection.close()
            raise AnnotationSchemaError("annotation derivation spool requires SQLite WAL mode")
        self._connection.execute(f"PRAGMA synchronous={'FULL' if durable else 'OFF'}")
        self._connection.executescript(
            """
            CREATE TABLE derivations (
                dataset_uri TEXT NOT NULL,
                parent_episode_index INTEGER NOT NULL,
                parent_episode_uid TEXT NOT NULL,
                producer_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (dataset_uri, parent_episode_uid, producer_name)
            ) WITHOUT ROWID;
            CREATE INDEX derivations_order
                ON derivations(
                    dataset_uri, parent_episode_index, parent_episode_uid, producer_name
                );
            """
        )
        self.batch_transaction_count = 0

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> AnnotationDerivationSpool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def append(self, derivations: Iterable[EpisodeDerivation]) -> int:
        inserted = 0
        parameters: list[tuple[object, ...]] = []
        statement = """
            INSERT INTO derivations(
                dataset_uri, parent_episode_index, parent_episode_uid,
                producer_name, payload_json
            ) VALUES (?, ?, ?, ?, ?)
        """
        try:
            with self._connection:
                for derivation in derivations:
                    if not isinstance(derivation, EpisodeDerivation):
                        raise TypeError("derivations must contain EpisodeDerivation values")
                    parameters.append(
                        (
                            derivation.dataset_uri,
                            derivation.parent_episode_index,
                            derivation.parent_episode_uid,
                            derivation.producer.name,
                            canonical_text(derivation.to_dict()),
                        )
                    )
                    inserted += 1
                    if len(parameters) >= _SQLITE_BATCH_ROW_LIMIT:
                        self._connection.executemany(statement, parameters)
                        parameters.clear()
                if parameters:
                    self._connection.executemany(statement, parameters)
        except sqlite3.IntegrityError as error:
            raise AnnotationSchemaError(
                "duplicate annotation result for one parent and producer is not allowed"
            ) from error
        if inserted:
            self.batch_transaction_count += 1
        return inserted

    def dataset_uris(self) -> tuple[str, ...]:
        return tuple(
            str(row[0])
            for row in self._connection.execute(
                "SELECT DISTINCT dataset_uri FROM derivations ORDER BY dataset_uri"
            )
        )

    def dataset_derivations(self, dataset_uri: str) -> Iterator[EpisodeDerivation]:
        cursor = self._connection.execute(
            """
            SELECT payload_json
            FROM derivations
            WHERE dataset_uri = ?
            ORDER BY parent_episode_index, parent_episode_uid, producer_name
            """,
            (dataset_uri,),
        )
        for (payload,) in cursor:
            raw = json.loads(payload)
            if not isinstance(raw, dict):
                raise AnnotationSchemaError("annotation derivation spool payload must be a mapping")
            try:
                yield EpisodeDerivation.from_dict(raw)
            except (TypeError, ValueError) as error:
                raise AnnotationSchemaError(
                    "annotation derivation spool payload violates the derivation schema"
                ) from error

    @staticmethod
    def persisted_dataset_derivations(
        path: str | Path,
        dataset_uri: str,
    ) -> Iterator[EpisodeDerivation]:
        """Stream one committed Dataset from a caller-thread-owned read connection."""

        connection = sqlite3.connect(Path(path))
        try:
            connection.execute("PRAGMA query_only=ON")
            cursor = connection.execute(
                """
                SELECT payload_json
                FROM derivations
                WHERE dataset_uri = ?
                ORDER BY parent_episode_index, parent_episode_uid, producer_name
                """,
                (dataset_uri,),
            )
            for (payload,) in cursor:
                raw = json.loads(payload)
                if not isinstance(raw, dict):
                    raise AnnotationSchemaError(
                        "annotation derivation spool payload must be a mapping"
                    )
                try:
                    yield EpisodeDerivation.from_dict(raw)
                except (TypeError, ValueError) as error:
                    raise AnnotationSchemaError(
                        "annotation derivation spool payload violates the derivation schema"
                    ) from error
        finally:
            connection.close()

    @staticmethod
    def persisted_dataset_exists(path: str | Path, dataset_uri: str) -> bool:
        """Return whether a persisted spool has any derivation for one Dataset."""

        connection = sqlite3.connect(Path(path))
        try:
            connection.execute("PRAGMA query_only=ON")
            return (
                connection.execute(
                    "SELECT 1 FROM derivations WHERE dataset_uri = ? LIMIT 1",
                    (dataset_uri,),
                ).fetchone()
                is not None
            )
        finally:
            connection.close()


class AnnotationRowSpool:
    """SQLite-backed canonical annotation rows with external sort and accounting."""

    _ORDER_COLUMNS = (
        "parent_episode_index, parent_episode_uid, producer_name, producer_version, "
        "producer_parameters_sha256, derivation_sort_order, child_sort_key"
    )

    def __init__(
        self,
        path: str | Path,
        *,
        durable: bool = True,
        read_only_dataset_id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.prepared_transaction_count = 0
        self.derivation_transaction_count = 0
        if read_only_dataset_id is not None:
            self._connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            self._connection.execute("PRAGMA query_only=ON")
            datasets = self._connection.execute(
                "SELECT DISTINCT dataset_id FROM annotation_results "
                "UNION SELECT DISTINCT dataset_id FROM annotation_rows"
            ).fetchall()
            if datasets != [(read_only_dataset_id,)]:
                self._connection.close()
                raise AnnotationSchemaError("prepared annotation spool Dataset differs")
            columns = {
                column[1]
                for column in self._connection.execute("PRAGMA table_info(annotation_rows)")
            }
            if (
                "row_json" in columns
                and self._connection.execute(
                    "SELECT 1 FROM annotation_rows WHERE row_json != file_json LIMIT 1"
                ).fetchone()
                is not None
            ):
                self._connection.close()
                raise AnnotationSchemaError("legacy annotation spool payload copies differ")
            self._dataset_id: str | None = read_only_dataset_id
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        if not durable:
            self._connection.execute("PRAGMA page_size=16384")
        self._connection.execute("PRAGMA journal_mode=DELETE")
        self._connection.execute(f"PRAGMA synchronous={'FULL' if durable else 'OFF'}")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS annotation_results (
                dataset_id TEXT NOT NULL,
                parent_episode_uid TEXT NOT NULL,
                producer_name TEXT NOT NULL,
                is_empty INTEGER NOT NULL CHECK (is_empty IN (0, 1)),
                child_count INTEGER NOT NULL CHECK (child_count >= 0),
                PRIMARY KEY (dataset_id, parent_episode_uid, producer_name)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS annotation_rows (
                dataset_id TEXT NOT NULL,
                parent_episode_index INTEGER NOT NULL,
                parent_episode_uid TEXT NOT NULL,
                producer_name TEXT NOT NULL,
                producer_version TEXT NOT NULL,
                producer_parameters_sha256 TEXT NOT NULL,
                derivation_sort_order INTEGER NOT NULL,
                child_sort_key TEXT NOT NULL,
                file_json TEXT NOT NULL,
                payload_size_bytes INTEGER NOT NULL,
                PRIMARY KEY (
                    dataset_id, parent_episode_uid, producer_name, child_sort_key
                )
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS annotation_rows_order
                ON annotation_rows(
                    parent_episode_index, parent_episode_uid, producer_name,
                    producer_version, producer_parameters_sha256,
                    derivation_sort_order, child_sort_key
                );
            """
        )
        self._connection.execute("PRAGMA user_version=1")
        dataset = self._connection.execute(
            "SELECT dataset_id FROM annotation_results UNION ALL "
            "SELECT dataset_id FROM annotation_rows LIMIT 1"
        ).fetchone()
        self._dataset_id = dataset[0] if dataset is not None else None

    def discard_parents(self, parent_uids: Iterable[str]) -> None:
        uids = tuple(parent_uids)
        with self._connection:
            for table in ("annotation_results", "annotation_rows"):
                self._connection.executemany(
                    f"DELETE FROM {table} WHERE dataset_id=? AND parent_episode_uid=?",
                    ((self._dataset_id, uid) for uid in uids),
                )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> AnnotationRowSpool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def append_derivations(
        self,
        manifest: DatasetManifest,
        derivations: Iterable[EpisodeDerivation],
    ) -> int:
        if not isinstance(manifest, DatasetManifest):
            raise TypeError("manifest must be a DatasetManifest")
        self._bind_dataset(manifest.dataset_id)
        inserted = 0
        try:
            with self._connection:
                for derivation in derivations:
                    rows = rows_from_derivations(manifest, (derivation,))
                    is_empty = not derivation.result.children
                    self._connection.execute(
                        """
                        INSERT INTO annotation_results(
                            dataset_id, parent_episode_uid, producer_name,
                            is_empty, child_count
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            manifest.dataset_id,
                            derivation.parent_episode_uid,
                            derivation.producer.name,
                            int(is_empty),
                            len(derivation.result.children),
                        ),
                    )
                    for row in rows:
                        self._insert_row(row)
                        inserted += 1
        except sqlite3.IntegrityError as error:
            raise AnnotationSchemaError(
                "duplicate annotation result or row identity is not allowed"
            ) from error
        if inserted:
            self.derivation_transaction_count += 1
        return inserted

    def append_rows(self, rows: Iterable[AnnotationRow]) -> int:
        """Append already validated rows, primarily for materialization contract tests."""

        inserted = 0
        try:
            with self._connection:
                for row in rows:
                    if not isinstance(row, AnnotationRow):
                        raise TypeError("rows must contain AnnotationRow values")
                    self._bind_dataset(row.dataset_id)
                    self._insert_row(row)
                    inserted += 1
        except sqlite3.IntegrityError as error:
            raise AnnotationSchemaError(
                "duplicate annotation row identity is not allowed"
            ) from error
        return inserted

    def append_prepared(self, result: PreparedTaskReplay) -> int:
        """Insert records validated and encoded by a read-only Task decoder."""
        return self.append_prepared_many((result,))

    def append_prepared_many(self, results: Iterable[PreparedTaskReplay]) -> int:
        """Commit one admitted, bounded ingestion group atomically."""
        pending = tuple(results)
        for result in pending:
            self._validate_prepared(result)
        try:
            with self._connection:
                for result in pending:
                    self._connection.executemany(
                        "INSERT INTO annotation_results VALUES (?, ?, ?, ?, ?)",
                        result.annotation_results,
                    )
                    self._connection.executemany(
                        "INSERT INTO annotation_rows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            (*row[:8], row.file_json, row.payload_size_bytes)
                            for row in result.annotation_rows
                        ),
                    )
        except sqlite3.IntegrityError as error:
            raise AnnotationSchemaError("duplicate prepared annotation result or row") from error
        if pending:
            self.prepared_transaction_count += 1
        return sum(len(result.annotation_rows) for result in pending)

    def _validate_prepared(self, result: PreparedTaskReplay) -> None:
        self._bind_dataset(result.identity.dataset_id)
        parents = {row.episode_uid for row in result.rows}
        markers = {
            (item.parent_episode_uid, item.producer_name): item
            for item in result.annotation_results
        }
        if len(markers) != len(result.annotation_results):
            raise AnnotationSchemaError("duplicate prepared annotation result")
        actual_counts: dict[tuple[str, str], int] = {}
        for row in result.annotation_rows:
            key = row.parent_episode_uid, row.producer_name
            if (
                row.dataset_id != self._dataset_id
                or key not in markers
                or row.parent_episode_uid not in parents
                or row.row_json != row.file_json
                or row.payload_size_bytes != len(row.file_json.encode("utf-8"))
            ):
                raise AnnotationSchemaError("prepared annotation row scope or size differs")
            actual_counts[key] = actual_counts.get(key, 0) + 1
        for key, marker in markers.items():
            if (
                marker.dataset_id != self._dataset_id
                or marker.parent_episode_uid not in parents
                or marker.is_empty != int(marker.child_count == 0)
                or actual_counts.get(key, 0) != max(1, marker.child_count)
            ):
                raise AnnotationSchemaError("prepared annotation result coverage differs")

    def rows(self) -> Iterator[AnnotationRow]:
        cursor = self._connection.execute(
            f"SELECT file_json FROM annotation_rows ORDER BY {self._ORDER_COLUMNS}"
        )
        yield from _rows_from_cursor(cursor)

    def write_verified_parquet(self, path: Path, *, expected: AnnotationFileSummary) -> None:
        """Reuse canonical input recorded only after row/derivation validation."""
        _write_parquet_records(path, self._file_records())
        _verify_parquet_records(path, self._file_records(), expected)

    def _file_records(self) -> Iterator[dict[str, object]]:
        cursor = self._connection.execute(
            f"SELECT file_json FROM annotation_rows ORDER BY {self._ORDER_COLUMNS}"
        )
        for (payload,) in cursor:
            raw = json.loads(payload)
            if not isinstance(raw, dict):
                raise AnnotationSchemaError("annotation row spool payload must be a mapping")
            yield raw

    def rows_range(
        self,
        *,
        after: AnnotationSortKey | None,
        end: AnnotationSortKey,
    ) -> Iterator[AnnotationRow]:
        where, parameters = _after_clause(after)
        cursor = self._connection.execute(
            f"""
            SELECT file_json
            FROM annotation_rows
            WHERE {where}
              AND ({self._ORDER_COLUMNS}) <= (?, ?, ?, ?, ?, ?, ?)
            ORDER BY {self._ORDER_COLUMNS}
            """,
            (*parameters, *end),
        )
        yield from _rows_from_cursor(cursor)

    def part_ranges(
        self, *, row_limit: int
    ) -> Iterator[tuple[AnnotationSortKey | None, AnnotationSortKey, AnnotationSortKey, int]]:
        if not isinstance(row_limit, int) or isinstance(row_limit, bool) or row_limit <= 0:
            raise ValueError("row_limit must be a positive integer")
        after: AnnotationSortKey | None = None
        while True:
            where, parameters = _after_clause(after)
            first = self._connection.execute(
                f"""
                SELECT {self._ORDER_COLUMNS}
                FROM annotation_rows
                WHERE {where}
                ORDER BY {self._ORDER_COLUMNS}
                LIMIT 1
                """,
                parameters,
            ).fetchone()
            if first is None:
                return
            boundary = self._connection.execute(
                f"""
                SELECT {self._ORDER_COLUMNS}
                FROM annotation_rows
                WHERE {where}
                ORDER BY {self._ORDER_COLUMNS}
                LIMIT 1 OFFSET ?
                """,
                (*parameters, row_limit - 1),
            ).fetchone()
            if boundary is None:
                boundary = self._connection.execute(
                    f"""
                    SELECT {self._ORDER_COLUMNS}
                    FROM annotation_rows
                    WHERE {where}
                    ORDER BY
                        parent_episode_index DESC, parent_episode_uid DESC,
                        producer_name DESC, producer_version DESC,
                        producer_parameters_sha256 DESC, derivation_sort_order DESC,
                        child_sort_key DESC
                    LIMIT 1
                    """,
                    parameters,
                ).fetchone()
            assert boundary is not None
            start = _sort_key(first)
            end = _sort_key(boundary)
            row_count = int(
                self._connection.execute(
                    f"""
                    SELECT COUNT(*) FROM annotation_rows
                    WHERE {where}
                      AND ({self._ORDER_COLUMNS}) <= (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (*parameters, *end),
                ).fetchone()[0]
            )
            yield after, start, end, row_count
            after = end

    def stats(self) -> AnnotationDatasetStats:
        row_count, payload_size = self._connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(payload_size_bytes), 0) FROM annotation_rows"
        ).fetchone()
        result_count, non_empty_count, empty_count, child_count = self._connection.execute(
            """
            SELECT COUNT(*),
                   COALESCE(SUM(CASE WHEN is_empty = 0 THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN is_empty = 1 THEN 1 ELSE 0 END), 0),
                   COALESCE(SUM(child_count), 0)
            FROM annotation_results
            """
        ).fetchone()
        if int(result_count) == 0 and int(row_count) > 0:
            from recipe.govern.governance.annotation.materialization import (
                summarize_annotation_rows,
            )

            counts = summarize_annotation_rows(self.rows()).counts
        else:
            counts = AnnotationCounts(
                derivation_result_count=int(result_count),
                non_empty_result_count=int(non_empty_count),
                empty_result_count=int(empty_count),
                child_row_count=int(child_count),
                annotation_row_count=int(row_count),
            )
        return AnnotationDatasetStats(
            row_count=int(row_count),
            counts=counts,
            payload_size_bytes=int(payload_size),
        )

    def _bind_dataset(self, dataset_id: str) -> None:
        if self._dataset_id is None:
            self._dataset_id = dataset_id
        elif self._dataset_id != dataset_id:
            raise AnnotationSchemaError("one annotation spool may contain only one dataset_id")

    def _insert_row(self, row: AnnotationRow) -> None:
        file_json = canonical_text(row.to_file_dict())
        self._connection.execute(
            """
            INSERT INTO annotation_rows(
                dataset_id, parent_episode_index, parent_episode_uid,
                producer_name, producer_version, producer_parameters_sha256,
                derivation_sort_order, child_sort_key, file_json,
                payload_size_bytes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.dataset_id,
                row.parent_episode_index,
                row.parent_episode_uid,
                row.producer.name,
                row.producer.version,
                row.producer.parameters_sha256,
                -1 if row.derivation_order is None else row.derivation_order,
                "" if row.child_key is None else row.child_key,
                file_json,
                len(file_json.encode("utf-8")),
            ),
        )


def _rows_from_cursor(cursor: sqlite3.Cursor) -> Iterator[AnnotationRow]:
    for (payload,) in cursor:
        raw = json.loads(payload)
        if not isinstance(raw, dict):
            raise AnnotationSchemaError("annotation row spool payload must be a mapping")
        yield AnnotationRow.from_file_dict(raw)


def _after_clause(after: AnnotationSortKey | None) -> tuple[str, tuple[object, ...]]:
    if after is None:
        return "1 = 1", ()
    return (
        "(parent_episode_index, parent_episode_uid, producer_name, producer_version, "
        "producer_parameters_sha256, derivation_sort_order, child_sort_key) "
        "> (?, ?, ?, ?, ?, ?, ?)",
        cast(tuple[object, ...], after),
    )


def _sort_key(raw: tuple[object, ...]) -> AnnotationSortKey:
    parent_episode_index = raw[0]
    derivation_sort_order = raw[5]
    if not isinstance(parent_episode_index, int) or isinstance(parent_episode_index, bool):
        raise AnnotationSchemaError("annotation spool parent_episode_index must be an integer")
    if not isinstance(derivation_sort_order, int) or isinstance(derivation_sort_order, bool):
        raise AnnotationSchemaError("annotation spool derivation sort order must be an integer")
    return (
        parent_episode_index,
        str(raw[1]),
        str(raw[2]),
        str(raw[3]),
        str(raw[4]),
        derivation_sort_order,
        str(raw[6]),
    )
