"""Rebuildable narrow index and deletable Governance row segments."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from recipe.common.core.contracts import canonical_text
from recipe.common.core.layout import import_root
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.governance.errors import GovernanceCoverageError, GovernanceSchemaError
from recipe.govern.governance.finalization import GovernanceDatasetStats, GovernanceRowSpool
from recipe.govern.governance.replay_records import PreparedGovernanceRow
from recipe.govern.governance.schema import (
    GovernanceCounts,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceRow,
)
from recipe.govern.governance.sqlite_inputs import input_file_identity

_SMALL_DATASETS_PER_SEGMENT = 128
_SMALL_SEGMENT_MAX_ROWS = 10_000
_MAX_COMPRESSED_CONTRIBUTION_BYTES = 512 * 1024 * 1024
_PARALLEL_VERIFY_MIN_ROWS = 2 * 65_536
_LOGGER = logging.getLogger(__name__)


class _ContributionTooLarge(GovernanceCoverageError):
    """Retry scratch compression without changing the accepted size boundary."""


def _read_contribution_identity(
    index_path: Path, path: Path, dataset_uri: str, start: int, end: int
) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    read_uri = f"{index_path.resolve().as_uri()}?mode=ro"
    try:
        with closing(sqlite3.connect(read_uri, uri=True)) as reader:
            keys = reader.execute(
                "SELECT source_order, episode_uid FROM row_index "
                "WHERE dataset_uri = ? AND source_order BETWEEN ? AND ? "
                "ORDER BY source_order, episode_uid",
                (dataset_uri, start, end),
            )
            with gzip.open(path, "rb") as stream:
                for line in stream:
                    order, uid, payload = json.loads(line)
                    if (
                        (order, uid) != keys.fetchone()
                        or order != start + count
                        or not isinstance(payload, dict)
                    ):
                        raise GovernanceCoverageError(
                            "Catalog contribution differs from thin row index"
                        )
                    digest.update(line)
                    count += 1
            if keys.fetchone() is not None:
                raise GovernanceCoverageError("Catalog contribution row index has extra rows")
    except (FileNotFoundError, PermissionError):
        raise
    except (OSError, EOFError, ValueError, TypeError) as error:
        raise GovernanceCoverageError("Catalog contribution file is invalid") from error
    if count != end - start + 1:
        raise GovernanceCoverageError("Catalog contribution file has incomplete coverage")
    return count, digest.hexdigest()


def _read_frozen_contribution_identity(
    index_path: Path, path: Path, dataset_uri: str, start: int, end: int
) -> tuple[int, str]:
    """Recheck registered bytes; the caller must compare the frozen SHA.

    Prepare and recovery retain full semantic reads. A matching registered SHA
    proves the payload is identical to that earlier fully verified content.
    """
    digest = hashlib.sha256()
    count = 0
    read_uri = f"{index_path.resolve().as_uri()}?mode=ro"
    try:
        with closing(sqlite3.connect(read_uri, uri=True)) as reader:
            keys = reader.execute(
                "SELECT source_order, episode_uid FROM row_index "
                "WHERE dataset_uri = ? AND source_order BETWEEN ? AND ? "
                "ORDER BY source_order, episode_uid",
                (dataset_uri, start, end),
            )
            with gzip.open(path, "rb") as stream:
                for line in stream:
                    key = keys.fetchone()
                    if key is None or key[0] != start + count:
                        raise GovernanceCoverageError(
                            "Catalog contribution differs from thin row index"
                        )
                    prefix = f"[{key[0]},{canonical_text(key[1])},".encode()
                    if not line.startswith(prefix):
                        # Older legal JSON may use whitespace or other encodings.
                        return _read_contribution_identity(
                            index_path, path, dataset_uri, start, end
                        )
                    digest.update(line)
                    count += 1
            if keys.fetchone() is not None:
                raise GovernanceCoverageError("Catalog contribution row index has extra rows")
    except (FileNotFoundError, PermissionError):
        raise
    except (OSError, EOFError, ValueError, TypeError) as error:
        raise GovernanceCoverageError("Catalog contribution file is invalid") from error
    if count != end - start + 1:
        raise GovernanceCoverageError("Catalog contribution file has incomplete coverage")
    return count, digest.hexdigest()


def _verify_contribution_in_worker(
    index_path: Path, path: Path, dataset_uri: str, start: int, end: int
) -> tuple[int, str]:
    if not path.is_file():
        raise FileNotFoundError(f"required Catalog contribution is missing: {path}")
    if end - start + 1 < _PARALLEL_VERIFY_MIN_ROWS:
        return _read_frozen_contribution_identity(index_path, path, dataset_uri, start, end)
    # A dedicated module avoids multiprocessing.spawn re-executing a user's
    # top-level recipe.run() call. Use this interpreter and this source tree.
    source_root = import_root()
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(source_root), environment.get("PYTHONPATH", ""))
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.govern.governance._contribution_verify_worker",
            str(index_path.resolve()),
            str(path.resolve()),
            dataset_uri,
            str(start),
            str(end),
        ],
        cwd=source_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise GovernanceCoverageError(
            f"Catalog contribution validation process failed ({completed.returncode}): "
            f"{completed.stderr[-4096:]}"
        )
    try:
        result = json.loads(completed.stdout)
    except ValueError as error:
        raise GovernanceCoverageError("Catalog contribution validation reply is invalid") from error
    if (
        not isinstance(result, dict)
        or set(result) != {"count", "digest"}
        or type(result["count"]) is not int
        or result["count"] < 0
        or not isinstance(result["digest"], str)
        or len(result["digest"]) != 64
        or any(character not in "0123456789abcdef" for character in result["digest"])
    ):
        raise GovernanceCoverageError("Catalog contribution validation reply is invalid")
    return result["count"], result["digest"]


@dataclass(frozen=True)
class PreparedContribution:
    """A read-back verified range; only the spool owner registers it."""

    dataset_uri: str
    start: int
    end: int
    identity: GovernanceFileIdentity
    ordinal: int
    count: int
    schema_digest: str
    content_digest: str


class SegmentedGovernanceSpool:
    """Keep wide rows in removable SQLite files and all coverage keys in one narrow DB.

    Wide segments are attempt scratch reclaimed after publication. The narrow
    index (``row_index``), verified ``contributions``, and the
    ``published_datasets`` ledger may be reused by a later attempt of the same
    run: :meth:`reconcile` keeps settled Datasets and discards everything else
    so the committed result shards only rebuild what was never finished.
    """

    def __init__(
        self,
        root: Path,
        *,
        manifests: Mapping[str, DatasetManifest],
        identities: Mapping[str, GovernanceFileIdentity],
        ordinals: Mapping[str, int],
        part_row_limit: int,
        split_large_parts: bool,
        catalog_projection: Callable[[GovernanceRow], Mapping[str, object]] | None,
        on_batch_committed: Callable[[Mapping[str, int]], None] | None = None,
        retain_inputs: bool = False,
        require_existing_index: bool = False,
        requires_input_file: Callable[[str, Path], bool] | None = None,
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._retain_inputs = retain_inputs
        self._requires_input_file = requires_input_file
        if require_existing_index:
            input_file_identity(root / "index.sqlite3", expected_version=0)
        self._contributions_root = root / "contributions"
        self._contributions_root.mkdir(exist_ok=True)
        self.path = root / "index.sqlite3"
        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS row_index (
                dataset_uri TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                episode_key TEXT NOT NULL,
                episode_uid TEXT NOT NULL,
                source_ref_json TEXT NOT NULL,
                episode_state TEXT NOT NULL,
                PRIMARY KEY (dataset_uri, episode_uid),
                UNIQUE (dataset_uri, episode_key),
                UNIQUE (dataset_uri, source_order)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS catalog_rows (
                dataset_uri TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                episode_uid TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (dataset_uri, source_order, episode_uid)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS contributions (
                dataset_uri TEXT NOT NULL,
                start_order INTEGER NOT NULL,
                end_order INTEGER NOT NULL,
                run_id TEXT NOT NULL,
                source_fingerprint TEXT NOT NULL,
                plan_fingerprint TEXT NOT NULL,
                dataset_ordinal INTEGER NOT NULL,
                row_count INTEGER NOT NULL,
                schema_digest TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                PRIMARY KEY (dataset_uri, start_order, end_order)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS published_datasets (
                dataset_uri TEXT PRIMARY KEY
            ) WITHOUT ROWID;
            """
        )
        columns = {
            row[1] for row in self._connection.execute("PRAGMA table_info(published_datasets)")
        }
        if "completion_json" not in columns:
            self._connection.execute(
                "ALTER TABLE published_datasets ADD COLUMN completion_json TEXT"
            )
            self._connection.commit()
        # The unique source_order index already supplies each Dataset's frozen order.
        self._connection.execute("DROP INDEX IF EXISTS row_index_order")
        self._manifests = manifests
        self._identities = identities
        self._run_id = next(iter(identities.values())).run_id if identities else "empty-collection"
        self._ordinals = ordinals
        self._part_row_limit = part_row_limit
        self._split_large_parts = split_large_parts
        self._catalog_projection = catalog_projection
        self._on_batch_committed = on_batch_committed
        self._group_members: dict[int, int] = defaultdict(int)
        self._group_published: dict[int, int] = defaultdict(int)
        self._small_group_by_uri: dict[str, int] = {}
        self._segment_sizes: dict[Path, tuple[int, int]] = {}
        self._peak_segment_bytes = 0
        self._peak_wal_bytes = 0
        self._peak_total_bytes = 0
        self._reclaimed_bytes = 0
        self._catalog_payload_bytes = 0
        self._last_sample_log = 0.0
        group = 0
        group_rows = 0
        group_members = 0
        for dataset_uri, _ in sorted(ordinals.items(), key=lambda item: item[1]):
            if not self._is_small(dataset_uri):
                if group_members:
                    group += 1
                    group_rows = 0
                    group_members = 0
                continue
            count = int(self._manifests[dataset_uri].expected_episode_count or 0)
            if group_members and (
                group_members >= _SMALL_DATASETS_PER_SEGMENT
                or group_rows + count > _SMALL_SEGMENT_MAX_ROWS
            ):
                group += 1
                group_rows = 0
                group_members = 0
            self._small_group_by_uri[dataset_uri] = group
            self._group_members[group] += 1
            group_rows += count
            group_members += 1
        self._reload_group_published()
        self._reload_segment_sizes()

    def _reload_group_published(self) -> None:
        self._group_published = defaultdict(int)
        for (dataset_uri,) in self._connection.execute(
            "SELECT dataset_uri FROM published_datasets"
        ):
            group = self._small_group_by_uri.get(dataset_uri)
            if group is not None:
                self._group_published[group] += 1

    def _reload_segment_sizes(self) -> None:
        self._segment_sizes = {
            candidate: self._file_sizes(candidate)
            for candidate in self.root.glob("*.sqlite3")
            if candidate != self.path
        }

    def _is_small(self, dataset_uri: str) -> bool:
        return int(self._manifests[dataset_uri].expected_episode_count or 0) <= min(
            self._part_row_limit, _SMALL_SEGMENT_MAX_ROWS
        )

    def segment_path(self, dataset_uri: str, part_index: int = 0) -> Path:
        manifest = self._manifests[dataset_uri]
        if self._is_small(dataset_uri):
            return self.root / f"small-{self._small_group_by_uri[dataset_uri]:08d}.sqlite3"
        if self._split_large_parts and manifest.format_name == "lerobot_v21":
            return self.root / f"part-{manifest.dataset_id}-{part_index:08d}.sqlite3"
        return self.root / f"dataset-{manifest.dataset_id}.sqlite3"

    def append_batches(
        self,
        batches: Iterable[
            tuple[
                str, GovernanceFileIdentity | None, Iterable[GovernanceRow | PreparedGovernanceRow]
            ]
        ],
    ) -> int:
        started = time.monotonic()
        cpu_started = time.thread_time()
        by_segment: dict[
            Path, list[tuple[str, GovernanceFileIdentity, GovernanceRow | PreparedGovernanceRow]]
        ] = defaultdict(list)
        index_rows: list[tuple[object, ...]] = []
        checked_parts: set[tuple[str, int]] = set()
        for dataset_uri, identity, rows in batches:
            expected_identity = self._identities[dataset_uri]
            if identity is not None and identity != expected_identity:
                raise GovernanceSchemaError("Governance segment Dataset identity differs")
            for row in rows:
                if row.source_ref.dataset_uri != dataset_uri or row.identity != expected_identity:
                    raise GovernanceSchemaError("Governance segment row identity differs")
                part_index = row.source_ref.source_order // self._part_row_limit
                path = self.segment_path(dataset_uri, part_index)
                key = dataset_uri, part_index
                if key not in checked_parts:
                    if self._retain_inputs and not path.exists():
                        members = (
                            tuple(
                                uri
                                for uri, group in self._small_group_by_uri.items()
                                if group == self._small_group_by_uri[dataset_uri]
                            )
                            if self._is_small(dataset_uri)
                            else (dataset_uri,)
                        )
                        for uri in members:
                            bounds = (
                                (0, int(self._manifests[uri].expected_episode_count or 0))
                                if self._is_small(uri)
                                else (
                                    part_index * self._part_row_limit,
                                    (part_index + 1) * self._part_row_limit,
                                )
                            )
                            if self._connection.execute(
                                "SELECT 1 FROM row_index WHERE dataset_uri=? "
                                "AND source_order>=? AND source_order<? LIMIT 1",
                                (uri, *bounds),
                            ).fetchone() is not None and (
                                self._requires_input_file is None
                                or self._requires_input_file(uri, path)
                            ):
                                raise FileNotFoundError(
                                    f"required Governance input segment is missing: {path}"
                                )
                    if not path.exists() and self._contribution_exists(dataset_uri, part_index):
                        raise GovernanceCoverageError(
                            "cannot append to a reclaimed Governance segment"
                        )
                    checked_parts.add(key)
                by_segment[path].append((dataset_uri, expected_identity, row))
                index_rows.append(
                    (
                        dataset_uri,
                        row.source_ref.source_order,
                        row.source_ref.episode_key,
                        row.episode_uid,
                        row.source_ref_json
                        if isinstance(row, PreparedGovernanceRow)
                        else canonical_text(row.source_ref.to_dict()),
                        row.episode_state.value,
                    )
                )
        routing_seconds = time.monotonic() - started
        segment_open_seconds = segment_close_seconds = segment_append_seconds = 0.0
        for path, values in by_segment.items():
            opening = time.monotonic()
            with GovernanceRowSpool(
                path,
                durable=self._retain_inputs,
                catalog_projection=self._catalog_projection,
                on_batch_committed=self._on_batch_committed,
            ) as segment:
                opened = time.monotonic()
                segment_open_seconds += opened - opening
                segment.append_batches(
                    (dataset_uri, identity, (row,)) for dataset_uri, identity, row in values
                )
                segment_append_seconds += time.monotonic() - opened
                self._catalog_payload_bytes += segment.catalog_payload_bytes
                self._segment_sizes[path] = self._file_sizes(path)
                self._sample_storage()
                closing = time.monotonic()
            segment_close_seconds += time.monotonic() - closing
            self._segment_sizes[path] = self._file_sizes(path)
        index_started = time.monotonic()
        try:
            with self._connection:
                executing = time.monotonic()
                self._connection.executemany(
                    "INSERT INTO row_index VALUES (?, ?, ?, ?, ?, ?)", index_rows
                )
                index_execute_seconds = time.monotonic() - executing
        except sqlite3.IntegrityError as error:
            raise GovernanceCoverageError("duplicate Governance row or source_order") from error
        self._sample_storage()
        _LOGGER.info(
            "Governance segmented spool batch run_id=%s rows=%d segments=%d "
            "routing_seconds=%.3f segment_open_seconds=%.3f segment_append_seconds=%.3f "
            "segment_close_seconds=%.3f index_execute_seconds=%.3f "
            "index_commit_and_other_seconds=%.3f elapsed_seconds=%.3f cpu_seconds=%.3f",
            self._run_id,
            len(index_rows),
            len(by_segment),
            routing_seconds,
            segment_open_seconds,
            segment_append_seconds,
            segment_close_seconds,
            index_execute_seconds,
            max(0.0, time.monotonic() - index_started - index_execute_seconds),
            time.monotonic() - started,
            time.thread_time() - cpu_started,
            extra={"event": "governance.segmented_spool_batch.completed"},
        )
        return len(index_rows)

    @staticmethod
    def _file_sizes(path: Path) -> tuple[int, int]:
        database = path.stat().st_size if path.exists() else 0
        wal = Path(f"{path}-wal")
        return database, wal.stat().st_size if wal.exists() else 0

    def _sample_storage(self) -> None:
        segment_bytes = sum(database for database, _ in self._segment_sizes.values())
        segment_wal = sum(wal for _, wal in self._segment_sizes.values())
        index_bytes, index_wal = self._file_sizes(self.path)
        wal_bytes = segment_wal + index_wal
        contribution_bytes = sum(
            path.stat().st_size for path in self._contributions_root.glob("*.jsonl.gz")
        )
        total = segment_bytes + index_bytes + wal_bytes + contribution_bytes
        self._peak_segment_bytes = max(self._peak_segment_bytes, segment_bytes)
        self._peak_wal_bytes = max(self._peak_wal_bytes, wal_bytes)
        self._peak_total_bytes = max(self._peak_total_bytes, total)
        now = time.monotonic()
        if now - self._last_sample_log >= 10:
            _LOGGER.info(
                "Governance scratch sample run_id=%s segments=%d segment_bytes=%d index_bytes=%d "
                "wal_bytes=%d contribution_bytes=%d total_bytes=%d "
                "peak_total_bytes=%d reclaimed_bytes=%d",
                self._run_id,
                len(self._segment_sizes),
                segment_bytes,
                index_bytes,
                wal_bytes,
                contribution_bytes,
                total,
                self._peak_total_bytes,
                self._reclaimed_bytes,
                extra={"event": "governance.scratch.sample"},
            )
            self._last_sample_log = now

    def metrics(self) -> dict[str, int]:
        self._sample_storage()
        return {
            "peak_segment_bytes": self._peak_segment_bytes,
            "peak_wal_bytes": self._peak_wal_bytes,
            "peak_total_bytes": self._peak_total_bytes,
            "reclaimed_bytes": self._reclaimed_bytes,
            "catalog_ingested_payload_bytes": self._catalog_payload_bytes,
            "catalog_contribution_bytes": sum(
                path.stat().st_size for path in self._contributions_root.glob("*.jsonl.gz")
            ),
            "catalog_contribution_files": sum(
                1 for _ in self._contributions_root.glob("*.jsonl.gz")
            ),
            "remaining_segments": len(self._segment_sizes),
            "contribution_count": self._connection.execute(
                "SELECT COUNT(*) FROM contributions"
            ).fetchone()[0],
        }

    def _contribution_exists(self, dataset_uri: str, part_index: int) -> bool:
        start = part_index * self._part_row_limit
        return (
            self._connection.execute(
                "SELECT 1 FROM contributions WHERE dataset_uri = ? "
                "AND start_order <= ? AND end_order >= ? LIMIT 1",
                (dataset_uri, start, start),
            ).fetchone()
            is not None
        )

    def rewrite_dataset_rows(
        self, dataset_uri: str, transform: Callable[[GovernanceRow], GovernanceRow]
    ) -> int:
        return sum(self.rewrite_dataset_rows_batches(dataset_uri, transform))

    def rewrite_dataset_rows_batches(
        self, dataset_uri: str, transform: Callable[[GovernanceRow], GovernanceRow]
    ) -> Generator[int, None, None]:
        if self._connection.execute(
            "SELECT 1 FROM contributions WHERE dataset_uri = ? LIMIT 1", (dataset_uri,)
        ).fetchone():
            raise GovernanceSchemaError("cannot patch a sealed Governance contribution")
        for part_index in range(self.part_count(dataset_uri)):
            path = self.segment_path(dataset_uri, part_index)
            if not path.exists():
                continue
            updates: list[tuple[str, str, str]] = []

            def apply(
                row: GovernanceRow, updates: list[tuple[str, str, str]] = updates
            ) -> GovernanceRow:
                rewritten = transform(row)
                updates.append((rewritten.episode_state.value, dataset_uri, rewritten.episode_uid))
                return rewritten

            with GovernanceRowSpool(
                path, durable=False, catalog_projection=self._catalog_projection
            ) as segment:
                for count in segment.rewrite_dataset_rows_batches(dataset_uri, apply):
                    with self._connection:
                        self._connection.executemany(
                            "UPDATE row_index SET episode_state = ? "
                            "WHERE dataset_uri = ? AND episode_uid = ?",
                            updates,
                        )
                    updates.clear()
                    yield count
            self._segment_sizes[path] = self._file_sizes(path)
        self._sample_storage()

    def part_count(self, dataset_uri: str) -> int:
        count = int(self._manifests[dataset_uri].expected_episode_count or 0)
        return (count + self._part_row_limit - 1) // self._part_row_limit

    def replace_recovered_catalog_rows(self, dataset_uri: str, path: Path) -> int:
        return sum(self.replace_recovered_catalog_rows_batches(dataset_uri, path))

    def replace_recovered_catalog_rows_batches(
        self, dataset_uri: str, path: Path
    ) -> Generator[int, None, None]:
        """Import verified formal rows in bounded owner-only transactions."""

        if self._catalog_projection is None:
            raise GovernanceSchemaError("recovered Catalog rows require a Query profile")
        if self._connection.execute(
            "SELECT 1 FROM contributions WHERE dataset_uri = ? LIMIT 1", (dataset_uri,)
        ).fetchone():
            raise GovernanceCoverageError("recovered Catalog contribution was already frozen")
        expected = self._connection.execute(
            "SELECT source_order, episode_uid FROM row_index WHERE dataset_uri = ? "
            "ORDER BY source_order, episode_uid",
            (dataset_uri,),
        )
        count = 0
        updates: list[tuple[object, ...]] = []
        current_part = -1
        segment: sqlite3.Connection | None = None
        statement = (
            "UPDATE catalog_rows SET payload_json = ? WHERE dataset_uri = ? "
            "AND source_order = ? AND episode_uid = ?"
        )

        def commit_updates() -> None:
            if not updates:
                return
            assert segment is not None
            with segment:
                updated = segment.executemany(statement, updates)
                if updated.rowcount != len(updates):
                    raise GovernanceCoverageError("recovered Catalog row is missing")
            updates.clear()

        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        projected = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise GovernanceCoverageError(
                            "recovered Catalog contribution is invalid"
                        ) from error
                    if not isinstance(projected, dict):
                        raise GovernanceCoverageError(
                            "recovered Catalog contribution must be a row"
                        )
                    key = (projected.get("source_order"), projected.get("episode_uid"))
                    if expected.fetchone() != key:
                        raise GovernanceCoverageError(
                            "recovered Catalog keys differ from shard replay"
                        )
                    if not isinstance(key[0], int) or isinstance(key[0], bool):
                        raise GovernanceCoverageError("recovered Catalog source_order is invalid")
                    part = key[0] // self._part_row_limit
                    if part != current_part:
                        commit_updates()
                        if segment is not None:
                            segment.close()
                        segment_path = self.segment_path(dataset_uri, part)
                        if not segment_path.exists():
                            raise GovernanceCoverageError("recovered Catalog segment is missing")
                        segment = sqlite3.connect(segment_path)
                        current_part = part
                    updates.append((canonical_text(projected), dataset_uri, key[0], key[1]))
                    count += 1
                    if len(updates) >= 10_000:
                        commit_updates()
                        yield 10_000
            commit_updates()
        finally:
            if segment is not None:
                segment.close()
        if expected.fetchone() is not None:
            raise GovernanceCoverageError("recovered Catalog contribution is incomplete")
        if count % 10_000:
            yield count % 10_000

    def source_order_range_complete(self, dataset_uri: str, *, start: int, end: int) -> bool:
        row = self._connection.execute(
            "SELECT COUNT(*), MIN(source_order), MAX(source_order) FROM row_index "
            "WHERE dataset_uri = ? AND source_order BETWEEN ? AND ?",
            (dataset_uri, start, end),
        ).fetchone()
        return bool(row == (end - start + 1, start, end))

    def validate_ordered_coverage(
        self, *, manifest: DatasetManifest, expected_episode_refs: Iterable[EpisodeRef]
    ) -> GovernanceDatasetStats:
        with closing(
            sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        ) as reader:
            actual = reader.execute(
                "SELECT source_order, episode_uid, source_ref_json FROM row_index "
                "WHERE dataset_uri = ? ORDER BY source_order, episode_uid",
                (manifest.dataset_uri,),
            )
            count = 0
            for ref in expected_episode_refs:
                if ref.source_ref.dataset_uri != manifest.dataset_uri:
                    raise GovernanceCoverageError("frozen EpisodeRef belongs to another Dataset")
                expected = (
                    ref.source_ref.source_order,
                    ref.episode_uid,
                    canonical_text(ref.source_ref.to_dict()),
                )
                if actual.fetchone() != expected:
                    raise GovernanceCoverageError("Governance segment coverage differs from source")
                count += 1
            if actual.fetchone() is not None or count != manifest.expected_episode_count:
                raise GovernanceCoverageError("Governance segment row count differs from source")
            return self._dataset_stats(reader, manifest.dataset_uri)

    def dataset_stats(self, dataset_uri: str) -> GovernanceDatasetStats:
        return self._dataset_stats(self._connection, dataset_uri)

    @staticmethod
    def _dataset_stats(connection: sqlite3.Connection, dataset_uri: str) -> GovernanceDatasetStats:
        values = {
            state: count
            for state, count in connection.execute(
                "SELECT episode_state, COUNT(*) FROM row_index "
                "WHERE dataset_uri = ? GROUP BY episode_state",
                (dataset_uri,),
            )
        }
        counts = GovernanceCounts(
            active=values.get(GovernanceEpisodeState.ACTIVE.value, 0),
            filtered=values.get(GovernanceEpisodeState.FILTERED.value, 0),
            failed=values.get(GovernanceEpisodeState.FAILED.value, 0),
            skipped=values.get(GovernanceEpisodeState.SKIPPED.value, 0),
        )
        return GovernanceDatasetStats(counts.total, counts, 0)

    def mark_contribution(
        self, dataset_uri: str, *, start: int, end: int, schema: GovernanceSchemaDescriptor
    ) -> None:
        self.register_contribution(
            self.prepare_contribution(dataset_uri, start=start, end=end, schema=schema)
        )

    def prepare_contribution(
        self, dataset_uri: str, *, start: int, end: int, schema: GovernanceSchemaDescriptor
    ) -> PreparedContribution:
        """Build and fully verify a frozen range using job-owned read connections."""
        started, cpu_started = time.monotonic(), time.thread_time()
        identity = self._identities[dataset_uri]
        read_uri = f"{self.path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(read_uri, uri=True)) as reader:
            if self._catalog_projection is None:
                count, content_digest = self._range_identity(
                    reader, dataset_uri=dataset_uri, start=start, end=end
                )
                observed = self._range_identity(
                    reader, dataset_uri=dataset_uri, start=start, end=end
                )
            else:
                count, content_digest = self._write_contribution_file(dataset_uri, start, end)
                observed = self._contribution_file_identity(dataset_uri, start, end)
            coverage = reader.execute(
                "SELECT COUNT(*), MIN(source_order), MAX(source_order) FROM row_index "
                "WHERE dataset_uri = ? AND source_order BETWEEN ? AND ?",
                (dataset_uri, start, end),
            ).fetchone()
        if count != end - start + 1 or coverage != (count, start, end):
            raise GovernanceCoverageError("Catalog contribution has incomplete coverage")
        if observed != (count, content_digest):
            raise GovernanceCoverageError("Catalog contribution read-back differs")
        _LOGGER.info(
            "Catalog contribution verified run_id=%s dataset_uri=%s start=%d end=%d "
            "rows=%d digest=%s elapsed_seconds=%.3f cpu_seconds=%.3f",
            identity.run_id,
            dataset_uri,
            start,
            end,
            count,
            content_digest,
            time.monotonic() - started,
            time.thread_time() - cpu_started,
            extra={"event": "catalog.contribution.verified"},
        )
        return PreparedContribution(
            dataset_uri,
            start,
            end,
            identity,
            self._ordinals[dataset_uri],
            count,
            schema.digest,
            content_digest,
        )

    def register_contribution(self, prepared: PreparedContribution) -> None:
        """Register verified file work on the single SQL owner."""
        dataset_uri, start, end = prepared.dataset_uri, prepared.start, prepared.end
        identity = self._identities[dataset_uri]
        if (
            prepared.identity != identity
            or prepared.ordinal != self._ordinals[dataset_uri]
            or prepared.schema_digest != identity.governance_schema_digest
            or prepared.count != end - start + 1
        ):
            raise GovernanceCoverageError("Catalog contribution identity differs")
        descriptor = (
            dataset_uri,
            start,
            end,
            identity.run_id,
            identity.source_dataset_fingerprint,
            identity.governance_plan_fingerprint,
            prepared.ordinal,
            prepared.count,
            prepared.schema_digest,
            prepared.content_digest,
        )
        with self._connection:
            overlap = self._connection.execute(
                "SELECT start_order, end_order FROM contributions WHERE dataset_uri = ? "
                "AND start_order <= ? AND end_order >= ? "
                "AND (start_order != ? OR end_order != ?) LIMIT 1",
                (dataset_uri, end, start, start, end),
            ).fetchone()
            if overlap is not None:
                raise GovernanceCoverageError("Catalog contributions overlap")
            self._connection.execute(
                "INSERT OR IGNORE INTO contributions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                descriptor,
            )
            stored = self._connection.execute(
                "SELECT * FROM contributions WHERE dataset_uri = ? "
                "AND start_order = ? AND end_order = ?",
                (dataset_uri, start, end),
            ).fetchone()
            if stored != descriptor:
                raise GovernanceCoverageError("Catalog contribution identity or content differs")
        self._sample_storage()

    def _range_identity(
        self, connection: sqlite3.Connection, *, dataset_uri: str, start: int, end: int
    ) -> tuple[int, str]:
        digest = hashlib.sha256()
        count = 0
        for order, uid, payload in connection.execute(
            "SELECT source_order, episode_uid, source_ref_json FROM row_index "
            "WHERE dataset_uri = ? AND source_order BETWEEN ? AND ? "
            "ORDER BY source_order, episode_uid",
            (dataset_uri, start, end),
        ):
            digest.update(canonical_text((order, uid, json.loads(payload))).encode("utf-8"))
            digest.update(b"\n")
            count += 1
        return count, digest.hexdigest()

    def _contribution_path(self, dataset_uri: str, start: int, end: int) -> Path:
        dataset_id = self._manifests[dataset_uri].dataset_id
        return self._contributions_root / f"{dataset_id}-{start:012d}-{end:012d}.jsonl.gz"

    def _write_contribution_file(self, dataset_uri: str, start: int, end: int) -> tuple[int, str]:
        try:
            return self._write_compressed_contribution(dataset_uri, start, end, compresslevel=1)
        except _ContributionTooLarge:
            # A faster scratch encoding must not reject a previously admissible
            # contribution. Content identity is independent of gzip bytes.
            return self._write_compressed_contribution(dataset_uri, start, end, compresslevel=9)

    def _write_compressed_contribution(
        self, dataset_uri: str, start: int, end: int, *, compresslevel: int
    ) -> tuple[int, str]:
        path = self._contribution_path(dataset_uri, start, end)
        segment_path = self.segment_path(dataset_uri, start // self._part_row_limit)
        if not segment_path.exists():
            raise GovernanceCoverageError("Catalog contribution segment is missing")
        descriptor, temporary = tempfile.mkstemp(dir=self._contributions_root, suffix=".tmp")
        digest = hashlib.sha256()
        count = 0
        try:
            with os.fdopen(descriptor, "wb") as output:
                with gzip.GzipFile(
                    fileobj=output, mode="wb", filename="", mtime=0, compresslevel=compresslevel
                ) as compressed:
                    read_uri = f"{segment_path.resolve().as_uri()}?mode=ro"
                    with closing(sqlite3.connect(read_uri, uri=True)) as segment:
                        for order, uid, payload in segment.execute(
                            "SELECT source_order, episode_uid, payload_json FROM catalog_rows "
                            "WHERE dataset_uri = ? AND source_order BETWEEN ? AND ? "
                            "ORDER BY source_order, episode_uid",
                            (dataset_uri, start, end),
                        ):
                            # Every catalog_rows writer stores canonical JSON; preserve
                            # those bytes rather than rebuilding the wide projection.
                            line = f"[{order},{canonical_text(uid)},{payload}]\n".encode()
                            compressed.write(line)
                            digest.update(line)
                            count += 1
                            if output.tell() > _MAX_COMPRESSED_CONTRIBUTION_BYTES:
                                raise _ContributionTooLarge(
                                    "compressed Catalog contribution is too large"
                                )
                output.flush()
                os.fsync(output.fileno())
            if Path(temporary).stat().st_size > _MAX_COMPRESSED_CONTRIBUTION_BYTES:
                raise _ContributionTooLarge("compressed Catalog contribution is too large")
            with closing(
                sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            ) as reader:
                frozen = reader.execute(
                    "SELECT 1 FROM contributions WHERE dataset_uri = ? "
                    "AND start_order = ? AND end_order = ?",
                    (dataset_uri, start, end),
                ).fetchone()
            if frozen is not None and path.exists():
                if self._contribution_file_identity(dataset_uri, start, end) != (
                    count,
                    digest.hexdigest(),
                ):
                    raise GovernanceCoverageError("Catalog contribution content differs")
            else:
                os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return count, digest.hexdigest()

    def _contribution_file_identity(
        self, dataset_uri: str, start: int, end: int
    ) -> tuple[int, str]:
        return _read_contribution_identity(
            self.path, self._contribution_path(dataset_uri, start, end), dataset_uri, start, end
        )

    def iter_projected_rows(
        self, dataset_uri: str, start: int, end: int
    ) -> Iterable[dict[str, object]]:
        next_order = start
        read_uri = f"{self.path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(read_uri, uri=True)) as reader:
            ranges = tuple(
                reader.execute(
                    "SELECT start_order, end_order FROM contributions WHERE dataset_uri = ? "
                    "AND end_order >= ? AND start_order <= ? ORDER BY start_order",
                    (dataset_uri, start, end),
                )
            )
        for first, last in ranges:
            if first > next_order:
                raise GovernanceCoverageError("Catalog contributions have a gap")
            try:
                with gzip.open(
                    self._contribution_path(dataset_uri, first, last), "rt", encoding="utf-8"
                ) as stream:
                    for line in islice(stream, max(0, start - first), None):
                        order, uid, row = json.loads(line)
                        if start <= order <= end:
                            if (
                                order != next_order
                                or not isinstance(row, dict)
                                or row.get("episode_uid") != uid
                            ):
                                raise GovernanceCoverageError(
                                    "Catalog contribution row order differs"
                                )
                            next_order += 1
                            yield row
                            if next_order > end:
                                return
            except (FileNotFoundError, PermissionError):
                raise
            except (OSError, EOFError, ValueError, TypeError) as error:
                raise GovernanceCoverageError("Catalog contribution file is invalid") from error
            if next_order > end:
                return
        raise GovernanceCoverageError("Catalog contributions have incomplete coverage")

    def contribution_covers(self, dataset_uri: str, start: int, end: int) -> bool:
        next_order = start
        for first, last in self._connection.execute(
            "SELECT start_order, end_order FROM contributions WHERE dataset_uri = ? "
            "AND end_order >= ? AND start_order <= ? ORDER BY start_order",
            (dataset_uri, start, end),
        ):
            if first > next_order:
                return False
            next_order = max(next_order, last + 1)
            if next_order > end:
                return True
        return False

    def dataset_published(self, dataset_uri: str) -> bool:
        return (
            self._connection.execute(
                "SELECT 1 FROM published_datasets WHERE dataset_uri = ?", (dataset_uri,)
            ).fetchone()
            is not None
        )

    def dataset_settled(self, dataset_uri: str, *, schema: GovernanceSchemaDescriptor) -> bool:
        """A prior attempt published this Dataset and froze verified contributions."""

        if not self.dataset_published(dataset_uri):
            return False
        try:
            self._verify_dataset_contributions(self._connection, dataset_uri, schema)
        except (GovernanceCoverageError, ValueError):
            return False
        return True

    def reconcile(self, *, schema: GovernanceSchemaDescriptor) -> frozenset[str]:
        """Classify staged state left by a prior attempt of the same run.

        Settled Datasets keep their verified contributions and thin rows; every
        other Dataset is discarded so shard replay
        rebuilds it without tripping over partial state.
        """

        settled = {
            dataset_uri
            for dataset_uri in self._manifests
            if self.dataset_settled(dataset_uri, schema=schema)
        }
        discard = set(self._manifests) - settled
        for dataset_uri in sorted(discard):
            if self._retain_inputs:
                self.reset_dataset_publication(dataset_uri)
            else:
                self.discard_dataset(dataset_uri)
        # A prior attempt may have crashed between publication and reclaim;
        # the verified contribution makes leftover wide segments deletable.
        for dataset_uri in sorted(settled):
            if self._is_small(dataset_uri):
                group = self._small_group_by_uri[dataset_uri]
                if any(
                    uri in discard
                    for uri, member in self._small_group_by_uri.items()
                    if member == group
                ):
                    continue
            for index in range(self.part_count(dataset_uri)):
                self.reclaim_segment(dataset_uri, index)
        self._reload_group_published()
        self._reload_segment_sizes()
        return frozenset(settled)

    def reset_dataset_publication(self, dataset_uri: str) -> frozenset[str]:
        """Invalidate derived completion/contributions while retaining durable input rows."""
        with self._connection:
            for table in ("contributions", "published_datasets"):
                self._connection.execute(f"DELETE FROM {table} WHERE dataset_uri=?", (dataset_uri,))
        for path in self._contributions_root.glob(
            f"{self._manifests[dataset_uri].dataset_id}-*.jsonl.gz"
        ):
            path.unlink()
        self._reload_group_published()
        return frozenset((dataset_uri,))

    def discard_task_inputs(self, task: EpisodeRefTask) -> None:
        """Remove uncommitted or unusable Task rows before idempotent ingestion."""
        uri = task.episode_refs[0].source_ref.dataset_uri
        by_path: dict[Path, list[EpisodeRef]] = defaultdict(list)
        for ref in task.episode_refs:
            by_path[
                self.segment_path(uri, ref.source_ref.source_order // self._part_row_limit)
            ].append(ref)
        for path, refs in by_path.items():
            if path.exists():
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("PRAGMA synchronous=FULL")
                    db.executemany(
                        "DELETE FROM governance_rows WHERE dataset_uri=? AND episode_uid=?",
                        ((uri, ref.episode_uid) for ref in refs),
                    )
                    db.executemany(
                        "DELETE FROM catalog_rows WHERE dataset_uri=? AND source_order=? "
                        "AND episode_uid=?",
                        ((uri, ref.source_ref.source_order, ref.episode_uid) for ref in refs),
                    )
                    db.executemany(
                        "DELETE FROM expected_refs WHERE dataset_uri=? AND episode_uid=?",
                        ((uri, ref.episode_uid) for ref in refs),
                    )
        with self._connection:
            self._connection.executemany(
                "DELETE FROM row_index WHERE dataset_uri=? AND episode_uid=?",
                ((uri, ref.episode_uid) for ref in task.episode_refs),
            )
            self._connection.executemany(
                "DELETE FROM catalog_rows WHERE dataset_uri=? AND source_order=? AND episode_uid=?",
                ((uri, ref.source_ref.source_order, ref.episode_uid) for ref in task.episode_refs),
            )

    def task_input_paths(self, task: EpisodeRefTask) -> tuple[Path, ...]:
        uri = task.episode_refs[0].source_ref.dataset_uri
        return tuple(
            sorted(
                {
                    self.path,
                    *(
                        self.segment_path(uri, ref.source_ref.source_order // self._part_row_limit)
                        for ref in task.episode_refs
                    ),
                }
            )
        )

    def discard_dataset(self, dataset_uri: str) -> frozenset[str]:
        """Drop every staged row and contribution owned by one Dataset.

        Small Datasets share a wide segment, but their verified contributions
        and published facts have independent lifetimes. Remove only this
        Dataset's rows; retain siblings so they can still skip shard replay.
        """

        if self._is_small(dataset_uri):
            group = self._small_group_by_uri[dataset_uri]
            with self._connection:
                self._delete_dataset_rows(dataset_uri)
            path = self.segment_path(dataset_uri)
            if path.exists():
                with sqlite3.connect(path) as segment:
                    for table in (
                        "governance_rows",
                        "catalog_rows",
                        "expected_refs",
                        "dataset_row_context",
                    ):
                        exists = segment.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
                        ).fetchone()
                        if exists:
                            segment.execute(
                                f"DELETE FROM {table} WHERE dataset_uri=?", (dataset_uri,)
                            )
                self._segment_sizes[path] = self._file_sizes(path)
            members = [uri for uri, member in self._small_group_by_uri.items() if member == group]
            if not any(self.dataset_published(uri) for uri in members):
                self.reclaim_segment(dataset_uri)
            self._reload_group_published()
            return frozenset((dataset_uri,))
        with self._connection:
            self._delete_dataset_rows(dataset_uri)
        for index in range(self.part_count(dataset_uri)):
            self.reclaim_segment(dataset_uri, index)
        return frozenset((dataset_uri,))

    def _delete_dataset_rows(self, dataset_uri: str) -> None:
        for table in ("row_index", "catalog_rows", "contributions", "published_datasets"):
            self._connection.execute(f"DELETE FROM {table} WHERE dataset_uri = ?", (dataset_uri,))
        for path in self._contributions_root.glob(
            f"{self._manifests[dataset_uri].dataset_id}-*.jsonl.gz"
        ):
            path.unlink()

    def verify_contributions(
        self,
        schema: GovernanceSchemaDescriptor,
        *,
        max_workers: int = 1,
        advance_capacity: Callable[[int], int] | None = None,
    ) -> None:
        """Verify all bytes; the owner pumps other work while bounded readers run.

        advance_capacity(active_readers) advances independent work and returns
        the currently allowed total number of verification readers.
        """
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("verification workers must be positive")
        total = sum(int(item.expected_episode_count or 0) for item in self._manifests.values())
        started = time.monotonic()
        if (
            self._catalog_projection is None
            or max_workers == 1
            or total < _PARALLEL_VERIFY_MIN_ROWS
        ):
            read_uri = f"{self.path.resolve().as_uri()}?mode=ro"
            with closing(sqlite3.connect(read_uri, uri=True)) as reader:
                for dataset_uri in self._manifests:
                    if advance_capacity is not None:
                        while True:
                            capacity = advance_capacity(1)
                            if type(capacity) is not int or not 0 <= capacity <= max_workers:
                                raise ValueError(
                                    "verification capacity is outside its worker budget"
                                )
                            if capacity:
                                break
                            time.sleep(0.01)
                    self._verify_dataset_contributions(reader, dataset_uri, schema, frozen=True)
            workers = 1
        else:
            workers = max_workers
            checks = iter(self._contribution_checks(schema))
            active: dict[Future[tuple[int, str]], tuple[int, str]] = {}
            exhausted = False
            with (
                closing(checks),
                ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="contribution-verify"
                ) as executor,
            ):
                while active or not exhausted:
                    capacity = (
                        max_workers if advance_capacity is None else advance_capacity(len(active))
                    )
                    if type(capacity) is not int or not 0 <= capacity <= max_workers:
                        raise ValueError("verification capacity is outside its worker budget")
                    while not exhausted and len(active) < capacity:
                        check = next(checks, None)
                        if check is None:
                            exhausted = True
                            break
                        uri, start, end, count, digest = check
                        future = executor.submit(
                            _verify_contribution_in_worker,
                            self.path,
                            self._contribution_path(uri, start, end),
                            uri,
                            start,
                            end,
                        )
                        active[future] = count, digest
                    if not active:
                        if not exhausted:
                            time.sleep(0.01)
                        continue
                    done, _ = wait(tuple(active), timeout=0.05, return_when=FIRST_COMPLETED)
                    for future in done:
                        if future.result() != active.pop(future):
                            raise GovernanceCoverageError("Catalog contribution content differs")
        _LOGGER.info(
            "Catalog contributions verified run_id=%s rows=%d workers=%d elapsed_seconds=%.3f",
            self._run_id,
            total,
            workers,
            time.monotonic() - started,
            extra={"event": "catalog.contributions_validation.completed"},
        )

    def _contribution_checks(
        self, schema: GovernanceSchemaDescriptor
    ) -> Generator[tuple[str, int, int, int, str], None, None]:
        with closing(
            sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        ) as reader:
            for uri in self._manifests:
                yield from self._dataset_contribution_checks(reader, uri, schema)

    def _dataset_contribution_checks(
        self, connection: sqlite3.Connection, dataset_uri: str, schema: GovernanceSchemaDescriptor
    ) -> Iterator[tuple[str, int, int, int, str]]:
        identity = self._identities[dataset_uri]
        next_order = 0
        for (
            start,
            end,
            run_id,
            source,
            plan,
            ordinal,
            count,
            schema_digest,
            digest,
        ) in connection.execute(
            "SELECT start_order, end_order, run_id, source_fingerprint, "
            "plan_fingerprint, dataset_ordinal, row_count, schema_digest, content_sha256 "
            "FROM contributions WHERE dataset_uri = ? ORDER BY start_order",
            (dataset_uri,),
        ):
            if (
                start != next_order
                or end < start
                or run_id != identity.run_id
                or source != identity.source_dataset_fingerprint
                or plan != identity.governance_plan_fingerprint
                or ordinal != self._ordinals[dataset_uri]
                or schema_digest != schema.digest
            ):
                raise GovernanceCoverageError("Catalog contribution identity or order differs")
            yield dataset_uri, start, end, count, digest
            next_order = end + 1
        if next_order != int(self._manifests[dataset_uri].expected_episode_count or 0):
            raise GovernanceCoverageError("Catalog contributions have incomplete coverage")

    def _verify_dataset_contributions(
        self,
        connection: sqlite3.Connection,
        dataset_uri: str,
        schema: GovernanceSchemaDescriptor,
        *,
        frozen: bool = False,
    ) -> None:
        for _, start, end, row_count, content_digest in self._dataset_contribution_checks(
            connection, dataset_uri, schema
        ):
            try:
                observed = (
                    self._range_identity(connection, dataset_uri=dataset_uri, start=start, end=end)
                    if self._catalog_projection is None
                    else (
                        _read_frozen_contribution_identity(
                            self.path,
                            self._contribution_path(dataset_uri, start, end),
                            dataset_uri,
                            start,
                            end,
                        )
                        if frozen
                        else self._contribution_file_identity(dataset_uri, start, end)
                    )
                )
            except (TypeError, ValueError) as error:
                raise GovernanceCoverageError("Catalog contribution payload is invalid") from error
            if observed != (row_count, content_digest):
                raise GovernanceCoverageError("Catalog contribution content differs")

    @staticmethod
    def remove_segment_files(path: Path) -> int:
        candidates = (path, Path(f"{path}-wal"), Path(f"{path}-shm"))
        size = sum(candidate.stat().st_size for candidate in candidates if candidate.exists())
        for candidate in candidates:
            candidate.unlink(missing_ok=True)
        return size

    def record_segment_reclaimed(self, path: Path, size: int) -> None:
        self._segment_sizes.pop(path, None)
        self._reclaimed_bytes += size
        self._sample_storage()

    def reclaim_segment(self, dataset_uri: str, part_index: int = 0) -> int:
        if self._retain_inputs:
            return 0
        path = self.segment_path(dataset_uri, part_index)
        size = self.remove_segment_files(path)
        self.record_segment_reclaimed(path, size)
        return size

    def reclaim_finalized_segments(self) -> None:
        """Release retained inputs only after successful finalization and reader shutdown."""
        for path in tuple(self._segment_sizes):
            self._reclaimed_bytes += self.remove_segment_files(path)
            del self._segment_sizes[path]
        self._sample_storage()

    def segment_reclaimable(self, dataset_uri: str, part_index: int = 0) -> bool:
        if self._is_small(dataset_uri):
            group = self._small_group_by_uri[dataset_uri]
            return self._group_published[group] == self._group_members[group]
        total = int(self._manifests[dataset_uri].expected_episode_count or 0)
        start = part_index * self._part_row_limit
        return self.contribution_covers(
            dataset_uri, start, min(start + self._part_row_limit, total) - 1
        )

    def load_dataset_completion(self, dataset_uri: str) -> dict[str, object] | None:
        row = self._connection.execute(
            "SELECT completion_json FROM published_datasets WHERE dataset_uri=?", (dataset_uri,)
        ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            value = json.loads(row[0])
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def refresh_published_completion(
        index_path: Path, dataset_uri: str, completion: Mapping[str, object]
    ) -> bool:
        """Refresh references after republication, without creating settled scratch.

        A range replay has no ordinary session. Only an existing publication
        marker can retain its new references; contribution validation and Task
        qualification still run when that scratch is reopened.
        """
        if not index_path.exists():
            return False
        with closing(sqlite3.connect(f"{index_path.resolve().as_uri()}?mode=rw", uri=True)) as db:
            db.execute("PRAGMA synchronous=FULL")
            if not db.execute(
                "SELECT 1 FROM published_datasets WHERE dataset_uri=?", (dataset_uri,)
            ).fetchone():
                return False
            columns = {row[1] for row in db.execute("PRAGMA table_info(published_datasets)")}
            with db:
                if "completion_json" not in columns:
                    db.execute("ALTER TABLE published_datasets ADD COLUMN completion_json TEXT")
                db.execute(
                    "UPDATE published_datasets SET completion_json=? WHERE dataset_uri=?",
                    (json.dumps(completion, sort_keys=True), dataset_uri),
                )
        return True

    def mark_dataset_published(
        self,
        dataset_uri: str,
        *,
        reclaim: bool = True,
        completion: Mapping[str, object] | None = None,
    ) -> int:
        try:
            with self._connection:
                self._connection.execute(
                    "INSERT INTO published_datasets (dataset_uri,completion_json) VALUES (?,?)",
                    (
                        dataset_uri,
                        None if completion is None else json.dumps(completion, sort_keys=True),
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise GovernanceCoverageError("Dataset publication was marked twice") from error
        if not self._is_small(dataset_uri):
            if reclaim and self.part_count(dataset_uri) <= 1:
                return self.reclaim_segment(dataset_uri)
            return 0
        group = self._small_group_by_uri[dataset_uri]
        self._group_published[group] += 1
        if reclaim and self._group_published[group] == self._group_members[group]:
            return self.reclaim_segment(dataset_uri)
        return 0

    def close(self) -> None:
        self._connection.close()
