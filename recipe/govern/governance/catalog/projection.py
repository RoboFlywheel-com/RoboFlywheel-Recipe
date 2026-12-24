"""Streaming compaction of sorted Dataset Governance tables into Catalog shards."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from recipe.common.storage import ArtifactRef
from recipe.common.utils.filesystem import sha256_file
from recipe.govern.governance.catalog.errors import CatalogProjectionError
from recipe.govern.governance.catalog.models import CatalogCollection
from recipe.govern.governance.catalog.schema import CATALOG_SCHEMA_VERSION, catalog_arrow_schema
from recipe.govern.governance.descriptor import CatalogQueryProfile
from recipe.govern.governance.schema import GovernanceRow, validate_governance_run_id

CATALOG_PARQUET_ROW_GROUP_SIZE = 65_536
DEFAULT_CATALOG_SHARD_ROWS = 1_000_000
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CatalogShard:
    shard_index: int
    file_name: str
    path: Path
    row_count: int
    size_bytes: int
    sha256: str
    min_sort_key: tuple[int, int, str]
    max_sort_key: tuple[int, int, str]


@dataclass(frozen=True, slots=True)
class CatalogProjectionResult:
    run_id: str
    output_directory: Path
    schema_version: str
    query_profile: CatalogQueryProfile
    row_count: int
    shards: tuple[CatalogShard, ...]

    @property
    def query_profile_digest(self) -> str:
        return self.query_profile.digest


@dataclass(frozen=True, slots=True)
class _CatalogSlice:
    dataset_uri: str
    dataset_ordinal: int
    after: tuple[int, str] | None
    end: tuple[int, str]
    row_count: int


@dataclass(frozen=True, slots=True)
class _CatalogShardWork:
    shard_index: int
    slices: tuple[_CatalogSlice, ...]
    row_count: int


class CatalogProjector:
    """Concatenate already sorted Dataset Governance streams with bounded memory."""

    def __init__(
        self,
        output_directory: str | Path,
        *,
        query_profile: CatalogQueryProfile,
        collection: CatalogCollection,
        shard_row_limit: int = DEFAULT_CATALOG_SHARD_ROWS,
        row_group_size: int = CATALOG_PARQUET_ROW_GROUP_SIZE,
        max_parallel_shards: int = 2,
    ) -> None:
        self.output_directory = Path(output_directory).expanduser()
        if not isinstance(query_profile, CatalogQueryProfile):
            raise TypeError("query_profile must be a CatalogQueryProfile")
        if not isinstance(collection, CatalogCollection):
            raise TypeError("collection must be a CatalogCollection")
        self.query_profile = query_profile
        self.collection = collection
        self.shard_row_limit = _positive_int(shard_row_limit, "shard_row_limit")
        self.row_group_size = min(
            _positive_int(row_group_size, "row_group_size"), self.shard_row_limit
        )
        self.max_parallel_shards = _positive_int(max_parallel_shards, "max_parallel_shards")

    def project_collection_from_spool(
        self, spool_path: str | Path, *, run_id: str
    ) -> CatalogProjectionResult:
        """Build deterministic global shards with independent read-only SQLite connections."""

        normalized_run_id = validate_governance_run_id(run_id)
        path = Path(spool_path)
        plan_started = time.monotonic()
        works = self._plan_spool_shards(path)
        _LOGGER.info(
            "Catalog shard plan completed run_id=%s shards=%d rows=%d elapsed_seconds=%.3f",
            normalized_run_id,
            len(works),
            sum(work.row_count for work in works),
            time.monotonic() - plan_started,
            extra={"event": "catalog.shard_plan.completed"},
        )
        self.output_directory.parent.mkdir(parents=True, exist_ok=True)
        attempt = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_directory.name}.tmp.", dir=self.output_directory.parent
            )
        )
        try:

            def build(work: _CatalogShardWork) -> CatalogShard:
                rows = self._iter_spool_shard(path, work)
                shards, count = self._write_shards(
                    rows,
                    output_directory=attempt,
                    run_id=normalized_run_id,
                    initial_shard_index=work.shard_index,
                )
                if count != work.row_count or len(shards) != 1:
                    raise CatalogProjectionError("Catalog shard differs from frozen range")
                return shards[0]

            with ThreadPoolExecutor(
                max_workers=min(self.max_parallel_shards, max(1, len(works))),
                thread_name_prefix="recipe-catalog-shard",
            ) as executor:
                futures = [executor.submit(copy_context().run, build, work) for work in works]
                shards = tuple(future.result() for future in futures)
            previous_max: tuple[int, int, str] | None = None
            for shard in shards:
                if previous_max is not None and shard.min_sort_key <= previous_max:
                    raise CatalogProjectionError("Catalog shards overlap or are out of order")
                previous_max = shard.max_sort_key
            row_count = sum(shard.row_count for shard in shards)
            if row_count != sum(item.expected_episode_count for item in self.collection.datasets):
                raise CatalogProjectionError("Catalog row count differs from frozen descriptors")
            return self._commit_attempt(attempt, normalized_run_id, shards, row_count)
        except CatalogProjectionError:
            raise
        except Exception as error:
            raise CatalogProjectionError(
                f"Catalog projection failed run_id={normalized_run_id}: {error}"
            ) from error
        finally:
            if attempt.exists():
                shutil.rmtree(attempt, ignore_errors=True)

    def start_spool_prebuild(
        self,
        spool_path: str | Path,
        *,
        run_id: str,
        stage_shard: Callable[[CatalogShard], ArtifactRef] | None = None,
        projected_rows: Callable[[str, int, int], Iterable[dict[str, object]]] | None = None,
    ) -> CatalogSpoolPrebuilder | None:
        """Prebuild fixed global shards as verified source-order ranges arrive."""

        if any(dataset.format_name != "lerobot_v21" for dataset in self.collection.datasets):
            return None
        return CatalogSpoolPrebuilder(
            self,
            Path(spool_path),
            validate_governance_run_id(run_id),
            stage_shard=stage_shard,
            projected_rows=projected_rows,
        )

    def _plan_frozen_shards(self) -> tuple[_CatalogShardWork, ...]:
        works: list[_CatalogShardWork] = []
        slices: list[_CatalogSlice] = []
        shard_rows = 0
        for ordinal, dataset in enumerate(self.collection.datasets):
            offset = 0
            while offset < dataset.expected_episode_count:
                take = min(
                    dataset.expected_episode_count - offset, self.shard_row_limit - shard_rows
                )
                slices.append(
                    _CatalogSlice(
                        dataset_uri=dataset.dataset_uri,
                        dataset_ordinal=ordinal,
                        after=None if offset == 0 else (offset - 1, "\U0010ffff"),
                        end=(offset + take - 1, "\U0010ffff"),
                        row_count=take,
                    )
                )
                offset += take
                shard_rows += take
                if shard_rows == self.shard_row_limit:
                    works.append(_CatalogShardWork(len(works), tuple(slices), shard_rows))
                    slices = []
                    shard_rows = 0
        if slices:
            works.append(_CatalogShardWork(len(works), tuple(slices), shard_rows))
        return tuple(works)

    def _plan_spool_shards(self, path: Path) -> tuple[_CatalogShardWork, ...]:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        works: list[_CatalogShardWork] = []
        slices: list[_CatalogSlice] = []
        shard_rows = 0
        try:
            connection.execute("PRAGMA query_only=ON")
            for ordinal, dataset in enumerate(self.collection.datasets):
                after: tuple[int, str] | None = None
                remaining = dataset.expected_episode_count
                while remaining:
                    take = min(remaining, self.shard_row_limit - shard_rows)
                    after_sql = (
                        ""
                        if after is None
                        else "AND (source_order > ? OR (source_order = ? AND episode_uid > ?))"
                    )
                    parameters: tuple[object, ...] = (
                        (dataset.dataset_uri, take - 1)
                        if after is None
                        else (dataset.dataset_uri, after[0], after[0], after[1], take - 1)
                    )
                    boundary = connection.execute(
                        "SELECT source_order, episode_uid FROM catalog_rows "
                        f"WHERE dataset_uri = ? {after_sql} "
                        "ORDER BY source_order, episode_uid LIMIT 1 OFFSET ?",
                        parameters,
                    ).fetchone()
                    if boundary is None:
                        raise CatalogProjectionError(
                            f"Catalog spool lacks rows for {dataset.dataset_uri}"
                        )
                    end = (int(boundary[0]), str(boundary[1]))
                    slices.append(_CatalogSlice(dataset.dataset_uri, ordinal, after, end, take))
                    after = end
                    remaining -= take
                    shard_rows += take
                    if shard_rows == self.shard_row_limit:
                        works.append(_CatalogShardWork(len(works), tuple(slices), shard_rows))
                        slices = []
                        shard_rows = 0
                after_sql = (
                    ""
                    if after is None
                    else "AND (source_order > ? OR (source_order = ? AND episode_uid > ?))"
                )
                parameters = (
                    (dataset.dataset_uri,)
                    if after is None
                    else (dataset.dataset_uri, after[0], after[0], after[1])
                )
                extra = connection.execute(
                    f"SELECT 1 FROM catalog_rows WHERE dataset_uri = ? {after_sql} LIMIT 1",
                    parameters,
                ).fetchone()
                if extra is not None:
                    raise CatalogProjectionError(
                        f"Catalog spool has extra rows for {dataset.dataset_uri}"
                    )
            if slices:
                works.append(_CatalogShardWork(len(works), tuple(slices), shard_rows))
            return tuple(works)
        finally:
            connection.close()

    def _iter_spool_shard(self, path: Path, work: _CatalogShardWork) -> Iterator[dict[str, object]]:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        expected_columns = set(catalog_arrow_schema(self.query_profile).names)
        try:
            connection.execute("PRAGMA query_only=ON")
            for part in work.slices:
                after_sql = (
                    ""
                    if part.after is None
                    else "AND (source_order > ? OR (source_order = ? AND episode_uid > ?))"
                )
                parameters: tuple[object, ...] = (
                    (part.dataset_uri, part.end[0], part.end[0], part.end[1])
                    if part.after is None
                    else (
                        part.dataset_uri,
                        part.after[0],
                        part.after[0],
                        part.after[1],
                        part.end[0],
                        part.end[0],
                        part.end[1],
                    )
                )
                cursor = connection.execute(
                    "SELECT source_order, episode_uid, payload_json "
                    f"FROM catalog_rows WHERE dataset_uri = ? {after_sql} "
                    "AND (source_order < ? OR (source_order = ? AND episode_uid <= ?)) "
                    "ORDER BY source_order, episode_uid",
                    parameters,
                )
                count = 0
                for source_order, episode_uid, payload in cursor:
                    if payload is None:
                        raise CatalogProjectionError("Governance spool has no Catalog projection")
                    projected = json.loads(payload)
                    if (
                        not isinstance(projected, dict)
                        or projected.get("dataset_ordinal") != part.dataset_ordinal
                        or set(projected) != expected_columns
                        or (projected.get("source_order"), projected.get("episode_uid"))
                        != (source_order, episode_uid)
                    ):
                        raise CatalogProjectionError("Catalog spool row differs from frozen range")
                    count += 1
                    yield projected
                if count != part.row_count:
                    raise CatalogProjectionError("Catalog spool range has incomplete coverage")
        finally:
            connection.close()

    def _commit_attempt(
        self,
        attempt: Path,
        run_id: str,
        shards: tuple[CatalogShard, ...],
        row_count: int,
    ) -> CatalogProjectionResult:
        if self.output_directory.exists():
            shutil.rmtree(self.output_directory)
        os.replace(attempt, self.output_directory)
        committed = tuple(
            CatalogShard(
                shard_index=item.shard_index,
                file_name=item.file_name,
                path=self.output_directory / item.file_name,
                row_count=item.row_count,
                size_bytes=item.size_bytes,
                sha256=item.sha256,
                min_sort_key=item.min_sort_key,
                max_sort_key=item.max_sort_key,
            )
            for item in shards
        )
        return CatalogProjectionResult(
            run_id=run_id,
            output_directory=self.output_directory,
            schema_version=CATALOG_SCHEMA_VERSION,
            query_profile=self.query_profile,
            row_count=row_count,
            shards=committed,
        )

    def project_collection(
        self,
        dataset_rows: Mapping[str, Iterable[GovernanceRow | Mapping[str, object]]],
        *,
        run_id: str,
    ) -> CatalogProjectionResult:
        expected_uris = tuple(dataset.dataset_uri for dataset in self.collection.datasets)
        actual_uris = tuple(sorted(dataset_rows))
        if actual_uris != expected_uris:
            missing = sorted(set(expected_uris) - set(actual_uris))
            unexpected = sorted(set(actual_uris) - set(expected_uris))
            raise CatalogProjectionError(
                "Collection projection Dataset coverage differs from the frozen descriptor: "
                f"missing={missing!r} unexpected={unexpected!r}"
            )
        normalized_run_id = validate_governance_run_id(run_id)
        self.output_directory.parent.mkdir(parents=True, exist_ok=True)
        attempt = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_directory.name}.tmp.", dir=self.output_directory.parent
            )
        )
        try:
            rows = self._iter_rows(dataset_rows, run_id=normalized_run_id)
            shards, row_count = self._write_shards(
                rows, output_directory=attempt, run_id=normalized_run_id
            )
            if row_count != sum(item.expected_episode_count for item in self.collection.datasets):
                raise CatalogProjectionError(
                    "Catalog row count differs from frozen Dataset descriptors"
                )
            return self._commit_attempt(attempt, normalized_run_id, shards, row_count)
        except CatalogProjectionError:
            raise
        except Exception as error:
            raise CatalogProjectionError(
                f"Catalog projection failed run_id={normalized_run_id}: {error}"
            ) from error
        finally:
            if attempt.exists():
                shutil.rmtree(attempt, ignore_errors=True)

    def _iter_rows(
        self,
        dataset_rows: Mapping[str, Iterable[GovernanceRow | Mapping[str, object]]],
        *,
        run_id: str,
    ) -> Iterator[dict[str, object]]:
        expected_columns = set(catalog_arrow_schema(self.query_profile).names)
        for dataset_ordinal, dataset in enumerate(self.collection.datasets):
            previous: tuple[int, str] | None = None
            count = 0
            for row in dataset_rows[dataset.dataset_uri]:
                if isinstance(row, GovernanceRow):
                    projected = self.project_row(
                        row, dataset_ordinal=dataset_ordinal, run_id=run_id
                    )
                    if row.identity.dataset_id != dataset.dataset_id:
                        raise CatalogProjectionError(
                            "Governance row Dataset differs from Catalog descriptor"
                        )
                else:
                    projected = dict(row)
                    if projected.get("dataset_ordinal") != dataset_ordinal:
                        raise CatalogProjectionError(
                            "Catalog row Dataset ordinal differs from frozen descriptor"
                        )
                    if set(projected) != expected_columns:
                        raise CatalogProjectionError(
                            "Catalog row columns differ from Query profile"
                        )
                _, source_order, episode_uid = _projected_sort_key(projected)
                sort_key = (source_order, episode_uid)
                if previous is not None and sort_key <= previous:
                    raise CatalogProjectionError(
                        "Dataset Governance rows must be strictly sorted by "
                        "(source_order, episode_uid)"
                    )
                previous = sort_key
                count += 1
                yield projected
            if count != dataset.expected_episode_count:
                raise CatalogProjectionError(
                    f"Dataset Governance row count differs dataset_uri={dataset.dataset_uri!r} "
                    f"expected={dataset.expected_episode_count} actual={count}"
                )

    def project_row(
        self, row: GovernanceRow, *, dataset_ordinal: int, run_id: str
    ) -> dict[str, object]:
        if row.identity.run_id != run_id:
            raise CatalogProjectionError("Governance row run_id differs from Catalog run_id")
        if row.schema_descriptor.digest != self.query_profile.governance_schema.digest:
            raise CatalogProjectionError("Governance schema differs from Catalog Query profile")
        projected: dict[str, object] = {
            "episode_uid": row.episode_uid,
            "dataset_ordinal": dataset_ordinal,
            "episode_key": row.source_ref.episode_key,
            "source_order": row.source_ref.source_order,
            "data_path": row.source_ref.data_path,
            "frame_count": row.frame_count,
            "task_names": list(row.task_names),
            "task_count": len(row.task_names),
            "episode_state": row.episode_state.value,
        }
        outputs = row.output_mapping
        projected.update(
            {item.physical_name: outputs[item.physical_name] for item in self.query_profile.outputs}
        )
        return projected

    def _write_shards(
        self,
        rows: Iterable[dict[str, object]],
        *,
        output_directory: Path,
        run_id: str,
        initial_shard_index: int = 0,
    ) -> tuple[tuple[CatalogShard, ...], int]:
        arrow, parquet = _load_pyarrow()
        schema = catalog_arrow_schema(self.query_profile)
        iterator = iter(rows)
        pending = next(iterator, None)
        shards: list[CatalogShard] = []
        total = 0
        previous: tuple[int, int, str] | None = None
        while pending is not None:
            shard_index = initial_shard_index + len(shards)
            shard_started = time.monotonic()
            shard_cpu_started = time.thread_time()
            read_seconds = 0.0
            arrow_seconds = 0.0
            write_seconds = 0.0
            path = output_directory / f"catalog-{run_id}-{shard_index:04d}.parquet"
            shard_count = 0
            minimum: tuple[int, int, str] | None = None
            maximum: tuple[int, int, str] | None = None
            try:
                with parquet.ParquetWriter(
                    path, schema, compression="zstd", use_dictionary=True, write_statistics=True
                ) as writer:
                    while pending is not None and shard_count < self.shard_row_limit:
                        batch: list[dict[str, object]] = []
                        limit = min(self.row_group_size, self.shard_row_limit - shard_count)
                        while pending is not None and len(batch) < limit:
                            key = _projected_sort_key(pending)
                            if previous is not None and key <= previous:
                                raise CatalogProjectionError(
                                    "Catalog projection produced a duplicate or out-of-order key"
                                )
                            previous = key
                            minimum = key if minimum is None else minimum
                            maximum = key
                            batch.append(pending)
                            read_started = time.monotonic()
                            pending = next(iterator, None)
                            read_seconds += time.monotonic() - read_started
                        arrow_started = time.monotonic()
                        table = arrow.Table.from_pylist(batch, schema=schema)
                        arrow_seconds += time.monotonic() - arrow_started
                        write_started = time.monotonic()
                        writer.write_table(table, row_group_size=self.row_group_size)
                        write_seconds += time.monotonic() - write_started
                        shard_count += len(batch)
                        total += len(batch)
            except CatalogProjectionError:
                raise
            except Exception as error:
                raise CatalogProjectionError(
                    f"cannot write Catalog shard {path.name}: {error}"
                ) from error
            assert minimum is not None and maximum is not None
            verify_started = time.monotonic()
            verified = _verify_shard(
                path,
                schema=schema,
                shard_index=shard_index,
                row_count=shard_count,
                row_group_size=self.row_group_size,
                minimum=minimum,
                maximum=maximum,
            )
            verify_seconds = time.monotonic() - verify_started
            _LOGGER.info(
                "Catalog shard completed run_id=%s shard_index=%d rows=%d bytes=%d "
                "read_seconds=%.3f arrow_seconds=%.3f write_seconds=%.3f "
                "verify_seconds=%.3f elapsed_seconds=%.3f cpu_seconds=%.3f",
                run_id,
                shard_index,
                shard_count,
                verified.size_bytes,
                read_seconds,
                arrow_seconds,
                write_seconds,
                verify_seconds,
                time.monotonic() - shard_started,
                time.thread_time() - shard_cpu_started,
                extra={"event": "catalog.project_shard.completed"},
            )
            shards.append(verified)
        return tuple(shards), total


class CatalogSpoolPrebuilder:
    """Bounded local Catalog shard work whose publication still waits for all Datasets."""

    def __init__(
        self,
        projector: CatalogProjector,
        path: Path,
        run_id: str,
        *,
        stage_shard: Callable[[CatalogShard], ArtifactRef] | None = None,
        projected_rows: Callable[[str, int, int], Iterable[dict[str, object]]] | None = None,
    ) -> None:
        self.projector = projector
        self.path = path
        self.run_id = run_id
        self.works = projector._plan_frozen_shards()
        self._projected_rows = projected_rows
        projector.output_directory.parent.mkdir(parents=True, exist_ok=True)
        self.attempt = Path(
            tempfile.mkdtemp(
                prefix=f".{projector.output_directory.name}.prebuild.",
                dir=projector.output_directory.parent,
            )
        )
        self._executor = ThreadPoolExecutor(
            max_workers=projector.max_parallel_shards,
            thread_name_prefix="recipe-catalog-prebuild",
        )
        self._stage_shard = stage_shard
        self._active: dict[Future[tuple[CatalogShard, ArtifactRef | None]], int] = {}
        self._metrics_lock = Lock()
        self._encoded: dict[int, CatalogShard] = {}
        self._stage_failures = 0
        self._finished: dict[int, CatalogShard] = {}
        self.staged_shards: dict[int, ArtifactRef] = {}
        self._pending = {work.shard_index: work for work in self.works}
        self._closed = False

    def _build(self, work: _CatalogShardWork) -> tuple[CatalogShard, ArtifactRef | None]:
        rows = (
            self.projector._iter_spool_shard(self.path, work)
            if self._projected_rows is None
            else self._iter_projected_shard(work)
        )
        shards, count = self.projector._write_shards(
            rows,
            output_directory=self.attempt,
            run_id=self.run_id,
            initial_shard_index=work.shard_index,
        )
        if count != work.row_count or len(shards) != 1:
            raise CatalogProjectionError("prebuilt Catalog shard differs from frozen range")
        shard = shards[0]
        with self._metrics_lock:
            self._encoded[work.shard_index] = shard
        if self._stage_shard is None:
            return shard, None
        try:
            return shard, self._stage_shard(shard)
        except Exception:
            with self._metrics_lock:
                self._stage_failures += 1
            raise

    def _iter_projected_shard(self, work: _CatalogShardWork) -> Iterator[dict[str, object]]:
        assert self._projected_rows is not None
        expected_columns = set(catalog_arrow_schema(self.projector.query_profile).names)
        for part in work.slices:
            start = 0 if part.after is None else part.after[0] + 1
            count = 0
            for row in self._projected_rows(part.dataset_uri, start, part.end[0]):
                if (
                    not isinstance(row, dict)
                    or set(row) != expected_columns
                    or row.get("dataset_ordinal") != part.dataset_ordinal
                    or row.get("source_order") != start + count
                    or not isinstance(row.get("episode_uid"), str)
                ):
                    raise CatalogProjectionError("Catalog contribution differs from frozen range")
                count += 1
                yield row
            if count != part.row_count:
                raise CatalogProjectionError("Catalog contribution has incomplete range")

    def _record_finished(self, index: int, result: tuple[CatalogShard, ArtifactRef | None]) -> None:
        shard, staged = result
        self._finished[index] = shard
        if staged is not None:
            self.staged_shards[index] = staged

    @property
    def active_count(self) -> int:
        return len(self._active)

    def submit_ready(
        self, ready: Callable[[str, int, int], bool], *, max_pending: int | None = None
    ) -> None:
        """Collect completions even at zero quota; tightening never cancels active readers."""

        if max_pending is not None and (
            not isinstance(max_pending, int) or isinstance(max_pending, bool) or max_pending < 0
        ):
            raise ValueError("max_pending must be a nonnegative integer")
        capacity = self.projector.max_parallel_shards
        if max_pending is not None:
            capacity = min(capacity, max_pending)
        for future, index in tuple(self._active.items()):
            if future.done():
                shard, staged = future.result()
                self._record_finished(index, (shard, staged))
                del self._active[future]
                _LOGGER.info(
                    "Catalog prebuild completed run_id=%s shard_index=%d rows=%d "
                    "bytes=%d active_shards=%d",
                    self.run_id,
                    index,
                    shard.row_count,
                    shard.size_bytes,
                    len(self._active),
                    extra={"event": "catalog.prebuild.completed"},
                )
        for index, work in tuple(self._pending.items()):
            if len(self._active) >= capacity:
                break
            if not all(
                ready(part.dataset_uri, 0 if part.after is None else part.after[0] + 1, part.end[0])
                for part in work.slices
            ):
                continue
            future = self._executor.submit(copy_context().run, self._build, work)
            self._active[future] = work.shard_index
            del self._pending[index]
            _LOGGER.info(
                "Catalog prebuild admitted run_id=%s shard_index=%d rows=%d active_shards=%d",
                self.run_id,
                work.shard_index,
                work.row_count,
                len(self._active),
                extra={"event": "catalog.prebuild.admitted"},
            )

    def finish(self, ready: Callable[[str, int, int], bool]) -> CatalogProjectionResult:
        try:
            while len(self._finished) < len(self.works):
                self.submit_ready(ready)
                if len(self._finished) >= len(self.works):
                    break
                if not self._active:
                    raise CatalogProjectionError("Catalog contributions lack frozen coverage")
                # Collection order is frozen below; completion order must not
                # prevent a free slot from admitting another ready shard.
                wait(tuple(self._active), return_when=FIRST_COMPLETED)
            shards = tuple(self._finished[index] for index in range(len(self.works)))
            previous: tuple[int, int, str] | None = None
            for shard in shards:
                if previous is not None and shard.min_sort_key <= previous:
                    raise CatalogProjectionError("prebuilt Catalog shard order differs")
                previous = shard.max_sort_key
            row_count = sum(shard.row_count for shard in shards)
            if row_count != sum(
                dataset.expected_episode_count for dataset in self.projector.collection.datasets
            ):
                raise CatalogProjectionError("prebuilt Catalog row count differs")
            result = self.projector._commit_attempt(self.attempt, self.run_id, shards, row_count)
            return result
        finally:
            self.close()

    def metrics(self) -> dict[str, int]:
        with self._metrics_lock:
            encoded_shards = len(self._encoded)
            encoded_bytes = sum(shard.size_bytes for shard in self._encoded.values())
            stage_failures = self._stage_failures
        return {
            "catalog_encoded_shards": encoded_shards,
            "catalog_encoded_bytes": encoded_bytes,
            "catalog_stage_failures": stage_failures,
            "catalog_prebuilt_shards": len(self._finished),
            "catalog_prebuilt_bytes": sum(shard.size_bytes for shard in self._finished.values()),
            "catalog_staged_shards": len(self.staged_shards),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)
        if self.attempt.exists():
            shutil.rmtree(self.attempt, ignore_errors=True)


def _projected_sort_key(row: Mapping[str, object]) -> tuple[int, int, str]:
    dataset_ordinal = row.get("dataset_ordinal")
    source_order = row.get("source_order")
    episode_uid = row.get("episode_uid")
    if (
        not isinstance(dataset_ordinal, int)
        or isinstance(dataset_ordinal, bool)
        or not isinstance(source_order, int)
        or isinstance(source_order, bool)
        or not isinstance(episode_uid, str)
    ):
        raise CatalogProjectionError("Catalog projected row has an invalid sort key")
    return dataset_ordinal, source_order, episode_uid


def _verify_shard(
    path: Path,
    *,
    schema: Any,
    shard_index: int,
    row_count: int,
    row_group_size: int,
    minimum: tuple[int, int, str],
    maximum: tuple[int, int, str],
) -> CatalogShard:
    _, parquet = _load_pyarrow()
    try:
        parquet_file = parquet.ParquetFile(path)
        metadata = parquet_file.metadata
        written_schema = parquet_file.schema_arrow
        if not written_schema.equals(schema, check_metadata=False):
            raise CatalogProjectionError(f"Catalog shard schema differs after write: {path.name}")
        if written_schema.metadata != schema.metadata:
            raise CatalogProjectionError(
                f"Catalog shard schema metadata differs after write: {path.name}"
            )
        if metadata.num_rows != row_count:
            raise CatalogProjectionError(
                f"Catalog shard row count differs after write: {path.name}"
            )
        if any(
            metadata.row_group(index).num_rows > row_group_size
            for index in range(metadata.num_row_groups)
        ):
            raise CatalogProjectionError(
                f"Catalog shard contains oversized row groups: {path.name}"
            )
        size_bytes = path.stat().st_size
        sha256 = sha256_file(path)
    except CatalogProjectionError:
        raise
    except Exception as error:
        raise CatalogProjectionError(f"cannot verify Catalog shard {path}: {error}") from error
    return CatalogShard(
        shard_index=shard_index,
        file_name=path.name,
        path=path,
        row_count=row_count,
        size_bytes=size_bytes,
        sha256=sha256,
        min_sort_key=minimum,
        max_sort_key=maximum,
    )


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _load_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("Catalog Parquet support requires the 'lerobot' extra") from error
    return arrow, parquet
