"""Governance Sidecar materialization and atomic exact-key replacement."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

from recipe.common.core.contracts import canonical_bytes
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.layout import import_root
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactState,
    ArtifactStore,
    ProducerIdentity,
    StorageNotFoundError,
    StorageRole,
    VerificationLevel,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.file_work import FileWorkQueue
from recipe.govern.governance._local_artifacts import retain_verified_data_files
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.governance.errors import GovernancePublicationConflict, GovernanceSchemaError
from recipe.govern.governance.finalization import (
    GovernanceDatasetStats,
    GovernanceRowSpool,
    governance_row_digest,
)
from recipe.govern.governance.paths import (
    governance_file_key,
    governance_part_key,
    governance_shard_manifest_key,
    join_dataset_uri,
)
from recipe.govern.governance.schema import (
    GovernanceCounts,
    GovernanceFileIdentity,
    GovernanceFileMetadata,
    GovernanceFormat,
    GovernanceRow,
    _stream_parquet_records,
    _write_canonical_governance_records,
    _write_parquet_batches,
    stream_governance_file,
)
from recipe.govern.governance.sharding import GovernancePart, GovernanceShardManifest

DEFAULT_GOVERNANCE_SINGLE_FILE_ROW_LIMIT = 5_000_000
DEFAULT_GOVERNANCE_SINGLE_FILE_SIZE_LIMIT = 4 * 1024**3
DEFAULT_GOVERNANCE_PART_ROW_LIMIT = 1_000_000
_PROCESS_SEAL_MIN_ROWS = 2 * 65_536
_LOGGER = logging.getLogger(__name__)


def _write_spooled_governance_file(
    path: Path,
    *,
    metadata: GovernanceFileMetadata,
    spool: GovernanceRowSpool,
    after: tuple[int, str] | None = None,
    end: tuple[int, str] | None = None,
    row_batch_size: int | None = None,
) -> ArtifactIdentity:
    if metadata.storage_format is GovernanceFormat.PARQUET:
        return _write_parquet_batches(
            path,
            metadata,
            spool.dataset_parquet_batches(
                metadata.identity.dataset_uri,
                identity=metadata.identity,
                schema_descriptor=metadata.schema_descriptor,
                after=after,
                end=end,
                row_batch_size=1024 if row_batch_size is None else row_batch_size,
            ),
            **({} if row_batch_size is None else {"row_group_size": row_batch_size}),
        )
    return _write_canonical_governance_records(
        path,
        metadata=metadata,
        records=spool.dataset_records(
            metadata.identity.dataset_uri,
            identity=metadata.identity,
            schema_descriptor=metadata.schema_descriptor,
            after=after,
            end=end,
        ),
    )


def _verify_local_governance_file(
    path: Path,
    metadata: GovernanceFileMetadata,
    expected_digests: Iterable[bytes],
    *,
    row_batch_size: int | None = None,
) -> None:
    if metadata.storage_format is GovernanceFormat.PARQUET:
        _verify_local_parquet_records(
            path, metadata, expected_digests, row_batch_size=row_batch_size
        )
        return
    try:
        observed_metadata, observed_rows = stream_governance_file(
            path, storage_format=metadata.storage_format
        )
        if observed_metadata != metadata:
            raise GovernanceSchemaError("Governance read-back metadata differs")
        missing = object()
        observed_count = 0
        observed_counts = {state: 0 for state in metadata.counts.to_dict()}
        for actual, expected in zip_longest(observed_rows, expected_digests, fillvalue=missing):
            if not isinstance(actual, GovernanceRow) or governance_row_digest(actual) != expected:
                raise GovernanceSchemaError("Governance read-back row differs")
            observed_count += 1
            observed_counts[actual.episode_state.value] += 1
        if observed_count != metadata.row_count or observed_counts != metadata.counts.to_dict():
            raise GovernanceSchemaError("Governance read-back counts differ")
    except GovernanceSchemaError as error:
        raise DataInvariantError(
            "Governance file read-back differs from materialized input"
        ) from error


def _verify_local_parquet_records(
    path: Path,
    metadata: GovernanceFileMetadata,
    expected_digests: Iterable[bytes],
    *,
    row_batch_size: int | None,
) -> None:
    """Compare every column to hashes of the already validated materialized input."""
    try:
        kwargs = {} if row_batch_size is None else {"row_batch_size": row_batch_size}
        observed_metadata, records = _stream_parquet_records(path, **kwargs)
        if observed_metadata != metadata:
            raise GovernanceSchemaError("Governance read-back metadata differs")
        missing = object()
        count = 0
        counts = {state: 0 for state in metadata.counts.to_dict()}
        for record, expected in zip_longest(records, expected_digests, fillvalue=missing):
            if not isinstance(record, dict):
                raise GovernanceSchemaError("Governance read-back row count differs")
            record["artifact_refs"] = [json.loads(value) for value in record["artifact_refs"]]
            record["derived_artifacts"] = [
                json.loads(value) for value in record.get("derived_artifacts", [])
            ]
            if hashlib.sha256(canonical_bytes(record)).digest() != expected:
                # Older legal encodings can differ in optional nulls or ordering.
                # Retain the original reader's normalization on this rare path.
                normalized = GovernanceRow.from_file_dict(
                    record,
                    identity=metadata.identity,
                    schema_descriptor=metadata.schema_descriptor,
                )
                if governance_row_digest(normalized) != expected:
                    raise GovernanceSchemaError("Governance read-back row differs")
            count += 1
            counts[record["episode_state"]] += 1
        if count != metadata.row_count or counts != metadata.counts.to_dict():
            raise GovernanceSchemaError("Governance read-back counts differ")
    except (GovernanceSchemaError, ValueError, TypeError, KeyError) as error:
        raise DataInvariantError(
            "Governance file read-back differs from materialized input"
        ) from error


@contextmanager
def _timed_write_step(operation: str, *, run_id: str, dataset_uri: str) -> Iterator[None]:
    started = time.monotonic()
    cpu_started = time.thread_time()
    _LOGGER.info(
        "Governance write step started run_id=%s dataset_uri=%s operation=%s",
        run_id,
        dataset_uri,
        operation,
        extra={
            "event": "governance.write_step.started",
            "component": "governance",
            "operation": operation,
        },
    )
    try:
        yield
    except BaseException:
        _LOGGER.exception(
            "Governance write step failed run_id=%s dataset_uri=%s "
            "operation=%s elapsed_seconds=%.3f cpu_seconds=%.3f",
            run_id,
            dataset_uri,
            operation,
            time.monotonic() - started,
            time.thread_time() - cpu_started,
            extra={
                "event": "governance.write_step.failed",
                "component": "governance",
                "operation": operation,
            },
        )
        raise
    _LOGGER.info(
        "Governance write step completed run_id=%s dataset_uri=%s "
        "operation=%s elapsed_seconds=%.3f cpu_seconds=%.3f",
        run_id,
        dataset_uri,
        operation,
        time.monotonic() - started,
        time.thread_time() - cpu_started,
        extra={
            "event": "governance.write_step.completed",
            "component": "governance",
            "operation": operation,
        },
    )


@dataclass(frozen=True, slots=True)
class GovernanceWriteResult:
    """One fully verified Governance file atomically published at its run key."""

    metadata: GovernanceFileMetadata
    artifact_ref: ArtifactRef
    output_form: str = "single"
    part_artifact_refs: tuple[ArtifactRef, ...] = ()
    local_data_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if self.output_form not in {"single", "sharded"}:
            raise ValueError("output_form must be 'single' or 'sharded'")
        if self.output_form == "single" and self.part_artifact_refs:
            raise ValueError("single Governance output cannot contain part artifacts")
        if self.output_form == "sharded" and not self.part_artifact_refs:
            raise ValueError("sharded Governance output requires part artifacts")
        if self.local_data_paths and len(self.local_data_paths) != self.part_count:
            raise ValueError("retained Governance data paths must match the published data files")

    @property
    def part_count(self) -> int:
        return len(self.part_artifact_refs) if self.output_form == "sharded" else 1

    @property
    def identity(self) -> GovernanceFileIdentity:
        return self.metadata.identity

    @property
    def row_count(self) -> int:
        return self.metadata.row_count

    @property
    def counts(self) -> GovernanceCounts:
        return self.metadata.counts


class GovernanceWriter:
    """Build and verify a bounded-memory single-file or sharded Sidecar."""

    def __init__(
        self,
        store: ArtifactStore,
        *,
        scratch_root: str | Path,
        single_file_row_limit: int = DEFAULT_GOVERNANCE_SINGLE_FILE_ROW_LIMIT,
        single_file_size_limit: int = DEFAULT_GOVERNANCE_SINGLE_FILE_SIZE_LIMIT,
        part_row_limit: int = DEFAULT_GOVERNANCE_PART_ROW_LIMIT,
        file_work: FileWorkQueue | None = None,
        publication_root_uri: str | None = None,
        row_batch_size: int | None = None,
        file_work_concurrency: int | None = None,
    ) -> None:
        self._store = store
        self._publication_root_uri = publication_root_uri
        self._scratch_root = Path(scratch_root).expanduser()
        self._single_file_row_limit = _positive_int(single_file_row_limit, "single_file_row_limit")
        self._single_file_size_limit = _positive_int(
            single_file_size_limit, "single_file_size_limit"
        )
        self._part_row_limit = _positive_int(part_row_limit, "part_row_limit")
        self._file_work = file_work
        self._row_batch_size = (
            None if row_batch_size is None else _positive_int(row_batch_size, "row_batch_size")
        )
        self._file_work_concurrency = (
            None
            if file_work_concurrency is None
            else _positive_int(file_work_concurrency, "file_work_concurrency")
        )
        try:
            self._scratch_root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ConfigurationError(
                f"cannot create Governance scratch root {self._scratch_root}: {error}"
            ) from error
        if not self._scratch_root.is_dir():
            raise ConfigurationError(
                f"Governance scratch root is not a directory: {self._scratch_root}"
            )

    def write_file(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
        rows: Iterable[GovernanceRow],
        expected_episode_refs: Iterable[EpisodeRef],
        storage_format: GovernanceFormat,
        schema_descriptor: GovernanceSchemaDescriptor | None = None,
        retain_local_root: Path | None = None,
        source_spool_path: Path | None = None,
        presealed_parts: dict[int, ArtifactRef] | None = None,
    ) -> GovernanceWriteResult:
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=f".{identity.run_id}."
        ) as directory:
            attempt = Path(directory)
            with GovernanceRowSpool(
                source_spool_path or attempt / "rows.sqlite3",
                read_only=source_spool_path is not None,
            ) as spool:
                with _timed_write_step(
                    "spool_and_coverage", run_id=identity.run_id, dataset_uri=manifest.dataset_uri
                ):
                    if source_spool_path is None:
                        spool.append_rows(rows, dataset_uri=manifest.dataset_uri, identity=identity)
                        spool.append_expected_refs(
                            expected_episode_refs, dataset_uri=manifest.dataset_uri
                        )
                        stats = spool.validate_coverage(manifest=manifest, identity=identity)
                    else:
                        stats = spool.validate_ordered_coverage(
                            manifest=manifest,
                            identity=identity,
                            expected_episode_refs=expected_episode_refs,
                        )
                metadata = GovernanceFileMetadata(
                    identity=identity,
                    storage_format=storage_format,
                    row_count=stats.row_count,
                    counts=stats.counts,
                    schema_descriptor=schema_descriptor or GovernanceSchemaDescriptor(),
                )
                sharded = (
                    stats.row_count > self._single_file_row_limit
                    or stats.payload_size_bytes > self._single_file_size_limit
                )
                self._reject_conflicting_output_form(
                    manifest=manifest,
                    identity=identity,
                    storage_format=storage_format,
                    sharded=sharded,
                )
                if sharded:
                    return self._write_sharded(
                        attempt=attempt,
                        spool=spool,
                        manifest=manifest,
                        metadata=metadata,
                        retain_local_root=retain_local_root,
                        presealed_parts=presealed_parts or {},
                    )
                return self._write_single(
                    attempt=attempt,
                    spool=spool,
                    manifest=manifest,
                    metadata=metadata,
                    retain_local_root=retain_local_root,
                )

    def _write_single(
        self,
        *,
        attempt: Path,
        spool: GovernanceRowSpool,
        manifest: DatasetManifest,
        metadata: GovernanceFileMetadata,
        retain_local_root: Path | None,
    ) -> GovernanceWriteResult:
        with nullcontext() if self._file_work is None else self._file_work.permit():
            identity = metadata.identity
            local_path = attempt / f"{identity.run_id}.{metadata.storage_format.value}"
            with _timed_write_step(
                "encode", run_id=identity.run_id, dataset_uri=manifest.dataset_uri
            ):
                local_identity = _write_spooled_governance_file(
                    local_path,
                    metadata=metadata,
                    spool=spool,
                    row_batch_size=self._row_batch_size,
                )
            with _timed_write_step(
                "verify", run_id=identity.run_id, dataset_uri=manifest.dataset_uri
            ):
                self._verify_local(
                    local_path, metadata, spool.dataset_row_digests(manifest.dataset_uri)
                )
            key = governance_file_key(identity.run_id, metadata.storage_format)
            artifact_ref = self._publish_local(
                local_path,
                manifest=manifest,
                key=key,
                run_id=identity.run_id,
                expected_identity=local_identity,
            )
            with _timed_write_step(
                "retain_local", run_id=identity.run_id, dataset_uri=manifest.dataset_uri
            ):
                local_data_paths = retain_verified_data_files((local_path,), retain_local_root)
            return GovernanceWriteResult(
                metadata=metadata,
                artifact_ref=artifact_ref,
                local_data_paths=local_data_paths,
            )

    def _write_sharded(
        self,
        *,
        attempt: Path,
        spool: GovernanceRowSpool,
        manifest: DatasetManifest,
        metadata: GovernanceFileMetadata,
        retain_local_root: Path | None,
        presealed_parts: dict[int, ArtifactRef],
    ) -> GovernanceWriteResult:
        identity = metadata.identity
        manifest_location = self._store.parse_location(
            join_dataset_uri(
                self._publication_root(manifest), governance_shard_manifest_key(identity.run_id)
            ),
            role=StorageRole.GOVERNANCE,
        )
        try:
            self._store.stat(manifest_location)
        except StorageNotFoundError:
            recover_uncommitted_parts = True
        else:
            recover_uncommitted_parts = False
        with _timed_write_step(
            "part_ranges", run_id=identity.run_id, dataset_uri=manifest.dataset_uri
        ):
            ranges = tuple(
                spool.dataset_part_ranges(manifest.dataset_uri, row_limit=self._part_row_limit)
            )

        def prepare_part(
            indexed_range: tuple[
                int,
                tuple[
                    tuple[int, str] | None, tuple[int, str], tuple[int, str], GovernanceDatasetStats
                ],
            ],
        ) -> tuple[Path | None, str, GovernancePart, ArtifactRef | None]:
            part_index, (after, start, end, stats) = indexed_range
            part_metadata = GovernanceFileMetadata(
                identity=identity,
                storage_format=metadata.storage_format,
                row_count=stats.row_count,
                counts=stats.counts,
                schema_descriptor=metadata.schema_descriptor,
            )
            key = governance_part_key(identity.run_id, part_index, metadata.storage_format)
            local_path = attempt / Path(key).name
            recovered = presealed_parts.get(part_index)
            if recovered is not None:
                if (
                    start[0] != part_index * self._part_row_limit
                    or end[0] != (part_index + 1) * self._part_row_limit - 1
                    or stats.row_count != self._part_row_limit
                ):
                    raise DataInvariantError("presealed Governance part range changed")
                expected_location = self._store.parse_location(
                    join_dataset_uri(self._publication_root(manifest), key),
                    role=StorageRole.GOVERNANCE,
                )
                if (
                    recovered.location != expected_location
                    or not self._store.verify(recovered, level=VerificationLevel.IDENTITY).valid
                ):
                    raise DataInvariantError("presealed Governance part identity is invalid")
            elif recover_uncommitted_parts:
                with GovernanceRowSpool(spool.path, read_only=True) as part_spool:
                    recovered = self._recover_uncommitted_part(
                        local_path,
                        manifest=manifest,
                        key=key,
                        expected_metadata=part_metadata,
                        expected_digests=part_spool.dataset_row_digests_range(
                            manifest.dataset_uri, after=after, end=end
                        ),
                    )
            if recovered is not None:
                local_identity = recovered.identity
                assert local_identity is not None
                prepared_path: Path | None = None if part_index in presealed_parts else local_path
            else:
                with GovernanceRowSpool(spool.path, read_only=True) as part_spool:
                    with _timed_write_step(
                        f"part_encode_{part_index:05d}",
                        run_id=identity.run_id,
                        dataset_uri=manifest.dataset_uri,
                    ):
                        local_identity = _write_spooled_governance_file(
                            local_path,
                            metadata=part_metadata,
                            spool=part_spool,
                            after=after,
                            end=end,
                            row_batch_size=self._row_batch_size,
                        )
                    with _timed_write_step(
                        f"part_verify_{part_index:05d}",
                        run_id=identity.run_id,
                        dataset_uri=manifest.dataset_uri,
                    ):
                        self._verify_local(
                            local_path,
                            part_metadata,
                            part_spool.dataset_row_digests_range(
                                manifest.dataset_uri, after=after, end=end
                            ),
                        )
                prepared_path = local_path
            part = GovernancePart(
                path=key,
                row_count=stats.row_count,
                size_bytes=local_identity.size_bytes,
                sha256=local_identity.sha256,
                min_episode_index=start[0],
                max_episode_index=end[0],
            )
            return prepared_path, key, part, recovered

        # Parts may have been presealed during execution. The manifest remains
        # the Dataset publication barrier after every part identity is verified.
        def publish_part(
            item: tuple[Path | None, str, GovernancePart, ArtifactRef | None],
        ) -> ArtifactRef:
            part_path, key, prepared, recovered = item
            if recovered is not None:
                part_ref = recovered
            else:
                assert part_path is not None
                part_ref = self._publish_local(
                    part_path,
                    manifest=manifest,
                    key=key,
                    run_id=identity.run_id,
                    kind="governance_sidecar_part",
                    expected_identity=ArtifactIdentity(prepared.size_bytes, prepared.sha256),
                )
            if part_ref.identity != ArtifactIdentity(prepared.size_bytes, prepared.sha256):
                raise DataInvariantError(
                    "published Governance part identity differs from locally verified bytes"
                )
            return part_ref

        def build_and_publish(
            indexed_range: Any,
        ) -> tuple[tuple[Path | None, str, GovernancePart, ArtifactRef | None], ArtifactRef]:
            prepared = prepare_part(indexed_range)
            return prepared, publish_part(prepared)

        prepared_parts = []
        part_refs = []
        if self._file_work is None:
            for indexed_range in enumerate(ranges):
                prepared, ref = build_and_publish(indexed_range)
                prepared_parts.append(prepared)
                part_refs.append(ref)
        else:
            from collections import deque

            active: deque[Any] = deque()
            for indexed_range in enumerate(ranges):
                active.append(self._file_work.submit(build_and_publish, indexed_range))
                if len(active) >= min(
                    self._file_work.capacity,
                    self._file_work_concurrency or self._file_work.capacity,
                ):
                    prepared, ref = active.popleft().result()
                    prepared_parts.append(prepared)
                    part_refs.append(ref)
            while active:
                prepared, ref = active.popleft().result()
                prepared_parts.append(prepared)
                part_refs.append(ref)
        parts = [prepared for _, _, prepared, _ in prepared_parts]
        if set(presealed_parts) - set(range(len(parts))):
            raise DataInvariantError("presealed Governance parts exceed Dataset coverage")
        shard_manifest = GovernanceShardManifest.create(
            dataset_id=identity.dataset_id,
            run_id=identity.run_id,
            storage_format=metadata.storage_format,
            row_count_total=metadata.row_count,
            parts=tuple(parts),
        )
        manifest_path = attempt / "_manifest.json"
        manifest_payload = shard_manifest.to_bytes()
        manifest_path.write_bytes(manifest_payload)
        manifest_identity = ArtifactIdentity(
            len(manifest_payload), hashlib.sha256(manifest_payload).hexdigest()
        )
        manifest_ref = self._publish_local(
            manifest_path,
            manifest=manifest,
            key=governance_shard_manifest_key(identity.run_id),
            run_id=identity.run_id,
            kind="governance_sidecar_manifest",
            expected_identity=manifest_identity,
        )
        with _timed_write_step(
            "retain_local", run_id=identity.run_id, dataset_uri=manifest.dataset_uri
        ):
            local_data_paths = retain_verified_data_files(
                (local_path for local_path, _, _, _ in prepared_parts if local_path is not None),
                retain_local_root,
            )
        return GovernanceWriteResult(
            metadata=metadata,
            artifact_ref=manifest_ref,
            output_form="sharded",
            part_artifact_refs=tuple(part_refs),
            local_data_paths=local_data_paths,
        )

    def publish_presealed_parts(
        self,
        *,
        manifest: DatasetManifest,
        metadata: GovernanceFileMetadata,
        part_refs: tuple[ArtifactRef, ...],
    ) -> GovernanceWriteResult:
        """Commit a manifest after all deterministic part ranges were sealed."""

        identity = metadata.identity
        if metadata.row_count <= 0 or not part_refs:
            raise DataInvariantError("presealed Governance publication has no rows")
        self._reject_conflicting_output_form(
            manifest=manifest,
            identity=identity,
            storage_format=metadata.storage_format,
            sharded=True,
        )
        parts: list[GovernancePart] = []
        remaining = metadata.row_count
        for index, ref in enumerate(part_refs):
            count = min(self._part_row_limit, remaining)
            if count <= 0:
                raise DataInvariantError("presealed Governance parts exceed Dataset coverage")
            key = governance_part_key(identity.run_id, index, metadata.storage_format)
            expected_location = self._store.parse_location(
                join_dataset_uri(self._publication_root(manifest), key),
                role=StorageRole.GOVERNANCE,
            )
            if (
                ref.location != expected_location
                or ref.identity is None
                or not self._store.verify(ref, level=VerificationLevel.IDENTITY).valid
            ):
                raise DataInvariantError("presealed Governance part identity is invalid")
            parts.append(
                GovernancePart(
                    path=key,
                    row_count=count,
                    size_bytes=ref.identity.size_bytes,
                    sha256=ref.identity.sha256,
                    min_episode_index=index * self._part_row_limit,
                    max_episode_index=index * self._part_row_limit + count - 1,
                )
            )
            remaining -= count
        if remaining:
            raise DataInvariantError("presealed Governance parts have incomplete Dataset coverage")
        shard_manifest = GovernanceShardManifest.create(
            dataset_id=identity.dataset_id,
            run_id=identity.run_id,
            storage_format=metadata.storage_format,
            row_count_total=metadata.row_count,
            parts=tuple(parts),
        )
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=f".{identity.run_id}.manifest."
        ) as directory:
            manifest_path = Path(directory) / "_manifest.json"
            payload = shard_manifest.to_bytes()
            manifest_path.write_bytes(payload)
            manifest_ref = self._publish_local(
                manifest_path,
                manifest=manifest,
                key=governance_shard_manifest_key(identity.run_id),
                run_id=identity.run_id,
                kind="governance_sidecar_manifest",
                expected_identity=ArtifactIdentity(
                    len(payload), hashlib.sha256(payload).hexdigest()
                ),
            )
        return GovernanceWriteResult(
            metadata=metadata,
            artifact_ref=manifest_ref,
            output_form="sharded",
            part_artifact_refs=part_refs,
        )

    def seal_part(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
        source_spool_path: Path,
        part_index: int,
        after: tuple[int, str] | None,
        end: tuple[int, str],
        expected_rows: int,
        storage_format: GovernanceFormat,
        schema_descriptor: GovernanceSchemaDescriptor,
    ) -> ArtifactRef:
        """Publish one verified prefix part before the Dataset manifest exists."""

        with (
            nullcontext() if self._file_work is None else self._file_work.permit(),
            tempfile.TemporaryDirectory(
                dir=self._scratch_root, prefix=f".{identity.run_id}.seal."
            ) as directory,
            GovernanceRowSpool(source_spool_path, read_only=True) as spool,
        ):
            with _timed_write_step(
                f"preseal_stats_{part_index:05d}",
                run_id=identity.run_id,
                dataset_uri=manifest.dataset_uri,
            ):
                stats = spool.range_stats(manifest.dataset_uri, after=after, end=end)
            if stats.row_count != expected_rows:
                raise DataInvariantError("Governance seal range is incomplete")
            metadata = GovernanceFileMetadata(
                identity=identity,
                storage_format=storage_format,
                row_count=stats.row_count,
                counts=stats.counts,
                schema_descriptor=schema_descriptor,
            )
            key = governance_part_key(identity.run_id, part_index, storage_format)
            path = Path(directory) / Path(key).name
            with _timed_write_step(
                f"preseal_recover_{part_index:05d}",
                run_id=identity.run_id,
                dataset_uri=manifest.dataset_uri,
            ):
                recovered = self._recover_uncommitted_part(
                    path,
                    manifest=manifest,
                    key=key,
                    expected_metadata=metadata,
                    expected_digests=spool.dataset_row_digests_range(
                        manifest.dataset_uri, after=after, end=end
                    ),
                )
            if recovered is not None:
                return recovered
            if metadata.row_count >= _PROCESS_SEAL_MIN_ROWS:
                with _timed_write_step(
                    f"preseal_materialize_{part_index:05d}",
                    run_id=identity.run_id,
                    dataset_uri=manifest.dataset_uri,
                ):
                    local_identity = self._seal_part_in_process(
                        path, metadata, spool, after=after, end=end
                    )
            else:
                with _timed_write_step(
                    f"preseal_encode_{part_index:05d}",
                    run_id=identity.run_id,
                    dataset_uri=manifest.dataset_uri,
                ):
                    local_identity = _write_spooled_governance_file(
                        path,
                        metadata=metadata,
                        spool=spool,
                        after=after,
                        end=end,
                        row_batch_size=self._row_batch_size,
                    )
                with _timed_write_step(
                    f"preseal_verify_{part_index:05d}",
                    run_id=identity.run_id,
                    dataset_uri=manifest.dataset_uri,
                ):
                    self._verify_local(
                        path,
                        metadata,
                        spool.dataset_row_digests_range(manifest.dataset_uri, after=after, end=end),
                    )
            return self._publish_local(
                path,
                manifest=manifest,
                key=key,
                run_id=identity.run_id,
                kind="governance_sidecar_part",
                expected_identity=local_identity,
            )

    def _recover_uncommitted_part(
        self,
        path: Path,
        *,
        manifest: DatasetManifest,
        key: str,
        expected_metadata: GovernanceFileMetadata,
        expected_digests: Iterable[bytes],
    ) -> ArtifactRef | None:
        """Reuse an exact-key part left by a failed manifest-last publication."""

        location = self._store.parse_location(
            join_dataset_uri(self._publication_root(manifest), key),
            role=StorageRole.GOVERNANCE,
        )
        try:
            before = self._store.stat(location)
        except StorageNotFoundError:
            return None
        digest = hashlib.sha256()
        size_bytes = 0
        try:
            with (
                self._store.open_reader(location, expected_version=before.version) as source,
                path.open("wb") as output,
            ):
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size_bytes += len(chunk)
            after = self._store.stat(location)
            if (
                after.version != before.version
                or size_bytes != after.size_bytes
                or (after.sha256 is not None and after.sha256 != digest.hexdigest())
            ):
                raise DataInvariantError("Governance part changed during recovery")
            self._verify_local(path, expected_metadata, expected_digests)
        except (GovernanceSchemaError, DataInvariantError):
            path.unlink(missing_ok=True)
            return None
        return ArtifactRef(
            location=location,
            kind="governance_sidecar_part",
            size_bytes=size_bytes,
            state=ArtifactState.VERIFIED,
            sha256=digest.hexdigest(),
            version=after.version,
            producer=ProducerIdentity(
                run_id=expected_metadata.identity.run_id,
                stage_name="governance_sidecar",
            ),
        )

    def _verify_local(
        self,
        path: Path,
        metadata: GovernanceFileMetadata,
        expected_digests: Iterable[bytes],
    ) -> None:
        _verify_local_governance_file(
            path, metadata, expected_digests, row_batch_size=self._row_batch_size
        )

    def _seal_part_in_process(
        self,
        path: Path,
        metadata: GovernanceFileMetadata,
        spool: GovernanceRowSpool,
        *,
        after: tuple[int, str] | None,
        end: tuple[int, str],
    ) -> ArtifactIdentity:
        source_root = import_root()
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(source_root), environment.get("PYTHONPATH", ""))
        )
        request: dict[str, object] = {
            "path": str(path.resolve()),
            "spool": str(spool.path.resolve()),
            "metadata": metadata.to_dict(),
            "after": after,
            "end": end,
        }
        if self._row_batch_size is not None:
            request["row_batch_size"] = self._row_batch_size
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "recipe.govern.governance._part_seal_worker"],
                input=json.dumps(request),
                cwd=source_root,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            raise DataInvariantError(
                "Governance part materialization/read-back process could not start"
            ) from error
        if completed.returncode:
            raise DataInvariantError(
                "Governance part materialization/read-back failed "
                f"(process {completed.returncode}): {completed.stderr[-4096:]}"
            )
        try:
            result = json.loads(completed.stdout)
        except ValueError as error:
            raise DataInvariantError("Governance read-back validation reply is invalid") from error
        if (
            not isinstance(result, dict)
            or set(result) != {"row_count", "cpu_seconds", "max_rss_bytes", "size_bytes", "sha256"}
            or type(result["row_count"]) is not int
            or result["row_count"] != metadata.row_count
            or type(result["cpu_seconds"]) not in (int, float)
            or not 0 <= result["cpu_seconds"] < float("inf")
            or type(result["max_rss_bytes"]) is not int
            or result["max_rss_bytes"] < 0
            or type(result["size_bytes"]) is not int
            or result["size_bytes"] <= 0
            or not isinstance(result["sha256"], str)
            or len(result["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in result["sha256"])
        ):
            raise DataInvariantError("Governance read-back validation reply is invalid")
        try:
            observed_size = path.stat().st_size
        except OSError as error:
            raise DataInvariantError("Governance read-back validation output is missing") from error
        if observed_size != result["size_bytes"]:
            raise DataInvariantError("Governance read-back validation output size differs")
        _LOGGER.info(
            "Governance part materialization completed run_id=%s dataset_uri=%s rows=%d "
            "worker_cpu_seconds=%.3f worker_max_rss_bytes=%d",
            metadata.identity.run_id,
            metadata.identity.dataset_uri,
            metadata.row_count,
            result["cpu_seconds"],
            result["max_rss_bytes"],
            extra={"event": "governance.part_seal.completed"},
        )
        return ArtifactIdentity(result["size_bytes"], result["sha256"])

    def _publish_local(
        self,
        path: Path,
        *,
        manifest: DatasetManifest,
        key: str,
        run_id: str,
        kind: str = "governance_sidecar",
        expected_identity: ArtifactIdentity | None = None,
    ) -> ArtifactRef:
        if expected_identity is None:
            with _timed_write_step("hash", run_id=run_id, dataset_uri=manifest.dataset_uri):
                identity = compute_file_identity(path)
        else:
            identity = expected_identity
        target = self._store.parse_location(
            join_dataset_uri(self._publication_root(manifest), key), role=StorageRole.GOVERNANCE
        )
        _LOGGER.info(
            "Governance upload size run_id=%s dataset_uri=%s bytes=%d key=%s",
            run_id,
            manifest.dataset_uri,
            identity.size_bytes,
            key,
            extra={"event": "governance.upload.size", "component": "governance"},
        )
        with _timed_write_step("publish", run_id=run_id, dataset_uri=manifest.dataset_uri):
            artifact_ref = self._store.replace_file(
                path,
                target,
                identity,
                kind=kind,
                producer=ProducerIdentity(
                    run_id=run_id,
                    stage_name="governance_sidecar",
                ),
            )
        if artifact_ref.identity != identity:
            raise DataInvariantError("published Governance file identity differs from local bytes")
        return artifact_ref

    def _reject_conflicting_output_form(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
        storage_format: GovernanceFormat,
        sharded: bool,
    ) -> None:
        conflicting_key = (
            governance_file_key(identity.run_id, storage_format)
            if sharded
            else governance_shard_manifest_key(identity.run_id)
        )
        location = self._store.parse_location(
            join_dataset_uri(self._publication_root(manifest), conflicting_key),
            role=StorageRole.GOVERNANCE,
        )
        try:
            self._store.stat(location)
        except StorageNotFoundError:
            return
        raise GovernancePublicationConflict(
            "the same run_id already exists in the conflicting Governance output form: "
            f"{location.uri}"
        )

    def _publication_root(self, manifest: DatasetManifest) -> str:
        return self._publication_root_uri or manifest.dataset_uri


def _positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value
