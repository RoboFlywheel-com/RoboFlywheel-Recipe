"""Worker-owned global key checks and columnar assembly of verified ranges."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core import DatasetManifest
from recipe.common.core.contracts import canonical_bytes
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ArtifactRef, StorageRole
from recipe.common.storage._io import compute_file_identity
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
from recipe.govern.governance.annotation.materialization import (
    ANNOTATION_PARQUET_ROW_GROUP_SIZE,
    AnnotationCounts,
    AnnotationFileSummary,
    _iter_parquet,
)
from recipe.govern.governance.catalog.schema import catalog_arrow_schema
from recipe.govern.governance.range_replay import (
    ReplayRangeArtifacts,
    ReplayRangeCapacityError,
    ReplayRangeRequest,
)
from recipe.govern.governance.schema import (
    _METADATA_KEY,
    GovernanceCounts,
    GovernanceFileMetadata,
    _parquet_metadata,
    governance_arrow_schema,
)

if TYPE_CHECKING:
    from recipe.common.storage import ArtifactStore


@dataclass(frozen=True, slots=True)
class ReplayRangeSeal:
    input_digest: str
    task_ids: tuple[str, ...]
    row_count: int
    first_order: int
    last_order: int

    @classmethod
    def from_request(cls, request: ReplayRangeRequest) -> ReplayRangeSeal:
        return cls(
            request.digest,
            tuple(item.task.task_id for item in request.tasks),
            sum(len(item.task.episode_refs) for item in request.tasks),
            request.tasks[0].task.episode_refs[0].source_ref.source_order,
            request.tasks[-1].task.episode_refs[-1].source_ref.source_order,
        )


@dataclass(frozen=True, slots=True)
class AssembledReplayDataset:
    metadata: GovernanceFileMetadata
    annotation_counts: AnnotationCounts
    governance: ArtifactRef
    annotations: ArtifactRef | None
    catalog: ArtifactRef
    governance_payload_bytes: int
    annotation_payload_bytes: int


def assemble_replay_ranges(
    manifest: DatasetManifest,
    expected: tuple[ReplayRangeSeal, ...],
    ranges: tuple[ReplayRangeArtifacts, ...],
    *,
    store: ArtifactStore,
    scratch_root: Path,
    output_prefix: str,
    budget_bytes: int,
) -> AssembledReplayDataset:
    """Assemble unchanged public schemas without returning wide rows to a coordinator."""
    import pyarrow.parquet as pq

    if not ranges or len(ranges) != len(expected):
        raise DataInvariantError("range assembly lacks expected ranges")
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError("range assembly byte budget must be positive")
    if budget_bytes < 16 * 1024**2:
        raise DataInvariantError("range assembly budget cannot cover fixed workspace")
    identity, profile = ranges[0].metadata.identity, ranges[0].catalog_profile
    if identity.dataset_id != manifest.dataset_id or identity.dataset_uri != manifest.dataset_uri:
        raise DataInvariantError("range assembly Dataset differs")
    tasks: set[str] = set()
    previous = -1
    row_count = 0
    for seal, result in zip(expected, ranges, strict=True):
        if (
            result.input_digest != seal.input_digest
            or result.task_ids != seal.task_ids
            or result.metadata.row_count != seal.row_count
            or result.first_order != seal.first_order
            or result.last_order != seal.last_order
            or result.first_order <= previous
            or result.last_order < result.first_order
            or result.metadata.identity != identity
            or result.catalog_profile != profile
            or tasks.intersection(result.task_ids)
        ):
            raise DataInvariantError("range assembly input identity, order or coverage differs")
        tasks.update(result.task_ids)
        previous = result.last_order
        row_count += result.metadata.row_count
    if row_count != manifest.expected_episode_count:
        raise DataInvariantError("range assembly lacks complete Dataset coverage")
    counts = GovernanceCounts(
        *(
            sum(getattr(result.metadata.counts, key) for result in ranges)
            for key in ("active", "filtered", "failed", "skipped")
        )
    )
    metadata = GovernanceFileMetadata(
        identity, ranges[0].metadata.storage_format, row_count, counts, profile.governance_schema
    )
    annotation_counts = AnnotationCounts(
        *(
            sum(getattr(result.annotation_counts, key) for result in ranges)
            for key in (
                "derivation_result_count",
                "non_empty_result_count",
                "empty_result_count",
                "child_row_count",
                "annotation_row_count",
            )
        )
    )
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root, prefix="replay-assembly-") as directory:
        root = Path(directory)
        annotation_enabled = ranges[0].annotations is not None
        if any((value.annotations is not None) != annotation_enabled for value in ranges):
            raise DataInvariantError("replay ranges disagree on Annotation requirements")
        inputs: dict[str, list[Path]] = {
            name: []
            for name in ("governance", *(("annotations",) if annotation_enabled else ()), "catalog")
        }
        for index, result in enumerate(ranges):
            for name in inputs:
                ref = getattr(result, name)
                path = root / f"{index}-{name}.parquet"
                with (
                    store.open_reader(ref.location, expected_version=ref.version) as source,
                    path.open("wb") as destination,
                ):
                    shutil.copyfileobj(source, destination, length=1024**2)
                if compute_file_identity(path) != ref.identity:
                    raise DataInvariantError("range artifact bytes differ from committed identity")
                inputs[name].append(path)
            with pq.ParquetFile(inputs["governance"][-1]) as file:
                if _parquet_metadata(file.schema_arrow) != result.metadata:
                    raise DataInvariantError("range Governance metadata differs from receipt")
            if annotation_enabled and (
                pq.read_metadata(inputs["annotations"][-1]).num_rows
                != result.annotation_counts.annotation_row_count
            ):
                raise DataInvariantError("range Annotation rows differ from receipt")
            if pq.read_metadata(inputs["catalog"][-1]).num_rows != result.metadata.row_count:
                raise DataInvariantError("range Catalog rows differ from receipt")
            if (
                pq.read_schema(inputs["catalog"][-1]).metadata
                != catalog_arrow_schema(profile).metadata
            ):
                raise DataInvariantError("range Catalog profile metadata differs from receipt")
        _verify_global_keys(inputs["governance"], root / "unique.sqlite3", expected)
        governance_path = root / "governance.parquet"
        governance_schema = governance_arrow_schema(profile.governance_schema).with_metadata(
            {_METADATA_KEY: canonical_bytes(metadata.to_dict())}
        )
        _merge_parquets(
            governance_path,
            inputs["governance"],
            governance_schema,
            budget_bytes=budget_bytes,
            row_group_size=65536,
            use_dictionary=True,
        )
        _verify_concatenation(
            governance_path, inputs["governance"], governance_schema, budget_bytes=budget_bytes
        )
        for name in ("annotations", "catalog"):
            if name not in inputs:
                continue
            paths = inputs[name]
            schema = (
                catalog_arrow_schema(profile) if name == "catalog" else pq.read_schema(paths[0])
            )
            output = root / f"{name}.parquet"
            if name == "annotations" and not _annotations_are_ordered(paths):
                # SourceOrder and annotation parent_episode_index are independent.
                # Reuse the existing external sort only when range boundaries overlap.
                with AnnotationRowSpool(root / "annotation-order.sqlite3", durable=False) as spool:
                    for path in paths:
                        spool.append_rows(_iter_parquet(path, row_batch_size=1))
                    spool.write_verified_parquet(
                        output,
                        expected=AnnotationFileSummary(
                            annotation_counts.annotation_row_count, annotation_counts
                        ),
                    )
                continue
            _merge_parquets(
                output,
                paths,
                schema,
                budget_bytes=budget_bytes,
                row_group_size=ANNOTATION_PARQUET_ROW_GROUP_SIZE
                if name == "annotations"
                else 65536,
                use_dictionary=name != "annotations",
            )
            _verify_concatenation(output, paths, schema, budget_bytes=budget_bytes)
        outputs = {
            name: store.commit_file(
                root / f"{name}.parquet",
                store.resolve(f"{output_prefix}/{name}.parquet", role=StorageRole.GOVERNANCE),
                compute_file_identity(root / f"{name}.parquet"),
                kind="replay_dataset",
            )
            for name in inputs
        }
    governance, annotations, catalog = (
        outputs["governance"],
        outputs.get("annotations"),
        outputs["catalog"],
    )
    return AssembledReplayDataset(
        metadata,
        annotation_counts,
        governance,
        annotations,
        catalog,
        sum(part.governance_payload_bytes for part in ranges),
        sum(part.annotation_payload_bytes for part in ranges),
    )


def _annotations_are_ordered(paths: list[Path]) -> bool:
    import pyarrow.parquet as pq

    previous = None
    for path in paths:
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(
                batch_size=1024,
                columns=[
                    "parent_episode_index",
                    "parent_episode_uid",
                    "producer",
                    "derivation_order",
                    "child_key",
                ],
            ):
                for row in batch.to_pylist():
                    producer = row["producer"]
                    key = (
                        row["parent_episode_index"],
                        row["parent_episode_uid"],
                        producer["name"],
                        producer["version"],
                        producer["parameters_sha256"],
                        -1 if row["derivation_order"] is None else row["derivation_order"],
                        "" if row["child_key"] is None else row["child_key"],
                    )
                    if previous is not None and key <= previous:
                        return False
                    previous = key
    return True


def _verify_global_keys(
    paths: list[Path], scratch: Path, expected: tuple[ReplayRangeSeal, ...]
) -> None:
    import pyarrow.parquet as pq

    connection = sqlite3.connect(scratch)
    try:
        connection.executescript(
            "PRAGMA synchronous=OFF; PRAGMA cache_size=-2048; PRAGMA temp_store=FILE; "
            "CREATE TABLE unique_keys (uid TEXT PRIMARY KEY, episode_key TEXT UNIQUE NOT NULL) "
            "WITHOUT ROWID;"
        )
        previous = -1
        with connection:
            for path, seal in zip(paths, expected, strict=True):
                count = 0
                first = None
                with pq.ParquetFile(path) as file:
                    for batch in file.iter_batches(
                        batch_size=1024, columns=["source_order", "episode_uid", "episode_key"]
                    ):
                        rows = batch.to_pylist()
                        for row in rows:
                            if row["source_order"] <= previous:
                                raise DataInvariantError(
                                    "range source order is duplicate or unordered"
                                )
                            first = row["source_order"] if first is None else first
                            previous = row["source_order"]
                            count += 1
                        connection.executemany(
                            "INSERT INTO unique_keys VALUES (?,?)",
                            ((row["episode_uid"], row["episode_key"]) for row in rows),
                        )
                if (
                    count != seal.row_count
                    or first != seal.first_order
                    or previous != seal.last_order
                ):
                    raise DataInvariantError("range key coverage differs from expected range")
    except sqlite3.IntegrityError as error:
        raise DataInvariantError("range assembly repeats an Episode UID or EpisodeKey") from error
    finally:
        connection.close()


def _tables(paths: Iterable[Path], schema: Any, *, budget_bytes: int) -> Generator[Any, None, None]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    for path in paths:
        with pq.ParquetFile(path) as file:
            if not file.schema_arrow.remove_metadata().equals(schema.remove_metadata()):
                raise DataInvariantError("range physical schema differs")
            for batch in file.iter_batches(batch_size=1024):
                if batch.nbytes * 4 + 16 * 1024**2 > budget_bytes:
                    raise ReplayRangeCapacityError("range Arrow batch exceeds assembly budget")
                yield pa.Table.from_batches([batch]).replace_schema_metadata(schema.metadata)


def _merge_parquets(
    output: Path,
    paths: list[Path],
    schema: Any,
    *,
    budget_bytes: int,
    row_group_size: int,
    use_dictionary: bool,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pending, rows, size_bytes = [], 0, 0
    with pq.ParquetWriter(
        output,
        schema,
        compression="zstd",
        use_dictionary=use_dictionary,
        write_statistics=True,
        data_page_version="1.0",
    ) as writer:
        for table in _tables(paths, schema, budget_bytes=budget_bytes):
            offset = 0
            while offset < table.num_rows:
                amount = min(row_group_size - rows, table.num_rows - offset)
                part = table.slice(offset, amount)
                pending.append(part)
                rows += amount
                size_bytes += part.nbytes
                if size_bytes * 4 + 16 * 1024**2 > budget_bytes:
                    raise ReplayRangeCapacityError("range row group exceeds assembly budget")
                if rows == row_group_size:
                    writer.write_table(
                        pa.concat_tables(pending).combine_chunks(), row_group_size=rows
                    )
                    pending.clear()
                    rows = size_bytes = 0
                offset += amount
        if pending:
            writer.write_table(pa.concat_tables(pending).combine_chunks(), row_group_size=rows)


def _verify_concatenation(
    output: Path | list[Path], paths: list[Path], schema: Any, *, budget_bytes: int
) -> None:
    import pyarrow as pa

    outputs = [output] if isinstance(output, Path) else output
    for path in outputs:
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as file:
            # Parquet normalizes list child names from "item" to "element".
            if (
                not file.schema_arrow.equals(schema, check_metadata=False)
                or file.schema_arrow.metadata != schema.metadata
            ):
                raise DataInvariantError("assembled Parquet schema metadata differs")
    actual_batches = iter(_tables(outputs, schema, budget_bytes=budget_bytes))
    try:
        actual, actual_offset = None, 0
        for wanted in _tables(paths, schema, budget_bytes=budget_bytes):
            wanted_offset = 0
            while wanted_offset < wanted.num_rows:
                if actual is None:
                    batch = next(actual_batches, None)
                    if batch is None:
                        raise DataInvariantError("assembled Parquet has missing rows")
                    actual = batch
                    actual_offset = 0
                count = min(actual.num_rows - actual_offset, wanted.num_rows - wanted_offset)
                observed = actual.slice(actual_offset, count)
                expected = wanted.slice(wanted_offset, count)
                if not observed.equals(expected, check_metadata=False):
                    raise DataInvariantError("assembled Parquet content differs from ranges")
                for field in schema:
                    if pa.types.is_float64(field.type):
                        left = observed.column(field.name).combine_chunks().view(pa.uint64())
                        right = expected.column(field.name).combine_chunks().view(pa.uint64())
                        if not left.equals(right):
                            raise DataInvariantError("assembled Parquet float bits differ")
                wanted_offset += count
                actual_offset += count
                if actual_offset == actual.num_rows:
                    actual = None
        if actual is not None or any(batch.num_rows for batch in actual_batches):
            raise DataInvariantError("assembled Parquet has extra rows")
    finally:
        actual_batches.close()
