"""Publish verified replay artifacts without rebuilding wide rows on the coordinator."""

from __future__ import annotations

import shutil
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ArtifactRef, ProducerIdentity, StorageRole
from recipe.common.storage._io import compute_file_identity
from recipe.govern.governance.annotation.materialization import (
    AnnotationFormat,
    iter_annotation_file,
    verify_annotation_file,
    write_ordered_annotation_file,
)
from recipe.govern.governance.annotation.publication import (
    DEFAULT_ANNOTATION_JSONL_ROW_LIMIT,
    DEFAULT_ANNOTATION_SINGLE_FILE_ROW_LIMIT,
    DEFAULT_ANNOTATION_SINGLE_FILE_SIZE_LIMIT,
    AnnotationPublishResult,
    annotation_file_key,
)
from recipe.govern.governance.catalog.projection import CatalogProjectionResult, CatalogShard
from recipe.govern.governance.catalog.schema import CATALOG_SCHEMA_VERSION, catalog_arrow_schema
from recipe.govern.governance.descriptor import CatalogQueryProfile
from recipe.govern.governance.paths import governance_file_key, join_dataset_uri
from recipe.govern.governance.range_assembly import (
    AssembledReplayDataset,
    _tables,
    _verify_concatenation,
)
from recipe.govern.stages.writers.governance import GovernanceDatasetWriteResult

if TYPE_CHECKING:
    from recipe.common.storage import ArtifactStore, ResolvedOutputTarget


def retain_replay_artifact(ref: ArtifactRef, store: ArtifactStore, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        store.open_reader(ref.location, expected_version=ref.version) as source,
        path.open("wb") as destination,
    ):
        shutil.copyfileobj(source, destination, length=1024**2)
    if compute_file_identity(path) != ref.identity:
        raise DataInvariantError("replay publication artifact identity differs")


def replay_uses_single_files(
    value: AssembledReplayDataset, *, governance_rows: int, governance_bytes: int
) -> bool:
    return (
        value.metadata.row_count <= governance_rows
        and value.governance_payload_bytes <= governance_bytes
        and value.annotation_counts.annotation_row_count <= DEFAULT_ANNOTATION_SINGLE_FILE_ROW_LIMIT
        and value.annotation_payload_bytes <= DEFAULT_ANNOTATION_SINGLE_FILE_SIZE_LIMIT
    )


def publish_replay_dataset(
    value: AssembledReplayDataset,
    *,
    source_store: ArtifactStore,
    governance_target: ResolvedOutputTarget,
    annotation_target: ResolvedOutputTarget | None,
    scratch_root: Path,
    annotation_formats: tuple[str, ...],
    governance_rows: int,
    governance_bytes: int,
) -> tuple[GovernanceDatasetWriteResult, AnnotationPublishResult | None]:
    """Install the same exact single-file keys after all required artifacts exist.

    Callers must select this path before any publication and retain the existing
    sharded writer for layouts that exceed the frozen single-file thresholds.
    """
    if not replay_uses_single_files(
        value, governance_rows=governance_rows, governance_bytes=governance_bytes
    ):
        raise DataInvariantError("replay artifacts require the configured sharded publication path")
    metadata = value.metadata
    identity = metadata.identity
    scratch_root.mkdir(parents=True, exist_ok=True)
    gov, annotation = scratch_root / "governance.parquet", scratch_root / "annotations.parquet"
    retain_replay_artifact(value.governance, source_store, gov)
    if annotation_target is not None:
        if value.annotations is None:
            raise DataInvariantError("required Annotation replay artifact is absent")
        retain_replay_artifact(value.annotations, source_store, annotation)
    jsonl = None
    if (
        annotation_target is not None
        and "jsonl" in annotation_formats
        and (value.annotation_counts.annotation_row_count <= DEFAULT_ANNOTATION_JSONL_ROW_LIMIT)
    ):
        jsonl = scratch_root / "annotations.jsonl"
        summary = write_ordered_annotation_file(
            jsonl,
            storage_format=AnnotationFormat.JSONL,
            rows=iter_annotation_file(annotation, storage_format=AnnotationFormat.PARQUET),
        )
        if summary.counts != value.annotation_counts:
            raise DataInvariantError("replay Annotation JSONL counts differ")
        verify_annotation_file(
            jsonl,
            storage_format=AnnotationFormat.JSONL,
            expected=summary,
            expected_rows=iter_annotation_file(annotation, storage_format=AnnotationFormat.PARQUET),
        )

    def publish(path: Path, target: ResolvedOutputTarget, key: str, stage: str) -> ArtifactRef:
        return target.store.replace_file(
            path,
            target.store.parse_location(
                join_dataset_uri(target.root_uri, key), role=StorageRole.GOVERNANCE
            ),
            compute_file_identity(path),
            kind="governance_sidecar" if stage == "governance_sidecar" else "annotation",
            producer=ProducerIdentity(run_id=identity.run_id, stage_name=stage),
        )

    gov_ref = publish(
        gov,
        governance_target,
        governance_file_key(identity.run_id, metadata.storage_format),
        "governance_sidecar",
    )
    if annotation_target is None:
        return GovernanceDatasetWriteResult(
            identity.dataset_id,
            identity.dataset_uri,
            identity.run_id,
            metadata.storage_format,
            governance_target.store_name,
            gov_ref,
            metadata.row_count,
            metadata.counts,
            True,
        ), None
    ann_ref = publish(
        annotation,
        annotation_target,
        annotation_file_key(identity.run_id, AnnotationFormat.PARQUET),
        "annotation_finalize",
    )
    jsonl_ref = (
        None
        if jsonl is None
        else publish(
            jsonl,
            annotation_target,
            annotation_file_key(identity.run_id, AnnotationFormat.JSONL),
            "annotation_finalize",
        )
    )
    return (
        GovernanceDatasetWriteResult(
            identity.dataset_id,
            identity.dataset_uri,
            identity.run_id,
            metadata.storage_format,
            governance_target.store_name,
            gov_ref,
            metadata.row_count,
            metadata.counts,
            True,
        ),
        AnnotationPublishResult(
            identity.dataset_id,
            identity.dataset_uri,
            identity.run_id,
            annotation_target.store_name,
            ann_ref,
            jsonl_ref,
            value.annotation_counts,
            "not_requested"
            if "jsonl" not in annotation_formats
            else ("published" if jsonl_ref is not None else "skipped_row_limit"),
            DEFAULT_ANNOTATION_JSONL_ROW_LIMIT,
        ),
    )


@dataclass(frozen=True, slots=True)
class PreparedReplayCatalog:
    projection: CatalogProjectionResult
    artifacts: tuple[ArtifactRef, ...]

    def retain(self, store: ArtifactStore, directory: Path) -> CatalogProjectionResult:
        """Retain only bytes in the required Driver-local persistent Catalog root."""
        shards = []
        for shard, ref in zip(self.projection.shards, self.artifacts, strict=True):
            path = directory / shard.file_name
            retain_replay_artifact(ref, store, path)
            shards.append(replace(shard, path=path))
        return replace(self.projection, output_directory=directory, shards=tuple(shards))


def prepare_replay_catalog(
    datasets: Iterable[AssembledReplayDataset],
    *,
    profile: CatalogQueryProfile,
    store: ArtifactStore,
    scratch_root: Path,
    output_prefix: str,
    shard_row_limit: int,
    row_group_size: int,
    budget_bytes: int,
) -> PreparedReplayCatalog:
    """Compact typed Dataset streams into the existing deterministic Catalog layout."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if min(shard_row_limit, row_group_size) <= 0:
        raise ValueError("Catalog shard and row-group limits must be positive")
    values = sorted(datasets, key=lambda item: item.metadata.identity.dataset_uri)
    run_ids = {item.metadata.identity.run_id for item in values}
    if len(run_ids) != 1:
        raise DataInvariantError("replay Catalog requires one nonempty Run")
    (run_id,) = run_ids
    scratch_root.mkdir(parents=True, exist_ok=True)
    inputs = []
    for index, value in enumerate(values):
        path = scratch_root / f"input-{index}.parquet"
        retain_replay_artifact(value.catalog, store, path)
        inputs.append(path)
    schema = catalog_arrow_schema(profile)
    shards: list[CatalogShard] = []
    refs: list[ArtifactRef] = []
    pending: list[Any] = []
    writer: Any = None
    group_rows = shard_rows = pending_bytes = 0
    minimum: tuple[int, int, str] | None = None
    maximum: tuple[int, int, str] | None = None
    previous: tuple[int, int, str] | None = None
    path = scratch_root

    def flush() -> None:
        nonlocal group_rows, pending_bytes
        assert writer is not None
        writer.write_table(pa.concat_tables(pending).combine_chunks(), row_group_size=group_rows)
        pending.clear()
        group_rows = pending_bytes = 0

    def seal() -> None:
        nonlocal writer, shard_rows, minimum
        assert writer is not None and minimum is not None and maximum is not None
        if pending:
            flush()
        writer.close()
        writer = None
        identity = compute_file_identity(path)
        shards.append(
            CatalogShard(
                len(shards),
                path.name,
                path,
                shard_rows,
                identity.size_bytes,
                identity.sha256,
                minimum,
                maximum,
            )
        )
        shard_rows, minimum = 0, None

    try:
        for table in _tables(inputs, schema, budget_bytes=budget_bytes):
            for row in table.select(["dataset_ordinal", "source_order", "episode_uid"]).to_pylist():
                key = row["dataset_ordinal"], row["source_order"], row["episode_uid"]
                if previous is not None and key <= previous:
                    raise DataInvariantError("replay Catalog keys overlap or are unordered")
                previous = key
            offset = 0
            while offset < table.num_rows:
                if writer is None:
                    path = scratch_root / f"catalog-{run_id}-{len(shards):04d}.parquet"
                    writer = pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=True)
                take = min(
                    table.num_rows - offset,
                    shard_row_limit - shard_rows,
                    min(row_group_size, shard_row_limit) - group_rows,
                )
                part = table.slice(offset, take)
                keys = part.select(["dataset_ordinal", "source_order", "episode_uid"])
                first = keys.slice(0, 1).to_pylist()[0]
                last = keys.slice(take - 1, 1).to_pylist()[0]
                minimum = minimum or tuple(first.values())
                maximum = tuple(last.values())
                pending.append(part)
                pending_bytes += part.nbytes
                if pending_bytes * 4 + 16 * 1024**2 > budget_bytes:
                    raise DataInvariantError("replay Catalog row group exceeds processing budget")
                group_rows += take
                shard_rows += take
                offset += take
                if group_rows == min(row_group_size, shard_row_limit):
                    flush()
                if shard_rows == shard_row_limit:
                    seal()
        if writer is not None:
            seal()
    finally:
        if writer is not None:
            writer.close()
    if sum(shard.row_count for shard in shards) != sum(v.metadata.row_count for v in values):
        raise DataInvariantError("replay Catalog coverage differs from its Datasets")
    _verify_concatenation(
        [shard.path for shard in shards], inputs, schema, budget_bytes=budget_bytes
    )
    for shard in shards:
        refs.append(
            store.commit_file(
                shard.path,
                store.resolve(f"{output_prefix}/{shard.file_name}", role=StorageRole.GOVERNANCE),
                compute_file_identity(shard.path),
                kind="replay_catalog_shard",
            )
        )
    return PreparedReplayCatalog(
        CatalogProjectionResult(
            run_id,
            scratch_root,
            CATALOG_SCHEMA_VERSION,
            profile,
            sum(shard.row_count for shard in shards),
            tuple(shards),
        ),
        tuple(refs),
    )
