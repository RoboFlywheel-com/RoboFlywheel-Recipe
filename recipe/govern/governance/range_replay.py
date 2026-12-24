"""Stateless range preparation from committed Tasks to verified columnar artifacts."""

from __future__ import annotations

import struct
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core import DatasetManifest, EpisodeRefTask
from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ArtifactRef, StorageRole
from recipe.common.storage._io import compute_file_identity
from recipe.govern.checkpoint.result_shards import (
    ResultShardDescriptor,
    ResultShardFiles,
    TaskReplayError,
)
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
from recipe.govern.governance.annotation.materialization import (
    AnnotationCounts,
    AnnotationFileSummary,
)
from recipe.govern.governance.catalog.schema import catalog_arrow_schema
from recipe.govern.governance.descriptor import CatalogQueryProfile
from recipe.govern.governance.finalization import GovernanceRowSpool
from recipe.govern.governance.replay_records import ReplayEncodingSpec, prepare_task_replay
from recipe.govern.governance.schema import (
    GovernanceFileIdentity,
    GovernanceFileMetadata,
    GovernanceFormat,
)
from recipe.govern.governance.writer import (
    _verify_local_governance_file,
    _write_spooled_governance_file,
)
from recipe.govern.pipeline.result_processing import ResultMemoryEstimator

if TYPE_CHECKING:
    from recipe.common.storage import ArtifactStore


class ReplayRangeCapacityError(DataInvariantError):
    """The reference path needs a larger lease or the existing sharded writer."""


@dataclass(frozen=True, slots=True)
class ReplayRangeTask:
    task: EpisodeRefTask
    descriptor: ResultShardDescriptor


@dataclass(frozen=True, slots=True)
class ReplayRangeRequest:
    manifest: DatasetManifest
    tasks: tuple[ReplayRangeTask, ...]
    catalog_ordinal: int
    identity: GovernanceFileIdentity
    catalog_profile: CatalogQueryProfile
    plan_fingerprint: str
    source_fingerprint: str
    budget_bytes: int
    annotation_enabled: bool = True
    _digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.tasks or type(self.budget_bytes) is not int or self.budget_bytes <= 0:
            raise ValueError("replay range requires complete Tasks and a positive byte budget")
        if type(self.catalog_ordinal) is not int or self.catalog_ordinal < 0:
            raise ValueError("replay range Catalog ordinal must be non-negative")
        if len({item.task.task_id for item in self.tasks}) != len(self.tasks):
            raise ValueError("replay range repeats a Task")
        if any(
            item.descriptor.plan_fingerprint != self.plan_fingerprint
            or item.descriptor.source_fingerprint != self.source_fingerprint
            or item.descriptor.run_id != self.identity.run_id
            for item in self.tasks
        ):
            raise ValueError("replay range committed Run identity differs")
        if (
            self.identity.dataset_id != self.manifest.dataset_id
            or self.identity.dataset_uri != self.manifest.dataset_uri
            or self.identity.governance_schema_digest
            != self.catalog_profile.governance_schema.digest
        ):
            raise ValueError("replay range context differs from its Dataset/schema")
        object.__setattr__(self, "_digest", self._compute_digest())

    @property
    def digest(self) -> str:
        return self._digest

    def _compute_digest(self) -> str:
        raw = {
            "manifest": self.manifest.to_dict(),
            "ordinal": self.catalog_ordinal,
            "identity": self.identity.to_dict(),
            "catalog_profile": self.catalog_profile.to_dict(),
            "plan_fingerprint": self.plan_fingerprint,
            "source_fingerprint": self.source_fingerprint,
            "annotation_enabled": self.annotation_enabled,
            "tasks": [
                {
                    "task_id": item.task.task_id,
                    "descriptor": item.descriptor.to_dict(),
                    "refs": [
                        [ref.episode_uid, ref.source_ref.to_dict()]
                        for ref in item.task.episode_refs
                    ],
                }
                for item in self.tasks
            ],
        }
        return canonical_digest(raw)


@dataclass(frozen=True, slots=True)
class ReplayRangeArtifacts:
    input_digest: str
    task_ids: tuple[str, ...]
    metadata: GovernanceFileMetadata
    catalog_profile: CatalogQueryProfile
    annotation_counts: AnnotationCounts
    governance: ArtifactRef
    annotations: ArtifactRef | None
    catalog: ArtifactRef
    first_order: int
    last_order: int
    governance_payload_bytes: int
    annotation_payload_bytes: int
    preparation_seconds: float
    cpu_seconds: float


def prepare_replay_range(
    request: ReplayRangeRequest,
    *,
    files: ResultShardFiles,
    store: ArtifactStore,
    scratch_root: Path,
    output_prefix: str,
) -> ReplayRangeArtifacts:
    """Validate v1 and frozen membership, then prepare all related range outputs.

    The caller owns scheduling and shared-store selection. Mutable SQLite and
    wide values stay in this invocation; only immutable ArtifactRefs leave it.
    """
    from recipe.govern.pipeline.shard_checkpoint_runtime import _validate_result

    started, cpu_started = time.monotonic(), time.process_time()
    scratch_root.mkdir(parents=True, exist_ok=True)
    estimator = ResultMemoryEstimator()
    refs = tuple(ref for item in request.tasks for ref in item.task.episode_refs)
    manifest = replace(request.manifest, expected_episode_count=len(refs))
    profile = request.catalog_profile
    with tempfile.TemporaryDirectory(dir=scratch_root, prefix="replay-range-") as directory:
        root = Path(directory)
        # A prepared packet already contains the canonical Catalog projection.
        # The callable declares its presence and is unused for prepared rows.
        with (
            GovernanceRowSpool(
                root / "governance.sqlite3", durable=False, catalog_projection=lambda row: {}
            ) as spool,
            (
                AnnotationRowSpool(root / "annotations.sqlite3", durable=False)
                if request.annotation_enabled
                else nullcontext()
            ) as annotations,
        ):
            for item in request.tasks:
                try:
                    estimate = files.estimate_task_workspace(item.descriptor, item.task.task_id)
                    if estimate > request.budget_bytes:
                        raise ReplayRangeCapacityError(
                            "replay Task workspace exceeds its range lease"
                        )
                    values = tuple(files.iter_results(item.descriptor, task_id=item.task.task_id))
                    if len(values) != 1:
                        raise DataInvariantError(
                            "replay range input must contain one complete Task"
                        )
                    (result,) = values
                    del values
                    _validate_result(item.task, result, manifest)
                    measurement = estimator.measure(result)
                    if (
                        measurement.raw_bytes + 3 * measurement.encoded_hint_bytes
                        > request.budget_bytes
                    ):
                        raise ReplayRangeCapacityError(
                            "decoded replay Task exceeds its range lease"
                        )
                    identity = result.rows[0].identity
                    descriptor = result.rows[0].schema_descriptor
                    if (
                        identity != request.identity
                        or identity.run_id != files.run_id
                        or descriptor != profile.governance_schema
                    ):
                        raise DataInvariantError(
                            "replay range file context differs from committed input"
                        )
                    packet = prepare_task_replay(
                        result,
                        ReplayEncodingSpec(
                            manifest,
                            request.catalog_ordinal,
                            tuple(output.physical_name for output in profile.outputs),
                        ),
                    )
                    spool.append_batches(((manifest.dataset_uri, identity, packet.rows),))
                    if annotations is not None:
                        annotations.append_prepared(packet)
                    elif packet.annotation_rows or packet.annotation_results:
                        raise DataInvariantError(
                            "Annotation-disabled replay contains annotation results"
                        )
                    del result, packet
                except ReplayRangeCapacityError:
                    raise
                except DataInvariantError as error:
                    raise TaskReplayError(item.task.task_id, str(error)) from error
            stats = spool.dataset_stats(manifest.dataset_uri)
            metadata = GovernanceFileMetadata(
                request.identity,
                GovernanceFormat.PARQUET,
                stats.row_count,
                stats.counts,
                profile.governance_schema,
            )
            spool.validate_ordered_coverage(
                manifest=manifest, identity=metadata.identity, expected_episode_refs=iter(refs)
            )
            governance_path = root / "governance.parquet"
            _write_spooled_governance_file(governance_path, metadata=metadata, spool=spool)
            _verify_local_governance_file(
                governance_path, metadata, spool.dataset_row_digests(manifest.dataset_uri)
            )
            annotation_path = None
            annotation_counts = AnnotationCounts(0, 0, 0, 0, 0)
            annotation_payload_bytes = 0
            if annotations is not None:
                annotation_stats = annotations.stats()
                annotation_counts = annotation_stats.counts
                annotation_payload_bytes = annotation_stats.payload_size_bytes
                annotation_path = root / "annotations.parquet"
                annotations.write_verified_parquet(
                    annotation_path,
                    expected=AnnotationFileSummary(annotation_stats.row_count, annotation_counts),
                )
            catalog_path = root / "catalog.parquet"
            _write_catalog_range(catalog_path, spool, manifest.dataset_uri, profile)
            artifacts = {
                path.stem: store.commit_file(
                    path,
                    store.resolve(f"{output_prefix}/{path.name}", role=StorageRole.GOVERNANCE),
                    compute_file_identity(path),
                    kind="replay_range",
                )
                for path in (
                    governance_path,
                    *((annotation_path,) if annotation_path is not None else ()),
                    catalog_path,
                )
            }
    governance, annotation_ref, catalog = (
        artifacts["governance"],
        artifacts.get("annotations"),
        artifacts["catalog"],
    )
    return ReplayRangeArtifacts(
        input_digest=request.digest,
        task_ids=tuple(item.task.task_id for item in request.tasks),
        metadata=metadata,
        catalog_profile=profile,
        annotation_counts=annotation_counts,
        governance=governance,
        annotations=annotation_ref,
        catalog=catalog,
        first_order=refs[0].source_ref.source_order,
        last_order=refs[-1].source_ref.source_order,
        governance_payload_bytes=stats.payload_size_bytes,
        annotation_payload_bytes=annotation_payload_bytes,
        preparation_seconds=time.monotonic() - started,
        cpu_seconds=time.process_time() - cpu_started,
    )


def _write_catalog_range(
    path: Path, spool: GovernanceRowSpool, dataset_uri: str, profile: CatalogQueryProfile
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = catalog_arrow_schema(profile)
    expected = GovernanceRowSpool.persisted_dataset_catalog_rows(spool.path, dataset_uri)
    with pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=True) as writer:
        pending: list[Any] = []
        for row in expected:
            pending.append(row)
            if len(pending) == 1024:
                writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                pending.clear()
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=schema))
    actual = (
        row
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024)
        for row in batch.to_pylist()
    )
    wanted = GovernanceRowSpool.persisted_dataset_catalog_rows(spool.path, dataset_uri)
    from itertools import zip_longest

    missing = object()
    float_columns = tuple(field.name for field in schema if str(field.type) == "double")
    for left, right in zip_longest(actual, wanted, fillvalue=missing):
        if not isinstance(left, dict) or not isinstance(right, dict) or left != right:
            raise DataInvariantError("replay range Catalog readback differs from validated input")
        if any(
            left[name] is not None
            and struct.pack("!d", left[name]) != struct.pack("!d", right[name])
            for name in float_columns
        ):
            raise DataInvariantError("replay range Catalog readback differs from validated input")
