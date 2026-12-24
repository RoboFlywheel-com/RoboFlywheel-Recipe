"""Exact-key verification for single-file and manifest-last annotation runs."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ArtifactStore,
    OutputKind,
    OutputRouter,
    ProducerIdentity,
    ResolvedOutputTarget,
    StorageLocation,
    StorageNotFoundError,
    StorageRole,
    StoreSet,
    require_dataset_output_target,
)
from recipe.govern.governance.annotation.errors import AnnotationVerificationError
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool, AnnotationSortKey
from recipe.govern.governance.annotation.materialization import (
    AnnotationCounts,
    AnnotationFileSummary,
    AnnotationFormat,
    AnnotationRow,
    iter_annotation_file,
    summarize_annotation_rows,
    validate_annotation_run_id,
)
from recipe.govern.governance.annotation.publication import (
    annotation_file_key,
    annotation_shard_manifest_key,
)
from recipe.govern.governance.annotation.sharding import AnnotationShardManifest
from recipe.govern.governance.paths import join_dataset_uri

_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True, slots=True)
class AnnotationDatasetVerification:
    store_name: str
    dataset_uri: str
    dataset_id: str
    run_id: str
    row_count: int
    counts: AnnotationCounts
    size_bytes: int
    sha256: str
    artifact_ref: ArtifactRef
    output_form: str
    part_artifact_refs: tuple[ArtifactRef, ...] = ()

    @property
    def part_count(self) -> int:
        return len(self.part_artifact_refs) if self.output_form == "sharded" else 1


class AnnotationDatasetVerifier:
    """Resolve and fully verify one caller-selected annotation run."""

    def __init__(
        self,
        stores: StoreSet,
        *,
        scratch_root: str | Path,
        router: OutputRouter | None = None,
    ) -> None:
        self._stores = stores
        self._router = router or OutputRouter(stores)
        if self._router.stores is not stores:
            raise ValueError(
                "router must use the same StoreSet passed to AnnotationDatasetVerifier"
            )
        self._scratch_root = Path(scratch_root)
        self._scratch_root.mkdir(parents=True, exist_ok=True)

    def verify(
        self,
        *,
        manifest: DatasetManifest,
        run_id: str,
        target: ResolvedOutputTarget | None = None,
    ) -> AnnotationDatasetVerification:
        validate_annotation_run_id(run_id)
        target = self._target(manifest.dataset_uri, target)
        store_name, store = target.store_name, target.store
        publication_root_uri = target.root_uri
        single = store.parse_location(
            join_dataset_uri(
                publication_root_uri,
                annotation_file_key(run_id, AnnotationFormat.PARQUET),
            ),
            role=StorageRole.GOVERNANCE,
        )
        shard_location = store.parse_location(
            join_dataset_uri(publication_root_uri, annotation_shard_manifest_key(run_id)),
            role=StorageRole.GOVERNANCE,
        )
        single_exists = _exists(store, single)
        shard_exists = _exists(store, shard_location)
        if single_exists and shard_exists:
            raise AnnotationVerificationError(
                "the same run_id exists in both annotation output forms; remove one explicitly"
            )
        if not single_exists and not shard_exists:
            raise AnnotationVerificationError(
                f"annotation run file or shard manifest does not exist: {single.uri}"
            )

        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=f".{run_id}.verify."
        ) as directory:
            attempt = Path(directory)
            if single_exists:
                local_path = attempt / f"{run_id}.parquet"
                size_bytes, sha256, version = _download(store, single, local_path)
                summary = summarize_annotation_rows(
                    _require_dataset(
                        iter_annotation_file(
                            local_path,
                            storage_format=AnnotationFormat.PARQUET,
                        ),
                        manifest.dataset_id,
                    )
                )
                artifact_ref = _verified_artifact_ref(
                    location=single,
                    kind="annotation",
                    run_id=run_id,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    version=version,
                )
                part_refs: tuple[ArtifactRef, ...] = ()
                output_form = "single"
            else:
                manifest_path = attempt / "_manifest.json"
                size_bytes, sha256, version = _download(store, shard_location, manifest_path)
                shard_manifest = AnnotationShardManifest.from_bytes(manifest_path.read_bytes())
                if (
                    shard_manifest.dataset_id != manifest.dataset_id
                    or shard_manifest.run_id != run_id
                ):
                    raise AnnotationVerificationError(
                        "annotation shard manifest identity differs from requested dataset/run"
                    )
                summary, part_refs = self._verify_parts(
                    store=store,
                    attempt=attempt,
                    source_manifest=manifest,
                    publication_root_uri=publication_root_uri,
                    shard_manifest=shard_manifest,
                )
                artifact_ref = _verified_artifact_ref(
                    location=shard_location,
                    kind="annotation_manifest",
                    run_id=run_id,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    version=version,
                )
                output_form = "sharded"

        return AnnotationDatasetVerification(
            store_name=store_name,
            dataset_uri=manifest.dataset_uri,
            dataset_id=manifest.dataset_id,
            run_id=run_id,
            row_count=summary.row_count,
            counts=summary.counts,
            size_bytes=size_bytes,
            sha256=sha256,
            artifact_ref=artifact_ref,
            output_form=output_form,
            part_artifact_refs=part_refs,
        )

    def _target(
        self,
        dataset_uri: str,
        target: ResolvedOutputTarget | None,
    ) -> ResolvedOutputTarget:
        return require_dataset_output_target(
            target=target,
            router=self._router,
            stores=self._stores,
            kind=OutputKind.ANNOTATION,
            dataset_uri=dataset_uri,
        )

    def _verify_parts(
        self,
        *,
        store: ArtifactStore,
        attempt: Path,
        source_manifest: DatasetManifest,
        publication_root_uri: str,
        shard_manifest: AnnotationShardManifest,
    ) -> tuple[AnnotationFileSummary, tuple[ArtifactRef, ...]]:
        part_refs: list[ArtifactRef] = []
        previous_end: AnnotationSortKey | None = None
        with AnnotationRowSpool(attempt / "aggregate.sqlite3") as aggregate:
            for part_index, part in enumerate(shard_manifest.parts):
                location = store.parse_location(
                    join_dataset_uri(publication_root_uri, part.path),
                    role=StorageRole.GOVERNANCE,
                )
                local_path = attempt / f"part-{part_index:05d}.parquet"
                size_bytes, sha256, version = _download(store, location, local_path)
                if size_bytes != part.size_bytes or sha256 != part.sha256:
                    raise AnnotationVerificationError(
                        "annotation shard part physical identity mismatch"
                    )
                with AnnotationRowSpool(attempt / f"part-{part_index:05d}.sqlite3") as part_spool:
                    part_spool.append_rows(
                        _require_dataset(
                            iter_annotation_file(
                                local_path,
                                storage_format=AnnotationFormat.PARQUET,
                            ),
                            source_manifest.dataset_id,
                        )
                    )
                    summary = summarize_annotation_rows(part_spool.rows())
                    if summary.row_count != part.row_count:
                        raise AnnotationVerificationError(
                            "annotation shard part row count differs from manifest"
                        )
                    ranges = tuple(part_spool.part_ranges(row_limit=part.row_count))
                    if len(ranges) != 1:
                        raise AnnotationVerificationError(
                            "annotation shard part does not contain one canonical range"
                        )
                    _, start, end, _ = ranges[0]
                    if start[0] != part.min_episode_index or end[0] != part.max_episode_index:
                        raise AnnotationVerificationError(
                            "annotation shard part episode range differs from manifest"
                        )
                    if previous_end is not None and start <= previous_end:
                        raise AnnotationVerificationError(
                            "annotation shard parts are not globally ordered"
                        )
                    previous_end = end
                    aggregate.append_rows(part_spool.rows())
                part_refs.append(
                    _verified_artifact_ref(
                        location=location,
                        kind="annotation_part",
                        run_id=shard_manifest.run_id,
                        size_bytes=size_bytes,
                        sha256=sha256,
                        version=version,
                    )
                )
            aggregate_summary = summarize_annotation_rows(aggregate.rows())
            if aggregate_summary.row_count != shard_manifest.row_count_total:
                raise AnnotationVerificationError(
                    "annotation shard aggregate differs from manifest"
                )
            return aggregate_summary, tuple(part_refs)


def _require_dataset(
    rows: Iterator[AnnotationRow], expected_dataset_id: str
) -> Iterator[AnnotationRow]:
    for row in rows:
        if row.dataset_id != expected_dataset_id:
            raise AnnotationVerificationError(
                "annotation row dataset_id differs from requested dataset"
            )
        yield row


def _verified_artifact_ref(
    *,
    location: StorageLocation,
    kind: str,
    run_id: str,
    size_bytes: int,
    sha256: str,
    version: str,
) -> ArtifactRef:
    return ArtifactRef(
        location=location,
        kind=kind,
        size_bytes=size_bytes,
        state=ArtifactState.VERIFIED,
        sha256=sha256,
        version=version,
        producer=ProducerIdentity(run_id=run_id, stage_name="annotation_finalize"),
    )


def _exists(store: ArtifactStore, location: StorageLocation) -> bool:
    try:
        store.stat(location)
    except StorageNotFoundError:
        return False
    return True


def _download(
    store: ArtifactStore, location: StorageLocation, target: Path
) -> tuple[int, str, str]:
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        observed_before = store.stat(location)
        with (
            store.open_reader(
                location,
                expected_version=observed_before.version,
            ) as source,
            target.open("wb") as output,
        ):
            while chunk := source.read(_CHUNK_SIZE):
                output.write(chunk)
                digest.update(chunk)
                size_bytes += len(chunk)
        observed_after = store.stat(location)
    except StorageNotFoundError as error:
        raise AnnotationVerificationError(
            f"annotation artifact referenced by the run does not exist: {location.uri}"
        ) from error
    except OSError as error:
        raise DataInvariantError("failed to materialize annotation artifact") from error
    if observed_after.version != observed_before.version:
        raise AnnotationVerificationError("annotation artifact changed while it was being verified")
    if size_bytes != observed_after.size_bytes:
        raise AnnotationVerificationError(
            "annotation artifact size changed while it was being verified"
        )
    return size_bytes, digest.hexdigest(), observed_after.version
