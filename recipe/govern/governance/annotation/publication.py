"""Source-colocated, bounded-memory publication for annotation artifacts."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Literal, cast
from urllib.parse import unquote, urlsplit

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactState,
    OutputKind,
    OutputRouter,
    PosixArtifactStore,
    ProducerIdentity,
    ResolvedOutputTarget,
    StorageNotFoundError,
    StorageRole,
    StorageScope,
    StoreSet,
    VerificationLevel,
    require_dataset_output_target,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.base import ArtifactStore
from recipe.govern.governance.annotation.errors import (
    AnnotationPublicationError,
    AnnotationSchemaError,
)
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
from recipe.govern.governance.annotation.materialization import (
    AnnotationCounts,
    AnnotationFileSummary,
    AnnotationFormat,
    AnnotationRow,
    iter_annotation_file,
    validate_annotation_run_id,
    verify_annotation_file,
    write_ordered_annotation_file,
)
from recipe.govern.governance.annotation.models import EpisodeDerivation
from recipe.govern.governance.annotation.sharding import AnnotationPart, AnnotationShardManifest
from recipe.govern.governance.paths import join_dataset_uri

ANNOTATION_ROOT_KEY = "meta/roboflywheel/annotations"
DEFAULT_ANNOTATION_SINGLE_FILE_ROW_LIMIT = 5_000_000
DEFAULT_ANNOTATION_SINGLE_FILE_SIZE_LIMIT = 4 * 1024**3
DEFAULT_ANNOTATION_PART_ROW_LIMIT = 1_000_000
DEFAULT_ANNOTATION_JSONL_ROW_LIMIT = 1_000_000

_LOGGER = logging.getLogger(__name__)


def annotation_file_key(run_id: str, storage_format: AnnotationFormat) -> str:
    validate_annotation_run_id(run_id)
    if not isinstance(storage_format, AnnotationFormat):
        raise AnnotationSchemaError("storage_format must be an AnnotationFormat")
    return f"{ANNOTATION_ROOT_KEY}/{run_id}.{storage_format.value}"


def annotation_part_key(run_id: str, part_index: int) -> str:
    validate_annotation_run_id(run_id)
    if not isinstance(part_index, int) or isinstance(part_index, bool) or part_index < 0:
        raise AnnotationSchemaError("part_index must be a non-negative integer")
    return f"{ANNOTATION_ROOT_KEY}/{run_id}/part-{part_index:05d}.parquet"


def annotation_shard_manifest_key(run_id: str) -> str:
    validate_annotation_run_id(run_id)
    return f"{ANNOTATION_ROOT_KEY}/{run_id}/_manifest.json"


@dataclass(frozen=True, slots=True)
class AnnotationPublishResult:
    """Verified single-file or sharded annotation publication result."""

    dataset_id: str
    source_dataset_uri: str
    run_id: str
    store_name: str
    parquet_ref: ArtifactRef
    jsonl_ref: ArtifactRef | None
    counts: AnnotationCounts
    jsonl_status: Literal["not_requested", "published", "skipped_row_limit"]
    jsonl_row_limit: int
    output_form: str = "single"
    part_artifact_refs: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        if self.jsonl_status == "published" and self.jsonl_ref is None:
            raise ValueError("published JSONL requires an ArtifactRef")
        if self.jsonl_status == "skipped_row_limit" and (
            self.jsonl_ref is not None or self.counts.annotation_row_count <= self.jsonl_row_limit
        ):
            raise ValueError("JSONL row-limit skip requires rows above the limit")
        if self.jsonl_status == "not_requested" and self.jsonl_ref is not None:
            raise ValueError("unrequested JSONL cannot have an ArtifactRef")
        if self.output_form not in {"single", "sharded"}:
            raise ValueError("output_form must be 'single' or 'sharded'")
        if self.output_form == "single" and self.part_artifact_refs:
            raise ValueError("single annotation output cannot contain part artifacts")
        if self.output_form == "sharded" and not self.part_artifact_refs:
            raise ValueError("sharded annotation output requires part artifacts")

    @property
    def part_count(self) -> int:
        return len(self.part_artifact_refs) if self.output_form == "sharded" else 1

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "source_dataset_uri": self.source_dataset_uri,
            "run_id": self.run_id,
            "store_name": self.store_name,
            "parquet_ref": self.parquet_ref.to_dict(),
            "jsonl_ref": None if self.jsonl_ref is None else self.jsonl_ref.to_dict(),
            "counts": self.counts.to_dict(),
            "jsonl_status": self.jsonl_status,
            "jsonl_row_limit": self.jsonl_row_limit,
            "output_form": self.output_form,
            "part_artifact_refs": [ref.to_dict() for ref in self.part_artifact_refs],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AnnotationPublishResult:
        return cls(
            dataset_id=value["dataset_id"],
            source_dataset_uri=value["source_dataset_uri"],
            run_id=value["run_id"],
            store_name=value["store_name"],
            parquet_ref=ArtifactRef.from_dict(value["parquet_ref"]),
            jsonl_ref=None
            if value["jsonl_ref"] is None
            else ArtifactRef.from_dict(value["jsonl_ref"]),
            counts=AnnotationCounts(**value["counts"]),
            jsonl_status=cast(
                Literal["not_requested", "published", "skipped_row_limit"], value["jsonl_status"]
            ),
            jsonl_row_limit=value["jsonl_row_limit"],
            output_form=value["output_form"],
            part_artifact_refs=tuple(
                ArtifactRef.from_dict(ref) for ref in value["part_artifact_refs"]
            ),
        )


class AnnotationPublisher:
    """Build, verify, and publish annotation files with bounded Driver memory."""

    def __init__(
        self,
        stores: StoreSet | None = None,
        *,
        scratch_root: str | Path | None = None,
        router: OutputRouter | None = None,
        single_file_row_limit: int = DEFAULT_ANNOTATION_SINGLE_FILE_ROW_LIMIT,
        single_file_size_limit: int = DEFAULT_ANNOTATION_SINGLE_FILE_SIZE_LIMIT,
        part_row_limit: int = DEFAULT_ANNOTATION_PART_ROW_LIMIT,
        jsonl_row_limit: int = DEFAULT_ANNOTATION_JSONL_ROW_LIMIT,
        formats: Iterable[AnnotationFormat | str] | None = None,
    ) -> None:
        self._stores = stores
        if router is not None and stores is None:
            raise ValueError("router requires stores")
        self._router = None if stores is None else router or OutputRouter(stores)
        if self._router is not None and self._router.stores is not stores:
            raise ValueError("router must use the same StoreSet passed to AnnotationPublisher")
        self._scratch_root = None if scratch_root is None else Path(scratch_root).expanduser()
        self._single_file_row_limit = _positive_int(single_file_row_limit, "single_file_row_limit")
        self._single_file_size_limit = _positive_int(
            single_file_size_limit, "single_file_size_limit"
        )
        self._part_row_limit = _positive_int(part_row_limit, "part_row_limit")
        self._jsonl_row_limit = _positive_int(jsonl_row_limit, "jsonl_row_limit")
        configured_formats = formats
        if (
            configured_formats is None
            and stores is not None
            and stores.profile is not None
            and stores.profile.publication is not None
        ):
            configured_formats = stores.profile.publication.annotation_formats
        self._formats = _normalize_formats(
            (AnnotationFormat.PARQUET, AnnotationFormat.JSONL)
            if configured_formats is None
            else configured_formats
        )
        if self._scratch_root is not None:
            self._scratch_root.mkdir(parents=True, exist_ok=True)
            if not self._scratch_root.is_dir():
                raise AnnotationSchemaError(
                    f"annotation scratch root is not a directory: {self._scratch_root}"
                )

    @property
    def formats(self) -> tuple[AnnotationFormat, ...]:
        return self._formats

    def publish(
        self,
        *,
        manifest: DatasetManifest,
        run_id: str,
        derivations: Iterable[EpisodeDerivation],
        target: ResolvedOutputTarget | None = None,
        source_spool_path: Path | None = None,
    ) -> AnnotationPublishResult:
        started = monotonic()
        normalized_run_id = validate_annotation_run_id(run_id)
        _LOGGER.info(
            "annotation publication started run_id=%s dataset_uri=%s formats=%s",
            normalized_run_id,
            manifest.dataset_uri,
            ",".join(value.value for value in self._formats),
            extra={"event": "annotation.publication.started"},
        )
        store_name, store, publication_root_uri = self._select_store(
            manifest.dataset_uri,
            target=target,
        )
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root,
            prefix=f".annotation-{normalized_run_id}.",
        ) as directory:
            attempt = Path(directory)
            with AnnotationRowSpool(
                attempt / "rows.sqlite3" if source_spool_path is None else source_spool_path,
                read_only_dataset_id=None if source_spool_path is None else manifest.dataset_id,
            ) as spool:
                if source_spool_path is None:
                    spool.append_derivations(manifest, derivations)
                elif next(iter(derivations), None) is not None:
                    raise AnnotationSchemaError(
                        "prepared annotation publication cannot mix sources"
                    )
                stats = spool.stats()
                if stats.row_count == 0:
                    raise AnnotationSchemaError("annotation publication requires at least one row")
                expected = AnnotationFileSummary(stats.row_count, stats.counts)
                sharded = (
                    stats.row_count > self._single_file_row_limit
                    or stats.payload_size_bytes > self._single_file_size_limit
                )
                self._reject_conflicting_output_form(
                    store,
                    manifest=manifest,
                    publication_root_uri=publication_root_uri,
                    run_id=normalized_run_id,
                    sharded=sharded,
                )
                if sharded:
                    published = self._publish_sharded(
                        store_name,
                        store,
                        manifest=manifest,
                        publication_root_uri=publication_root_uri,
                        run_id=normalized_run_id,
                        spool=spool,
                        expected=expected,
                        attempt=attempt,
                    )
                else:
                    published = self._publish_single(
                        store_name,
                        store,
                        manifest=manifest,
                        publication_root_uri=publication_root_uri,
                        run_id=normalized_run_id,
                        spool=spool,
                        expected=expected,
                        attempt=attempt,
                    )

        _LOGGER.info(
            "annotation publication finished run_id=%s dataset_uri=%s rows=%d "
            "jsonl=%s elapsed_seconds=%.3f",
            normalized_run_id,
            manifest.dataset_uri,
            published.counts.annotation_row_count,
            published.jsonl_status,
            monotonic() - started,
            extra={"event": "annotation.publication.finished"},
        )
        return published

    def recover_existing(
        self,
        *,
        manifest: DatasetManifest,
        run_id: str,
        target: ResolvedOutputTarget | None = None,
    ) -> AnnotationPublishResult | None:
        """Recover verified formal outputs without replaying committed derivations."""

        from recipe.govern.governance.annotation.errors import AnnotationVerificationError
        from recipe.govern.governance.annotation.verifier import AnnotationDatasetVerifier

        if self._stores is None:
            raise AnnotationSchemaError("Annotation recovery requires explicit Stores")
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=f".annotation-recovery-{run_id}."
        ) as directory:
            try:
                verified = AnnotationDatasetVerifier(
                    self._stores, scratch_root=directory, router=self._router
                ).verify(manifest=manifest, run_id=run_id, target=target)
            except (AnnotationVerificationError, AnnotationSchemaError, StorageNotFoundError):
                return None
        jsonl_ref = self.repair_jsonl_from_parquet(manifest=manifest, run_id=run_id, target=target)
        return AnnotationPublishResult(
            dataset_id=manifest.dataset_id,
            source_dataset_uri=manifest.dataset_uri,
            run_id=run_id,
            store_name=verified.store_name,
            parquet_ref=verified.artifact_ref,
            jsonl_ref=jsonl_ref,
            counts=verified.counts,
            jsonl_status=self._jsonl_status(jsonl_ref, verified.row_count),
            jsonl_row_limit=self._jsonl_row_limit,
            output_form=verified.output_form,
            part_artifact_refs=verified.part_artifact_refs,
        )

    def repair_jsonl_from_parquet(
        self,
        *,
        manifest: DatasetManifest,
        run_id: str,
        target: ResolvedOutputTarget | None = None,
    ) -> ArtifactRef | None:
        """Rebuild optional JSONL from verified Parquet without running Operators."""

        if AnnotationFormat.JSONL not in self._formats:
            return None
        if self._stores is None:
            raise AnnotationSchemaError("JSONL repair requires explicit Stores")
        from recipe.govern.governance.annotation.verifier import AnnotationDatasetVerifier

        normalized_run_id = validate_annotation_run_id(run_id)
        _, store, publication_root_uri = self._select_store(manifest.dataset_uri, target=target)
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=f".annotation-repair-{normalized_run_id}."
        ) as directory:
            attempt = Path(directory)
            verified = AnnotationDatasetVerifier(
                self._stores, scratch_root=attempt / "verify", router=self._router
            ).verify(manifest=manifest, run_id=normalized_run_id, target=target)
            if verified.row_count > self._jsonl_row_limit:
                self._warn_jsonl_skipped(manifest, normalized_run_id, verified.row_count)
                return None
            refs = (
                verified.part_artifact_refs
                if verified.output_form == "sharded"
                else (verified.artifact_ref,)
            )
            parquet_paths: list[Path] = []
            for index, ref in enumerate(refs):
                local_path = attempt / f"part-{index:05d}.parquet"
                with (
                    store.open_reader(ref.location, expected_version=ref.version) as source,
                    local_path.open("wb") as destination,
                ):
                    shutil.copyfileobj(source, destination)
                if compute_file_identity(local_path) != ref.identity:
                    raise AnnotationSchemaError("verified Parquet changed during JSONL repair")
                parquet_paths.append(local_path)

            def rows() -> Iterable[AnnotationRow]:
                for path in parquet_paths:
                    yield from iter_annotation_file(path, storage_format=AnnotationFormat.PARQUET)

            expected = AnnotationFileSummary(verified.row_count, verified.counts)
            jsonl_path = attempt / f"{normalized_run_id}.jsonl"
            try:
                if (
                    write_ordered_annotation_file(
                        jsonl_path, rows=rows(), storage_format=AnnotationFormat.JSONL
                    )
                    != expected
                ):
                    raise AnnotationSchemaError("repaired JSONL summary differs from Parquet")
                verify_annotation_file(
                    jsonl_path, storage_format=AnnotationFormat.JSONL, expected=expected
                )
                jsonl_location = store.parse_location(
                    join_dataset_uri(
                        publication_root_uri,
                        annotation_file_key(normalized_run_id, AnnotationFormat.JSONL),
                    ),
                    role=StorageRole.GOVERNANCE,
                )
                try:
                    observed = store.stat(jsonl_location)
                except StorageNotFoundError:
                    pass
                else:
                    identity = compute_file_identity(jsonl_path)
                    existing = ArtifactRef(
                        location=jsonl_location,
                        kind="annotation",
                        size_bytes=identity.size_bytes,
                        sha256=identity.sha256,
                        state=ArtifactState.COMMITTED,
                        version=observed.version,
                        producer=ProducerIdentity(
                            run_id=normalized_run_id, stage_name="annotation_finalize"
                        ),
                    )
                    if store.verify(existing, level=VerificationLevel.CONTENT).valid:
                        return existing
                return self._replace(
                    store,
                    manifest=manifest,
                    publication_root_uri=publication_root_uri,
                    run_id=normalized_run_id,
                    storage_format=AnnotationFormat.JSONL,
                    local_path=jsonl_path,
                )
            except Exception as error:
                raise AnnotationPublicationError(
                    "annotation JSONL repair failed after verified Parquet read",
                    failed_format=AnnotationFormat.JSONL.value,
                    parquet_ref=verified.artifact_ref,
                ) from error

    def _publish_single(
        self,
        store_name: str,
        store: ArtifactStore,
        *,
        manifest: DatasetManifest,
        publication_root_uri: str,
        run_id: str,
        spool: AnnotationRowSpool,
        expected: AnnotationFileSummary,
        attempt: Path,
    ) -> AnnotationPublishResult:
        parquet_path = attempt / f"{run_id}.parquet"
        materialize_started = monotonic()
        _LOGGER.info(
            "annotation Parquet materialization started run_id=%s dataset_uri=%s rows=%d",
            run_id,
            manifest.dataset_uri,
            expected.row_count,
            extra={"event": "annotation.parquet.materialization.started"},
        )
        spool.write_verified_parquet(parquet_path, expected=expected)
        _LOGGER.info(
            "annotation Parquet materialization completed run_id=%s dataset_uri=%s "
            "bytes=%d elapsed_seconds=%.3f",
            run_id,
            manifest.dataset_uri,
            parquet_path.stat().st_size,
            monotonic() - materialize_started,
            extra={"event": "annotation.parquet.materialization.completed"},
        )
        try:
            parquet_ref = self._replace(
                store,
                manifest=manifest,
                publication_root_uri=publication_root_uri,
                run_id=run_id,
                storage_format=AnnotationFormat.PARQUET,
                local_path=parquet_path,
            )
        except Exception as error:
            raise AnnotationPublicationError(
                "annotation Parquet publication failed "
                f"run_id={run_id} dataset_uri={manifest.dataset_uri}",
                failed_format=AnnotationFormat.PARQUET.value,
            ) from error

        jsonl_ref = self._publish_jsonl_if_enabled(
            store,
            manifest=manifest,
            publication_root_uri=publication_root_uri,
            run_id=run_id,
            spool=spool,
            expected=expected,
            attempt=attempt,
            parquet_ref=parquet_ref,
        )

        return AnnotationPublishResult(
            dataset_id=manifest.dataset_id,
            source_dataset_uri=manifest.dataset_uri,
            run_id=run_id,
            store_name=store_name,
            parquet_ref=parquet_ref,
            jsonl_ref=jsonl_ref,
            counts=expected.counts,
            jsonl_status=self._jsonl_status(jsonl_ref, expected.row_count),
            jsonl_row_limit=self._jsonl_row_limit,
        )

    def _publish_sharded(
        self,
        store_name: str,
        store: ArtifactStore,
        *,
        manifest: DatasetManifest,
        publication_root_uri: str,
        run_id: str,
        spool: AnnotationRowSpool,
        expected: AnnotationFileSummary,
        attempt: Path,
    ) -> AnnotationPublishResult:
        prepared_parts: list[tuple[Path, str, AnnotationPart]] = []
        part_refs: list[ArtifactRef] = []
        parts: list[AnnotationPart] = []
        try:
            for part_index, (after, start, end, row_count) in enumerate(
                spool.part_ranges(row_limit=self._part_row_limit)
            ):
                local_path = attempt / f"part-{part_index:05d}.parquet"
                summary = write_ordered_annotation_file(
                    local_path,
                    rows=spool.rows_range(after=after, end=end),
                    storage_format=AnnotationFormat.PARQUET,
                )
                if summary.row_count != row_count:
                    raise AnnotationSchemaError("annotation shard row count does not reconcile")
                verify_annotation_file(
                    local_path,
                    storage_format=AnnotationFormat.PARQUET,
                    expected=summary,
                    expected_rows=spool.rows_range(after=after, end=end),
                )
                key = annotation_part_key(run_id, part_index)
                local_identity = compute_file_identity(local_path)
                part = AnnotationPart(
                    path=key,
                    row_count=row_count,
                    size_bytes=local_identity.size_bytes,
                    sha256=local_identity.sha256,
                    min_episode_index=start[0],
                    max_episode_index=end[0],
                )
                prepared_parts.append((local_path, key, part))
                parts.append(part)

            manifest_value = AnnotationShardManifest.create(
                dataset_id=manifest.dataset_id,
                run_id=run_id,
                row_count_total=expected.row_count,
                parts=tuple(parts),
            )
            manifest_path = attempt / "_manifest.json"
            manifest_path.write_bytes(manifest_value.to_bytes())

            # Dataset-local barrier: do not publish a remote part until every part
            # and the manifest have been materialized and verified locally.
            for local_path, key, prepared in prepared_parts:
                part_ref = self._replace_key(
                    store,
                    manifest=manifest,
                    publication_root_uri=publication_root_uri,
                    run_id=run_id,
                    key=key,
                    local_path=local_path,
                    kind="annotation_part",
                )
                if part_ref.identity != ArtifactIdentity(
                    prepared.size_bytes,
                    prepared.sha256,
                ):
                    raise DataInvariantError(
                        "published annotation part identity differs from locally verified bytes"
                    )
                part_refs.append(part_ref)
            manifest_ref = self._replace_key(
                store,
                manifest=manifest,
                publication_root_uri=publication_root_uri,
                run_id=run_id,
                key=annotation_shard_manifest_key(run_id),
                local_path=manifest_path,
                kind="annotation_manifest",
            )
        except Exception as error:
            raise AnnotationPublicationError(
                "sharded annotation Parquet publication failed "
                f"run_id={run_id} dataset_uri={manifest.dataset_uri}",
                failed_format=AnnotationFormat.PARQUET.value,
            ) from error

        jsonl_ref = self._publish_jsonl_if_enabled(
            store,
            manifest=manifest,
            publication_root_uri=publication_root_uri,
            run_id=run_id,
            spool=spool,
            expected=expected,
            attempt=attempt,
            parquet_ref=manifest_ref,
        )
        return AnnotationPublishResult(
            dataset_id=manifest.dataset_id,
            source_dataset_uri=manifest.dataset_uri,
            run_id=run_id,
            store_name=store_name,
            parquet_ref=manifest_ref,
            jsonl_ref=jsonl_ref,
            counts=expected.counts,
            jsonl_status=self._jsonl_status(jsonl_ref, expected.row_count),
            jsonl_row_limit=self._jsonl_row_limit,
            output_form="sharded",
            part_artifact_refs=tuple(part_refs),
        )

    def _publish_jsonl_if_enabled(
        self,
        store: ArtifactStore,
        *,
        manifest: DatasetManifest,
        publication_root_uri: str,
        run_id: str,
        spool: AnnotationRowSpool,
        expected: AnnotationFileSummary,
        attempt: Path,
        parquet_ref: ArtifactRef,
    ) -> ArtifactRef | None:
        if AnnotationFormat.JSONL not in self._formats:
            _LOGGER.info(
                "annotation JSONL skipped by deployment format selection "
                "run_id=%s dataset_uri=%s formats=%s",
                run_id,
                manifest.dataset_uri,
                ",".join(value.value for value in self._formats),
                extra={"event": "annotation.jsonl.skipped"},
            )
            return None
        if expected.row_count > self._jsonl_row_limit:
            self._warn_jsonl_skipped(manifest, run_id, expected.row_count)
            return None

        jsonl_path = attempt / f"{run_id}.jsonl"
        materialize_started = monotonic()
        _LOGGER.info(
            "annotation JSONL materialization started run_id=%s dataset_uri=%s rows=%d",
            run_id,
            manifest.dataset_uri,
            expected.row_count,
            extra={"event": "annotation.jsonl.materialization.started"},
        )
        try:
            jsonl_summary = write_ordered_annotation_file(
                jsonl_path,
                rows=spool.rows(),
                storage_format=AnnotationFormat.JSONL,
            )
            if jsonl_summary != expected:
                raise AnnotationSchemaError("annotation JSONL materialization summary differs")
            verify_annotation_file(
                jsonl_path,
                storage_format=AnnotationFormat.JSONL,
                expected=expected,
                expected_rows=spool.rows(),
            )
            _LOGGER.info(
                "annotation JSONL materialization completed run_id=%s dataset_uri=%s "
                "bytes=%d elapsed_seconds=%.3f",
                run_id,
                manifest.dataset_uri,
                jsonl_path.stat().st_size,
                monotonic() - materialize_started,
                extra={"event": "annotation.jsonl.materialization.completed"},
            )
            return self._replace(
                store,
                manifest=manifest,
                publication_root_uri=publication_root_uri,
                run_id=run_id,
                storage_format=AnnotationFormat.JSONL,
                local_path=jsonl_path,
            )
        except Exception as error:
            _LOGGER.warning(
                "annotation JSONL publication failed after authoritative Parquet commit "
                "run_id=%s dataset_uri=%s error_type=%s error=%s",
                run_id,
                manifest.dataset_uri,
                type(error).__name__,
                error,
                exc_info=True,
            )
            raise AnnotationPublicationError(
                "annotation JSONL publication failed after authoritative Parquet commit "
                f"run_id={run_id} dataset_uri={manifest.dataset_uri}",
                failed_format=AnnotationFormat.JSONL.value,
                parquet_ref=parquet_ref,
            ) from error

    def _jsonl_status(
        self, ref: ArtifactRef | None, row_count: int
    ) -> Literal["not_requested", "published", "skipped_row_limit"]:
        if AnnotationFormat.JSONL not in self._formats:
            return "not_requested"
        if row_count > self._jsonl_row_limit:
            return "skipped_row_limit"
        if ref is None:
            raise AnnotationSchemaError("requested JSONL was not published")
        return "published"

    def _select_store(
        self,
        dataset_uri: str,
        *,
        target: ResolvedOutputTarget | None = None,
    ) -> tuple[str, ArtifactStore, str]:
        if self._stores is not None:
            assert self._router is not None
            resolved = require_dataset_output_target(
                target=target,
                router=self._router,
                stores=self._stores,
                kind=OutputKind.ANNOTATION,
                dataset_uri=dataset_uri,
            )
            return resolved.store_name, resolved.store, resolved.root_uri
        if target is not None:
            raise ValueError("target requires explicit stores")
        parsed = urlsplit(dataset_uri)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost") or not parsed.path:
            raise AnnotationSchemaError(
                "object-storage annotation publication requires explicit stores"
            )
        root = Path(unquote(parsed.path))
        return (
            "dataset",
            PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL),
            dataset_uri,
        )

    @staticmethod
    def _replace(
        store: ArtifactStore,
        *,
        manifest: DatasetManifest,
        publication_root_uri: str,
        run_id: str,
        storage_format: AnnotationFormat,
        local_path: Path,
    ) -> ArtifactRef:
        return AnnotationPublisher._replace_key(
            store,
            manifest=manifest,
            publication_root_uri=publication_root_uri,
            run_id=run_id,
            key=annotation_file_key(run_id, storage_format),
            local_path=local_path,
            kind="annotation",
        )

    @staticmethod
    def _replace_key(
        store: ArtifactStore,
        *,
        manifest: DatasetManifest,
        publication_root_uri: str,
        run_id: str,
        key: str,
        local_path: Path,
        kind: str,
    ) -> ArtifactRef:
        target = store.parse_location(
            join_dataset_uri(publication_root_uri, key),
            role=StorageRole.GOVERNANCE,
        )
        identity = compute_file_identity(local_path)
        publish_started = monotonic()
        _LOGGER.info(
            "annotation artifact publication started run_id=%s dataset_uri=%s "
            "target=%s bytes=%d verification=head_identity",
            run_id,
            manifest.dataset_uri,
            target.uri,
            identity.size_bytes,
            extra={"event": "annotation.artifact.publication.started"},
        )
        artifact_ref = store.replace_file(
            local_path,
            target,
            identity,
            kind=kind,
            producer=ProducerIdentity(run_id=run_id, stage_name="annotation_finalize"),
        )
        if artifact_ref.identity != identity:
            raise DataInvariantError(
                f"published annotation identity differs from local bytes: {target.uri}"
            )
        _LOGGER.info(
            "annotation artifact publication completed run_id=%s dataset_uri=%s "
            "target=%s bytes=%d elapsed_seconds=%.3f",
            run_id,
            manifest.dataset_uri,
            target.uri,
            identity.size_bytes,
            monotonic() - publish_started,
            extra={"event": "annotation.artifact.publication.completed"},
        )
        return artifact_ref

    @staticmethod
    def _exists(store: ArtifactStore, publication_root_uri: str, key: str) -> bool:
        location = store.parse_location(
            join_dataset_uri(publication_root_uri, key),
            role=StorageRole.GOVERNANCE,
        )
        try:
            store.stat(location)
        except StorageNotFoundError:
            return False
        return True

    def _reject_conflicting_output_form(
        self,
        store: ArtifactStore,
        *,
        manifest: DatasetManifest,
        publication_root_uri: str,
        run_id: str,
        sharded: bool,
    ) -> None:
        conflicting_key = (
            annotation_file_key(run_id, AnnotationFormat.PARQUET)
            if sharded
            else annotation_shard_manifest_key(run_id)
        )
        if self._exists(store, publication_root_uri, conflicting_key):
            raise AnnotationSchemaError(
                "the same run_id already exists in the conflicting annotation output form: "
                f"{join_dataset_uri(publication_root_uri, conflicting_key)}"
            )

    def _warn_jsonl_skipped(self, manifest: DatasetManifest, run_id: str, row_count: int) -> None:
        _LOGGER.warning(
            "annotation JSONL skipped by deployment capacity gate "
            "run_id=%s dataset_uri=%s rows=%d jsonl_row_limit=%d",
            run_id,
            manifest.dataset_uri,
            row_count,
            self._jsonl_row_limit,
        )


def _positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalize_formats(
    values: Iterable[AnnotationFormat | str],
) -> tuple[AnnotationFormat, ...]:
    try:
        normalized = tuple(
            value if isinstance(value, AnnotationFormat) else AnnotationFormat(value)
            for value in values
        )
    except (TypeError, ValueError) as error:
        raise ValueError("formats supports only 'parquet' and 'jsonl'") from error
    if len(set(normalized)) != len(normalized):
        raise ValueError("formats must not contain duplicates")
    if AnnotationFormat.PARQUET not in normalized:
        raise ValueError("formats must include authoritative 'parquet'")
    return tuple(
        value for value in (AnnotationFormat.PARQUET, AnnotationFormat.JSONL) if value in normalized
    )
