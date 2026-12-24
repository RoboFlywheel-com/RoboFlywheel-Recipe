"""Source-colocated Governance publication without pointers or compare-and-swap state."""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.storage import (
    ArtifactRef,
    OutputKind,
    OutputRouter,
    ResolvedOutputTarget,
    StorageNotFoundError,
    StoragePreconditionFailedError,
    StorageRole,
    StoreSet,
    require_dataset_output_target,
)
from recipe.common.storage.file_work import FileWorkQueue
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.governance.errors import (
    GovernanceCoverageError,
    GovernancePublicationConflict,
    GovernanceSchemaError,
    GovernanceVerificationError,
)
from recipe.govern.governance.paths import (
    governance_alternate_file_key,
    governance_file_key,
    governance_shard_manifest_key,
    join_dataset_uri,
)
from recipe.govern.governance.schema import (
    GovernanceCounts,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFileMetadata,
    GovernanceFormat,
    GovernanceRow,
    stream_governance_file,
    verify_governance_file,
)
from recipe.govern.governance.sharding import GovernanceShardManifest
from recipe.govern.governance.verifier import GovernanceDatasetVerifier
from recipe.govern.governance.writer import (
    DEFAULT_GOVERNANCE_PART_ROW_LIMIT,
    DEFAULT_GOVERNANCE_SINGLE_FILE_ROW_LIMIT,
    DEFAULT_GOVERNANCE_SINGLE_FILE_SIZE_LIMIT,
    GovernanceWriter,
    GovernanceWriteResult,
)

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GovernancePublishResult:
    """Per-dataset outcome of publishing one exact run file."""

    store_name: str
    file: GovernanceWriteResult
    published: bool = True


class GovernancePublisher:
    """Route to the source store and replace only ``<run_id>.<format>``."""

    def __init__(
        self,
        stores: StoreSet,
        *,
        scratch_root: str | Path,
        router: OutputRouter | None = None,
        single_file_row_limit: int = DEFAULT_GOVERNANCE_SINGLE_FILE_ROW_LIMIT,
        single_file_size_limit: int = DEFAULT_GOVERNANCE_SINGLE_FILE_SIZE_LIMIT,
        part_row_limit: int = DEFAULT_GOVERNANCE_PART_ROW_LIMIT,
        row_batch_size: int | None = None,
        file_work_concurrency: int | None = None,
    ) -> None:
        self._stores = stores
        self._router = router or OutputRouter(stores)
        if self._router.stores is not stores:
            raise ValueError("router must use the same StoreSet passed to GovernancePublisher")
        self._scratch_root = Path(scratch_root)
        self._single_file_row_limit = single_file_row_limit
        self._single_file_size_limit = single_file_size_limit
        self._part_row_limit = part_row_limit
        if row_batch_size is not None and (type(row_batch_size) is not int or row_batch_size <= 0):
            raise ValueError("row_batch_size must be a positive integer")
        if file_work_concurrency is not None and (
            type(file_work_concurrency) is not int or file_work_concurrency <= 0
        ):
            raise ValueError("file_work_concurrency must be a positive integer")
        self._row_batch_size = row_batch_size
        self._file_work_concurrency = file_work_concurrency

    @property
    def scratch_root(self) -> Path:
        """Return the deployment-selected node scratch used for bounded finalization."""

        return self._scratch_root

    @property
    def file_work(self) -> FileWorkQueue | None:
        budget = self._stores.transfer_budget
        return None if budget is None else budget.file_work

    @property
    def file_work_workers(self) -> int:
        budget = self._stores.transfer_budget
        configured = 16 if budget is None else budget.profile.max_concurrent_requests
        return min(configured, self._file_work_concurrency or configured)

    @property
    def part_row_limit(self) -> int:
        return self._part_row_limit

    @property
    def single_file_row_limit(self) -> int:
        return self._single_file_row_limit

    @property
    def single_file_size_limit(self) -> int:
        return self._single_file_size_limit

    def formal_output_exists(
        self,
        manifest: DatasetManifest,
        run_id: str,
        storage_format: GovernanceFormat,
        *,
        target: ResolvedOutputTarget | None = None,
    ) -> bool:
        resolved = self._target(manifest.dataset_uri, target)
        for key in (
            governance_file_key(run_id, storage_format),
            governance_shard_manifest_key(run_id),
        ):
            location = resolved.store.parse_location(
                join_dataset_uri(resolved.root_uri, key),
                role=StorageRole.GOVERNANCE,
            )
            try:
                resolved.store.stat(location)
            except StorageNotFoundError:
                continue
            return True
        return False

    def recover_existing(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
        expected_episode_refs: Iterable[EpisodeRef],
        storage_format: GovernanceFormat = GovernanceFormat.PARQUET,
        target: ResolvedOutputTarget | None = None,
        retain_local_root: Path | None = None,
    ) -> GovernancePublishResult | None:
        """Return a verified existing publication only when its identity matches exactly.

        Missing, unverifiable, or identity-mismatched publications return ``None`` so
        the caller overwrites them; an identity mismatch is logged because reusing a
        run_id across different plans or sources is not otherwise guarded.
        """

        target = self._target(manifest.dataset_uri, target)
        store_name, store = target.store_name, target.store
        publication_root_uri = target.root_uri
        locations = (
            store.parse_location(
                join_dataset_uri(
                    publication_root_uri, governance_file_key(identity.run_id, storage_format)
                ),
                role=StorageRole.GOVERNANCE,
            ),
            store.parse_location(
                join_dataset_uri(
                    publication_root_uri, governance_shard_manifest_key(identity.run_id)
                ),
                role=StorageRole.GOVERNANCE,
            ),
        )
        found = False
        for location in locations:
            try:
                store.stat(location)
            except StorageNotFoundError:
                continue
            found = True
            break
        if not found:
            return None
        try:
            verified = GovernanceDatasetVerifier(
                self._stores,
                scratch_root=self._scratch_root,
                router=self._router,
            ).verify(
                manifest=manifest,
                expected_episode_refs=expected_episode_refs,
                run_id=identity.run_id,
                storage_format=storage_format,
                target=target,
                retain_local_root=retain_local_root,
            )
        except (
            GovernanceCoverageError,
            GovernanceSchemaError,
            GovernanceVerificationError,
        ) as error:
            cause = error.__cause__
            while cause is not None:
                if isinstance(cause, FileNotFoundError):
                    raise FileNotFoundError(
                        f"required Governance artifact is missing: run_id={identity.run_id} "
                        f"dataset_uri={identity.dataset_uri}: {cause}"
                    ) from error
                cause = cause.__cause__
            return None
        if verified.metadata.identity != identity:
            for path in verified.local_data_paths:
                path.unlink(missing_ok=True)
            _LOGGER.warning(
                "overwriting a verified Governance publication with a different identity "
                "run_id=%s dataset_uri=%s uri=%s "
                "existing_source_fingerprint=%s requested_source_fingerprint=%s "
                "existing_plan_fingerprint=%s requested_plan_fingerprint=%s",
                identity.run_id,
                identity.dataset_uri,
                verified.artifact_ref.location.uri,
                verified.metadata.identity.source_dataset_fingerprint,
                identity.source_dataset_fingerprint,
                verified.metadata.identity.governance_plan_fingerprint,
                identity.governance_plan_fingerprint,
            )
            return None
        return GovernancePublishResult(
            store_name=store_name,
            file=GovernanceWriteResult(
                metadata=verified.metadata,
                artifact_ref=verified.artifact_ref,
                output_form=verified.output_form,
                part_artifact_refs=verified.part_artifact_refs,
                local_data_paths=verified.local_data_paths,
            ),
        )

    def publish(
        self,
        *,
        manifest: DatasetManifest,
        identity: GovernanceFileIdentity,
        rows: Iterable[GovernanceRow],
        expected_episode_refs: Iterable[EpisodeRef],
        storage_format: GovernanceFormat = GovernanceFormat.PARQUET,
        target: ResolvedOutputTarget | None = None,
        schema_descriptor: GovernanceSchemaDescriptor | None = None,
        retain_local_root: Path | None = None,
        source_spool_path: Path | None = None,
        presealed_parts: dict[int, ArtifactRef] | None = None,
    ) -> GovernancePublishResult:
        target = self._target(manifest.dataset_uri, target)
        store_name, store = target.store_name, target.store
        publication_root_uri = target.root_uri
        alternate = store.parse_location(
            join_dataset_uri(
                publication_root_uri,
                governance_alternate_file_key(identity.run_id, storage_format),
            ),
            role=StorageRole.GOVERNANCE,
        )
        try:
            store.stat(alternate)
        except StorageNotFoundError:
            pass
        else:
            raise GovernancePublicationConflict(
                "the same run_id already exists in the alternate Governance format: "
                f"{alternate.uri}"
            )
        shard_manifest_location = store.parse_location(
            join_dataset_uri(publication_root_uri, governance_shard_manifest_key(identity.run_id)),
            role=StorageRole.GOVERNANCE,
        )
        try:
            with store.open_reader(shard_manifest_location) as stream:
                existing_manifest = GovernanceShardManifest.from_bytes(stream.read())
        except StorageNotFoundError:
            pass
        else:
            if existing_manifest.storage_format is not storage_format:
                raise GovernancePublicationConflict(
                    "the same run_id already exists in the alternate Governance format: "
                    f"{shard_manifest_location.uri}"
                )
        result = GovernanceWriter(
            store,
            scratch_root=self._scratch_root,
            single_file_row_limit=self._single_file_row_limit,
            single_file_size_limit=self._single_file_size_limit,
            part_row_limit=self._part_row_limit,
            file_work=self.file_work,
            row_batch_size=self._row_batch_size,
            file_work_concurrency=self._file_work_concurrency,
            publication_root_uri=publication_root_uri,
        ).write_file(
            manifest=manifest,
            identity=identity,
            rows=rows,
            expected_episode_refs=expected_episode_refs,
            storage_format=storage_format,
            schema_descriptor=schema_descriptor,
            retain_local_root=retain_local_root,
            source_spool_path=source_spool_path,
            presealed_parts=presealed_parts,
        )
        return GovernancePublishResult(store_name=store_name, file=result)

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
        target: ResolvedOutputTarget | None = None,
    ) -> ArtifactRef:
        target = self._target(manifest.dataset_uri, target)
        return GovernanceWriter(
            target.store,
            scratch_root=self._scratch_root,
            single_file_row_limit=self._single_file_row_limit,
            single_file_size_limit=self._single_file_size_limit,
            part_row_limit=self._part_row_limit,
            file_work=self.file_work,
            row_batch_size=self._row_batch_size,
            file_work_concurrency=self._file_work_concurrency,
            publication_root_uri=target.root_uri,
        ).seal_part(
            manifest=manifest,
            identity=identity,
            source_spool_path=source_spool_path,
            part_index=part_index,
            after=after,
            end=end,
            expected_rows=expected_rows,
            storage_format=storage_format,
            schema_descriptor=schema_descriptor,
        )

    def publish_presealed_parts(
        self,
        *,
        manifest: DatasetManifest,
        metadata: GovernanceFileMetadata,
        part_refs: tuple[ArtifactRef, ...],
        target: ResolvedOutputTarget | None = None,
    ) -> GovernancePublishResult:
        resolved = self._target(manifest.dataset_uri, target)
        alternate = resolved.store.parse_location(
            join_dataset_uri(
                resolved.root_uri,
                governance_alternate_file_key(metadata.identity.run_id, metadata.storage_format),
            ),
            role=StorageRole.GOVERNANCE,
        )
        try:
            resolved.store.stat(alternate)
        except StorageNotFoundError:
            pass
        else:
            raise GovernancePublicationConflict(
                "the same run_id already exists in the alternate Governance format: "
                f"{alternate.uri}"
            )
        manifest_location = resolved.store.parse_location(
            join_dataset_uri(
                resolved.root_uri, governance_shard_manifest_key(metadata.identity.run_id)
            ),
            role=StorageRole.GOVERNANCE,
        )
        try:
            with resolved.store.open_reader(manifest_location) as stream:
                existing_manifest = GovernanceShardManifest.from_bytes(stream.read())
        except StorageNotFoundError:
            pass
        else:
            if existing_manifest.storage_format is not metadata.storage_format:
                raise GovernancePublicationConflict(
                    "the same run_id already exists in the alternate Governance format: "
                    f"{manifest_location.uri}"
                )
        writer = GovernanceWriter(
            resolved.store,
            scratch_root=self._scratch_root,
            single_file_row_limit=self._single_file_row_limit,
            single_file_size_limit=self._single_file_size_limit,
            part_row_limit=self._part_row_limit,
            file_work=self.file_work,
            row_batch_size=self._row_batch_size,
            file_work_concurrency=self._file_work_concurrency,
            publication_root_uri=resolved.root_uri,
        )
        return GovernancePublishResult(
            store_name=resolved.store_name,
            file=writer.publish_presealed_parts(
                manifest=manifest, metadata=metadata, part_refs=part_refs
            ),
        )

    def stream_published_rows(
        self,
        publication: GovernancePublishResult,
        *,
        storage_format: GovernanceFormat,
    ) -> Iterator[GovernanceRow]:
        """Stream exact published rows, preferring retained verified local bytes."""

        store = self._stores.require(publication.store_name)
        write_result = publication.file
        refs = (
            write_result.part_artifact_refs
            if write_result.output_form == "sharded"
            else (write_result.artifact_ref,)
        )
        if write_result.local_data_paths and all(
            path.is_file() for path in write_result.local_data_paths
        ):
            _LOGGER.info(
                "Catalog projection reusing retained Governance files run_id=%s dataset_uri=%s "
                "files=%d",
                write_result.identity.run_id,
                write_result.identity.dataset_uri,
                len(write_result.local_data_paths),
                extra={"event": "catalog.governance_source.local"},
            )
            yield from _stream_verified_local_rows(
                write_result,
                refs=refs,
                storage_format=storage_format,
            )
            return
        _LOGGER.info(
            "Catalog projection reading Governance from publication store run_id=%s dataset_uri=%s",
            write_result.identity.run_id,
            write_result.identity.dataset_uri,
            extra={"event": "catalog.governance_source.remote"},
        )
        if write_result.output_form == "sharded":
            _verify_exact_artifact_bytes(store, write_result.artifact_ref)
        observed_rows = 0
        observed_counts = {state: 0 for state in GovernanceEpisodeState}
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=".governance-readback."
        ) as directory:
            root = Path(directory)
            for index, ref in enumerate(refs):
                local_path = root / f"part-{index:06d}.{storage_format.value}"
                digest = hashlib.sha256()
                size_bytes = 0
                try:
                    with (
                        store.open_reader(
                            ref.location,
                            expected_version=ref.version,
                        ) as source,
                        local_path.open("wb") as target,
                    ):
                        while chunk := source.read(1024 * 1024):
                            target.write(chunk)
                            digest.update(chunk)
                            size_bytes += len(chunk)
                except StoragePreconditionFailedError as error:
                    raise GovernanceVerificationError(
                        "published Governance artifact version differs from its verified reference"
                    ) from error
                observed_after = store.stat(ref.location)
                if ref.version is not None and not observed_after.matches_version(ref.version):
                    raise GovernanceVerificationError(
                        "published Governance artifact version differs from its verified reference"
                    )
                if size_bytes != ref.size_bytes or digest.hexdigest() != ref.sha256:
                    raise GovernanceVerificationError(
                        "published Governance artifact bytes differ from its verified reference"
                    )
                metadata = verify_governance_file(local_path, storage_format=storage_format)
                if (
                    metadata.identity != write_result.identity
                    or metadata.schema_descriptor != write_result.metadata.schema_descriptor
                ):
                    raise GovernanceSchemaError(
                        "published Governance artifact differs from publication identity or schema"
                    )
                _, rows = stream_governance_file(local_path, storage_format=storage_format)
                for row in rows:
                    observed_rows += 1
                    observed_counts[row.episode_state] += 1
                    yield row
        if observed_rows != write_result.row_count:
            raise GovernanceSchemaError(
                "published Governance artifacts differ from publication row count"
            )
        if (
            GovernanceCounts(
                active=observed_counts[GovernanceEpisodeState.ACTIVE],
                filtered=observed_counts[GovernanceEpisodeState.FILTERED],
                failed=observed_counts[GovernanceEpisodeState.FAILED],
                skipped=observed_counts[GovernanceEpisodeState.SKIPPED],
            )
            != write_result.counts
        ):
            raise GovernanceSchemaError(
                "published Governance artifacts differ from publication state counts"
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
            kind=OutputKind.GOVERNANCE,
            dataset_uri=dataset_uri,
        )


def _verify_exact_artifact_bytes(store: object, ref: object) -> None:
    """Fully read one exact published object without retaining its payload."""

    from recipe.common.storage import ArtifactRef, ArtifactStore

    if not isinstance(store, ArtifactStore) or not isinstance(ref, ArtifactRef):
        raise TypeError("exact artifact verification requires an ArtifactStore and ArtifactRef")
    digest = hashlib.sha256()
    size_bytes = 0
    with store.open_reader(
        ref.location,
        expected_version=ref.version,
    ) as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            size_bytes += len(chunk)
    observed = store.stat(ref.location)
    if (
        (ref.version is not None and not observed.matches_version(ref.version))
        or size_bytes != ref.size_bytes
        or ref.sha256 is None
        or digest.hexdigest() != ref.sha256
    ):
        raise GovernanceVerificationError(
            "published Governance manifest bytes differ from its verified reference"
        )


def _stream_verified_local_rows(
    write_result: GovernanceWriteResult,
    *,
    refs: tuple[ArtifactRef, ...],
    storage_format: GovernanceFormat,
) -> Iterator[GovernanceRow]:
    """Stream locally verified run-private files bound to the published ArtifactRefs."""

    if len(write_result.local_data_paths) != len(refs):
        raise GovernanceVerificationError(
            "retained Governance data file count differs from the publication"
        )
    observed_rows = 0
    observed_counts = {state: 0 for state in GovernanceEpisodeState}
    for local_path, ref in zip(write_result.local_data_paths, refs, strict=True):
        try:
            size_bytes = local_path.stat().st_size
        except OSError as error:
            raise GovernanceVerificationError(
                f"retained Governance data file is unavailable: {local_path}"
            ) from error
        if size_bytes != ref.size_bytes:
            raise GovernanceVerificationError(
                "retained Governance data file size differs from its verified reference"
            )
        metadata = verify_governance_file(local_path, storage_format=storage_format)
        if (
            metadata.identity != write_result.identity
            or metadata.schema_descriptor != write_result.metadata.schema_descriptor
        ):
            raise GovernanceSchemaError(
                "retained Governance data differs from publication identity or schema"
            )
        _, rows = stream_governance_file(local_path, storage_format=storage_format)
        for row in rows:
            observed_rows += 1
            observed_counts[row.episode_state] += 1
            yield row
    if observed_rows != write_result.row_count:
        raise GovernanceSchemaError("retained Governance data differs from publication row count")
    if (
        GovernanceCounts(
            active=observed_counts[GovernanceEpisodeState.ACTIVE],
            filtered=observed_counts[GovernanceEpisodeState.FILTERED],
            failed=observed_counts[GovernanceEpisodeState.FAILED],
            skipped=observed_counts[GovernanceEpisodeState.SKIPPED],
        )
        != write_result.counts
    ):
        raise GovernanceSchemaError(
            "retained Governance data differs from publication state counts"
        )
