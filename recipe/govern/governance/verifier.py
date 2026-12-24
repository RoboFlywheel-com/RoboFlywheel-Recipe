"""Exact-key Governance Sidecar verification for one explicit run."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef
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
from recipe.govern.governance._local_artifacts import retain_verified_data_files
from recipe.govern.governance.errors import GovernanceSchemaError, GovernanceVerificationError
from recipe.govern.governance.finalization import GovernanceRowSpool
from recipe.govern.governance.paths import (
    governance_alternate_file_key,
    governance_file_key,
    governance_part_key,
    governance_shard_manifest_key,
    join_dataset_uri,
)
from recipe.govern.governance.schema import (
    GovernanceCounts,
    GovernanceFileMetadata,
    GovernanceFormat,
    GovernanceRow,
    iter_verified_governance_rows,
    stream_governance_file,
    validate_governance_run_id,
)
from recipe.govern.governance.sharding import GovernanceShardManifest

_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True, slots=True)
class GovernanceDatasetVerification:
    store_name: str
    dataset_uri: str
    dataset_id: str
    run_id: str
    storage_format: GovernanceFormat
    source_dataset_fingerprint: str
    governance_plan_fingerprint: str
    episode_count: int
    row_count: int
    counts: GovernanceCounts
    size_bytes: int
    sha256: str
    metadata: GovernanceFileMetadata
    artifact_ref: ArtifactRef
    output_form: str
    part_artifact_refs: tuple[ArtifactRef, ...] = ()
    local_data_paths: tuple[Path, ...] = ()


class GovernanceDatasetVerifier:
    """Verify a caller-selected single-file or manifest-last sharded run."""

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
                "router must use the same StoreSet passed to GovernanceDatasetVerifier"
            )
        self._scratch_root = Path(scratch_root)
        self._scratch_root.mkdir(parents=True, exist_ok=True)

    def verify(
        self,
        *,
        manifest: DatasetManifest,
        expected_episode_refs: Iterable[EpisodeRef],
        run_id: str,
        storage_format: GovernanceFormat = GovernanceFormat.PARQUET,
        target: ResolvedOutputTarget | None = None,
        retain_local_root: Path | None = None,
    ) -> GovernanceDatasetVerification:
        validate_governance_run_id(run_id)
        target = self._target(manifest.dataset_uri, target)
        store_name, store = target.store_name, target.store
        publication_root_uri = target.root_uri
        single = store.parse_location(
            join_dataset_uri(publication_root_uri, governance_file_key(run_id, storage_format)),
            role=StorageRole.GOVERNANCE,
        )
        alternate = store.parse_location(
            join_dataset_uri(
                publication_root_uri,
                governance_alternate_file_key(run_id, storage_format),
            ),
            role=StorageRole.GOVERNANCE,
        )
        shard_manifest_location = store.parse_location(
            join_dataset_uri(publication_root_uri, governance_shard_manifest_key(run_id)),
            role=StorageRole.GOVERNANCE,
        )
        single_exists = _exists(store, single)
        alternate_exists = _exists(store, alternate)
        shard_exists = _exists(store, shard_manifest_location)
        if alternate_exists:
            raise GovernanceVerificationError(
                "the same run_id exists in both Governance formats; remove one explicitly"
            )
        if single_exists and shard_exists:
            raise GovernanceVerificationError(
                "the same run_id exists in both Governance output forms; remove one explicitly"
            )
        if not single_exists and not shard_exists:
            raise GovernanceVerificationError(
                f"Governance run file or shard manifest does not exist: {single.uri}"
            )

        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=f".{run_id}.verify."
        ) as directory:
            attempt = Path(directory)
            with GovernanceRowSpool(attempt / "rows.sqlite3") as spool:
                local_data_paths: tuple[Path, ...]
                episode_count = spool.append_expected_refs(
                    expected_episode_refs, dataset_uri=manifest.dataset_uri
                )
                if single_exists:
                    local_path = attempt / f"{run_id}.{storage_format.value}"
                    size_bytes, sha256, version = _download(store, single, local_path)
                    metadata, rows = self._stream_verified_file(
                        local_path,
                        storage_format=storage_format,
                    )
                    spool.append_rows(
                        rows, dataset_uri=manifest.dataset_uri, identity=metadata.identity
                    )
                    artifact_ref = _verified_artifact_ref(
                        location=single,
                        kind="governance_sidecar",
                        run_id=run_id,
                        size_bytes=size_bytes,
                        sha256=sha256,
                        version=version,
                    )
                    part_artifact_refs: tuple[ArtifactRef, ...] = ()
                    local_data_paths = (local_path,)
                    output_form = "single"
                else:
                    manifest_path = attempt / "_manifest.json"
                    size_bytes, sha256, version = _download(
                        store, shard_manifest_location, manifest_path
                    )
                    shard_manifest = GovernanceShardManifest.from_bytes(manifest_path.read_bytes())
                    if (
                        shard_manifest.dataset_id != manifest.dataset_id
                        or shard_manifest.run_id != run_id
                        or shard_manifest.storage_format is not storage_format
                    ):
                        raise GovernanceVerificationError(
                            "Governance shard manifest identity differs from requested dataset/run"
                        )
                    metadata, part_artifact_refs, local_data_paths = self._verify_parts(
                        store=store,
                        attempt=attempt,
                        source_manifest=manifest,
                        publication_root_uri=publication_root_uri,
                        shard_manifest=shard_manifest,
                        spool=spool,
                    )
                    artifact_ref = _verified_artifact_ref(
                        location=shard_manifest_location,
                        kind="governance_sidecar_manifest",
                        run_id=run_id,
                        size_bytes=size_bytes,
                        sha256=sha256,
                        version=version,
                    )
                    output_form = "sharded"
                identity = metadata.identity
                if identity.run_id != run_id:
                    raise GovernanceVerificationError(
                        "Governance file run_id differs from its exact key"
                    )
                stats = spool.validate_coverage(manifest=manifest, identity=identity)
                aggregate = GovernanceFileMetadata(
                    identity=identity,
                    storage_format=storage_format,
                    row_count=stats.row_count,
                    counts=stats.counts,
                    schema_descriptor=metadata.schema_descriptor,
                )
                if single_exists and aggregate != metadata:
                    raise GovernanceVerificationError(
                        "Governance aggregate differs from single-file metadata"
                    )
                retained_data_paths = retain_verified_data_files(
                    local_data_paths,
                    retain_local_root,
                )
        return GovernanceDatasetVerification(
            store_name=store_name,
            dataset_uri=manifest.dataset_uri,
            dataset_id=manifest.dataset_id,
            run_id=run_id,
            storage_format=storage_format,
            source_dataset_fingerprint=identity.source_dataset_fingerprint,
            governance_plan_fingerprint=identity.governance_plan_fingerprint,
            episode_count=episode_count,
            row_count=aggregate.row_count,
            counts=aggregate.counts,
            size_bytes=size_bytes,
            sha256=sha256,
            metadata=aggregate,
            artifact_ref=artifact_ref,
            output_form=output_form,
            part_artifact_refs=part_artifact_refs,
            local_data_paths=retained_data_paths,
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

    def _verify_parts(
        self,
        *,
        store: ArtifactStore,
        attempt: Path,
        source_manifest: DatasetManifest,
        publication_root_uri: str,
        shard_manifest: GovernanceShardManifest,
        spool: GovernanceRowSpool,
    ) -> tuple[GovernanceFileMetadata, tuple[ArtifactRef, ...], tuple[Path, ...]]:
        first_metadata: GovernanceFileMetadata | None = None
        part_artifact_refs: list[ArtifactRef] = []
        local_data_paths: list[Path] = []
        observed_rows = 0
        for index, part in enumerate(shard_manifest.parts):
            expected_key = governance_part_key(
                shard_manifest.run_id, index, shard_manifest.storage_format
            )
            if part.path != expected_key:
                raise GovernanceVerificationError(
                    "Governance shard manifest contains a non-canonical part path"
                )
            location = store.parse_location(
                join_dataset_uri(publication_root_uri, part.path),
                role=StorageRole.GOVERNANCE,
            )
            local_path = attempt / Path(part.path).name
            size_bytes, sha256, version = _download(store, location, local_path)
            if size_bytes != part.size_bytes or sha256 != part.sha256:
                raise GovernanceVerificationError(
                    f"Governance shard physical identity mismatch: {part.path}"
                )
            part_metadata, rows = self._stream_verified_file(
                local_path,
                storage_format=shard_manifest.storage_format,
            )
            part_artifact_refs.append(
                _verified_artifact_ref(
                    location=location,
                    kind="governance_sidecar_part",
                    run_id=shard_manifest.run_id,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    version=version,
                )
            )
            local_data_paths.append(local_path)
            if part_metadata.row_count != part.row_count:
                raise GovernanceVerificationError(
                    f"Governance shard row count mismatch: {part.path}"
                )
            if first_metadata is None:
                first_metadata = part_metadata
            elif part_metadata.identity != first_metadata.identity:
                raise GovernanceVerificationError(
                    "Governance shard parts contain different file identities"
                )
            spool.append_rows(
                rows, dataset_uri=source_manifest.dataset_uri, identity=part_metadata.identity
            )
            observed_rows += part_metadata.row_count
        if first_metadata is None or observed_rows != shard_manifest.row_count_total:
            raise GovernanceVerificationError(
                "Governance shard manifest has no parts or inconsistent total rows"
            )
        return first_metadata, tuple(part_artifact_refs), tuple(local_data_paths)

    @staticmethod
    def _stream_verified_file(
        path: Path,
        *,
        storage_format: GovernanceFormat,
    ) -> tuple[GovernanceFileMetadata, Iterable[GovernanceRow]]:
        metadata, rows = stream_governance_file(path, storage_format=storage_format)
        if metadata.storage_format is not storage_format:
            raise GovernanceSchemaError(
                "Governance file storage_format does not match requested format"
            )
        return metadata, iter_verified_governance_rows(metadata, rows)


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
        producer=ProducerIdentity(run_id=run_id, stage_name="governance_sidecar"),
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
        raise GovernanceVerificationError(
            f"Governance artifact referenced by the run does not exist: {location.uri}"
        ) from error
    except OSError as error:
        raise DataInvariantError("failed to materialize Governance artifact") from error
    if observed_after.version != observed_before.version:
        raise GovernanceVerificationError("Governance artifact changed while it was being verified")
    if size_bytes != observed_after.size_bytes:
        raise GovernanceVerificationError(
            "Governance artifact size changed while it was being verified"
        )
    return size_bytes, digest.hexdigest(), observed_after.version
