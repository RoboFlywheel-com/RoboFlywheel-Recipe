"""Retained-object qualification probe for Governance replacement semantics."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.storage import ArtifactStore, StorageRole, StoreSet
from recipe.govern.governance.paths import governance_file_key, join_dataset_uri
from recipe.govern.governance.publisher import GovernancePublisher
from recipe.govern.governance.schema import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFormat,
    GovernanceRow,
    GovernanceStageRecord,
)
from recipe.govern.governance.verifier import GovernanceDatasetVerifier


@dataclass(frozen=True, slots=True)
class GovernanceStorageProbeResult:
    dataset_uri: str
    first_run_id: str
    second_run_id: str
    same_run_overwrite_verified: bool
    distinct_runs_coexist: bool
    verified_row_count: int
    retained_object_uris: tuple[str, ...]

    @property
    def retained_object_count(self) -> int:
        return len(self.retained_object_uris)


def probe_governance_publication(
    store: ArtifactStore,
    *,
    scratch_root: str | Path,
    probe_id: str | None = None,
) -> GovernanceStorageProbeResult:
    selected = probe_id or uuid.uuid4().hex[:12]
    dataset_uri = store.resolve(
        f".curator-governance-probes/{selected}/dataset",
        role=StorageRole.RUN_METADATA,
    ).uri
    manifest, refs = _probe_manifest(dataset_uri)
    stores = StoreSet({"probe": store})
    publisher = GovernancePublisher(stores, scratch_root=scratch_root)
    verifier = GovernanceDatasetVerifier(stores, scratch_root=scratch_root)
    first_id = f"governance-probe-{selected}-a"
    second_id = f"governance-probe-{selected}-b"

    first = _identity(manifest, first_id)
    publisher.publish(
        manifest=manifest,
        identity=first,
        rows=_rows(first, refs, "first"),
        expected_episode_refs=refs,
    )
    publisher.publish(
        manifest=manifest,
        identity=first,
        rows=_rows(first, refs, "replacement"),
        expected_episode_refs=refs,
    )
    verified_first = verifier.verify(
        manifest=manifest,
        expected_episode_refs=refs,
        run_id=first_id,
    )
    if verified_first.row_count != 1:
        raise DataInvariantError("Governance same-run replacement could not be verified")

    second = _identity(manifest, second_id)
    publisher.publish(
        manifest=manifest,
        identity=second,
        rows=_rows(second, refs, "second"),
        expected_episode_refs=refs,
    )
    verified_second = verifier.verify(
        manifest=manifest,
        expected_episode_refs=refs,
        run_id=second_id,
    )
    retained = tuple(
        join_dataset_uri(dataset_uri, governance_file_key(run_id, GovernanceFormat.PARQUET))
        for run_id in (first_id, second_id)
    )
    for uri in retained:
        store.stat(store.parse_location(uri, role=StorageRole.GOVERNANCE))
    return GovernanceStorageProbeResult(
        dataset_uri=dataset_uri,
        first_run_id=first_id,
        second_run_id=second_id,
        same_run_overwrite_verified=True,
        distinct_runs_coexist=True,
        verified_row_count=verified_second.row_count,
        retained_object_uris=retained,
    )


def _probe_manifest(dataset_uri: str) -> tuple[DatasetManifest, tuple[EpisodeRef, ...]]:
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=join_dataset_uri(dataset_uri, "meta/episodes.jsonl"),
        expected_episode_count=1,
    )
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_key="0",
        source_order=0,
        data_path="data/chunk-000/episode_000000.parquet",
    )
    return manifest, (EpisodeRef.from_source(source, frame_count=1),)


def _identity(manifest: DatasetManifest, run_id: str) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        run_id=run_id,
        dataset_id=manifest.dataset_id,
        dataset_uri=manifest.dataset_uri,
        format_name=manifest.format_name,
        source_dataset_fingerprint=hashlib.sha256(
            f"governance-storage-probe-source-v2:{manifest.dataset_uri}".encode()
        ).hexdigest(),
        governance_plan_fingerprint=hashlib.sha256(b"governance-storage-probe-plan-v2").hexdigest(),
    )


def _rows(
    identity: GovernanceFileIdentity,
    refs: tuple[EpisodeRef, ...],
    tag: str,
) -> tuple[GovernanceRow, ...]:
    return tuple(
        GovernanceRow.create(
            identity,
            episode_uid=ref.episode_uid,
            source_ref=ref.source_ref,
            episode_state=GovernanceEpisodeState.ACTIVE,
            task_names=(tag,),
            records=(GovernanceStageRecord(0, "probe", GovernanceOutcome.PASSED),),
        )
        for ref in refs
    )
