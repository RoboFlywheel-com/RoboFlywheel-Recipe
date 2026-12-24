from __future__ import annotations

from pathlib import Path

from recipe.common.core import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    GovernanceDatasetVerifier,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernancePublisher,
    GovernanceRow,
    GovernanceStageRecord,
)


def test_same_run_replaces_and_distinct_runs_coexist(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "dataset"
    dataset.mkdir()
    uri = dataset.as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", uri, "0", 0))
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    publisher = GovernancePublisher(stores, scratch_root=root / "scratch")

    first = _identity(manifest, "contract-a")
    publisher.publish(
        manifest=manifest,
        identity=first,
        rows=(_row(first, ref, "v1"),),
        expected_episode_refs=(ref,),
    )
    publisher.publish(
        manifest=manifest,
        identity=first,
        rows=(_row(first, ref, "v2"),),
        expected_episode_refs=(ref,),
    )
    second = _identity(manifest, "contract-b")
    publisher.publish(
        manifest=manifest,
        identity=second,
        rows=(_row(second, ref, "other"),),
        expected_episode_refs=(ref,),
    )

    verifier = GovernanceDatasetVerifier(stores, scratch_root=root / "verify")
    assert (
        verifier.verify(
            manifest=manifest, expected_episode_refs=(ref,), run_id="contract-a"
        ).row_count
        == 1
    )
    assert (
        verifier.verify(
            manifest=manifest, expected_episode_refs=(ref,), run_id="contract-b"
        ).row_count
        == 1
    )
    files = dataset / "meta/roboflywheel/governance"
    assert {path.name for path in files.iterdir()} == {
        "contract-a.parquet",
        "contract-b.parquet",
    }


def _identity(manifest: DatasetManifest, run_id: str) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        run_id,
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )


def _row(identity: GovernanceFileIdentity, ref: EpisodeRef, tag: str) -> GovernanceRow:
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        task_names=(tag,),
        records=(GovernanceStageRecord(0, "tag", GovernanceOutcome.PASSED),),
    )
