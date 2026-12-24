from __future__ import annotations

from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    GovernanceDatasetVerifier,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernancePublisher,
    GovernanceRow,
)
from recipe.govern.stages.readers import LeRobotReader

lerobot_dataset = pytest.importorskip(
    "lerobot.datasets.lerobot_dataset",
    reason="official LeRobot compatibility gate requires an externally provisioned package",
)
LeRobotDataset = lerobot_dataset.LeRobotDataset
LeRobotDatasetMetadata = lerobot_dataset.LeRobotDatasetMetadata

DATASET_NAMES = ("lerobot_pusht", "lerobot_sample_dataset")


def test_installed_official_lerobot_reads_both_datasets_after_governance_publication(
    tmp_path: Path,
) -> None:
    datasets_root = tmp_path / "datasets"
    copied_roots = tuple(datasets_root / name for name in DATASET_NAMES)
    for root in copied_roots:
        write_lerobot_dataset(root)
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                datasets_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    publisher = GovernancePublisher(
        stores,
        scratch_root=tmp_path / "scratch",
    )
    plans = LeRobotReader(copied_roots).build_task_plans()
    verifier = GovernanceDatasetVerifier(
        stores,
        scratch_root=tmp_path / "verify-scratch",
    )

    for plan in plans:
        identity = GovernanceFileIdentity(
            run_id="official-lerobot-compatibility",
            dataset_id=plan.manifest.dataset_id,
            source_dataset_fingerprint="a" * 64,
            governance_plan_fingerprint="b" * 64,
            dataset_uri=plan.manifest.dataset_uri,
            format_name=plan.manifest.format_name,
        )
        rows = tuple(
            GovernanceRow.create(
                identity,
                episode_uid=ref.episode_uid,
                source_ref=ref.source_ref,
                episode_state=GovernanceEpisodeState.ACTIVE,
            )
            for ref in plan.episode_refs
        )
        publisher.publish(
            manifest=plan.manifest,
            identity=identity,
            rows=rows,
            expected_episode_refs=plan.episode_refs,
        )
        verification = verifier.verify(
            manifest=plan.manifest,
            expected_episode_refs=plan.episode_refs,
            run_id=identity.run_id,
        )

        root = Path(plan.manifest.dataset_uri.removeprefix("file://"))
        repo_id = f"roboflywheel/{root.name}"
        metadata = LeRobotDatasetMetadata(repo_id=repo_id, root=root, revision="v2.1")
        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=root,
            revision="v2.1",
            download_videos=False,
        )

        assert len(metadata.episodes) == plan.manifest.expected_episode_count
        assert len(dataset) == sum(ref.frame_count or 0 for ref in plan.episode_refs)
        assert verification.row_count == plan.manifest.expected_episode_count
        assert (root / "meta/roboflywheel/governance" / f"{identity.run_id}.parquet").is_file()
