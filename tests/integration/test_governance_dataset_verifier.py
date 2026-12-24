from __future__ import annotations

import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from tests.collection_fixtures import load_test_collection

from recipe.cli.verify import verify_dataset
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernancePublisher,
    GovernanceRow,
)
from recipe.govern.stages.readers import LeRobotReader

DATASET_NAMES = ("lerobot_pusht", "lerobot_sample_dataset")


@pytest.mark.lerobot_v21
def test_verify_dataset_round_trips_both_repository_lerobot_datasets(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    copied_roots = tuple(datasets_root / name for name in DATASET_NAMES)
    for root in copied_roots:
        source = load_test_collection() / root.name
        shutil.copytree(source, root, ignore=shutil.ignore_patterns("roboflywheel", ".cache"))
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                datasets_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "publish-scratch")
    plans = LeRobotReader(copied_roots).build_task_plans()

    assert {Path(unquote(urlsplit(plan.manifest.dataset_uri).path)).name for plan in plans} == set(
        DATASET_NAMES
    )
    for plan in plans:
        identity = GovernanceFileIdentity(
            run_id="dataset-verifier-golden",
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

        result = verify_dataset(
            Path(unquote(urlsplit(plan.manifest.dataset_uri).path)),
            run_id=identity.run_id,
        )

        assert result.dataset_id == plan.manifest.dataset_id
        assert result.run_id == identity.run_id
        assert result.episode_count == plan.manifest.expected_episode_count
        assert result.row_count == plan.manifest.expected_episode_count
