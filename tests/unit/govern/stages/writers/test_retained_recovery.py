from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.storage import (
    CatalogStorageProfile,
    DatasetRoute,
    PosixArtifactStore,
    StorageProfile,
    StorageScope,
    StoreProfile,
    StoreSet,
)
from recipe.govern.governance import CatalogProjector, CatalogPublisher, GovernancePublisher
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceFinalizationSession, GovernanceSidecarWriter


def test_resume_preserves_spool_with_legacy_retained_publication(tmp_path: Path) -> None:
    dataset = tmp_path / "datasets/source"
    write_lerobot_dataset(dataset, episode_count=2)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    stores = StoreSet(
        {"local": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)},
        profile=StorageProfile(
            stores={
                "local": StoreProfile(
                    provider="posix",
                    root_uri=tmp_path.as_uri(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            },
            datasets=(DatasetRoute(source_root_uri=dataset.parent.as_uri()),),
            catalog=CatalogStorageProfile(local_root=tmp_path / "catalog", max_bytes=64 * 1024**2),
        ),
    )
    run_id = "retained-recovery"

    def open_session() -> GovernanceFinalizationSession:
        writer = GovernanceSidecarWriter(catalog={"enabled": True})
        writer.prepare((plan,), run_id=run_id, governance_plan_fingerprint="d" * 64)
        collection = writer.build_catalog_collection(root_uri=dataset.parent.as_uri())
        return GovernanceFinalizationSession(
            writer,
            publisher=GovernancePublisher(stores, scratch_root=tmp_path / "scratch"),
            catalog_collection=collection,
            catalog_projector=CatalogProjector(
                tmp_path / "projection",
                query_profile=writer.catalog_query_profile,
                collection=collection,
            ),
            catalog_publisher=CatalogPublisher(stores),
            project_from_spool=True,
            reuse_scratch=True,
        )

    first = open_session()
    try:
        for task in plan.tasks:
            first.append(first._writer.process(reader.read_episode_task(task)))
        first.complete_dataset(plan.manifest.dataset_id)
        while not first.poll_dataset_publication(plan.manifest.dataset_id):
            first._wait_for_progress()
        formal = dataset / "meta/roboflywheel/governance" / f"{run_id}.parquet"
        assert formal.exists()
        formal_digest = hashlib.sha256(formal.read_bytes()).hexdigest()
        legacy = first._scratch_directory / "published" / plan.manifest.dataset_id / formal.name
        legacy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(formal, legacy)
        scratch = first._scratch_directory
    finally:
        first.close()
    assert scratch.exists()

    resumed = open_session()
    try:
        assert resumed.settled_dataset_ids == {plan.manifest.dataset_id}
        assert resumed._retained_publications_root != legacy.parent.parent
        assert hashlib.sha256(legacy.read_bytes()).hexdigest() == formal_digest
        retained = resumed._retained_publications_root
        output = resumed.finish()
        assert output.total_episodes == 2
        assert output.catalog is not None and output.catalog.row_count == 2
        assert hashlib.sha256(formal.read_bytes()).hexdigest() == formal_digest
    finally:
        resumed.close()
    assert not retained.exists()
    assert not scratch.exists()
