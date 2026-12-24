from __future__ import annotations

from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DatasetManifest
from recipe.common.storage import (
    ArtifactConflictError,
    ArtifactStore,
    OssArtifactStore,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.govern.governance import DatasetGovernancePublisher, dataset_governance_file_key


def _provider(tmp_path: Path, provider: str) -> tuple[DatasetManifest, ArtifactStore, StoreSet]:
    if provider == "posix":
        root = tmp_path / "store"
        store: ArtifactStore = PosixArtifactStore(
            root,
            scope=StorageScope.NODE_LOCAL,
            create=True,
        )
        dataset_uri = (root / "dataset").as_uri()
    else:
        store = OssArtifactStore(
            "oss://dataset-governance/root",
            transport=FakeOssTransport(),
            write_prefixes=("meta/roboflywheel/governance",),
            write_prefix_mode="dataset_relative",
        )
        dataset_uri = "oss://dataset-governance/root/dataset"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
    )
    return manifest, store, StoreSet({provider: store})


@pytest.mark.parametrize("provider", ["posix", "oss"])
def test_dataset_governance_publisher_is_canonical_and_idempotent(
    tmp_path: Path, provider: str
) -> None:
    manifest, store, stores = _provider(tmp_path, provider)
    publisher = DatasetGovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    results = {"task_diversity": {"passed": True}}

    first = publisher.publish(manifest=manifest, run_id="run-1", operator_results=results)
    second = publisher.publish(manifest=manifest, run_id="run-1", operator_results=results)

    assert first.identity == second.identity
    assert first.location == store.parse_location(
        f"{manifest.dataset_uri}/{dataset_governance_file_key('run-1')}",
        role=StorageRole.GOVERNANCE,
    )
    with store.open_reader(first.location) as stream:
        assert stream.read() == (
            b'{"dataset_id":"'
            + manifest.dataset_id.encode()
            + b'","operator_results":{"task_diversity":{"passed":true}},'
            b'"run_id":"run-1","schema_version":"1","source_dataset_uri":"'
            + manifest.dataset_uri.encode()
            + b'"}'
        )


@pytest.mark.parametrize("provider", ["posix", "oss"])
def test_dataset_governance_publisher_rejects_changed_same_run_content(
    tmp_path: Path, provider: str
) -> None:
    manifest, _, stores = _provider(tmp_path, provider)
    publisher = DatasetGovernancePublisher(stores, scratch_root=tmp_path / "scratch")

    publisher.publish(
        manifest=manifest,
        run_id="run-1",
        operator_results={"task_diversity": {"passed": True}},
    )

    with pytest.raises(ArtifactConflictError):
        publisher.publish(
            manifest=manifest,
            run_id="run-1",
            operator_results={"task_diversity": {"passed": False}},
        )
