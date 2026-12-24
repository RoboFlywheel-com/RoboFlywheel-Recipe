from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    CatalogCollection,
    CatalogDataset,
    CatalogProjector,
    CatalogQueryProfile,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFormat,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernancePublisher,
    GovernanceRow,
    GovernanceSchemaDescriptor,
    read_governance_file,
)

parquet = pytest.importorskip("pyarrow.parquet")


def _local_path(uri: str) -> Path:
    parsed = urlsplit(uri)
    assert parsed.scheme == "file"
    return Path(unquote(parsed.path))


def _schema() -> GovernanceSchemaDescriptor:
    return GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                0,
                "quality",
                GovernanceOutputSource.SCORE,
                "quality",
                "quality_score",
                GovernanceOutputType.FLOAT64,
            ),
            GovernanceOutputDescriptor(
                1,
                "review",
                GovernanceOutputSource.TAG,
                "reviewed",
                "reviewed",
                GovernanceOutputType.BOOL,
            ),
        )
    )


def _dataset_rows(
    root: Path,
    *,
    dataset_name: str,
    run_id: str,
    scores: tuple[float, ...],
) -> tuple[
    DatasetManifest, GovernanceFileIdentity, tuple[EpisodeRef, ...], tuple[GovernanceRow, ...]
]:
    dataset = root / dataset_name
    dataset.mkdir()
    dataset_uri = dataset.resolve().as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=len(scores),
    )
    identity = GovernanceFileIdentity(
        run_id=run_id,
        dataset_id=manifest.dataset_id,
        dataset_uri=dataset_uri,
        format_name=manifest.format_name,
        source_dataset_fingerprint="a" * 64,
        governance_plan_fingerprint="b" * 64,
        governance_schema_digest=_schema().digest,
    )
    refs = tuple(
        EpisodeRef.from_source(
            SourceRef(
                format_name=manifest.format_name,
                dataset_uri=dataset_uri,
                episode_key=str(index),
                source_order=index,
                data_path=f"data/chunk-{index:03d}.parquet",
            ),
            frame_count=100 + index,
            task_names=(f"{dataset_name} task",),
        )
        for index in range(len(scores))
    )
    rows = tuple(
        GovernanceRow.create(
            identity,
            episode_uid=ref.episode_uid,
            source_ref=ref.source_ref,
            episode_state=GovernanceEpisodeState.ACTIVE,
            schema_descriptor=_schema(),
            frame_count=ref.frame_count,
            task_names=ref.task_names,
            output_values={"quality_score": score, "reviewed": bool(index % 2)},
        )
        for index, (ref, score) in enumerate(zip(refs, scores, strict=True))
    )
    return manifest, identity, refs, rows


def test_catalog_rebuilt_from_published_governance_is_byte_equivalent(tmp_path: Path) -> None:
    run_id = "catalog-rebuild-run"
    root = tmp_path / "datasets"
    root.mkdir()
    inputs = (
        _dataset_rows(root, dataset_name="dataset-b", run_id=run_id, scores=(0.4,)),
        _dataset_rows(root, dataset_name="dataset-a", run_id=run_id, scores=(0.9, 0.7)),
    )
    publisher = GovernancePublisher(
        StoreSet({"datasets": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)}),
        scratch_root=tmp_path / "sidecar-scratch",
    )

    original_by_uri: dict[str, tuple[GovernanceRow, ...]] = {}
    rebuilt_by_uri: dict[str, tuple[GovernanceRow, ...]] = {}
    for manifest, identity, refs, rows in inputs:
        original_by_uri[manifest.dataset_uri] = rows
        published = publisher.publish(
            manifest=manifest,
            identity=identity,
            rows=reversed(rows),
            expected_episode_refs=refs,
            schema_descriptor=_schema(),
        )
        metadata, observed_rows = read_governance_file(
            _local_path(published.file.artifact_ref.location.uri),
            storage_format=GovernanceFormat.PARQUET,
        )
        assert metadata == published.file.metadata
        rebuilt_by_uri[manifest.dataset_uri] = observed_rows

    collection = CatalogCollection.create(
        root_uri=root.resolve().as_uri(),
        datasets=(
            CatalogDataset.from_manifest(
                manifest,
                collection_root_uri=root.resolve().as_uri(),
                source_dataset_fingerprint=identity.source_dataset_fingerprint,
                format_version="2.1",
            )
            for manifest, identity, _, _ in inputs
        ),
    )
    profile = CatalogQueryProfile(_schema(), ("quality_score", "reviewed"))
    original = CatalogProjector(
        tmp_path / "catalog-original",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    ).project_collection(original_by_uri, run_id=run_id)
    rebuilt = CatalogProjector(
        tmp_path / "catalog-rebuilt",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    ).project_collection(rebuilt_by_uri, run_id=run_id)

    assert original.query_profile_digest == rebuilt.query_profile_digest == profile.digest
    assert [item.sha256 for item in original.shards] == [item.sha256 for item in rebuilt.shards]
    assert [item.path.read_bytes() for item in original.shards] == [
        item.path.read_bytes() for item in rebuilt.shards
    ]
    rows = [row for shard in rebuilt.shards for row in parquet.read_table(shard.path).to_pylist()]
    assert [(row["dataset_ordinal"], row["source_order"]) for row in rows] == [
        (0, 0),
        (0, 1),
        (1, 0),
    ]
    assert all("dataset_uri" not in row for row in rows)
    assert all(row["data_path"].startswith("data/") for row in rows)
