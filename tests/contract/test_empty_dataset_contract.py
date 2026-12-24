from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from recipe.govern.spec import GovernSpec


def _write_empty_lerobot_dataset(root: Path) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "chunks_size": 1000,
        "codebase_version": "v2.1",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {},
        "fps": 30,
        "splits": {},
        "total_chunks": 0,
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 0,
        "total_videos": 0,
        "video_path": None,
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text("", encoding="utf-8")
    (meta / "tasks.jsonl").write_text("", encoding="utf-8")


def _reader_document(dataset: Path) -> dict[str, object]:
    return {
        "type": "lerobot",
        "paths": [str(dataset)],
        "semantic_map": {},
        "validators": [],
        "max_episodes_per_task": 100,
        "max_frames_per_task": None,
    }


def _local_path(uri: str) -> Path:
    parsed = urlsplit(uri)
    assert parsed.scheme == "file"
    return Path(unquote(parsed.path))


@pytest.mark.ray
def test_runtime_finalizes_empty_governance_without_starting_ray(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("ray")
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage import (
        CatalogStorageProfile,
        DatasetRoute,
        OssArtifactStore,
        PosixArtifactStore,
        StorageProfile,
        StorageScope,
        StoreProfile,
        StoreSet,
    )
    from recipe.executor.cluster import ClusterClient, ClusterState
    from recipe.executor.ray_data import RayDataExecutor
    from recipe.govern.governance import GovernanceFormat, read_governance_file
    from recipe.govern.pipeline.runtime import Runtime
    from recipe.govern.stages.writers import GovernanceCollectionWriteResult

    source = tmp_path / "source"
    _write_empty_lerobot_dataset(source)
    recipe = GovernSpec.from_dict(
        {
            "name": "empty-governance",
            "reader": _reader_document(source),
            "pipeline": [],
            "writer": {
                "type": "governance_sidecar",
                "format": "parquet",
                "catalog": {"enabled": True},
            },
        }
    )
    cluster = ClusterClient(num_cpus=1)
    executor = RayDataExecutor()

    def fail_if_executed(*args: object, **kwargs: object) -> object:
        raise AssertionError("zero-Task Runtime must not invoke the Ray executor")

    monkeypatch.setattr(executor, "execute", fail_if_executed)
    publish_root = "oss://empty-contract-bucket/dataset"
    transport = FakeOssTransport()
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                tmp_path,
                scope=StorageScope.CLUSTER_SHARED,
            ),
            "published": OssArtifactStore(
                publish_root,
                transport=transport,
                write_prefixes=(
                    "meta/roboflywheel/governance",
                    "roboflywheel/catalogs",
                ),
            ),
        },
        profile=StorageProfile(
            stores={
                "datasets": StoreProfile(
                    provider="posix",
                    root_uri=tmp_path.resolve().as_uri(),
                    scope=StorageScope.CLUSTER_SHARED,
                ),
                "published": StoreProfile(
                    provider="aliyun_oss",
                    root_uri=publish_root,
                    credential_profile="unused",
                ),
            },
            datasets=(
                DatasetRoute(
                    source_root_uri=source.resolve().as_uri(),
                    publish_root_uri=publish_root,
                ),
            ),
            catalog=CatalogStorageProfile(
                local_root=tmp_path / "catalog-local",
                max_bytes=1024**3,
            ),
        ),
    )

    result = Runtime(
        cluster_client=cluster,
        executor=executor,
        environment={"EC_RUN_DIR": str(tmp_path / "runs")},
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
    ).run(recipe, run_id="empty-run")

    assert cluster.state is ClusterState.NEW
    assert result.execution.outputs == ()
    assert isinstance(result.output, GovernanceCollectionWriteResult)
    assert len(result.output.datasets) == 1
    dataset = result.output.datasets[0]
    assert dataset.row_count == 0
    assert dataset.counts.total == 0
    assert dataset.published is True
    assert result.output.catalog is not None
    assert result.output.catalog.run_id == "empty-run"
    assert result.output.catalog.row_count == 0
    assert result.output.catalog.shards == ()
    assert result.output.catalog.catalog_uri == (f"{publish_root}/roboflywheel/catalogs/empty-run")
    assert Path(_local_path(result.output.catalog.local_catalog_uri)).is_dir()

    sidecar_payload = transport.objects[
        ("empty-contract-bucket", "dataset/meta/roboflywheel/governance/empty-run.parquet")
    ].payload
    sidecar = tmp_path / "published-sidecar.parquet"
    sidecar.write_bytes(sidecar_payload)
    metadata, rows = read_governance_file(sidecar, storage_format=GovernanceFormat.PARQUET)
    assert transport.delete_attempts == 0
    assert metadata.row_count == 0
    assert metadata.counts.total == 0
    assert rows == ()
