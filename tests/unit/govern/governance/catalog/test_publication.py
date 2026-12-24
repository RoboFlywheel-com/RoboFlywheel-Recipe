from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import EpisodeRef, SourceRef
from recipe.common.storage import (
    CatalogStorageProfile,
    DatasetRoute,
    OssArtifactStore,
    PosixArtifactStore,
    PublicationMode,
    PublicationStorageProfile,
    StoragePreconditionFailedError,
    StorageProfile,
    StorageScope,
    StoreProfile,
    StoreSet,
)
from recipe.govern.governance import (
    CatalogCollection,
    CatalogDataset,
    CatalogProjector,
    CatalogPublicationError,
    CatalogPublicationResult,
    CatalogPublisher,
    CatalogQueryProfile,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceRow,
    GovernanceSchemaDescriptor,
)

pytest.importorskip("pyarrow.parquet")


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
        )
    )


def _profile() -> CatalogQueryProfile:
    return CatalogQueryProfile(_schema(), ("quality_score",))


def _row(*, run_id: str, score: float) -> GovernanceRow:
    dataset_uri = "file:///dataset-a"
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_key="episode-0",
        source_order=0,
        data_path="data/chunk-000.parquet",
    )
    identity = GovernanceFileIdentity(
        run_id=run_id,
        dataset_id="dataset-a",
        dataset_uri=dataset_uri,
        format_name="lerobot_v21",
        source_dataset_fingerprint="a" * 64,
        governance_plan_fingerprint="b" * 64,
        governance_schema_digest=_schema().digest,
    )
    return GovernanceRow.create(
        identity,
        episode_uid=EpisodeRef.from_source(source_ref).episode_uid,
        source_ref=source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        schema_descriptor=_schema(),
        output_values={"quality_score": score},
    )


def _collection(*, count: int = 1) -> CatalogCollection:
    return CatalogCollection.create(
        root_uri="file:///dataset-a",
        datasets=(
            CatalogDataset(
                dataset_id="dataset-a",
                dataset_name="dataset-a",
                dataset_uri="file:///dataset-a",
                dataset_relative_path="",
                format_name="lerobot_v21",
                format_version="v2.1",
                source_dataset_fingerprint="a" * 64,
                expected_episode_count=count,
            ),
        ),
    )


def _projection(tmp_path: Path, *, run_id: str, score: float, name: str):
    collection = _collection()
    return CatalogProjector(
        tmp_path / name,
        query_profile=_profile(),
        collection=collection,
        shard_row_limit=1,
        row_group_size=1,
    ).project_collection(
        {"file:///dataset-a": (_row(run_id=run_id, score=score),)},
        run_id=run_id,
    )


def _publisher(
    tmp_path: Path,
    *,
    transport: FakeOssTransport | None = None,
) -> tuple[CatalogPublisher, FakeOssTransport]:
    transport = transport or FakeOssTransport()
    store = OssArtifactStore(
        "oss://catalog-bucket/root",
        transport=transport,
        write_prefixes=("roboflywheel/catalogs",),
        write_prefix_mode="dataset_relative",
    )
    profile = StorageProfile(
        stores={
            "catalog": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://catalog-bucket/root",
                credential_profile="unused",
            )
        },
        datasets=(
            DatasetRoute(
                source_root_uri="file:///dataset-a",
                publish_root_uri="oss://catalog-bucket/root/dataset-a",
            ),
        ),
        catalog=CatalogStorageProfile(tmp_path / "catalog-local", 1024**3),
    )
    return CatalogPublisher(StoreSet({"catalog": store}, profile=profile)), transport


def test_publication_creates_immutable_generations_and_updates_latest(tmp_path: Path) -> None:
    publisher, transport = _publisher(tmp_path)

    first_projection = _projection(tmp_path, run_id="run-a", score=0.1, name="projection-a1")
    first_projection_path = first_projection.shards[0].path
    first = publisher.publish(first_projection, collection=_collection())
    second = publisher.publish(
        _projection(tmp_path, run_id="run-a", score=0.9, name="projection-a2"),
        collection=_collection(),
    )
    other = publisher.publish(
        _projection(tmp_path, run_id="run-b", score=0.5, name="projection-b"),
        collection=_collection(),
    )

    assert first.generation_id != second.generation_id
    assert not first_projection_path.exists()
    assert first.shards[0].artifact_ref.location != second.shards[0].artifact_ref.location
    assert second.catalog_uri == "oss://catalog-bucket/root/dataset-a/roboflywheel/catalogs/run-a"
    assert other.catalog_uri.endswith("/roboflywheel/catalogs/run-b")
    assert second.query_profile_digest == _profile().digest
    assert Path(second.local_catalog_uri.removeprefix("file://")).is_dir()
    assert CatalogPublicationResult.from_dict(second.to_dict()) == second
    assert any(key.endswith("/latest.json") for _, key in transport.objects)
    assert transport.delete_attempts == 0


def test_staged_shard_is_copied_into_final_generation_after_barrier(tmp_path: Path) -> None:
    publisher, transport = _publisher(tmp_path)
    collection = _collection()
    projection = _projection(tmp_path, run_id="run-staged", score=0.4, name="projection")

    staged = publisher.stage_shard(
        projection.shards[0], collection=collection, run_id=projection.run_id
    )
    assert "/staging/" in staged.location.uri
    assert staged.identity is not None
    assert not any(key.endswith("/latest.json") for _, key in transport.objects)
    assert not any("/generations/" in key for _, key in transport.objects)

    published = publisher.publish(projection, collection=collection, staged_shards={0: staged})

    assert published.shards[0].artifact_ref.identity == staged.identity
    assert transport.copied_objects
    assert any(key.endswith("/latest.json") for _, key in transport.objects)
    assert any("/staging/" in key for _, key in transport.objects)
    assert transport.delete_attempts == 0


def test_staged_shard_with_different_content_cannot_publish(tmp_path: Path) -> None:
    publisher, transport = _publisher(tmp_path)
    collection = _collection()
    original = _projection(tmp_path, run_id="run-staged", score=0.4, name="original")
    changed = _projection(tmp_path, run_id="run-staged", score=0.9, name="changed")
    staged = publisher.stage_shard(original.shards[0], collection=collection, run_id="run-staged")

    with pytest.raises(CatalogPublicationError, match="staged Catalog shard identity differs"):
        publisher.publish(changed, collection=collection, staged_shards={0: staged})

    assert not any(key.endswith("/latest.json") for _, key in transport.objects)


def test_unified_publishes_catalog_without_oss_writes(tmp_path: Path) -> None:
    publication_root = (tmp_path / "publication").resolve()
    collection = _collection()
    projection = CatalogProjector(
        tmp_path / "local-projection",
        query_profile=_profile(),
        collection=collection,
        shard_row_limit=1,
        row_group_size=1,
    ).project_collection(
        {"file:///dataset-a": (_row(run_id="local-run", score=0.8),)},
        run_id="local-run",
    )
    transport = FakeOssTransport()
    oss_store = OssArtifactStore(
        "oss://catalog-bucket/root",
        transport=transport,
        write_prefixes=("roboflywheel/catalogs",),
        write_prefix_mode="dataset_relative",
    )
    local_store = PosixArtifactStore(
        publication_root,
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    profile = StorageProfile(
        stores={
            "catalog": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://catalog-bucket/root",
                credential_profile="unused",
            ),
            "run_publication": StoreProfile(
                provider="posix",
                root_uri=publication_root.as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
                options={"create": True},
            ),
        },
        datasets=(DatasetRoute(source_root_uri="file:///dataset-a"),),
        catalog=CatalogStorageProfile(tmp_path / "catalog-local", 1024**3),
        publication=PublicationStorageProfile(
            mode=PublicationMode.UNIFIED,
            store="run_publication",
        ),
    )
    publisher = CatalogPublisher(
        StoreSet({"catalog": oss_store, "run_publication": local_store}, profile=profile)
    )

    result = publisher.publish(projection, collection=collection)

    run_root = publication_root / "collections/dataset-a/roboflywheel/catalogs/local-run"
    assert (run_root / "latest.json").is_file()
    assert result.store_name == "run_publication"
    assert result.catalog_uri == run_root.as_uri()
    assert transport.objects == {}


def test_publication_requires_catalog_profile() -> None:
    store = OssArtifactStore(
        "oss://catalog-bucket/root",
        transport=FakeOssTransport(),
        write_prefixes=("roboflywheel/catalogs",),
    )
    with pytest.raises(CatalogPublicationError, match="storage.catalog"):
        CatalogPublisher(StoreSet({"catalog": store}))


def test_publication_requires_dataset_oss_mapping(tmp_path: Path) -> None:
    store = OssArtifactStore(
        "oss://catalog-bucket/root",
        transport=FakeOssTransport(),
        write_prefixes=("roboflywheel/catalogs",),
    )
    profile = StorageProfile(
        stores={
            "catalog": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://catalog-bucket/root",
                credential_profile="unused",
            )
        },
        catalog=CatalogStorageProfile(tmp_path / "local", 1024**3),
    )
    publisher = CatalogPublisher(StoreSet({"catalog": store}, profile=profile))

    with pytest.raises(CatalogPublicationError, match="not contained by a configured storage root"):
        publisher.publish(
            _projection(tmp_path, run_id="run-a", score=0.1, name="projection"),
            collection=_collection(),
        )


def test_zero_row_publication_persists_manifest(tmp_path: Path) -> None:
    publisher, transport = _publisher(tmp_path)
    collection = _collection(count=0)
    projection = CatalogProjector(
        tmp_path / "empty", query_profile=_profile(), collection=collection
    ).project_collection({"file:///dataset-a": ()}, run_id="empty-run")

    result = publisher.publish(projection, collection=collection)

    assert result.row_count == 0
    assert result.shards == ()
    assert result.manifest_ref.location.uri.endswith("/catalog_manifest.json")
    assert Path(result.local_catalog_uri.removeprefix("file://")).is_dir()
    assert transport.delete_attempts == 0


def test_multi_root_catalog_publishes_one_versioned_generation(tmp_path: Path) -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/input")
    fake = FakeOssTransport()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
                "publication": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://result-bucket/output",
                },
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "catalog": {"local_root": str(tmp_path / "catalog"), "max_bytes": 1024**3},
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    publication_store = OssArtifactStore(
        "oss://result-bucket/output",
        transport=fake,
        write_prefixes=("collections", "datasets"),
        write_prefix_mode="store_relative",
    )
    stores = StoreSet(
        {
            "first": OssArtifactStore(roots[0], transport=fake),
            "second": OssArtifactStore(roots[1], transport=fake),
            "publication": publication_store,
        },
        profile=profile,
    )
    collection = CatalogCollection.create(
        root_uri=None,
        input_roots=roots,
        datasets=(
            CatalogDataset(
                dataset_id=f"dataset-{index}",
                dataset_name="same",
                dataset_uri=f"{root}/same",
                dataset_relative_path="same",
                format_name="lerobot_v21",
                format_version="v2.1",
                source_dataset_fingerprint="a" * 64,
                expected_episode_count=0,
                input_root_uri=root,
            )
            for index, root in enumerate(roots)
        ),
    )
    projection = CatalogProjector(
        tmp_path / "projection", query_profile=_profile(), collection=collection
    ).project_collection({f"{root}/same": () for root in roots}, run_id="multi-root")

    result = CatalogPublisher(stores).publish(projection, collection=collection)

    manifest = json.loads(
        (
            Path(result.local_catalog_uri.removeprefix("file://"))
            / "generations"
            / result.generation_id
            / "catalog_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert result.row_count == 0
    assert result.input_roots == roots
    assert result.collection_root_uri is None
    assert CatalogPublicationResult.from_dict(result.to_dict()) == result
    assert manifest["schema_version"] == "2"
    assert manifest["input_roots"] == list(roots)
    assert "collection_root_uri" not in manifest
    assert [item["input_root_uri"] for item in manifest["datasets"]] == list(roots)
    assert "/collections/collection-" in result.catalog_uri


def test_catalog_uploads_each_data_object_once_without_readback(
    tmp_path: Path,
) -> None:
    transport = FakeOssTransport()
    publisher, _ = _publisher(tmp_path, transport=transport)
    first = publisher.publish(
        _projection(tmp_path, run_id="run-a", score=0.1, name="baseline"),
        collection=_collection(),
    )
    first_uploads = tuple(transport.uploaded_files)
    first_latest_puts = tuple(transport.put_objects)

    repeated = publisher.publish(
        _projection(tmp_path, run_id="run-a", score=0.1, name="repeated"),
        collection=_collection(),
    )

    assert repeated.generation_id == first.generation_id
    assert len(first_uploads) == 2
    assert len(set(first_uploads)) == 2
    assert tuple(transport.uploaded_files) == first_uploads
    assert tuple(transport.put_objects) == first_latest_puts
    assert not any(
        key.endswith((".parquet", "catalog_manifest.json"))
        for _, key, _ in transport.opened_objects
    )


def test_catalog_cas_failure_keeps_old_local_and_remote_latest_then_recovers(
    tmp_path: Path,
) -> None:
    class ConflictingTransport(FakeOssTransport):
        reject_replacements = False

        def put_bytes(self, **kwargs: object) -> str:  # type: ignore[no-untyped-def]
            if self.reject_replacements and ".cas/" in str(kwargs.get("key")):
                raise StoragePreconditionFailedError("injected latest CAS conflict")
            return super().put_bytes(**kwargs)  # type: ignore[arg-type]

    transport = ConflictingTransport()
    publisher, _ = _publisher(tmp_path, transport=transport)
    first = publisher.publish(
        _projection(tmp_path, run_id="run-a", score=0.1, name="baseline"),
        collection=_collection(),
    )
    latest_key = first.latest_uri.removeprefix("oss://catalog-bucket/")
    remote_latest_before = transport.objects[("catalog-bucket", latest_key)].payload
    local_latest = Path(first.local_catalog_uri.removeprefix("file://")) / "latest.json"
    local_latest_before = local_latest.read_bytes()
    candidate = _projection(tmp_path, run_id="run-a", score=0.9, name="candidate")
    transport.reject_replacements = True

    with pytest.raises(CatalogPublicationError, match="CAS failed repeatedly"):
        publisher.publish(candidate, collection=_collection())

    assert transport.objects[("catalog-bucket", latest_key)].payload == remote_latest_before
    assert local_latest.read_bytes() == local_latest_before
    assert not any(
        ".cas/" in key for bucket, key in transport.objects if bucket == "catalog-bucket"
    )

    transport.reject_replacements = False
    recovered = publisher.publish(candidate, collection=_collection())
    assert recovered.generation_id != first.generation_id
    assert recovered.generation_id.encode() in local_latest.read_bytes()
    assert any(
        recovered.generation_id.encode() in value.payload
        for (bucket, key), value in transport.objects.items()
        if bucket == "catalog-bucket" and ".cas/" in key
    )
