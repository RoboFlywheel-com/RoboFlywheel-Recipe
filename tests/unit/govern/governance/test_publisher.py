from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.storage import (
    DatasetRoute,
    OssArtifactStore,
    OutputKind,
    OutputRouter,
    PosixArtifactStore,
    PublicationMode,
    PublicationStorageProfile,
    StorageProfile,
    StorageScope,
    StoreProfile,
    StoreSet,
)
from recipe.govern.governance import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFormat,
    GovernancePublicationConflict,
    GovernancePublisher,
    GovernanceRow,
    GovernanceStageRecord,
)
from recipe.govern.governance.frame_detection_publication import (
    FrameDetectionPublisher,
    FrameDetectionSpool,
)
from recipe.govern.governance.frame_detections import (
    load_frame_index,
    read_frame_hit,
    verify_governance_binding,
)
from recipe.govern.stages.writers.governance import GovernanceTaskResult


def test_publisher_and_recovery_consume_precompiled_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path.resolve()
    dataset = root / "precompiled-dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    router = OutputRouter(stores)
    target = router.resolve_dataset(OutputKind.GOVERNANCE, manifest.dataset_uri)

    def reject_reroute(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("precompiled Governance target must be reused")

    monkeypatch.setattr(router, "resolve_dataset", reject_reroute)
    publisher = GovernancePublisher(stores, scratch_root=root / "scratch", router=router)
    identity = _identity(manifest, "precompiled-run")

    publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
        target=target,
    )
    recovered = publisher.recover_existing(
        manifest=manifest,
        identity=identity,
        expected_episode_refs=(ref,),
        target=target,
    )

    assert recovered is not None
    assert recovered.store_name == target.store_name


def test_different_runs_coexist_and_alternate_format_conflicts(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    publisher = GovernancePublisher(
        StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)}),
        scratch_root=root / "scratch",
    )
    for run_id in ("run-a", "run-b"):
        identity = _identity(manifest, run_id)
        publisher.publish(
            manifest=manifest,
            identity=identity,
            rows=(_row(identity, ref),),
            expected_episode_refs=(ref,),
        )
    assert (dataset / "meta/roboflywheel/governance/run-a.parquet").is_file()
    assert (dataset / "meta/roboflywheel/governance/run-b.parquet").is_file()
    identity = _identity(manifest, "run-a")
    with pytest.raises(GovernancePublicationConflict, match="alternate"):
        publisher.publish(
            manifest=manifest,
            identity=identity,
            rows=(_row(identity, ref),),
            expected_episode_refs=(ref,),
            storage_format=GovernanceFormat.JSONL,
        )


def _manifest_ref(root: Path) -> tuple[DatasetManifest, EpisodeRef]:
    uri = root.resolve().as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    return manifest, EpisodeRef.from_source(SourceRef("lerobot_v21", uri, "0", 0))


def _identity(manifest: DatasetManifest, run_id: str) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        run_id, manifest.dataset_id, manifest.dataset_uri, manifest.format_name, "a" * 64, "b" * 64
    )


def _row(identity: GovernanceFileIdentity, ref: EpisodeRef) -> GovernanceRow:
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        records=(GovernanceStageRecord(0, "tag", GovernanceOutcome.PASSED),),
    )


def _oss_publication(
    tmp_path: Path,
) -> tuple[GovernancePublisher, FakeOssTransport, DatasetManifest, EpisodeRef]:
    dataset_uri = "oss://bucket/root/dataset"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset_uri, "0", 0))
    transport = FakeOssTransport()
    store = OssArtifactStore(
        "oss://bucket/root",
        transport=transport,
        write_prefixes=("meta/roboflywheel/governance",),
        write_prefix_mode="dataset_relative",
    )
    return (
        GovernancePublisher(StoreSet({"root": store}), scratch_root=tmp_path / "scratch"),
        transport,
        manifest,
        ref,
    )


@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
def test_skipped_episode_oss_publish_recover_and_stream_counts(tmp_path, storage_format):
    publisher, _, manifest, ref = _oss_publication(tmp_path)
    identity = _identity(manifest, "conditional-oss")
    row = replace(
        _row(identity, ref),
        episode_state=GovernanceEpisodeState.SKIPPED,
        records=(GovernanceStageRecord(0, "tag", GovernanceOutcome.SKIPPED, "condition"),),
    )
    publication = publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(row,),
        expected_episode_refs=(ref,),
        storage_format=storage_format,
    )
    assert publication.file.metadata.counts.skipped == 1
    recovered = publisher.recover_existing(
        manifest=manifest,
        identity=identity,
        expected_episode_refs=(ref,),
        storage_format=storage_format,
    )
    assert recovered is not None
    assert recovered.file.metadata.counts.skipped == 1
    assert tuple(publisher.stream_published_rows(recovered, storage_format=storage_format)) == (
        row,
    )


def test_frame_detections_publish_index_last_and_query_one_oss_block(tmp_path: Path) -> None:
    dataset_uri = "oss://bucket/root/dataset"
    manifest = DatasetManifest(
        "lerobot_v21", dataset_uri, f"{dataset_uri}/meta/episodes.jsonl", expected_episode_count=1
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset_uri, "0", 0))
    transport = FakeOssTransport()
    store = OssArtifactStore(
        "oss://bucket/root",
        transport=transport,
        write_prefixes=(
            "meta/roboflywheel/governance",
            "meta/roboflywheel/frame-detections",
        ),
        write_prefix_mode="dataset_relative",
    )
    stores = StoreSet({"root": store})
    router = OutputRouter(stores)
    target = router.resolve_dataset(OutputKind.GOVERNANCE, dataset_uri)
    identity = _identity(manifest, "qc-oss")
    row = _row(identity, ref)
    scratch = tmp_path / "scratch"
    governance = GovernancePublisher(stores, scratch_root=scratch, router=router).publish(
        manifest=manifest,
        identity=identity,
        rows=(row,),
        expected_episode_refs=(ref,),
        target=target,
    )
    with FrameDetectionSpool(tmp_path / "facts.sqlite3") as spool:
        spool.append(
            GovernanceTaskResult(
                dataset_uri,
                "task",
                (row,),
                frame_detections=(
                    (
                        ref.episode_uid,
                        {
                            "pipeline.0.action_trajectory_quality": {
                                "success": True,
                                "frame_count": 2,
                                "sudden_change_frames": "Ag==",
                                "extreme_value_frames": "AA==",
                                "static_frames": "AA==",
                            }
                        },
                    ),
                ),
            )
        )
        index_ref = FrameDetectionPublisher(scratch).publish(
            spool_path=spool.path,
            dataset_uri=dataset_uri,
            expected_count=1,
            identity=identity,
            governance=governance,
            target=target,
        )
    assert index_ref.location.uri.endswith("/qc-oss/_index.json")
    assert transport.uploaded_files[-2][1].endswith("/qc-oss/part-00000.bin.zlib")
    assert transport.uploaded_files[-1][1].endswith("/qc-oss/_index.json")
    transport.opened_objects.clear()
    index = load_frame_index(store, dataset_uri, "qc-oss")
    assert read_frame_hit(
        index, ref.episode_uid, None, 1, "action.sudden_change", store, dataset_uri
    )
    assert len(transport.opened_objects) == 2
    assert all("governance" not in key for _, key, _ in transport.opened_objects)
    verify_governance_binding(index, store, dataset_uri)


def test_catalog_stream_reuses_newly_published_local_governance(tmp_path: Path) -> None:
    publisher, transport, manifest, ref = _oss_publication(tmp_path)
    identity = _identity(manifest, "local-catalog-run")
    publication = publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
        retain_local_root=tmp_path / "retained",
    )
    readbacks_after_publish = len(transport.opened_ranges)
    assert readbacks_after_publish == 0

    rows = tuple(
        publisher.stream_published_rows(
            publication,
            storage_format=GovernanceFormat.PARQUET,
        )
    )

    assert rows == (_row(identity, ref),)
    assert publication.file.local_data_paths[0].is_file()
    assert len(transport.opened_ranges) == readbacks_after_publish


def test_catalog_stream_reuses_single_recovery_download(tmp_path: Path) -> None:
    publisher, transport, manifest, ref = _oss_publication(tmp_path)
    identity = _identity(manifest, "recovered-catalog-run")
    publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )
    transport.opened_ranges.clear()

    recovered = publisher.recover_existing(
        manifest=manifest,
        identity=identity,
        expected_episode_refs=(ref,),
        retain_local_root=tmp_path / "recovered",
    )
    assert recovered is not None
    assert len(transport.opened_ranges) == 1

    rows = tuple(
        publisher.stream_published_rows(
            recovered,
            storage_format=GovernanceFormat.PARQUET,
        )
    )

    assert rows == (_row(identity, ref),)
    assert len(transport.opened_ranges) == 1


def test_unified_publishes_governance_without_oss_writes(tmp_path: Path) -> None:
    publication_root = (tmp_path / "publication").resolve()
    transport = FakeOssTransport()
    source_store = OssArtifactStore(
        "oss://source-bucket/input",
        transport=transport,
        write_prefixes=("meta/roboflywheel/governance",),
        write_prefix_mode="dataset_relative",
    )
    local_store = PosixArtifactStore(
        publication_root,
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    profile = StorageProfile(
        stores={
            "source": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://source-bucket/input",
                credential_profile="unused",
            ),
            "run_publication": StoreProfile(
                provider="posix",
                root_uri=publication_root.as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
                options={"create": True},
            ),
        },
        datasets=(
            DatasetRoute(
                source_root_uri="oss://source-bucket/input",
                publish_root_uri="oss://source-bucket/input",
            ),
        ),
        publication=PublicationStorageProfile(
            mode=PublicationMode.UNIFIED,
            store="run_publication",
        ),
    )
    stores = StoreSet(
        {"source": source_store, "run_publication": local_store},
        profile=profile,
    )
    dataset_uri = "oss://source-bucket/input/group/dataset-a"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset_uri, "0", 0))
    identity = _identity(manifest, "local-publication-run")

    result = GovernancePublisher(stores, scratch_root=tmp_path / "scratch").publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )

    expected = (
        publication_root
        / "datasets"
        / quote("oss://source-bucket/input", safe="")
        / "group/dataset-a/meta/roboflywheel/governance/local-publication-run.parquet"
    )
    assert expected.is_file()
    assert result.store_name == "run_publication"
    assert result.file.artifact_ref.location.uri == expected.as_uri()
    assert transport.objects == {}


def test_publisher_rejects_switching_between_single_and_sharded_forms(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "shape-dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    identity = _identity(manifest, "shape-run")
    GovernancePublisher(stores, scratch_root=root / "scratch").publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )

    with pytest.raises(GovernancePublicationConflict, match="output form"):
        GovernancePublisher(
            stores,
            scratch_root=root / "scratch",
            single_file_size_limit=1,
        ).publish(
            manifest=manifest,
            identity=identity,
            rows=(_row(identity, ref),),
            expected_episode_refs=(ref,),
        )


def test_recover_existing_skips_rewrite_for_matching_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.governance import GovernanceWriter

    root = tmp_path.resolve()
    dataset = root / "recover-dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    publisher = GovernancePublisher(stores, scratch_root=root / "scratch")
    identity = _identity(manifest, "recover-run")
    first = publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )

    def reject_rewrite(*args: object, **kwargs: object) -> object:
        raise AssertionError("verified recovery must not invoke GovernanceWriter.write_file")

    monkeypatch.setattr(GovernanceWriter, "write_file", reject_rewrite)
    recovered = publisher.recover_existing(
        manifest=manifest,
        identity=identity,
        expected_episode_refs=(ref,),
    )

    assert recovered is not None
    assert recovered.file.artifact_ref.identity == first.file.artifact_ref.identity


def test_recover_existing_overwrites_identity_mismatch(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = tmp_path.resolve()
    dataset = root / "overwrite-dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    publisher = GovernancePublisher(stores, scratch_root=root / "scratch")
    identity = _identity(manifest, "overwrite-run")
    publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )
    requested = GovernanceFileIdentity(
        identity.run_id,
        identity.dataset_id,
        identity.dataset_uri,
        identity.format_name,
        "c" * 64,
        identity.governance_plan_fingerprint,
    )

    with caplog.at_level(logging.WARNING, logger="recipe.govern.governance.publisher"):
        recovered = publisher.recover_existing(
            manifest=manifest,
            identity=requested,
            expected_episode_refs=(ref,),
        )

    assert recovered is None
    assert "different identity" in caplog.text
    republished = publisher.publish(
        manifest=manifest,
        identity=requested,
        rows=(_row(requested, ref),),
        expected_episode_refs=(ref,),
    )
    assert republished.file.metadata.identity == requested
    adopted = publisher.recover_existing(
        manifest=manifest,
        identity=requested,
        expected_episode_refs=(ref,),
    )
    assert adopted is not None
    assert adopted.file.metadata.identity == requested


def test_recover_existing_returns_none_for_corrupt_single_file(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "corrupt-dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    publisher = GovernancePublisher(stores, scratch_root=root / "scratch")
    identity = _identity(manifest, "corrupt-run")
    publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )
    artifact = dataset / "meta/roboflywheel/governance/corrupt-run.parquet"
    artifact.write_bytes(b"corrupt")

    assert (
        publisher.recover_existing(
            manifest=manifest,
            identity=identity,
            expected_episode_refs=(ref,),
        )
        is None
    )


def test_stream_published_rows_verifies_exact_artifact_identity(tmp_path: Path) -> None:
    from recipe.govern.governance import GovernanceVerificationError

    root = tmp_path.resolve()
    dataset = root / "readback-dataset"
    dataset.mkdir()
    manifest, ref = _manifest_ref(dataset)
    publisher = GovernancePublisher(
        StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)}),
        scratch_root=root / "scratch",
    )
    identity = _identity(manifest, "readback-run")
    publication = publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )

    assert tuple(
        publisher.stream_published_rows(
            publication,
            storage_format=GovernanceFormat.PARQUET,
        )
    ) == (_row(identity, ref),)

    artifact = dataset / "meta/roboflywheel/governance/readback-run.parquet"
    payload = bytearray(artifact.read_bytes())
    payload[-1] ^= 1
    artifact.write_bytes(payload)

    with pytest.raises(GovernanceVerificationError, match="verified reference"):
        tuple(
            publisher.stream_published_rows(
                publication,
                storage_format=GovernanceFormat.PARQUET,
            )
        )
