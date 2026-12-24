from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DatasetManifest
from recipe.common.core.tasks import DatasetTaskPlan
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
from recipe.govern.governance.annotation import (
    AnnotationCounts,
    AnnotationDatasetVerifier,
    AnnotationDerivationSpool,
    AnnotationFormat,
    AnnotationPublicationError,
    AnnotationPublisher,
    AnnotationSchemaError,
    AnnotationShardManifest,
    AnnotationVerificationError,
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
    EpisodeViewRef,
    annotation_file_key,
    annotation_shard_manifest_key,
    read_annotation_file,
)
from recipe.govern.pipeline.runtime import Runtime


def _manifest(root: Path, name: str = "dataset") -> DatasetManifest:
    dataset = root / name
    dataset.mkdir(parents=True)
    uri = dataset.as_uri()
    return DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
    )


def _derivations(manifest: DatasetManifest, count: int) -> tuple[EpisodeDerivation, ...]:
    producer = DerivationProducer.from_parameters(
        name="scale-test",
        version="1",
        parameters={"threshold": 0.5},
    )
    return tuple(
        EpisodeDerivation(
            parent_episode_uid=f"episode-{index:04d}",
            parent_episode_index=index,
            dataset_uri=manifest.dataset_uri,
            producer=producer,
            result=DerivationResult(children=(), empty_reason="no child"),
        )
        for index in range(count)
    )


def _stores(root: Path) -> StoreSet:
    return StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})


def test_subtask_publication_preserves_child_and_empty_rows(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    uri = root.as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=4,
    )
    producer = DerivationProducer.from_parameters(
        name="subtask_annotation", version="1", parameters={"model": "test"}
    )
    children = tuple(
        DerivedEpisodeSpec(
            child_key=f"subtask:{start:08d}-{end:08d}",
            order=order,
            view_ref=EpisodeViewRef("episode-1", start, end),
            field_patch={},
            media_patch={},
            metadata_patch={
                "annotation": {
                    "fps": 5.0,
                    "subaction": subaction,
                    "label": {"en": subaction, "zh": "动作"},
                    "source_range": {"start": start, "end": end - 1},
                }
            },
        )
        for order, (start, end, subaction) in enumerate(((0, 6, "grasp"), (6, 10, "place")))
    )
    derivations = (
        EpisodeDerivation(
            parent_episode_uid="episode-1",
            parent_episode_index=1,
            dataset_uri=uri,
            producer=producer,
            result=DerivationResult(children=children),
        ),
        EpisodeDerivation(
            parent_episode_uid="episode-3",
            parent_episode_index=3,
            dataset_uri=uri,
            producer=producer,
            result=DerivationResult(children=(), empty_reason="no segments"),
        ),
    )

    result = AnnotationPublisher(scratch_root=tmp_path / "scratch").publish(
        manifest=manifest, run_id="subtask-run", derivations=reversed(derivations)
    )

    assert result.parquet_ref.location.uri.endswith("/subtask-run.parquet")
    rows = read_annotation_file(
        root / annotation_file_key("subtask-run", AnnotationFormat.PARQUET),
        storage_format=AnnotationFormat.PARQUET,
    )
    assert len(rows) == 3


def test_derivation_spool_groups_datasets_without_python_lists(tmp_path: Path) -> None:
    first = _manifest(tmp_path, "b")
    second = _manifest(tmp_path, "a")
    with AnnotationDerivationSpool(tmp_path / "derivations.sqlite3") as spool:
        spool.append(iter((*_derivations(first, 2), *_derivations(second, 1))))

        assert spool.dataset_uris() == tuple(sorted((first.dataset_uri, second.dataset_uri)))
        assert [
            item.parent_episode_index for item in spool.dataset_derivations(first.dataset_uri)
        ] == [0, 1]


def test_derivation_spool_batches_transaction_and_rolls_back_duplicate(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    first, second, third = _derivations(manifest, 3)
    with AnnotationDerivationSpool(tmp_path / "derivations.sqlite3") as spool:
        statements: list[str] = []
        spool._connection.set_trace_callback(statements.append)
        assert spool.append(iter((first, second))) == 2
        assert statements.count("COMMIT") == 1
        assert spool.batch_transaction_count == 1
        statements.clear()
        with pytest.raises(AnnotationSchemaError, match="duplicate annotation result"):
            spool.append(iter((third, first)))
        assert "ROLLBACK" in statements
        assert spool.batch_transaction_count == 1
        assert [
            item.parent_episode_index for item in spool.dataset_derivations(manifest.dataset_uri)
        ] == [0, 1]


@pytest.mark.parametrize("durable", [True, False])
def test_derivation_spool_commits_while_publication_reader_is_open(
    tmp_path: Path, durable: bool
) -> None:
    first = _manifest(tmp_path, "first")
    second = _manifest(tmp_path, "second")
    read_started = Event()
    release_reader = Event()
    with AnnotationDerivationSpool(tmp_path / "derivations.sqlite3", durable=durable) as spool:
        assert spool._connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert spool._connection.execute("PRAGMA synchronous").fetchone() == (2 if durable else 0,)
        spool.append(_derivations(first, 3))

        def read_publication() -> list[int]:
            reader = AnnotationDerivationSpool.persisted_dataset_derivations(
                spool.path, first.dataset_uri
            )
            try:
                head = next(reader)
                read_started.set()
                assert release_reader.wait(15), "writer did not release publication reader"
                return [head.parent_episode_index, *(item.parent_episode_index for item in reader)]
            finally:
                reader.close()

        with ThreadPoolExecutor(max_workers=1) as executor:
            reading = executor.submit(read_publication)
            try:
                assert read_started.wait(5), "publication reader did not start"
                assert spool.append(_derivations(second, 2)) == 2
                assert spool.append((_derivations(first, 4)[-1],)) == 1
                assert not reading.done()
            finally:
                release_reader.set()
            assert reading.result(timeout=5) == [0, 1, 2]

        assert len(list(spool.dataset_derivations(first.dataset_uri))) == 4
        assert len(list(spool.persisted_dataset_derivations(spool.path, second.dataset_uri))) == 2


def test_annotation_publication_and_verification_consume_precompiled_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    stores = _stores(tmp_path)
    router = OutputRouter(stores)
    target = router.resolve_dataset(OutputKind.ANNOTATION, manifest.dataset_uri)

    def reject_reroute(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("precompiled Annotation target must be reused")

    monkeypatch.setattr(router, "resolve_dataset", reject_reroute)
    published = AnnotationPublisher(
        stores,
        scratch_root=tmp_path / "scratch",
        router=router,
    ).publish(
        manifest=manifest,
        run_id="precompiled-run",
        derivations=_derivations(manifest, 1),
        target=target,
    )
    verified = AnnotationDatasetVerifier(
        stores,
        scratch_root=tmp_path / "verify",
        router=router,
    ).verify(
        manifest=manifest,
        run_id="precompiled-run",
        target=target,
    )

    assert verified.artifact_ref.location == published.parquet_ref.location
    assert verified.artifact_ref.sha256 == published.parquet_ref.sha256


def test_unified_publishes_annotation_without_oss_writes(tmp_path: Path) -> None:
    publication_root = (tmp_path / "publication").resolve()
    transport = FakeOssTransport()
    source_store = OssArtifactStore(
        "oss://source-bucket/input",
        transport=transport,
        write_prefixes=("meta/roboflywheel/annotations",),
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
            annotation_formats=("parquet",),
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
    )

    subtask = EpisodeDerivation(
        parent_episode_uid="episode-0",
        parent_episode_index=0,
        dataset_uri=dataset_uri,
        producer=DerivationProducer.from_parameters(
            name="subtask_annotation", version="1", parameters={}
        ),
        result=DerivationResult(
            children=(
                DerivedEpisodeSpec(
                    child_key="subtask:00000000-00000002",
                    order=0,
                    view_ref=EpisodeViewRef("episode-0", 0, 2),
                    field_patch={},
                    media_patch={},
                    metadata_patch={
                        "annotation": {
                            "fps": 5.0,
                            "subaction": "move",
                            "label": {"en": "move"},
                        }
                    },
                ),
            )
        ),
    )
    result = AnnotationPublisher(stores, scratch_root=tmp_path / "scratch").publish(
        manifest=manifest,
        run_id="local-publication-run",
        derivations=(subtask,),
    )

    expected_root = (
        publication_root
        / "datasets"
        / quote("oss://source-bucket/input", safe="")
        / "group/dataset-a/meta/roboflywheel/annotations"
    )
    assert (expected_root / "local-publication-run.parquet").is_file()
    assert not (expected_root / "local-publication-run.jsonl").exists()
    assert result.jsonl_ref is None
    assert result.store_name == "run_publication"
    assert len(transport.objects) == 0
    assert (
        result.parquet_ref.location.uri
        == (expected_root / "local-publication-run.parquet").as_uri()
    )
    assert transport.objects == {}


def test_unified_oss_publishes_parquet(tmp_path: Path) -> None:
    dataset_uri = "oss://source-bucket/input/dataset-a"
    output_uri = "oss://output-bucket/runs"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    transport = FakeOssTransport()
    profile = StorageProfile(
        stores={
            "source": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://source-bucket/input",
                credential_profile="unused",
            ),
            "output": StoreProfile(
                provider="aliyun_oss",
                root_uri=output_uri,
                credential_profile="unused",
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
            store="output",
            annotation_formats=("parquet",),
        ),
    )
    stores = StoreSet(
        {
            "source": OssArtifactStore(
                "oss://source-bucket/input", transport=transport, write_prefixes=()
            ),
            "output": OssArtifactStore(
                output_uri,
                transport=transport,
                write_prefixes=("datasets",),
            ),
        },
        profile=profile,
    )
    derivation = EpisodeDerivation(
        parent_episode_uid="episode-0",
        parent_episode_index=0,
        dataset_uri=dataset_uri,
        producer=DerivationProducer.from_parameters(
            name="subtask_annotation", version="1", parameters={}
        ),
        result=DerivationResult(children=(), empty_reason="no segments"),
    )

    result = AnnotationPublisher(stores, scratch_root=tmp_path / "scratch").publish(
        manifest=manifest,
        run_id="oss-pre-annotation",
        derivations=(derivation,),
    )

    assert result.parquet_ref.location.uri.endswith("/oss-pre-annotation.parquet")
    assert all(bucket == "output-bucket" for bucket, _ in transport.objects)
    assert all("pre_annotation.jsonl" not in key for _, key in transport.objects)


def test_annotation_publisher_shards_manifest_last_and_verifier_reads_all_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    manifest = _manifest(tmp_path)
    publisher = AnnotationPublisher(
        _stores(tmp_path),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=2,
        part_row_limit=2,
        jsonl_row_limit=2,
    )
    published_keys: list[str] = []
    original_replace_key = publisher._replace_key

    def record_replace(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        published_keys.append(str(kwargs["key"]))
        return original_replace_key(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(publisher, "_replace_key", record_replace)
    caplog.set_level("WARNING", logger="recipe.govern.governance.annotation.publication")

    result = publisher.publish(
        manifest=manifest,
        run_id="sharded-run",
        derivations=reversed(_derivations(manifest, 5)),
    )

    assert result.output_form == "sharded"
    assert result.part_count == 3
    assert result.jsonl_ref is None
    assert published_keys[-1] == annotation_shard_manifest_key("sharded-run")
    assert "annotation JSONL skipped by deployment capacity gate" in caplog.text

    dataset = Path(manifest.dataset_uri.removeprefix("file://"))
    manifest_path = dataset / annotation_shard_manifest_key("sharded-run")
    shard_manifest = AnnotationShardManifest.from_bytes(manifest_path.read_bytes())
    assert shard_manifest.row_count_total == 5
    assert [part.row_count for part in shard_manifest.parts] == [2, 2, 1]
    rows = tuple(
        row
        for part in shard_manifest.parts
        for row in read_annotation_file(
            dataset / part.path,
            storage_format=AnnotationFormat.PARQUET,
        )
    )
    assert [row.parent_episode_index for row in rows] == [0, 1, 2, 3, 4]

    verified = AnnotationDatasetVerifier(
        _stores(tmp_path), scratch_root=tmp_path / "verify"
    ).verify(manifest=manifest, run_id="sharded-run")
    assert verified.output_form == "sharded"
    assert verified.part_count == 3
    assert verified.row_count == 5
    assert verified.counts == result.counts
    assert [ref.identity for ref in verified.part_artifact_refs] == [
        ref.identity for ref in result.part_artifact_refs
    ]


def test_annotation_shards_are_all_materialized_before_first_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.governance.annotation import publication as publication_module

    manifest = _manifest(tmp_path)
    publisher = AnnotationPublisher(
        _stores(tmp_path),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    )
    original_write = publication_module.write_ordered_annotation_file
    writes = 0

    def fail_second_part(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("injected local materialization failure")
        return original_write(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        publication_module,
        "write_ordered_annotation_file",
        fail_second_part,
    )

    with pytest.raises(AnnotationPublicationError, match="sharded annotation Parquet"):
        publisher.publish(
            manifest=manifest,
            run_id="local-barrier",
            derivations=_derivations(manifest, 3),
        )

    dataset = Path(manifest.dataset_uri.removeprefix("file://"))
    publication_root = dataset / "meta/roboflywheel/annotations/local-barrier"
    assert not publication_root.exists()


def test_annotation_shards_upload_once_without_publication_readback(
    tmp_path: Path,
) -> None:
    dataset_uri = "oss://bucket/root/dataset"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
    )
    transport = FakeOssTransport()
    stores = StoreSet(
        {
            "datasets": OssArtifactStore(
                "oss://bucket/root",
                transport=transport,
                write_prefixes=("meta/roboflywheel/annotations",),
                write_prefix_mode="dataset_relative",
            )
        }
    )
    publisher = AnnotationPublisher(
        stores,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    )

    published = publisher.publish(
        manifest=manifest,
        run_id="readback-barrier",
        derivations=_derivations(manifest, 2),
    )
    first_uploads = tuple(transport.uploaded_files)
    repeated = publisher.publish(
        manifest=manifest,
        run_id="readback-barrier",
        derivations=_derivations(manifest, 2),
    )

    assert published.output_form == repeated.output_form == "sharded"
    assert len(first_uploads) == 4
    assert len(set(first_uploads)) == 4
    assert tuple(transport.uploaded_files) == first_uploads
    assert transport.opened_objects == []
    assert any(key.endswith("_manifest.json") for _, key in transport.objects)


def test_annotation_jsonl_is_skipped_above_deployment_threshold(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    manifest = _manifest(tmp_path)
    caplog.set_level("WARNING", logger="recipe.govern.governance.annotation.publication")

    result = AnnotationPublisher(
        _stores(tmp_path),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=10,
        jsonl_row_limit=2,
    ).publish(
        manifest=manifest,
        run_id="parquet-only",
        derivations=_derivations(manifest, 3),
    )

    assert result.output_form == "single"
    assert result.jsonl_ref is None
    assert result.jsonl_status == "skipped_row_limit"
    assert result.jsonl_row_limit == 2
    assert result.counts.annotation_row_count == 3
    assert "rows=3 jsonl_row_limit=2" in caplog.text
    dataset = Path(manifest.dataset_uri.removeprefix("file://"))
    assert (dataset / annotation_file_key("parquet-only", AnnotationFormat.PARQUET)).is_file()
    assert not (dataset / annotation_file_key("parquet-only", AnnotationFormat.JSONL)).exists()


def test_annotation_authoritative_parquet_is_not_downloaded_after_upload(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dataset_uri = "oss://bucket/root/dataset"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
    )
    transport = FakeOssTransport()
    store = OssArtifactStore(
        "oss://bucket/root",
        transport=transport,
        write_prefixes=("meta/roboflywheel/annotations",),
        write_prefix_mode="dataset_relative",
    )
    caplog.set_level("INFO", logger="recipe.govern.governance.annotation.publication")

    result = AnnotationPublisher(
        StoreSet({"datasets": store}),
        scratch_root=tmp_path / "scratch",
        formats=(AnnotationFormat.PARQUET,),
    ).publish(
        manifest=manifest,
        run_id="single-readback",
        derivations=_derivations(manifest, 2),
    )

    assert result.jsonl_ref is None
    assert result.jsonl_status == "not_requested"
    assert transport.opened_objects == []
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "annotation.publication.started" in events
    assert "annotation.artifact.publication.completed" in events
    assert "annotation.readback.completed" not in events
    assert "annotation.publication.finished" in events


def test_jsonl_failure_reports_incomplete_publication_after_parquet_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    publisher = AnnotationPublisher(_stores(tmp_path), scratch_root=tmp_path / "scratch")
    original_replace = publisher._replace

    def fail_jsonl(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if kwargs.get("storage_format") is AnnotationFormat.JSONL:
            raise OSError("injected JSONL failure")
        return original_replace(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(publisher, "_replace", fail_jsonl)
    with pytest.raises(AnnotationPublicationError) as captured:
        publisher.publish(
            manifest=manifest,
            run_id="incomplete-jsonl",
            derivations=_derivations(manifest, 1),
        )
    assert captured.value.failed_format == "jsonl"
    assert captured.value.parquet_ref is not None
    assert captured.value.jsonl_ref is None
    monkeypatch.setattr(publisher, "_replace", original_replace)
    repaired = publisher.repair_jsonl_from_parquet(manifest=manifest, run_id="incomplete-jsonl")
    assert repaired is not None
    assert repaired.location.uri.endswith("incomplete-jsonl.jsonl")
    assert (
        publisher.repair_jsonl_from_parquet(manifest=manifest, run_id="incomplete-jsonl")
        == repaired
    )
    assert (
        len(
            read_annotation_file(
                Path(repaired.location.uri.removeprefix("file://")),
                storage_format=AnnotationFormat.JSONL,
            )
        )
        == 1
    )


def test_annotation_size_sharding_still_publishes_jsonl_below_jsonl_threshold(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)

    publisher = AnnotationPublisher(
        _stores(tmp_path),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=10,
        single_file_size_limit=1,
        part_row_limit=2,
        jsonl_row_limit=10,
    )
    result = publisher.publish(
        manifest=manifest,
        run_id="size-sharded",
        derivations=_derivations(manifest, 3),
    )

    assert result.output_form == "sharded"
    assert result.part_count == 2
    assert result.jsonl_ref is not None
    assert result.jsonl_status == "published"
    repaired = publisher.repair_jsonl_from_parquet(manifest=manifest, run_id="size-sharded")
    assert repaired is not None
    assert repaired == result.jsonl_ref
    dataset = Path(manifest.dataset_uri.removeprefix("file://"))
    jsonl_rows = read_annotation_file(
        dataset / annotation_file_key("size-sharded", AnnotationFormat.JSONL),
        storage_format=AnnotationFormat.JSONL,
    )
    assert [row.parent_episode_index for row in jsonl_rows] == [0, 1, 2]


def test_runtime_annotation_publication_streams_each_dataset_from_disk_spool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _manifest(tmp_path, "b")
    second = _manifest(tmp_path, "a")
    plans = tuple(
        DatasetTaskPlan(
            manifest=DatasetManifest(
                format_name=manifest.format_name,
                dataset_uri=manifest.dataset_uri,
                episode_index_uri=manifest.episode_index_uri,
                expected_episode_count=0,
            ),
            tasks=(),
        )
        for manifest in (first, second)
    )
    results = (
        SimpleNamespace(derivations=_derivations(first, 2)),
        SimpleNamespace(derivations=_derivations(second, 1)),
    )
    observed: list[tuple[str, list[int]]] = []

    def capture_publish(
        self: AnnotationPublisher,
        *,
        manifest: DatasetManifest,
        run_id: str,
        derivations: Iterable[EpisodeDerivation],
    ) -> SimpleNamespace:
        assert run_id == "runtime-spool"
        assert not isinstance(derivations, (list, tuple))
        materialized = list(derivations)
        observed.append(
            (manifest.dataset_uri, [item.parent_episode_index for item in materialized])
        )
        row_count = len(materialized)
        return SimpleNamespace(
            counts=AnnotationCounts(
                derivation_result_count=row_count,
                non_empty_result_count=0,
                empty_result_count=row_count,
                child_row_count=0,
                annotation_row_count=row_count,
            ),
            output_form="single",
            part_count=1,
            jsonl_ref=None,
        )

    monkeypatch.setattr(AnnotationPublisher, "publish", capture_publish)
    scratch = tmp_path / "annotation-scratch"
    scratch.mkdir()

    Runtime(annotation_scratch_root=scratch)._publish_annotations(
        plans,
        results,  # type: ignore[arg-type]
        run_id="runtime-spool",
    )

    assert observed == [
        (second.dataset_uri, [0]),
        (first.dataset_uri, [0, 1]),
    ]


def test_annotation_verifier_rejects_missing_and_tampered_parts(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    publisher = AnnotationPublisher(
        _stores(tmp_path),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    )
    publisher.publish(
        manifest=manifest,
        run_id="tampered",
        derivations=_derivations(manifest, 3),
    )
    dataset = Path(manifest.dataset_uri.removeprefix("file://"))
    first_part = dataset / "meta/roboflywheel/annotations/tampered/part-00000.parquet"
    first_part.write_bytes(first_part.read_bytes() + b"tampered")

    verifier = AnnotationDatasetVerifier(_stores(tmp_path), scratch_root=tmp_path / "verify")
    with pytest.raises(AnnotationVerificationError, match="physical identity mismatch"):
        verifier.verify(manifest=manifest, run_id="tampered")

    publisher.publish(
        manifest=manifest,
        run_id="missing",
        derivations=_derivations(manifest, 3),
    )
    missing_part = dataset / "meta/roboflywheel/annotations/missing/part-00001.parquet"
    missing_part.unlink()
    with pytest.raises(AnnotationVerificationError, match="referenced by the run does not exist"):
        verifier.verify(manifest=manifest, run_id="missing")


def test_annotation_same_run_rejects_single_and_sharded_conflict(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    stores = _stores(tmp_path)
    AnnotationPublisher(
        stores,
        scratch_root=tmp_path / "single-scratch",
        single_file_row_limit=10,
    ).publish(
        manifest=manifest,
        run_id="shape-conflict",
        derivations=_derivations(manifest, 3),
    )

    with pytest.raises(AnnotationSchemaError, match="conflicting annotation output form"):
        AnnotationPublisher(
            stores,
            scratch_root=tmp_path / "shard-scratch",
            single_file_row_limit=1,
            part_row_limit=1,
        ).publish(
            manifest=manifest,
            run_id="shape-conflict",
            derivations=_derivations(manifest, 3),
        )
