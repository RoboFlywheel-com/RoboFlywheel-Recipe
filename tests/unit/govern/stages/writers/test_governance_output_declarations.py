from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import (
    ContractError,
    DatasetManifest,
    DatasetTaskPlan,
    Episode,
    EpisodeRef,
    EpisodeRefTask,
    EpisodeTask,
    SourceRef,
)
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
from recipe.govern.governance import (
    CatalogProjector,
    CatalogPublisher,
    CatalogQueryProfile,
    GovernanceFormat,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernancePublisher,
    GovernanceSchemaDescriptor,
    read_governance_file,
    write_governance_file,
)
from recipe.govern.materialization import DatasetPublicationSummary
from recipe.govern.stages.writers import (
    GovernanceCollectionWriteResult,
    GovernanceFinalizationSession,
    GovernanceSidecarWriter,
)


def _schema() -> GovernanceSchemaDescriptor:
    return GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                0,
                "quality",
                GovernanceOutputSource.SCORE,
                "observed_quality",
                "quality_score",
                GovernanceOutputType.FLOAT64,
            ),
            GovernanceOutputDescriptor(
                0,
                "quality",
                GovernanceOutputSource.TAG,
                "observed_review",
                "reviewed",
                GovernanceOutputType.BOOL,
            ),
        )
    )


def _profile() -> CatalogQueryProfile:
    return CatalogQueryProfile(_schema(), ("quality_score", "reviewed"))


def _plan_and_task(dataset: Path) -> tuple[DatasetTaskPlan, EpisodeTask]:
    dataset.mkdir()
    dataset_uri = dataset.resolve().as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(
        SourceRef(
            format_name=manifest.format_name,
            dataset_uri=dataset_uri,
            episode_key="0",
            source_order=0,
            data_path="data/chunk-000.parquet",
        ),
        frame_count=0,
    )
    plan = DatasetTaskPlan(manifest, (EpisodeRefTask.from_refs((ref,)),))
    episode = Episode(
        ref,
        metadata={
            "fps": 30.0,
            "frame_count": 0,
            "source_to_episode_fields": {},
            "task_description": "",
        },
    )
    episode.record_score("observed_quality", 0.75, stage_name="quality")
    episode.add_tag("observed_review", stage_name="quality")
    episode.record_passed("quality")
    return plan, EpisodeTask.from_episodes((episode,))


def _publisher(tmp_path: Path) -> GovernancePublisher:
    return GovernancePublisher(
        StoreSet({"datasets": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)}),
        scratch_root=tmp_path / "scratch",
    )


def _catalog_publisher(
    tmp_path: Path, *, dataset_uri: str
) -> tuple[CatalogPublisher, FakeOssTransport]:
    transport = FakeOssTransport()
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
                source_root_uri=dataset_uri,
                publish_root_uri="oss://catalog-bucket/root/dataset",
            ),
        ),
        catalog=CatalogStorageProfile(tmp_path / "catalog-local", 1024**3),
    )
    return CatalogPublisher(StoreSet({"catalog": store}, profile=profile)), transport


def _dataset_publication(dataset_id: str = "dataset") -> DatasetPublicationSummary:
    return DatasetPublicationSummary(
        dataset_id=dataset_id,
        source_dataset_uri=f"file:///source/{dataset_id}",
        dataset_root_uri=f"file:///published/{dataset_id}",
        declared_episode_count=1,
        successful_episode_count=1,
        failed_episode_count=0,
        required_artifact_count=1,
        verified_artifact_count=1,
        metadata_committed=True,
        dataset_status="complete",
    )


def test_collection_result_round_trips_dataset_publications_without_catalog() -> None:
    result = GovernanceCollectionWriteResult((), dataset_publications=(_dataset_publication(),))

    assert GovernanceCollectionWriteResult.from_dict(result.to_dict()) == result


def test_undeclared_actual_outputs_are_contract_errors(tmp_path: Path) -> None:
    plan, task = _plan_and_task(tmp_path / "dataset")
    writer = GovernanceSidecarWriter()
    writer.prepare(
        (plan,),
        run_id="closed-world-run",
        governance_plan_fingerprint="a" * 64,
    )

    with pytest.raises(ContractError, match="undeclared Governance score"):
        writer.process(task)


def test_declared_outputs_materialize_typed_governance_columns(tmp_path: Path) -> None:
    plan, task = _plan_and_task(tmp_path / "dataset")
    writer = GovernanceSidecarWriter()
    writer.prepare(
        (plan,),
        run_id="declared-run",
        governance_plan_fingerprint="a" * 64,
        governance_schema=_schema(),
        catalog_query_profile=_profile(),
    )

    result = writer.process(task)
    row = result.rows[0]

    assert row.output_mapping == {"quality_score": 0.75, "reviewed": True}
    assert row.schema_descriptor.digest == _schema().digest
    assert row.identity.governance_schema_digest == _schema().digest


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.9944444444444445, 0.994444),
        (4.759776536312849, 4.759777),
        (0.1234565, 0.123457),
        (-0.1234565, -0.123457),
        (0.0000005, 0.0000005),
        (0.0000004, 0.0000004),
        (0.00000123456789, 0.00000123457),
        (-0.00000123456789, -0.00000123457),
        (0.01234565, 0.0123457),
        (-0.01234565, -0.0123457),
        (123456.789012345, 123456.789012),
        (0.0, 0.0),
        (-0.0, -0.0),
        (5e-324, 5e-324),
        (-5e-324, -5e-324),
        (99999999999999999999.0, 99999999999999999999.0),
        (1.7976931348623157e308, 1.7976931348623157e308),
    ],
)
def test_writer_rounds_float_outputs_without_mutating_episode(
    tmp_path: Path, value: float, expected: float
) -> None:
    plan, task = _plan_and_task(tmp_path / "dataset")
    episode = task.episodes[0]
    episode.scores.clear()
    episode.record_score("observed_quality", value, stage_name="quality")
    episode.record_attribute("measurement", value, stage_name="quality")
    episode.record_attribute("count", 9, stage_name="quality")
    episode.record_attribute("enabled", True, stage_name="quality")
    episode.record_attribute("report", '{"raw":0.123456789}', stage_name="quality")
    schema = GovernanceSchemaDescriptor(
        _schema().outputs
        + tuple(
            GovernanceOutputDescriptor(
                0, "quality", GovernanceOutputSource.ATTRIBUTE, key, key, physical_type
            )
            for key, physical_type in (
                ("measurement", GovernanceOutputType.FLOAT64),
                ("missing", GovernanceOutputType.FLOAT64),
                ("count", GovernanceOutputType.INT64),
                ("enabled", GovernanceOutputType.BOOL),
                ("report", GovernanceOutputType.STRING),
            )
        )
    )
    writer = GovernanceSidecarWriter()
    writer.prepare(
        (plan,),
        run_id="rounded-run",
        governance_plan_fingerprint="a" * 64,
        governance_schema=schema,
        catalog_query_profile=CatalogQueryProfile(schema, ("quality_score", "measurement")),
    )
    row = writer.process(task).rows[0]

    assert row.output_mapping == {
        "quality_score": expected,
        "reviewed": True,
        "measurement": expected,
        "missing": None,
        "count": 9,
        "enabled": True,
        "report": '{"raw":0.123456789}',
    }
    assert episode.scores[0].value == episode.attributes[0].value == value
    assert type(row.output_mapping["count"]) is int
    assert type(row.output_mapping["enabled"]) is bool


@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-0.1234565, -0.123457),
        (0.00000123456789, 0.00000123457),
        (-0.00000123456789, -0.00000123457),
        (123456.789012345, 123456.789012),
    ],
)
def test_late_dataset_score_patch_uses_the_same_rounding(
    tmp_path: Path, storage_format: GovernanceFormat, value: float, expected: float
) -> None:
    plan, task = _plan_and_task(tmp_path / "dataset")
    writer = GovernanceSidecarWriter(format=storage_format.value)
    writer.prepare(
        (plan,),
        run_id="late-rounded-run",
        governance_plan_fingerprint="a" * 64,
        governance_schema=_schema(),
        catalog_query_profile=_profile(),
    )
    result = writer.process(task)
    writer.merge_dataset_operator_results(
        {
            plan.manifest.dataset_uri: {
                "quality": {
                    "episode_governance": {
                        task.episodes[0].episode_uid: {
                            "scores": {"observed_quality": value},
                            "attributes": {},
                            "tags": ["observed_review"],
                        }
                    }
                }
            }
        }
    )
    session = GovernanceFinalizationSession(writer, publisher=_publisher(tmp_path))
    session.append(result)
    session.complete_dataset(plan.manifest.dataset_id)
    session.finish()
    path = (
        tmp_path / f"dataset/meta/roboflywheel/governance/late-rounded-run.{storage_format.value}"
    )
    _, rows = read_governance_file(path, storage_format=storage_format)
    assert rows[0].output_mapping == {"quality_score": expected, "reviewed": True}


@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
def test_historical_rows_keep_full_precision_when_decoded(
    tmp_path: Path, storage_format: GovernanceFormat
) -> None:
    plan, task = _plan_and_task(tmp_path / "dataset")
    writer = GovernanceSidecarWriter()
    writer.prepare(
        (plan,),
        run_id="historical-run",
        governance_plan_fingerprint="a" * 64,
        governance_schema=_schema(),
        catalog_query_profile=_profile(),
    )
    row = writer.process(task).rows[0]
    old = replace(row, output_values=(("quality_score", 0.123456789), ("reviewed", True)))
    path = tmp_path / f"historical.{storage_format.value}"
    write_governance_file(
        path,
        identity=old.identity,
        rows=(old,),
        storage_format=storage_format,
        schema_descriptor=_schema(),
    )
    _, restored = read_governance_file(path, storage_format=storage_format)
    assert restored[0].output_mapping["quality_score"] == 0.123456789


@pytest.mark.parametrize("project_from_spool", [False, True])
def test_finalize_projects_one_collection_catalog_after_sidecar_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    project_from_spool: bool,
) -> None:
    plan, task = _plan_and_task(tmp_path / "dataset")
    task.episodes[0].scores.clear()
    task.episodes[0].record_score("observed_quality", 0.123456789, stage_name="quality")
    writer = GovernanceSidecarWriter(catalog={"enabled": True})
    writer.prepare(
        (plan,),
        run_id="catalog-projection-run",
        governance_plan_fingerprint="a" * 64,
        governance_schema=_schema(),
        catalog_query_profile=_profile(),
    )
    task_result = writer.process(task)
    collection = writer.build_catalog_collection(root_uri=plan.manifest.dataset_uri)
    projector = CatalogProjector(
        tmp_path / "catalog-staging",
        query_profile=writer.catalog_query_profile,
        collection=collection,
        shard_row_limit=1,
        row_group_size=1,
    )
    catalog_publisher, transport = _catalog_publisher(
        tmp_path, dataset_uri=plan.manifest.dataset_uri
    )
    publisher = _publisher(tmp_path)
    original_stream = publisher.stream_published_rows
    semantic_scans = 0

    def count_semantic_scan(*args: object, **kwargs: object) -> object:
        nonlocal semantic_scans
        semantic_scans += 1
        return original_stream(*args, **kwargs)

    monkeypatch.setattr(publisher, "stream_published_rows", count_semantic_scan)
    caplog.set_level("INFO", logger="recipe.govern.governance.publisher")

    session = GovernanceFinalizationSession(
        writer,
        publisher=publisher,
        catalog_projector=projector,
        catalog_collection=collection,
        catalog_publisher=catalog_publisher,
        project_from_spool=project_from_spool,
    )
    session.append(task_result)
    session.complete_dataset(plan.manifest.dataset_id)
    finalized = session.finish()

    projection = writer.catalog_projection_result
    publication = writer.catalog_publication_result
    assert finalized.total_episodes == 1
    assert finalized.catalog == publication
    assert projection is not None
    assert publication is not None
    assert projection.row_count == 1
    assert projection.query_profile_digest == _profile().digest
    assert semantic_scans == int(not project_from_spool)
    if not project_from_spool:
        assert any(
            getattr(record, "event", None) == "catalog.governance_source.local"
            for record in caplog.records
        )
    local_run_root = Path(unquote(urlsplit(publication.local_catalog_uri).path))
    published_path = (
        local_run_root
        / "generations"
        / publication.generation_id
        / "catalog-catalog-projection-run-0000.parquet"
    )
    table = pytest.importorskip("pyarrow.parquet").read_table(published_path)
    assert table.column("quality_score").to_pylist() == [0.123457]
    assert table.column("reviewed").to_pylist() == [True]
    assert "dataset_uri" not in table.column_names
    assert (
        tmp_path / "dataset/meta/roboflywheel/governance/catalog-projection-run.parquet"
    ).is_file()
    assert transport.delete_attempts == 0
    assert not projection.output_directory.exists()
    assert finalized.to_dict()["catalogs"] == [publication.to_dict()]
    assert type(finalized).from_dict(finalized.to_dict()) == finalized
    with_publication = finalized.with_dataset_publications(
        (_dataset_publication(plan.manifest.dataset_id),)
    )
    legacy = with_publication.to_dict()
    catalogs = legacy.pop("catalogs")
    assert isinstance(catalogs, list)
    legacy["catalog"] = catalogs[0]
    assert type(finalized).from_dict(legacy) == with_publication
    if project_from_spool:
        restored_writer = GovernanceSidecarWriter(catalog={"enabled": True})
        restored_writer.prepare(
            (plan,),
            run_id="catalog-projection-run",
            governance_plan_fingerprint="a" * 64,
            governance_schema=_schema(),
            catalog_query_profile=_profile(),
        )
        restored_projector = CatalogProjector(
            tmp_path / "restored-catalog-staging",
            query_profile=restored_writer.catalog_query_profile,
            collection=collection,
            shard_row_limit=1,
            row_group_size=1,
        )
        restored = GovernanceFinalizationSession(
            restored_writer,
            publisher=publisher,
            catalog_projector=restored_projector,
            catalog_collection=collection,
            catalog_publisher=catalog_publisher,
            project_from_spool=True,
        )
        restored.append(restored_writer.process(task))
        restored.complete_dataset(plan.manifest.dataset_id)
        restored_result = restored.finish()
        assert restored._recovered == {plan.manifest.dataset_uri}
        assert restored_result.catalog is not None
        assert restored_result.catalog.generation_id == publication.generation_id
