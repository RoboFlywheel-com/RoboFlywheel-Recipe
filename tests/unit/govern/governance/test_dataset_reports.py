import json
from pathlib import Path

import pytest
from tests.unit.govern.governance.test_semantic_schema_publication import schema_publisher
from tests.unit.govern.stages.readers.test_sparse_source_reports import sparse_source

from recipe.common.storage import ArtifactConflictError
from recipe.govern.stages import LeRobotReader


@pytest.mark.parametrize("object_store", [False, True])
def test_dataset_report_is_published_once_and_content_verified(
    tmp_path: Path, object_store: bool
) -> None:
    from recipe.govern.governance.dataset_reports import publish_dataset_reports

    publisher, manifest, store = schema_publisher(tmp_path, object_store=object_store)
    root = tmp_path / "source/dataset"
    sparse_source(root)
    reader = LeRobotReader([root])
    source = reader.freeze_task_plan()
    manifest = source.manifests[0]
    inputs = [(manifest, source.dataset_operator_results(manifest))]
    args = dict(
        reporters=(reader,),
        dataset_inputs=inputs,
        router=publisher.router,
        run_id="reports-run",
        scratch_root=tmp_path / "report-scratch",
        include_dataset_outputs=False,
    )
    reports = publish_dataset_reports(**args)
    assert len(reports) == 1
    report = reports[0]
    assert report.summary["missing_index_count"] == 1000
    assert report.artifact_ref.location.uri.endswith(
        "/meta/roboflywheel/dataset-reports/reports-run/source-metadata-issues.json"
    )
    with store.open_reader(report.artifact_ref.location) as stream:
        document = json.load(stream)
    assert document["missing_index_count"] == 1000
    assert document["gap_ranges"][0]["following_line"] == 2
    assert publish_dataset_reports(**args)[0].artifact_ref == report.artifact_ref
    assert report.from_dict(report.to_dict()) == report
    from tests.unit.govern.governance.test_receipt_store import _document, _repository

    from recipe.common.core import ConfigurationError
    from recipe.common.storage import StoreSet

    repository = _repository(tmp_path / "receipt-store")
    repository._stores = StoreSet({"receipts": repository._store, "publication": store})
    document = _document()
    document["datasets"] = [
        {
            "dataset_id": manifest.dataset_id,
            "source_dataset_uri": manifest.dataset_uri,
            "row_count": 0,
            "artifact_ref": report.artifact_ref.to_dict(),
            "part_artifact_refs": [],
        }
    ]
    document["dataset_reports"] = [report.to_dict()]
    document["artifacts"] = [report.artifact_ref.to_dict()]
    repository.verify(document, read_payload=False)
    document["dataset_reports"][0]["source_dataset_uri"] = "file:///wrong-source"
    with pytest.raises(ConfigurationError, match="report coverage"):
        repository.verify(document, read_payload=False)
    document["dataset_reports"][0]["source_dataset_uri"] = manifest.dataset_uri
    document["artifacts"] = []
    with pytest.raises(ConfigurationError, match="incomplete"):
        repository.verify(document, read_payload=False)
    changed = dict(inputs[0][1])
    changed["lerobot_source_metadata"] = dict(changed["lerobot_source_metadata"])
    changed["lerobot_source_metadata"]["missing_index_count"] = 999
    with pytest.raises(ArtifactConflictError):
        publish_dataset_reports(**{**args, "dataset_inputs": [(manifest, changed)]})
    if object_store:
        from urllib.parse import unquote, urlsplit

        from recipe.common.storage import StorageError

        location = urlsplit(report.artifact_ref.location.uri)
        key = unquote(location.path.lstrip("/"))
        raw = store._transport.objects[(location.netloc, key)].payload
        corrupted = raw.replace(b'"missing_index_count":1000', b'"missing_index_count":9999')
        assert raw != corrupted and len(raw) == len(corrupted)
        store._transport.corrupt(location.netloc, key, corrupted, preserve_metadata=True)
        with pytest.raises(StorageError, match="report verification failed"):
            publish_dataset_reports(**args)
    assert not (root / "meta/roboflywheel").exists()


def test_sparse_source_finishes_sharded_governance_without_dense_range_assumptions(
    tmp_path: Path,
) -> None:
    from tests.sparse_lerobot_fixtures import write_sparse_dataset

    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
    from recipe.govern.governance import GovernancePublisher
    from recipe.govern.stages.writers.governance import (
        GovernanceFinalizationSession,
        GovernanceSidecarWriter,
    )

    root = tmp_path / "source"
    write_sparse_dataset(root, (0, 2, 1001, 1003))
    reader = LeRobotReader([root], max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="sparse-parts", governance_plan_fingerprint="a" * 64)
    stores = StoreSet({"source": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)})
    publisher = GovernancePublisher(
        stores,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=2,
    )
    session = GovernanceFinalizationSession(writer, publisher=publisher, project_from_spool=True)
    try:
        for task in plan.tasks:
            session.append(writer.process(reader.read_episode_task(task)))
        result = session.finish()
        assert result.total_episodes == 4
        assert result.datasets[0].part_count == 2
        rows = list(
            publisher.stream_published_rows(
                publisher.recover_existing(
                    manifest=plan.manifest,
                    identity=writer.get_prepared_identity(root.as_uri()),
                    expected_episode_refs=(r for task in plan.tasks for r in task.episode_refs),
                    storage_format=writer.storage_format,
                ),
                storage_format=writer.storage_format,
            )
        )
        assert [r.source_ref.source_order for r in rows] == [0, 2, 1001, 1003]
    finally:
        session.close()


def test_sparse_frame_coverage_matches_frozen_uids_not_numeric_span(tmp_path: Path) -> None:
    from dataclasses import replace

    from tests.sparse_lerobot_fixtures import write_sparse_dataset

    from recipe.common.core import EpisodeRef
    from recipe.govern.governance.frame_detection_publication import FrameDetectionSpool

    root = tmp_path / "source"
    write_sparse_dataset(root, (0, 1001))
    reader = LeRobotReader([root])
    plan = reader.build_task_plans()[0]
    refs = tuple(r for task in plan.tasks for r in task.episode_refs)
    with FrameDetectionSpool(tmp_path / "frames.sqlite3") as spool:
        spool._insert(
            root.as_uri(),
            tuple(
                {"episode_uid": ref.episode_uid, "source_order": ref.source_ref.source_order}
                for ref in refs
            ),
        )
        assert (
            len(
                tuple(
                    spool.iter_records(
                        spool.path,
                        root.as_uri(),
                        2,
                        expected_episode_refs=refs,
                    )
                )
            )
            == 2
        )
        wrong = (
            refs[0],
            EpisodeRef.from_source(
                replace(refs[1].source_ref, data_path="wrong.parquet"),
                frame_count=3,
            ),
        )
        with pytest.raises(ValueError, match="coverage"):
            tuple(spool.iter_records(spool.path, root.as_uri(), 2, expected_episode_refs=wrong))


@pytest.mark.parametrize(
    "ranges",
    [None, [[True, 2]], [[-1, 1]], [[0, 0]], [[2, 1]], [[0, 1], [1, 2]], [[0, 1]]],
)
def test_frame_index_rejects_invalid_sparse_order_ranges(ranges) -> None:
    import zlib

    from tests.unit.govern.governance.test_frame_detections import _index, _record

    from recipe.govern.governance.frame_detections import encode_block, validate_index

    first, last = "ep_" + "1" * 32, "ep_" + "2" * 32
    raw = encode_block((_record(first, 0), _record(last, 1001)))
    index = _index(zlib.compress(raw), raw, first, last, 2)
    index["source_order_ranges"] = ranges
    with pytest.raises(ValueError, match="source_order"):
        validate_index(index)


def test_sparse_task_inputs_survive_interruption_and_can_be_replayed(tmp_path: Path) -> None:
    from tests.sparse_lerobot_fixtures import write_sparse_dataset

    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
    from recipe.govern.governance import GovernancePublisher
    from recipe.govern.stages.writers.governance import (
        GovernanceFinalizationSession,
        GovernanceSidecarWriter,
    )

    root = tmp_path / "source"
    write_sparse_dataset(root, (0, 1001))
    reader = LeRobotReader([root], max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)})
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")

    def open_session(*, require_existing=False):
        writer = GovernanceSidecarWriter()
        writer.prepare((plan,), run_id="sparse-resume", governance_plan_fingerprint="a" * 64)
        return GovernanceFinalizationSession(
            writer,
            publisher=publisher,
            project_from_spool=True,
            reuse_scratch=True,
            require_existing_index=require_existing,
        )

    first = open_session()
    first.append(first._writer.process(reader.read_episode_task(plan.tasks[0])))
    first_path = first.task_input_paths(plan.tasks[0])[0]
    first.close()
    assert first_path.is_file()
    resumed = open_session(require_existing=True)
    try:
        assert resumed._spool.dataset_stats(root.as_uri()).row_count == 1
        resumed.discard_task_inputs(plan.tasks[0])
        assert resumed._spool.dataset_stats(root.as_uri()).row_count == 0
        for task in plan.tasks:
            resumed.append(resumed._writer.process(reader.read_episode_task(task)))
        assert resumed.finish().total_episodes == 2
    finally:
        resumed.close()
    with pytest.raises(FileNotFoundError, match="publication input is missing"):
        open_session(require_existing=True)
