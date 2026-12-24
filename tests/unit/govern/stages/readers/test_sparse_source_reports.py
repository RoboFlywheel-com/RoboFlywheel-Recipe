import json
from pathlib import Path

from tests.unit.govern.stages.test_lerobot_format import write_fixture

from recipe.govern.stages import LeRobotReader


def sparse_source(root: Path) -> None:
    write_fixture(root)
    (root / "meta/episodes.jsonl").write_text(
        '{"episode_index":0,"tasks":["pick"],"length":3}\n'
        '{"episode_index":1001,"tasks":["pick"],"length":4}\n'
    )


def test_sparse_reader_freezes_original_refs_and_warning_facts(tmp_path: Path) -> None:
    sparse_source(tmp_path)
    reader = LeRobotReader([tmp_path], max_episodes_per_task=1)
    source = reader.freeze_task_plan()
    manifest = source.manifests[0]
    tasks = list(source.iter_dataset_tasks(manifest))
    assert manifest.expected_episode_count == 2
    assert [t.episode_refs[0].source_ref.source_order for t in tasks] == [0, 1001]
    assert (
        tasks[1].episode_refs[0].source_ref.data_path.endswith("chunk-001/episode_001001.parquet")
    )
    results = source.dataset_operator_results(manifest)
    warning = results["lerobot_source_metadata"]
    assert warning["missing_index_count"] == 1000
    assert warning["gap_ranges"] == [{"start": 1, "end_exclusive": 1001, "following_line": 2}]
    assert all(t.dataset_operator_results == results for t in tasks)
    report = reader.build_dataset_report(manifest, results)
    assert report is not None
    assert report.summary["missing_index_count"] == 1000
    assert report.payload["source_dataset_uri"] == tmp_path.resolve().as_uri()
    assert report.payload["accepted_episode_count"] == 2


def test_contiguous_reader_does_not_change_frozen_results_or_add_report(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    reader = LeRobotReader([tmp_path])
    source = reader.freeze_task_plan()
    manifest = source.manifests[0]
    results = source.dataset_operator_results(manifest)
    assert results == {}
    assert reader.build_dataset_report(manifest, results) is None


def test_legacy_plan_keeps_source_diagnostics(tmp_path: Path) -> None:
    sparse_source(tmp_path)
    reader = LeRobotReader([tmp_path])
    plan = reader.build_task_plans()[0]
    assert plan.dataset_operator_results["lerobot_source_metadata"]["missing_index_count"] == 1000
    assert plan.tasks[0].dataset_operator_results == plan.dataset_operator_results


def test_sparse_metadata_counts_still_match_the_declared_source(tmp_path: Path) -> None:
    sparse_source(tmp_path)
    raw = json.loads((tmp_path / "meta/info.json").read_text())
    raw["total_episodes"] = 1002
    (tmp_path / "meta/info.json").write_text(json.dumps(raw))
    import pytest

    from recipe.common.core import DataInvariantError

    with pytest.raises(DataInvariantError, match="no valid Dataset"):
        LeRobotReader([tmp_path]).freeze_task_plan()


def test_remote_sparse_source_preparation_and_snapshot_restore(tmp_path: Path) -> None:
    from tests.sparse_lerobot_fixtures import write_sparse_dataset
    from tests.unit.govern.stages.readers.test_lerobot_remote import (
        _bind_payload_stores,
        _configured_reader,
        _runtime_storage,
    )

    stores, router, transport = _runtime_storage(tmp_path)
    expected = {"first": (0, 2, 1001), "second": (5, 10**9)}
    for name, indexes in expected.items():
        root = tmp_path / name
        write_sparse_dataset(root, indexes)
        for path in root.rglob("*"):
            if path.is_file():
                transport.put_bytes(
                    bucket="bucket",
                    key=f"root/{name}/{path.relative_to(root)}",
                    payload=path.read_bytes(),
                    metadata={},
                    forbid_overwrite=True,
                    expected_etag=None,
                )
    original = {key: obj.payload for key, obj in transport.objects.items()}
    snapshot = tmp_path / "snapshot.json"
    try:
        for attempt in range(2):
            reader = _configured_reader(["oss://bucket/root"], stores=stores, router=router)
            reader.prepare_remote_metadata(
                snapshot_path=snapshot, report_path=tmp_path / f"prepare-{attempt}.json"
            )
            source = reader.freeze_task_plan()
            _bind_payload_stores(reader, stores)
            assert len(source.manifests) == 2
            for manifest in source.manifests:
                orders = []
                for task in source.iter_dataset_tasks(manifest):
                    for episode in reader.read_episode_task(task).episodes:
                        order = episode.source_ref.source_order
                        assert dict(episode.fields)["episode_index"] == [order] * 3
                        orders.append(order)
                assert tuple(orders) == expected[manifest.dataset_uri.rsplit("/", 1)[-1]]
                report = reader.build_dataset_report(
                    manifest, source.dataset_operator_results(manifest)
                )
                assert report is not None
                assert report.payload["source_metadata_uri"].startswith("oss://bucket/root/")
        assert original == {key: obj.payload for key, obj in transport.objects.items()}
        assert not transport.uploaded_files and not transport.copied_objects
        assert transport.delete_attempts == 0
    finally:
        stores.close()
