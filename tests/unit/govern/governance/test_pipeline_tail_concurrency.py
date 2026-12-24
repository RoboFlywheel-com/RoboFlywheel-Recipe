import time
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event

import pyarrow.parquet as pq
import pytest
from tests.lerobot_test_data import write_lerobot_dataset
from tests.unit.govern.governance.catalog.test_projection import _collection, _profile, _row

from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import CatalogProjector, GovernancePublisher
from recipe.govern.governance.finalization import GovernanceRowSpool
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceFinalizationSession, GovernanceSidecarWriter


def build_catalog(tmp_path):
    collection = _collection(a_count=3, b_count=1)
    projector = CatalogProjector(
        tmp_path / "catalog",
        query_profile=_profile(),
        collection=collection,
        shard_row_limit=1,
        row_group_size=1,
        max_parallel_shards=2,
    )
    ordinals = {d.dataset_uri: i for i, d in enumerate(collection.datasets)}
    path = tmp_path / "spool.sqlite"
    with GovernanceRowSpool(
        path,
        catalog_projection=lambda row: projector.project_row(
            row, dataset_ordinal=ordinals[row.source_ref.dataset_uri], run_id="run-1"
        ),
    ) as spool:
        for d in collection.datasets:
            spool.append_rows(
                (_row(d.dataset_id, i) for i in range(d.expected_episode_count)),
                dataset_uri=d.dataset_uri,
            )
    return projector.start_spool_prebuild(path, run_id="run-1"), collection


def test_unready_first_does_not_block_later_shards(tmp_path):
    prebuilder, collection = build_catalog(tmp_path)
    try:
        prebuilder.submit_ready(lambda uri, start, end: uri.endswith("dataset-b"))
        assert set(prebuilder._active.values()) == {3}
        wait(tuple(prebuilder._active))
        prebuilder.submit_ready(lambda *args: False, max_pending=0)
        assert set(prebuilder._finished) == {3}
        assert not prebuilder.projector.output_directory.exists()
        output = prebuilder.finish(lambda *args: True)
        assert [s.shard_index for s in output.shards] == [0, 1, 2, 3]
        assert [pq.read_table(s.path)["episode_uid"][0].as_py() for s in output.shards] == [
            _row(d.dataset_id, i).episode_uid
            for d in collection.datasets
            for i in range(d.expected_episode_count)
        ]
    finally:
        prebuilder.close()


def test_finish_refills_before_first_future_is_released(tmp_path):
    prebuilder, _ = build_catalog(tmp_path)
    entered, release, third = Event(), Event(), Event()
    original = prebuilder._build

    def block_first(work):
        if work.shard_index == 0:
            entered.set()
            assert release.wait(10)
        if work.shard_index == 2:
            third.set()
        return original(work)

    prebuilder._build = block_first
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        finish = pool.submit(prebuilder.finish, lambda *args: True)
        assert entered.wait(3)
        assert third.wait(5), "finished second shard did not refill while first was blocked"
        assert not release.is_set()
        assert not prebuilder.projector.output_directory.exists()
        release.set()
        output = finish.result(timeout=10)
        assert [s.shard_index for s in output.shards] == [0, 1, 2, 3]
    finally:
        release.set()
        pool.shutdown(wait=True)
        prebuilder.close()


def drain(session):
    deadline = time.monotonic() + 8
    while session._seal_active or session._reclaim_active or session._reclaim_candidates:
        session.advance()
        assert time.monotonic() < deadline
        Event().wait(0.001)


@pytest.mark.parametrize("late_patch", [False, True])
def test_partial_tail_freeze_and_manifest_barrier(tmp_path, late_patch):
    dataset = tmp_path / "source" / "large"
    write_lerobot_dataset(dataset, episode_count=5)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="tail-validation", governance_plan_fingerprint="d" * 64)
    if late_patch:
        writer.merge_dataset_operator_results(
            {plan.manifest.dataset_uri: {"late": {"episode_governance": {}}}}
        )
    stores = StoreSet(
        {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
    )
    publisher = GovernancePublisher(
        stores, scratch_root=tmp_path / "scratch", single_file_row_limit=1, part_row_limit=3
    )
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, preseal_parts=True
    )
    output_root = dataset / "meta/roboflywheel/governance/tail-validation"
    try:
        for task in plan.tasks[:4]:
            session.append(writer.process(reader.read_episode_task(task)))
        drain(session)
        assert not (output_root / "part-00001.parquet").exists()
        assert not (output_root / "_manifest.json").exists()
        session.append(writer.process(reader.read_episode_task(plan.tasks[4])))
        drain(session)
        assert (output_root / "part-00001.parquet").exists() is not late_patch
        assert plan.manifest.dataset_uri not in session._requested
        assert not (output_root / "_manifest.json").exists()
        result = session.finish()
        assert result.total_episodes == 5
        assert (output_root / "_manifest.json").exists()
        rows = [
            row
            for part in sorted(output_root.glob("part-*.parquet"))
            for row in pq.read_table(part).to_pylist()
        ]
        assert len(rows) == len({r["episode_uid"] for r in rows}) == 5
    finally:
        session.close()
