from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import lmdb
import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.checkpoint._paths import checkpoint_database_path
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.checkpoint.result_shards import ResultShardCommitStore, ResultShardFiles
from recipe.govern.checkpoint.run import (
    RunCheckpointRecord,
    compute_task_source_fingerprint,
    create_run_checkpoint,
    finalize_run_checkpoint,
)
from recipe.govern.governance import GovernancePublisher
from recipe.govern.governance.sqlite_inputs import input_files_proof
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.result_access import GovernanceResultSource
from recipe.govern.result_retention import register_retained_results
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceFinalizationSession, GovernanceSidecarWriter


def prepare_inputs(
    tmp_path: Path,
    *,
    defer_rows: bool = False,
    shared: bool = False,
    episode_count: int = 2,
    consumer_id: str = "unit",
):
    dataset = tmp_path / "data"
    write_lerobot_dataset(dataset, episode_count=episode_count)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    frozen = (
        TaskPlanStore(tmp_path / "plan")
        .prepare(reader.freeze_task_plan(), memory_budget_bytes=0, persist=True)
        .source
    )
    run_id = "retained"
    checkpoint = tmp_path / "checkpoint"
    source_fingerprint = compute_task_source_fingerprint(frozen)
    record = RunCheckpointRecord(
        run_id=run_id,
        plan_fingerprint="d" * 64,
        source_fingerprint=(frozen.collection.plan_fingerprint if shared else source_fingerprint),
    )
    create_run_checkpoint(checkpoint, record=record)
    stores = StoreSet({"local": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)})
    writer = GovernanceSidecarWriter(catalog={"enabled": False})
    writer.prepare((plan,), run_id=run_id, governance_plan_fingerprint=record.plan_fingerprint)
    sql_root = tmp_path / "sql"
    publisher = GovernancePublisher(
        stores,
        scratch_root=(sql_root / "datasets" / plan.manifest.dataset_id if shared else sql_root),
    )
    session = GovernanceFinalizationSession(
        writer,
        publisher=publisher,
        project_from_spool=True,
        retain_inputs=True,
        preserve_inputs=True,
    )
    register_retained_results(
        checkpoint / run_id,
        consumer_id=consumer_id,
        run_id=run_id,
        checkpoint_root=checkpoint,
        plan_root=frozen.persisted_root,
        sql_root=sql_root,
        defer_rows=defer_rows,
        map_size=16 * 1024**2,
        shared_datasets=shared,
    )
    results = [writer.process(reader.read_episode_task(task)) for task in plan.tasks]
    files = ResultShardFiles(checkpoint, run_id=run_id)
    binding = DatasetCheckpointBinding(
        dataset_id=plan.manifest.dataset_id,
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=source_fingerprint,
        frozen_plan_root=str(frozen.persisted_root),
        frozen_plan_fingerprint=frozen.full_plan_fingerprint,
        task_count=frozen.collection.task_count,
        episode_count=frozen.collection.episode_count,
    )
    locations = {
        task_id: {
            "dataset_id": binding.dataset_id,
            "binding_digest": binding.digest,
            "path": path,
            "offset": offset,
            "length": length,
        }
        for task_id, path, offset, length, _ in frozen.iter_task_locations(plan.manifest)
    }
    for task, result in zip(plan.tasks, results, strict=True):
        session.append(result)
        proof = input_files_proof(
            {f"governance/{p.name}": p for p in session.task_input_paths(task)},
            initialize=True,
        )
        descriptor = files.write(
            (result,),
            plan_fingerprint=record.plan_fingerprint,
            source_fingerprint=source_fingerprint,
        )
        with ResultShardCommitStore(
            checkpoint,
            run_id=run_id,
            plan_fingerprint=record.plan_fingerprint,
            source_fingerprint=record.source_fingerprint,
            map_size=16 * 1024**2,
            shared_datasets=shared,
        ) as commits:
            if shared:
                commits.register_dataset_binding(binding)
            commits.commit(
                descriptor,
                local_inputs={task.task_id: proof},
                task_bindings={task.task_id: locations[task.task_id]} if shared else None,
            )
    return checkpoint / run_id, session, plan, record


def test_committed_tasks_read_original_sql_before_dataset_publication(tmp_path):
    directory, session, plan, _ = prepare_inputs(tmp_path)
    try:
        source = GovernanceResultSource(directory, consumer_id="unit")
        tasks = list(source.iter_ready_tasks())
        assert {t.task_id for t in tasks} == {t.task_id for t in plan.tasks}
        rows = [row for task in tasks for row in source.iter_rows(task)]
        assert [r.episode_uid for r in rows] == [r.episode_uid for r in plan.episode_refs]
        assert not source.finalized
        assert not session._spool.dataset_published(plan.manifest.dataset_uri)
    finally:
        session.close(drain=False)
    assert list(GovernanceResultSource(directory, consumer_id="unit").iter_ready_tasks())


def test_late_field_gate_uses_published_sql_fact(tmp_path):
    directory, session, _, _ = prepare_inputs(tmp_path, defer_rows=True)
    try:
        source = GovernanceResultSource(directory, consumer_id="unit")
        assert list(source.iter_ready_tasks()) == []
    finally:
        session.close(drain=False)


def test_missing_bound_sql_fails_without_recreating_it(tmp_path):
    directory, session, _, _ = prepare_inputs(tmp_path)
    session.close(drain=False)
    source = GovernanceResultSource(directory, consumer_id="unit")
    path = next(p for p in (tmp_path / "sql").rglob("*.sqlite3") if p.name != "index.sqlite3")
    path.unlink()
    with pytest.raises(FileNotFoundError, match="required retained"):
        list(source.iter_ready_tasks())
    assert not path.exists()


def test_consumer_identity_is_checked(tmp_path):
    directory, session, _, _ = prepare_inputs(tmp_path)
    session.close(drain=False)
    with pytest.raises(DataInvariantError, match="consumer differs"):
        GovernanceResultSource(directory, consumer_id="other")


@pytest.mark.parametrize("damage", ["index", "publication_fact"])
def test_finalized_missing_publication_input_fails_instead_of_waiting(tmp_path, damage):
    import sqlite3
    from contextlib import closing

    from recipe.govern.checkpoint.run import finalize_run_checkpoint

    directory, session, _, record = prepare_inputs(tmp_path, defer_rows=True)
    output = session.finish()
    session.close(drain=False)
    finalize_run_checkpoint(
        directory.parent, record=record, output_summary=output.to_checkpoint_dict()
    )
    source = GovernanceResultSource(directory, consumer_id="unit")
    assert len(list(source.iter_ready_tasks())) == 2
    index = next(Path(source.sql_root).rglob("index.sqlite3"))
    if damage == "index":
        index.unlink()
    else:
        with closing(sqlite3.connect(index)) as db, db:
            db.execute("DELETE FROM published_datasets")
    with pytest.raises((FileNotFoundError, DataInvariantError), match="retained"):
        list(source.iter_ready_tasks())


@pytest.mark.parametrize("shared", [False, True])
def test_finalized_missing_original_task_commit_fails_instead_of_waiting(tmp_path, shared):
    directory, session, _, record = prepare_inputs(tmp_path, shared=shared)
    session.close(drain=False)
    finalize_run_checkpoint(directory.parent, record=record, output_summary={})
    database = checkpoint_database_path(directory.parent, run_id=directory.name)
    with lmdb.open(str(database), subdir=False, max_dbs=3) as environment:
        commits = environment.open_db(b"task_commits")
        with environment.begin(write=True) as transaction:
            key, _ = next(iter(transaction.cursor(db=commits)))
            transaction.delete(key, db=commits)
    with pytest.raises(DataInvariantError, match="finalized retained Task commit"):
        list(GovernanceResultSource(directory, consumer_id="unit").iter_ready_tasks())


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("corruption", ["plan", "digest", "run", "missing"])
def test_committed_descriptor_identity_is_checked(tmp_path, shared, corruption):
    directory, session, _, _ = prepare_inputs(tmp_path, shared=shared)
    session.close(drain=False)
    database = checkpoint_database_path(directory.parent, run_id=directory.name)
    with lmdb.open(str(database), subdir=False, max_dbs=3) as environment:
        commits = environment.open_db(b"task_commits")
        shards = environment.open_db(b"result_shards")
        with environment.begin(write=True) as transaction:
            key, raw = next(iter(transaction.cursor(db=commits)))
            commit = json.loads(raw)
            if corruption == "digest":
                commit["digest"] = "f" * 64
                transaction.put(key, json.dumps(commit).encode(), db=commits)
            elif corruption == "missing":
                transaction.delete(commit["shard_id"].encode(), db=shards)
            else:
                encoded = transaction.get(commit["shard_id"].encode(), db=shards)
                descriptor = json.loads(encoded)
                descriptor["plan_fingerprint" if corruption == "plan" else "run_id"] = (
                    "f" * 64 if corruption == "plan" else "different-run"
                )
                transaction.put(
                    commit["shard_id"].encode(), json.dumps(descriptor).encode(), db=shards
                )
    with pytest.raises(DataInvariantError, match="(identity|digest|missing)"):
        list(GovernanceResultSource(directory, consumer_id="unit").iter_ready_tasks())


@pytest.mark.parametrize("shared", [False, True])
def test_release_waits_for_all_source_instances_and_only_reclaims_own_sql(tmp_path, shared):
    directory, session, _, record = prepare_inputs(tmp_path, shared=shared)
    session.close(drain=False)
    finalize_run_checkpoint(directory.parent, record=record, output_summary={})
    unrelated = tmp_path / "sql" / "unrelated-file"
    unrelated.write_text("preserve")
    first = GovernanceResultSource(directory, consumer_id="unit")
    second = GovernanceResultSource(directory, consumer_id="unit")
    tasks = list(first.iter_ready_tasks())
    rows = first.iter_rows(tasks[0])
    next(rows)
    with pytest.raises(DataInvariantError, match="active readers"):
        second.release()
    rows.close()
    second.release()
    second.release()
    assert unrelated.read_text() == "preserve"
    assert second.released
    assert list(first.iter_ready_tasks()) == []
    assert len(list(second.task_ids())) == 2
    with pytest.raises(DataInvariantError, match="already released"):
        next(first.iter_rows(tasks[0]))


def test_formal_publication_is_read_independently_of_retained_rows(tmp_path):
    directory, session, plan, _ = prepare_inputs(tmp_path)
    try:
        output = session.finish()
        source = GovernanceResultSource(directory, consumer_id="unit")
        assert output.datasets[0].row_count == 2
        sql = [
            row.to_dict() for task in source.iter_ready_tasks() for row in source.iter_rows(task)
        ]
        formal = [
            row.to_dict()
            for row in source.iter_published_rows(
                plan.manifest.dataset_uri,
                session._publisher._stores,
                scratch_root=tmp_path / "readback",
            )
        ]
        assert formal == sql
        assert list((tmp_path / "readback").iterdir()) == []
    finally:
        session.close(drain=False)


def test_ready_reference_rejects_replaced_sql_instance(tmp_path):
    directory, session, _, _ = prepare_inputs(tmp_path)
    session.close(drain=False)
    source = GovernanceResultSource(directory, consumer_id="unit")
    reference = next(source.iter_ready_tasks())
    import sqlite3

    with sqlite3.connect(reference.input_files[0]) as connection:
        connection.execute("UPDATE publication_input_identity SET token=? WHERE id=1", ("other",))
    with pytest.raises(DataInvariantError, match="changed after ready"):
        list(source.iter_rows(reference))


def test_frozen_source_versions_do_not_change_public_row_lineage(tmp_path):
    directory, session, _, _ = prepare_inputs(tmp_path)
    session.close(drain=False)
    source = GovernanceResultSource(directory, consumer_id="unit")
    original = next(source.iter_ready_tasks())
    frozen = EpisodeRefTask(
        tuple(
            replace(ref, source_ref=replace(ref.source_ref, data_version="immutable-version"))
            for ref in original.task.episode_refs
        )
    )
    reference = replace(original, task=frozen)
    rows = list(source.iter_rows(reference))
    assert len(rows) == 1
    assert rows[0].source_ref.lineage_dict() == frozen.episode_refs[0].source_ref.lineage_dict()
    assert rows[0].source_ref.data_version is None


@pytest.mark.parametrize("shared", [False, True])
def test_empty_frozen_plan_needs_no_task_database(tmp_path, shared):
    directory, session, _, record = prepare_inputs(tmp_path, shared=shared, episode_count=0)
    try:
        source = GovernanceResultSource(directory, consumer_id="unit")
        assert len(source.datasets) == 1
        assert source.datasets[0].expected_episode_count == 0
        assert list(source.task_ids()) == []
        assert list(source.iter_ready_tasks()) == []
        assert isinstance(source.identity, str)
        assert not checkpoint_database_path(directory.parent, run_id=record.run_id).exists()
    finally:
        session.close(drain=False)


@pytest.mark.parametrize("catalog_enabled", [False, True])
@pytest.mark.parametrize("interrupt_finalization", [False, True])
def test_empty_govern_retains_publication_for_consumer_and_resume(
    tmp_path, monkeypatch, catalog_enabled, interrupt_finalization
):
    from contextlib import closing

    import yaml
    from tests.deployment_fixtures import deployment_document

    from recipe.deployment import load_deployment_profile
    from recipe.govern.execution import RunRequest, prepare_govern, run_govern
    from recipe.govern.pipeline import runtime

    inputs = tmp_path / "inputs"
    for name in ("first", "second"):
        write_lerobot_dataset(inputs / name, episode_count=0)
    workspace = tmp_path / "work"
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(deployment_document(workspace, source=inputs.as_uri())))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "name": "empty-consumer",
                "reader": {"type": "lerobot", "paths": [str(inputs)]},
                "pipeline": [],
                "writer": {
                    "type": "governance_sidecar",
                    "catalog": {"enabled": catalog_enabled},
                },
            }
        )
    )
    profile = load_deployment_profile(deployment)
    directory = profile.runtime.checkpoint.path / "empty-consumer"
    request = RunRequest(
        recipe=recipe, deployment=deployment, run_id="empty-consumer", result_consumer="unit"
    )
    if interrupt_finalization:
        with monkeypatch.context() as interrupted:

            def fail_finalization(*args, **kwargs):
                raise OSError("interrupted Run finalization")

            interrupted.setattr(runtime, "finalize_run_checkpoint", fail_finalization)
            with pytest.raises(OSError, match="interrupted Run finalization"):
                run_govern(request)
        request = replace(request, result_consumer=None)
    for _ in range(2):
        output = run_govern(request).output
        assert output.total_episodes == 0
        assert len(output.datasets) == 2
        source = GovernanceResultSource(directory, consumer_id="unit")
        assert source.finalized and not source.released
        assert len(source.datasets) == 2
        assert list(source.task_ids()) == list(source.iter_ready_tasks()) == []
        with closing(prepare_govern(request, environment={})) as prepared:
            stores = prepared.runtime_bootstrap.stores
            for manifest in source.datasets:
                assert source.dataset_published(manifest.dataset_uri)
                assert (
                    list(
                        source.iter_published_rows(
                            manifest.dataset_uri, stores, scratch_root=tmp_path / "readback"
                        )
                    )
                    == []
                )
    source.release()
    source.release()
    assert source.released
    assert not list(source.sql_root.rglob("*.sqlite3"))


def test_shared_scan_releases_lmdb_reader_and_observes_late_commits(tmp_path, monkeypatch):
    directory, session, _, _ = prepare_inputs(tmp_path, shared=True, episode_count=3)
    session.close(drain=False)
    database = checkpoint_database_path(directory.parent, run_id=directory.name)
    with lmdb.open(str(database), subdir=False, max_dbs=3) as environment:
        commits = environment.open_db(b"task_commits")
        with environment.begin(write=True) as transaction:
            records = list(transaction.cursor(db=commits))
            low, middle, high = sorted(records)
            transaction.delete(low[0], db=commits)
            transaction.delete(high[0], db=commits)

    opened = []
    original_open = lmdb.open

    def capture_open(*args, **kwargs):
        environment = original_open(*args, **kwargs)
        opened.append(environment)
        return environment

    monkeypatch.setattr(lmdb, "open", capture_open)
    source = GovernanceResultSource(directory, consumer_id="unit")
    candidates = source.iter_ready_tasks()
    try:
        assert next(candidates).task_id == middle[0].decode()
        reader_table = opened[0].readers().splitlines()
        assert reader_table == ["(no active readers)"] or all(
            line.split()[-1] == "-" for line in reader_table[1:]
        )
        script = """
import json, sys, lmdb
payload = json.load(sys.stdin)
with lmdb.open(payload['database'], subdir=False, max_dbs=3) as environment:
    commits = environment.open_db(b'task_commits')
    with environment.begin(write=True) as transaction:
        for key, value in payload['records']:
            transaction.put(key.encode(), value.encode(), db=commits)
"""
        subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(
                {
                    "database": str(database),
                    "records": [(key.decode(), value.decode()) for key, value in (low, high)],
                }
            ),
            text=True,
            check=True,
        )
        assert [task.task_id for task in candidates] == [high[0].decode()]
        assert {task.task_id for task in source.iter_ready_tasks()} == {
            key.decode() for key, _ in records
        }
    finally:
        candidates.close()
