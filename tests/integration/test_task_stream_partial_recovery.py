from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import Event, Lock

import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import load_deployment_fixture, load_repeat_fixture
from tests.lerobot_test_data import write_lerobot_dataset

from recipe import run
from recipe.deployment import load_deployment_profile
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
from recipe.govern.pipeline.replay_decoder import ReplayDecoder
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.stages.writers import GovernanceFinalizationSession

pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]


def _configuration(
    tmp_path: Path, dataset_names: tuple[str, str] = ("first", "second")
) -> tuple[Path, Path, Path, Path, Path]:
    source = tmp_path / "source"
    for name in dataset_names:
        write_lerobot_dataset(source / name, episode_count=2, frames_per_episode=1)
    recipe = yaml.safe_load((load_repeat_fixture()).read_text())
    recipe["govern"]["repeat_benchmark"]["reader"]["paths"] = [
        (source / name).as_uri() for name in dataset_names
    ]
    recipe["govern"]["repeat_benchmark"]["pipeline"].append(
        {"example_derivation": {}, "outputs": {"tags": ["derived"]}}
    )
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    deployment = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    local = tmp_path / "local"
    publication = tmp_path / "publication"
    deployment["paths"].update(local_root=str(local), worker_root=str(tmp_path / "worker"))
    deployment["execution"]["max_episodes_per_task"] = 1000
    deployment["storage"]["sources"][0]["root_uri"] = source.as_uri()
    deployment["storage"]["publication"]["root_uri"] = publication.as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment))
    return recipe_path, deployment_path, local, publication, source


def _receipt(publication: Path, result) -> dict:
    return json.loads(
        (
            publication / "receipts/govern" / f"{result.receipts['govern.repeat_benchmark']}.json"
        ).read_text()
    )


@pytest.mark.parametrize(
    "dataset_names", [("first", "second"), ("second", "first")], ids=["first", "second"]
)
def test_annotation_publication_reader_does_not_block_other_dataset_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_names: tuple[str, str]
) -> None:
    recipe, deployment, local, publication, source = _configuration(tmp_path, dataset_names)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    transfer_lock = Lock()
    first_ingested_uri = None
    first_spool_path = None
    read_started = Event()
    release_reader = Event()
    real_import = ResultShardFiles.import_blocks
    real_read = AnnotationRowSpool._file_records
    real_append = AnnotationRowSpool.append_prepared_many
    committed_while_reading = []
    spool_paths = []
    ingestion_order = []
    imported_datasets = []

    def import_in_order(self, descriptor, blocks):
        real_import(self, descriptor, blocks)
        batch = tuple(self.iter_results(descriptor))
        assert len(batch) == 1, "fixture requires one complete Dataset Task per shard"
        # The scheduler can deliver either Dataset first. Release the first
        # actual transfer so its publication can open the SQLite reader.
        with transfer_lock:
            first_transfer = not imported_datasets
            imported_datasets.append(batch[0].dataset_uri)
        if not first_transfer:
            assert read_started.wait(30), "first completed Dataset publication did not start"

    def hold_first_reader(self):
        reader = real_read(self)
        try:
            if self.path.resolve() == first_spool_path:
                head = next(reader)
                read_started.set()
                assert release_reader.wait(30), "other Dataset never completed ingestion"
                yield head
            yield from reader
        finally:
            reader.close()

    def append_while_reading(self, derivations):
        nonlocal first_ingested_uri, first_spool_path
        batch = tuple(derivations)
        spool_paths.append(self.path.resolve())
        if batch:
            ingestion_order.extend(dict.fromkeys(item.dataset_uri for item in batch))
            if first_ingested_uri is None:
                first_ingested_uri = batch[0].dataset_uri
                first_spool_path = self.path.resolve()
        if any(item.dataset_uri != first_ingested_uri for item in batch):
            try:
                assert read_started.is_set(), "second shard arrived before the publication reader"
                count = real_append(self, batch)
                committed_while_reading.append(not release_reader.is_set())
                return count
            finally:
                release_reader.set()
        return real_append(self, batch)

    monkeypatch.setattr(ResultShardFiles, "import_blocks", import_in_order)
    monkeypatch.setattr(AnnotationRowSpool, "_file_records", hold_first_reader)
    monkeypatch.setattr(AnnotationRowSpool, "append_prepared_many", append_while_reading)
    result = run(recipe, deployment, execution_id="annotation-concurrent-reader")
    assert result.status == "executed"
    assert len(imported_datasets) == 2
    assert set(imported_datasets) == {(source / name).as_uri() for name in dataset_names}
    assert ingestion_order == imported_datasets
    assert committed_while_reading and all(committed_while_reading)
    root = (
        local / "runs/annotation-concurrent-reader.repeat_benchmark/scratch/annotations"
    ).resolve()
    assert spool_paths and all(root in path.parents for path in spool_paths)
    receipt = _receipt(publication, result)
    assert receipt["coverage"] == 4
    assert len(receipt["datasets"]) == len(receipt["annotations"]) == 2
    assert sum(item["row_count"] for item in receipt["annotations"]) == 4
    resumed = run(recipe, deployment, execution_id="annotation-concurrent-reader")
    assert resumed.status == "executed"
    assert _receipt(publication, resumed) == receipt
    (tmp_path / "annotation-concurrency.json").write_text(
        json.dumps(
            {
                "ingestion_order": ingestion_order,
                "committed_while_reading": committed_while_reading,
                "spool_paths": [str(path) for path in spool_paths],
                "receipt": receipt,
            },
            indent=2,
        )
    )


def test_resume_after_only_first_dataset_task_is_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, deployment, local, publication, _ = _configuration(tmp_path)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    real_import = ResultShardFiles.import_blocks
    real_account = TaskStreamAccounting.account_task
    first_committed = Event()
    lock = Lock()
    imports = 0
    committed_tasks = []

    def record_commit(self, category, task_id):
        count = real_account(self, category, task_id)
        if category == "processed":
            committed_tasks.append(task_id)
            first_committed.set()
        return count

    def interrupt_second_shard(self, descriptor, blocks):
        nonlocal imports
        with lock:
            imports += 1
            index = imports
        if index == 2:
            assert first_committed.wait(30), "first Task was never committed"
            raise OSError("interrupt before second Task result becomes durable")
        return real_import(self, descriptor, blocks)

    monkeypatch.setattr(TaskStreamAccounting, "account_task", record_commit)
    monkeypatch.setattr(ResultShardFiles, "import_blocks", interrupt_second_shard)
    first = run(recipe, deployment, execution_id="partial-task-recovery")
    assert first.status == "failed"
    assert imports == 2
    assert len(committed_tasks) == 1
    status_path = local / "runs/partial-task-recovery.repeat_benchmark/status.json"
    initial = json.loads(status_path.read_text())
    assert initial["progress"]["processed_episodes"] == 2
    monkeypatch.setattr(TaskStreamAccounting, "account_task", real_account)
    recomputed_tasks = []

    def record_import(self, descriptor, blocks):
        real_import(self, descriptor, blocks)
        recomputed_tasks.extend(task.task_id for task in descriptor.tasks)

    monkeypatch.setattr(ResultShardFiles, "import_blocks", record_import)
    resumed = run(recipe, deployment, execution_id="partial-task-recovery")
    assert resumed.status == "executed"
    progress = json.loads(status_path.read_text())["progress"]
    assert progress["restored_episodes"] == progress["processed_episodes"] == 2
    assert progress["unresolved_episodes"] == 0
    assert len(recomputed_tasks) == 1
    assert set(recomputed_tasks).isdisjoint(committed_tasks)
    receipt = _receipt(publication, resumed)
    assert receipt["coverage"] == 4
    assert len(receipt["datasets"]) == len(receipt["annotations"]) == 2
    for key in ("datasets", "annotations", "catalogs"):
        assert sum(item["row_count"] for item in receipt[key]) == 4
    (tmp_path / "partial-recovery.json").write_text(
        json.dumps(
            {
                "initial_progress": initial["progress"],
                "resume_progress": progress,
                "committed_tasks": committed_tasks,
                "recomputed_tasks": recomputed_tasks,
                "receipt": receipt,
            },
            indent=2,
        )
    )


@pytest.mark.parametrize("replay_mode", ["process", "serial"])
def test_missing_annotation_stops_until_external_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay_mode: str
) -> None:
    recipe, deployment, local, publication, _ = _configuration(tmp_path)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    real_finish = GovernanceFinalizationSession.finish

    def interrupt(self):
        raise RuntimeError("interrupt after committed Tasks before Run finalization")

    monkeypatch.setattr(GovernanceFinalizationSession, "finish", interrupt)
    initial = run(recipe, deployment, execution_id="missing-output-recovery")
    assert initial.status == "failed"
    annotations = list(publication.rglob("annotations/*.parquet"))
    assert len(annotations) == 2
    governance = annotations[0].parent.parent / "governance" / annotations[0].name
    metadata, _ = read_governance_file(governance, storage_format=GovernanceFormat.PARQUET)
    missing_uri = metadata.identity.dataset_uri
    missing_path = annotations[0]
    missing_bytes = missing_path.read_bytes()
    missing_path.unlink()
    sibling = annotations[1].parents[3]

    def file_facts():
        facts = {}
        for path in sibling.rglob("*.parquet"):
            stat = path.stat()
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            facts[str(path)] = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                sha,
            )
        return facts

    before = file_facts()
    assert len(before) == 2
    monkeypatch.setattr(GovernanceFinalizationSession, "finish", real_finish)
    replayed_datasets = []
    replay_paths = []
    real_iter = ResultShardFiles.iter_results
    real_decode = ReplayDecoder._decode

    def record_serial_replay(self, *args, **kwargs):
        for result in real_iter(self, *args, **kwargs):
            replayed_datasets.append(result.dataset_uri)
            replay_paths.append("serial")
            yield result

    def record_process_replay(self, descriptor, task_id, encoding_spec=None, budget_bytes=None):
        decoded = real_decode(self, descriptor, task_id, encoding_spec, budget_bytes)
        assert decoded.result is not None
        # Observe before the Future becomes ready: the owner clears result on take.
        replayed_datasets.append(decoded.result.dataset_uri)
        replay_paths.append("process")
        return decoded

    monkeypatch.setattr(ResultShardFiles, "iter_results", record_serial_replay)
    monkeypatch.setattr(ReplayDecoder, "_decode", record_process_replay)
    if replay_mode == "serial":
        # Force the process-copy estimate over budget without changing the serial lease.
        monkeypatch.setattr(ReplayDecoder, "workspace_factor", 1_000_000)
    resumed = run(recipe, deployment, execution_id="missing-output-recovery")
    assert resumed.status == "failed"
    assert resumed.receipts == {}
    assert replayed_datasets == [] and replay_paths == []
    assert not missing_path.exists()
    assert file_facts() == before
    errors = [
        json.loads(line)
        for line in (local / "runs/missing-output-recovery.repeat_benchmark/errors.jsonl")
        .read_text()
        .splitlines()
    ]
    assert "NotFound" in errors[-1]["error_type"]
    missing_path.write_bytes(missing_bytes)
    repaired = run(recipe, deployment, execution_id="missing-output-recovery")
    assert repaired.status == "executed"
    assert replayed_datasets == [] and replay_paths == []
    assert file_facts() == before
    receipt = _receipt(publication, repaired)
    assert receipt["coverage"] == 4
    assert len(receipt["annotations"]) == 2
    (tmp_path / "missing-annotation-stop.json").write_text(
        json.dumps(
            {
                "missing_dataset_uri": missing_uri,
                "error": errors[-1],
                "replayed_datasets": replayed_datasets,
                "preserved_artifacts": before,
                "external_repair_receipt": receipt,
            },
            indent=2,
        )
    )


@pytest.mark.parametrize("sql_binding", ["reusable", "one_unbound"])
def test_sql_reuse_and_unbound_task_checkpoint_decode_are_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sql_binding: str
) -> None:
    from recipe.govern.checkpoint.result_shards import ResultShardCommitStore
    from recipe.govern.checkpoint.run import load_run_checkpoint

    recipe, deployment, local, publication, _ = _configuration(tmp_path)
    execution_id = "sql-binding-recovery"
    monkeypatch.delenv("RAY_ADDRESS", raising=False)

    def interrupt(self):
        raise RuntimeError("interrupt before Dataset publication")

    with monkeypatch.context() as seed:
        seed.setattr(
            GovernanceFinalizationSession, "_admit_dataset_publications", lambda self: None
        )
        seed.setattr(GovernanceFinalizationSession, "poll_dataset_publication", lambda *args: True)
        seed.setattr(GovernanceFinalizationSession, "finish", interrupt)
        initial = run(recipe, deployment, execution_id=execution_id)
    assert initial.status == "failed"
    assert not list(publication.rglob("annotations/*.parquet"))
    (database,) = tuple(local.rglob("checkpoint.mdb"))
    run_id = database.parent.name
    checkpoint = database.parent.parent
    record = load_run_checkpoint(checkpoint, run_id=run_id)
    assert record is not None
    with ResultShardCommitStore(
        checkpoint,
        run_id=run_id,
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=record.source_fingerprint,
        map_size=1024**3,
    ) as store:
        task_ids = tuple(task.task_id for shard in store.iter_shards() for task in shard.tasks)
        assert len(task_ids) == 2
        assert all(store.lookup_local_inputs(task_ids))
        if sql_binding == "one_unbound":
            store.invalidate_inputs((task_ids[0],))
    replayed = []
    original = ReplayDecoder._decode

    def record_decode(self, descriptor, task_id, encoding_spec=None, budget_bytes=None):
        result = original(self, descriptor, task_id, encoding_spec, budget_bytes)
        replayed.append(task_id)
        return result

    monkeypatch.setattr(ReplayDecoder, "_decode", record_decode)
    resumed = run(recipe, deployment, execution_id=execution_id)
    assert resumed.status == "executed"
    assert replayed == ([task_ids[0]] if sql_binding == "one_unbound" else [])
    status = json.loads((local / f"runs/{run_id}/status.json").read_text())
    assert status["progress"]["restored_episodes"] == 4
    assert status["progress"]["processed_episodes"] == 0
    receipt = _receipt(publication, resumed)
    assert receipt["coverage"] == 4
    for key in ("datasets", "annotations", "catalogs"):
        assert sum(item["row_count"] for item in receipt[key]) == 4
    (tmp_path / "sql-binding-recovery.json").write_text(
        json.dumps(
            {"sql_binding": sql_binding, "replayed_tasks": replayed, "receipt": receipt}, indent=2
        )
    )
