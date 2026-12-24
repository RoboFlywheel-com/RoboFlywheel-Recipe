from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("lmdb")

from recipe.common.core import (
    DatasetManifest,
    EpisodeActivity,
    EpisodeRef,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.core.aggregation import AggregateEpisodeRecord
from recipe.common.core.dataset_outputs import DatasetOutputValue, EpisodePublicationResult
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.govern.checkpoint.ray_actor import _CheckpointActorImpl
from recipe.govern.checkpoint.result_shards import (
    DatasetCoverage,
    ResultShardCommitStore,
    ResultShardFiles,
    TaskResultIdentity,
    encode_result_shard,
    encode_task_result_identity,
)
from recipe.govern.checkpoint.run import (
    RunCheckpointRecord,
    create_run_checkpoint,
    finalize_run_checkpoint,
)
from recipe.govern.governance import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceRow,
    GovernanceStageRecord,
)
from recipe.govern.governance.annotation import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
)
from recipe.govern.governance.descriptor import (
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceSchemaDescriptor,
)
from recipe.govern.stages.writers.governance import GovernanceTaskResult


def _result(root: Path, *, task_id: str = "task-1") -> GovernanceTaskResult:
    manifest = DatasetManifest("lerobot_v21", root.as_uri(), (root / "episodes.jsonl").as_uri())
    source = SourceRef("lerobot_v21", manifest.dataset_uri, "0", 0)
    ref = EpisodeRef.from_source(source)
    from recipe.govern.governance import GovernanceSchemaDescriptor

    schema = GovernanceSchemaDescriptor()
    identity = GovernanceFileIdentity(
        "run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
        schema.digest,
    )
    row = GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=source,
        episode_state=GovernanceEpisodeState.ACTIVE,
        schema_descriptor=schema,
    )
    return GovernanceTaskResult(manifest.dataset_uri, task_id, (row,))


def test_result_shard_commit_and_replay(tmp_path: Path) -> None:
    result = _result(tmp_path)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    assert descriptor.coverage[0].dataset_id == result.rows[0].identity.dataset_id
    assert descriptor.coverage[0].ranges == ((0, 0),)
    assert tuple(files.iter_results(descriptor)) == (result,)

    with ResultShardCommitStore(
        tmp_path / "checkpoint",
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        map_size=16_000_000,
    ) as store:
        assert store.lookup_many((result.task_id,)) == (None,)
        store.commit(descriptor)
        store.commit(descriptor)
        assert store.lookup_many((result.task_id,)) == (descriptor,)
        conflicting = replace(
            descriptor,
            tasks=(TaskResultIdentity(result.task_id, "c" * 64, 1),),
        )
        with pytest.raises(DataInvariantError, match="descriptor conflicts"):
            store.commit(conflicting)
        with pytest.raises(DataInvariantError, match="plan or source identity"):
            store.commit(replace(descriptor, plan_fingerprint="c" * 64))

    path = files.root / descriptor.relative_path
    path.write_bytes(path.read_bytes() + b"corrupt")
    with ResultShardCommitStore(
        tmp_path / "checkpoint",
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        map_size=16_000_000,
    ) as store:
        assert store.lookup_many((result.task_id,)) == (None,)
        assert tuple(store.iter_shards()) == ()
        assert not path.exists()
        repaired = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
        store.commit(repaired)
        assert store.lookup_many((result.task_id,)) == (repaired,)


def test_partial_checkpoint_reopens_skipped_fact_and_keeps_uncommitted_task_pending(tmp_path):
    original = _result(tmp_path)
    row = replace(
        original.rows[0],
        episode_state=GovernanceEpisodeState.SKIPPED,
        records=(GovernanceStageRecord(0, "B", GovernanceOutcome.SKIPPED, "condition"),),
    )
    result = replace(original, rows=(row,))
    root = tmp_path / "checkpoint"
    files = ResultShardFiles(root, run_id="run")
    shard = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    for commit in (True, False):
        with ResultShardCommitStore(
            root,
            run_id="run",
            plan_fingerprint="a" * 64,
            source_fingerprint="b" * 64,
            map_size=16_000_000,
        ) as store:
            if commit:
                store.commit(shard)
            committed, pending = store.lookup_many((result.task_id, "not-committed"))
            assert committed == shard and pending is None
            (restored,) = files.iter_results(committed)
            assert restored == result
            assert restored.rows[0].episode_state is GovernanceEpisodeState.SKIPPED
            assert len(restored.rows[0].records) == 1


def test_frame_detections_never_enter_result_shard(tmp_path: Path) -> None:
    original = _result(tmp_path)
    uid = original.rows[0].episode_uid
    result = replace(
        original,
        frame_detections=(
            (
                uid,
                {
                    "pipeline.0.video_quality": {
                        "streams": [
                            {
                                "stream": "front",
                                "success": True,
                                "frame_count": 2,
                                "black_frames": "AQ==",
                                "frozen_frames": "AA==",
                            }
                        ]
                    }
                },
            ),
        ),
    )
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    shard = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)

    without_detections = replace(result, frame_detections=None)
    assert tuple(files.iter_results(shard)) == (without_detections,)
    import pyarrow.parquet as pq

    assert "frame_detections_json" not in pq.read_schema(files.root / shard.relative_path).names
    descriptor, payload = encode_result_shard(
        (result,),
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        max_bytes=1024 * 1024,
    )
    plain_descriptor, plain_payload = encode_result_shard(
        (without_detections,),
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        max_bytes=1024 * 1024,
    )
    assert (descriptor, payload) == (plain_descriptor, plain_payload)
    restored = ResultShardFiles(tmp_path / "transferred", run_id="run")
    restored.import_blocks(descriptor, (payload[:7], payload[7:]))
    assert tuple(restored.iter_results(descriptor)) == (without_detections,)
    assert GovernanceTaskResult.from_dict(result.to_dict()) == without_detections
    with pytest.raises(ValueError, match="fields"):
        GovernanceTaskResult.from_dict({**result.to_dict(), "frame_detections": None})
    assert "frame_detections" not in original.rows[0].to_dict()
    assert "frame_detections" not in result.checkpoint_completion_records()[0].to_dict()
    with pytest.raises(ValueError, match="exactly cover"):
        replace(result, frame_detections=())


def test_local_input_capability_upgrades_legacy_task_without_changing_shard(tmp_path: Path) -> None:
    result = _result(tmp_path)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    proof = {"schema_version": "sqlite-publication-inputs/v1", "digest": "c" * 64}
    with ResultShardCommitStore(
        tmp_path / "checkpoint",
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        map_size=16_000_000,
    ) as store:
        store.commit(descriptor)
        assert store.lookup_local_inputs((result.task_id,)) == (None,)
        store.commit(descriptor, local_inputs={result.task_id: proof})
        store.commit(descriptor)
        assert store.lookup_local_inputs((result.task_id, "missing")) == (proof, None)
        assert store.lookup_many((result.task_id,)) == (descriptor,)
        with pytest.raises(DataInvariantError, match="invalid local publication"):
            store.commit(descriptor, local_inputs={result.task_id: {"digest": "x"}})
        path = files.root / descriptor.relative_path
        path.write_bytes(b"corrupt checkpoint with SQL capability")
        assert store.lookup_many((result.task_id,)) == (None,)
        assert store.lookup_local_inputs((result.task_id,)) == (None,)


def test_precomputed_task_identity_keeps_shard_identity_and_replay(tmp_path: Path) -> None:
    result = _result(tmp_path)
    identity, encoded_size = encode_task_result_identity(result)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")

    precomputed = files.write(
        (result,),
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        task_identities=(identity,),
    )
    computed = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)

    assert encoded_size > 0
    assert precomputed == computed
    assert tuple(files.iter_results(precomputed)) == (result,)
    with pytest.raises(DataInvariantError, match="Task identity differs"):
        files.write(
            (result,),
            plan_fingerprint="a" * 64,
            source_fingerprint="b" * 64,
            task_identities=(replace(identity, task_id="wrong"),),
        )


def test_episode_publication_result_survives_result_shard_and_changes_identity(
    tmp_path: Path,
) -> None:
    original = _result(tmp_path)
    row = original.rows[0]
    publication = EpisodePublicationResult(
        run_id="run",
        dataset_id=row.identity.dataset_id,
        dataset_uri=original.dataset_uri,
        episode_uid=row.episode_uid,
        plan_fingerprint="a" * 64,
        status="failed",
        expected_paths=("data/chunk-000/episode_000000.parquet",),
        source_objects=(("source/episode.parquet", "version-1", 12, None),),
        error="injected upload failure",
    )
    result = replace(original, publication_results=(publication,))
    canonical = json.dumps(
        result.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    identity, size = encode_task_result_identity(result)
    assert identity.digest == hashlib.sha256(canonical).hexdigest()
    assert size == len(canonical)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")

    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    restored = tuple(files.iter_results(descriptor))

    assert restored == (result,)
    assert GovernanceTaskResult.from_dict(result.to_dict()) == result
    assert result.checkpoint_completion_records()[0].restore_payload["publication_result"] == (
        publication.to_dict()
    )
    assert encode_task_result_identity(result)[0] != encode_task_result_identity(original)[0]
    with pytest.raises(ValueError, match="schema_version"):
        EpisodePublicationResult.from_dict({**publication.to_dict(), "schema_version": "2"})
    with pytest.raises(ValueError, match="fields"):
        EpisodePublicationResult.from_dict({**publication.to_dict(), "extra": True})


def test_result_shards_reclaimed_only_after_finalization(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    record = RunCheckpointRecord(
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        result_protocol="result-shard/v1",
    )
    create_run_checkpoint(checkpoint, record=record)
    files = ResultShardFiles(checkpoint, run_id="run")
    result = _result(tmp_path)
    descriptor = files.write(
        (result,),
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=record.source_fingerprint,
    )
    with ResultShardCommitStore(
        checkpoint,
        run_id="run",
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=record.source_fingerprint,
        map_size=16_000_000,
    ) as store:
        store.commit(descriptor)
        dataset_id = result.rows[0].identity.dataset_id
        proof = {"version": 1, "binding": "a" * 64, "digest": "b" * 64, "size_bytes": 1}
        assert store.aggregate_task_digests((result.task_id, "missing")) == (
            descriptor.tasks[0].digest,
            None,
        )
        assert store.get_aggregate_completion(dataset_id) is None
        store.record_aggregate_completion(dataset_id, proof)
        store.record_aggregate_completion(dataset_id, proof)
        with pytest.raises(DataInvariantError, match="Aggregate completion conflicts"):
            store.record_aggregate_completion(dataset_id, {**proof, "size_bytes": 2})
        (files.root / "aggregate").mkdir()
        (files.root / "aggregate" / "temporary.json").write_bytes(b"x")
        with pytest.raises(DataInvariantError, match="only after Run finalization"):
            store.reclaim_finalized()
        assert tuple(store.iter_shards()) == (descriptor,)
        assert store.get_aggregate_completion(dataset_id) == proof
        finalize_run_checkpoint(checkpoint, record=record, output_summary={})
        store.reclaim_finalized()
        store.reclaim_finalized()
        assert tuple(store.iter_shards()) == ()
        assert store.lookup_many((result.task_id,)) == (None,)
        assert not (files.root / "results").exists()
        assert not (files.root / "aggregate").exists()
        assert store.get_aggregate_completion(dataset_id) is None


def test_one_result_shard_can_pack_two_datasets(tmp_path: Path) -> None:
    first = _result(tmp_path / "first", task_id="task-first")
    second = _result(tmp_path / "second", task_id="task-second")
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")

    descriptor = files.write(
        (first, second), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )

    assert tuple(files.iter_results(descriptor)) == (first, second)
    assert tuple(files.iter_results(descriptor, task_id=second.task_id)) == (second,)
    assert len(descriptor.tasks) == 2
    assert len(descriptor.coverage) == 2

    path = files.root / descriptor.relative_path
    payload = path.read_bytes()
    path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    with pytest.raises(DataInvariantError, match="SHA-256 differs"):
        tuple(files.iter_results(descriptor, task_id=second.task_id))


def test_missing_multi_task_shard_stops_without_revoking_tasks(tmp_path: Path) -> None:
    first = _result(tmp_path / "first", task_id="task-first")
    second = _result(tmp_path / "second", task_id="task-second")
    checkpoint = tmp_path / "checkpoint"
    files = ResultShardFiles(checkpoint, run_id="run")
    descriptor = files.write(
        (first, second), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    with ResultShardCommitStore(
        checkpoint,
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        map_size=16_000_000,
    ) as store:
        store.commit(descriptor)
        (files.root / descriptor.relative_path).unlink()
        with pytest.raises(FileNotFoundError, match="required checkpoint result shard"):
            store.lookup_many((first.task_id, second.task_id))
        assert store.lookup_many((first.task_id, second.task_id), validate_files=False) == (
            descriptor,
            descriptor,
        )
        assert tuple(store.iter_shards()) == (descriptor,)


def test_result_shard_keeps_heterogeneous_dataset_output_values(tmp_path: Path) -> None:
    first = _result(tmp_path / "first", task_id="task-first")
    second = _result(tmp_path / "second", task_id="task-second")
    first = replace(
        first,
        dataset_outputs=(
            (
                first.rows[0].episode_uid,
                (DatasetOutputValue("value", "stage", value={"labels": ["a", "b"]}),),
            ),
        ),
        derivations=(
            EpisodeDerivation(
                first.rows[0].episode_uid,
                0,
                first.dataset_uri,
                DerivationProducer.from_parameters(name="derive", version="1", parameters={}),
                DerivationResult(
                    children=(DerivedEpisodeSpec("a", 0, None, {"payload": {"x": 1}}, {}, {}),)
                ),
            ),
        ),
        aggregate_episodes=(
            AggregateEpisodeRecord(
                first.rows[0].episode_uid,
                first.rows[0].source_ref,
                EpisodeActivity.ACTIVE,
                GovernanceOutcome.PASSED,
                1,
                30.0,
                "task",
                {},
                {"value": {"nested": 1}},
            ),
        ),
    )
    second = replace(
        second,
        dataset_outputs=(
            (second.rows[0].episode_uid, (DatasetOutputValue("value", "stage", value=42),)),
        ),
        derivations=(
            EpisodeDerivation(
                second.rows[0].episode_uid,
                0,
                second.dataset_uri,
                DerivationProducer.from_parameters(name="derive", version="1", parameters={}),
                DerivationResult(
                    children=(DerivedEpisodeSpec("b", 0, None, {"payload": 42}, {}, {}),)
                ),
            ),
        ),
        aggregate_episodes=(
            AggregateEpisodeRecord(
                second.rows[0].episode_uid,
                second.rows[0].source_ref,
                EpisodeActivity.ACTIVE,
                GovernanceOutcome.PASSED,
                1,
                30.0,
                "task",
                {},
                {"value": 42},
            ),
        ),
    )
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write(
        (first, second), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    assert tuple(files.iter_results(descriptor)) == (first, second)

    for result in (first, second):
        canonical = json.dumps(
            result.to_dict(),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        identity, size = encode_task_result_identity(result)
        assert identity.digest == hashlib.sha256(canonical).hexdigest()
        assert size == len(canonical)


def test_result_shard_rejects_incorrect_coverage(tmp_path: Path) -> None:
    result = _result(tmp_path)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    invalid = replace(
        descriptor,
        coverage=(DatasetCoverage(result.rows[0].identity.dataset_id, ((1, 1),), 1),),
    )
    with pytest.raises(DataInvariantError, match="coverage differs"):
        tuple(files.iter_results(invalid))


def test_shard_actor_commits_without_episode_completion(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    result = _result(tmp_path)
    record = RunCheckpointRecord(
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        result_protocol="result-shard/v1",
    )
    create_run_checkpoint(checkpoint, record=record)
    with pytest.raises(ConfigurationError, match="old checkpoint"):
        _CheckpointActorImpl(str(checkpoint), "run", 16_000_000, "completion-v2")
    files = ResultShardFiles(checkpoint, run_id="run")
    descriptor = files.write(
        (result,),
        plan_fingerprint=record.plan_fingerprint,
        source_fingerprint=record.source_fingerprint,
    )

    actor = _CheckpointActorImpl(str(checkpoint), "run", 16_000_000, "result-shard/v1")
    try:
        assert actor.lookup_result_tasks([result.task_id]) == [None]
        actor.commit_result_shard(descriptor.to_dict())
        assert actor.lookup_result_tasks([result.task_id]) == [descriptor.to_dict()]
        assert actor.scan_result_shards() == [descriptor.to_dict()]
        assert actor.scan_result_shards(after_shard_id=descriptor.shard_id) == []
        assert not hasattr(actor, "load_records")
        assert not hasattr(actor, "copy_consistent")
    finally:
        actor.close()


def test_shard_actor_commits_batch_atomically_across_datasets(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    record = RunCheckpointRecord(
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        result_protocol="result-shard/v1",
    )
    create_run_checkpoint(checkpoint, record=record)
    files = ResultShardFiles(checkpoint, run_id="run")
    first, second, conflict = (
        files.write(
            (_result(tmp_path / dataset, task_id=task_id),),
            plan_fingerprint=record.plan_fingerprint,
            source_fingerprint=record.source_fingerprint,
        )
        for dataset, task_id in (("first", "first"), ("second", "second"), ("conflict", "second"))
    )
    proof = {
        "schema_version": "sqlite-publication-inputs/v2",
        "files": {"governance/index": "0:" + "c" * 32},
    }
    actor = _CheckpointActorImpl(str(checkpoint), "run", 16_000_000, record.result_protocol)
    try:
        with pytest.raises(ValueError, match=r"1\.\.16 descriptors"):
            actor.commit_result_shards([])
        with pytest.raises(ValueError, match=r"1\.\.16 descriptors"):
            actor.commit_result_shards([first.to_dict()] * 17)
        actor.commit_result_shard(second.to_dict())
        with pytest.raises(DataInvariantError, match="Task commit differs from shard coverage"):
            actor.commit_result_shards([first.to_dict(), conflict.to_dict()], {"first": proof})
        assert actor.lookup_task_commits(["first", "second"]) == [
            None,
            {"descriptor": second.to_dict(), "local_inputs": None},
        ]
        assert actor.scan_result_shards() == [second.to_dict()]
        with pytest.raises(DataInvariantError, match="repeats a Task"):
            actor.commit_result_shards([first.to_dict(), first.to_dict()])
        with pytest.raises(DataInvariantError, match="unknown Task"):
            actor.commit_result_shards([first.to_dict()], {"second": proof})

        batch = [first.to_dict(), second.to_dict()]
        actor.commit_result_shards(batch, {"first": proof})
        actor.commit_result_shards(batch)
        assert actor.lookup_task_commits(["first", "second"]) == [
            {"descriptor": first.to_dict(), "local_inputs": proof},
            {"descriptor": second.to_dict(), "local_inputs": None},
        ]
        assert actor.lookup_result_tasks(["first", "second"]) == batch
    finally:
        actor.close()


def test_competing_result_shard_batches_expose_only_committed_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint"
    plan, source = "a" * 64, "b" * 64
    files = ResultShardFiles(checkpoint, run_id="run")
    first, second, third, conflict = (
        files.write(
            (_result(tmp_path / dataset, task_id=task_id),),
            plan_fingerprint=plan,
            source_fingerprint=source,
        )
        for dataset, task_id in (("one", "a"), ("two", "b"), ("three", "c"), ("four", "b"))
    )
    first_written = Event()
    competing_prepared = Event()
    release_transaction = Event()
    with ResultShardCommitStore(
        checkpoint,
        run_id="run",
        plan_fingerprint=plan,
        source_fingerprint=source,
        map_size=16_000_000,
    ) as store:
        write_commit = store._write_commit
        prepare_commit = store._prepare_commit

        def hold_first_write(transaction, descriptor, *args):
            write_commit(transaction, descriptor, *args)
            if descriptor == first:
                first_written.set()
                assert release_transaction.wait(5)

        def observe_competing_batch(descriptor, *args):
            prepared = prepare_commit(descriptor, *args)
            if descriptor == conflict:
                competing_prepared.set()
            return prepared

        monkeypatch.setattr(store, "_write_commit", hold_first_write)
        monkeypatch.setattr(store, "_prepare_commit", observe_competing_batch)
        with ThreadPoolExecutor(max_workers=2) as pool:
            winning = pool.submit(store.commit_many, (first, second))
            try:
                assert first_written.wait(5)
                competing = pool.submit(store.commit_many, (third, conflict))
                assert competing_prepared.wait(5)
                assert not competing.done()
                assert store.lookup_many(("a", "b", "c")) == (None, None, None)
            finally:
                release_transaction.set()
            winning.result(timeout=5)
            with pytest.raises(DataInvariantError, match="Task commit differs from shard coverage"):
                competing.result(timeout=5)
        assert store.lookup_many(("a", "b", "c")) == (first, second, None)


def test_shared_row_context_keeps_canonical_identity_and_public_copies(tmp_path: Path) -> None:
    base = _result(tmp_path)
    schema = GovernanceSchemaDescriptor(
        tuple(
            GovernanceOutputDescriptor(
                0,
                "tag",
                GovernanceOutputSource.ATTRIBUTE,
                f"field-{index}",
                f"field_{index}",
                GovernanceOutputType.INT64,
            )
            for index in range(100)
        )
    )
    identity = replace(base.rows[0].identity, governance_schema_digest=schema.digest)
    rows = []
    for index in range(3):
        source = SourceRef("lerobot_v21", base.dataset_uri, str(index), index)
        rows.append(
            GovernanceRow.create(
                identity,
                episode_uid=EpisodeRef.from_source(source).episode_uid,
                source_ref=source,
                episode_state=GovernanceEpisodeState.ACTIVE,
                schema_descriptor=schema,
                task_names=('中文 "task"',),
                output_values={f"field_{column}": index + column for column in range(100)},
            )
        )
    result = replace(base, rows=tuple(rows))
    public = result.to_dict()
    encoded = json.dumps(
        public, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    actual, size = encode_task_result_identity(result)
    assert actual.digest == hashlib.sha256(encoded).hexdigest()
    assert size == len(encoded)
    assert public["rows"][0]["identity"] is not public["rows"][1]["identity"]
    assert public["rows"][0]["governance_schema"] is not public["rows"][1]["governance_schema"]
    public["rows"][0]["identity"]["run_id"] = "mutated"
    assert public["rows"][1]["identity"]["run_id"] == "run"
    assert result.rows[0].identity.run_id == "run"
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write(
        (result,),
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        task_identities=(actual,),
    )
    assert tuple(files.iter_results(descriptor)) == (result,)


@pytest.mark.parametrize("large_string", [False, True])
def test_workspace_estimate_counts_expanded_dictionary_values(tmp_path, large_string):
    from recipe.govern.pipeline.result_processing import ResultMemoryEstimator

    base = _result(tmp_path)
    schema = GovernanceSchemaDescriptor(
        tuple(
            GovernanceOutputDescriptor(
                0,
                "stress",
                GovernanceOutputSource.ATTRIBUTE,
                f"col_{i}",
                f"col_{i}",
                GovernanceOutputType.STRING if large_string else GovernanceOutputType.INT64,
            )
            for i in range(1 if large_string else 100)
        )
    )
    identity = replace(base.rows[0].identity, governance_schema_digest=schema.digest)
    values = {c.physical_name: "x" * 65536 if large_string else 42 for c in schema.outputs}
    rows = []
    for i in range(184):
        source = replace(base.rows[0].source_ref, episode_key=str(i), source_order=i)
        rows.append(
            GovernanceRow.create(
                identity,
                episode_uid=EpisodeRef.from_source(source).episode_uid,
                source_ref=source,
                episode_state=GovernanceEpisodeState.ACTIVE,
                schema_descriptor=schema,
                output_values=values,
            )
        )
    result = replace(base, rows=tuple(rows))
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    decoded = next(files.iter_results(descriptor))
    assert decoded.rows[0].schema_descriptor is decoded.rows[-1].schema_descriptor
    assert decoded.rows[0].identity is decoded.rows[-1].identity
    assert (
        encode_task_result_identity(decoded)[0].digest
        == hashlib.sha256(
            json.dumps(
                result.to_dict(),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    )
    measured = ResultMemoryEstimator().measure(decoded)
    required = measured.raw_bytes + 3 * measured.encoded_hint_bytes
    import pyarrow.parquet as pq

    group = pq.ParquetFile(files.root / descriptor.relative_path).metadata.row_group(0)
    old_estimate = group.total_byte_size * 32 + group.num_rows * 65536
    assert old_estimate < required
    assert files.estimate_task_workspace(descriptor, result.task_id) >= required
    assert decoded == result


@pytest.mark.parametrize("changed_context", ["schema_type", "schema_fields", "identity"])
def test_reused_context_still_validates_changed_values(tmp_path, changed_context):
    from recipe.govern.checkpoint.result_shards import _ResultRowDecoder
    from recipe.govern.governance.errors import GovernanceSchemaError

    base = _result(tmp_path)
    schema = GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                0,
                "tag",
                GovernanceOutputSource.ATTRIBUTE,
                "value",
                "value",
                GovernanceOutputType.INT64,
            ),
        )
    )
    row = replace(
        base.rows[0],
        identity=replace(base.rows[0].identity, governance_schema_digest=schema.digest),
        schema_descriptor=schema,
        output_values=(("value", 1),),
    )

    def record():
        return {
            "governance": row.to_dict(),
            "derivations": [],
            "dataset_outputs": [],
            "aggregate_episode": None,
        }

    decoder = _ResultRowDecoder()
    assert decoder.decode(record())[1] == row
    bad = record()
    if changed_context == "schema_type":
        # Python dict equality would incorrectly accept False as the cached 0.
        bad["governance"]["governance_schema"]["outputs"][0]["stage_index"] = False
    elif changed_context == "schema_fields":
        bad["governance"]["governance_schema"]["outputs"][0]["unknown"] = "x"
    else:
        bad["governance"]["identity"]["run_id"] = "different-run"
    with pytest.raises(GovernanceSchemaError):
        decoder.decode(bad)
    assert decoder.decode(record())[1] == row


@pytest.mark.parametrize("corruption", ["row_uid", "schema_digest", "identity"])
def test_arrow_shared_context_validates_every_row_and_changed_context(tmp_path, corruption):
    import pyarrow as pa

    from recipe.govern.checkpoint.result_shards import _arrow_value, _ResultRowDecoder
    from recipe.govern.governance.errors import GovernanceSchemaError

    row = _result(tmp_path).rows[0]
    records = [
        {
            "governance": row.to_dict(),
            "derivations": [],
            "dataset_outputs": [],
            "aggregate_episode": None,
        }
        for _ in range(2)
    ]
    bad = records[1]["governance"]
    if corruption == "row_uid":
        bad["episode_uid"] = "wrong"
    elif corruption == "schema_digest":
        bad["governance_schema"]["digest"] = "f" * 64
    else:
        bad["identity"]["run_id"] = "different-run"
    batch = pa.RecordBatch.from_pylist(_arrow_value(records))
    with pytest.raises(GovernanceSchemaError):
        list(_ResultRowDecoder().decode_batch(batch))


def test_arrow_varying_valid_context_preserves_each_identity(tmp_path):
    import pyarrow as pa

    from recipe.govern.checkpoint.result_shards import _arrow_value, _ResultRowDecoder

    row = _result(tmp_path).rows[0]
    other = replace(row, identity=replace(row.identity, run_id="other-run"))
    records = [
        {
            "governance": item.to_dict(),
            "derivations": [],
            "dataset_outputs": [],
            "aggregate_episode": None,
        }
        for item in (row, other)
    ]
    batch = pa.RecordBatch.from_pylist(_arrow_value(records))
    assert [item for _, item in _ResultRowDecoder().decode_batch(batch)] == [row, other]


@pytest.mark.parametrize("row_count", [1, 3])
def test_task_digest_stream_matches_canonical_bytes_for_single_and_repeated_rows(
    tmp_path, row_count
):
    base = _result(tmp_path)
    result = replace(base, rows=base.rows * row_count)
    canonical = json.dumps(
        result.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    identity, size = encode_task_result_identity(result)
    assert identity.digest == hashlib.sha256(canonical).hexdigest()
    assert size == len(canonical)


@pytest.mark.parametrize("precomputed", [False, True])
def test_memory_encoding_matches_disk_shard_and_replays(tmp_path, monkeypatch, precomputed):
    result = _result(tmp_path)
    identities = (encode_task_result_identity(result)[0],) if precomputed else None
    files = ResultShardFiles(tmp_path / "old", run_id="run")
    expected = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    original = (files.root / expected.relative_path).read_bytes()
    with monkeypatch.context() as patch:
        import tempfile

        patch.setattr(
            tempfile, "mkstemp", lambda *a, **k: pytest.fail("memory encoder created file")
        )
        descriptor, payload = encode_result_shard(
            (result,),
            run_id="run",
            plan_fingerprint="a" * 64,
            source_fingerprint="b" * 64,
            max_bytes=len(original),
            task_identities=identities,
        )
    assert descriptor == expected
    assert payload == original
    restored = ResultShardFiles(tmp_path / "head", run_id="run")
    restored.import_blocks(descriptor, (payload[:7], payload[7:]))
    assert tuple(restored.iter_results(descriptor)) == (result,)
    with pytest.raises(DataInvariantError, match="buffer budget"):
        encode_result_shard(
            (result,),
            run_id="run",
            plan_fingerprint="a" * 64,
            source_fingerprint="b" * 64,
            max_bytes=len(original) - 1,
        )


def test_bounded_checkpoint_buffer_rejects_write_before_growing():
    from recipe.govern.checkpoint.result_shards import _BoundedResultBuffer

    with _BoundedResultBuffer(4) as buffer:
        assert buffer.write(b"123") == 3
        with pytest.raises(DataInvariantError, match="buffer budget"):
            buffer.write(b"45")
        assert buffer.getvalue() == b"123"


def test_sql_capability_invalidation_is_task_scoped_for_shared_shard(tmp_path: Path) -> None:
    first = _result(tmp_path / "first", task_id="task-first")
    second = _result(tmp_path / "second", task_id="task-second")
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write(
        (first, second), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    proof = {
        "schema_version": "sqlite-publication-inputs/v2",
        "files": {"governance/index": "0:" + "c" * 32},
    }
    with ResultShardCommitStore(
        tmp_path / "checkpoint",
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        map_size=16_000_000,
    ) as store:
        store.commit(descriptor, local_inputs={first.task_id: proof, second.task_id: proof})
        assert store.has_input_bindings()
        store.invalidate_inputs((first.task_id,))
        assert store.lookup_local_inputs((first.task_id, second.task_id)) == (None, proof)
        store.invalidate_inputs((first.task_id,), recompute=True)
        # Re-registering a sibling must never resurrect a revoked Task in the same old shard.
        store.commit(descriptor, local_inputs={second.task_id: proof}, task_ids=(second.task_id,))
        assert store.lookup_many((first.task_id, second.task_id), validate_files=False) == (
            None,
            descriptor,
        )
        assert store.lookup_local_inputs((first.task_id, second.task_id)) == (None, proof)
        assert (files.root / descriptor.relative_path).is_file()


def test_actor_metadata_lookup_does_not_read_checkpoint_files(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "checkpoint"
    record = RunCheckpointRecord(
        run_id="run",
        plan_fingerprint="a" * 64,
        source_fingerprint="b" * 64,
        result_protocol="result-shard/v1",
    )
    create_run_checkpoint(checkpoint, record=record)
    actor = _CheckpointActorImpl(str(checkpoint), "run", 16_000_000, "result-shard/v1")
    try:
        result = _result(tmp_path)
        files = ResultShardFiles(checkpoint, run_id="run")
        descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
        proof = {
            "schema_version": "sqlite-publication-inputs/v2",
            "files": {"governance/index": "0:" + "c" * 32},
        }
        actor.commit_result_shard(descriptor.to_dict(), {result.task_id: proof})
        (files.root / descriptor.relative_path).unlink()
        assert actor.lookup_task_commits([result.task_id, "absent"]) == [
            {"descriptor": descriptor.to_dict(), "local_inputs": proof},
            None,
        ]
        with pytest.raises(FileNotFoundError):
            actor.lookup_result_tasks([result.task_id])
    finally:
        actor.close()


@pytest.mark.parametrize("remove_lock", [False, True])
@pytest.mark.parametrize("via_actor", [False, True])
def test_initialized_commit_database_cannot_be_silently_recreated(
    tmp_path: Path, remove_lock: bool, via_actor: bool
) -> None:
    checkpoint = tmp_path / "checkpoint"
    create_run_checkpoint(
        checkpoint,
        record=RunCheckpointRecord(
            run_id="run",
            plan_fingerprint="a" * 64,
            source_fingerprint="b" * 64,
            result_protocol="result-shard/v1",
        ),
    )

    def open_store():
        if via_actor:
            return _CheckpointActorImpl(str(checkpoint), "run", 16_000_000, "result-shard/v1")
        return ResultShardCommitStore(
            checkpoint,
            run_id="run",
            plan_fingerprint="a" * 64,
            source_fingerprint="b" * 64,
            map_size=16_000_000,
        )

    store = open_store()
    result = _result(tmp_path)
    descriptor = ResultShardFiles(checkpoint, run_id="run").write(
        (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    if via_actor:
        store.commit_result_shard(descriptor.to_dict())
    else:
        store.commit(descriptor)
    store.close()
    database = checkpoint / "run/checkpoint.mdb"
    assert database.with_name("checkpoint.mdb.initialized").read_bytes() == b"result-shard/v1\n"
    database.unlink()
    if remove_lock:
        database.with_name("checkpoint.mdb-lock").unlink()
    with pytest.raises(FileNotFoundError, match="required Task commit database"):
        open_store()
    assert not database.exists()


def test_existing_legacy_database_gains_initialization_marker(tmp_path: Path) -> None:
    arguments = dict(
        run_id="run", plan_fingerprint="a" * 64, source_fingerprint="b" * 64, map_size=16_000_000
    )
    checkpoint = tmp_path / "checkpoint"
    with ResultShardCommitStore(checkpoint, **arguments) as store:
        path = store.path
    marker = path.with_name("checkpoint.mdb.initialized")
    marker.unlink()
    with ResultShardCommitStore(checkpoint, **arguments):
        assert marker.is_file()


def test_verified_recomputed_bytes_can_replace_corrupt_content_addressed_shard(
    tmp_path: Path,
) -> None:
    result = _result(tmp_path)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    path = files.root / descriptor.relative_path
    valid = path.read_bytes()
    path.write_bytes(b"corrupt content at expected immutable key")
    files.import_blocks(descriptor, (valid,))
    assert tuple(files.iter_results(descriptor)) == (result,)
    path.write_bytes(b"corrupt again")
    assert (
        files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64) == descriptor
    )
    assert tuple(files.iter_results(descriptor)) == (result,)


def test_driver_file_validation_retains_only_the_latest_shard_identity(tmp_path):
    from dataclasses import replace

    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    base = files.write((_result(tmp_path),), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    for index in range(2048):
        payload = str(index).encode()
        digest = hashlib.sha256(payload).hexdigest()
        relative_path = f"results/{digest}.parquet"
        (files.root / relative_path).write_bytes(payload)
        files.validate(
            replace(base, shard_id=digest, relative_path=relative_path, size_bytes=len(payload))
        )
        assert len(files._validated_files) == 1
    assert tuple(files._validated_files) == (digest,)


def test_driver_shared_shard_hash_is_reused_and_eviction_or_change_rechecks(tmp_path, monkeypatch):
    import os

    import recipe.govern.checkpoint.result_shards as module

    checkpoint = tmp_path / "checkpoint"
    writer = ResultShardFiles(checkpoint, run_id="run")
    results = tuple(_result(tmp_path / str(i), task_id=f"task-{i}") for i in range(64))
    shared = writer.write(results, plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    other = writer.write(
        (_result(tmp_path / "other"),), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
    )
    files = ResultShardFiles(checkpoint, run_id="run")
    hashes = []
    original = module._sha256_file
    monkeypatch.setattr(module, "_sha256_file", lambda path: hashes.append(path) or original(path))

    for result in results:
        files.estimate_task_workspace(shared, result.task_id)
    assert len(hashes) == 1
    files.validate(other)
    files.validate(shared)
    assert len(hashes) == 3, "an evicted identity must be verified again"

    path = files.root / shared.relative_path
    stat = path.stat()
    payload = path.read_bytes()
    path.write_bytes(payload[:-1] + bytes((payload[-1] ^ 1,)))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    with pytest.raises(DataInvariantError, match="SHA-256"):
        files.validate(shared)
    assert len(hashes) == 4
    path.unlink()
    with pytest.raises(FileNotFoundError):
        files.validate(shared)


def test_explicit_decoder_cache_evicts_and_rechecks_shards(tmp_path, monkeypatch):
    import recipe.govern.checkpoint.result_shards as module

    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptors = [
        files.write(
            (_result(tmp_path / str(i)),), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
        )
        for i in range(5)
    ]
    hashes = []
    original = module._sha256_file
    monkeypatch.setattr(module, "_sha256_file", lambda path: hashes.append(path) or original(path))
    files.set_validation_cache_limit(3)
    for descriptor in descriptors:
        files.validate(descriptor)
        assert len(files._validated_files) <= 3
    assert len(hashes) == 5
    files.validate(descriptors[-1])
    assert len(hashes) == 5
    files.validate(descriptors[0])
    assert len(hashes) == 6
    files.set_validation_cache_limit(0)
    assert not files._validated_files


def _shared_case(tmp_path):
    from recipe.common.core.tasks import EpisodeRefTask
    from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
    from recipe.govern.pipeline.task_plan_store import TaskPlanStore

    results = [_result(tmp_path / name) for name in ("dataset-a", "dataset-b")]
    tasks = [
        EpisodeRefTask.from_refs((EpisodeRef.from_source(item.rows[0].source_ref),))
        for item in results
    ]
    results = [
        replace(item, task_id=task.task_id) for item, task in zip(results, tasks, strict=True)
    ]
    manifests = tuple(
        sorted(
            (
                DatasetManifest(
                    "lerobot_v21",
                    result.dataset_uri,
                    f"{result.dataset_uri}/episodes.jsonl",
                    expected_episode_count=1,
                )
                for result in results
            ),
            key=lambda item: item.dataset_id,
        )
    )
    by_dataset = {
        result.rows[0].identity.dataset_id: task
        for result, task in zip(results, tasks, strict=True)
    }

    class Input:
        source_identity = "a" * 64

        def __init__(self):
            self.manifests = manifests

        def iter_dataset_tasks(self, manifest):
            yield by_dataset[manifest.dataset_id]

    root = tmp_path / "frozen-plan"
    source = TaskPlanStore(root).prepare(Input(), memory_budget_bytes=0, force_spill=True).source
    bindings = [
        DatasetCheckpointBinding(
            dataset_id=result.rows[0].identity.dataset_id,
            plan_fingerprint=plan * 64,
            source_fingerprint=src * 64,
            frozen_plan_root=str(root),
            frozen_plan_fingerprint=source.collection.plan_fingerprint,
            task_count=1,
            episode_count=1,
        )
        for result, plan, src in zip(results, ("a", "c"), ("b", "d"), strict=True)
    ]
    results = [
        replace(
            result,
            rows=tuple(
                replace(
                    row,
                    identity=replace(
                        row.identity, governance_plan_fingerprint=binding.plan_fingerprint
                    ),
                )
                for row in result.rows
            ),
        )
        for result, binding in zip(results, bindings, strict=True)
    ]
    proofs = []
    for binding in bindings:
        manifest = next(item for item in manifests if item.dataset_id == binding.dataset_id)
        task_id, path, offset, length, _ = next(source.iter_task_locations(manifest))
        proofs.append(
            {
                task_id: {
                    "dataset_id": binding.dataset_id,
                    "binding_digest": binding.digest,
                    "path": path,
                    "offset": offset,
                    "length": length,
                }
            }
        )
    return results, bindings, proofs


def _shared_store(root):
    return ResultShardCommitStore(
        root,
        run_id="run",
        plan_fingerprint="e" * 64,
        source_fingerprint="f" * 64,
        map_size=16_000_000,
        shared_datasets=True,
    )


def test_shared_checkpoint_binds_two_datasets_and_keeps_published_independent(tmp_path):
    from recipe.govern.checkpoint.result_shards import iter_result_shards_from_copy

    results, bindings, proofs = _shared_case(tmp_path)
    root = tmp_path / "checkpoint"
    with _shared_store(root) as store:
        descriptors = [
            store.files.write(
                (result,),
                plan_fingerprint=binding.plan_fingerprint,
                source_fingerprint=binding.source_fingerprint,
            )
            for result, binding in zip(results, bindings, strict=True)
        ]
        for binding in bindings:
            store.register_dataset_binding(binding)
            store.register_dataset_binding(binding)
            assert store.get_dataset_binding(binding.dataset_id) == binding
        with pytest.raises(DataInvariantError, match="binding conflicts"):
            store.register_dataset_binding(replace(bindings[0], plan_fingerprint="d" * 64))
        store.commit(descriptors[0], task_bindings=proofs[0])
        store.record_dataset_output(bindings[0].dataset_id, bindings[0].digest, {"output": "A"})
        assert store.get_dataset_output(bindings[0].dataset_id) == {"output": "A"}
        with pytest.raises(DataInvariantError, match="output conflicts"):
            store.record_dataset_output(
                bindings[0].dataset_id, bindings[0].digest, {"output": "other"}
            )
        store.mark_dataset_published(bindings[0].dataset_id, bindings[0].digest, "a" * 64)
        store.commit(descriptors[1], task_bindings=proofs[1])
        assert store.lookup_many([item.task_id for item in results]) == tuple(descriptors)
        assert set(store.iter_shards()) == set(descriptors)
        snapshot = tmp_path / "snapshot.mdb"
        store._environment.copy(str(snapshot), compact=True)
        damaged = store.files.root / descriptors[0].relative_path
        damaged.write_bytes(damaged.read_bytes() + b"damaged")
        with pytest.raises(DataInvariantError, match="refusing revocation"):
            store.lookup_many((results[0].task_id,))
        assert store.lookup_many((results[1].task_id,)) == (descriptors[1],)
        assert store.lookup_many((results[0].task_id,), validate_files=False) == (descriptors[0],)
        with pytest.raises(DataInvariantError, match="cannot be recomputed"):
            store.invalidate_inputs((results[0].task_id,), recompute=True)
    assert set(iter_result_shards_from_copy(snapshot)) == set(descriptors)
    with _shared_store(root) as reopened:
        assert reopened.get_dataset_publication(bindings[0].dataset_id) == {
            "binding_digest": bindings[0].digest,
            "completion_digest": "a" * 64,
        }
    with pytest.raises(DataInvariantError, match="layout differs"):
        ResultShardCommitStore(
            root,
            run_id="run",
            plan_fingerprint="e" * 64,
            source_fingerprint="f" * 64,
            map_size=16_000_000,
        )


def test_shared_checkpoint_requires_frozen_task_proof_and_rejects_cross_dataset(tmp_path):
    results, bindings, proofs = _shared_case(tmp_path)
    with _shared_store(tmp_path / "checkpoint") as store:
        for binding in bindings:
            store.register_dataset_binding(binding)
        descriptor = store.files.write(
            (results[0],),
            plan_fingerprint=bindings[0].plan_fingerprint,
            source_fingerprint=bindings[0].source_fingerprint,
        )
        with pytest.raises(DataInvariantError, match="each selected Task binding"):
            store.commit(descriptor)
        with pytest.raises(DataInvariantError, match="binding is invalid"):
            store.commit(
                descriptor, task_bindings={results[0].task_id: next(iter(proofs[1].values()))}
            )
        forged = store.files.write(
            (replace(results[1], task_id=results[0].task_id),),
            plan_fingerprint=bindings[1].plan_fingerprint,
            source_fingerprint=bindings[1].source_fingerprint,
        )
        with pytest.raises(DataInvariantError, match="frozen plan"):
            store.commit(forged, task_bindings={results[0].task_id: next(iter(proofs[1].values()))})
        assert store.lookup_many((results[0].task_id,)) == (None,)
        store.commit(descriptor, task_bindings=proofs[0])
        assert store.lookup_many((results[0].task_id,)) == (descriptor,)


@pytest.mark.parametrize(
    ("field", "value"),
    [("governance_plan_fingerprint", "9" * 64), ("run_id", "stale-run")],
)
def test_shared_checkpoint_rejects_correct_task_with_stale_writer_identity(tmp_path, field, value):
    results, bindings, proofs = _shared_case(tmp_path)
    original = results[0]
    stale = replace(
        original,
        rows=tuple(
            replace(row, identity=replace(row.identity, **{field: value})) for row in original.rows
        ),
    )
    with _shared_store(tmp_path / "checkpoint") as store:
        store.register_dataset_binding(bindings[0])
        descriptor = store.files.write(
            (stale,),
            plan_fingerprint=bindings[0].plan_fingerprint,
            source_fingerprint=bindings[0].source_fingerprint,
        )
        with pytest.raises(DataInvariantError, match="Writer identity differs"):
            store.commit(descriptor, task_bindings=proofs[0])
        assert store.lookup_many((original.task_id,)) == (None,)
        assert tuple(store.iter_shards()) == ()
        current = store.files.write(
            (original,),
            plan_fingerprint=bindings[0].plan_fingerprint,
            source_fingerprint=bindings[0].source_fingerprint,
        )
        store.commit(current, task_bindings=proofs[0])
        assert store.lookup_many((original.task_id,)) == (current,)


@pytest.mark.parametrize("reader", ["lookup", "inputs", "scan", "invalidate", "copy"])
def test_shared_checkpoint_all_read_paths_validate_binding_reference(tmp_path, reader):
    from recipe.govern.checkpoint.result_shards import iter_result_shards_from_copy

    results, bindings, proofs = _shared_case(tmp_path)
    snapshot = tmp_path / "snapshot.mdb"
    with _shared_store(tmp_path / "checkpoint") as store:
        store.register_dataset_binding(bindings[0])
        descriptor = store.files.write(
            (results[0],),
            plan_fingerprint=bindings[0].plan_fingerprint,
            source_fingerprint=bindings[0].source_fingerprint,
        )
        store.commit(descriptor, task_bindings=proofs[0])
        with store._environment.begin(write=True) as transaction:
            key = results[0].task_id.encode()
            identity = json.loads(transaction.get(key, db=store._tasks))
            identity["binding_digest"] = "a" * 64
            transaction.put(key, json.dumps(identity).encode(), db=store._tasks)
        store._environment.copy(str(snapshot), compact=True)
        if reader != "copy":
            with pytest.raises(DataInvariantError, match="binding reference differs"):
                if reader == "lookup":
                    store.lookup_many((results[0].task_id,), validate_files=False)
                elif reader == "inputs":
                    store.lookup_local_inputs((results[0].task_id,))
                elif reader == "scan":
                    tuple(store.iter_shards())
                else:
                    store.invalidate_inputs((results[0].task_id,))
    if reader == "copy":
        with pytest.raises(DataInvariantError, match="Task binding differs"):
            tuple(iter_result_shards_from_copy(snapshot))


def test_shared_actor_delegates_binding_output_and_publication(tmp_path):
    results, bindings, proofs = _shared_case(tmp_path)
    root = tmp_path / "checkpoint"
    create_run_checkpoint(root, record=RunCheckpointRecord("run", "e" * 64, "f" * 64))
    actor = _CheckpointActorImpl(str(root), "run", 16_000_000, "result-shard/v1", True)
    try:
        actor.register_dataset_binding(bindings[0].to_dict())
        assert actor.get_dataset_binding(bindings[0].dataset_id) == bindings[0].to_dict()
        descriptor = ResultShardFiles(root, run_id="run").write(
            (results[0],),
            plan_fingerprint=bindings[0].plan_fingerprint,
            source_fingerprint=bindings[0].source_fingerprint,
        )
        actor.commit_result_shard(descriptor.to_dict(), task_bindings=proofs[0])
        actor.record_dataset_output(bindings[0].dataset_id, bindings[0].digest, {"A": True})
        assert actor.get_dataset_output(bindings[0].dataset_id) == {"A": True}
        actor.mark_dataset_published(bindings[0].dataset_id, bindings[0].digest, "c" * 64)
        assert (
            actor.get_dataset_publication(bindings[0].dataset_id)["completion_digest"] == "c" * 64
        )
        assert actor.lookup_result_tasks([results[0].task_id]) == [descriptor.to_dict()]
    finally:
        actor.close()
