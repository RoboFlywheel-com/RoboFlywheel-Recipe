from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import pytest
from pyarrow import parquet
from tests.lerobot_test_data import write_lerobot_dataset
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import (
    DataInvariantError,
    DatasetManifest,
    DatasetTaskPlan,
    Episode,
    EpisodeRef,
    EpisodeRefTask,
    EpisodeTask,
    SourceRef,
)
from recipe.common.storage import (
    OssArtifactStore,
    OutputKind,
    OutputRouter,
    PosixArtifactStore,
    StorageNotFoundError,
    StorageScope,
    StoreSet,
)
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.governance import GovernancePublisher
from recipe.govern.governance.frame_detection_publication import (
    FrameDetectionPublisher,
    FrameDetectionSpool,
    task_detection_key,
)
from recipe.govern.governance.frame_detections import (
    METRICS,
    block_key,
    decode_block,
    encode_block,
    is_frame_detection_operator,
    load_frame_index,
    read_frame_hit,
    record_from_facts,
    validate_index,
)
from recipe.govern.stages.operators._frame_detections import frame_bitmap
from recipe.govern.stages.operators.action_trajectory_quality import (
    ActionTrajectoryQualityOperator,
)
from recipe.govern.stages.operators.episode_format_validation import (
    EpisodeFormatValidationOperator,
)
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers.governance import (
    GovernanceCollectionWriteResult,
    GovernanceFinalizationError,
    GovernanceFinalizationSession,
    GovernanceSidecarWriter,
)


def _record(uid: str, order: int) -> dict[str, object]:
    return record_from_facts(
        uid,
        order,
        {
            "pipeline.0.video_quality": {
                "streams": [
                    {
                        "stream": "front",
                        "success": True,
                        "frame_count": 10,
                        "black_frames": frame_bitmap(10, [2, 9]),
                        "frozen_frames": frame_bitmap(10, [8]),
                    },
                    {"stream": "wrist", "success": False},
                ]
            },
            "pipeline.1.action_trajectory_quality": {
                "success": True,
                "frame_count": 3,
                "sudden_change_frames": frame_bitmap(3, [1]),
                "extreme_value_frames": frame_bitmap(3, [2]),
                "static_frames": frame_bitmap(3, [0]),
            },
        },
    )


def test_failed_episode_without_quality_findings_reaches_governance(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_lerobot_dataset(dataset, episode_count=2)
    bad_path = dataset / "data/chunk-000/episode_000000.parquet"
    parquet.write_table(parquet.read_table(bad_path).slice(0, 0), bad_path)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    writer = GovernanceSidecarWriter()
    writer.frame_detections_enabled = True
    writer.prepare((plan,), run_id="episode-skip", governance_plan_fingerprint="a" * 64)

    bad_task = reader.read_episode_task(plan.tasks[0])
    EpisodeFormatValidationOperator().process(bad_task)
    ActionTrajectoryQualityOperator().process(bad_task)
    bad_result = writer.process(bad_task)
    row = bad_result.rows[0]
    assert row.episode_state.value == "failed"
    assert row.error is not None
    assert "index declares 3, Parquet contains 0" in row.error.message
    assert [(record.stage_name, record.outcome.value) for record in row.records] == [
        ("episode_format_validation", "failed"),
        ("action_trajectory_quality", "skipped"),
    ]
    assert bad_result.frame_detections == ((row.episode_uid, {}),)

    failed_quality_task = reader.read_episode_task(plan.tasks[0])
    ActionTrajectoryQualityOperator().process(failed_quality_task)
    quality_row = writer.process(failed_quality_task).rows[0]
    assert quality_row.episode_state.value == "failed"
    assert quality_row.error is not None
    assert quality_row.error.stage_name == "action_trajectory_quality"
    assert "index declares 3, Parquet contains 0" in quality_row.error.message

    good_task = reader.read_episode_task(plan.tasks[1])
    good_episode = good_task.episodes[0]
    good_episode.record_passed("action_trajectory_quality")
    with pytest.raises(DataInvariantError, match="lost quality-frame facts"):
        writer.process(good_task)


def _index(compressed: bytes, raw: bytes, first: str, last: str, count: int) -> dict[str, object]:
    return {
        "schema_version": "1",
        "dataset_id": "dataset_" + "a" * 32,
        "run_id": "qc-run",
        "source_dataset_fingerprint": "b" * 64,
        "governance_plan_fingerprint": "c" * 64,
        "expected_episode_count": count,
        "bit_order": "lsb0",
        "metrics": list(METRICS),
        "governance": {
            "storage_format": "parquet",
            "output_form": "single",
            "key": "meta/roboflywheel/governance/qc-run.parquet",
            "size_bytes": 1,
            "sha256": "d" * 64,
        },
        "blocks": [
            {
                "key": block_key("qc-run", 0),
                "first_episode_uid": first,
                "last_episode_uid": last,
                "episode_count": count,
                "raw_size_bytes": len(raw),
                "size_bytes": len(compressed),
                "sha256": hashlib.sha256(compressed).hexdigest(),
            }
        ],
    }


def test_binary_codec_and_direct_query_keep_independent_frame_ranges(tmp_path: Path) -> None:
    first, last = "ep_" + "1" * 32, "ep_" + "2" * 32
    records = (_record(last, 1), _record(first, 0))
    raw = encode_block(records)
    assert raw == encode_block(reversed(records))
    assert decode_block(raw)[0]["episode_uid"] == first
    assert decode_block(raw)[0]["streams"]["front"]["black_frames"] == "BAI="

    root = tmp_path / "dataset"
    path = root / block_key("qc-run", 0)
    path.parent.mkdir(parents=True)
    compressed = zlib.compress(raw)
    path.write_bytes(compressed)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    index = _index(compressed, raw, first, last, 2)
    uri = root.resolve().as_uri()

    assert read_frame_hit(index, first, "front", 2, "video.black", store, uri) is True
    assert read_frame_hit(index, first, "front", 9, "video.black", store, uri) is True
    assert read_frame_hit(index, first, "front", 8, "video.frozen", store, uri) is True
    assert read_frame_hit(index, first, "front", 0, "video.black", store, uri) is False
    assert read_frame_hit(index, first, "wrist", 0, "video.black", store, uri) is None
    assert read_frame_hit(index, first, "absent", 0, "video.black", store, uri) is None
    assert read_frame_hit(index, first, None, 1, "action.sudden_change", store, uri) is True
    assert read_frame_hit(index, first, None, 2, "action.extreme_value", store, uri) is True
    assert read_frame_hit(index, first, None, 0, "action.static", store, uri) is True
    assert read_frame_hit(index, first, None, 1, "action.static", store, uri) is False
    with pytest.raises(ValueError, match="frame_index"):
        read_frame_hit(index, first, None, 3, "action.sudden_change", store, uri)

    path.write_bytes(compressed[:-1] + b"x")
    with pytest.raises(ValueError, match="identity"):
        read_frame_hit(index, first, "front", 0, "video.black", store, uri)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("video_quality", True),
        ("action_trajectory_quality", True),
        ("episode_format_validation", False),
        ("pipeline.0.video_quality", False),
    ],
)
def test_v1_selects_frame_detection_operators_by_registered_name(name: str, expected: bool) -> None:
    assert is_frame_detection_operator(name) is expected


def test_record_rejects_missing_static_bitmap() -> None:
    with pytest.raises(ValueError, match="static_frames"):
        record_from_facts(
            "ep_" + "1" * 32,
            0,
            {
                "pipeline.0.action_trajectory_quality": {
                    "success": True,
                    "frame_count": 2,
                    "sudden_change_frames": "AA==",
                    "extreme_value_frames": "AA==",
                }
            },
        )


def test_codec_rejects_invalid_padding_and_index_overlap() -> None:
    uid = "ep_" + "1" * 32
    record = _record(uid, 0)
    record["streams"]["front"]["black_frames"] = "BAQ="  # bit 10 exceeds ten frames
    with pytest.raises(ValueError, match="padding"):
        encode_block((record,))
    with pytest.raises(ValueError, match="repeated"):
        encode_block((_record(uid, 0), _record(uid, 1)))
    with pytest.raises(ValueError, match="version"):
        decode_block(b"other")

    raw = encode_block((_record(uid, 0),))
    compressed = zlib.compress(raw)
    index = _index(compressed, raw, uid, uid, 1)
    index["blocks"] = [index["blocks"][0], index["blocks"][0]]
    with pytest.raises(ValueError, match="overlap"):
        validate_index(index)

    index["blocks"] = index["blocks"][:1]
    index["governance"]["storage_format"] = "jsonl"
    with pytest.raises(ValueError, match="storage format"):
        validate_index(index)


def test_direct_and_session_finalization_publish_dataset_index(tmp_path: Path) -> None:
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    stores = StoreSet({"root": store})
    router = OutputRouter(stores)
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch#?", router=router)
    for name, use_session in (("direct", False), ("session", True)):
        root = tmp_path / name
        root.mkdir()
        manifest = DatasetManifest(
            "lerobot_v21",
            root.resolve().as_uri(),
            (root / "meta/episodes.jsonl").as_uri(),
            expected_episode_count=1,
        )
        ref = EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, "0", 0))
        writer = GovernanceSidecarWriter()
        writer.frame_detections_enabled = True
        assert writer.supports_prepared_publication
        output_plan = router.compile_for_datasets((manifest.dataset_uri,))
        writer.validate_frame_detection_outputs(output_plan, "qc-test")
        writer.prepare(
            (DatasetTaskPlan(manifest, (EpisodeRefTask.from_refs((ref,)),)),),
            run_id="qc-test",
            governance_plan_fingerprint="a" * 64,
        )
        episode = Episode(ref)
        episode.metadata["frame_count"] = 2
        episode.metadata["fps"] = 30.0
        episode.metadata["operator_results"] = {
            "pipeline.0.action_trajectory_quality": {
                "static_score": 0.5,
                "collision_frames": [0],
                "sudden_change_frames": [1],
                "extreme_value_frames": [0],
                "static_frames": [1],
                "side_reports": [
                    {"static_score": 0.5, "static_frames": [1], "sudden_change_frames": [1]}
                ],
            }
        }
        episode.metadata["_frame_detections"] = {
            "pipeline.0.action_trajectory_quality": {
                "success": True,
                "frame_count": 2,
                "sudden_change_frames": "Ag==",
                "extreme_value_frames": "AA==",
                "static_frames": "AA==",
            }
        }
        result = writer.process(EpisodeTask.from_episodes((episode,)))
        assert "static_frames" not in json.dumps(
            result.aggregate_episodes[0].to_dict(), sort_keys=True
        )
        assert (
            result.aggregate_episodes[0].operator_results["pipeline.0.action_trajectory_quality"][
                "static_score"
            ]
            == 0.5
        )
        assert result.aggregate_episodes[0].operator_results[
            "pipeline.0.action_trajectory_quality"
        ]["sudden_change_frames"] == (1,)
        assert result.frame_detections is not None
        result = writer.commit_task_artifacts(result, output_plan)
        assert result.frame_detections is None
        assert (root / task_detection_key("qc-test", result.task_id)).is_file()
        if use_session:
            files = ResultShardFiles(tmp_path / "checkpoint", run_id="qc-test")
            shard = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
            import pyarrow.parquet as pq

            stored = pq.read_table(files.root / shard.relative_path).to_pylist()[0]
            assert "static_frames" not in stored["aggregate_episode"]["operator_results_json"]
            (result,) = tuple(files.iter_results(shard))
            session = GovernanceFinalizationSession(
                writer, publisher=publisher, output_plan=output_plan
            )
            try:
                session.append(result)
                output = session.finish()
            finally:
                session.close()
        else:
            output = writer.finalize((result,), publisher=publisher, output_plan=output_plan)
        assert output.datasets[0].frame_detection_index_ref is not None
        checkpoint_summary = output.to_checkpoint_dict()
        assert "frame_detection_index_ref" not in json.dumps(checkpoint_summary)
        old_summary = output.to_dict()
        old_summary["datasets"][0]["frame_detection_index_ref"] = {"invalid": True}
        restored_output = writer.restore_published_artifact_refs(
            GovernanceCollectionWriteResult.from_checkpoint_dict(old_summary),
            output_plan,
        )
        assert (
            restored_output.datasets[0].frame_detection_index_ref.identity
            == output.datasets[0].frame_detection_index_ref.identity
        )
        assert (
            GovernanceCollectionWriteResult.from_checkpoint_dict(output.to_dict())
            .datasets[0]
            .frame_detection_index_ref
            is None
        )
        index = load_frame_index(store, manifest.dataset_uri, "qc-test")
        assert read_frame_hit(
            index, ref.episode_uid, None, 1, "action.sudden_change", store, manifest.dataset_uri
        )
        recovered = FrameDetectionPublisher(publisher.scratch_root).recover(
            identity=writer.get_prepared_identity(manifest.dataset_uri),
            governance=output.datasets[0],
            target=output_plan.for_dataset(manifest.dataset_uri).require(OutputKind.GOVERNANCE),
            expected_count=1,
        )
        assert recovered is not None
        with FrameDetectionSpool(tmp_path / f"{name}.sqlite3") as spool:
            spool.append_task(
                EpisodeRefTask.from_refs((ref,)),
                dataset_uri=manifest.dataset_uri,
                target=output_plan.for_dataset(manifest.dataset_uri).require(OutputKind.GOVERNANCE),
                run_id="qc-test",
            )
            assert (
                tuple(spool.iter_records(spool.path, manifest.dataset_uri, 1))[0]["episode_uid"]
                == ref.episode_uid
            )
        (root / block_key("qc-test", 0)).write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="block identity"):
            writer.restore_published_artifact_refs(
                GovernanceCollectionWriteResult.from_checkpoint_dict(checkpoint_summary),
                output_plan,
            )
        with pytest.raises(ValueError, match="block identity"):
            FrameDetectionPublisher(publisher.scratch_root).recover(
                identity=writer.get_prepared_identity(manifest.dataset_uri),
                governance=output.datasets[0],
                target=output_plan.for_dataset(manifest.dataset_uri).require(OutputKind.GOVERNANCE),
                expected_count=1,
            )


def test_zero_episode_dataset_publishes_empty_index(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        root.resolve().as_uri(),
        (root / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=0,
    )
    writer = GovernanceSidecarWriter()
    writer.frame_detections_enabled = True
    writer.prepare(
        (DatasetTaskPlan(manifest, ()),), run_id="qc-empty", governance_plan_fingerprint="a" * 64
    )
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    publisher = GovernancePublisher(StoreSet({"root": store}), scratch_root=tmp_path / "scratch")

    output = writer.finalize((), publisher=publisher)

    assert output.datasets[0].frame_detection_index_ref is not None
    index = load_frame_index(store, manifest.dataset_uri, "qc-empty")
    assert index["expected_episode_count"] == 0
    assert index["blocks"] == []


@pytest.mark.parametrize("index_damage", (None, "missing", "invalid-run-id", "array"))
def test_resume_reuses_complete_frame_index_or_replays_invalid_one(
    tmp_path: Path, index_damage: str | None
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        root.resolve().as_uri(),
        (root / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, "0", 0))
    plan = DatasetTaskPlan(manifest, (EpisodeRefTask.from_refs((ref,)),))
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    publisher = GovernancePublisher(StoreSet({"root": store}), scratch_root=tmp_path / "scratch")

    def prepared_writer() -> GovernanceSidecarWriter:
        writer = GovernanceSidecarWriter()
        writer.frame_detections_enabled = True
        writer.prepare((plan,), run_id="qc-resume", governance_plan_fingerprint="a" * 64)
        return writer

    writer = prepared_writer()
    episode = Episode(ref, metadata={"frame_count": 2, "fps": 30.0})
    episode.metadata["_frame_detections"] = {
        "pipeline.0.action_trajectory_quality": {
            "success": True,
            "frame_count": 2,
            "sudden_change_frames": "Ag==",
            "extreme_value_frames": "AA==",
            "static_frames": "AA==",
        }
    }
    result = writer.process(EpisodeTask.from_episodes((episode,)))
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, reuse_scratch=True
    )
    try:
        session.append(result)
        session.complete_dataset(manifest.dataset_uri)
        session._drain_one()
    finally:
        session.close()
    index_path = root / "meta/roboflywheel/frame-detections/qc-resume/_index.json"
    if index_damage == "missing":
        index_path.unlink()
    elif index_damage == "invalid-run-id":
        document = json.loads(index_path.read_text())
        document["run_id"] = "bad/path"
        index_path.write_text(json.dumps(document))
    elif index_damage == "array":
        index_path.write_text("[]")

    recovered = GovernanceFinalizationSession(
        prepared_writer(), publisher=publisher, project_from_spool=True, reuse_scratch=True
    )
    try:
        assert bool(recovered.settled_dataset_ids) is (index_damage is None)
        if index_damage is not None:
            recovered.append(result)
        output = recovered.finish()
    finally:
        recovered.close()
    assert output.datasets[0].frame_detection_index_ref is not None
    index = load_frame_index(store, manifest.dataset_uri, "qc-resume")
    assert read_frame_hit(
        index, ref.episode_uid, None, 1, "action.sudden_change", store, manifest.dataset_uri
    )


@pytest.mark.parametrize("missing_artifact", (False, True))
def test_resume_restores_frame_detections_for_checkpointed_tasks(
    tmp_path: Path, missing_artifact: bool
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        root.resolve().as_uri(),
        (root / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=2,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, str(order), order))
        for order in range(2)
    )
    tasks = tuple(EpisodeRefTask.from_refs((ref,)) for ref in refs)
    plan = DatasetTaskPlan(manifest, tasks)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    publisher = GovernancePublisher(StoreSet({"root": store}), scratch_root=tmp_path / "scratch")
    output_plan = OutputRouter(StoreSet({"root": store})).compile_for_datasets(
        (manifest.dataset_uri,)
    )

    def prepared_writer() -> GovernanceSidecarWriter:
        writer = GovernanceSidecarWriter()
        writer.frame_detections_enabled = True
        writer.prepare((plan,), run_id="qc-partial-resume", governance_plan_fingerprint="a" * 64)
        return writer

    writer = prepared_writer()
    results = []
    for ref in refs:
        episode = Episode(ref, metadata={"frame_count": 2, "fps": 30.0})
        episode.metadata["_frame_detections"] = {
            "pipeline.0.action_trajectory_quality": {
                "success": True,
                "frame_count": 2,
                "sudden_change_frames": "Ag==",
                "extreme_value_frames": "AA==",
                "static_frames": "AA==",
            }
        }
        results.append(
            writer.commit_task_artifacts(
                writer.process(EpisodeTask.from_episodes((episode,))), output_plan
            )
        )

    first = GovernanceFinalizationSession(
        writer,
        publisher=publisher,
        output_plan=output_plan,
        project_from_spool=True,
        reuse_scratch=True,
        retain_inputs=True,
    )
    try:
        first.append(results[0])
    finally:
        first.close(drain=False)
    if missing_artifact:
        (root / task_detection_key("qc-partial-resume", results[0].task_id)).unlink()

    resumed = GovernanceFinalizationSession(
        prepared_writer(),
        publisher=publisher,
        output_plan=output_plan,
        project_from_spool=True,
        reuse_scratch=True,
        retain_inputs=True,
        frame_detection_tasks=lambda _manifest: iter(tasks),
    )
    try:
        resumed.append(results[1])
        if missing_artifact:
            with pytest.raises(GovernanceFinalizationError) as failure:
                resumed.finish()
            assert isinstance(failure.value.__cause__, StorageNotFoundError)
        else:
            output = resumed.finish()
    finally:
        resumed.close()

    if missing_artifact:
        assert not (
            root / "meta/roboflywheel/frame-detections/qc-partial-resume/_index.json"
        ).exists()
        return

    assert output.datasets[0].frame_detection_index_ref is not None
    index = load_frame_index(store, manifest.dataset_uri, "qc-partial-resume")
    assert index["expected_episode_count"] == 2
    for ref in refs:
        assert read_frame_hit(
            index, ref.episode_uid, None, 1, "action.sudden_change", store, manifest.dataset_uri
        )


def test_restore_checkpointed_frame_task_from_fake_oss(tmp_path: Path) -> None:
    dataset_uri = "oss://bitmap-test/root/dataset"
    manifest = DatasetManifest(
        "lerobot_v21", dataset_uri, f"{dataset_uri}/meta/episodes.jsonl", expected_episode_count=1
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset_uri, "0", 0))
    task = EpisodeRefTask.from_refs((ref,))
    writer = GovernanceSidecarWriter()
    writer.frame_detections_enabled = True
    writer.prepare(
        (DatasetTaskPlan(manifest, (task,)),),
        run_id="qc-oss-resume",
        governance_plan_fingerprint="a" * 64,
    )
    transport = FakeOssTransport()
    store = OssArtifactStore(
        "oss://bitmap-test/root",
        transport=transport,
        write_prefixes=(
            "meta/roboflywheel/governance",
            "meta/roboflywheel/frame-detections",
        ),
        write_prefix_mode="dataset_relative",
    )
    output_plan = OutputRouter(StoreSet({"root": store})).compile_for_datasets((dataset_uri,))
    episode = Episode(ref, metadata={"frame_count": 2, "fps": 30.0})
    episode.metadata["_frame_detections"] = {
        "pipeline.0.action_trajectory_quality": {
            "success": True,
            "frame_count": 2,
            "sudden_change_frames": "Ag==",
            "extreme_value_frames": "AA==",
            "static_frames": "AA==",
        }
    }
    result = writer.process(EpisodeTask.from_episodes((episode,)))
    writer.commit_task_artifacts(result, output_plan)
    target = output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
    with FrameDetectionSpool(tmp_path / "frame-detections.sqlite3") as spool:
        spool.restore_task_if_missing(
            task, dataset_uri=dataset_uri, target=target, run_id="qc-oss-resume"
        )
        opened = len(transport.opened_objects)
        spool.restore_task_if_missing(
            task, dataset_uri=dataset_uri, target=target, run_id="qc-oss-resume"
        )
        assert len(transport.opened_objects) == opened == 1
        assert (
            tuple(spool.iter_records(spool.path, dataset_uri, 1))[0]["episode_uid"]
            == ref.episode_uid
        )


@pytest.mark.parametrize("quality", ["video_quality", "action_trajectory_quality"])
@pytest.mark.parametrize(
    "outcome",
    [
        "passed",
        "failed_before_detection",
        "failed_after_detection",
        "skipped",
        "filtered",
        "upstream_filtered",
    ],
)
def test_writer_requires_frame_facts_only_for_executed_quality_stages(tmp_path, quality, outcome):
    from recipe.common.core import DataInvariantError

    manifest = DatasetManifest(
        "lerobot_v21",
        tmp_path.as_uri(),
        (tmp_path / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, "0", 0))
    writer = GovernanceSidecarWriter()
    writer.frame_detections_enabled = True
    writer.prepare(
        (DatasetTaskPlan(manifest, (EpisodeRefTask.from_refs((ref,)),)),),
        run_id="quality-skipped",
        governance_plan_fingerprint="a" * 64,
    )
    episode = Episode(ref, metadata={"frame_count": 2, "fps": 30.0})
    stage = f"govern.quality/pipeline.2.{quality}"
    if outcome == "filtered":
        episode.mark_filtered(stage, "quality outcome")
    elif outcome.startswith("failed"):
        episode.mark_failed(stage, "quality outcome")
        if outcome == "failed_after_detection":
            episode.metadata["operator_results"] = {stage: {"success": False}}
    elif outcome == "passed":
        episode.record_passed(stage, "quality outcome")
    else:
        if outcome == "upstream_filtered":
            episode.mark_filtered("upstream", "removed by Converge")
        episode.record_skipped(stage, "quality outcome")
    task = EpisodeTask.from_episodes((episode,))
    if outcome in {"passed", "filtered", "failed_after_detection"}:
        with pytest.raises(DataInvariantError, match="lost quality-frame facts"):
            writer.process(task)
    else:
        result = writer.process(task)
        assert result.frame_detections == ((episode.episode_uid, {}),)
