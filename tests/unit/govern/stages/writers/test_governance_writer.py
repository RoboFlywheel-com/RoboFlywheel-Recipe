# ruff: noqa: E402, I001
from __future__ import annotations

from tests.collection_fixtures import load_test_collection

import shutil
from pathlib import Path
from threading import Event, Lock

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

pytest.importorskip("ray")
pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]

from recipe.govern.checkpoint import compute_source_fingerprint
from recipe.common.core import ContractError, DataInvariantError, EpisodeRef, SourceRef
from recipe.common.core.dataset_outputs import DatasetOutputValue
from recipe.govern.governance import (
    CatalogQueryProfile,
    GovernanceEpisodeState,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernancePublisher,
    GovernanceSchemaDescriptor,
    GovernanceSchemaError,
    GovernanceShardManifest,
    GovernanceWriter,
)
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import (
    GovernanceCollectionWriteResult,
    GovernanceFinalizationError,
    GovernanceFinalizationSession,
    GovernanceSidecarWriter,
    GovernanceTaskResult,
)
from recipe.common.storage import (
    PosixArtifactStore,
    StorageScope,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
)

SOURCE_DATASET = load_test_collection() / "lerobot_sample_dataset"


def _schema(*outputs: GovernanceOutputDescriptor) -> GovernanceSchemaDescriptor:
    return GovernanceSchemaDescriptor(outputs)


def _prepare_with_schema(
    writer: GovernanceSidecarWriter,
    plans: object,
    *,
    run_id: str,
    fingerprint: str,
    schema: GovernanceSchemaDescriptor,
) -> None:
    writer.prepare(
        plans,
        run_id=run_id,
        governance_plan_fingerprint=fingerprint,
        governance_schema=schema,
        catalog_query_profile=CatalogQueryProfile(schema),
    )


def _copied_reader(tmp_path: Path, *, copies: int = 1) -> tuple[LeRobotReader, Path]:
    root = tmp_path / "datasets"
    root.mkdir()
    paths = []
    for index in range(copies):
        target = root / f"dataset-{index}"
        shutil.copytree(SOURCE_DATASET, target)
        paths.append(target)
    return LeRobotReader(paths, max_episodes_per_task=1), root


def test_writer_builds_stable_rows(tmp_path: Path) -> None:
    reader, _ = _copied_reader(tmp_path)
    plans = reader.build_task_plans()
    writer = GovernanceSidecarWriter()
    output_schema = _schema(
        GovernanceOutputDescriptor(
            0,
            "quality_filter",
            GovernanceOutputSource.SCORE,
            "quality",
            "quality_score",
            GovernanceOutputType.FLOAT64,
        ),
        GovernanceOutputDescriptor(
            0,
            "quality_filter",
            GovernanceOutputSource.TAG,
            "reviewed",
            "reviewed",
            GovernanceOutputType.BOOL,
        ),
        GovernanceOutputDescriptor(
            0,
            "quality_filter",
            GovernanceOutputSource.TAG,
            "approved",
            "approved",
            GovernanceOutputType.BOOL,
        ),
    )
    _prepare_with_schema(
        writer,
        plans,
        run_id="governance-run",
        fingerprint="a" * 64,
        schema=output_schema,
    )
    first_task = reader.read_episode_task(plans[0].tasks[0])
    episode = first_task.episodes[0]
    episode.add_tag("reviewed", stage_name="quality_filter")
    episode.add_tag("approved", stage_name="quality_filter")
    episode.add_tag("reviewed", stage_name="quality_filter")
    episode.record_score(
        "quality",
        0.875,
        stage_name="quality_filter",
        operator_name="threshold",
    )
    episode.mark_filtered("quality_filter", "below threshold")

    result = writer.process(first_task)
    row = result.rows[0]

    assert row.identity.run_id == "governance-run"
    assert row.source_ref == plans[0].episode_refs[0].source_ref
    assert row.episode_state is GovernanceEpisodeState.FILTERED
    assert row.tags == ("approved", "reviewed")
    assert [score.to_dict() for score in row.scores] == [
        {
            "name": "quality",
            "stage_name": "quality_filter",
            "value": 0.875,
        }
    ]
    assert [(record.stage_index, record.stage_name) for record in row.records] == [
        (0, "quality_filter")
    ]

    assert GovernanceTaskResult.from_dict(result.to_dict()) == result

    credentials = {episode_uid: "a" * 64 for episode_uid in result.episode_uids}
    acknowledged = result.with_completion_credentials(credentials)
    assert dict(acknowledged.completion_credentials) == credentials
    assert acknowledged.to_dict() == result.to_dict()
    assert GovernanceTaskResult.from_dict(acknowledged.to_dict()).completion_credentials == ()


def test_legacy_governance_task_result_without_dataset_outputs_remains_serializable(
    tmp_path: Path,
) -> None:
    reader, _ = _copied_reader(tmp_path)
    plans = reader.build_task_plans()
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="legacy-run", governance_plan_fingerprint="a" * 64)
    current = writer.process(reader.read_episode_task(plans[0].tasks[0]))
    legacy = object.__new__(GovernanceTaskResult)
    object.__setattr__(legacy, "dataset_uri", current.dataset_uri)
    object.__setattr__(legacy, "task_id", current.task_id)
    object.__setattr__(legacy, "rows", current.rows)
    object.__setattr__(legacy, "derivations", current.derivations)

    serialized = legacy.to_dict()
    commits = legacy.checkpoint_completion_records()

    assert "dataset_outputs" not in serialized
    assert GovernanceTaskResult.from_dict(serialized).dataset_outputs == ()
    assert commits[0].restore_payload["dataset_outputs"] == []


def test_governance_completion_record_contains_derivations(
    tmp_path: Path,
) -> None:
    from tests.stage_fixtures.example_derivation import ExampleDerivationOperator

    reader, _ = _copied_reader(tmp_path)
    plans = reader.build_task_plans()
    writer = GovernanceSidecarWriter()
    derivation_schema = _schema(
        GovernanceOutputDescriptor(
            0,
            "example_derivation",
            GovernanceOutputSource.TAG,
            "derived",
            "derived",
            GovernanceOutputType.BOOL,
        )
    )
    _prepare_with_schema(
        writer,
        plans,
        run_id="governance-annotation-run",
        fingerprint="a" * 64,
        schema=derivation_schema,
    )
    task = reader.read_episode_task(plans[0].tasks[0])
    derived_task = ExampleDerivationOperator().process(task)

    result = writer.process(derived_task)
    commits = result.checkpoint_completion_records()
    assert result.derivations == derived_task.derivations
    assert len(commits) == 1
    assert commits[0].restore_payload["derivations"] == [
        item.to_dict() for item in derived_task.derivations
    ]


def test_completion_records_keep_per_episode_derivations_and_outputs_in_order(
    tmp_path: Path,
) -> None:
    from tests.stage_fixtures.example_derivation import ExampleDerivationOperator

    reader, _ = _copied_reader(tmp_path)
    plans = reader.build_task_plans()
    writer = GovernanceSidecarWriter()
    _prepare_with_schema(
        writer,
        plans,
        run_id="completion-order",
        fingerprint="a" * 64,
        schema=_schema(
            GovernanceOutputDescriptor(
                0,
                "example_derivation",
                GovernanceOutputSource.TAG,
                "derived",
                "derived",
                GovernanceOutputType.BOOL,
            )
        ),
    )
    first_task, second_task = (reader.read_episode_task(plan) for plan in plans[0].tasks[:2])
    operator = ExampleDerivationOperator()
    first = writer.process(operator.process(first_task))
    second = writer.process(operator.process(second_task))
    first_uid, second_uid = first.rows[0].episode_uid, second.rows[0].episode_uid
    result = GovernanceTaskResult(
        first.dataset_uri,
        "combined",
        (first.rows[0], second.rows[0]),
        (second.derivations[0], first.derivations[0], second.derivations[0]),
        (
            (second_uid, (DatasetOutputValue("second", "probe", value=2),)),
            (first_uid, (DatasetOutputValue("first", "probe", value=1),)),
        ),
    )

    commits = result.checkpoint_completion_records()

    assert tuple(commit.episode_uid for commit in commits) == (first_uid, second_uid)
    assert [commit.restore_payload["derivations"] for commit in commits] == [
        [first.derivations[0].to_dict()],
        [second.derivations[0].to_dict(), second.derivations[0].to_dict()],
    ]
    assert [commit.restore_payload["dataset_outputs"] for commit in commits] == [
        [result.dataset_outputs[1][1][0].to_dict()],
        [result.dataset_outputs[0][1][0].to_dict()],
    ]


def test_writer_prepares_from_sealed_source_without_retaining_episode_refs(
    tmp_path: Path,
) -> None:
    reader, store_root = _copied_reader(tmp_path, copies=2)
    plans = reader.build_task_plans()
    plan_store = TaskPlanStore(tmp_path / "plans")
    source = plan_store.prepare(reader.freeze_task_plan(), memory_budget_bytes=1).source
    writer = GovernanceSidecarWriter()
    writer.prepare_sealed_source(
        source,
        run_id="sealed-run",
        governance_plan_fingerprint="f" * 64,
    )

    assert writer._refs == {}
    assert set(writer._manifests) == {plan.manifest.dataset_uri for plan in plans}
    assert {
        uri: identity.source_dataset_fingerprint for uri, identity in writer._identities.items()
    } == {plan.manifest.dataset_uri: compute_source_fingerprint((plan,)) for plan in plans}

    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                store_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    results = tuple(
        writer.process(reader.read_episode_task(task))
        for manifest in source.manifests
        for task in source.iter_dataset_tasks(manifest)
    )
    output = writer.finalize(results, publisher=publisher)

    assert len(output.datasets) == 2
    assert sum(item.row_count for item in output.datasets) == 4
    assert all(item.published for item in output.datasets)


def test_sealed_writer_rejects_self_inconsistent_episode_identity(tmp_path: Path) -> None:
    reader, _ = _copied_reader(tmp_path)
    store = TaskPlanStore(tmp_path / "plans")
    source = store.prepare(reader.freeze_task_plan(), memory_budget_bytes=1).source
    writer = GovernanceSidecarWriter()
    writer.prepare_sealed_source(
        source,
        run_id="sealed-run",
        governance_plan_fingerprint="f" * 64,
    )
    task = reader.read_episode_task(next(source.iter_dataset_tasks(source.manifests[0])))
    task.episodes[0].ref = EpisodeRef(
        episode_uid="ep_" + "0" * 32,
        source_ref=task.episodes[0].source_ref,
        frame_count=task.episodes[0].ref.frame_count,
        task_names=task.episodes[0].ref.task_names,
    )

    with pytest.raises(DataInvariantError, match="differs from the frozen Governance plan"):
        writer.process(task)


def test_writer_rejects_episode_that_differs_from_frozen_plan(tmp_path: Path) -> None:
    reader, _ = _copied_reader(tmp_path)
    plans = reader.build_task_plans()
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="run-1", governance_plan_fingerprint="b" * 64)
    task = reader.read_episode_task(plans[0].tasks[0])
    task.episodes[0].ref = EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21",
            dataset_uri=plans[0].manifest.dataset_uri,
            episode_key="not-in-plan",
            source_order=999,
        )
    )

    with pytest.raises(DataInvariantError, match="differs from the frozen Governance plan"):
        writer.process(task)


def test_finalize_publishes_each_dataset_and_same_run_replay_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader, store_root = _copied_reader(tmp_path, copies=2)
    plans = reader.build_task_plans()
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                store_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")

    def publish_once() -> GovernanceCollectionWriteResult:
        writer = GovernanceSidecarWriter()
        writer.prepare(
            plans,
            run_id="shared-run",
            governance_plan_fingerprint="c" * 64,
        )
        results = tuple(
            writer.process(reader.read_episode_task(task)) for plan in plans for task in plan.tasks
        )
        return writer.finalize(results, publisher=publisher)

    first = publish_once()

    def reject_rewrite(*args: object, **kwargs: object) -> object:
        raise AssertionError("verified dataset replay must not rewrite Governance output")

    monkeypatch.setattr(GovernanceWriter, "write_file", reject_rewrite)
    replay = publish_once()

    assert len(first.datasets) == len(replay.datasets) == 2
    assert {dataset.run_id for dataset in first.datasets} == {"shared-run"}
    assert len({dataset.dataset_id for dataset in first.datasets}) == 2
    assert all(dataset.published for dataset in first.datasets)
    assert all(dataset.published for dataset in replay.datasets)
    assert [dataset.artifact_ref.identity for dataset in replay.datasets] == [
        dataset.artifact_ref.identity for dataset in first.datasets
    ]
    assert GovernanceCollectionWriteResult.from_dict(first.to_dict()) == first


def test_finalize_isolates_dataset_failure_and_retry_only_rewrites_failed_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader, store_root = _copied_reader(tmp_path, copies=2)
    plans = reader.build_task_plans()
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                store_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="partial-run", governance_plan_fingerprint="d" * 64)
    results = tuple(
        writer.process(reader.read_episode_task(task)) for plan in plans for task in plan.tasks
    )
    failed_uri = sorted(plan.manifest.dataset_uri for plan in plans)[0]
    successful_uri = sorted(plan.manifest.dataset_uri for plan in plans)[1]
    original_publish = GovernancePublisher.publish

    def fail_selected(
        self: GovernancePublisher,
        **kwargs: object,
    ) -> object:
        manifest = kwargs["manifest"]
        assert hasattr(manifest, "dataset_uri")
        if manifest.dataset_uri == failed_uri:
            raise OSError("injected dataset publication failure")
        return original_publish(self, **kwargs)

    monkeypatch.setattr(GovernancePublisher, "publish", fail_selected)
    with pytest.raises(GovernanceFinalizationError) as captured:
        writer.finalize(results, publisher=publisher)

    error = captured.value
    assert [item.source_dataset_uri for item in error.failures] == [failed_uri]
    assert [item.source_dataset_uri for item in error.publications] == [successful_uri]
    assert [item["status"] for item in error.to_output_summary()["datasets"]] == [
        "incomplete",
        "published",
    ]
    successful_path = (
        Path(successful_uri.removeprefix("file://"))
        / "meta/roboflywheel/governance/partial-run.parquet"
    )
    assert successful_path.is_file()

    rewritten: list[str] = []

    def record_publish(
        self: GovernancePublisher,
        **kwargs: object,
    ) -> object:
        manifest = kwargs["manifest"]
        assert hasattr(manifest, "dataset_uri")
        rewritten.append(manifest.dataset_uri)
        return original_publish(self, **kwargs)

    monkeypatch.setattr(GovernancePublisher, "publish", record_publish)
    retry_writer = GovernanceSidecarWriter()
    retry_writer.prepare(plans, run_id="partial-run", governance_plan_fingerprint="d" * 64)
    retried = retry_writer.finalize(results, publisher=publisher)

    assert rewritten == [failed_uri]
    assert len(retried.datasets) == 2


def test_finalize_shares_file_budget_and_keeps_canonical_output_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader, store_root = _copied_reader(tmp_path, copies=5)
    plans = reader.build_task_plans()
    budget = TransferBudget(TransferStorageProfile())
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                store_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        },
        transfer_budget=budget,
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="bounded-run", governance_plan_fingerprint="d" * 64)
    results = tuple(
        writer.process(reader.read_episode_task(task)) for plan in plans for task in plan.tasks
    )
    original_publish = GovernancePublisher.publish
    from threading import Barrier

    started = Barrier(5)
    lock = Lock()
    active = 0
    peak = 0

    def delayed_publish(self: GovernancePublisher, **kwargs: object) -> object:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            started.wait(timeout=5)
            return original_publish(self, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(GovernancePublisher, "publish", delayed_publish)

    output = writer.finalize(results, publisher=publisher)
    budget.close()

    report = writer.publication_queue_report
    assert report is not None
    assert report.dataset_count == 5
    assert not hasattr(report, "max_active_datasets")
    assert report.max_active_datasets_observed == 5
    assert report.completed_datasets == 5
    assert report.failed_datasets == 0
    assert peak == 5
    assert [item.source_dataset_uri for item in output.datasets] == sorted(
        item.manifest.dataset_uri for item in plans
    )


def test_streaming_finalization_starts_dataset_publication_before_operation_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reader, store_root = _copied_reader(tmp_path, copies=2)
    plans = reader.build_task_plans()
    budget = TransferBudget(TransferStorageProfile())
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                store_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        },
        transfer_budget=budget,
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="streaming-run", governance_plan_fingerprint="d" * 64)
    started = Event()
    release = Event()
    original_publish = GovernancePublisher.publish

    def delayed_publish(self: GovernancePublisher, **kwargs: object) -> object:
        started.set()
        assert release.wait(timeout=2)
        return original_publish(self, **kwargs)

    monkeypatch.setattr(GovernancePublisher, "publish", delayed_publish)
    caplog.set_level("INFO", logger="recipe.govern.stages.writers.governance")
    session = GovernanceFinalizationSession(writer, publisher=publisher)
    first, second = plans
    for task in first.tasks:
        session.append(writer.process(reader.read_episode_task(task)))
    session.complete_dataset(first.manifest.dataset_id)

    assert started.wait(timeout=1)
    first_root = Path(first.manifest.dataset_uri.removeprefix("file://"))
    assert not (first_root / "meta/roboflywheel/governance/streaming-run.parquet").exists()

    for task in second.tasks:
        session.append(writer.process(reader.read_episode_task(task)))
    release.set()
    session.complete_dataset(second.manifest.dataset_id)
    output = session.finish()
    budget.close()

    assert len(output.datasets) == 2
    assert writer.publication_queue_report is not None
    assert writer.publication_queue_report.max_active_datasets_observed >= 1
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "writer.finalization.started" in events
    assert events.count("governance.publication.started") == 2
    assert events.count("governance.publication.completed") == 2
    assert "writer.finalization.completed" in events


def test_streaming_finalization_batches_task_results_in_one_transaction(tmp_path: Path) -> None:
    reader, store_root = _copied_reader(tmp_path)
    plan = reader.build_task_plans()[0]
    stores = StoreSet(
        {"datasets": PosixArtifactStore(store_root, scope=StorageScope.CLUSTER_SHARED)}
    )
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="batch-run", governance_plan_fingerprint="d" * 64)
    results = tuple(writer.process(reader.read_episode_task(task)) for task in plan.tasks)
    assert len(results) > 1

    session = GovernanceFinalizationSession(
        writer,
        publisher=GovernancePublisher(stores, scratch_root=tmp_path / "scratch"),
    )
    try:
        statements: list[str] = []
        session._spool._connection.set_trace_callback(statements.append)
        session.append_many(results)
        assert statements.count("COMMIT") == 1
        assert session.batch_transaction_count == 1
        output = session.finish()
        assert output.total_episodes == sum(len(result.rows) for result in results)
    finally:
        session.close()


@pytest.mark.parametrize("late_patch", [False, True])
@pytest.mark.parametrize("preseal_by_size", [False, True])
def test_committed_prefix_part_is_sealed_before_dataset_completion(
    tmp_path: Path, late_patch: bool, preseal_by_size: bool
) -> None:
    reader, store_root = _copied_reader(tmp_path)
    plan = reader.build_task_plans()[0]
    stores = StoreSet(
        {"datasets": PosixArtifactStore(store_root, scope=StorageScope.CLUSTER_SHARED)}
    )
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="early-seal", governance_plan_fingerprint="d" * 64)
    if late_patch:
        writer.merge_dataset_operator_results(
            {plan.manifest.dataset_uri: {"late": {"episode_governance": {}}}}
        )
    publisher = GovernancePublisher(
        stores,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1000 if preseal_by_size else 1,
        single_file_size_limit=1 if preseal_by_size else 4 * 1024**3,
        part_row_limit=1,
    )
    session = GovernanceFinalizationSession(
        writer,
        publisher=publisher,
        project_from_spool=True,
        preseal_parts=True,
    )
    try:
        first = plan.tasks[0]
        session.append(writer.process(reader.read_episode_task(first)))
        while session._seal_active or session._reclaim_active or session._reclaim_candidates:
            session.advance()
            Event().wait(0.001)
        dataset_root = Path(plan.manifest.dataset_uri.removeprefix("file://"))
        part = dataset_root / "meta/roboflywheel/governance/early-seal/part-00000.parquet"
        assert part.exists() is not late_patch
        assert not (part.parent / "_manifest.json").exists()
        if not late_patch:
            assert not session._spool.segment_path(plan.manifest.dataset_uri, 0).exists()
        for task in plan.tasks[1:]:
            session.append(writer.process(reader.read_episode_task(task)))
        session.complete_dataset(plan.manifest.dataset_id)
        output = session.finish()
        assert output.datasets[0].output_form == "sharded"
        assert (part.parent / "_manifest.json").exists()
    finally:
        session.close()


def test_segmented_preseal_handles_out_of_order_three_parts(tmp_path: Path) -> None:
    dataset = tmp_path / "datasets/large"
    write_lerobot_dataset(dataset, episode_count=5)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    stores = StoreSet(
        {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
    )
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="three-parts", governance_plan_fingerprint="d" * 64)
    publisher = GovernancePublisher(
        stores,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=2,
    )
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, preseal_parts=True
    )
    try:
        for index in (2, 0, 4, 1, 3):
            session.append(writer.process(reader.read_episode_task(plan.tasks[index])))
        while session._seal_active or session._reclaim_active or session._reclaim_candidates:
            session.advance()
            Event().wait(0.001)
        assert set(session._presealed[plan.manifest.dataset_uri]) == {0, 1, 2}
        assert not session._spool.segment_path(plan.manifest.dataset_uri, 0).exists()
        assert not session._spool.segment_path(plan.manifest.dataset_uri, 1).exists()
        assert not session._spool.segment_path(plan.manifest.dataset_uri, 2).exists()
        session.complete_dataset(plan.manifest.dataset_id)
        output = session.finish()
        assert output.datasets[0].part_count == 3
        shard_manifest = GovernanceShardManifest.from_bytes(
            (dataset / "meta/roboflywheel/governance/three-parts/_manifest.json").read_bytes()
        )
        assert shard_manifest.row_count_total == 5
        assert [
            (part.min_episode_index, part.max_episode_index) for part in shard_manifest.parts
        ] == [(0, 1), (2, 3), (4, 4)]
        assert session.scratch_metrics is not None
        assert session.scratch_metrics["remaining_segments"] == 0
    finally:
        session.close()


def test_session_reuses_settled_scratch_across_attempts(tmp_path: Path) -> None:
    dataset = tmp_path / "datasets/large"
    write_lerobot_dataset(dataset, episode_count=4)
    stores = StoreSet(
        {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
    )
    scratch = tmp_path / "scratch"

    def open_session() -> GovernanceFinalizationSession:
        reader = LeRobotReader((dataset,), max_episodes_per_task=1)
        plan = reader.build_task_plans()[0]
        writer = GovernanceSidecarWriter()
        writer.prepare((plan,), run_id="reuse-run", governance_plan_fingerprint="d" * 64)
        publisher = GovernancePublisher(
            stores,
            scratch_root=scratch,
            single_file_row_limit=1,
            part_row_limit=2,
        )
        return GovernanceFinalizationSession(
            writer,
            publisher=publisher,
            project_from_spool=True,
            preseal_parts=True,
            reuse_scratch=True,
        )

    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    first = open_session()
    for task in plan.tasks:
        first.append(first._writer.process(reader.read_episode_task(task)))
    first.complete_dataset(plan.manifest.dataset_id)
    scratch_directory = first._scratch_directory
    # Simulated crash: the attempt stops before finish() and keeps the scratch.
    first.close()
    assert scratch_directory.exists()

    resumed = open_session()
    try:
        assert resumed.settled_dataset_ids == frozenset({plan.manifest.dataset_id})
        replayed = resumed._writer.process(reader.read_episode_task(plan.tasks[0]))
        with pytest.raises(ContractError, match="settled"):
            resumed.append(replayed)
        output = resumed.finish()
        assert output.datasets[0].part_count == 2
        assert output.datasets[0].row_count == 4
    finally:
        resumed.close()
    assert not scratch_directory.exists()


def test_session_replays_shards_when_settled_manifest_is_missing(tmp_path: Path) -> None:
    dataset = tmp_path / "datasets/large"
    write_lerobot_dataset(dataset, episode_count=4)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    stores = StoreSet(
        {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
    )
    scratch = tmp_path / "scratch"

    def open_session() -> GovernanceFinalizationSession:
        writer = GovernanceSidecarWriter()
        writer.prepare((plan,), run_id="missing-formal", governance_plan_fingerprint="d" * 64)
        return GovernanceFinalizationSession(
            writer,
            publisher=GovernancePublisher(
                stores,
                scratch_root=scratch,
                single_file_row_limit=1,
                part_row_limit=2,
            ),
            project_from_spool=True,
            preseal_parts=True,
            reuse_scratch=True,
        )

    first = open_session()
    for task in plan.tasks:
        first.append(first._writer.process(reader.read_episode_task(task)))
    first.complete_dataset(plan.manifest.dataset_id)
    while first._active:
        first._drain_one()
    first.close()
    manifest_path = dataset / "meta/roboflywheel/governance/missing-formal/_manifest.json"
    manifest_path.unlink()

    resumed = open_session()
    try:
        assert resumed.settled_dataset_ids == frozenset()
        for task in plan.tasks:
            resumed.append(resumed._writer.process(reader.read_episode_task(task)))
        result = resumed.finish()
        assert result.datasets[0].row_count == 4
        assert manifest_path.exists()
    finally:
        resumed.close()


def test_dataset_publication_poll_waits_for_required_post_publication(tmp_path: Path) -> None:
    import time

    dataset = tmp_path / "datasets" / "source"
    write_lerobot_dataset(dataset, episode_count=2)
    reader = LeRobotReader(paths=[str(dataset)], semantic_map={}, validators=[])
    plans = reader.build_task_plans()
    stores = StoreSet(
        {"datasets": PosixArtifactStore(tmp_path / "datasets", scope=StorageScope.CLUSTER_SHARED)}
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="publication-notification", governance_plan_fingerprint="d" * 64)
    started, release = Event(), Event()

    def post_publication(_: str) -> None:
        started.set()
        assert release.wait(timeout=5)

    session = GovernanceFinalizationSession(
        writer, publisher=publisher, post_publication=post_publication
    )
    plan = plans[0]
    try:
        for task in plan.tasks:
            session.append(writer.process(reader.read_episode_task(task)))
        session.complete_dataset(plan.manifest.dataset_id)
        assert started.wait(timeout=3)
        assert not session.poll_dataset_publication(plan.manifest.dataset_id)
        release.set()
        deadline = time.monotonic() + 3
        while not session.poll_dataset_publication(plan.manifest.dataset_id):
            assert time.monotonic() < deadline
            Event().wait(timeout=0.01)
        assert session.poll_dataset_publication(plan.manifest.dataset_id)
        assert session.finish().total_episodes == 2
    finally:
        release.set()
        session.close()


def test_dataset_publication_poll_propagates_failures_without_waiting_for_other_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    source_root = tmp_path / "datasets"
    for name in ("first", "second"):
        write_lerobot_dataset(source_root / name, episode_count=2)
    reader = LeRobotReader(paths=[str(source_root)], semantic_map={}, validators=[])
    plans = reader.build_task_plans()
    stores = StoreSet(
        {"datasets": PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED)}
    )
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="publication-failed", governance_plan_fingerprint="d" * 64)
    session = GovernanceFinalizationSession(writer, publisher=publisher)
    first, _ = plans

    def fail_publish(self: GovernancePublisher, **kwargs: object) -> object:
        raise OSError("publication unavailable")

    monkeypatch.setattr(GovernancePublisher, "publish", fail_publish)
    try:
        for task in first.tasks:
            session.append(writer.process(reader.read_episode_task(task)))
        session.complete_dataset(first.manifest.dataset_id)
        notified = Event()
        signals = []

        def notify(error: BaseException) -> None:
            signals.append(error)
            notified.set()

        session.subscribe_dataset_publication_failure(first.manifest.dataset_id, notify)
        assert notified.wait(timeout=3)
        assert isinstance(signals[0], OSError)
        assert not session._publication_errors
        deadline = time.monotonic() + 3
        with pytest.raises(GovernanceFinalizationError) as failure:
            while not session.poll_dataset_publication(first.manifest.dataset_id):
                assert time.monotonic() < deadline
                Event().wait(timeout=0.01)
        assert len(failure.value.failures) == 1
        assert failure.value.failures[0].dataset_id == first.manifest.dataset_id
        assert failure.value.failures[0].error_type == "OSError"
        assert failure.value.publications == ()
    finally:
        session.close()


def test_small_dataset_publishes_while_other_contribution_is_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool

    root = tmp_path / "datasets"
    write_lerobot_dataset(root / "large", episode_count=4)
    write_lerobot_dataset(root / "small", episode_count=1)
    reader = LeRobotReader((root,), max_episodes_per_task=1)
    large, small = sorted(
        reader.build_task_plans(), key=lambda p: -int(p.manifest.expected_episode_count or 0)
    )
    writer = GovernanceSidecarWriter()
    writer.prepare(
        (large, small), run_id="independent-dataset", governance_plan_fingerprint="d" * 64
    )
    stores = StoreSet({"datasets": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)})
    publisher = GovernancePublisher(
        stores, scratch_root=tmp_path / "scratch", part_row_limit=2, single_file_row_limit=2
    )
    entered, release = Event(), Event()
    original = SegmentedGovernanceSpool.prepare_contribution

    def prepare(self: SegmentedGovernanceSpool, uri: str, **kwargs):
        if uri == large.manifest.dataset_uri:
            entered.set()
            assert release.wait(10), "unrelated contribution was never released"
        return original(self, uri, **kwargs)

    monkeypatch.setattr(SegmentedGovernanceSpool, "prepare_contribution", prepare)
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, preseal_parts=True
    )
    try:
        for task in large.tasks[:2]:
            session.append(writer.process(reader.read_episode_task(task)))
        assert entered.wait(3)
        for task in small.tasks:
            session.append(writer.process(reader.read_episode_task(task)))
        session.request_dataset_completion(small.manifest.dataset_id)
        deadline = time.monotonic() + 3
        while not session.poll_dataset_publication(small.manifest.dataset_id):
            assert time.monotonic() < deadline, "small Dataset waited for another contribution"
            Event().wait(0.001)
        assert not release.is_set()
        assert session._spool.dataset_published(small.manifest.dataset_uri)
        assert large.manifest.dataset_uri not in session._completed
        release.set()
        for task in large.tasks[2:]:
            session.append(writer.process(reader.read_episode_task(task)))
        assert session.finish().total_episodes == 5
    finally:
        release.set()
        session.close()


@pytest.mark.parametrize("blocked_job", ["seal", "reclaim"])
def test_ingestion_budget_is_shared_and_preserves_required_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocked_job: str
) -> None:
    import time

    from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool

    root = tmp_path / "datasets"
    write_lerobot_dataset(root / "large", episode_count=6)
    write_lerobot_dataset(root / "small", episode_count=1)
    reader = LeRobotReader((root,), max_episodes_per_task=1)
    large, small = sorted(
        reader.build_task_plans(), key=lambda p: -int(p.manifest.expected_episode_count or 0)
    )
    writer = GovernanceSidecarWriter()
    writer.prepare((large, small), run_id="ingestion-budget", governance_plan_fingerprint="d" * 64)
    budget = TransferBudget(
        TransferStorageProfile(
            max_concurrent_requests=2,
            max_concurrent_upload_requests=2,
            max_download_parts_per_object=2,
            multipart_upload_threads=2,
        )
    )
    stores = StoreSet(
        {"datasets": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)},
        transfer_budget=budget,
    )
    publisher = GovernancePublisher(
        stores, scratch_root=tmp_path / "scratch", part_row_limit=2, single_file_row_limit=2
    )
    entered, release = Event(), Event()
    if blocked_job == "seal":
        seal = publisher.seal_part

        def blocked_seal(**kwargs):
            if (
                kwargs["manifest"].dataset_uri == large.manifest.dataset_uri
                and kwargs["part_index"] == 0
            ):
                entered.set()
                assert release.wait(10)
            return seal(**kwargs)

        monkeypatch.setattr(publisher, "seal_part", blocked_seal)
    else:
        remove = SegmentedGovernanceSpool.remove_segment_files

        def blocked_remove(path):
            entered.set()
            assert release.wait(10)
            return remove(path)

        monkeypatch.setattr(
            SegmentedGovernanceSpool, "remove_segment_files", staticmethod(blocked_remove)
        )
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, preseal_parts=True
    )
    try:
        for task in large.tasks[:2]:
            session.append(writer.process(reader.read_episode_task(task)))
        deadline = time.monotonic() + 3
        while not entered.is_set():
            session.advance()
            assert time.monotonic() < deadline
            Event().wait(0.001)
        for task in large.tasks[2:]:
            session.append(writer.process(reader.read_episode_task(task)))
        assert session._next_seal_index[large.manifest.dataset_uri] == 1
        assert session._opportunistic_count() == session._ingestion_background_limit == 1
        for task in small.tasks:
            session.append(writer.process(reader.read_episode_task(task)))
        session.request_dataset_completion(small.manifest.dataset_id)
        while not session.poll_dataset_publication(small.manifest.dataset_id):
            assert time.monotonic() < deadline, "required publication waited for opportunistic work"
            Event().wait(0.001)
        assert not release.is_set()
        assert session._spool.dataset_published(small.manifest.dataset_uri)
        session.request_dataset_completion(large.manifest.dataset_id)
        assert not session._input_pending()
        assert session._next_seal_index[large.manifest.dataset_uri] > 1
        release.set()
        assert session.finish().total_episodes == 7
        assert session.scratch_metrics is not None
        assert session.scratch_metrics["ingestion_background_peak"] == 1
        assert session.scratch_metrics["remaining_segments"] == 0
    finally:
        release.set()
        session.close()
        budget.close()


def test_pending_file_reader_prevents_reclamation(
    tmp_path: Path,
) -> None:
    import time

    dataset = tmp_path / "datasets/large"
    write_lerobot_dataset(dataset, episode_count=4)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="read-lease", governance_plan_fingerprint="d" * 64)
    publisher = GovernancePublisher(
        StoreSet(
            {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
        ),
        scratch_root=tmp_path / "scratch",
        part_row_limit=2,
        single_file_row_limit=2,
    )
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, preseal_parts=True
    )
    entered, release = Event(), Event()
    path = session._spool.segment_path(plan.manifest.dataset_uri, 0)

    def reader_job() -> bool:
        entered.set()
        assert release.wait(10)
        return path.exists()

    try:
        # The lease is acquired before a queued job opens the file.
        future = session._submit_file_job(reader_job, (path,))
        assert entered.wait(3)
        for task in plan.tasks[:2]:
            session.append(writer.process(reader.read_episode_task(task)))
        deadline = time.monotonic() + 3
        while session._seal_active:
            session.advance()
            assert time.monotonic() < deadline
            Event().wait(0.001)
        assert session._spool.contribution_covers(plan.manifest.dataset_uri, 0, 1)
        assert path.exists()
        assert not session._reclaim_active
        release.set()
        assert future.result(3)
        session._release_file_job(future)
        while path.exists() or session._reclaim_active:
            session.advance()
            assert time.monotonic() < deadline
            Event().wait(0.001)
        for task in plan.tasks[2:]:
            session.append(writer.process(reader.read_episode_task(task)))
        assert session.finish().total_episodes == 4
    finally:
        release.set()
        if future in session._file_job_paths:
            session._release_file_job(future)
        session.close()


def test_contribution_failure_remains_failed_after_poll_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool

    dataset = tmp_path / "datasets/source"
    write_lerobot_dataset(dataset, episode_count=1)
    reader = LeRobotReader((dataset,))
    plan = reader.build_task_plans()[0]
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="failed-contribution", governance_plan_fingerprint="d" * 64)
    publisher = GovernancePublisher(
        StoreSet(
            {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
        ),
        scratch_root=tmp_path / "scratch",
    )
    session = GovernanceFinalizationSession(writer, publisher=publisher, project_from_spool=True)

    def fail(*args, **kwargs):
        raise OSError("required contribution failed")

    monkeypatch.setattr(SegmentedGovernanceSpool, "prepare_contribution", fail)
    session.append_many(writer.process(reader.read_episode_task(task)) for task in plan.tasks)
    session.request_dataset_completion(plan.manifest.dataset_id)
    deadline = time.monotonic() + 3
    with pytest.raises(OSError, match="required contribution failed"):
        while not session.poll_dataset_publication(plan.manifest.dataset_id):
            assert time.monotonic() < deadline
            Event().wait(0.001)
    assert not session._spool.dataset_published(plan.manifest.dataset_uri)
    with pytest.raises(OSError, match="required contribution failed"):
        session.advance()

    def must_not_advance():
        pytest.fail("failed session admitted more work during close")

    monkeypatch.setattr(session, "advance", must_not_advance)
    session.close()
    assert session._closed
    assert session._scratch_directory.exists()


def test_late_rewrite_does_not_overlap_its_running_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool

    dataset = tmp_path / "datasets/source"
    write_lerobot_dataset(dataset, episode_count=4)
    reader = LeRobotReader((dataset,), max_episodes_per_task=1)
    plan = reader.build_task_plans()[0]
    writer = GovernanceSidecarWriter()
    writer.prepare((plan,), run_id="late-rewrite", governance_plan_fingerprint="d" * 64)
    publisher = GovernancePublisher(
        StoreSet(
            {"datasets": PosixArtifactStore(dataset.parent, scope=StorageScope.CLUSTER_SHARED)}
        ),
        scratch_root=tmp_path / "scratch",
        part_row_limit=2,
        single_file_row_limit=2,
    )
    session = GovernanceFinalizationSession(
        writer, publisher=publisher, project_from_spool=True, preseal_parts=True
    )
    started, release, rewriting = Event(), Event(), Event()
    prepare = SegmentedGovernanceSpool.prepare_contribution
    rewrite = SegmentedGovernanceSpool.rewrite_dataset_rows_batches

    def delayed_prepare(self, *args, **kwargs):
        started.set()
        assert release.wait(10)
        return prepare(self, *args, **kwargs)

    def tracked_rewrite(self, *args, **kwargs):
        rewriting.set()
        yield from rewrite(self, *args, **kwargs)

    monkeypatch.setattr(SegmentedGovernanceSpool, "prepare_contribution", delayed_prepare)
    monkeypatch.setattr(SegmentedGovernanceSpool, "rewrite_dataset_rows_batches", tracked_rewrite)
    try:
        for task in plan.tasks:
            session.append(writer.process(reader.read_episode_task(task)))
        assert started.wait(3)
        writer.merge_dataset_operator_results(
            {plan.manifest.dataset_uri: {"late": {"episode_governance": {}}}}
        )
        session.request_dataset_completion(plan.manifest.dataset_id)
        assert not rewriting.is_set(), "rewrite overlapped a frozen-range reader"
        release.set()
        deadline = time.monotonic() + 3
        with pytest.raises(GovernanceSchemaError, match="cannot patch a sealed"):
            while True:
                session.advance()
                assert time.monotonic() < deadline
                Event().wait(0.001)
    finally:
        release.set()
        session.close(drain=False)
