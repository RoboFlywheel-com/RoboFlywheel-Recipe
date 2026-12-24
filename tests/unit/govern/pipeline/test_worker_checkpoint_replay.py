from __future__ import annotations

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, EpisodeRefTask, SourceRef
from recipe.common.core.errors import ContractError, DataInvariantError
from recipe.common.storage import CacheMode, OutputKind, StorageScope, TransferStorageProfile
from recipe.govern.checkpoint.result_shards import (
    DatasetCoverage,
    ResultShardDescriptor,
    TaskResultIdentity,
)
from recipe.govern.governance.descriptor import CatalogQueryProfile, GovernanceSchemaDescriptor
from recipe.govern.governance.range_replay import ReplayRangeCapacityError
from recipe.govern.governance.schema import GovernanceFileIdentity
from recipe.govern.pipeline import worker_checkpoint_replay as replay
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.stages.operators.derivation import DerivationOperator
from recipe.govern.stages.writers import governance as governance_writer


@pytest.fixture
def orchestration(tmp_path, monkeypatch, request):
    """Keep real plans, descriptor validation and accounting; replace external work only."""
    ray = pytest.importorskip("ray")
    from recipe.govern.checkpoint import run as checkpoint_run

    run_id, plan_digest, source_digest = "worker-replay-test", "a" * 64, "b" * 64
    schema = GovernanceSchemaDescriptor()
    manifests = tuple(
        DatasetManifest(
            "lerobot_v21",
            f"file:///dataset-{name}",
            f"file:///dataset-{name}/episodes.jsonl",
            expected_episode_count=count,
        )
        for name, count in (("b", 1), ("a", getattr(request, "param", 11)))
    )
    tasks, identities, descriptors = {}, {}, {}
    for manifest in manifests:
        identities[manifest.dataset_uri] = GovernanceFileIdentity(
            run_id,
            manifest.dataset_id,
            manifest.dataset_uri,
            manifest.format_name,
            source_digest,
            plan_digest,
            schema.digest,
        )
        dataset_tasks = []
        for order in range(manifest.expected_episode_count):
            task = EpisodeRefTask.from_refs(
                (
                    EpisodeRef.from_source(
                        SourceRef(manifest.format_name, manifest.dataset_uri, str(order), order)
                    ),
                )
            )
            dataset_tasks.append(task)
            descriptor = ResultShardDescriptor(
                run_id,
                plan_digest,
                source_digest,
                "c" * 64,
                f"results/{'c' * 64}.parquet",
                100,
                (TaskResultIdentity(task.task_id, "d" * 64, 1),),
                (DatasetCoverage(manifest.dataset_id, ((order, order),), 1),),
            )
            descriptors[task.task_id] = descriptor.to_dict()
        tasks[manifest.dataset_id] = tuple(dataset_tasks)
    source = (
        TaskPlanStore(tmp_path / "plan")
        .prepare(
            SimpleNamespace(
                manifests=manifests,
                source_identity=source_digest,
                dataset_operator_results=lambda _: {},
                iter_dataset_tasks=lambda manifest: iter(tasks[manifest.dataset_id]),
            ),
            memory_budget_bytes=1024 * 1024,
        )
        .source
    )
    accounting = TaskStreamAccounting(
        tmp_path / "accounting.sqlite",
        total_episodes=source.collection.episode_count,
        source=source,
        durable=False,
    )
    events, requests = [], []

    def action(name, result=None):
        def invoke(*args, **kwargs):
            events.append(name)
            return result

        return Mock(side_effect=invoke)

    profile = SimpleNamespace(
        cache=None,
        transfer=TransferStorageProfile(
            max_concurrent_requests=1,
            max_concurrent_upload_requests=1,
            max_download_parts_per_object=1,
            multipart_upload_threads=1,
        ),
        worker_scratch_root=tmp_path / "workers" / "scratch",
        publication=SimpleNamespace(annotation_formats=("parquet",)),
        stores={"shared": SimpleNamespace(provider="posix", credential_profile=None)},
    )
    resolved = {
        kind: SimpleNamespace(
            store_name="shared", store=SimpleNamespace(scope=StorageScope.CLUSTER_SHARED)
        )
        for kind in (OutputKind.GOVERNANCE, OutputKind.ANNOTATION)
    }
    output_plan = SimpleNamespace(
        datasets=[SimpleNamespace(cache=None)],
        for_dataset=Mock(
            return_value=SimpleNamespace(require=Mock(side_effect=resolved.__getitem__))
        ),
    )
    projector = SimpleNamespace(
        output_directory=tmp_path / "catalog", shard_row_limit=100, row_group_size=32
    )
    projection = object()
    prepared = SimpleNamespace(retain=action("retain", projection))
    inputs = Mock()
    inputs.__getitem__ = Mock(return_value=object())
    inputs.close = action("inputs.close")
    storage = SimpleNamespace(build=Mock(return_value=inputs))
    values, publications, annotations = [], {}, {}
    for manifest in manifests:
        values.append(
            SimpleNamespace(metadata=SimpleNamespace(identity=identities[manifest.dataset_uri]))
        )
        publications[manifest.dataset_uri] = SimpleNamespace(
            row_count=manifest.expected_episode_count,
            run_id=run_id,
            dataset_id=manifest.dataset_id,
            to_dict=Mock(return_value={"dataset_id": manifest.dataset_id}),
        )
        annotations[manifest.dataset_uri] = object()
    receipts = [
        SimpleNamespace(
            artifacts=SimpleNamespace(task_ids=tuple(descriptors), cpu_seconds=0.1),
            pid=123,
            node_id="test-node",
            source_path="test-source",
            source_sha256="e" * 64,
        )
    ]
    engine = SimpleNamespace(
        receipts=receipts,
        memory=storage,
        memory_summary={"reserved_bytes": 0, "objects": 0},
        reserved_bytes=0,
        pending_count=0,
        peak_reserved_bytes=1024,
        prefix=f".checkpoint-replay/{run_id}/owned-attempt",
        copy_rpc_seconds=0.01,
        prepare_rpc_seconds=0.01,
        preparation_trace=[],
        prepare_catalog=action("prepare_catalog", prepared),
        cleanup_artifacts=action("cleanup_artifacts", 3),
    )

    def prepare_datasets(items, **kwargs):
        requests.extend(items)
        events.append("prepare_datasets")
        return iter(values)

    def publish_dataset(value, **kwargs):
        events.append("publish_dataset")
        uri = value.metadata.identity.dataset_uri
        return publications[uri], annotations[uri]

    def close():
        events.append("engine.close")
        engine.reserved_bytes = engine.pending_count = 0

    engine.prepare_datasets = Mock(side_effect=prepare_datasets)
    engine.publish_dataset = Mock(side_effect=publish_dataset)
    engine.close = Mock(side_effect=close)
    catalog = SimpleNamespace(
        run_id=run_id,
        row_count=source.collection.episode_count,
        dataset_ids=tuple(m.dataset_id for m in manifests),
        to_dict=Mock(return_value={"run_id": run_id}),
    )
    publication = SimpleNamespace(
        catalog_projector=projector,
        catalog_collection=object(),
        catalog_publisher=SimpleNamespace(publish=action("catalog.publish", catalog)),
        publisher=SimpleNamespace(
            formal_output_exists=Mock(return_value=False),
            single_file_row_limit=100,
            single_file_size_limit=1024 * 1024,
        ),
        output_plan=output_plan,
    )

    def finish(output, **kwargs):
        events.append("writer.finish")
        return output

    writer = SimpleNamespace(
        supports_prepared_publication=True,
        frame_detections_enabled=False,
        dataset_reports=(),
        storage_format="parquet",
        catalog_query_profile=CatalogQueryProfile(schema, ()),
        get_prepared_identity=Mock(side_effect=identities.__getitem__),
        publish_replayed_task_artifacts=Mock(side_effect=lambda _, governance, **__: governance),
        finish_prepared_publication=Mock(side_effect=finish),
    )
    runtime = SimpleNamespace(
        stores=SimpleNamespace(profile=profile, registry=object()),
        dataset_materialization_plans=(),
        runtime_plan=SimpleNamespace(
            result_processing_memory_budget_bytes=2 * 1024**3,
            effective_driver_work_root=tmp_path / "driver",
        ),
        _require_context=Mock(
            return_value=SimpleNamespace(layout=SimpleNamespace(directory=tmp_path / "run"))
        ),
        _cleanup_after_writer=action("runtime.cleanup", object()),
        _publish_checkpoint_quality_reports=lambda _writer, _publication, output, **_: output,
        _annotation_publications=[],
    )
    actor = SimpleNamespace(
        lookup_result_tasks=SimpleNamespace(
            remote=Mock(side_effect=lambda ids: [descriptors[task_id] for task_id in ids])
        ),
        reclaim_finalized_result_shards=SimpleNamespace(remote=action("actor.reclaim")),
    )
    actor.lookup_task_commits = SimpleNamespace(
        remote=Mock(
            side_effect=lambda ids: [
                None if value is None else {"descriptor": value, "local_inputs": None}
                for value in actor.lookup_result_tasks.remote(ids)
            ]
        )
    )
    gate, observer = Mock(), Mock()
    factory = Mock(return_value=engine)
    storage_factory = Mock(return_value=storage)
    finalize = action("checkpoint.finalize")
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(ray, "cluster_resources", Mock(return_value={"CPU": 15}))
    monkeypatch.setattr(replay, "MemoryPressureGate", lambda: gate)
    monkeypatch.setattr(replay, "RayReplayRangeExecutor", factory)
    monkeypatch.setattr(replay, "ReplayWorkerStorage", storage_factory)
    monkeypatch.setattr(
        replay.ReplayPublicationTarget, "freeze", lambda target, cfg: SimpleNamespace(profile=cfg)
    )
    single_files = Mock(return_value=True)
    monkeypatch.setattr(replay, "replay_uses_single_files", single_files)
    monkeypatch.setattr(checkpoint_run, "finalize_run_checkpoint", finalize)
    kwargs = dict(
        writer=writer,
        plan=SimpleNamespace(
            fingerprint=plan_digest,
            stages=(),
            pipeline=SimpleNamespace(stages=(Mock(spec=DerivationOperator),)),
        ),
        run_id=run_id,
        checkpoint_config=SimpleNamespace(path=tmp_path / "checkpoint"),
        record=SimpleNamespace(source_fingerprint=source_digest),
        source=source,
        manifests=manifests,
        publication=publication,
        observer=observer,
        aggregate_stages=(),
        actor=actor,
        accounting=accounting,
        record_completed_outputs=action("record_completed_outputs"),
    )
    case = SimpleNamespace(
        runtime=runtime,
        kwargs=kwargs,
        engine=engine,
        factory=factory,
        storage_factory=storage_factory,
        profile=profile,
        writer=writer,
        publication=publication,
        resolved=resolved,
        actor=actor,
        gate=gate,
        accounting=accounting,
        descriptors=descriptors,
        observer=observer,
        finalize=finalize,
        single_files=single_files,
        prepared=prepared,
        inputs=inputs,
        events=events,
        requests=requests,
        directory=tmp_path / "run",
        publications=publications,
        source=source,
        manifests=manifests,
        call=lambda: replay.try_worker_checkpoint_replay(runtime, **kwargs),
    )
    try:
        yield case
    finally:
        accounting.close()


def _attempt(case):
    return json.loads((case.directory / "worker-replay-attempt.json").read_text())


@pytest.mark.parametrize(
    "reason",
    [
        "stores",
        "profile",
        "projector",
        "collection",
        "catalog_publisher",
        "writer",
        "materialization",
        "aggregate",
        "field_statistics",
        "qualified_statistics",
        "empty_dataset",
        "run_cache",
        "default_formats",
        "jsonl",
        "scope",
        "published",
        "small_budget",
    ],
)
def test_ineligible_replay_leaves_standard_path_and_accounting_untouched(orchestration, reason):
    c = orchestration
    if reason == "stores":
        c.runtime.stores = None
    elif reason == "profile":
        c.runtime.stores.profile = None
    elif reason == "projector":
        c.publication.catalog_projector = None
    elif reason == "collection":
        c.publication.catalog_collection = None
    elif reason == "catalog_publisher":
        c.publication.catalog_publisher = None
    elif reason == "writer":
        c.writer.supports_prepared_publication = False
    elif reason == "materialization":
        c.runtime.dataset_materialization_plans = (object(),)
    elif reason == "aggregate":
        c.kwargs["aggregate_stages"] = (object(),)
    elif reason in ("field_statistics", "qualified_statistics"):
        name = "field_statistics" if reason == "field_statistics" else "op.field_statistics"
        c.kwargs["plan"].stages = (SimpleNamespace(name=name),)
    elif reason == "empty_dataset":
        c.kwargs["manifests"] = (replace(c.kwargs["manifests"][0], expected_episode_count=0),)
    elif reason == "run_cache":
        c.profile.cache = SimpleNamespace(mode=CacheMode.RUN_SCOPED)
        c.publication.output_plan.datasets[0].cache = object()
    elif reason == "default_formats":
        c.profile.publication = None
    elif reason == "jsonl":
        c.profile.publication.annotation_formats = ("jsonl",)
    elif reason == "scope":
        c.resolved[OutputKind.ANNOTATION].store.scope = StorageScope.NODE_LOCAL
    elif reason == "published":
        c.publication.publisher.formal_output_exists.return_value = True
    elif reason == "small_budget":
        c.runtime.runtime_plan.result_processing_memory_budget_bytes = 511 * 1024**2
    assert c.call() is None
    c.factory.assert_not_called()
    c.storage_factory.assert_not_called()
    c.actor.lookup_result_tasks.remote.assert_not_called()
    c.finalize.assert_not_called()
    assert c.accounting.snapshot().restored_episodes == 0
    assert not c.directory.exists()


def test_authenticated_service_shared_storage_uses_worker_replay(orchestration):
    c = orchestration
    c.profile.stores["shared"].provider = "aliyun_oss"
    c.profile.stores["shared"].credential_profile = "private"
    for target in c.resolved.values():
        target.store.scope = StorageScope.SERVICE_SHARED
    assert c.call() is not None
    c.storage_factory.assert_called_once_with(
        c.profile.stores["shared"],
        registry=c.runtime.stores.registry,
        transfer=c.profile.transfer,
        worker_scratch_root=c.profile.worker_scratch_root,
    )
    assert c.factory.call_args.kwargs["max_workers"] == 15
    assert c.accounting.snapshot().restored_episodes == 12


def test_range_publication_records_new_outputs_before_collection_can_fail(orchestration):
    c = orchestration
    c.publication.catalog_publisher.publish.side_effect = RuntimeError("Collection interrupted")
    with pytest.raises(RuntimeError, match="Collection interrupted"):
        c.call()
    recorded = c.kwargs["record_completed_outputs"].call_args_list
    published = c.engine.publish_dataset.call_args_list
    assert len(recorded) == len(published) == 2
    for record, publication in zip(recorded, published, strict=True):
        uri = publication.args[0].metadata.identity.dataset_uri
        assert record.args[0] == uri
        assert record.args[1] is not None
    assert c.events.index("record_completed_outputs") < c.events.index("prepare_catalog")
    c.finalize.assert_not_called()


def test_annotation_disabled_keeps_complete_worker_replay(orchestration):
    c = orchestration
    c.kwargs["plan"].pipeline.stages = ()
    del c.resolved[OutputKind.ANNOTATION]
    original = c.engine.publish_dataset.side_effect
    c.engine.publish_dataset.side_effect = lambda value, **kwargs: (
        original(value, **kwargs)[0],
        None,
    )
    assert c.call() is not None
    assert all(not request.annotation_enabled for request in c.requests)
    assert all(
        call.kwargs["annotations"] is None and call.kwargs["annotation_formats"] == ()
        for call in c.engine.publish_dataset.call_args_list
    )
    assert c.runtime._annotation_publications == []
    assert c.accounting.snapshot().restored_episodes == 12


def test_frame_artifacts_are_published_after_worker_replay_without_shard_decode(
    orchestration, monkeypatch
):
    c = orchestration
    c.writer.frame_detections_enabled = True

    @dataclass(frozen=True)
    class Published:
        row_count: int
        run_id: str
        dataset_id: str
        frame_detection_index_ref: object = None

        def to_dict(self):
            return {"dataset_id": self.dataset_id}

    for manifest in c.manifests:
        c.publications[manifest.dataset_uri] = Published(
            manifest.expected_episode_count, "worker-replay-test", manifest.dataset_id
        )
    appended = []
    published = []

    class Spool:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def append_task(self, task, **kwargs):
            appended.append((task.task_id, kwargs["dataset_uri"]))

    class Publisher:
        def __init__(self, _root):
            pass

        def publish(self, **kwargs):
            published.append(kwargs["dataset_uri"])
            return "index-ref"

    monkeypatch.setattr(governance_writer, "FrameDetectionSpool", Spool)
    monkeypatch.setattr(governance_writer, "FrameDetectionPublisher", Publisher)
    writer = governance_writer.GovernanceSidecarWriter()
    writer.frame_detections_enabled = True
    writer.prepare_sealed_source(
        c.source, run_id="worker-replay-test", governance_plan_fingerprint="a" * 64
    )
    c.writer.publish_replayed_task_artifacts.side_effect = writer.publish_replayed_task_artifacts

    result = c.call()
    assert result is not None
    assert len(appended) == 12
    assert sorted(published) == sorted(manifest.dataset_uri for manifest in c.manifests)
    assert all(item.frame_detection_index_ref == "index-ref" for item in result.output.datasets)


def test_memory_pressure_does_not_start_worker_or_silently_fall_back(orchestration):
    c = orchestration
    error = RuntimeError("host memory pressure")
    c.gate.validate_budget.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        c.call()
    assert caught.value is error
    c.factory.assert_not_called()
    c.actor.lookup_result_tasks.remote.assert_not_called()


def test_missing_committed_task_returns_to_standard_recovery(orchestration):
    c = orchestration
    c.actor.lookup_result_tasks.remote.side_effect = lambda ids: [None] * len(ids)
    assert c.call() is None
    c.factory.assert_not_called()
    assert c.accounting.snapshot().restored_episodes == 0


@pytest.mark.parametrize(
    "field", ["lookup_length", "schema_version", "run_id", "plan_fingerprint", "source_fingerprint"]
)
def test_invalid_checkpoint_lookup_is_not_silently_treated_as_capacity(orchestration, field):
    c = orchestration
    if field == "lookup_length":
        c.actor.lookup_result_tasks.remote.side_effect = lambda ids: []
    else:
        for descriptor in c.descriptors.values():
            descriptor[field] = "other-run" if field in ("run_id", "schema_version") else "f" * 64
    with pytest.raises(DataInvariantError):
        c.call()
    c.factory.assert_not_called()
    c.finalize.assert_not_called()
    assert c.accounting.snapshot().restored_episodes == 0


@pytest.mark.parametrize("stage", ["prepare_datasets", "layout", "publish_dataset"])
def test_capacity_rejection_falls_back_without_finalizing_and_releases_leases(orchestration, stage):
    c = orchestration
    if stage == "layout":
        c.single_files.return_value = False
    else:
        getattr(c.engine, stage).side_effect = ReplayRangeCapacityError("lease exhausted")
    c.engine.reserved_bytes, c.engine.pending_count = 1024, 2
    assert c.call() is None
    attempt = _attempt(c)
    assert attempt["outcome"] == "fallback"
    assert attempt["artifact_cleanup"] == {"status": "complete", "memory_objects_released": 3}
    assert attempt["reserved_final_bytes"] == attempt["pending_final"] == 0
    c.engine.close.assert_called()
    c.engine.cleanup_artifacts.assert_called_once()
    c.finalize.assert_not_called()
    c.writer.finish_prepared_publication.assert_not_called()
    assert c.accounting.snapshot().restored_episodes == 0


@pytest.mark.parametrize(
    "stage",
    [
        "prepare_datasets",
        "publish_dataset",
        "record_completed_outputs",
        "prepare_catalog",
        "retain",
        "catalog_publish",
        "writer_finish",
        "checkpoint_finalize",
        "runtime_cleanup",
        "actor_reclaim",
    ],
)
def test_unexpected_failure_propagates_and_cleans_up_attempt(orchestration, stage):
    c = orchestration
    operation = {
        "prepare_datasets": c.engine.prepare_datasets,
        "publish_dataset": c.engine.publish_dataset,
        "record_completed_outputs": c.kwargs["record_completed_outputs"],
        "prepare_catalog": c.engine.prepare_catalog,
        "retain": c.prepared.retain,
        "catalog_publish": c.publication.catalog_publisher.publish,
        "writer_finish": c.writer.finish_prepared_publication,
        "checkpoint_finalize": c.finalize,
        "runtime_cleanup": c.runtime._cleanup_after_writer,
        "actor_reclaim": c.actor.reclaim_finalized_result_shards.remote,
    }[stage]
    error = RuntimeError(f"failed at {stage}")
    operation.side_effect = error
    c.engine.reserved_bytes, c.engine.pending_count = 1024, 2
    with pytest.raises(RuntimeError) as caught:
        c.call()
    assert caught.value is error
    attempt = _attempt(c)
    assert attempt["outcome"] == "failed"
    assert attempt["artifact_cleanup"]["status"] == "complete"
    assert attempt["reserved_final_bytes"] == attempt["pending_final"] == 0
    c.engine.cleanup_artifacts.assert_called_once()
    assert c.runtime._annotation_publications == []
    assert not (c.directory / "worker-replay.json").exists()
    if stage == "retain":
        c.inputs.close.assert_called_once()
        c.publication.catalog_publisher.publish.assert_not_called()
    if stage in (
        "prepare_datasets",
        "publish_dataset",
        "prepare_catalog",
        "retain",
        "catalog_publish",
        "writer_finish",
    ):
        c.finalize.assert_not_called()


@pytest.mark.parametrize("outcome", ["failed", "fallback", "completed"])
def test_pending_artifact_cleanup_preserves_original_outcome_and_owned_prefix(
    orchestration, outcome, caplog
):
    c = orchestration
    error = (
        ReplayRangeCapacityError("lease exhausted")
        if outcome == "fallback"
        else RuntimeError("worker failed")
    )
    if outcome != "completed":
        c.engine.prepare_datasets.side_effect = error
    c.engine.cleanup_artifacts.side_effect = OSError("storage unavailable")
    if outcome == "failed":
        with pytest.raises(RuntimeError) as caught:
            c.call()
        assert caught.value is error
    else:
        result = c.call()
        assert (result is None) == (outcome == "fallback")
    attempt = _attempt(c)
    assert attempt["outcome"] == outcome
    assert attempt["artifact_cleanup"] == {
        "status": "pending",
        "owned_prefix": c.engine.prefix,
        "error": "storage unavailable",
    }
    assert c.engine.prefix in caplog.text and c.kwargs["run_id"] in caplog.text
    assert attempt["reserved_final_bytes"] == attempt["pending_final"] == 0
    if outcome == "completed":
        report = json.loads((c.directory / "worker-replay.json").read_text())
        assert report["artifact_cleanup"] == attempt["artifact_cleanup"]


def test_incomplete_worker_receipts_cannot_finalize_run(orchestration):
    c = orchestration
    c.engine.receipts[0].artifacts.task_ids = tuple(c.descriptors)[:-1]
    with pytest.raises(ContractError, match="complete Episode partition"):
        c.call()
    c.engine.prepare_catalog.assert_not_called()
    c.finalize.assert_not_called()
    assert _attempt(c)["outcome"] == "failed"


@pytest.mark.parametrize(
    ("budget", "cpus", "workers"),
    [
        (2 * 1024**3, 15, 15),
        (512 * 1024**2, 2, 2),
        (None, 0, 1),
    ],
)
def test_complete_replay_uses_bounded_ranges_existing_accounting_and_publication_order(
    orchestration, monkeypatch, budget, cpus, workers
):
    c = orchestration
    import ray

    monkeypatch.setattr(ray, "cluster_resources", lambda: {"CPU": cpus})
    c.runtime.runtime_plan.result_processing_memory_budget_bytes = budget
    result = c.call()
    total = 16 * 1024**3 if budget is None else budget
    usable = total - min(128 * 1024**2, total // 8)
    memory_budget = min(512 * 1024**2, usable // 4)
    usable -= memory_budget
    assert c.factory.call_args.kwargs["memory_budget_bytes"] == memory_budget
    assert c.factory.call_args.kwargs["max_workers"] == workers
    assert c.factory.call_args.kwargs["budget_bytes"] == usable
    c.gate.validate_budget.assert_called_once_with(total)
    assert [request.catalog_ordinal for request in c.requests] == [0, 0, 1]
    assert [len(request.tasks) for request in c.requests] == [10, 1, 1]
    assert {request.budget_bytes for request in c.requests} == {usable // workers}
    assert sum(len(request.tasks) for request in c.requests) == 12
    assert result.resume == c.accounting.verify_complete()
    assert result.resume.restored_episodes == 12 and result.resume.processed_episodes == 0
    assert result.annotations == tuple(c.runtime._annotation_publications)
    assert len(result.output.datasets) == len(result.annotations) == 2
    assert result.output.total_episodes == 12
    for earlier, later in (
        ("catalog.publish", "writer.finish"),
        ("writer.finish", "checkpoint.finalize"),
        ("checkpoint.finalize", "runtime.cleanup"),
        ("runtime.cleanup", "actor.reclaim"),
    ):
        assert c.events.index(earlier) < c.events.index(later)
    c.finalize.assert_called_once()
    assert c.finalize.call_args.kwargs["output_summary"] == result.output.to_dict()
    c.inputs.close.assert_called_once()
    c.observer.record_resume_accounting.assert_called_once_with(
        result.resume, total_episodes=12, stage_name="checkpoint.worker_replay"
    )
    assert _attempt(c)["outcome"] == "completed"
    report = json.loads((c.directory / "worker-replay.json").read_text())
    assert report["task_count"] == 12 and report["episode_count"] == 12
    assert report["artifact_cleanup"]["status"] == "complete"
    assert report["reserved_final_bytes"] == report["pending_final"] == 0


@pytest.mark.parametrize("orchestration", [999, 9999], indirect=True)
def test_preflight_drops_descriptors_before_worker_and_ranges_load_lazily(
    orchestration, monkeypatch
):
    import weakref
    from dataclasses import fields

    c = orchestration
    alive = weakref.WeakSet()
    peak = [0]
    original = replay.ResultShardDescriptor.from_dict

    class TrackedDescriptor(replay.ResultShardDescriptor):
        pass

    def tracked(cls, raw):
        value = original(raw)
        item = TrackedDescriptor(
            **{field.name: getattr(value, field.name) for field in fields(value)}
        )
        alive.add(item)
        peak[0] = max(peak[0], len(alive))
        return item

    monkeypatch.setattr(replay.ResultShardDescriptor, "from_dict", classmethod(tracked))

    def create_engine(**kwargs):
        assert len(alive) == 0, "preflight retained all committed Task descriptions"
        return c.engine

    original_prepare = c.engine.prepare_datasets.side_effect

    def consume(items, **kwargs):
        for item in items:
            assert len(alive) <= 20, "more than current/previous range retained"
            assert len(item.tasks) <= 10
        return original_prepare((), **kwargs)

    c.factory.side_effect = create_engine
    c.engine.prepare_datasets.side_effect = consume
    assert c.call() is not None
    assert peak[0] <= 256
    (c.directory / "descriptor-memory.json").write_text(
        json.dumps(
            {
                "tasks": c.accounting.total_episodes,
                "retained_descriptors_at_worker_start": 0,
                "peak_descriptors": peak[0],
                "range_bound": 20,
            }
        )
    )
