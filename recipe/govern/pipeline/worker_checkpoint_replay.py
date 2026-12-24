"""Reference-only recovery for complete single-pass checkpoint collections."""

from __future__ import annotations

import logging
import resource
import time
from collections.abc import Callable, Iterator, Sequence
from itertools import islice
from typing import TYPE_CHECKING, Any

from recipe.common.core.errors import DataInvariantError
from recipe.common.observability import RunPhase
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.storage import CacheMode, OutputKind, StorageScope
from recipe.executor.ray_data.executor import ExecutionResult
from recipe.executor.ray_data.memory_pressure import MemoryPressureGate
from recipe.govern.checkpoint.result_shards import ResultShardDescriptor
from recipe.govern.governance.range_publication import replay_uses_single_files
from recipe.govern.governance.range_replay import (
    ReplayRangeCapacityError,
    ReplayRangeRequest,
    ReplayRangeTask,
)
from recipe.govern.pipeline.ray_range_replay import (
    RayReplayRangeExecutor,
    ReplayPublicationTarget,
    ReplayWorkerStorage,
)
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.stages.writers.governance import GovernanceCollectionWriteResult

if TYPE_CHECKING:
    from recipe.common.core.models import DatasetManifest
    from recipe.deployment.checkpoint import CheckpointConfig
    from recipe.govern.checkpoint.run import RunCheckpointRecord
    from recipe.govern.governance.annotation.publication import AnnotationPublishResult
    from recipe.govern.observability.observer import RunObserver
    from recipe.govern.pipeline.planning import ExecutionPlan
    from recipe.govern.pipeline.runtime import Runtime, RuntimeResult, _GovernancePublicationContext
    from recipe.govern.pipeline.task_plan_store import TaskPlanSource
    from recipe.govern.stages.writers.governance import GovernanceSidecarWriter

_LOGGER = logging.getLogger(__name__)


def try_worker_checkpoint_replay(
    runtime: Runtime,
    *,
    writer: GovernanceSidecarWriter,
    plan: ExecutionPlan,
    run_id: str,
    checkpoint_config: CheckpointConfig,
    record: RunCheckpointRecord,
    source: TaskPlanSource,
    manifests: tuple[DatasetManifest, ...],
    publication: _GovernancePublicationContext,
    observer: RunObserver,
    aggregate_stages: Sequence[object],
    actor: Any,
    accounting: TaskStreamAccounting,
    record_completed_outputs: Callable[[str, AnnotationPublishResult | None], None],
) -> RuntimeResult | None:
    """Use Workers only when this attempt has every required committed Task.

    Normal/mixed execution, existing publications and unsupported
    layouts retain the established path. No Recipe or checkpoint protocol changes.
    """
    import ray

    from recipe.govern.checkpoint.run import finalize_run_checkpoint
    from recipe.govern.pipeline.runtime import RuntimeResult

    stores = runtime.stores
    profile = None if stores is None else stores.profile
    projector = publication.catalog_projector
    if (
        profile is None
        or stores is None
        or projector is None
        or publication.catalog_collection is None
        or publication.catalog_publisher is None
        or not writer.supports_prepared_publication
        or runtime.dataset_materialization_plans
        or aggregate_stages
        or any(
            stage.name == "field_statistics" or stage.name.endswith(".field_statistics")
            for stage in plan.stages
        )
        or any(not item.expected_episode_count for item in manifests)
        or (
            profile.cache is not None
            and profile.cache.mode is CacheMode.RUN_SCOPED
            and any(item.cache is not None for item in publication.output_plan.datasets)
        )
    ):
        return None
    formats = (
        ("parquet", "jsonl")
        if profile.publication is None
        else (profile.publication.annotation_formats)
    )
    # JSONL conversion retains its established bounded Writer until its streaming
    # memory lease is integrated. This slice accelerates the authoritative Parquet path.
    from recipe.govern.stages.operators.derivation import DerivationOperator
    from recipe.govern.stages.operators.subtask_annotation import SubtaskAnnotationOperator

    annotation_enabled = any(
        isinstance(stage, (DerivationOperator, SubtaskAnnotationOperator))
        for stage in plan.pipeline.stages
    )
    if annotation_enabled and formats != ("parquet",):
        return None
    if not annotation_enabled:
        formats = ()
    targets = {}
    for manifest in manifests:
        target = publication.output_plan.for_dataset(manifest.dataset_uri)
        gov, annotation = (
            target.require(OutputKind.GOVERNANCE),
            target.require(OutputKind.ANNOTATION) if annotation_enabled else None,
        )
        for resolved in (gov, *((annotation,) if annotation is not None else ())):
            if resolved.store.scope is StorageScope.NODE_LOCAL:
                return None
        if publication.publisher.formal_output_exists(
            manifest, run_id, writer.storage_format, target=gov
        ):
            return None
        targets[manifest.dataset_uri] = (
            ReplayPublicationTarget.freeze(gov, profile.stores[gov.store_name]),
            None
            if annotation is None
            else ReplayPublicationTarget.freeze(annotation, profile.stores[annotation.store_name]),
        )
    budget = runtime.runtime_plan.result_processing_memory_budget_bytes
    total = 16 * 1024**3 if budget is None else budget
    if total < 512 * 1024**2:
        return None
    MemoryPressureGate().validate_budget(total)
    assert checkpoint_config.path is not None
    began, cpu = time.monotonic(), time.process_time()
    engine = None
    report = None
    outcome = "failed"
    try:

        def lookup_descriptors(
            task_ids: tuple[str, ...],
        ) -> tuple[ResultShardDescriptor, ...] | None:
            values = ray.get(actor.lookup_task_commits.remote(list(task_ids)))
            if len(values) != len(task_ids):
                raise DataInvariantError("checkpoint Task lookup length differs")
            descriptors = []
            for raw in values:
                if raw is None or raw["local_inputs"] is not None:
                    return None
                descriptor = ResultShardDescriptor.from_dict(raw["descriptor"])
                if (
                    descriptor.run_id != run_id
                    or descriptor.plan_fingerprint != plan.fingerprint
                    or descriptor.source_fingerprint != record.source_fingerprint
                ):
                    raise DataInvariantError("replay committed Task differs from frozen Run")
                descriptors.append(descriptor)
            return tuple(descriptors)

        # Decide eligibility before publishing anything; only this bounded batch
        # survives each lookup. Range descriptors are fetched again on consumption.
        for manifest in manifests:
            ids = iter(accounting.iter_task_ids(manifest.dataset_id))
            while batch := tuple(islice(ids, 256)):
                if lookup_descriptors(batch) is None:
                    return None
        usable = total - min(128 * 1024**2, total // 8)
        memory_budget = min(512 * 1024**2, usable // 4)
        usable -= memory_budget
        worker_count = max(1, int(ray.cluster_resources().get("CPU", 1)))
        lease = usable // worker_count
        assembly_lease = min(usable, 512 * 1024**2)
        storage = ReplayWorkerStorage(
            next(iter(targets.values()))[0].profile,
            registry=stores.registry,
            transfer=profile.transfer,
            worker_scratch_root=profile.worker_scratch_root,
        )
        engine = RayReplayRangeExecutor(
            checkpoint_path=checkpoint_config.path,
            storage=storage,
            budget_bytes=usable,
            memory_budget_bytes=memory_budget,
            max_workers=worker_count,
            output_prefix=f".checkpoint-replay/{run_id}",
        )
        ordered = sorted(manifests, key=lambda item: item.dataset_uri)

        def requests() -> Iterator[ReplayRangeRequest]:
            for ordinal, manifest in enumerate(ordered):
                tasks = iter(source.iter_dataset_tasks(manifest))
                while chunk := tuple(islice(tasks, 10)):
                    descriptors = lookup_descriptors(tuple(task.task_id for task in chunk))
                    if descriptors is None:
                        raise DataInvariantError("checkpoint Tasks changed after replay preflight")
                    yield ReplayRangeRequest(
                        manifest,
                        tuple(
                            ReplayRangeTask(task, descriptor)
                            for task, descriptor in zip(chunk, descriptors, strict=True)
                        ),
                        ordinal,
                        writer.get_prepared_identity(manifest.dataset_uri),
                        writer.catalog_query_profile,
                        plan.fingerprint,
                        record.source_fingerprint,
                        lease,
                        annotation_enabled=annotation_enabled,
                    )

        datasets, publications, annotations = [], [], []
        manifests_by_uri = {item.dataset_uri: item for item in manifests}
        for value in engine.prepare_datasets(requests(), assembly_budget_bytes=assembly_lease):
            if not replay_uses_single_files(
                value,
                governance_rows=publication.publisher.single_file_row_limit,
                governance_bytes=publication.publisher.single_file_size_limit,
            ):
                raise ReplayRangeCapacityError("replay needs configured sharded publication")
            dataset_uri = value.metadata.identity.dataset_uri
            gov_target, ann_target = targets[dataset_uri]
            gov_result, ann = engine.publish_dataset(
                value,
                governance=gov_target,
                annotations=ann_target,
                annotation_formats=formats,
                governance_rows=publication.publisher.single_file_row_limit,
                governance_bytes=publication.publisher.single_file_size_limit,
                budget_bytes=assembly_lease,
            )
            gov_result = writer.publish_replayed_task_artifacts(
                dataset_uri,
                gov_result,
                tasks=source.iter_dataset_tasks(manifests_by_uri[dataset_uri]),
                output_plan=publication.output_plan,
                scratch_root=runtime.runtime_plan.effective_driver_work_root,
            )
            record_completed_outputs(value.metadata.identity.dataset_uri, ann)
            datasets.append(value)
            publications.append(gov_result)
            if ann is not None:
                annotations.append(ann)
        for receipt in engine.receipts:
            for task_id in receipt.artifacts.task_ids:
                accounting.account_task("restored", task_id)
        resume = accounting.verify_complete()
        observer.record_resume_accounting(
            resume,
            total_episodes=source.collection.episode_count,
            stage_name="checkpoint.worker_replay",
        )
        replay_seconds = time.monotonic() - began
        observer.stage(RunPhase.FINALIZING, "writer.finalize")
        prepared = engine.prepare_catalog(
            tuple(datasets),
            profile=writer.catalog_query_profile,
            shard_row_limit=projector.shard_row_limit,
            row_group_size=projector.row_group_size,
        )
        inputs = engine.memory.build()
        try:
            projection = prepared.retain(inputs, projector.output_directory)
        finally:
            inputs.close()
        catalog = publication.catalog_publisher.publish(
            projection,
            collection=publication.catalog_collection,
        )
        output = writer.finish_prepared_publication(
            GovernanceCollectionWriteResult(
                tuple(publications), (catalog,), dataset_reports=writer.dataset_reports
            ),
            projection=projection,
        )
        output = runtime._publish_checkpoint_quality_reports(
            writer,
            publication,
            output,
            run_id=run_id,
            checkpoint_path=checkpoint_config.path,
            source=source,
            actor=actor,
        )
        finalize_run_checkpoint(
            checkpoint_config.path, record=record, output_summary=output.to_checkpoint_dict()
        )
        cleanup = runtime._cleanup_after_writer(run_id)
        ray.get(actor.reclaim_finalized_result_shards.remote())
        runtime._annotation_publications.extend(annotations)
        report = {
            "schema_version": "1",
            "mode": "worker_checkpoint_ranges",
            "transport": "bounded_memory",
            "task_count": source.collection.task_count,
            "episode_count": source.collection.episode_count,
            "replay_seconds": replay_seconds,
            "replay_tasks_per_second": source.collection.task_count / replay_seconds,
            "complete_seconds": time.monotonic() - began,
            "driver_process_cpu_seconds": time.process_time() - cpu,
            "driver_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "budget_bytes": total,
            "peak_reserved_bytes": engine.peak_reserved_bytes,
            "reserved_final_bytes": engine.reserved_bytes,
            "pending_final": engine.pending_count,
            "worker_pids": sorted({receipt.pid for receipt in engine.receipts}),
            "worker_node_ids": sorted({receipt.node_id for receipt in engine.receipts}),
            "source_paths": sorted({receipt.source_path for receipt in engine.receipts}),
            "source_sha256": sorted({receipt.source_sha256 for receipt in engine.receipts}),
            "worker_cpu_seconds_sum": sum(
                receipt.artifacts.cpu_seconds for receipt in engine.receipts
            ),
            "range_count": len(engine.receipts),
            "copy_rpc_seconds_sum": engine.copy_rpc_seconds,
            "prepare_rpc_seconds_sum": engine.prepare_rpc_seconds,
            "preparation_trace": engine.preparation_trace,
        }
        write_json_object_atomic(
            runtime._require_context().layout.directory / "worker-replay.json", report
        )
        outcome = "completed"
        return RuntimeResult(
            run_id,
            plan,
            ExecutionResult((), (), ()),
            output,
            resume,
            cleanup,
            annotations=tuple(annotations),
        )
    except ReplayRangeCapacityError as error:
        outcome = "fallback"
        _LOGGER.info(
            "Worker replay lease/layout requires standard recovery run_id=%s reason=%s",
            run_id,
            error,
        )
        return None
    finally:
        if engine is not None:
            engine.close()
            cleanup_started = time.monotonic()
            try:
                removed = engine.cleanup_artifacts()
                artifact_cleanup = {"status": "complete", "memory_objects_released": removed}
            except Exception as error:
                artifact_cleanup = {
                    "status": "pending",
                    "owned_prefix": engine.prefix,
                    "error": str(error),
                }
                _LOGGER.warning(
                    "Worker replay staging cleanup pending run_id=%s prefix=%s",
                    run_id,
                    engine.prefix,
                    exc_info=True,
                )
            finally:
                engine.close()
            if report is not None:
                report["artifact_cleanup"] = artifact_cleanup
                report["artifact_cleanup_seconds"] = time.monotonic() - cleanup_started
                report["memory_transport"] = engine.memory_summary
            write_json_object_atomic(
                runtime._require_context().layout.directory / "worker-replay-attempt.json",
                {
                    "schema_version": "1",
                    "outcome": outcome,
                    "artifact_cleanup": artifact_cleanup,
                    "complete_seconds": time.monotonic() - began,
                    "received_task_count": sum(
                        len(receipt.artifacts.task_ids) for receipt in engine.receipts
                    ),
                    "peak_reserved_bytes": engine.peak_reserved_bytes,
                    "reserved_final_bytes": engine.reserved_bytes,
                    "pending_final": engine.pending_count,
                },
            )
        if report is not None:
            report["complete_seconds"] = time.monotonic() - began
            report["driver_process_cpu_seconds"] = time.process_time() - cpu
            write_json_object_atomic(
                runtime._require_context().layout.directory / "worker-replay.json", report
            )
