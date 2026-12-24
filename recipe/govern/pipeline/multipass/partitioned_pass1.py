"""Dataset-scoped Pass 1 publication using the existing bounded Task executor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.govern.checkpoint.result_spool_v2 import ResultSpoolV2
from recipe.govern.pipeline.multipass.inline_provider import InlineEvidenceStore
from recipe.govern.pipeline.multipass.inline_sink import (
    InlineEvidenceProjection,
    InlineEvidenceSink,
)
from recipe.govern.pipeline.multipass.models import digest_json
from recipe.govern.pipeline.multipass.pass1 import (
    _PASS1_COMPLETION_FILENAME,
    InlineEvidencePass1Runner,
    Pass1RunResult,
    Pass1SegmentCompletion,
    _build_pass1_pipeline,
    _commit_completion,
    _execute_tasks,
    _execution_from_summary,
    _first_pass_segments,
    _iter_attempts,
    _load_completion,
    _open_terminal_spool,
    _raise_terminal_summary,
    _summarize_terminal_records,
    _terminal_spool_digest,
    _validate_completion_identity,
    _validate_completion_outputs,
    compute_frozen_source_identity,
)
from recipe.govern.pipeline.multipass.planner import FrozenPlanIdentity
from recipe.govern.pipeline.multipass.task_state import TaskStateStore, task_state_identity
from recipe.govern.pipeline.planning import ExecutionPlan, compile_execution_plan
from recipe.govern.pipeline.task_plan_store import TaskPlanSource
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage


@dataclass(slots=True)
class _DatasetPass1:
    source: TaskPlanSource
    source_fingerprint: str
    identity: FrozenPlanIdentity
    provider: InlineEvidenceStore
    state: TaskStateStore
    spool: ResultSpoolV2
    expected_completion: dict[str, str]
    result: Pass1RunResult | None = None


def run_partitioned_pass1(
    runner: InlineEvidencePass1Runner,
    recipe: GovernSpec | str | Path,
    *,
    provider_path: str | Path,
    run_id: str,
    frozen_plan: TaskPlanSource,
    dataset_completion_consumer: Callable[[Pass1RunResult], None],
    state_storage: TaskStateStorage | None = None,
    prepared_reader: LeRobotReader | None = None,
    episode_progress: Callable[[int, bool], None] | None = None,
) -> tuple[Pass1RunResult, ...]:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ConfigurationError("run_id must not be empty")
    loaded = recipe if isinstance(recipe, GovernSpec) else GovernSpec.from_yaml(recipe)
    components = loaded.bind(runner.registry)
    if not isinstance(components.reader, LeRobotReader):
        raise ConfigurationError("partitioned Pass 1 requires LeRobotReader")
    reader = prepared_reader or components.reader
    from recipe.executor.ray_data.model_revisions import freeze_worker_model_revisions

    inventory = components.compile_stage_inventory(name=loaded.name)
    freeze_worker_model_revisions(inventory.stages, runner.executor, runner.cluster_client)
    plan = compile_execution_plan(
        recipe=loaded,
        components=components,
        pipeline=inventory,
        enable_auto_fusion=runner.executor.enable_auto_fusion,
        max_failed_episode_ratio=runner.max_failed_episode_ratio,
    )
    pass1, converge = _first_pass_segments(plan)
    projection = converge.provider
    if not isinstance(projection, InlineEvidenceProjection):
        raise ConfigurationError("partitioned Pass 1 requires inline_evidence")
    if not frozen_plan.manifests:
        return ()
    root = Path(provider_path).expanduser().resolve()
    contexts: dict[str, _DatasetPass1] = {}
    completed: set[str] = set()

    def finish(dataset_id: str) -> None:
        context = contexts[dataset_id]
        if context.result is not None:
            return
        context.result = _complete_dataset(
            context,
            plan=plan,
            projection=projection,
        )
        if context.result.resumed and episode_progress is not None:
            episode_progress(context.identity.total_count, True)
        completed.add(dataset_id)
        # The consumer only publishes a small ready reference; downstream work is separate.
        dataset_completion_consumer(context.result)

    try:
        for manifest in frozen_plan.manifests:
            source = frozen_plan.select_dataset(manifest.dataset_id)
            source_fingerprint, identity = compute_frozen_source_identity(source)
            provider = InlineEvidenceStore(root / manifest.dataset_id)
            state = TaskStateStore(
                provider.root / "task-state",
                run_id=run_id,
                segment=pass1.name,
                plan_digest=digest_json({"source": source_fingerprint, "plan": plan.fingerprint}),
                storage=state_storage,
                dataset_id=manifest.dataset_id,
            )
            expected = {
                "run_id": run_id,
                "segment": pass1.name,
                "execution_plan_fingerprint": plan.fingerprint,
                "source_fingerprint": source_fingerprint,
                "dataset_catalog_digest": identity.dataset_catalog_digest,
                "episode_index_manifest_digest": identity.episode_index_manifest_digest,
                "projection_fingerprint": projection.fingerprint,
            }
            spool = _open_terminal_spool(
                provider.root / "terminal-spool",
                run_id=run_id,
                source_fingerprint=digest_json({**expected, "schema_version": "2"}),
            )
            context = _DatasetPass1(
                source, source_fingerprint, identity, provider, state, spool, expected
            )
            contexts[manifest.dataset_id] = context
            if (
                provider.root / _PASS1_COMPLETION_FILENAME
            ).exists() or source.collection.task_count == 0:
                finish(manifest.dataset_id)

        if len(completed) != len(contexts):
            sink = InlineEvidenceSink(
                store=InlineEvidenceStore(root),
                run_id=run_id,
                segment=pass1.name,
                projection=projection,
                dataset_manifests=frozen_plan.manifests,
                dataset_ordinals=frozen_plan.dataset_ordinals,
                capture_state=True,
            )
            pipeline = _build_pass1_pipeline(
                plan=plan,
                segment=pass1,
                reader=reader,
                components=components,
                sink=sink,
            )
            first = next(iter(contexts.values()))
            _execute_tasks(
                frozen_plan=frozen_plan,
                pipeline=pipeline,
                failure_policy=plan.failure_policy,
                executor=runner.executor,
                cluster_client=runner.cluster_client,
                spool=first.spool,
                run_id=run_id,
                state_store=first.state,
                evidence_store=first.provider,
                partitions={
                    key: (item.spool, item.state, item.provider) for key, item in contexts.items()
                },
                completed_datasets=completed,
                dataset_completion_consumer=finish,
                ownership_root=root,
                before_admit=None if state_storage is None else state_storage.before_admit,
                episode_progress=episode_progress,
            )
        missing = set(contexts) - completed
        if missing:
            raise DataInvariantError(
                f"Pass 1 Dataset completion notification missing: {sorted(missing)}"
            )
        results = []
        for context in contexts.values():
            if context.result is None:
                raise DataInvariantError("Pass 1 completed Dataset lacks its result")
            results.append(context.result)
        return tuple(results)
    finally:
        for context in contexts.values():
            context.spool.close()


def _complete_dataset(
    context: _DatasetPass1,
    *,
    plan: ExecutionPlan,
    projection: InlineEvidenceProjection,
) -> Pass1RunResult:
    spool, store, state = context.spool, context.provider, context.state
    if (
        sum(receipt.episode_count for receipt in spool.receipts)
        != context.source.collection.task_count
    ):
        raise DataInvariantError("Pass 1 Dataset terminal receipts do not cover every frozen Task")
    summary = _summarize_terminal_records(spool)
    _raise_terminal_summary(
        summary,
        store=store,
        spool=spool,
        run_id=context.expected_completion["run_id"],
        segment=context.expected_completion["segment"],
    )
    rows = 0
    for manifest in context.source.manifests:
        for task in context.source.iter_dataset_tasks(manifest):
            for _ in state.iter_states(
                task.task_id, task_digest=task_state_identity(task.episode_refs)
            ):
                rows += 1
    if rows != context.identity.total_count:
        raise DataInvariantError("Pass 1 Dataset states do not cover every frozen Episode")
    completion_path = store.root / _PASS1_COMPLETION_FILENAME
    resumed = completion_path.exists()
    if resumed:
        completion = _load_completion(completion_path)
        _validate_completion_identity(completion, context.expected_completion, path=completion_path)
        if not spool.is_committed:
            raise DataInvariantError("Pass 1 Dataset completion references uncommitted spool")
        provider = store.load_manifest(validate_shards=True)
        _validate_completion_outputs(
            completion,
            spool_digest=_terminal_spool_digest(spool),
            provider_digest=provider.manifest_digest,
            state_digest=state.validate(),
            path=completion_path,
        )
    else:
        spool.commit()
        provider = store.commit(
            run_id=context.expected_completion["run_id"],
            segment=context.expected_completion["segment"],
            source_fingerprint=context.source_fingerprint,
            dataset_catalog_digest=context.identity.dataset_catalog_digest,
            episode_index_manifest_digest=context.identity.episode_index_manifest_digest,
            payload_schema_name=projection.payload_schema_name,
            payload_schema_version=projection.payload_schema_version,
            attempts=_iter_attempts(spool),
            frozen_plan=context.source,
        )
        completion = Pass1SegmentCompletion(
            **context.expected_completion,
            descriptor_spool_manifest_digest=_terminal_spool_digest(spool),
            provider_manifest_digest=provider.manifest_digest,
            state_manifest_digest=state.commit(),
        )
        _commit_completion(completion_path, completion)
    return Pass1RunResult(
        run_id=context.expected_completion["run_id"],
        segment=context.expected_completion["segment"],
        plan=plan,
        source_fingerprint=context.source_fingerprint,
        frozen_plan_identity=context.identity,
        provider_manifest=provider,
        completion=completion,
        execution=_execution_from_summary(summary),
        resumed=resumed,
        input_data_summary=context.source.input_data_summary,
        state_root=str(state.root),
        state_plan_digest=state.plan_digest,
        state_manifest_digest=completion.state_manifest_digest,
    )
