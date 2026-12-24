"""Task-stream Ray execution and completion-last publication for Pass 1."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from recipe.common.core.errors import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    FailurePolicy,
    WorkerExecutionError,
)
from recipe.common.core.models import DatasetManifest, Episode
from recipe.common.core.registry import ComponentRegistry
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import EpisodeRefTask, EpisodeTask, FailedTask, SkippedTask
from recipe.common.observability.status.input_data import InputDataSummary
from recipe.common.utils.filesystem import fsync_directory, sha256_file
from recipe.executor.cluster import ClusterClient, ClusterContext
from recipe.executor.oom import OomCircuitBreakerError, extract_oom_evidence
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
from recipe.govern.checkpoint.result_spool_v2 import (
    DEFAULT_RESULT_BUFFER_MAX_BYTES,
    DEFAULT_RESULT_RECORD_MAX_BYTES,
    DEFAULT_RESULT_SHARD_MAX_BYTES,
    ResultSpoolV2,
)
from recipe.govern.pipeline import Pipeline
from recipe.govern.pipeline.multipass._diagnostics import (
    collect_field_mismatches,
    format_field_mismatches,
)
from recipe.govern.pipeline.multipass.episode_state import capture_episode_baseline
from recipe.govern.pipeline.multipass.inline_provider import (
    InlineEvidenceAttempt,
    InlineEvidenceStore,
)
from recipe.govern.pipeline.multipass.inline_sink import (
    InlineEvidenceProjection,
    InlineEvidenceSink,
    build_logical_shard_id,
)
from recipe.govern.pipeline.multipass.models import canonical_json_bytes, digest_json
from recipe.govern.pipeline.multipass.planner import FrozenPlanIdentity, compute_episode_index_row
from recipe.govern.pipeline.multipass.provider import ProviderManifest
from recipe.govern.pipeline.multipass.retry_policy import allows_pipeline_rebuild
from recipe.govern.pipeline.multipass.task_state import (
    Pass1TaskPayload,
    TaskStateStore,
    task_state_identity,
)
from recipe.govern.pipeline.planning import (
    ConvergeSegment,
    ExecutionPlan,
    PipelineSegment,
    compile_execution_plan,
)
from recipe.govern.pipeline.task_ownership import TaskOwnershipIndex
from recipe.govern.pipeline.task_plan_store import TaskPlanInput, TaskPlanSource, TaskPlanStore
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import BoundGovernComponents, GovernSpec
from recipe.govern.stages.readers import LeRobotReader

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

PASS1_COMPLETION_SCHEMA_VERSION = "2"
_PASS1_COMPLETION_FILENAME = "pass1-segment-completion.json"
_TERMINAL_DIAGNOSTIC_FILENAME = "diagnostics/pass1-terminal.json"
_DIAGNOSTIC_SAMPLE_LIMIT = 20


@dataclass(frozen=True, slots=True)
class Pass1SegmentCompletion:
    """Strong identity binding for one committed Pass 1 provider segment."""

    run_id: str
    segment: str
    execution_plan_fingerprint: str
    source_fingerprint: str
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    projection_fingerprint: str
    descriptor_spool_manifest_digest: str
    provider_manifest_digest: str
    state_manifest_digest: str
    status: str = "committed"
    schema_version: str = PASS1_COMPLETION_SCHEMA_VERSION
    completion_digest: str = ""

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "segment",
            "execution_plan_fingerprint",
            "source_fingerprint",
            "dataset_catalog_digest",
            "episode_index_manifest_digest",
            "projection_fingerprint",
            "descriptor_spool_manifest_digest",
            "provider_manifest_digest",
            "state_manifest_digest",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.status != "committed":
            raise ValueError("Pass 1 completion status must be 'committed'")
        if self.schema_version != PASS1_COMPLETION_SCHEMA_VERSION:
            raise ValueError(f"unsupported Pass 1 completion schema {self.schema_version!r}")
        expected = self.compute_digest()
        if self.completion_digest and self.completion_digest != expected:
            raise ValueError(
                "Pass 1 completion digest does not match contents: "
                f"stored_completion_digest={self.completion_digest!r}, "
                f"computed_completion_digest={expected!r}"
            )
        object.__setattr__(self, "completion_digest", expected)

    def payload(self) -> dict[str, object]:
        return {
            "dataset_catalog_digest": self.dataset_catalog_digest,
            "descriptor_spool_manifest_digest": self.descriptor_spool_manifest_digest,
            "episode_index_manifest_digest": self.episode_index_manifest_digest,
            "execution_plan_fingerprint": self.execution_plan_fingerprint,
            "projection_fingerprint": self.projection_fingerprint,
            "provider_manifest_digest": self.provider_manifest_digest,
            "state_manifest_digest": self.state_manifest_digest,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "source_fingerprint": self.source_fingerprint,
            "status": self.status,
        }

    def compute_digest(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "completion_digest": self.completion_digest}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> Pass1SegmentCompletion:
        expected = {
            "completion_digest",
            "dataset_catalog_digest",
            "descriptor_spool_manifest_digest",
            "episode_index_manifest_digest",
            "execution_plan_fingerprint",
            "projection_fingerprint",
            "provider_manifest_digest",
            "state_manifest_digest",
            "run_id",
            "schema_version",
            "segment",
            "source_fingerprint",
            "status",
        }
        if set(raw) != expected:
            raise ValueError("invalid Pass 1 completion fields")
        try:
            return cls(
                run_id=cast(str, raw["run_id"]),
                segment=cast(str, raw["segment"]),
                execution_plan_fingerprint=cast(str, raw["execution_plan_fingerprint"]),
                source_fingerprint=cast(str, raw["source_fingerprint"]),
                dataset_catalog_digest=cast(str, raw["dataset_catalog_digest"]),
                episode_index_manifest_digest=cast(str, raw["episode_index_manifest_digest"]),
                projection_fingerprint=cast(str, raw["projection_fingerprint"]),
                descriptor_spool_manifest_digest=cast(str, raw["descriptor_spool_manifest_digest"]),
                provider_manifest_digest=cast(str, raw["provider_manifest_digest"]),
                state_manifest_digest=cast(str, raw["state_manifest_digest"]),
                status=cast(str, raw["status"]),
                schema_version=cast(str, raw["schema_version"]),
                completion_digest=cast(str, raw["completion_digest"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid Pass 1 completion: {error}") from error


@dataclass(frozen=True, slots=True)
class Pass1RunResult:
    """Committed provider plus bounded terminal accounting for one Pass 1."""

    run_id: str
    segment: str
    plan: ExecutionPlan
    source_fingerprint: str
    frozen_plan_identity: FrozenPlanIdentity
    provider_manifest: ProviderManifest
    completion: Pass1SegmentCompletion
    execution: ExecutionResult
    resumed: bool
    input_data_summary: InputDataSummary | None = None
    state_root: str | None = None
    state_plan_digest: str | None = None
    state_manifest_digest: str | None = None


class Pass1TerminalError(DataInvariantError):
    """Raised after full Pass 1 terminal details and a bounded diagnostic are durable."""

    def __init__(self, message: str, *, diagnostic_path: str, spool_path: str) -> None:
        self.diagnostic_path = diagnostic_path
        self.spool_path = spool_path
        super().__init__(f"{message}; diagnostic={diagnostic_path}; spool={spool_path}")


@dataclass(frozen=True, slots=True)
class _Pass1ReadProperties:
    deterministic: bool = True
    idempotent: bool = True
    has_side_effects: bool = False
    allows_retry: bool = True
    allows_task_skip: bool = False


class _Pass1ReadSource(Stage[EpisodeRefTask, EpisodeTask]):
    """Read frozen refs from the Task stream while acting as the segment source Stage."""

    def __init__(self, reader: LeRobotReader, *, segment: str) -> None:
        super().__init__(name=f"{segment}.read", role=StageRole.SOURCE)
        self.reader = reader
        self.properties = _Pass1ReadProperties()

    def process(self, task: EpisodeRefTask) -> EpisodeTask:
        result = self.reader.read_episode_task(task)
        for episode in result.episodes:
            episode.metadata["_multipass_baseline"] = capture_episode_baseline(episode)
        return result


@dataclass(frozen=True, slots=True)
class _TerminalSummary:
    attempts: int
    failures: int
    skipped: int
    samples: Mapping[str, tuple[Mapping[str, object], ...]]


class InlineEvidencePass1Runner:
    """Execute the first PipelineSegment from a bounded Task stream."""

    def __init__(
        self,
        *,
        registry: ComponentRegistry | None = None,
        cluster_client: ClusterContext | None = None,
        executor: RayDataExecutor | None = None,
        components: BoundGovernComponents | None = None,
        max_failed_episode_ratio: float | None = None,
    ) -> None:
        self.registry = registry or create_builtin_registry()
        self.cluster_client = cluster_client or ClusterClient()
        self.executor = executor or RayDataExecutor()
        self.components = components
        self.max_failed_episode_ratio = max_failed_episode_ratio

    def run_partitioned(
        self,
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
        """Publish each Dataset as ready while one bounded Task pipeline continues."""
        from recipe.govern.pipeline.multipass.partitioned_pass1 import run_partitioned_pass1

        return run_partitioned_pass1(
            self,
            recipe,
            provider_path=provider_path,
            run_id=run_id,
            frozen_plan=frozen_plan,
            dataset_completion_consumer=dataset_completion_consumer,
            state_storage=state_storage,
            prepared_reader=prepared_reader,
            episode_progress=episode_progress,
        )

    def run(
        self,
        recipe: GovernSpec | str | Path,
        *,
        provider_path: str | Path,
        run_id: str,
    ) -> Pass1RunResult:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ConfigurationError("run_id must not be empty")
        loaded = recipe if isinstance(recipe, GovernSpec) else GovernSpec.from_yaml(recipe)
        components = self.components if self.components is not None else loaded.bind(self.registry)
        if not isinstance(components.reader, LeRobotReader):
            raise ConfigurationError("InlineEvidencePass1Runner requires LeRobotReader")
        from recipe.executor.ray_data.model_revisions import freeze_worker_model_revisions

        inventory = components.compile_stage_inventory(name=loaded.name)
        freeze_worker_model_revisions(inventory.stages, self.executor, self.cluster_client)
        plan = compile_execution_plan(
            recipe=loaded,
            components=components,
            pipeline=inventory,
            enable_auto_fusion=self.executor.enable_auto_fusion,
            max_failed_episode_ratio=self.max_failed_episode_ratio,
        )
        pass1, converge = _first_pass_segments(plan)
        projection = converge.provider
        if not isinstance(projection, InlineEvidenceProjection):
            raise ConfigurationError(
                "InlineEvidencePass1Runner requires converge.provider.type=inline_evidence"
            )
        task_source = components.reader.freeze_task_plan()
        store = InlineEvidenceStore(provider_path)
        task_store = TaskPlanStore(store.root / "task-plan")
        if (task_store.root / "collection.v3.seal.json").exists():
            frozen_plan = task_store.open_source()
            if frozen_plan.source_identity != task_source.source_identity:
                raise DataInvariantError("Pass 1 Task plan source identity differs")
        else:
            frozen_plan = task_store.prepare(
                task_source,
                memory_budget_bytes=0,
                force_spill=True,
            ).source
        from recipe.govern.operator_resources import bind_opensearch_source

        bind_opensearch_source(components, frozen_plan)
        source_fingerprint, frozen_identity = compute_frozen_source_identity(frozen_plan)
        state_store = TaskStateStore(
            store.root / "task-state",
            run_id=run_id,
            segment=pass1.name,
            plan_digest=digest_json({"source": source_fingerprint, "plan": plan.fingerprint}),
        )

        descriptor_identity = digest_json(
            {
                "dataset_catalog_digest": frozen_identity.dataset_catalog_digest,
                "episode_index_manifest_digest": frozen_identity.episode_index_manifest_digest,
                "execution_plan_fingerprint": plan.fingerprint,
                "projection_fingerprint": projection.fingerprint,
                "run_id": run_id,
                "schema_version": "2",
                "segment": pass1.name,
                "source_fingerprint": source_fingerprint,
            }
        )
        spool = _open_terminal_spool(
            store.root / "terminal-spool",
            run_id=run_id,
            source_fingerprint=descriptor_identity,
        )
        expected_completion = {
            "run_id": run_id,
            "segment": pass1.name,
            "execution_plan_fingerprint": plan.fingerprint,
            "source_fingerprint": source_fingerprint,
            "dataset_catalog_digest": frozen_identity.dataset_catalog_digest,
            "episode_index_manifest_digest": frozen_identity.episode_index_manifest_digest,
            "projection_fingerprint": projection.fingerprint,
        }
        completion_path = store.root / _PASS1_COMPLETION_FILENAME
        if completion_path.is_file():
            completion = _load_completion(completion_path)
            _validate_completion_identity(completion, expected_completion, path=completion_path)
            if not spool.is_committed:
                raise DataInvariantError(
                    "Pass 1 completion references an uncommitted terminal spool"
                )
            provider_manifest = store.load_manifest(validate_shards=True)
            _validate_completion_outputs(
                completion,
                spool_digest=_terminal_spool_digest(spool),
                provider_digest=provider_manifest.manifest_digest,
                state_digest=state_store.validate(),
                path=completion_path,
            )
            summary = _summarize_terminal_records(spool)
            _raise_terminal_summary(
                summary, store=store, spool=spool, run_id=run_id, segment=pass1.name
            )
            return Pass1RunResult(
                run_id=run_id,
                segment=pass1.name,
                plan=plan,
                source_fingerprint=source_fingerprint,
                frozen_plan_identity=frozen_identity,
                provider_manifest=provider_manifest,
                completion=completion,
                execution=_execution_from_summary(summary),
                resumed=True,
                input_data_summary=frozen_plan.collection.input_data_summary,
                state_root=str(state_store.root),
                state_plan_digest=state_store.plan_digest,
                state_manifest_digest=completion.state_manifest_digest,
            )

        sink = InlineEvidenceSink(
            store=store,
            run_id=run_id,
            segment=pass1.name,
            projection=projection,
            dataset_manifests=frozen_plan.manifests,
            capture_state=True,
        )
        pipeline = _build_pass1_pipeline(
            plan=plan,
            segment=pass1,
            reader=components.reader,
            components=components,
            sink=sink,
        )
        _execute_tasks(
            frozen_plan=frozen_plan,
            pipeline=pipeline,
            failure_policy=plan.failure_policy,
            executor=self.executor,
            cluster_client=self.cluster_client,
            spool=spool,
            run_id=run_id,
            state_store=state_store,
            evidence_store=store,
        )
        spool.commit()
        summary = _summarize_terminal_records(spool)
        _raise_terminal_summary(
            summary,
            store=store,
            spool=spool,
            run_id=run_id,
            segment=pass1.name,
        )
        provider_manifest = store.commit(
            run_id=run_id,
            segment=pass1.name,
            source_fingerprint=source_fingerprint,
            dataset_catalog_digest=frozen_identity.dataset_catalog_digest,
            episode_index_manifest_digest=frozen_identity.episode_index_manifest_digest,
            payload_schema_name=projection.payload_schema_name,
            payload_schema_version=projection.payload_schema_version,
            attempts=_iter_attempts(spool),
            frozen_plan=frozen_plan,
        )
        completion = Pass1SegmentCompletion(
            **expected_completion,
            descriptor_spool_manifest_digest=_terminal_spool_digest(spool),
            provider_manifest_digest=provider_manifest.manifest_digest,
            state_manifest_digest=state_store.commit(),
        )
        _commit_completion(completion_path, completion)
        return Pass1RunResult(
            run_id=run_id,
            segment=pass1.name,
            plan=plan,
            source_fingerprint=source_fingerprint,
            frozen_plan_identity=frozen_identity,
            provider_manifest=provider_manifest,
            completion=completion,
            execution=_execution_from_summary(summary),
            resumed=False,
            input_data_summary=frozen_plan.collection.input_data_summary,
            state_root=str(state_store.root),
            state_plan_digest=state_store.plan_digest,
            state_manifest_digest=completion.state_manifest_digest,
        )


def _first_pass_segments(plan: ExecutionPlan) -> tuple[PipelineSegment, ConvergeSegment]:
    if len(plan.segments) < 2:
        raise ConfigurationError("Pass 1 runner requires a Recipe containing converge")
    pass1, converge = plan.segments[:2]
    if not isinstance(pass1, PipelineSegment) or pass1.sink != "provider_sink":
        raise ConfigurationError("execution plan does not start with a provider PipelineSegment")
    if not isinstance(converge, ConvergeSegment):
        raise ConfigurationError("execution plan Pass 1 is not followed by Converge")
    if pass1.source != "reader":
        raise ConfigurationError("first provider PipelineSegment must use the Reader source")
    return pass1, converge


def _build_pass1_pipeline(
    *,
    plan: ExecutionPlan,
    segment: PipelineSegment,
    reader: LeRobotReader,
    components: BoundGovernComponents,
    sink: InlineEvidenceSink,
) -> Pipeline:
    read_index = next(
        (
            index
            for index in segment.stage_indexes
            if plan.pipeline.stages[index].name == reader.RESUME_STAGE_NAME
        ),
        None,
    )
    if read_index is None:
        raise ContractError("Pass 1 segment does not contain the Reader resume boundary")
    processors = tuple(
        plan.pipeline.stages[index] for index in segment.stage_indexes if index > read_index
    )
    if any(stage.role is not StageRole.PROCESSOR for stage in processors):
        raise ContractError("Pass 1 segment contains a non-processor Stage after the Reader")
    producer_names = {stage.name for stage in processors}
    validators: list[tuple[str, Callable[[Episode, object], object]]] = []
    for entry in components.pipeline_components:
        declare = getattr(entry.component, "pass1_result_validators", None)
        if declare is not None:
            validators.extend(
                (name, validate) for name, validate in declare().items() if name in producer_names
            )
    sink.result_validators = tuple(validators)
    return Pipeline.from_stages(
        (_Pass1ReadSource(reader, segment=segment.name), *processors, sink),
        name=f"{plan.name}.{segment.name}",
    )


def _execute_tasks(
    *,
    frozen_plan: TaskPlanSource,
    pipeline: Pipeline,
    failure_policy: FailurePolicy,
    executor: RayDataExecutor,
    cluster_client: ClusterContext,
    spool: ResultSpoolV2,
    run_id: str,
    before_admit: Callable[[], None] | None = None,
    state_store: TaskStateStore,
    evidence_store: InlineEvidenceStore,
    partitions: Mapping[str, tuple[ResultSpoolV2, TaskStateStore, InlineEvidenceStore]]
    | None = None,
    completed_datasets: set[str] | None = None,
    dataset_completion_consumer: Callable[[str], None] | None = None,
    ownership_root: Path | None = None,
    episode_progress: Callable[[int, bool], None] | None = None,
) -> None:
    retry_allowed = allows_pipeline_rebuild(pipeline)
    pending = TaskOwnershipIndex(
        (spool.root if ownership_root is None else ownership_root) / "attempt-ownership.sqlite"
    )
    completed = completed_datasets if completed_datasets is not None else set()

    def stores(dataset_id: str) -> tuple[ResultSpoolV2, TaskStateStore, InlineEvidenceStore]:
        if partitions is None:
            return spool, state_store, evidence_store
        return partitions[dataset_id]

    def all_spools() -> tuple[ResultSpoolV2, ...]:
        return (spool,) if partitions is None else tuple(value[0] for value in partitions.values())

    spool_locks = {id(item): threading.RLock() for item in all_spools()}
    # Spool receipts count Task descriptors, not Episodes. Keep only the sizes of
    # still-buffered Tasks and consume them in the same order as durable receipts.
    initial_receipts = {id(item): item.receipt_count for item in all_spools()}
    reported_receipts = dict(initial_receipts)
    buffered_counts: dict[str, deque[int]] = {}
    reported_restored: dict[str, int] = {}
    stop = threading.Event()
    watch_error: list[BaseException] = []

    def report_new_receipts(dataset_spool: ResultSpoolV2) -> None:
        if episode_progress is None:
            return
        key = id(dataset_spool)
        for receipt in dataset_spool.iter_receipts_from(reported_receipts[key]):
            counts = buffered_counts[receipt.dataset_id]
            added = sum(counts.popleft() for _ in range(receipt.record_count))
            if not counts:
                del buffered_counts[receipt.dataset_id]
            reported_receipts[key] = receipt.index + 1
            if added:
                episode_progress(added, False)

    def datasets() -> Iterator[tuple[str, Iterator[EpisodeRefTask]]]:
        for ordinal, manifest in enumerate(frozen_plan.manifests):
            if manifest.dataset_id in completed:
                continue
            ordinal = frozen_plan.dataset_ordinals.get(manifest.dataset_id, ordinal)

            def tasks(
                manifest: DatasetManifest = manifest, ordinal: int = ordinal
            ) -> Iterator[EpisodeRefTask]:
                dataset_spool, dataset_state, _ = stores(manifest.dataset_id)
                restored = 0
                for task in frozen_plan.iter_dataset_tasks(manifest):
                    with spool_locks[id(dataset_spool)]:
                        durable = dataset_spool.lookup(task.task_id)
                        if durable is not None:
                            observed = sum(
                                1
                                for _ in dataset_state.iter_states(
                                    task.task_id,
                                    task_digest=task_state_identity(task.episode_refs),
                                )
                            )
                            if observed != len(task.episode_refs):
                                raise DataInvariantError("committed Task state coverage differs")
                            if (
                                episode_progress is not None
                                and durable[2] < initial_receipts[id(dataset_spool)]
                            ):
                                restored += observed
                                prior = reported_restored.get(manifest.dataset_id, 0)
                                if restored > prior:
                                    reported_restored[manifest.dataset_id] = restored
                                    episode_progress(restored - prior, True)
                            continue
                    if before_admit is not None:
                        before_admit()
                    logical_id = build_logical_shard_id(
                        dataset_ordinal=ordinal,
                        source_order=task.episode_refs[0].source_ref.source_order,
                        task_id=task.task_id,
                    )
                    owner = (
                        task.task_id,
                        manifest.dataset_id,
                        tuple(ref.episode_uid for ref in task.episode_refs),
                        task_state_identity(task.episode_refs),
                    )
                    pending.register(task.task_id, task_id=task.task_id, payload=owner)
                    pending.register(logical_id, task_id=task.task_id, payload=owner)
                    yield task

            yield manifest.dataset_id, tasks()

    def owner(item: object) -> tuple[str, str, tuple[str, ...]]:
        identity = (
            item.logical_shard_id
            if isinstance(item, InlineEvidenceAttempt)
            else getattr(item, "task_id", None)
        )
        if not isinstance(identity, str):
            raise DataInvariantError("Pass 1 terminal result has no admitted Task owner")
        value = cast(list[object], pending.get(identity))
        return str(value[0]), str(value[1]), tuple(cast(list[str], value[2]))

    def prepare_write(item: object) -> tuple[str, Callable[[], None]]:
        # SQLite ownership stays on the pull owner; only file work crosses threads.
        task_id, dataset_id, uids = owner(item)
        dataset_spool, dataset_state, dataset_evidence = stores(dataset_id)
        if isinstance(item, Pass1TaskPayload):
            expected = cast(list[object], pending.get(task_id))
            if item.dataset_id != dataset_id or item.task_digest != expected[3]:
                raise DataInvariantError("Pass 1 payload does not match admitted frozen Task")
            if len(item.states) != len(uids) or len(item.records) != len(uids):
                raise DataInvariantError("Pass 1 payload does not cover every Task Episode")
            if tuple(record.episode_uid for record in item.records) != uids:
                raise DataInvariantError("Pass 1 payload Episode identity differs from frozen Task")

        def write() -> None:
            terminal = item
            if isinstance(item, Pass1TaskPayload):
                dataset_state.write(
                    task_id, task_digest=item.task_digest, states=item.states, replace=True
                )
                terminal = dataset_evidence.stage_attempt(
                    run_id=run_id,
                    segment=dataset_state.segment,
                    logical_shard_id=item.logical_shard_id,
                    attempt_id=item.attempt_id,
                    records=item.records,
                )
            record = _terminal_record(terminal)
            digest = hashlib.sha256(_canonical_json_line(record)).hexdigest()
            with spool_locks[id(dataset_spool)]:
                appended = dataset_spool.append(
                    dataset_id=dataset_id,
                    record=record,
                    credentials={task_id: digest},
                )
                if appended and episode_progress is not None:
                    buffered_counts.setdefault(dataset_id, deque()).append(
                        terminal.shard.record_count
                        if isinstance(terminal, InlineEvidenceAttempt)
                        else 0
                    )
                dataset_spool.flush_due()
                report_new_receipts(dataset_spool)

        return task_id, write

    def consume(item: object) -> None:
        task_id, write = prepare_write(item)
        write()
        pending.remove_task(task_id)

    def flush_watchdog() -> None:
        try:
            while not stop.wait(min(1.0, spool.max_wait_seconds / 2)):
                for dataset_spool in all_spools():
                    dataset_lock = spool_locks[id(dataset_spool)]
                    if not dataset_lock.acquire(blocking=False):
                        continue
                    try:
                        dataset_spool.flush_due()
                        report_new_receipts(dataset_spool)
                    finally:
                        dataset_lock.release()
        except BaseException as error:
            watch_error.append(error)
            stop.set()

    watcher = threading.Thread(target=flush_watchdog, daemon=True)
    watcher.start()
    try:
        with cluster_client:

            def complete_dataset(dataset_id: str) -> None:
                dataset_spool, _, _ = stores(dataset_id)
                with spool_locks[id(dataset_spool)]:
                    if dataset_spool.has_buffered(dataset_id):
                        dataset_spool.flush(dataset_id)
                    report_new_receipts(dataset_spool)
                    if dataset_completion_consumer is not None:
                        dataset_completion_consumer(dataset_id)

            for attempt in range(failure_policy.max_attempts):
                pending.clear()
                try:
                    receiver = _Pass1ResultReceiver(
                        prepare_write, pending.remove_task, complete_dataset
                    )
                    try:
                        executor.execute_dataset_pipeline(
                            pipeline,
                            datasets=datasets(),
                            failure_policy=failure_policy,
                            run_id=run_id,
                            checkpoint_enabled=False,
                            terminal_event_consumer=consume,
                            terminal_uids=lambda item: owner(item)[2],
                            terminal_task_identity=lambda item: owner(item)[0],
                            dataset_completion_consumer=complete_dataset,
                            result_receiver=receiver,
                        )
                    finally:
                        receiver.close()
                    break
                except Exception as error:
                    for dataset_spool in all_spools():
                        with spool_locks[id(dataset_spool)]:
                            dataset_spool.flush_all()
                            report_new_receipts(dataset_spool)
                    recoverable = (
                        retry_allowed
                        and not isinstance(error, OomCircuitBreakerError)
                        and (
                            isinstance(error, WorkerExecutionError)
                            or extract_oom_evidence(error) is not None
                        )
                    )
                    if not recoverable or attempt + 1 >= failure_policy.max_attempts:
                        raise

    finally:
        stop.set()
        watcher.join(timeout=5)
        for dataset_spool in all_spools():
            with spool_locks[id(dataset_spool)]:
                dataset_spool.flush_all()
                report_new_receipts(dataset_spool)
        pending.close()
    if watch_error:
        raise watch_error[0]
    if (
        sum(
            receipt.episode_count
            for dataset_spool in all_spools()
            for receipt in dataset_spool.receipts
        )
        != frozen_plan.collection.task_count
    ):
        raise DataInvariantError("Pass 1 terminal receipts do not cover every frozen Task")


class _Pass1ResultReceiver:
    """One relay-owned Task and one file worker; completion IDs carry no payloads.

    The relay waits for acknowledgement before sending another Task. Queueing
    Dataset seals behind their final write preserves receipt-before-seal ordering.
    """

    def __init__(
        self,
        prepare_write: Callable[[object], tuple[str, Callable[[], None]]],
        received: Callable[[str], None],
        complete: Callable[[str], None],
    ) -> None:
        self._prepare_write = prepare_write
        self._received = received
        self._complete = complete
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pass1-files")
        self._queued: deque[tuple[Callable[[], None], str | None, Future[None] | None]] = deque()
        self._active: tuple[Future[None], str | None, Future[None] | None] | None = None
        self._acknowledge = True
        self._progress = threading.Event()

    def prepare(self, item: object) -> None:
        pass

    def try_receive(self, item: object) -> bool:
        if not self._acknowledge:
            return False
        task_id, write = self._prepare_write(item)
        self._queued.append((write, task_id, None))
        self._acknowledge = False
        return True

    def can_acknowledge(self) -> bool:
        return self._acknowledge

    def complete_dataset(self, dataset_id: str) -> Future[None]:
        future: Future[None] = Future()
        self._queued.append((lambda: self._complete(dataset_id), None, future))
        return future

    def poll(self) -> None:
        self._progress.clear()
        if self._active is not None:
            future, task_id, completion = self._active
            if not future.done():
                return
            future.result()
            if task_id is not None:
                self._received(task_id)
                self._acknowledge = True
            if completion is not None:
                completion.set_result(None)
            self._active = None
        if self._queued:
            work, task_id, completion = self._queued.popleft()
            future = self._pool.submit(copy_context().run, work)
            self._active = future, task_id, completion
            future.add_done_callback(lambda _: self._progress.set())

    def can_admit(self) -> bool:
        return True

    def task_admitted(self, episode_count: int, dataset_id: str = "") -> None:
        pass

    def wait_for_progress(self, timeout: float = 0.01) -> None:
        self._progress.wait(timeout)

    def close(self) -> None:
        for _, _, completion in self._queued:
            if completion is not None:
                completion.cancel()
        self._queued.clear()
        self._pool.shutdown(wait=True)
        if self._active is not None:
            future, _, completion = self._active
            try:
                future.result()
            finally:
                if completion is not None:
                    completion.cancel()
            self._active = None


def _open_terminal_spool(root: Path, *, run_id: str, source_fingerprint: str) -> ResultSpoolV2:
    def open_at(path: Path) -> ResultSpoolV2:
        return ResultSpoolV2(
            path,
            run_id=run_id,
            source_fingerprint=source_fingerprint,
            max_shard_bytes=DEFAULT_RESULT_SHARD_MAX_BYTES,
            max_record_bytes=DEFAULT_RESULT_RECORD_MAX_BYTES,
            max_buffered_bytes=DEFAULT_RESULT_BUFFER_MAX_BYTES,
        )

    spool = open_at(root)
    try:
        if (root.parent / _PASS1_COMPLETION_FILENAME).exists():
            return spool
        summary = _summarize_terminal_records(spool)
        if not summary.failures:
            return spool
        archive = root.with_name(f"{root.name}.incomplete-{uuid.uuid4().hex}")
        with tempfile.TemporaryDirectory(prefix=f".{root.name}.rebuild-", dir=root.parent) as temp:
            rebuilt_root = Path(temp) / "spool"
            with open_at(rebuilt_root) as rebuilt:
                for dataset_id, record, credentials in spool.iter_records():
                    if not isinstance(_decode_terminal_record(record), FailedTask):
                        rebuilt.append(
                            dataset_id=dataset_id, record=record, credentials=credentials
                        )
                rebuilt.flush_all()
            spool.close()
            # The spool's existing incomplete-archive recovery handles a crash
            # between these renames. The original failure evidence is retained.
            os.replace(root, archive)
            fsync_directory(root.parent)
            os.replace(rebuilt_root, root)
            fsync_directory(root.parent)
        logging.getLogger(__name__).info(
            "Pass 1 failed Tasks requeued run_id=%s failed_tasks=%s retained_tasks=%s archive=%s",
            run_id,
            summary.failures,
            summary.attempts,
            archive,
        )
        return open_at(root)
    except BaseException:
        spool.close()
        raise


def _terminal_record(item: object) -> dict[str, object]:
    if isinstance(item, InlineEvidenceAttempt):
        return {"attempt": item.to_dict(), "kind": "attempt"}
    if isinstance(item, FailedTask):
        return {"failed": item.to_dict(), "kind": "failed"}
    if isinstance(item, SkippedTask):
        return {"kind": "skipped", "skipped": item.to_dict()}
    raise ContractError(
        f"Pass 1 provider Sink emitted an invalid terminal result: type={type(item).__name__}"
    )


def _decode_terminal_record(
    raw: Mapping[str, object],
) -> InlineEvidenceAttempt | FailedTask | SkippedTask:
    kind = raw.get("kind")
    try:
        if kind == "attempt" and set(raw) == {"attempt", "kind"}:
            payload = raw["attempt"]
            if not isinstance(payload, Mapping):
                raise ValueError("attempt payload must be an object")
            return InlineEvidenceAttempt.from_dict(payload)
        if kind == "failed" and set(raw) == {"failed", "kind"}:
            payload = raw["failed"]
            if not isinstance(payload, dict):
                raise ValueError("failed payload must be an object")
            return FailedTask.from_dict(cast(dict[str, object], payload))
        if kind == "skipped" and set(raw) == {"kind", "skipped"}:
            payload = raw["skipped"]
            if not isinstance(payload, Mapping):
                raise ValueError("skipped payload must be an object")
            return _skipped_from_dict(payload)
    except (TypeError, ValueError) as error:
        raise DataInvariantError(f"invalid Pass 1 terminal descriptor: {error}") from error
    raise DataInvariantError("invalid Pass 1 terminal descriptor kind or fields")


def _skipped_from_dict(raw: Mapping[str, object]) -> SkippedTask:
    expected = {"episode_uids", "reason", "run_id", "stage_name", "task_id"}
    if set(raw) != expected:
        raise ValueError("invalid SkippedTask fields")
    episode_uids = raw["episode_uids"]
    if not isinstance(episode_uids, list) or any(not isinstance(uid, str) for uid in episode_uids):
        raise ValueError("episode_uids must be a list of strings")
    run_id = raw["run_id"]
    if run_id is not None and not isinstance(run_id, str):
        raise ValueError("run_id must be a string or null")
    return SkippedTask(
        task_id=cast(str, raw["task_id"]),
        stage_name=cast(str, raw["stage_name"]),
        episode_uids=tuple(episode_uids),
        reason=cast(str, raw["reason"]),
        run_id=run_id,
    )


def _iter_attempts(spool: ResultSpoolV2) -> Iterator[InlineEvidenceAttempt]:
    for _, raw, _ in spool.iter_records():
        item = _decode_terminal_record(raw)
        if not isinstance(item, InlineEvidenceAttempt):
            raise DataInvariantError("Pass 1 terminal spool contains a non-attempt descriptor")
        yield item


def _summarize_terminal_records(spool: ResultSpoolV2) -> _TerminalSummary:
    counts = {"attempt": 0, "failed": 0, "skipped": 0}
    samples: dict[str, list[Mapping[str, object]]] = {"failed": [], "skipped": []}
    for _, raw, _ in spool.iter_records():
        item = _decode_terminal_record(raw)
        if isinstance(item, InlineEvidenceAttempt):
            counts["attempt"] += 1
        elif isinstance(item, FailedTask):
            counts["failed"] += 1
            if len(samples["failed"]) < _DIAGNOSTIC_SAMPLE_LIMIT:
                samples["failed"].append(item.to_dict())
        else:
            counts["skipped"] += 1
            if len(samples["skipped"]) < _DIAGNOSTIC_SAMPLE_LIMIT:
                samples["skipped"].append(item.to_dict())
    return _TerminalSummary(
        attempts=counts["attempt"],
        failures=counts["failed"],
        skipped=counts["skipped"],
        samples={name: tuple(values) for name, values in samples.items() if values},
    )


def _raise_terminal_summary(
    summary: _TerminalSummary,
    *,
    store: InlineEvidenceStore,
    spool: ResultSpoolV2,
    run_id: str,
    segment: str,
) -> None:
    if not summary.failures and not summary.skipped:
        return
    diagnostic_path = store.root / _TERMINAL_DIAGNOSTIC_FILENAME
    _write_json_atomically(
        diagnostic_path,
        {
            "counts": {
                "attempt": summary.attempts,
                "failed": summary.failures,
                "skipped": summary.skipped,
            },
            "descriptor_spool_manifest_digest": _terminal_spool_digest(spool),
            "run_id": run_id,
            "samples": {
                name: [dict(sample) for sample in values]
                for name, values in summary.samples.items()
            },
            "schema_version": "1",
            "segment": segment,
        },
    )
    raise Pass1TerminalError(
        "Pass 1 cannot publish a complete provider while failed or skipped tasks remain",
        diagnostic_path=str(diagnostic_path),
        spool_path=str(spool.root),
    )


def _terminal_spool_digest(spool: ResultSpoolV2) -> str:
    return sha256_file(spool.root / "receipts.v2.jsonl")


def _execution_from_summary(summary: _TerminalSummary) -> ExecutionResult:
    return ExecutionResult(
        outputs=(),
        failures=(),
        skipped=(),
        output_count=summary.attempts,
        failure_count=summary.failures,
        skipped_count=summary.skipped,
    )


def compute_frozen_source_identity(
    frozen_plan: TaskPlanInput,
) -> tuple[str, FrozenPlanIdentity]:
    manifests = tuple(frozen_plan.manifests)
    if list(manifests) != sorted(manifests, key=lambda manifest: manifest.dataset_id):
        raise DataInvariantError("TaskPlanInput manifests must be ordered by dataset_id")
    catalog_digest = digest_json(
        {"datasets": [manifest.to_dict() for manifest in manifests], "schema_version": "1"}
    )
    source_hasher = hashlib.sha256()
    source_hasher.update(_canonical_json_line({"fingerprint_schema_version": "1"}))
    index_hasher = hashlib.sha256()
    total = 0
    for manifest in manifests:
        source_hasher.update(_canonical_json_line({"manifest": manifest.to_dict()}))
        observed = 0
        for task in frozen_plan.iter_dataset_tasks(manifest):
            for ref in task.episode_refs:
                source_hasher.update(
                    _canonical_json_line(
                        {
                            "episode_uid": ref.episode_uid,
                            "frame_count": ref.frame_count,
                            "source_ref": ref.source_ref.to_plan_dict(),
                            "task_names": list(ref.task_names),
                            **(
                                {"task_indices": list(ref.task_indices)}
                                if ref.task_indices is not None
                                else {}
                            ),
                        }
                    )
                )
                index_hasher.update(
                    canonical_json_bytes(
                        compute_episode_index_row(manifest.dataset_id, task.task_id, ref)
                    )
                )
                index_hasher.update(b"\n")
                observed += 1
                total += 1
        if observed != manifest.expected_episode_count:
            raise DataInvariantError(
                "frozen plan Tasks do not match manifest expected_episode_count: "
                f"dataset_id={manifest.dataset_id}, expected={manifest.expected_episode_count}, "
                f"actual={observed}"
            )
    return source_hasher.hexdigest(), FrozenPlanIdentity(
        catalog_digest,
        index_hasher.hexdigest(),
        total,
    )


def _compute_frozen_identities(
    frozen_plan: TaskPlanInput,
) -> tuple[str, FrozenPlanIdentity]:
    """Backward-compatible alias for the promoted frozen-source identity helper."""

    return compute_frozen_source_identity(frozen_plan)


def _load_completion(path: Path) -> Pass1SegmentCompletion:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("completion must be an object")
        return Pass1SegmentCompletion.from_dict(raw)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise DataInvariantError(f"failed to load Pass 1 completion {path}: {error}") from error


def _validate_completion_identity(
    completion: Pass1SegmentCompletion,
    expected: Mapping[str, str],
    *,
    path: Path,
) -> None:
    persisted = {name: getattr(completion, name) for name in expected}
    mismatches = collect_field_mismatches(persisted, expected)
    if mismatches:
        raise DataInvariantError(
            "Pass 1 completion cannot be resumed because immutable input/plan identity "
            f"differs; completion_path={path}; "
            + format_field_mismatches(
                mismatches,
                persisted_label="completion",
                current_label="current_run",
            )
            + ". Recovery: restore the original input and plan, or use a new run_id and "
            "empty Provider output directory. Existing artifacts were not modified."
        )


def _validate_completion_outputs(
    completion: Pass1SegmentCompletion,
    *,
    spool_digest: str,
    provider_digest: str,
    state_digest: str,
    path: Path,
) -> None:
    current = {
        "descriptor_spool_manifest_digest": spool_digest,
        "provider_manifest_digest": provider_digest,
        "state_manifest_digest": state_digest,
    }
    persisted = {name: getattr(completion, name) for name in current}
    mismatches = collect_field_mismatches(persisted, current)
    if mismatches:
        raise DataInvariantError(
            "Pass 1 completion does not describe the committed Provider outputs; "
            f"completion_path={path}; "
            + format_field_mismatches(
                mismatches,
                persisted_label="completion",
                current_label="committed_output",
            )
            + ". Recovery: restore the matching completion/output set; do not resume from "
            "this mixed state."
        )


def _commit_completion(path: Path, completion: Pass1SegmentCompletion) -> None:
    if path.is_file():
        existing = _load_completion(path)
        if existing == completion:
            return
        raise DataInvariantError(
            "Pass 1 completion already exists with different content: "
            f"completion_path={path}; "
            f"existing_completion_digest={existing.completion_digest!r}, "
            f"requested_completion_digest={completion.completion_digest!r}. "
            "Recovery: restore the inputs that produced the existing completion, or use a new "
            "run_id and empty segment directory. The existing completion was not modified."
        )
    _write_json_atomically(path, completion.to_dict())


def _write_json_atomically(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json_bytes(dict(payload)) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _canonical_json_line(value: Mapping[str, object]) -> bytes:
    return canonical_json_bytes(value) + b"\n"
