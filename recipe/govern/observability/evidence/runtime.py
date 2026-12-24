"""Best-effort Runtime integration for bounded Run evidence."""

from __future__ import annotations

import importlib.metadata
import logging
import platform
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from recipe import __version__
from recipe.common.core.errors import DataInvariantError, ExecutionError, WorkerExecutionError
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.tasks import DatasetTaskPlan, FailedTask, SkippedTask
from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.evidence.identity import (
    build_dataset_identities,
    build_deployment_identity,
    build_runtime_code_identity,
)
from recipe.common.observability.evidence.incidents.models import (
    EpisodeEvidence,
    IncidentRecord,
    IncidentSeverity,
    LoadEvidence,
    TopologyEvidence,
    build_failure_signature,
)
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.recorder import (
    RunEvidenceRecorder,
    create_run_evidence_recorder,
)
from recipe.common.observability.evidence.run_models import (
    STORAGE_QUALIFICATION_EVIDENCE_SCHEMA_VERSION,
    RunEvidenceManifest,
    RunEvidenceSummary,
    StageRunSummary,
)
from recipe.common.observability.metrics import StageMetricAccumulator, StageMetricSnapshot
from recipe.executor.oom import OomCircuitBreakerError, OomEvidence, extract_oom_evidence
from recipe.govern.checkpoint import compute_dataset_source_fingerprint, compute_source_fingerprint
from recipe.govern.observability.identity import build_plan_identity
from recipe.govern.pipeline.planning import ExecutionPlan
from recipe.govern.pipeline.task_plan_store import TaskPlanInput

if TYPE_CHECKING:
    from recipe.common.storage.qualification import StorageSmokeResult

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class RuntimeEvidenceSession:
    """Delay evidence persistence until checkpoint restore can no longer replace the Run path."""

    run_id: str
    recorder: RunEvidenceRecorder | None
    source_root: Path
    deployment_profile: Mapping[str, object]
    cpu_count: float | None
    object_store_memory_bytes: int | None
    started_at: str
    started_monotonic: float
    max_episode_samples: int = 16
    _dataset_plans: Sequence[DatasetTaskPlan] = ()
    _frozen_source: TaskPlanInput | None = None
    _episode_index: dict[str, EpisodeEvidence] = field(default_factory=dict)
    _stage_names: tuple[str, ...] = ()
    _started: bool = False
    _stage_metrics: StageMetricAccumulator = field(default_factory=StageMetricAccumulator)
    _start_hooks: list[Callable[[], None]] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        """Return whether this session owns an active evidence recorder."""

        return self.recorder is not None

    @property
    def has_persisted_manifest(self) -> bool:
        """Return whether a prior invocation already captured this Run identity."""

        return self.recorder is not None and self.recorder.paths.run_manifest_file.is_file()

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        config: EvidenceConfig,
        run_paths: RunControlPaths,
        source_root: Path,
        deployment_profile: Mapping[str, object],
        cpu_count: float | None,
        object_store_memory_bytes: int | None,
    ) -> RuntimeEvidenceSession:
        """Create a lazy session; disabled evidence performs no path creation or sampling."""

        recorder = None
        if config.enabled:
            recorder = create_run_evidence_recorder(
                run_id=run_id,
                paths=resolve_evidence_paths(run_paths),
                config=config,
                use_default_resource_sampler=False,
            )
        return cls(
            run_id=run_id,
            recorder=recorder,
            source_root=source_root,
            deployment_profile=deployment_profile,
            cpu_count=cpu_count,
            object_store_memory_bytes=object_store_memory_bytes,
            started_at=_utc_now(),
            started_monotonic=time.monotonic(),
            max_episode_samples=config.max_episode_samples,
        )

    @classmethod
    def disabled(cls, *, run_id: str, source_root: Path) -> RuntimeEvidenceSession:
        """Build the no-recorder session used when evidence setup fails.

        Every persistence path guards on ``recorder``, so the identity fields
        below are never published; they carry real observations regardless.
        """

        return cls(
            run_id=run_id,
            recorder=None,
            source_root=source_root,
            deployment_profile={},
            cpu_count=None,
            object_store_memory_bytes=None,
            started_at=_utc_now(),
            started_monotonic=time.monotonic(),
        )

    def start(self, *, plan: ExecutionPlan, dataset_plans: Sequence[DatasetTaskPlan]) -> None:
        """Write the compact identity and start sampling once source identity is frozen."""

        if self.recorder is None or self._started:
            return
        try:
            manifest = build_run_evidence_manifest(
                run_id=self.run_id,
                started_at=self.started_at,
                source_root=self.source_root,
                deployment_profile=self.deployment_profile,
                cpu_count=self.cpu_count,
                object_store_memory_bytes=self.object_store_memory_bytes,
                plan=plan,
                dataset_plans=dataset_plans,
            )
            self.recorder.start(manifest)
            self._dataset_plans = dataset_plans
            self._episode_index = _build_episode_evidence_index(dataset_plans)
            self._stage_names = tuple(stage.name for stage in plan.stages)
            self._started = True
            self._notify_started()
        except Exception:
            _LOGGER.error(
                "run evidence startup failed run_id=%s",
                self.run_id,
                exc_info=True,
            )

    def start_frozen_source(self, *, plan: ExecutionPlan, source: TaskPlanInput) -> None:
        """Start evidence from a replayable Task plan without retaining all Episode refs."""

        if self.recorder is None or self._started:
            return
        try:
            manifest = build_frozen_run_evidence_manifest(
                run_id=self.run_id,
                started_at=self.started_at,
                source_root=self.source_root,
                deployment_profile=self.deployment_profile,
                cpu_count=self.cpu_count,
                object_store_memory_bytes=self.object_store_memory_bytes,
                plan=plan,
                source=source,
            )
            self.recorder.start(manifest)
            self._frozen_source = source
            self._stage_names = tuple(stage.name for stage in plan.stages)
            self._started = True
            self._notify_started()
        except Exception:
            _LOGGER.error(
                "run evidence startup from frozen source failed run_id=%s",
                self.run_id,
                exc_info=True,
            )

    def finish(
        self,
        *,
        total_episodes: int,
        failures: Sequence[FailedTask],
        skipped: Sequence[SkippedTask],
    ) -> None:
        """Persist a successful terminal summary without changing Run correctness."""

        if self.recorder is None or not self._started:
            return
        wall_time_seconds = max(0.0, time.monotonic() - self.started_monotonic)
        failed_episodes = sum(len(failure.episode_uids) for failure in failures)
        skipped_episodes = sum(len(item.episode_uids) for item in skipped)
        processed_episodes = max(0, total_episodes - failed_episodes - skipped_episodes)
        throughput = None if wall_time_seconds == 0 else processed_episodes / wall_time_seconds
        metric_snapshot = self._stage_metrics.snapshot(expected_stage_names=self._stage_names)
        stage_summaries = (
            build_stage_metric_summaries(metric_snapshot, stage_names=self._stage_names)
            if metric_snapshot.stages
            else _build_stage_summaries(
                stage_names=self._stage_names,
                failures=failures,
                skipped=skipped,
            )
        )
        summary = RunEvidenceSummary(
            run_id=self.run_id,
            outcome="succeeded",
            finished_at=_utc_now(),
            wall_time_seconds=wall_time_seconds,
            stages=(
                StageRunSummary(
                    stage_name="run.total",
                    input_count=total_episodes,
                    output_count=processed_episodes,
                    processed_count=processed_episodes,
                    failed_count=failed_episodes,
                    skipped_count=skipped_episodes,
                    retry_count=None,
                    wall_time_seconds=wall_time_seconds,
                    throughput_per_second=throughput,
                    effective_parallelism_high_watermark=None,
                    in_flight_high_watermark=None,
                ),
                *stage_summaries,
            ),
        )
        try:
            self.recorder.finish(summary)
        except Exception:
            _LOGGER.error(
                "run evidence finalization failed run_id=%s",
                self.run_id,
                exc_info=True,
            )

    def add_start_hook(self, callback: Callable[[], None]) -> None:
        """Register a best-effort callback for the point evidence identity is durable."""

        if self._started:
            callback()
            return
        self._start_hooks.append(callback)

    def record_storage_qualification(self, results: Sequence[StorageSmokeResult]) -> None:
        """Persist redacted per-Run smoke results in the bounded evidence bundle."""

        if self.recorder is None or not self._started or not self.has_persisted_manifest:
            return
        self.recorder.record_storage_qualification(
            {
                "schema_version": STORAGE_QUALIFICATION_EVIDENCE_SCHEMA_VERSION,
                "run_id": self.run_id,
                "stores": [result.to_dict() for result in results],
            }
        )

    def record_stage_metrics(self, snapshot: StageMetricSnapshot) -> None:
        """Merge one independently aggregated Executor snapshot for terminal Evidence."""

        try:
            self._stage_metrics.merge_snapshot(snapshot)
        except Exception:
            _LOGGER.warning(
                "Stage metric Evidence projection failed",
                extra={
                    "event": "observability.stage_metrics.degraded",
                    "component": "evidence",
                    "run_id": self.run_id,
                    "operation": "stage_projection",
                },
                exc_info=True,
            )

    def _notify_started(self) -> None:
        hooks, self._start_hooks = tuple(self._start_hooks), []
        for callback in hooks:
            try:
                callback()
            except Exception:
                _LOGGER.warning(
                    "Run observability startup hook failed",
                    extra={
                        "event": "observability.startup.degraded",
                        "component": "evidence",
                        "run_id": self.run_id,
                        "operation": "start_hook",
                    },
                    exc_info=True,
                )

    def record_failed_task(self, failure: FailedTask) -> None:
        """Freeze a task Incident with a bounded Reader-start Episode slice."""

        if self.recorder is None or not self._started:
            return
        try:
            episode_samples, episode_missing = self._episode_evidence(failure.episode_uids)
            message = sanitize_text(failure.message, limit=4096, preserve_line_breaks=True)
            signature = build_failure_signature(
                category=failure.category.value,
                exception_type=failure.error_type,
                stage_name=failure.stage_name,
                action=failure.action.value,
                message=message,
            )
            captured_at = _utc_now()
            self.recorder.trigger_incident(
                IncidentRecord(
                    incident_id="task-" + signature.value.removeprefix("sha256:")[:16],
                    run_id=self.run_id,
                    trigger="task.failure",
                    severity=(
                        IncidentSeverity.ERROR
                        if failure.action.value == "terminate"
                        else IncidentSeverity.WARNING
                    ),
                    failure_signature=signature,
                    first_seen_at=captured_at,
                    last_seen_at=captured_at,
                    occurrence_count=1,
                    stage_name=failure.stage_name,
                    task_id=failure.task_id,
                    attempt=failure.attempts,
                    exception_type=failure.error_type,
                    message=message,
                    action=failure.action.value,
                    load=LoadEvidence(
                        batch_size=len(failure.episode_uids),
                        parallelism=None,
                        in_flight=None,
                        flow_generation=None,
                        execution_condition_digest=None,
                    ),
                    topology=TopologyEvidence(),
                    episode_samples=episode_samples,
                    missing=tuple(
                        sorted(
                            {
                                "load_context",
                                "log_pointers",
                                "topology_context",
                                *episode_missing,
                            }
                        )
                    ),
                )
            )
        except Exception:
            _LOGGER.error(
                "task failure evidence failed run_id=%s task_id=%s stage_name=%s",
                self.run_id,
                failure.task_id,
                failure.stage_name,
                exc_info=True,
            )

    def _episode_evidence(
        self, episode_uids: Sequence[str]
    ) -> tuple[tuple[EpisodeEvidence, ...], tuple[str, ...]]:
        selected_uids = tuple(episode_uids[: self.max_episode_samples])
        if not self._episode_index and self._dataset_plans:
            self._episode_index = _build_episode_evidence_index(self._dataset_plans)
        if self._frozen_source is not None:
            missing_uids = set(selected_uids).difference(self._episode_index)
            if missing_uids:
                self._episode_index.update(
                    _find_frozen_episode_evidence(self._frozen_source, missing_uids)
                )
        samples = tuple(
            self._episode_index[uid] for uid in selected_uids if uid in self._episode_index
        )
        unresolved = set(selected_uids).difference(self._episode_index)
        missing = {
            "episode_artifact_checksums",
            "episode_duration_seconds",
            "episode_input_bytes",
        }
        if not samples:
            missing.add("episode_samples")
        if unresolved:
            missing.add("episode_samples_unresolved")
        if len(episode_uids) > self.max_episode_samples:
            missing.add("episode_samples_truncated")
        if any(item.frame_count is None for item in samples):
            missing.add("episode_frame_counts")
        return samples, tuple(sorted(missing))

    def record_exception(self, error: BaseException) -> None:
        """Freeze a bounded generic Incident without replacing the original failure."""

        if self.recorder is None or not self._started:
            return
        try:
            oom_evidence = extract_oom_evidence(error)
            category, trigger = _classify_runtime_exception(error, oom_evidence=oom_evidence)
            stage_name, task_id, attempt = _runtime_failure_context(
                error, oom_evidence=oom_evidence
            )
            if stage_name == "runtime":
                stage_name = _incident_stage_name(category)
            self._record_incident(
                error,
                category=category,
                trigger=trigger,
                stage_name=stage_name,
                severity=IncidentSeverity.ERROR,
                action="terminate",
                task_id=task_id,
                attempt=attempt,
                worker_ids=_known_oom_worker_ids(oom_evidence),
            )
        except Exception:
            _LOGGER.error(
                "run exception evidence failed run_id=%s error_type=%s",
                self.run_id,
                type(error).__name__,
                exc_info=True,
            )

    def record_cleanup_failure(self, error: BaseException) -> None:
        """Freeze a warning Incident while preserving successful durable output."""

        if self.recorder is None or not self._started:
            return
        try:
            self._record_incident(
                error,
                category="cleanup_failure",
                trigger="cleanup.failure",
                stage_name="post_writer_cleanup",
                severity=IncidentSeverity.WARNING,
                action="continue",
            )
        except Exception:
            _LOGGER.error(
                "cleanup failure evidence failed run_id=%s error_type=%s",
                self.run_id,
                type(error).__name__,
                exc_info=True,
            )

    def _record_incident(
        self,
        error: BaseException,
        *,
        category: str,
        trigger: str,
        stage_name: str,
        severity: IncidentSeverity,
        action: str,
        task_id: str | None = None,
        attempt: int | None = None,
        worker_ids: tuple[str, ...] = (),
    ) -> None:
        assert self.recorder is not None
        exception_type = type(error).__name__
        message = sanitize_text(str(error), limit=4096, preserve_line_breaks=True)
        if not message.strip():
            message = exception_type
        signature = build_failure_signature(
            category=category,
            exception_type=exception_type,
            stage_name=stage_name,
            action=action,
            message=message,
        )
        captured_at = _utc_now()
        self.recorder.trigger_incident(
            IncidentRecord(
                incident_id=("runtime-" + signature.value.removeprefix("sha256:")[:16]),
                run_id=self.run_id,
                trigger=trigger,
                severity=severity,
                failure_signature=signature,
                first_seen_at=captured_at,
                last_seen_at=captured_at,
                occurrence_count=1,
                stage_name=stage_name,
                task_id=task_id,
                attempt=attempt,
                exception_type=exception_type,
                message=message,
                action=action,
                load=LoadEvidence(
                    batch_size=None,
                    parallelism=None,
                    in_flight=None,
                    flow_generation=None,
                    execution_condition_digest=None,
                ),
                topology=TopologyEvidence(worker_ids=worker_ids),
                missing=(
                    "episode_samples",
                    "load_context",
                    "log_pointers",
                    "topology_context",
                ),
            )
        )

    def close_partial(self, reason: str) -> None:
        """Stop an active recorder without claiming a complete terminal summary."""

        if self.recorder is None or not self._started:
            return
        try:
            self.recorder.close_partial(reason)
        except Exception:
            _LOGGER.error(
                "run evidence partial close failed run_id=%s",
                self.run_id,
                exc_info=True,
            )


def _classify_runtime_exception(
    error: BaseException, *, oom_evidence: OomEvidence | None
) -> tuple[str, str]:
    chain = tuple(_walk_exception_chain(error))
    names = tuple(type(item).__name__.lower() for item in chain)
    modules = tuple(type(item).__module__.lower() for item in chain)
    messages = tuple(str(item).lower() for item in chain)
    if any(isinstance(item, OomCircuitBreakerError) for item in chain):
        return "oom_breaker", "breaker.oom"
    if oom_evidence is None:
        topology_failure = _classify_topology_failure(names=names, messages=messages)
        if topology_failure is not None:
            return topology_failure
        if _is_retry_exhausted(chain=chain, messages=messages):
            return "retry_exhausted", "retry.exhausted"
        if _is_checkpoint_failure(names=names, modules=modules, messages=messages):
            return "checkpoint_failure", "checkpoint.failure"
        boundary_failure = _classify_output_boundary_failure(names=names)
        return boundary_failure or ("runtime_exception", "runtime.exception")

    if any(
        "cuda" in name or "cuda" in module or "cuda out of memory" in message
        for name, module, message in zip(names, modules, messages, strict=True)
    ):
        return "cuda_oom", "oom.cuda"
    if any(
        (module.startswith("ray.") and "outofmemory" in name)
        or "memory monitor killed" in message
        or ("ray" in message and "out of memory" in message)
        or "node running low on memory" in message
        for name, module, message in zip(names, modules, messages, strict=True)
    ):
        return "ray_memory_monitor_oom", "oom.ray_memory_monitor"
    return "cpu_oom", "oom.cpu"


def _classify_output_boundary_failure(*, names: tuple[str, ...]) -> tuple[str, str] | None:
    classifications = {
        "governancefinalizationerror": (
            "governance_finalization_failure",
            "writer.finalize.failure",
        ),
        "catalogprojectionerror": (
            "catalog_projection_failure",
            "catalog.projection.failure",
        ),
        "catalogpublicationerror": (
            "catalog_publication_failure",
            "catalog.publish.failure",
        ),
        "annotationpublicationerror": (
            "annotation_publication_failure",
            "annotation.publish.failure",
        ),
        "governancepublicationconflict": (
            "governance_publication_failure",
            "governance.publish.failure",
        ),
        "providercommiterror": ("provider_commit_failure", "provider.commit.failure"),
    }
    for name in names:
        classification = classifications.get(name)
        if classification is not None:
            return classification
    return None


def _is_checkpoint_failure(
    *, names: tuple[str, ...], modules: tuple[str, ...], messages: tuple[str, ...]
) -> bool:
    return any(
        name.startswith("checkpoint")
        and name.endswith(("error", "conflict"))
        or module.startswith("recipe.govern.checkpoint")
        for name, module in zip(names, modules, strict=True)
    ) or any(
        marker in message
        for message in messages
        for marker in (
            "checkpoint map is full",
            "checkpoint completion conflict",
            "checkpoint restore payload conflict",
            "failed to read run checkpoint",
        )
    )


def _incident_stage_name(category: str) -> str:
    return {
        "annotation_publication_failure": "annotation.publish",
        "catalog_projection_failure": "catalog.project",
        "catalog_publication_failure": "catalog.publish",
        "checkpoint_failure": "checkpoint",
        "governance_finalization_failure": "writer.finalize",
        "governance_publication_failure": "governance.publish",
        "provider_commit_failure": "provider.commit",
    }.get(category, "runtime")


def _runtime_failure_context(
    error: BaseException, *, oom_evidence: OomEvidence | None
) -> tuple[str, str | None, int | None]:
    stage_name = oom_evidence.stage_name if oom_evidence is not None else None
    task_id = None
    attempt = None
    for item in _walk_exception_chain(error):
        if isinstance(item, ExecutionError):
            stage_name = stage_name or item.context.stage_name
            task_id = task_id or item.context.task_id
        if isinstance(item, WorkerExecutionError):
            stage_name = stage_name or next(iter(item.stage_names), None)
            attempt = attempt or item.max_attempts
    return stage_name or "runtime", task_id, attempt


def _is_retry_exhausted(*, chain: tuple[BaseException, ...], messages: tuple[str, ...]) -> bool:
    if any(
        isinstance(item, WorkerExecutionError)
        and item.max_attempts is not None
        and item.max_attempts > 1
        for item in chain
    ):
        return True
    return any(
        marker in message
        for message in messages
        for marker in (
            "retry exhausted",
            "retries exhausted",
            "retry attempts exhausted",
            "max attempts reached",
        )
    )


def _classify_topology_failure(
    *, names: tuple[str, ...], messages: tuple[str, ...]
) -> tuple[str, str] | None:
    if any(name in {"nodediederror", "nodelosterror"} for name in names) or any(
        marker in message
        for message in messages
        for marker in ("backend_error=nodediederror", "node died", "node lost")
    ):
        return "node_loss", "node.loss"
    if any(
        name in {"workercrashederror", "workerdiederror", "actordiederror"} for name in names
    ) or any(
        marker in message
        for message in messages
        for marker in (
            "backend_error=workercrashederror",
            "backend_error=actordiederror",
            "worker crashed",
            "worker died",
            "worker exited",
            "actor died",
        )
    ):
        return "worker_loss", "worker.loss"
    return None


def _walk_exception_chain(error: BaseException):  # type: ignore[no-untyped-def]
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for candidate in (
            current.__cause__,
            current.__context__,
            getattr(current, "cause", None),
        ):
            if isinstance(candidate, BaseException):
                pending.append(candidate)


def _known_oom_worker_ids(evidence: OomEvidence | None) -> tuple[str, ...]:
    if evidence is None or evidence.worker_id == "unknown-worker":
        return ()
    if evidence.worker_id.startswith("error:"):
        return ()
    return (sanitize_text(evidence.worker_id, limit=512),)


def build_run_evidence_manifest(
    *,
    run_id: str,
    started_at: str,
    source_root: Path,
    deployment_profile: Mapping[str, object],
    cpu_count: float | None,
    object_store_memory_bytes: int | None,
    plan: ExecutionPlan,
    dataset_plans: Sequence[DatasetTaskPlan],
) -> RunEvidenceManifest:
    source_digests = {
        dataset_plan.manifest.dataset_id: compute_source_fingerprint((dataset_plan,))
        for dataset_plan in dataset_plans
    }
    return _build_run_evidence_manifest(
        run_id=run_id,
        started_at=started_at,
        source_root=source_root,
        deployment_profile=deployment_profile,
        cpu_count=cpu_count,
        object_store_memory_bytes=object_store_memory_bytes,
        plan=plan,
        manifests=tuple(dataset_plan.manifest for dataset_plan in dataset_plans),
        source_digests=source_digests,
    )


def build_frozen_run_evidence_manifest(
    *,
    run_id: str,
    started_at: str,
    source_root: Path,
    deployment_profile: Mapping[str, object],
    cpu_count: float | None,
    object_store_memory_bytes: int | None,
    plan: ExecutionPlan,
    source: TaskPlanInput,
) -> RunEvidenceManifest:
    """Build Run identity by streaming frozen Tasks one Dataset at a time."""

    manifests = tuple(sorted(source.manifests, key=lambda item: item.dataset_id))
    source_digests = _build_frozen_dataset_digests(source, manifests=manifests)
    return _build_run_evidence_manifest(
        run_id=run_id,
        started_at=started_at,
        source_root=source_root,
        deployment_profile=deployment_profile,
        cpu_count=cpu_count,
        object_store_memory_bytes=object_store_memory_bytes,
        plan=plan,
        manifests=manifests,
        source_digests=source_digests,
    )


def _build_frozen_dataset_digests(
    source: TaskPlanInput, *, manifests: Sequence[DatasetManifest]
) -> dict[str, str]:
    if len({item.dataset_id for item in manifests}) != len(manifests):
        raise DataInvariantError("frozen source contains duplicate Dataset identities")

    digests: dict[str, str] = {}
    for manifest in manifests:

        def iter_refs(
            current_manifest: DatasetManifest = manifest,
        ) -> Iterator[EpisodeRef]:
            for task in source.iter_dataset_tasks(current_manifest):
                yield from task.episode_refs

        digests[manifest.dataset_id] = compute_dataset_source_fingerprint(manifest, iter_refs())
    return digests


def _build_run_evidence_manifest(
    *,
    run_id: str,
    started_at: str,
    source_root: Path,
    deployment_profile: Mapping[str, object],
    cpu_count: float | None,
    object_store_memory_bytes: int | None,
    plan: ExecutionPlan,
    manifests: Sequence[DatasetManifest],
    source_digests: Mapping[str, str],
) -> RunEvidenceManifest:
    missing = [
        "code.git_commit",
        "code.git_dirty",
        "code.image_digest",
        "code.dependency_digest",
        "deployment.gpu_count",
        "deployment.memory_limit_bytes",
    ]
    try:
        ray_version = importlib.metadata.version("ray")
    except importlib.metadata.PackageNotFoundError:
        ray_version = None
        missing.append("deployment.ray_version")
    return RunEvidenceManifest(
        run_id=run_id,
        started_at=started_at,
        code=build_runtime_code_identity(
            package_version=__version__,
            source_root=source_root,
            git_commit=None,
            git_dirty=None,
            image_digest=None,
            dependency_digest=None,
        ),
        plan=build_plan_identity(plan),
        datasets=build_dataset_identities(
            manifests,
            source_enumeration_digests=source_digests,
        ),
        deployment=build_deployment_identity(
            backend="ray_data",
            deployment_profile=deployment_profile,
            python_version=platform.python_version(),
            ray_version=ray_version,
            platform_name=platform.system().lower(),
            architecture=platform.machine().lower() or "unknown",
            cpu_count=cpu_count,
            gpu_count=None,
            memory_limit_bytes=None,
            object_store_memory_bytes=object_store_memory_bytes,
        ),
        missing=tuple(missing),
    )


def _find_frozen_episode_evidence(
    source: TaskPlanInput, episode_uids: set[str]
) -> dict[str, EpisodeEvidence]:
    """Find only requested Episode identities and stop once the bounded set is resolved."""

    unresolved = set(episode_uids)
    found: dict[str, EpisodeEvidence] = {}
    if not unresolved:
        return found
    for manifest in source.manifests:
        for task in source.iter_dataset_tasks(manifest):
            for ref in task.episode_refs:
                if ref.episode_uid not in unresolved:
                    continue
                found[ref.episode_uid] = EpisodeEvidence(
                    episode_uid=ref.episode_uid,
                    dataset_id=manifest.dataset_id,
                    source_ref=tuple(sorted(ref.source_ref.lineage_dict().items())),
                    frame_count=ref.frame_count,
                )
                unresolved.remove(ref.episode_uid)
                if not unresolved:
                    return found
    return found


def _build_episode_evidence_index(
    dataset_plans: Sequence[DatasetTaskPlan],
) -> dict[str, EpisodeEvidence]:
    index: dict[str, EpisodeEvidence] = {}
    for dataset_plan in dataset_plans:
        for ref in dataset_plan.episode_refs:
            index.setdefault(
                ref.episode_uid,
                EpisodeEvidence(
                    episode_uid=ref.episode_uid,
                    dataset_id=dataset_plan.manifest.dataset_id,
                    source_ref=tuple(sorted(ref.source_ref.lineage_dict().items())),
                    frame_count=ref.frame_count,
                ),
            )
    return index


def _build_stage_summaries(
    *,
    stage_names: Sequence[str],
    failures: Sequence[FailedTask],
    skipped: Sequence[SkippedTask],
) -> tuple[StageRunSummary, ...]:
    """Return only per-stage values that the current executor reports reliably."""

    failure_uids: dict[str, set[str]] = {}
    skipped_uids: dict[str, set[str]] = {}
    for failure in failures:
        failure_uids.setdefault(failure.stage_name, set()).update(failure.episode_uids)
    for item in skipped:
        skipped_uids.setdefault(item.stage_name, set()).update(item.episode_uids)

    planned_names = tuple(dict.fromkeys(stage_names))
    unplanned_names = tuple(
        sorted((set(failure_uids) | set(skipped_uids)).difference(planned_names))
    )
    return tuple(
        StageRunSummary(
            stage_name=stage_name,
            input_count=None,
            output_count=None,
            processed_count=None,
            failed_count=len(failure_uids.get(stage_name, ())),
            skipped_count=len(skipped_uids.get(stage_name, ())),
            retry_count=None,
            wall_time_seconds=None,
            throughput_per_second=None,
            effective_parallelism_high_watermark=None,
            in_flight_high_watermark=None,
        )
        for stage_name in (*planned_names, *unplanned_names)
    )


def build_stage_metric_summaries(
    snapshot: StageMetricSnapshot,
    *,
    stage_names: Sequence[str] = (),
) -> tuple[StageRunSummary, ...]:
    """Project a backend-neutral immutable snapshot into Evidence v2 Stage rows."""

    by_name = {stage.logical_stage_name: stage for stage in snapshot.stages}
    group_parallelism = {group.name: group.parallelism for group in snapshot.physical_groups}
    planned_names = tuple(dict.fromkeys(stage_names))
    names = (*planned_names, *sorted(set(by_name).difference(planned_names)))
    rows: list[StageRunSummary] = []
    for stage_name in names:
        stage = by_name.get(stage_name)
        if stage is None:
            rows.append(
                StageRunSummary(
                    stage_name=stage_name,
                    input_count=None,
                    output_count=None,
                    processed_count=None,
                    failed_count=None,
                    skipped_count=None,
                    retry_count=None,
                    wall_time_seconds=None,
                    throughput_per_second=None,
                    effective_parallelism_high_watermark=None,
                    in_flight_high_watermark=None,
                    metrics_complete=False,
                    missing_reasons=("metric_batch_missing",),
                )
            )
            continue
        parallelism = tuple(
            group_parallelism[group]
            for group in stage.physical_group_names
            if group in group_parallelism
        )
        trusted = stage.complete and not snapshot.transport_issues
        rows.append(
            StageRunSummary(
                stage_name=stage.logical_stage_name,
                input_count=stage.input_count if trusted else None,
                output_count=stage.output_count if trusted else None,
                processed_count=stage.processed_count if trusted else None,
                failed_count=stage.failed_count if trusted else None,
                skipped_count=stage.skipped_count if trusted else None,
                retry_count=stage.retry_count if trusted else None,
                wall_time_seconds=stage.active_wall_time_seconds if trusted else None,
                throughput_per_second=stage.throughput_per_second if trusted else None,
                effective_parallelism_high_watermark=max(parallelism) if parallelism else None,
                in_flight_high_watermark=None,
                physical_group_names=stage.physical_group_names,
                flow_generations=stage.flow_generations,
                batch_count=stage.batch_count if trusted else None,
                attempt_count=stage.attempt_count if trusted else None,
                service_duration_count=(stage.attempt_service_duration_count if trusted else None),
                service_duration_seconds=(
                    stage.attempt_service_duration_seconds if trusted else None
                ),
                batch_duration_count=stage.batch_duration_count if trusted else None,
                batch_duration_seconds=stage.batch_duration_seconds if trusted else None,
                retry_backoff_seconds=stage.retry_backoff_seconds if trusted else None,
                active_started_at=stage.active_started_at if trusted else None,
                active_finished_at=stage.active_finished_at if trusted else None,
                metrics_complete=trusted,
                missing_reasons=tuple(
                    sorted(set(stage.missing_reasons) | set(snapshot.transport_issues))
                ),
            )
        )
    return tuple(rows)


def runtime_deployment_profile(*, cluster_client: object, executor: object) -> dict[str, object]:
    """Return a compact, secret-free identity for execution settings owned by deployment."""

    return {
        "cluster": {
            "client_type": _type_name(cluster_client),
            "num_cpus": getattr(cluster_client, "num_cpus", None),
            "object_store_memory_bytes": getattr(cluster_client, "object_store_memory_bytes", None),
        },
        "executor": {
            "executor_type": _type_name(executor),
            "actor_pool_size": getattr(executor, "actor_pool_size", None),
            "enable_auto_fusion": getattr(executor, "enable_auto_fusion", None),
            "memory_profile": _memory_profile_identity(getattr(executor, "memory_profile", None)),
            "ray_data_profile": _ray_data_profile_identity(
                getattr(executor, "ray_data_profile", None)
            ),
            "stage_resource_report": getattr(executor, "stage_resource_report", ()),
        },
    }


def _memory_profile_identity(profile: object) -> dict[str, object] | None:
    if profile is None:
        return None
    return {
        "max_serialized_task_bytes": getattr(profile, "max_serialized_task_bytes", None),
        "ray_spill_directory": _optional_path(getattr(profile, "ray_spill_directory", None)),
    }


def _ray_data_profile_identity(profile: object) -> dict[str, object] | None:
    if profile is None:
        return None
    actor_pool = getattr(profile, "actor_pool", None)
    overrides = getattr(profile, "stage_overrides", {})
    stage_overrides = {}
    for name, override in sorted(overrides.items(), key=lambda item: str(item[0])):
        settings = {
            "task_pool_max_workers": getattr(override, "task_pool_max_workers", None),
            "actor_pool": _actor_pool_identity(getattr(override, "actor_pool", None)),
            "task_max_calls": getattr(override, "task_max_calls", None),
            "cpus": getattr(override, "cpus", None),
        }
        batch_size = getattr(override, "task_batch_size", None)
        if batch_size is not None:
            settings["task_batch_size"] = batch_size
        stage_overrides[str(name)] = settings
    return {
        "task_pool_max_workers": getattr(profile, "task_pool_max_workers", None),
        "actor_pool": _actor_pool_identity(actor_pool),
        "normal_max_tasks_in_flight_per_actor": getattr(
            profile, "normal_max_tasks_in_flight_per_actor", None
        ),
        "recovering_max_tasks_in_flight_per_actor": getattr(
            profile, "recovering_max_tasks_in_flight_per_actor", None
        ),
        "backpressure_mode": getattr(profile, "backpressure_mode", None),
        "diagnostics_mode": _enum_value(getattr(profile, "diagnostics_mode", None)),
        "stage_overrides": stage_overrides,
    }


def _actor_pool_identity(profile: object) -> dict[str, object] | None:
    if profile is None:
        return None
    return {
        "mode": _enum_value(getattr(profile, "mode", None)),
        "min_workers": getattr(profile, "min_workers", None),
        "initial_workers": getattr(profile, "initial_workers", None),
        "max_workers": getattr(profile, "max_workers", None),
    }


def _enum_value(value: object) -> object:
    return getattr(value, "value", value)


def _optional_path(value: object) -> str | None:
    return None if value is None else str(value)


def _type_name(value: object) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
