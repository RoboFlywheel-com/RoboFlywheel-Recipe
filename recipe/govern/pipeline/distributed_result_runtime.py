"""Owner-side ingestion of bounded Ray objects and checkpoint references."""

from __future__ import annotations

import logging
import sqlite3
import time
from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from threading import Event
from typing import TYPE_CHECKING, Any

from recipe.common.core.errors import (
    ContractError,
    DataInvariantError,
    ExecutionContext,
    ExecutionError,
)
from recipe.common.core.models import DatasetManifest
from recipe.common.core.tasks import EpisodeRefTask, FailedTask, SkippedTask
from recipe.executor.ray_data.dataset_admission import DatasetBoundary
from recipe.executor.ray_data.executor import ExecutionResult
from recipe.executor.ray_data.memory_pressure import MemoryPressureGate
from recipe.executor.ray_data.object_transport import ResultTransport, get_with_cancellation
from recipe.govern.checkpoint.result_shards import (
    MAX_RESULT_SHARD_COMMIT_BATCH,
    ResultShardDescriptor,
    ResultShardFiles,
    TaskReplayError,
    _compact_ranges,
    encode_task_result_identity,
)
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.governance.replay_records import PreparedTaskReplay
from recipe.govern.pipeline.replay_decoder import (
    DecodedReplay,
    ReplayDecoder,
)
from recipe.govern.pipeline.result_handoff import (
    ReplayAdmissionError,
    ResultHandoff,
    ResultReference,
)
from recipe.govern.pipeline.result_processing import (
    RESULT_COMMIT_WORKERS,
    RESULT_TRANSFER_WORKERS,
    DatasetCompletion,
    ResultMemoryEstimator,
)
from recipe.govern.pipeline.result_transport import WorkerResultStager, terminal_task_coverage
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.stages.writers.governance import GovernanceTaskResult

if TYPE_CHECKING:
    from recipe.govern.pipeline.shard_checkpoint_runtime import ShardCheckpointTaskRunner

_LOGGER = logging.getLogger(__name__)
_RESULT_COMMIT_BATCH_WAIT_SECONDS = 0.05


@dataclass
class _PreparedResult:
    reference: ResultReference
    result: GovernanceTaskResult | PreparedTaskReplay | None
    task: EpisodeRefTask
    manifest: DatasetManifest
    lease: int
    ingested: bool = False
    local_inputs: Mapping[str, object] | None = None


@dataclass
class _FetchedResult:
    result: object | None
    elapsed: float


def run_distributed_results(
    runner: ShardCheckpointTaskRunner,
) -> tuple[ExecutionResult, TaskStreamAccounting, int]:
    """The Driver alone validates, commits and ingests; control only queues references."""
    import ray

    replay_worker_limit = max(1, int(ray.cluster_resources().get("CPU", 1)))

    from recipe.govern.pipeline.shard_checkpoint_runtime import (
        _terminal_task_identity,
        _validate_result,
    )

    pressure = MemoryPressureGate()
    pressure.validate_budget(runner.budget_bytes)
    transport = ResultTransport(driver_budget_bytes=runner.budget_bytes)
    estimator = ResultMemoryEstimator()
    schema = getattr(runner.plan.pipeline.stages[-1], "governance_schema", None)
    if not isinstance(schema, GovernanceSchemaDescriptor):
        raise DataInvariantError("terminal Governance writer requires a frozen schema")
    inbox = ResultHandoff(
        budget_bytes=runner.budget_bytes,
        run_id=runner.run_id,
        estimate_workspace=lambda rows, size: estimator.estimate_input_workspace(
            schema, rows, size
        ),
        pressured=pressure.pressured,
    )
    inbox.configure_source_datasets(
        seal.manifest.dataset_id for seal in runner.source.collection.datasets
    )
    encoder = WorkerResultStager(
        transport.owners, runner.run_id, runner.plan.fingerprint, runner.source_fingerprint
    )
    with sqlite3.connect(
        runner.accounting_path.as_uri() + "?mode=ro", uri=True, check_same_thread=False
    ) as counts:
        encoder.max_episode_rows = int(
            counts.execute("SELECT COALESCE(MAX(episode_count),1) FROM task").fetchone()[0]
        )
    accounting = runner.accounting
    retained: list[tuple[object, int]] = []
    completions: dict[str, DatasetCompletion] = {}
    publications: list[tuple[DatasetCompletion, Any]] = []
    committed_tasks = committed_episodes = ingested_tasks = published_datasets = 0
    checkpoint_transactions = largest_commit_batch = 0
    replay_admission_deferrals = 0
    sqlite_reused_tasks = 0
    sqlite_check_seconds = 0.0
    local_inputs_checked: set[str] = set()
    transfer_bytes = 0
    transfer_seconds = validation_seconds = commit_seconds = ingest_seconds = replay_seconds = 0.0
    ingestion_flush_seconds = replay_workspace_seconds = sqlite_workspace_seconds = 0.0
    cancelled = Event()

    def progress(stage: str) -> None:
        runner.observer.record_resume_accounting(
            accounting.snapshot(), total_episodes=accounting.total_episodes, stage_name=stage
        )

    def flush() -> None:
        nonlocal ingestion_flush_seconds
        if not retained:
            return
        if runner.on_ingestion_flush is not None:
            started = time.monotonic()
            runner.on_ingestion_flush()
            ingestion_flush_seconds += time.monotonic() - started
        amount = sum(size for _, size in retained)
        retained.clear()
        inbox.release(amount)

    def estimate_replay_workspace(reference: ResultReference) -> int:
        nonlocal replay_workspace_seconds
        assert reference.descriptor is not None
        started = time.monotonic()
        try:
            return runner.files.estimate_task_workspace(reference.descriptor, reference.task_id)
        except DataInvariantError as error:
            raise TaskReplayError(reference.task_id, str(error)) from error
        finally:
            replay_workspace_seconds += time.monotonic() - started

    def try_restore(reference: ResultReference) -> bool:
        if reference.descriptor is None:
            return inbox.try_restore(replace(reference, local_inputs=None))
        if runner.persisted_inputs is None:
            reference = replace(reference, local_inputs=None)
        # A deferred Task retains only its accounting cursor bit. Estimates
        # belong to admitted references, never to the source's full scan.
        workspace = (
            estimate_replay_workspace(reference) if reference.local_inputs is None else 65536
        )
        reference = replace(reference, workspace_bytes=workspace)
        try:
            return inbox.try_restore(reference)
        except ReplayAdmissionError:
            if reference.local_inputs is None:
                raise
            # SQL reuse is optional; its proof must not exclude a Task whose
            # original checkpoint window fits the same shared budget.
            reference = replace(reference, local_inputs=None, workspace_bytes=0)
            return inbox.try_restore(
                replace(reference, workspace_bytes=estimate_replay_workspace(reference))
            )

    def notify(callback: Any, task: EpisodeRefTask, manifest: DatasetManifest) -> None:
        if callback is not None:
            try:
                callback(task, manifest)
            except Exception:
                _LOGGER.warning(
                    "post-commit cache dispatch failed run_id=%s task_id=%s",
                    runner.run_id,
                    task.task_id,
                    exc_info=True,
                )

    def load_source_task(
        manifest: DatasetManifest, task_id: str, path: str, offset: int, length: int
    ) -> EpisodeRefTask:
        task = runner.source.load_task_at(manifest, path=path, offset=offset, length=length)
        if task.task_id != task_id:
            raise DataInvariantError("Task differs from frozen plan location")
        return task

    def pending_tasks(manifest: DatasetManifest) -> Iterator[EpisodeRefTask | DatasetBoundary]:
        nonlocal replay_admission_deferrals
        connection = sqlite3.connect(
            runner.accounting_path.as_uri() + "?mode=rw", uri=True, check_same_thread=False
        )
        try:
            connection.execute("PRAGMA cache_size=-2048")
            last_row = 0
            while batch := connection.execute(
                "SELECT rowid,id,path,offset,length FROM task "
                "WHERE dataset_id=? AND rowid>? ORDER BY rowid LIMIT 256",
                (manifest.dataset_id, last_row),
            ).fetchall():
                last_row = batch[-1][0]
                lookups = ray.get(runner.actor.lookup_task_commits.remote([r[1] for r in batch]))
                if len(lookups) != len(batch):
                    raise DataInvariantError("checkpoint Task lookup length differs")
                proofs = [None if item is None else item["local_inputs"] for item in lookups]
                if len(proofs) != len(batch):
                    raise DataInvariantError("local input Task lookup length differs")
                for (_, task_id, path, offset, length), raw, proof in zip(
                    batch, lookups, proofs, strict=True
                ):
                    if raw is None:
                        # Do not retain the yielded payload in this suspended
                        # generator when the admission owner offloads lookahead.
                        yield load_source_task(manifest, task_id, path, offset, length)
                    else:
                        raw = raw["descriptor"]
                        settled = runner.settled_datasets is not None and runner.settled_datasets(
                            manifest.dataset_id
                        )
                        descriptor = None if settled else ResultShardDescriptor.from_dict(raw)
                        reference = ResultReference(
                            task_id, manifest.dataset_id, descriptor, local_inputs=proof
                        )
                        if not try_restore(reference):
                            # Only a cursor bit is retained. A replay descriptor
                            # must not block later inputs needed to fill a batch.
                            with connection:
                                connection.execute(
                                    "UPDATE task SET replay_deferred=1 WHERE id=?", (task_id,)
                                )
                            replay_admission_deferrals += 1
        finally:
            connection.close()

    def datasets() -> Iterator[tuple[str, Iterator[EpisodeRefTask | DatasetBoundary]]]:
        for seal in runner.source.collection.datasets:
            yield seal.manifest.dataset_id, pending_tasks(seal.manifest)

    def execute() -> ExecutionResult:
        return runner.executor.execute_dataset_task_stream(
            runner.plan,
            datasets=datasets(),
            start_stage_index=runner.start_stage_index,
            run_id=runner.run_id,
            checkpoint_enabled=False,
            terminal_event_consumer=lambda _: None,
            terminal_task_identity=_terminal_task_identity,
            terminal_task_coverage=terminal_task_coverage,
            terminal_transform=encoder,
            result_receiver=inbox,
        )

    def check_reference(reference: ResultReference) -> None:
        descriptor = reference.descriptor
        if descriptor is None:
            return
        descriptor.validate()
        if (
            descriptor.run_id != runner.run_id
            or descriptor.plan_fingerprint != runner.plan.fingerprint
            or descriptor.source_fingerprint != runner.source_fingerprint
        ):
            raise DataInvariantError("result shard identity differs from frozen Run")

    def transfer(reference: ResultReference, lease: int) -> _FetchedResult:
        started = time.monotonic()
        assert reference.live is not None and reference.descriptor is not None
        check_reference(reference)
        files = ResultShardFiles(runner.files.root.parent, run_id=runner.run_id)
        files.import_blocks(
            reference.descriptor,
            reference.live.object.blocks(
                reference.descriptor.size_bytes, cancelled, min(2 * 1024**2, max(1, lease // 8))
            ),
        )
        return _FetchedResult(reference.live.object.load(cancelled), time.monotonic() - started)

    def acquire_live(reference: ResultReference) -> int | None:
        assert reference.live is not None
        lease = int(4 * reference.live.raw_bytes + 6 * reference.live.encoded_bytes)
        if not inbox.try_acquire(lease, task_id=reference.task_id):
            flush()
            if not inbox.try_acquire(lease, task_id=reference.task_id):
                return None
        return lease

    workspace_estimates: dict[str, int] = {}
    replay_base_estimates: dict[str, int] = {}
    remeasured_tasks: set[str] = set()
    serial_replay_tasks: set[str] = set()

    def replay_base_workspace(reference: ResultReference) -> int:
        value = replay_base_estimates.get(reference.task_id)
        if value is None:
            value = (
                reference.workspace_bytes
                if reference.local_inputs is None and reference.workspace_bytes
                else estimate_replay_workspace(reference)
            )
            replay_base_estimates[reference.task_id] = value
        return value

    def prepare_result(
        reference: ResultReference, loaded: object | None = None, live_lease: int = 0
    ) -> _PreparedResult | None:
        descriptor = reference.descriptor
        check_reference(reference)
        if reference.live is not None:
            if not isinstance(loaded, GovernanceTaskResult):
                raise DataInvariantError("transport result is not a complete Governance Task")
            task, manifest = accounting.load_task(reference.task_id)
            _validate_result(task, loaded, manifest)
            if reference.dataset_id != manifest.dataset_id or any(
                row.identity.run_id != runner.run_id
                or row.identity.dataset_id != manifest.dataset_id
                for row in loaded.rows
            ):
                raise DataInvariantError("transport result identity differs from frozen Run")
            if terminal_task_coverage(loaded) != reference.live.coverage:
                raise DataInvariantError("transport result coverage differs from descriptor")
            assert descriptor is not None
            if len(descriptor.tasks) != 1 or len(descriptor.coverage) != 1:
                raise DataInvariantError("transport requires one complete Task")
            identity, _ = encode_task_result_identity(loaded)
            expected_ranges = _compact_ranges(
                sorted(ref.source_ref.source_order for ref in task.episode_refs)
            )
            coverage = descriptor.coverage[0]
            if (
                identity != descriptor.tasks[0]
                or coverage.dataset_id != manifest.dataset_id
                or coverage.ranges != expected_ranges
                or coverage.episode_count != len(task.episode_refs)
            ):
                raise DataInvariantError("transport Task digest or coverage differs")
            measurement = estimator.measure(loaded)
            if measurement.raw_bytes + 3 * measurement.encoded_hint_bytes > live_lease:
                raise DataInvariantError("live result exceeds its admitted processing lease")
            return _PreparedResult(reference, loaded, task, manifest, live_lease)
        if descriptor is None:
            task, manifest = accounting.load_task(reference.task_id)
            return _PreparedResult(reference, None, task, manifest, 0)
        lease = workspace_estimates.get(reference.task_id)
        if lease is None:
            lease = replay_base_workspace(reference)
            workspace_estimates[reference.task_id] = lease
        if not inbox.try_acquire(lease, task_id=reference.task_id):
            flush()
            if not inbox.try_acquire(lease, task_id=reference.task_id):
                return None
        # Already admitted work must drain under pressure. New upstream work is
        # paused by can_admit; waiting here could strand the node's work leases.
        task, manifest = accounting.load_task(reference.task_id)
        try:
            results = tuple(runner.files.iter_results(descriptor, task_id=reference.task_id))
            if len(results) != 1:
                raise DataInvariantError("committed shard lacks planned Task result")
            result = results[0]
            del results
            _validate_result(task, result, manifest)
        except DataInvariantError as error:
            raise TaskReplayError(reference.task_id, str(error)) from error
        measurement = estimator.measure(result)
        required = measurement.raw_bytes + 3 * measurement.encoded_hint_bytes
        if required > lease:
            if required <= runner.budget_bytes and inbox.try_acquire(
                required - lease, task_id=reference.task_id
            ):
                lease = required
            else:
                # Never wait for credit with an underestimated wide result held.
                # Immediate growth can reuse the decode; blocked growth must drop
                # it before flushing retained downstream work and retrying.
                del result
                inbox.release(lease)
                if reference.task_id in remeasured_tasks:
                    raise DataInvariantError("result workspace measurement changed on retry")
                workspace_estimates[reference.task_id] = required
                remeasured_tasks.add(reference.task_id)
                return None
        workspace_estimates.pop(reference.task_id)
        remeasured_tasks.discard(reference.task_id)
        return _PreparedResult(reference, result, task, manifest, lease)

    def prepare(
        reference: ResultReference, loaded: object | None = None, live_lease: int = 0
    ) -> _PreparedResult | None:
        nonlocal validation_seconds, replay_seconds
        started = time.monotonic()
        try:
            prepared = prepare_result(reference, loaded, live_lease)
            if (
                prepared is not None
                and reference.live is not None
                and runner.before_commit_result is not None
            ):
                assert isinstance(prepared.result, GovernanceTaskResult)
                prepared.result = runner.before_commit_result(prepared.result)
            return prepared
        finally:
            elapsed = time.monotonic() - started
            validation_seconds += elapsed
            if reference.live is None:
                replay_seconds += elapsed

    def commit(batch: tuple[_PreparedResult, ...]) -> float:
        started = time.monotonic()
        descriptors = []
        local_inputs = {}
        for prepared in batch:
            assert isinstance(prepared.result, GovernanceTaskResult)
            assert prepared.reference.live is not None
            descriptor = prepared.reference.descriptor
            assert descriptor is not None
            descriptors.append(descriptor.to_dict())
            if prepared.local_inputs is not None:
                local_inputs[prepared.task.task_id] = dict(prepared.local_inputs)
        if len(descriptors) == 1:
            args: tuple[Any, ...] = (descriptors[0],)
            if local_inputs:
                args = (*args, local_inputs)
            response = runner.actor.commit_result_shard.remote(*args)
        else:
            response = runner.actor.commit_result_shards.remote(descriptors, local_inputs or None)
        get_with_cancellation(response, cancelled)
        return time.monotonic() - started

    def finish_result(prepared: _PreparedResult) -> None:
        nonlocal committed_tasks, committed_episodes, ingested_tasks, ingest_seconds
        reference, result = prepared.reference, prepared.result
        live = reference.live
        if live is not None:
            committed_tasks += 1
            committed_episodes += len(prepared.task.episode_refs)
        accounting.account_task("processed" if live is not None else "restored", reference.task_id)
        notify(
            runner.on_committed_task if live is not None else runner.on_restored_task,
            prepared.task,
            prepared.manifest,
        )
        if prepared.ingested:
            prepared.result = None
            inbox.release(prepared.lease)
        elif result is not None:
            started = time.monotonic()
            if isinstance(result, PreparedTaskReplay):
                if runner.on_replay_records is None:
                    raise DataInvariantError("prepared replay has no owner consumer")
                cleared = runner.on_replay_records(result)
            else:
                cleared = runner.on_result(result)
            if runner.persisted_inputs is not None:
                if runner.on_ingestion_flush is not None:
                    runner.on_ingestion_flush()
                proof = runner.persisted_inputs(prepared.task, prepared.manifest)
                if proof is None or reference.descriptor is None:
                    raise DataInvariantError("replayed Task publication inputs are not durable")
                get_with_cancellation(
                    runner.actor.commit_replayed_task.remote(
                        reference.descriptor.to_dict(), reference.task_id, dict(proof)
                    ),
                    cancelled,
                )
                cleared = True
            ingest_seconds += time.monotonic() - started
            retained.append((result, prepared.lease))
            prepared.result = None
            del result
            if cleared is not False:
                amount = sum(size for _, size in retained)
                retained.clear()
                inbox.release(amount)
            ingested_tasks += 1
        local_inputs_checked.discard(reference.task_id)
        workspace_estimates.pop(reference.task_id, None)
        replay_base_estimates.pop(reference.task_id, None)
        inbox.completed(reference, len(prepared.task.episode_refs))
        progress("checkpoint.task" if live is not None else "checkpoint.replay")
        _LOGGER.info(
            "result handoff drain run_id=%s task_id=%s rows=%d lease_bytes=%d restored=%s",
            runner.run_id,
            reference.task_id,
            len(prepared.task.episode_refs),
            prepared.lease,
            live is None,
        )

    def finish(prepared: _PreparedResult) -> None:
        try:
            finish_result(prepared)
        except DataInvariantError as error:
            if prepared.reference.live is not None:
                raise
            raise TaskReplayError(prepared.reference.task_id, str(error)) from error

    commit_batch_size = min(runner.result_commit_batch_size, MAX_RESULT_SHARD_COMMIT_BATCH)
    if commit_batch_size > 1 and not hasattr(runner.actor, "commit_result_shards"):
        _LOGGER.warning(
            "Using single Task checkpoint commits with an older actor run_id=%s", runner.run_id
        )
        commit_batch_size = 1
    batching = commit_batch_size > 1
    transfer_workers = max(RESULT_TRANSFER_WORKERS, commit_batch_size)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recipe-driver-control")
    transfer_pool = ThreadPoolExecutor(
        max_workers=transfer_workers, thread_name_prefix="result-transfer"
    )
    commit_pool = ThreadPoolExecutor(
        max_workers=RESULT_COMMIT_WORKERS, thread_name_prefix="result-commit"
    )
    transfers: dict[Future[_FetchedResult], tuple[ResultReference, int]] = {}
    commits: dict[Future[float], tuple[_PreparedResult, ...]] = {}
    ingestion_batch: list[_PreparedResult] = []
    batch_started = 0.0
    replay_decoder = ReplayDecoder(
        runner.files.root.parent,
        budget_bytes=runner.budget_bytes,
        max_workers=replay_worker_limit,
    )
    replays: deque[tuple[Future[DecodedReplay], ResultReference, int]] = deque()
    replay_decoded_tasks = 0
    ready: deque[ResultReference] = deque()
    control: Future[Any] | None = None
    blocked_state: object = None
    deferred_cursor: str | None = None
    deferred_revision = -1
    source_datasets_completed = 0

    def notify_done(_future: Future[Any]) -> None:
        inbox.notify_progress()

    def can_prepare() -> bool:
        if batching:
            return len(commits) < RESULT_COMMIT_WORKERS and len(ingestion_batch) < commit_batch_size
        return len(commits) + len(ingestion_batch) < RESULT_COMMIT_WORKERS

    def completed_work() -> bool:
        return (
            bool(replays and replays[0][0].done())
            or any(job.done() and job.exception() is not None for job, _, _ in replays)
            or any(job.done() for job in commits)
            or (can_prepare() and any(job.done() for job in transfers))
        )

    try:
        control = pool.submit(copy_context().run, execute)
        control.add_done_callback(notify_done)
        while True:
            if runner.on_progress is not None and not (commits or ingestion_batch):
                runner.on_progress()
            for replay_job, _reference, _ in replays:
                if replay_job.done():
                    error = replay_job.exception()
                    if error is not None:
                        raise error
            while replays and replays[0][0].done():
                replay_job, reference, lease = replays.popleft()
                decoded = replay_job.result()
                result, decoded.result = decoded.result, None
                replay_decoded_tasks += 1
                replay_seconds += decoded.decode_seconds
                required = decoded.required_bytes
                if result is None or required > runner.budget_bytes:
                    # A formerly valid single Task may fit the original serial
                    # workspace but not simultaneous process/transport copies.
                    del result
                    inbox.release(lease)
                    if decoded.serial_required_bytes > runner.budget_bytes:
                        raise DataInvariantError(
                            f"result completion lease exceeds budget run_id={runner.run_id} "
                            f"estimated_bytes={decoded.serial_required_bytes} "
                            f"budget_bytes={runner.budget_bytes}"
                        )
                    serial_replay_tasks.add(reference.task_id)
                    remeasured_tasks.discard(reference.task_id)
                    workspace_estimates.pop(reference.task_id, None)
                    ready.appendleft(reference)
                    continue
                assert result is not None
                if required > lease and not inbox.try_acquire(
                    required - lease, task_id=reference.task_id
                ):
                    del result
                    inbox.release(lease)
                    if reference.task_id in remeasured_tasks:
                        raise DataInvariantError("result workspace measurement changed on retry")
                    remeasured_tasks.add(reference.task_id)
                    workspace_estimates[reference.task_id] = required
                    ready.appendleft(reference)
                    continue
                if required < lease:
                    inbox.release(lease - required)
                lease = required
                remeasured_tasks.discard(reference.task_id)
                started = time.monotonic()
                task, manifest = accounting.load_task(reference.task_id)
                try:
                    _validate_result(task, result, manifest)
                except DataInvariantError as error:
                    raise TaskReplayError(reference.task_id, str(error)) from error
                if isinstance(result, PreparedTaskReplay) and (
                    result.identity.run_id != runner.run_id
                    or result.identity.dataset_id != manifest.dataset_id
                    or any(
                        row.identity != result.identity
                        or row.schema_descriptor != result.schema_descriptor
                        for row in result.rows
                    )
                ):
                    raise TaskReplayError(
                        reference.task_id, "prepared replay context differs from frozen Run"
                    )
                validation_seconds += decoded.decode_seconds + time.monotonic() - started
                replay_candidate = _PreparedResult(reference, result, task, manifest, lease)
                del result
                finish(replay_candidate)
                del replay_candidate, decoded, replay_job
            for transfer_job, (reference, lease) in tuple(transfers.items()):
                if transfer_job.done() and can_prepare():
                    fetched = transfer_job.result()
                    loaded, fetched.result = fetched.result, None
                    transfer_seconds += fetched.elapsed
                    assert reference.live is not None
                    transfer_bytes += reference.live.encoded_bytes
                    candidate = prepare(reference, loaded, lease)
                    del loaded
                    assert candidate is not None
                    # The durable shard and validated Driver copy now own the
                    # result. Keep the Driver lease through SQL and Task commit.
                    reference.live.object.release(cancelled)
                    if runner.persisted_inputs is not None:
                        assert isinstance(candidate.result, GovernanceTaskResult)
                        ingest_started = time.monotonic()
                        runner.on_result(candidate.result)
                        ingest_seconds += time.monotonic() - ingest_started
                    if not ingestion_batch:
                        batch_started = time.monotonic()
                    ingestion_batch.append(candidate)
                    del candidate
                    del transfers[transfer_job]
            if ingestion_batch and (
                not batching
                or len(ingestion_batch) >= commit_batch_size
                or inbox.control_waiting
                or time.monotonic() - batch_started >= _RESULT_COMMIT_BATCH_WAIT_SECONDS
            ):
                if runner.persisted_inputs is not None:
                    ingest_started = time.monotonic()
                    if runner.on_ingestion_flush is not None:
                        runner.on_ingestion_flush()
                    for candidate in ingestion_batch:
                        candidate.local_inputs = runner.persisted_inputs(
                            candidate.task, candidate.manifest
                        )
                        if candidate.local_inputs is None:
                            raise DataInvariantError("Task publication inputs are not durable")
                        candidate.ingested = True
                        ingested_tasks += 1
                    del candidate
                    ingest_seconds += time.monotonic() - ingest_started
                groups = (
                    (tuple(ingestion_batch),)
                    if batching
                    else tuple((candidate,) for candidate in ingestion_batch)
                )
                for group in groups:
                    commit_job = commit_pool.submit(copy_context().run, commit, group)
                    commits[commit_job] = group
                    commit_job.add_done_callback(notify_done)
                del group, groups
                ingestion_batch.clear()
            for committed_job, committed_group in tuple(commits.items()):
                if committed_job.done():
                    commit_seconds += committed_job.result()
                    checkpoint_transactions += 1
                    largest_commit_batch = max(largest_commit_batch, len(committed_group))
                    for prepared in committed_group:
                        finish(prepared)
                    del prepared
                    del commits[committed_job]
                del committed_group
            for reference in tuple(ready):
                if (
                    reference.live is None
                    or len(transfers) + len(ingestion_batch) >= transfer_workers
                ):
                    continue
                live_lease = acquire_live(reference)
                if live_lease is not None:
                    ready.remove(reference)
                    job = transfer_pool.submit(copy_context().run, transfer, reference, live_lease)
                    transfers[job] = (reference, live_lease)
                    job.add_done_callback(notify_done)
            for reference in tuple(ready):
                if reference.live is not None or len(commits) >= 2:
                    continue
                if (
                    runner.persisted_inputs is not None
                    and reference.descriptor is not None
                    and reference.local_inputs is not None
                    and reference.task_id not in local_inputs_checked
                ):
                    check_reference(reference)
                    sql_lease = workspace_estimates.get(reference.task_id)
                    if sql_lease is None:
                        sql_lease = reference.workspace_bytes
                        workspace_estimates[reference.task_id] = sql_lease
                    if not inbox.try_acquire(sql_lease, task_id=reference.task_id):
                        flush()
                        continue
                    checked = time.monotonic()
                    try:
                        task, manifest = accounting.load_task(reference.task_id)
                        current = runner.persisted_inputs(task, manifest)
                        reusable = (
                            reference.local_inputs.get("schema_version")
                            == "sqlite-publication-inputs/v2"
                            and current == reference.local_inputs
                        )
                    finally:
                        sqlite_check_seconds += time.monotonic() - checked
                        inbox.release(sql_lease)
                    workspace_estimates.pop(reference.task_id, None)
                    local_inputs_checked.add(reference.task_id)
                    if reusable:
                        ready.remove(reference)
                        sqlite_reused_tasks += 1
                        finish(_PreparedResult(reference, None, task, manifest, 0))
                        continue
                if reference.descriptor is None or reference.task_id in serial_replay_tasks:
                    candidate = prepare(reference)
                    if candidate is not None:
                        ready.remove(reference)
                        serial_replay_tasks.discard(reference.task_id)
                        finish(candidate)
                        del candidate
                elif len(replays) < replay_worker_limit:
                    check_reference(reference)
                    estimated_lease = workspace_estimates.get(reference.task_id)
                    if estimated_lease is None:
                        estimated_lease = replay_decoder.workspace_factor * replay_base_workspace(
                            reference
                        )
                        workspace_estimates[reference.task_id] = estimated_lease
                    if estimated_lease > runner.budget_bytes:
                        serial_replay_tasks.add(reference.task_id)
                        workspace_estimates.pop(reference.task_id, None)
                    elif inbox.try_acquire(estimated_lease, task_id=reference.task_id):
                        ready.remove(reference)
                        if runner.replay_encoding_spec is None:
                            replay_job = replay_decoder.submit(
                                reference.descriptor,
                                reference.task_id,
                                budget_bytes=estimated_lease,
                            )
                        else:
                            manifest = accounting.load_manifest(reference.dataset_id)
                            replay_job = replay_decoder.submit(
                                reference.descriptor,
                                reference.task_id,
                                encoding_spec=runner.replay_encoding_spec(manifest),
                                budget_bytes=estimated_lease,
                            )
                        replays.append((replay_job, reference, estimated_lease))
                        replay_job.add_done_callback(notify_done)
                        workspace_estimates.pop(reference.task_id, None)
                    else:
                        flush()
                        if not (transfers or commits or replays or retained or ingestion_batch):
                            serial_replay_tasks.add(reference.task_id)
                            workspace_estimates.pop(reference.task_id, None)
            # Control can need credit before it can enqueue the next descriptor.
            if retained and inbox.control_waiting:
                flush()
            for completion, poll in tuple(publications):
                if poll():
                    published_datasets += 1
                    completion.future.set_result(None)
                    publications.remove((completion, poll))
            # Sweep past refused requests; a later Dataset can release the
            # notice preventing an earlier request from fitting. Restart only
            # when actual credit changes, not when diagnostic wait timers tick.
            revision = inbox.capacity_revision
            if revision != deferred_revision:
                deferred_cursor = None
            deferred = accounting.next_deferred_replay(after_task_id=deferred_cursor)
            deferred_revision = revision
            if deferred is not None:
                task_id, dataset_id = deferred
                raw = ray.get(runner.actor.lookup_task_commits.remote([task_id]))
                if len(raw) != 1 or raw[0] is None:
                    raise DataInvariantError("deferred replay lost its committed Task")
                settled = runner.settled_datasets is not None and runner.settled_datasets(
                    dataset_id
                )
                descriptor = (
                    None if settled else ResultShardDescriptor.from_dict(raw[0]["descriptor"])
                )
                proofs = [raw[0]["local_inputs"] if runner.persisted_inputs is not None else None]
                reference = ResultReference(task_id, dataset_id, descriptor, local_inputs=proofs[0])
                if try_restore(reference):
                    accounting.replay_admitted(task_id)
                deferred_cursor = task_id
                del raw, reference, descriptor
            for dataset_id, completion in tuple(completions.items()):
                if inbox.has_pending(dataset_id) or accounting.has_unaccounted_tasks(dataset_id):
                    continue
                flush()
                manifest = accounting.load_manifest(dataset_id)
                accounting.verify_dataset_complete(
                    dataset_id, expected_episodes=int(manifest.expected_episode_count or 0)
                )
                poll = (
                    None
                    if runner.on_dataset_complete is None
                    else runner.on_dataset_complete(dataset_id, inbox.fail)
                )
                if poll is None:
                    completion.future.set_result(None)
                else:
                    publications.append((completion, poll))
                del completions[dataset_id]
            # A complete sweep can leave every request outside the inbox.
            # Keep only its first position in the no-progress signature.
            blocked_deferred = accounting.next_deferred_replay() if deferred is None else None
            if (
                (
                    ready
                    or (
                        blocked_deferred is not None
                        and source_datasets_completed == len(runner.source.collection.datasets)
                    )
                )
                and deferred is None
                and not (
                    transfers or commits or replays or retained or publications or ingestion_batch
                )
                and inbox.empty
                and (
                    not inbox.has_unreceived_sources()
                    or inbox.snapshot()["descriptor_capacity_waiting"]
                )
            ):
                state = (
                    inbox.capacity_revision,
                    inbox.snapshot()["total_reserved_bytes"],
                    tuple(r.task_id for r in ready),
                    tuple(workspace_estimates.items()),
                    frozenset(serial_replay_tasks),
                    blocked_deferred,
                )
                if state == blocked_state:
                    raise DataInvariantError(
                        f"result consumption window cannot fit shared Driver budget "
                        f"run_id={runner.run_id} budget={inbox.snapshot()} "
                        f"task_ids={[r.task_id for r in ready]} "
                        f"deferred_task={blocked_deferred}"
                    )
                blocked_state = state
            else:
                blocked_state = None
            # Descriptors remain charged while waiting in ready or active jobs.
            entry = inbox.take(
                allow_results=True,
                completed_work=completed_work,
            )
            if isinstance(entry, ResultReference):
                ready.append(entry)
            elif isinstance(entry, DatasetCompletion):
                source_datasets_completed += 1
                completions[entry.dataset_id] = entry
            elif isinstance(entry, FailedTask):
                accounting.account_task("failed", entry.task_id)
                runner.observer.record_failed_task(entry)
                raise ExecutionError(
                    f"pipeline produced a failed Task: {entry.message}",
                    context=ExecutionContext(
                        stage_name=entry.stage_name, task_id=entry.task_id, run_id=runner.run_id
                    ),
                    category=entry.category,
                )
            elif isinstance(entry, SkippedTask):
                accounting.account_task("skipped", entry.task_id)
                runner.observer.record_skipped_task(entry)
                raise ContractError("Writer finalization cannot complete with a skipped Task")
            elif entry is not None:
                raise ContractError("Writer emitted an invalid terminal Task result")
            entry = None
            if control.done():
                execution = control.result()
                if (
                    inbox.empty
                    and not completions
                    and not publications
                    and not (transfers or ready or commits or replays or ingestion_batch)
                ):
                    flush()
                    break
        accounting.verify_complete()
        runner.processing_diagnostics = {
            **inbox.snapshot(),
            "transport": transport.snapshot(),
            "committed_tasks": committed_tasks,
            "committed_episodes": committed_episodes,
            "ingested_tasks": ingested_tasks,
            "published_dataset_count": published_datasets,
            "estimated_transferred_bytes": transfer_bytes,
            "transport_mode": "node_owned_memory_checkpoint_buffer",
            "transfer_seconds": transfer_seconds,
            "terminal_validation_seconds": validation_seconds,
            "checkpoint_commit_seconds": commit_seconds,
            "checkpoint_transactions": checkpoint_transactions,
            "largest_checkpoint_commit_batch": largest_commit_batch,
            "ingest_seconds": ingest_seconds,
            "ingestion_flush_seconds": ingestion_flush_seconds,
            "replay_workspace_seconds": replay_workspace_seconds,
            "sqlite_workspace_seconds": sqlite_workspace_seconds,
            "replay_seconds": replay_seconds,
            "replay_decode_workers": replay_worker_limit,
            "replay_decoded_tasks": replay_decoded_tasks,
            "sqlite_reused_tasks": sqlite_reused_tasks,
            "sqlite_check_seconds": sqlite_check_seconds,
            "replay_admission_deferrals": replay_admission_deferrals,
            "restored_episodes": accounting.snapshot().restored_episodes,
        }
        _LOGGER.info(
            "result stream completed run_id=%s diagnostics=%s",
            runner.run_id,
            runner.processing_diagnostics,
        )
        return execution, accounting, committed_tasks
    except BaseException as error:
        _LOGGER.exception(
            "Result stream failed; cancelling attempt before cleanup run_id=%s",
            runner.run_id,
            extra={"event": "result_stream.failed"},
        )
        cancelled.set()
        inbox.fail(error)
        for completion in list(completions.values()) + [c for c, _ in publications]:
            if not completion.future.done():
                completion.future.set_exception(error)
        accounting.close()
        raise
    finally:
        # Closing Actors wakes blocked producers. Keep them alive while admitted
        # gets and commits drain, then join the producer control thread.
        try:
            try:
                replay_decoder.close()
            finally:
                try:
                    transfer_pool.shutdown(wait=True, cancel_futures=True)
                finally:
                    commit_pool.shutdown(wait=True, cancel_futures=True)
        finally:
            transport.close()
            pool.shutdown(wait=True, cancel_futures=True)
            retained.clear()
            ready.clear()
            ingestion_batch.clear()
            transfers.clear()
            commits.clear()
            replays.clear()
            inbox.close()
            if cancelled.is_set():
                runner.processing_diagnostics = {
                    **inbox.snapshot(),
                    "transport": transport.snapshot(),
                    "cancelled": True,
                    "committed_tasks": committed_tasks,
                    "ingested_tasks": ingested_tasks,
                }
