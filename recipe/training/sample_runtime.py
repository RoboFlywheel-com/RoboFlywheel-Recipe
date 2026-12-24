"""Episode scheduling and recovery using the existing Ray and LMDB boundaries."""

from __future__ import annotations

import tempfile
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionCommit, CompletionIdentity
from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.core.errors import FailurePolicy
from recipe.common.core.stage import Stage, StageRole
from recipe.common.storage import ArtifactRef, StorageRole
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.deployment.worker import WorkerOperatorResources
from recipe.training.sample_config import RFW_FORMAT, TrainingSampleSpec
from recipe.training.sample_encoding import encode_episode

if TYPE_CHECKING:
    from recipe.executor.cluster.client import ClusterContext
    from recipe.executor.ray_data.result_receiver import ResultReceiver


@dataclass(frozen=True)
class SampleTask:
    job: Mapping[str, Any]

    @property
    def task_id(self) -> str:
        return str(self.job["row"]["episode_uid"])

    @property
    def episode_uids(self) -> tuple[str, ...]:
        return (self.task_id,)


@dataclass(frozen=True)
class SampleCompletion:
    episode_uids: tuple[str, ...]
    result: dict[str, Any]
    verification_digest: str | None = None


class SampleEncodingStage(Stage[SampleTask, SampleCompletion]):
    def __init__(
        self,
        resources: WorkerOperatorResources,
        spec: TrainingSampleSpec,
        prefix: str,
        store_name: str,
        shard_bytes: int,
        verification_nonce: str | None = None,
    ) -> None:
        super().__init__(name="training_samples.encode", role=StageRole.SOURCE)
        self.worker_resources, self.spec = resources, spec
        self.prefix, self.store_name, self.shard_bytes = prefix, store_name, shard_bytes
        self.verification_nonce = verification_nonce

    def setup(self) -> None:
        self.worker_resources.source_stores()

    def process(self, task: SampleTask) -> SampleCompletion:
        with tempfile.TemporaryDirectory(prefix="sample-encode-") as directory:
            artifacts = TrainingArtifacts(
                self.worker_resources.source_stores(), self.store_name, Path(directory)
            )
            if self.spec.format == RFW_FORMAT:
                from recipe.training.rfw_encoding import encode_rfw_episode

                result = encode_rfw_episode(task.job, self.spec, artifacts, self.prefix)
            else:
                result = encode_episode(
                    task.job, self.spec, artifacts, prefix=self.prefix, shard_bytes=self.shard_bytes
                )
            for ref in result["files"]:
                artifacts.verify(ref)
            result["verified_files_digest"] = digest(result["files"])
        proof = (
            None
            if self.verification_nonce is None
            else digest({"nonce": self.verification_nonce, "result": result})
        )
        return SampleCompletion(task.episode_uids, result, proof)


class SampleTerminalStage(Stage[SampleCompletion, SampleCompletion]):
    def __init__(self) -> None:
        super().__init__(name="training_samples.terminal", role=StageRole.SINK)

    def process(self, task: SampleCompletion) -> SampleCompletion:
        return task


def validate_encoding_implementation(result: Mapping[str, Any], expected: str) -> None:
    if result.get("implementation_digest") != expected:
        raise ValueError("sample Worker implementation differs from Driver; deploy identical code")


def recovered_episode(
    checkpoint: LmdbCompletionStore,
    job: Mapping[str, Any],
    identity: CompletionIdentity,
    artifacts: TrainingArtifacts,
) -> dict[str, Any] | None:
    found = checkpoint.lookup_many((job["row"]["episode_uid"],), expected_identity=identity)[0]
    if found is None:
        return None
    result = found.restore_payload
    if result is None or bytes.fromhex(digest(result)) != found.record.governance_row_digest:
        raise ValueError("sample completion payload is missing or damaged")
    for ref in result["files"]:
        artifacts.store.parse_location(
            ArtifactRef.from_dict(ref).location.uri, role=StorageRole.ARTIFACT
        )
        artifacts.verify(ref)
    return dict(result)


def recovered_episodes(
    jobs: Iterable[Mapping[str, Any]],
    checkpoint: LmdbCompletionStore,
    identity: CompletionIdentity,
    artifacts: TrainingArtifacts,
    *,
    prefetch: bool = False,
) -> Generator[tuple[Mapping[str, Any], dict[str, Any] | None], None, None]:
    """Bound readback by transfer resources; yield in canonical order for moment folding."""
    budget = artifacts.stores.transfer_budget
    if budget is None:
        for job in jobs:
            yield job, recovered_episode(checkpoint, job, identity, artifacts)
        return

    def recover(job: Mapping[str, Any]) -> dict[str, Any] | None:
        return recovered_episode(checkpoint, job, identity, artifacts)

    yield from budget.map_ordered(
        recover, jobs, max_pending=32 if prefetch else 16, prefetch=prefetch
    )


@contextmanager
def sample_execution_context(
    resources: WorkerOperatorResources,
    environment: Mapping[str, str],
) -> Iterator[ClusterContext]:
    from recipe.executor.cluster.client import ClusterClient, ClusterState, RetainedClusterContext

    client = ClusterClient(
        environment=environment,
        object_spilling_directory=resources.deployment.thaw().memory.ray_spill_directory,
    )
    try:
        yield RetainedClusterContext(client)
    finally:
        if client.state is not ClusterState.NEW:
            client.close()


def execute_sample_tasks(
    tasks: Iterable[SampleTask],
    *,
    resources: WorkerOperatorResources,
    spec: TrainingSampleSpec,
    prefix: str,
    store_name: str,
    shard_bytes: int,
    environment: Mapping[str, str],
    checkpoint: LmdbCompletionStore,
    identity: CompletionIdentity,
    artifacts: TrainingArtifacts,
    assert_owned: Callable[[], None],
    execution_context: ClusterContext | None = None,
) -> None:
    """The caller only invokes this function when at least one Episode is missing."""
    from recipe.common.core.pipeline import Pipeline
    from recipe.training.sample_library import implementation_identity

    expected_implementation = digest(implementation_identity(spec.format))
    verification_nonce = uuid.uuid4().hex
    pipeline = Pipeline.from_stages(
        (
            SampleEncodingStage(
                resources, spec, prefix, store_name, shard_bytes, verification_nonce
            ),
            SampleTerminalStage(),
        ),
        name="sample-library",
    )

    scope = artifacts.verification

    def prepare_commit(item: SampleCompletion) -> CompletionCommit:
        if len(item.episode_uids) != 1 or item.result.get("episode_uid") != item.episode_uids[0]:
            raise ValueError("sample Worker result Episode provenance differs")
        validate_encoding_implementation(item.result, expected_implementation)
        if item.verification_digest != digest({"nonce": verification_nonce, "result": item.result}):
            raise ValueError("sample Worker content verification is not from this invocation")
        if item.result.get("verified_files_digest") != digest(item.result["files"]):
            raise ValueError("sample Worker content verification is missing")
        for raw in item.result["files"]:
            ref = ArtifactRef.from_dict(raw)
            expected_prefix = (
                artifacts.store.resolve(prefix + "/data", role=StorageRole.ARTIFACT).uri + "_"
            )
            if not ref.location.uri.startswith(expected_prefix):
                raise ValueError("sample Worker file is outside its Library")
            if scope is not None:
                checked = scope._accept_worker_verified(artifacts.store, ref)
                if checked is not None and not checked.valid:
                    raise ValueError(
                        f"sample Worker file changed after verification: {checked.message}"
                    )
        return CompletionCommit(
            episode_uid=item.episode_uids[0],
            dataset_id=item.result["dataset_id"],
            artifacts=(),
            governance_row_digest=bytes.fromhex(digest(item.result)),
            restore_payload=item.result,
        )

    def commit_batch(items: list[SampleCompletion]) -> None:
        try:
            budget = artifacts.stores.transfer_budget
            if budget is None:
                commits = [prepare_commit(item) for item in items]
            else:
                # Check every file within the existing request budget; preserve batch
                # order and drain all checks before committing or invalidating evidence.
                commits = [
                    checked
                    for _, checked in budget.map_ordered(prepare_commit, items, max_pending=16)
                ]
            # LMDB may split on encoded bytes; check the full claim before every transaction.
            checkpoint.put_commits(commits, identity=identity, before_commit=assert_owned)
        except BaseException:
            if scope is not None:
                scope._invalidate_worker_evidence()
            raise

    def commit(item: object) -> None:
        if not isinstance(item, SampleCompletion):
            raise ValueError(f"sample Episode failed: {item}")
        commit_batch([item])

    with _SampleCommitReceiver(commit_batch) as receiver:
        execute_sample_pipeline(
            pipeline,
            tasks,
            resources=resources,
            environment=environment,
            commit=commit,
            run_id=checkpoint.run_id,
            execution_context=execution_context,
            result_receiver=receiver,
        )


def execute_sample_pipeline(
    pipeline: Any,
    tasks: Iterable[Any],
    *,
    resources: WorkerOperatorResources,
    environment: Mapping[str, str],
    commit: Callable[[object], None],
    run_id: str,
    execution_context: ClusterContext | None = None,
    result_receiver: ResultReceiver | None = None,
) -> None:
    """Share the existing bounded Ray executor for encoding and metadata selection."""
    from recipe.executor.cluster.client import ClusterClient
    from recipe.executor.ray_data.executor import RayDataExecutor

    deployment = resources.deployment.thaw()
    memory = deployment.memory
    with execution_context or ClusterClient(
        environment=environment,
        object_spilling_directory=memory.ray_spill_directory,
    ):
        executor = RayDataExecutor(
            memory_profile=memory,
            ray_data_profile=replace(
                deployment.ray_data,
                stage_overrides={},
                validated_module_addresses=frozenset(),
                stage_address_bindings={},
                stage_selector_bindings={},
            ),
        )
        result = executor.execute_task_stream(
            pipeline,
            tasks=tasks,
            failure_policy=FailurePolicy(max_attempts=2),
            terminal_event_consumer=commit,
            run_id=run_id,
            task_identity=lambda task: cast(Any, task).task_id,
            task_uids=lambda task: cast(Any, task).episode_uids,
            result_receiver=result_receiver,
        )
        if result.failures or result.skipped:
            raise ValueError("Samples execution has incomplete Episodes")


class _SampleCommitReceiver:
    """One writer, one bounded pending batch; received Episodes are not yet durable."""

    def __init__(self, commit: Callable[[list[SampleCompletion]], None]) -> None:
        self._commit = commit
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sample-commit")
        self._pending: list[SampleCompletion] = []
        self._pending_bytes = 0
        self._started = 0.0
        self._ready = False
        self._inflight: Future[None] | None = None
        self._completion: Future[None] | None = None

    def __enter__(self) -> _SampleCommitReceiver:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            self._pool.shutdown(wait=True)
            if exc_type is None:
                if self._inflight is not None:
                    self._inflight.result()
                if self._completion is None or not self._completion.done():
                    raise ValueError("sample result stream did not complete durably")
                self._completion.result()
        finally:
            # Only the executor's durable barrier authorizes success, never queue cleanup.
            self._pending.clear()

    def prepare(self, item: object) -> None:
        # Called on the Ray consumer thread; queue state belongs to the Driver loop.
        if not isinstance(item, SampleCompletion):
            raise ValueError(f"sample Episode failed: {item}")

    def try_receive(self, item: object) -> bool:
        self.prepare(item)
        assert isinstance(item, SampleCompletion)
        if self._completion is not None:
            raise ValueError("sample result arrived after stream completion")
        self.poll()
        if len(self._pending) >= 16:
            return False
        size = len(canonical_bytes(item.result))
        if self._pending and self._pending_bytes + size > 16 * 1024 * 1024:
            self._ready = True
            self.poll()
            return False
        # An oversized single result keeps the existing LMDB per-Episode capacity gate.
        if not self._pending:
            self._started = time.monotonic()
        self._pending.append(item)
        self._pending_bytes += size
        self.poll()
        return True

    def can_acknowledge(self) -> bool:
        return True

    def complete_dataset(self, dataset_id: str) -> Future[None]:
        if dataset_id != "stream" or self._completion is not None:
            raise ValueError("unexpected sample stream completion")
        self._completion = Future()
        self.poll()
        return self._completion

    def poll(self) -> None:
        if self._inflight is not None and self._inflight.done():
            self._inflight.result()
            self._inflight = None
        if self._inflight is not None:
            return
        if self._pending and (
            self._completion is not None
            or self._ready
            or len(self._pending) >= 16
            or self._pending_bytes >= 16 * 1024 * 1024
            or time.monotonic() - self._started >= 1.0
        ):
            batch, self._pending = self._pending, []
            self._pending_bytes = 0
            self._ready = False
            self._inflight = self._pool.submit(self._commit, batch)
        if (
            self._inflight is None
            and not self._pending
            and self._completion is not None
            and not self._completion.done()
        ):
            self._completion.set_result(None)

    def can_admit(self) -> bool:
        self.poll()
        return (
            not self._ready and len(self._pending) < 16 and self._pending_bytes < 16 * 1024 * 1024
        )

    def wait_for_progress(self, timeout: float = 0.01) -> None:
        if self._inflight is not None:
            wait((self._inflight,), timeout=timeout)
        self.poll()

    def task_admitted(self, episode_count: int, dataset_id: str = "") -> None:
        pass
