"""Run-owned dynamic Stage2 execution with caller-owned Dataset state."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, cast

from recipe.common.core.errors import (
    ContractError,
    DataInvariantError,
    ExecutionContext,
    ExecutionError,
)
from recipe.common.core.tasks import FailedTask, SkippedTask
from recipe.executor.memory_pressure import MemoryPressureGate
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
from recipe.executor.ray_data.dynamic_stream import (
    GENERATION_SEALED,
    WAIT,
    BackendTaskContext,
    BackendTaskEnvelope,
    DeferredTaskPayload,
    DynamicDatasetSealed,
    SourceAdmissionWindow,
)
from recipe.executor.ray_data.object_transport import ResultTransport
from recipe.executor.ray_data.run_resources import RunResourceScope
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.pipeline import Pipeline
from recipe.govern.pipeline.multipass.cooperative import run_steps as drive_steps
from recipe.govern.pipeline.multipass.state_transport import TaskStateReference, TaskStateTransport
from recipe.govern.pipeline.result_handoff import ResultHandoff, ResultReference
from recipe.govern.pipeline.result_processing import (
    RESULT_COMMIT_WORKERS,
    RESULT_TRANSFER_WORKERS,
    DatasetCompletion,
    ResultMemoryEstimator,
)
from recipe.govern.pipeline.result_transport import (
    StagedTaskResult,
    WorkerResultStager,
    terminal_task_coverage,
)
from recipe.govern.stages.writers.governance import GovernanceTaskResult
from recipe.govern.stages.writers.prepared_view import GovernanceWriterView

_InputT = TypeVar("_InputT")


@dataclass
class _Call:
    operation: str
    value: object | None = None
    response: Future[Any] = field(default_factory=Future)


@dataclass
class _Dataset:
    binding: DatasetCheckpointBinding
    view: GovernanceWriterView
    tasks: Iterator[object]
    consume: Callable[[object], tuple[str, ...] | Generator[Future[Any], None, tuple[str, ...]]]
    flush: Callable[[], tuple[str, ...] | Generator[Future[Any], None, tuple[str, ...]]]
    task_identity: Callable[[object], str]
    task_uids: Callable[[object], tuple[str, ...]]
    done: Future[ExecutionResult] = field(default_factory=Future)
    calls: deque[_Call] = field(default_factory=deque)
    source_sealed: bool = False
    seal_sent: bool = False
    next_call: _Call | None = None
    source_wait: Future[Any] | None = None
    replay_waiting: bool = False
    action: _Call | None = None
    generation: str | None = None
    completion: Future[None] | None = None
    failed: bool = False
    max_workspace: int = 0
    max_workspace_per_row: int = 1
    retry_error: BaseException | None = None
    blocked: bool = False


@dataclass
class _Lease:
    context: BackendTaskContext
    task_id: str
    rows: int
    reference: ResultReference | None = None
    workspace: int = 0
    transfer: Future[object] | None = None
    buffered: bool = False


@dataclass
class _Generation:
    identity: str
    executor: RayDataExecutor
    scope: RunResourceScope | None = None
    thread: threading.Thread | None = None
    done: bool = False
    error: BaseException | None = None
    error_handled: bool = False
    seal_reason: str | None = None
    admission: SourceAdmissionWindow | None = None
    waker: Callable[[], None] | None = None
    datasets: set[str] = field(default_factory=set)
    requests: dict[str, _Dataset] = field(default_factory=dict)
    sealed_datasets: set[str] = field(default_factory=set)
    batches: tuple[tuple[str, int], ...] = ()
    preflight_done: bool = False


class _Source:
    def __init__(self, service: Stage2ExecutionService, generation: _Generation) -> None:
        self.service, self.generation = service, generation

    def poll(self) -> Any:
        return self.service._poll_input(self.generation)

    def poll_control(self) -> Any:
        return self.service._poll_control(self.generation)

    def input_exhausted(self) -> bool:
        return self.service.input_exhausted(self.generation)

    def request_seal(self, reason: str = "helper") -> None:
        self.service.request_seal(reason, generation=self.generation)

    def defer_unsubmitted(self, payload: DeferredTaskPayload) -> None:
        self.service._defer_unsubmitted(payload)

    def set_waker(self, callback: Callable[[], None] | None) -> None:
        with self.service._condition:
            self.generation.waker = callback


class _Receiver:
    def __init__(
        self, service: Stage2ExecutionService, generation: _Generation | None = None
    ) -> None:
        self.service, self.generation = service, generation
        self._observed_revision = service._revision

    def configure_admission_window(self, window: SourceAdmissionWindow) -> None:
        with self.service._condition:
            if self.generation is None:
                return
            previous = self.generation.admission
            self.generation.admission = window
            fields = (
                "active_tasks",
                "pending_tasks",
                "resident_actors",
            )
            if previous is None or any(
                getattr(previous, name) != getattr(window, name) for name in fields
            ):
                self.service._wake()

    def prepare(self, item: object) -> None:
        envelope = self.service._require_envelope(item)
        inner = envelope.item
        if isinstance(inner, FailedTask):
            raise ExecutionError(
                f"Stage2 produced a failed Task: {inner.message}",
                context=ExecutionContext(
                    stage_name=inner.stage_name, task_id=inner.task_id, run_id=self.service.run_id
                ),
                category=inner.category,
            )
        if isinstance(inner, SkippedTask):
            raise ContractError("Stage2 Writer cannot finalize a skipped Task")
        self.service.inbox.prepare(inner)

    def try_receive(self, item: object) -> bool:
        envelope = self.service._require_envelope(item)
        with self.service._condition:
            self.service.validate_context(envelope.context)
            task_id = getattr(envelope.item, "task_id", "")
            lease = self.service._leases.get(task_id)
            if lease is None or lease.context != envelope.context:
                raise ContractError("Stage2 result differs from its admitted Task lease")
            pressured = self.service.inbox.control_waiting
            if not self.service.inbox.try_receive(envelope.item):
                if self.service.inbox.control_waiting != pressured:
                    self.service._wake()
                return False
            self.service._received.add(task_id)
            self.service._wake()
            return True

    def poll(self) -> None:
        with self.service._condition:
            if self.service._error is not None:
                raise self.service._error

    def can_admit(self) -> bool:
        with self.service._condition:
            deferred = self.service._next_deferred(self.generation)
            if deferred is not None and deferred.task_id in self.service._credited_sources:
                return True
            pressured = self.service.inbox.control_waiting
            accepted = self.service.inbox.can_admit()
            if self.service.inbox.control_waiting != pressured:
                self.service._wake()
            return accepted

    def can_acknowledge(self) -> bool:
        return self.service.inbox.can_acknowledge()

    def wait_for_progress(self, timeout: float | None = None) -> None:
        with self.service._condition:
            if self._observed_revision == self.service._revision:
                self.service._condition.wait(timeout)
            self._observed_revision = self.service._revision
            self.poll()

    def task_admitted(self, episode_count: int, dataset_id: str = "") -> None:
        self.service.inbox.task_admitted(episode_count, dataset_id)

    def task_payload_admitted(
        self, task_id: str, rows: int, dataset_id: str, payload_bytes: int
    ) -> bool:
        with self.service._condition:
            credited = self.service._credited_sources.get(task_id)
            if credited is not None:
                if credited != (rows, dataset_id):
                    raise ContractError("deferred Stage2 source credit changed Task ownership")
                return True
            pressured = self.service.inbox.control_waiting
            capacity = self.service.inbox.capacity_revision
            accepted = self.service.inbox.task_payload_admitted(
                task_id,
                rows,
                dataset_id,
                payload_bytes,
            )
            if accepted:
                self.service._credited_sources[task_id] = rows, dataset_id
                self.service._wake()
            elif (
                self.service.inbox.control_waiting != pressured
                or self.service.inbox.capacity_revision != capacity
            ):
                self.service._wake()
            return accepted

    def dataset_admitted(self, dataset_id: str) -> bool:
        return self.service.inbox.dataset_admitted(dataset_id)

    def configure_source_batches(self, batches: tuple[tuple[str, int], ...]) -> None:
        self.service._configure_batches(self.generation, batches)

    def complete_dataset(self, dataset_id: str) -> Future[None]:
        with self.service._condition:
            future = self.service.inbox.complete_dataset(dataset_id)
            request = (
                self.service._datasets.get(dataset_id)
                if self.generation is None
                else self.generation.requests.get(dataset_id)
            )
            if request is None or request.done.done():
                future.set_result(None)
            else:
                request.completion = future
            self.service._wake()
            return future


class Stage2ExecutionService:
    """Only the Dataset caller touches its iterator, SQLite and finalization state.

    The execution owner exchanges control Futures with callers. Wide results are
    covered by one Run budget until complete Task commits are acknowledged.
    """

    def __init__(
        self,
        *,
        executor: RayDataExecutor,
        cluster_context: Any,
        run_id: str,
        budget_bytes: int,
        dataset_ids: tuple[str, ...],
        max_episode_rows: int,
        executor_factory: Callable[[RunResourceScope | None], RayDataExecutor] | None = None,
        resource_scope: RunResourceScope | None = None,
        diagnostic_path: Path | None = None,
        source_scratch_root: Path | None = None,
    ) -> None:
        self.executor, self.cluster_context, self.run_id = executor, cluster_context, run_id
        self._condition = threading.Condition(threading.RLock())
        self._backend_waker: Callable[[], None] | None = None
        self._datasets: dict[str, _Dataset] = {}
        self._leases: dict[str, _Lease] = {}
        self._context_leases: dict[str, str] = {}
        self._received: set[str] = set()
        self._credited_sources: dict[str, tuple[int, str]] = {}
        self._deferred_inputs: deque[DeferredTaskPayload] = deque()
        self._binding_digests: dict[str, str] = {}
        self._durable_task_counts: dict[str, int] = {}
        self._deferred_reference: ResultReference | None = None
        self._fenced: set[str] = set()
        self._generation = ""
        self._generations: dict[str, _Generation] = {}
        self._accepting: str | None = None
        self._candidate: _Generation | None = None
        self._executor_factory = executor_factory or (lambda scope: executor)
        self.resource_scope = resource_scope
        self.diagnostic_path = diagnostic_path
        self.source_scratch_root = source_scratch_root
        self._batch_lock = threading.Lock()
        self._known_batches: tuple[tuple[str, int], ...] | None = None
        self._last_pressure: tuple[int, bool, bool] | None = None
        self._diagnostic_signature: tuple[object, ...] | None = None
        self._waiting_reason: str | None = None
        self._generation_index = self._lease_index = 0
        self._cursor: str | None = None
        self._pending_source: tuple[_Dataset, _Call, str] | None = None
        self._registration_sealed = False
        self._producers = 0
        self._closed = False
        self._error: BaseException | None = None
        self._seal_requested = False
        self._revision = 0
        self._owner_wake = threading.Event()
        self._progress: Future[None] = Future()
        self._caller_progress: Future[None] | None = None
        self._resource_watch: Future[Any] | None = None
        self._resource_watch_scope: str | None = None
        self._pipeline: Pipeline | None = None
        self._failure_policy: Any = None
        self._thread: threading.Thread | None = None
        self._cancelled = threading.Event()
        self._transfers = ThreadPoolExecutor(
            max_workers=RESULT_TRANSFER_WORKERS, thread_name_prefix="stage2-transfer"
        )
        self._commits = ThreadPoolExecutor(
            max_workers=RESULT_COMMIT_WORKERS, thread_name_prefix="stage2-commit"
        )
        self._publication_pool: ThreadPoolExecutor | None = None
        self._budget_waiters = 0
        self._finalization_workspace: dict[str, tuple[int, int]] = {}
        self._transport: ResultTransport | None = None
        self._encoder: WorkerResultStager | None = None
        self._max_episode_rows = max_episode_rows
        self._estimator = ResultMemoryEstimator()
        self._state_transport = TaskStateTransport()
        self._state_preparation_pool: ThreadPoolExecutor | None = None
        self._publisher = threading.local()
        self._codec_waiters: set[str] = set()
        self._memory_pressure = MemoryPressureGate()
        self._memory_pressure.validate_budget(budget_bytes)
        self._pressure_lock = threading.Lock()
        self._pressure_watch: threading.Thread | None = None
        self.inbox = ResultHandoff(
            budget_bytes=budget_bytes,
            run_id=run_id,
            estimate_workspace=self._estimate_input_workspace,
            pressured=self._memory_pressured,
        )
        self.inbox.configure_source_datasets(dataset_ids)
        self.metrics: dict[str, int | float] = {
            "generations": 0,
            "admitted_tasks": 0,
            "durable_tasks": 0,
        }

    def _memory_pressured(self) -> bool:
        with self._pressure_lock:
            if self._cancelled.is_set():
                return True
            pressured = self._memory_pressure.pressured()
            if pressured and self._pressure_watch is None:
                self._pressure_watch = threading.Thread(
                    target=self._wait_memory_pressure,
                    name="stage2-memory-pressure",
                    daemon=True,
                )
                self._pressure_watch.start()
            return pressured

    def bind_state_preparation_executor(self, executor: ThreadPoolExecutor) -> None:
        if self._state_preparation_pool is not None:
            raise ContractError("Stage2 state preparation already has a Run executor")
        self._state_preparation_pool = executor

    def submit_input_preparation(
        self, operation: Callable[..., _InputT], *args: Any
    ) -> Future[_InputT]:
        if self._state_preparation_pool is None:
            raise ContractError("Stage2 state preparation requires the Run preparation executor")

        return self._state_preparation_pool.submit(copy_context().run, operation, *args)

    def publish_task_state(self, store: Any, **identity: Any) -> Future[TaskStateReference]:
        def publish() -> TaskStateReference:
            self._publisher.active = True
            try:
                reference = self._state_transport.publish(store, **identity)
            finally:
                self._publisher.active = False
            with self._condition:
                if self._closed:
                    # The caller's preparation pool can finish after Run teardown.
                    self._state_transport.release(reference.task_id)
                    raise self._error or ContractError(
                        "Stage2 service closed during state preparation"
                    )
            return reference

        return self.submit_input_preparation(publish)

    def _wait_memory_pressure(self) -> None:
        while not self._cancelled.wait(self._memory_pressure.sample_interval_seconds):
            with self._pressure_lock:
                if self._memory_pressure.pressured():
                    continue
                self._pressure_watch = None
            with self._condition:
                if not self._cancelled.is_set():
                    self._wake()
            return

    @contextmanager
    def state_workspace(
        self, minimum: int, preferred: int, dataset_id: str | None = None
    ) -> Iterator[int]:
        publisher = dataset_id if getattr(self._publisher, "active", False) else None
        credits: dict[str, int] = {}
        with self._condition:
            if publisher is not None:
                self._codec_waiters.add(publisher)
            self._budget_waiters += 1
            self._wake()
            try:
                while True:
                    self.inbox.poll()
                    # A publisher whose credit backs a peer cannot leave this
                    # admission point until that finite codec returns the credit.
                    if publisher is not None and self.inbox.preparation_lent(publisher):
                        self._condition.wait()
                        continue
                    amount = self.inbox.try_acquire_up_to(minimum, preferred, dataset_id=dataset_id)
                    if amount is not None:
                        break
                    if self._suspend_idle_notices(dataset_id):
                        self._wake()
                        continue
                    if publisher is not None:
                        amount, credits = self.inbox.try_preparation_codec(
                            minimum, preferred, publisher, self._preparation_waiters()
                        )
                        if amount is not None:
                            break
                    snapshot = self.inbox.snapshot()
                    if snapshot["reserved_bytes"] == 0 and snapshot["source_control_bytes"]:
                        generation = self._generations.get(self._accepting or "")
                        if generation is not None and generation.seal_reason is None:
                            self.request_seal("state_codec_capacity", generation=generation)
                    self._condition.wait()
            finally:
                if publisher is not None:
                    self._codec_waiters.discard(publisher)
                self._budget_waiters -= 1
                self._wake()
        try:
            yield amount
        finally:
            self._release_source_workspace(amount, credits)

    def _release_source_workspace(self, amount: int, credits: dict[str, int]) -> None:
        with self._condition:
            self.inbox.release_codec(amount, credits)
            self._wake()

    def _preparation_waiters(self) -> set[str]:
        return self._codec_waiters | {
            dataset_id for dataset_id, request in self._datasets.items() if request.replay_waiting
        }

    def _idle_notice_owners(self, owner: str | None) -> Iterator[str]:
        for dataset_id, request in self._datasets.items():
            if (
                dataset_id != owner
                and not request.source_sealed
                and request.completion is None
                and request.next_call is None
                and request.action is None
                and not any(
                    lease.context.dataset_id == dataset_id for lease in self._leases.values()
                )
                and not any(
                    identity == dataset_id for _, identity in self._credited_sources.values()
                )
                and not any(
                    payload.context.dataset_id == dataset_id for payload in self._deferred_inputs
                )
                and not self.inbox.has_pending(dataset_id)
            ):
                yield dataset_id

    def _suspend_idle_notices(self, owner: str | None) -> bool:
        released = False
        for dataset_id in self._idle_notice_owners(owner):
            released |= self.inbox.suspend_dataset_admission(dataset_id)
        return released

    def _estimate_input_workspace(self, rows: int, payload_bytes: int) -> int:
        schemas: dict[str, GovernanceSchemaDescriptor] = {}
        for request in self._datasets.values():
            schema = request.view.schema
            if not isinstance(schema, GovernanceSchemaDescriptor):
                raise DataInvariantError(
                    "Stage2 input admission requires a frozen Governance schema"
                )
            schemas[schema.digest] = schema
        if not schemas:
            raise DataInvariantError(
                "Stage2 input admission requires a registered Governance schema"
            )
        return max(
            self._estimator.estimate_input_workspace(schema, rows, payload_bytes)
            for schema in schemas.values()
        )

    def _wake(self, *, source_dispatch: bool = False) -> None:
        self._owner_wake.set()
        self._revision += 1
        # Dispatching a cursor does not make a workspace-blocked cursor runnable.
        if not source_dispatch:
            previous, self._progress = self._progress, Future()
            previous.set_result(None)
        if self._caller_progress is not None:
            previous, self._caller_progress = self._caller_progress, None
            previous.set_result(None)
        self._condition.notify_all()
        self.inbox.notify_progress()
        if self._backend_waker is not None:
            self._backend_waker()
        for generation in self._generations.values():
            if generation.waker is not None:
                generation.waker()

    def register_producer(self) -> None:
        with self._condition:
            if self._registration_sealed:
                raise ContractError("Stage2 producer registration is sealed")
            self._producers += 1

    def producer_done(self) -> None:
        with self._condition:
            if self._producers <= 0:
                raise ContractError("Stage2 producer completion has no owner")
            self._producers -= 1
            self._wake()

    def seal_producers(self) -> None:
        with self._condition:
            self._registration_sealed = True
            self._wake()

    def request_seal(
        self, reason: str = "resource_yield", *, generation: _Generation | None = None
    ) -> None:
        """Stop one generation's admission without interrupting its running work."""
        with self._condition:
            selected = generation or self._generations.get(self._accepting or "")
            if selected is None:
                self._seal_requested = True
            elif selected.seal_reason is None:
                selected.seal_reason = reason
                self.metrics[f"seal_{reason}"] = self.metrics.get(f"seal_{reason}", 0) + 1
                if self._accepting == selected.identity:
                    self._accepting = None
                self._retire_generation_batches(selected)
            else:
                return
            self._wake()

    def bind_resource_scope(self, scope: RunResourceScope) -> None:
        with self._condition:
            if self._thread is not None:
                raise ContractError("Stage2 resource scope must be bound before execution")
            self.resource_scope = scope

    @property
    def _deferred_input(self) -> DeferredTaskPayload | None:
        return self._deferred_inputs[0] if self._deferred_inputs else None

    @_deferred_input.setter
    def _deferred_input(self, value: DeferredTaskPayload | None) -> None:
        self._deferred_inputs.clear()
        if value is not None:
            self._deferred_inputs.append(value)

    def _next_deferred(self, generation: _Generation | None = None) -> DeferredTaskPayload | None:
        for payload in self._deferred_inputs:
            request = self._datasets.get(payload.context.dataset_id)
            if request is not None and (request.blocked or request.done.done()):
                continue
            if generation is not None and payload.context.dataset_id in generation.sealed_datasets:
                continue
            return payload
        return None

    def input_exhausted(self, generation: _Generation | None = None) -> bool:
        with self._condition:
            return (
                self._pending_source is None
                and self._next_deferred(generation) is None
                and not any(
                    not request.done.done()
                    and not request.source_sealed
                    and not request.blocked
                    and (
                        generation is None
                        or (
                            request.binding.dataset_id not in generation.sealed_datasets
                            and generation.requests.get(request.binding.dataset_id, request)
                            is request
                        )
                    )
                    for request in self._datasets.values()
                )
            )

    def execute_task_stream(
        self,
        pipeline: Pipeline,
        *,
        tasks: Iterator[object],
        failure_policy: Any,
        run_id: str,
        terminal_event_consumer: Callable[
            [object], tuple[str, ...] | Generator[Future[Any], None, tuple[str, ...]]
        ],
        stream_completion_consumer: Callable[
            [], tuple[str, ...] | Generator[Future[Any], None, tuple[str, ...]]
        ],
        task_identity: Callable[[object], str],
        task_uids: Callable[[object], tuple[str, ...]],
        binding: DatasetCheckpointBinding,
        writer_view: GovernanceWriterView,
    ) -> ExecutionResult:
        return drive_steps(
            self.execute_task_stream_steps(
                pipeline,
                tasks=tasks,
                failure_policy=failure_policy,
                run_id=run_id,
                terminal_event_consumer=terminal_event_consumer,
                stream_completion_consumer=stream_completion_consumer,
                task_identity=task_identity,
                task_uids=task_uids,
                binding=binding,
                writer_view=writer_view,
            )
        )

    def execute_task_stream_steps(
        self,
        pipeline: Pipeline,
        *,
        tasks: Iterator[object],
        failure_policy: Any,
        run_id: str,
        terminal_event_consumer: Callable[
            [object], tuple[str, ...] | Generator[Future[Any], None, tuple[str, ...]]
        ],
        stream_completion_consumer: Callable[
            [], tuple[str, ...] | Generator[Future[Any], None, tuple[str, ...]]
        ],
        task_identity: Callable[[object], str],
        task_uids: Callable[[object], tuple[str, ...]],
        binding: DatasetCheckpointBinding,
        writer_view: GovernanceWriterView,
    ) -> Generator[Future[Any], None, ExecutionResult]:
        if run_id != self.run_id:
            raise ContractError("Stage2 request belongs to another Run")
        if not isinstance(writer_view.schema, GovernanceSchemaDescriptor):
            raise DataInvariantError("Stage2 input admission requires a frozen Governance schema")
        request = _Dataset(
            binding,
            writer_view,
            iter(tasks),
            terminal_event_consumer,
            stream_completion_consumer,
            task_identity,
            task_uids,
        )
        with self._condition:
            if self._closed or self._error is not None:
                raise ContractError("Stage2 service is closed") from self._error
            previous = self._datasets.get(binding.dataset_id)
            if previous is not None and not previous.done.done():
                raise ContractError("Stage2 Dataset already has an active execution request")
            previous_digest = self._binding_digests.get(binding.dataset_id)
            if previous_digest is not None and previous_digest != binding.digest:
                raise ContractError("Stage2 Dataset binding changed")
            self._binding_digests[binding.dataset_id] = binding.digest
            self._datasets[binding.dataset_id] = request
            if self._pipeline is None:
                stages = tuple(
                    writer_view.bind(stage) if stage.name == writer_view.stage_name else stage
                    for stage in pipeline.stages
                )
                self._pipeline = Pipeline.from_stages(stages, name=pipeline.name)
                self._failure_policy = failure_policy
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="stage2-service", daemon=True
                )
                self._thread.start()
            self._wake()
        try:
            while True:
                with self._condition:
                    if request.done.done():
                        return request.done.result()
                    call = request.calls.popleft() if request.calls else None
                    if self._caller_progress is None:
                        self._caller_progress = Future()
                    progress = self._caller_progress
                if call is None:
                    yield progress
                    continue
                try:
                    if call.operation == "next":
                        value = next(request.tasks, None)
                        if isinstance(value, Future):
                            # Park only the readiness signal. A subsequent admitted pull
                            # resumes this iterator on its owner and materializes its Task.
                            with self._condition:
                                request.source_wait = value
                                request.next_call = None
                                self._pending_source = None
                                call.response.set_result(None)
                                if value is not self._progress and not value.done():
                                    value.add_done_callback(self._notify_source_ready)
                                value = None
                                self._wake(source_dispatch=True)
                            continue
                    elif call.operation == "consume":
                        value = request.consume(call.value)
                        if isinstance(value, Generator):
                            value = yield from value
                    elif call.operation == "flush":
                        value = request.flush()
                        if isinstance(value, Generator):
                            value = yield from value
                    else:
                        raise ContractError("unknown Stage2 caller operation")
                    call.value = None
                    call.response.set_result(value)
                    value = None
                except GeneratorExit:
                    call.response.cancel()
                    raise
                except BaseException as error:
                    call.response.set_exception(error)
                with self._condition:
                    self._wake()
        finally:
            with self._condition:
                if not request.done.done():
                    caller_error = sys.exc_info()[1] or ContractError(
                        "Stage2 Dataset caller exited early"
                    )
                    self.abort(caller_error)
                if request.done.done() and request.done.exception() is None:
                    self._finalization_workspace[binding.dataset_id] = (
                        request.max_workspace,
                        request.max_workspace_per_row,
                    )
                if self._datasets.get(binding.dataset_id) is request:
                    del self._datasets[binding.dataset_id]
                self._wake()

    def _notify_source_ready(self, _: Future[Any]) -> None:
        with self._condition:
            self._wake()

    @contextmanager
    def replay_slot(self, dataset_id: str, workspace: int, rows: int) -> Iterator[None]:
        with self._condition:
            self._budget_waiters += 1
            self._wake()
        try:
            with self._condition:
                while not self.inbox.try_acquire(workspace):
                    self._condition.wait()
        finally:
            with self._condition:
                self._budget_waiters -= 1
                self._wake()
        try:
            with self._condition:
                request = self._datasets[dataset_id]
                request.max_workspace = max(request.max_workspace, workspace)
                request.max_workspace_per_row = max(
                    request.max_workspace_per_row, (workspace + rows - 1) // rows
                )
            yield
        finally:
            with self._condition:
                self.inbox.release(workspace)
                self._wake()

    def submit_commit(self, operation: Callable[[], Any]) -> Future[Any]:
        return self._commits.submit(copy_context().run, operation)

    def finish_publication(self, dataset_id: str) -> None:
        with self._condition:
            self._finalization_workspace.pop(dataset_id, None)
            self._wake()

    def publication_executor(self, workers: int) -> ThreadPoolExecutor:
        with self._condition:
            if self._publication_pool is None:
                self._publication_pool = ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="stage2-publication"
                )
            return self._publication_pool

    def record_workspace(self, dataset_id: str, workspace: int, rows: int) -> None:
        with self._condition:
            request = self._datasets[dataset_id]
            request.max_workspace = max(request.max_workspace, workspace)
            request.max_workspace_per_row = max(
                request.max_workspace_per_row, (workspace + rows - 1) // rows
            )

    def try_publication_workspace(self, dataset_id: str) -> int | None:
        with self._condition:
            workspace = max(1, self._finalization_workspace.get(dataset_id, (0, 1))[0])
            if self.inbox.try_acquire(workspace):
                return workspace
            return None

    def publication_workspace_steps(self, dataset_id: str) -> Generator[Future[Any], None, int]:
        with self._condition:
            workspace = max(1, self._finalization_workspace.get(dataset_id, (0, 1))[0])
        yield from self.wait_for_workspace_steps(workspace)
        return workspace

    def wait_for_workspace_steps(self, workspace: int) -> Generator[Future[Any], None, None]:
        with self._condition:
            self._budget_waiters += 1
            self._wake()
        try:
            while True:
                with self._condition:
                    if self.inbox.try_acquire(workspace):
                        return
                    progress = self._progress
                yield progress
        finally:
            with self._condition:
                self._budget_waiters -= 1
                self._wake()

    def replay_workspace_steps(
        self, dataset_id: str, workspace: int
    ) -> Generator[Future[Any], None, ExitStack]:
        """Scope a checkpoint read on its cursor owner, sharing preparation credit."""
        with self._condition:
            request = self._datasets[dataset_id]
            request.replay_waiting = True
            self._budget_waiters += 1
            self._wake()
        try:
            while True:
                with self._condition:
                    self.inbox.poll()
                    if not self.inbox.preparation_lent(dataset_id):
                        credits: dict[str, int] = {}
                        if self.inbox.try_acquire(workspace):
                            acquired: int | None = workspace
                        else:
                            acquired, credits = self.inbox.try_preparation_codec(
                                workspace,
                                workspace,
                                dataset_id,
                                self._preparation_waiters(),
                                idle_notices=self._idle_notice_owners(dataset_id),
                            )
                        if acquired is not None:
                            scope = ExitStack()
                            scope.callback(self._release_source_workspace, acquired, credits)
                            return scope
                    progress = self._progress
                yield progress
        finally:
            with self._condition:
                request.replay_waiting = False
                self._budget_waiters -= 1
                self._wake()

    def progress_future(self) -> Future[None]:
        with self._condition:
            return self._progress

    def release_workspace(self, workspace: int) -> None:
        with self._condition:
            self.inbox.release(workspace)
            self._wake()

    def validate_context(self, context: BackendTaskContext) -> None:
        with self._condition:
            if context.generation in self._fenced:
                raise ContractError("Stage2 result belongs to a fenced generation")
            task_id = self._context_leases.get(context.lease_id)
            lease = None if task_id is None else self._leases.get(task_id)
            if lease is None or lease.context != context:
                raise ContractError("Stage2 context has no active Task lease")

    @staticmethod
    def _require_envelope(item: object) -> BackendTaskEnvelope:
        if not isinstance(item, BackendTaskEnvelope):
            raise ContractError("dynamic Stage2 result lost its backend context")
        return item

    def _call(self, request: _Dataset, operation: str, value: object | None = None) -> _Call:
        call = _Call(operation, value)
        request.calls.append(call)
        self._wake(source_dispatch=operation == "next")
        return call

    def _eligible_datasets(self, generation: _Generation | None = None) -> list[_Dataset]:
        return [
            request
            for request in self._datasets.values()
            if not request.done.done()
            and not request.source_sealed
            and not request.failed
            and not request.blocked
            and (
                generation is None
                or (
                    request.binding.dataset_id not in generation.sealed_datasets
                    and generation.requests.get(request.binding.dataset_id, request) is request
                )
            )
        ]

    def _choose_admitted_dataset(self, generation: _Generation | None = None) -> _Dataset | None:
        candidates = self._eligible_datasets(generation)
        if not candidates:
            return None
        ids = [request.binding.dataset_id for request in candidates]
        start = (ids.index(self._cursor) + 1) % len(ids) if self._cursor in ids else 0
        pressured = self.inbox.control_waiting
        parked = any(request.source_wait is not None for request in self._datasets.values())
        for request in candidates[start:] + candidates[:start]:
            waiting = request.source_wait
            if waiting is not None and not waiting.done():
                continue
            dataset_id = request.binding.dataset_id
            if request.replay_waiting and self.inbox.preparation_lent(dataset_id):
                continue
            admitted = self.inbox.dataset_admitted(
                dataset_id, prepare_extra=parked and waiting is None
            )
            if not admitted and waiting is not None and self._suspend_idle_notices(dataset_id):
                self._wake()
                admitted = self.inbox.dataset_admitted(dataset_id)
            if admitted:
                request.source_wait = None
                self._cursor = request.binding.dataset_id
                return request
        if self.inbox.control_waiting != pressured:
            self._wake()
        return None

    def _release_preparation(self, request: _Dataset) -> None:
        if self.inbox.release_preparation(request.binding.dataset_id):
            self._wake()

    def _can_release_residency(self, generation: _Generation) -> bool:
        window = generation.admission
        if window is None or not window.has_actor_residency or not self.input_exhausted(generation):
            return False
        if window.active_tasks or window.pending_tasks:
            return False
        return all(
            lease.context.generation != generation.identity or task_id in self._received
            for task_id, lease in self._leases.items()
        )

    def _poll_control(self, generation: _Generation | None = None) -> Any:
        with self._condition:
            if self._error is not None:
                raise self._error
            if (
                self._closed
                or self._seal_requested
                or (generation is not None and generation.seal_reason)
            ):
                if generation is not None and generation.seal_reason is None:
                    self.request_seal("shutdown", generation=generation)
                return GENERATION_SEALED
            for request in self._datasets.values():
                dataset_id = request.binding.dataset_id
                sent = (
                    request.seal_sent
                    if generation is None
                    else dataset_id in generation.sealed_datasets
                )
                belongs = generation is None or dataset_id in generation.datasets
                deferred = any(
                    item.context.dataset_id == dataset_id for item in self._deferred_inputs
                )
                if (
                    request.source_sealed
                    and not request.done.done()
                    and not request.blocked
                    and belongs
                    and not sent
                    and not deferred
                ):
                    if generation is None:
                        request.seal_sent = True
                    else:
                        generation.sealed_datasets.add(dataset_id)
                    return DynamicDatasetSealed(dataset_id, request.binding.digest)
            if self.input_exhausted(generation):
                if self._registration_sealed and self._producers == 0:
                    if generation is not None:
                        self.request_seal("producers_done", generation=generation)
                    return GENERATION_SEALED
                if generation is not None and self._can_release_residency(generation):
                    self.request_seal("actor_idle", generation=generation)
                    return GENERATION_SEALED
            return WAIT

    def _defer_unsubmitted(self, payload: DeferredTaskPayload) -> None:
        with self._condition:
            self.validate_context(payload.context)
            lease = self._leases.get(payload.task_id)
            if (
                lease is None
                or payload.task_id in self._received
                or lease.reference is not None
                or any(item.task_id == payload.task_id for item in self._deferred_inputs)
            ):
                raise ContractError("Stage2 cannot defer a received or overlapping source Task")
            request = self._datasets[payload.context.dataset_id]
            if request.blocked:
                self.inbox.discard_source(payload.task_id, payload.rows)
                self._credited_sources.pop(payload.task_id, None)
                payload.close()
            else:
                self._deferred_inputs.append(payload)
            request.seal_sent = False
            del self._leases[payload.task_id]
            self._context_leases.pop(lease.context.lease_id)
            self._wake()

    def _lease_task(
        self, request: _Dataset, task: object, generation: _Generation | None = None
    ) -> BackendTaskEnvelope:
        task_id = request.task_identity(task)
        if task_id in self._leases:
            raise ContractError("Stage2 Task has another active admission lease")
        identity = self._generation if generation is None else generation.identity
        self._lease_index += 1
        context = BackendTaskContext(
            request.binding.dataset_id,
            request.binding.digest,
            identity,
            str(self._lease_index),
            (request.view,),
        )
        self._leases[task_id] = _Lease(context, task_id, len(request.task_uids(task)))
        self._context_leases[context.lease_id] = task_id
        request.generation = identity
        if generation is not None:
            generation.datasets.add(request.binding.dataset_id)
            generation.requests[request.binding.dataset_id] = request
        self.metrics["admitted_tasks"] += 1
        return BackendTaskEnvelope(task, context)

    def _poll_input(self, generation: _Generation | None = None) -> Any:
        with self._condition:
            control = self._poll_control(generation)
            if control is not WAIT:
                return control
            if generation is not None and self._accepting != generation.identity:
                return GENERATION_SEALED
            payload = self._next_deferred(generation)
            if payload is not None:
                self._deferred_inputs.remove(payload)
                try:
                    envelope = payload.load()
                finally:
                    payload.close()
                request = self._datasets[payload.context.dataset_id]
                if request.task_identity(envelope.item) != payload.task_id:
                    raise ContractError("deferred Stage2 source Task identity changed")
                return self._lease_task(request, envelope.item, generation)
            identity = self._generation if generation is None else generation.identity
            if self._pending_source is not None:
                request, call, owner = self._pending_source
                if owner != identity:
                    previous = self._generations.get(owner)
                    if owner in self._fenced or (
                        previous is not None and previous.error is not None
                    ):
                        return WAIT
                    if previous is not None and previous.seal_reason is None:
                        return WAIT
                    self._pending_source = request, call, identity
                if not call.response.done():
                    return WAIT
                self._pending_source = None
                request.next_call = None
                self._release_preparation(request)
                task = call.response.result()
                if request.blocked:
                    return WAIT
                if task is None:
                    request.source_sealed = True
                    if generation is not None:
                        generation.datasets.add(request.binding.dataset_id)
                        generation.requests[request.binding.dataset_id] = request
                    return self._poll_input(generation)
                return self._lease_task(request, task, generation)
            candidate = self._choose_admitted_dataset(generation)
            if candidate is not None:
                candidate.generation = identity
                if generation is not None:
                    generation.datasets.add(candidate.binding.dataset_id)
                    generation.requests[candidate.binding.dataset_id] = candidate
                call = self._call(candidate, "next")
                candidate.next_call = call
                self._pending_source = candidate, call, identity
            return WAIT

    def _release_durable(self, request: _Dataset, task_ids: tuple[str, ...]) -> None:
        if not isinstance(task_ids, tuple):
            raise ContractError("Stage2 consume/flush must acknowledge durable Task identities")
        for task_id in task_ids:
            lease = self._leases.get(task_id)
            if lease is None or lease.context.dataset_id != request.binding.dataset_id:
                raise ContractError("Stage2 durable acknowledgement has no matching Task lease")
            if lease.reference is None:
                raise ContractError("Stage2 durable acknowledgement precedes result receipt")
            self.inbox.completed(lease.reference, lease.rows)
            self.inbox.release(lease.workspace)
            del self._leases[task_id]
            self._context_leases.pop(lease.context.lease_id)
            self._received.discard(task_id)
            self._credited_sources.pop(task_id, None)
            self._state_transport.release(task_id)
            dataset_id = request.binding.dataset_id
            self._durable_task_counts[dataset_id] = self._durable_task_counts.get(dataset_id, 0) + 1
            self.metrics["durable_tasks"] += 1
        if task_ids:
            self._wake()

    def _discard_result(self, task_id: str) -> None:
        lease = self._leases.pop(task_id)
        if lease.reference is None:
            self.inbox.discard_source(task_id, lease.rows)
        else:
            self.inbox.completed(lease.reference, lease.rows)
        if lease.workspace:
            self.inbox.release(lease.workspace)
        self._context_leases.pop(lease.context.lease_id, None)
        self._received.discard(task_id)
        self._credited_sources.pop(task_id, None)

    def _transfer(self, reference: ResultReference) -> object:
        assert isinstance(reference.live, StagedTaskResult)
        try:
            return reference.live.object.load(self._cancelled)
        finally:
            reference.live.object.release(self._cancelled)

    def _advance(self) -> None:
        with self._condition:
            if self._error is not None:
                raise self._error
            io_running = sum(request.action is not None for request in self._datasets.values())
            for request in self._datasets.values():
                action = request.action
                if action is not None and action.response.done():
                    request.action = None
                    io_running -= 1
                    try:
                        acknowledged = action.response.result()
                    except BaseException as error:
                        if isinstance(action.value, GovernanceTaskResult):
                            self._discard_result(action.value.task_id)
                            action.value = None
                        if action.operation == "flush":
                            self.abort(error)
                        raise
                    self._release_durable(request, acknowledged)
            for lease in tuple(self._leases.values()):
                request = self._datasets[lease.context.dataset_id]
                if (
                    lease.transfer is not None
                    and lease.transfer.done()
                    and request.action is None
                    and io_running < RESULT_COMMIT_WORKERS
                ):
                    transfer = lease.transfer
                    lease.transfer = None
                    try:
                        result = transfer.result()
                    except BaseException:
                        self._discard_result(lease.task_id)
                        raise
                    if (
                        not isinstance(result, GovernanceTaskResult)
                        or result.task_id != lease.task_id
                    ):
                        self._discard_result(lease.task_id)
                        raise DataInvariantError("Stage2 transferred result differs from its lease")
                    request.action = self._call(request, "consume", result)
                    lease.transfer = None
                    lease.buffered = True
                    io_running += 1
            for request in self._datasets.values():
                owned = [
                    lease
                    for lease in self._leases.values()
                    if lease.context.dataset_id == request.binding.dataset_id
                ]
                buffered = any(lease.buffered for lease in owned)
                if (
                    request.action is None
                    and io_running < RESULT_COMMIT_WORKERS
                    and buffered
                    and (
                        request.source_sealed
                        or self.inbox.control_waiting
                        or self._deferred_reference is not None
                        or self._budget_waiters
                        or self._waiting_reason == "result_budget"
                        or request.blocked
                    )
                ):
                    request.action = self._call(request, "flush")
                    io_running += 1
                if (
                    request.source_sealed
                    and request.completion is not None
                    and not owned
                    and request.action is None
                    and request.retry_error is None
                ):
                    if not request.completion.done():
                        request.completion.set_result(None)
                    if not request.done.done():
                        request.done.set_result(
                            ExecutionResult(
                                (),
                                (),
                                (),
                                output_count=self._durable_task_counts.get(
                                    request.binding.dataset_id, 0
                                ),
                            )
                        )
                        self._wake()
            active_transfers = sum(lease.transfer is not None for lease in self._leases.values())
            if active_transfers >= RESULT_TRANSFER_WORKERS:
                return
            was_deferred = self._deferred_reference is not None
            item: object | None = self._deferred_reference
            self._deferred_reference = None
            if item is None:
                item = self.inbox.take(allow_results=True, completed_work=lambda: True)
            if isinstance(item, DatasetCompletion):
                if not item.future.done():
                    completed_request = self._datasets.get(item.dataset_id)
                    if completed_request is None or completed_request.done.done():
                        item.future.set_result(None)
                self._wake()
            elif isinstance(item, ResultReference):
                received = self._leases.get(item.task_id)
                if received is None or not isinstance(item.live, StagedTaskResult):
                    raise ContractError("Stage2 received an unowned result reference")
                amount = int(4 * item.live.raw_bytes + 6 * item.live.encoded_bytes)
                if not self.inbox.try_acquire(amount, task_id=item.task_id):
                    # Keep this one reference charged in the original queue.
                    self._deferred_reference = item
                    if not was_deferred:
                        self._wake()
                    return
                received.reference, received.workspace = item, amount
                request = self._datasets[received.context.dataset_id]
                request.max_workspace = max(request.max_workspace, amount)
                request.max_workspace_per_row = max(
                    request.max_workspace_per_row, (amount + received.rows - 1) // received.rows
                )
                received.transfer = self._transfers.submit(self._transfer, item)
                received.transfer.add_done_callback(lambda _: self._notify())
            elif isinstance(item, FailedTask):
                raise ExecutionError(
                    f"Stage2 produced a failed Task: {item.message}",
                    context=ExecutionContext(
                        stage_name=item.stage_name, task_id=item.task_id, run_id=self.run_id
                    ),
                    category=item.category,
                )
            elif isinstance(item, SkippedTask):
                raise ContractError("Stage2 Writer cannot finalize a skipped Task")
            elif item is not None:
                raise ContractError("Stage2 received an unexpected terminal event")

    def _notify(self) -> None:
        with self._condition:
            self._wake()

    def _generation_source_tasks(self, generation: _Generation) -> tuple[str, ...]:
        selected = {
            task_id
            for task_id, lease in self._leases.items()
            if lease.context.generation == generation.identity and task_id in self._credited_sources
        }
        for payload in self._deferred_inputs:
            request = self._datasets.get(payload.context.dataset_id)
            if (
                payload.task_id in self._credited_sources
                and payload.context.dataset_id not in generation.sealed_datasets
                and (request is None or (not request.blocked and not request.done.done()))
            ):
                selected.add(payload.task_id)
        return tuple(selected)

    def _configure_batches(
        self, generation: _Generation | None, batches: tuple[tuple[str, int], ...]
    ) -> None:
        if generation is None:
            self.inbox.configure_source_batches(batches)
            return
        with self._batch_lock, self._condition:
            self.inbox.validate_source_batch_capacity(
                batches, task_ids=self._generation_source_tasks(generation)
            )
            if generation.batches == batches and self._known_batches == batches:
                return
            generation.batches = batches
            self._known_batches = batches
            combined = self._combined_batches()
            waiting = False
            try:
                while not self.inbox.can_configure_source_batches(combined):
                    self.inbox.poll()
                    if not waiting:
                        waiting = True
                        self._budget_waiters += 1
                        self._wake()
                    self._condition.wait()
                    combined = self._combined_batches()
                self.inbox.configure_source_batches(combined)
                self._wake()
            finally:
                if waiting:
                    self._budget_waiters -= 1
                    self._wake()

    def _retire_generation_batches(self, generation: _Generation) -> None:
        self.inbox.retire_source_batches(f"{generation.identity}:")

    def _combined_batches(self) -> tuple[tuple[str, int], ...]:
        return tuple(
            (f"{generation.identity}:{name}", size)
            for generation in self._generations.values()
            if not generation.done and generation.seal_reason is None
            for name, size in generation.batches
        )

    def _run_generation(self, generation: _Generation) -> None:
        assert self._pipeline is not None and self._transport is not None
        encoder = WorkerResultStager(
            self._transport.owners, self.run_id, "", "", max_episode_rows=self._max_episode_rows
        )
        try:
            generation.executor.execute_dynamic_task_stream(
                self._pipeline,
                source=_Source(self, generation),
                run_id=self.run_id,
                failure_policy=self._failure_policy,
                terminal_event_consumer=lambda _: None,
                task_identity=lambda task: cast(Any, task).task_id,
                task_uids=lambda task: tuple(cast(Any, task).episode_uids),
                validate_context=self.validate_context,
                terminal_task_identity=lambda task: cast(Any, task).task_id,
                terminal_task_coverage=terminal_task_coverage,
                result_receiver=_Receiver(self, generation),
                terminal_transform=encoder,
            )
        except BaseException as error:
            generation.error = error
        finally:
            with self._condition:
                generation.done = True
                self._retire_generation_batches(generation)
                if self._accepting == generation.identity:
                    self._accepting = None
                self._wake()

    def _fence_generation(self, generation: _Generation) -> None:
        generation.error_handled = True
        generation.seal_reason = "failed"
        self._fenced.add(generation.identity)
        self.metrics["failed_generations"] = self.metrics.get("failed_generations", 0) + 1
        for dataset_id in generation.datasets:
            request = generation.requests.get(dataset_id)
            if (
                request is not None
                and not request.done.done()
                and self._datasets.get(dataset_id) is request
            ):
                request.blocked = True
                request.retry_error = request.retry_error or generation.error
        for task_id, lease in tuple(self._leases.items()):
            if lease.context.generation == generation.identity and task_id not in self._received:
                self._discard_result(task_id)
        for payload in tuple(self._deferred_inputs):
            request = self._datasets.get(payload.context.dataset_id)
            if request is not None and request.blocked:
                self._deferred_inputs.remove(payload)
                self.inbox.discard_source(payload.task_id, payload.rows)
                self._credited_sources.pop(payload.task_id, None)
                payload.close()

    def _resolve_retries(self) -> None:
        if self._pending_source is not None:
            request, call, owner = self._pending_source
            if (owner in self._fenced or request.blocked) and call.response.done():
                if call.response.exception() is not None:
                    request.retry_error = call.response.exception()
                self._pending_source = None
                request.next_call = None
        for request in self._datasets.values():
            if request.retry_error is None or request.done.done():
                continue
            if self.inbox.preparation_lent(request.binding.dataset_id):
                continue
            waiting = request.source_wait
            if waiting is not None:
                # A state publisher may still own this Task's Ray objects. A retry
                # can reuse the completed publication but must not race it.
                if waiting is not self._progress and not waiting.done():
                    continue
                if waiting.done() and not waiting.cancelled() and waiting.exception() is not None:
                    request.retry_error = waiting.exception()
                request.source_wait = None
            if (
                request.next_call is None
                and request.action is None
                and not any(
                    lease.context.dataset_id == request.binding.dataset_id
                    for lease in self._leases.values()
                )
            ):
                if request.completion is not None and not request.completion.done():
                    request.completion.set_result(None)
                with self._condition:
                    self._release_preparation(request)
                    request.done.set_exception(request.retry_error)
                    self._wake()

    def _update_pressure(self) -> None:
        if self.resource_scope is None:
            return
        demand = sum(
            not request.done.done() and not request.source_sealed and not request.blocked
            for request in self._datasets.values()
        )
        backlog = bool(
            self._leases or self._finalization_workspace or demand or self._budget_waiters
        )
        pressure = demand, backlog, self._registration_sealed and self._producers == 0
        if pressure != self._last_pressure:
            import ray

            ray.get(
                self.resource_scope.broker.set_phase_pressure.remote(
                    "stage2",
                    normal_demand=demand,
                    backlog=backlog,
                    producer_done=self._registration_sealed and self._producers == 0,
                )
            )
            self._last_pressure = pressure

    def _prepare_source_head(self) -> None:
        """Peek through committed Tasks before declaring any compute/GPU frontier."""
        accepting = self._generations.get(self._accepting or "")
        if (
            accepting is not None
            and accepting.seal_reason is None
            and not accepting.done
            and bool(self._eligible_datasets(accepting))
        ):
            return
        if self._next_deferred() is not None:
            return
        if self._pending_source is None:
            request = self._choose_admitted_dataset()
            if request is None:
                return
            call = self._call(request, "next")
            request.next_call = call
            self._pending_source = request, call, ""
            return
        request, call, owner = self._pending_source
        previous = self._generations.get(owner)
        if (
            not call.response.done()
            or owner in self._fenced
            or (
                previous is not None
                and (
                    previous.error is not None
                    or (not previous.done and previous.seal_reason is None)
                )
            )
        ):
            return
        self._release_preparation(request)
        # A clean seal may race an outstanding pull. Move its unleased Task through
        # the same bounded lookahead used to start the first generation.
        task = call.response.result()
        if request.blocked:
            return
        if task is None:
            request.source_sealed = True
            request.completion = self.inbox.complete_dataset(request.binding.dataset_id)
        else:
            import ray

            context = BackendTaskContext(
                request.binding.dataset_id,
                request.binding.digest,
                "0",
                "source-lookahead",
                (request.view,),
            )
            envelope = BackendTaskEnvelope(task, context)
            payload = cast(bytes, ray.cloudpickle.dumps(envelope))
            task_id, rows = request.task_identity(task), len(request.task_uids(task))
            if isinstance(self.executor, RayDataExecutor):
                self.executor.memory_profile.validate_serialized_task(
                    payload, task_id=task_id, run_id=self.run_id
                )
            if self.source_scratch_root is not None:
                self.source_scratch_root.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(
                prefix="stage2-source-", dir=self.source_scratch_root
            )
            path = Path(temporary.name) / "lookahead.pkl"
            try:
                path.write_bytes(payload)
                size = len(payload)
                digest = hashlib.sha256(payload).hexdigest()
                if self.inbox.task_payload_admitted(
                    task_id, rows, request.binding.dataset_id, size
                ):
                    self._credited_sources[task_id] = rows, request.binding.dataset_id

                def load() -> BackendTaskEnvelope:
                    encoded = path.read_bytes()
                    if hashlib.sha256(encoded).hexdigest() != digest:
                        raise DataInvariantError("Stage2 source lookahead scratch digest differs")
                    value = ray.cloudpickle.loads(encoded)
                    if not isinstance(value, BackendTaskEnvelope):
                        raise ContractError("invalid Stage2 source lookahead scratch")
                    return value

                self._deferred_inputs.append(
                    DeferredTaskPayload(task_id, context, rows, size, load, temporary.cleanup)
                )
            except BaseException:
                temporary.cleanup()
                raise
        # Remove the wide result from the completed control Future after spooling.
        call.response = Future()
        call.response.set_result(None)
        request.next_call = None
        self._pending_source = None
        self._wake()

    def _watch_candidate_resources(self, candidate: _Generation) -> None:
        if candidate.scope is None or self._resource_watch is not None:
            return
        import ray

        scope = candidate.scope
        progress = ray.get(scope.broker.progress.remote(scope.as_dict()))
        reference = scope.broker.wait_progress.remote(scope.as_dict(), progress["revision"])
        future = cast(Future[Any], reference.future())
        self._resource_watch = future
        self._resource_watch_scope = candidate.identity

        # Ray completion callbacks run on its IO thread: taking the service lock
        # here can block a simultaneous owner ray.get() while it owns that lock.
        future.add_done_callback(lambda _: self._owner_wake.set())

    def _consume_resource_progress(self) -> None:
        future = self._resource_watch
        if future is None or not future.done():
            return
        scope = self._resource_watch_scope
        self._resource_watch = None
        self._resource_watch_scope = None
        if self._closed:
            return
        progress = future.result()
        if progress["closed"] and self._candidate is not None and self._candidate.identity == scope:
            raise ContractError("Stage2 resource scope closed before candidate admission")
        self._revision += 1

    def _maybe_start_generation(self) -> None:
        if self._closed or self._pipeline is None:
            return
        ready = self._next_deferred() is not None
        if not ready:
            self._waiting_reason = None
            return
        accepting = self._generations.get(self._accepting or "")
        if accepting is not None and not accepting.done and accepting.seal_reason is None:
            if (
                bool(self._eligible_datasets(accepting))
                or self._next_deferred(accepting) is not None
            ):
                return
            self.request_seal("dataset_retry", generation=accepting)
        if self._candidate is None:
            self._generation_index += 1
            identity = str(self._generation_index)
            scope = (
                None
                if self.resource_scope is None
                else self.resource_scope.for_generation(identity)
            )
            self._candidate = _Generation(identity, self._executor_factory(scope), scope)
        candidate = self._candidate
        candidate_batches = tuple(
            (f"{candidate.identity}:{name}", size) for name, size in self._known_batches or ()
        )
        self.inbox.validate_source_batch_capacity(
            candidate_batches, task_ids=self._generation_source_tasks(candidate)
        )
        if candidate.scope is not None and not candidate.preflight_done:
            candidate.executor.preflight_run_resources(((self._pipeline, candidate.scope),))
            candidate.preflight_done = True
        if candidate.scope is not None:
            self._watch_candidate_resources(candidate)
            if not candidate.executor.can_start_generation(
                self._pipeline, candidate.scope, run_id=self.run_id
            ):
                self.metrics["resource_waits"] = self.metrics.get("resource_waits", 0) + 1
                self._waiting_reason = "resources"
                return
        active = any(not item.done for item in self._generations.values())
        if active and self._known_batches is None:
            return
        projected = self._combined_batches() + candidate_batches
        if not self.inbox.can_configure_source_batches(projected):
            self.metrics["budget_waits"] = self.metrics.get("budget_waits", 0) + 1
            first_wait = self._waiting_reason != "result_budget"
            self._waiting_reason = "result_budget"
            if first_wait:
                self._wake()
            return
        if self._transport is None:
            self._transport = ResultTransport(driver_budget_bytes=self.inbox.budget_bytes)
        self._candidate = None
        self._resource_watch = None
        self._resource_watch_scope = None
        self._waiting_reason = None
        self._generations[candidate.identity] = candidate
        self._generation, self._accepting = candidate.identity, candidate.identity
        self.metrics["generations"] += 1
        self.metrics["peak_active_generations"] = max(
            self.metrics.get("peak_active_generations", 0),
            sum(not item.done for item in self._generations.values()),
        )
        candidate.thread = threading.Thread(
            target=self._run_generation,
            args=(candidate,),
            name=f"stage2-generation-{candidate.identity}",
            daemon=True,
        )
        candidate.thread.start()

    def _write_diagnostics(self, *, force: bool = False) -> None:
        if self.diagnostic_path is None:
            return
        ready = tuple(
            request.binding.dataset_id
            for request in self._datasets.values()
            if not request.done.done() and not request.source_sealed and not request.blocked
        )
        generations = tuple(
            (
                item.identity,
                item.done,
                item.seal_reason,
                None if item.error is None else type(item.error).__name__,
            )
            for item in self._generations.values()
        )
        error_type = None if self._error is None else type(self._error).__name__
        signature = (
            self._waiting_reason,
            self._closed,
            error_type,
            self._producers,
            self._registration_sealed,
            ready,
            generations,
            bool(self._leases),
        )
        if not force and signature == self._diagnostic_signature:
            return
        from recipe.govern.pipeline.multipass.pass1 import _write_json_atomically

        snapshot: dict[str, object] = {
            "schema_version": "stage2-service/v1",
            "run_id": self.run_id,
            "metrics": dict(self.metrics),
            "waiting_reason": self._waiting_reason,
            "closed": self._closed,
            "error_type": error_type,
            "ready_datasets": len(ready),
            "datasets_waiting_for_preparation": sum(
                request.source_wait is not None and not request.source_wait.done()
                for request in self._datasets.values()
            ),
            "task_leases": len(self._leases),
            "producers": self._producers,
            "source_registration_sealed": self._registration_sealed,
            "result_budget": self.inbox.snapshot(),
            "generations": [
                {
                    "generation": item.identity,
                    "done": item.done,
                    "seal_reason": item.seal_reason,
                    "error_type": None if item.error is None else type(item.error).__name__,
                    "leases": sum(
                        lease.context.generation == item.identity for lease in self._leases.values()
                    ),
                }
                for item in self._generations.values()
            ],
        }
        if self.resource_scope is not None:
            import ray

            from recipe.govern.pipeline.multipass.resource_preflight import summarize_resources

            snapshot["resources"] = summarize_resources(
                ray.get(self.resource_scope.broker.snapshot.remote())
            )
        _write_json_atomically(self.diagnostic_path, snapshot)
        self._diagnostic_signature = signature

    def _run(self) -> None:
        try:
            with self.cluster_context:
                while True:
                    self._owner_wake.clear()
                    with self._condition:
                        self._consume_resource_progress()
                        self._advance()
                        for generation in tuple(self._generations.values()):
                            if (
                                generation.done
                                and generation.error is not None
                                and not generation.error_handled
                            ):
                                self._fence_generation(generation)
                        self._resolve_retries()
                        self._update_pressure()
                        for generation in tuple(self._generations.values()):
                            if self._can_release_residency(generation):
                                self.request_seal("actor_idle", generation=generation)
                            if (
                                generation.done
                                and not any(
                                    lease.context.generation == generation.identity
                                    for lease in self._leases.values()
                                )
                                and (
                                    self._pending_source is None
                                    or self._pending_source[2] != generation.identity
                                )
                            ):
                                del self._generations[generation.identity]
                                self._retire_generation_batches(generation)
                                self._fenced.discard(generation.identity)
                                self.metrics["completed_generations"] = (
                                    self.metrics.get("completed_generations", 0) + 1
                                )
                                self._wake()
                        self._prepare_source_head()
                        self._maybe_start_generation()
                        self._write_diagnostics()
                        finished = (
                            not self._generations
                            and not self._leases
                            and (
                                self._closed
                                or (
                                    self._registration_sealed
                                    and self._producers == 0
                                    and not any(
                                        not item.done.done() for item in self._datasets.values()
                                    )
                                )
                            )
                        )
                        if finished:
                            return
                    self._owner_wake.wait()
        except BaseException as error:
            self.abort(error)
        finally:
            for generation in tuple(self._generations.values()):
                self.request_seal("shutdown", generation=generation)
            for generation in tuple(self._generations.values()):
                if generation.thread is not None:
                    generation.thread.join()
            if self._transport is not None:
                self._transport.close()
            self._write_diagnostics(force=True)

    def abort(self, error: BaseException) -> None:
        with self._condition:
            if self._error is None:
                self._error = error
            self._closed = True
            self._cancelled.set()
            self.inbox.fail(self._error)
            for request in self._datasets.values():
                if not request.done.done():
                    request.done.set_exception(self._error)
            self._wake()

    def wait_for_compute(self) -> None:
        """Drain the physical generation after the last producer has stopped."""
        with self._condition:
            if not self._registration_sealed or self._producers:
                raise ContractError("Stage2 producers are still open")
            thread = self._thread
        if thread is not None:
            thread.join()
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        with self._condition:
            self._registration_sealed = True
            self._closed = True
            self._wake()
        if self._thread is not None:
            self._thread.join()
        self._transfers.shutdown(wait=True, cancel_futures=True)
        self._commits.shutdown(wait=True, cancel_futures=True)
        self._state_transport.close()
        if self._publication_pool is not None:
            self._publication_pool.shutdown(wait=True, cancel_futures=True)
        for payload in self._deferred_inputs:
            payload.close()
        self._deferred_inputs.clear()
        with self._condition, self._pressure_lock:
            self._cancelled.set()
            pressure_watch = self._pressure_watch
        if pressure_watch is not None:
            pressure_watch.join()
        if self._candidate is not None and self._candidate.scope is not None:
            import ray

            ray.get(
                self._candidate.scope.broker.close_scope.remote(self._candidate.scope.as_dict())
            )
        self._candidate = None
        self._datasets.clear()
        self._finalization_workspace.clear()
        self._leases.clear()
        self._context_leases.clear()
        self._received.clear()
        self._durable_task_counts.clear()
        self._credited_sources.clear()
        self._pending_source = None
        self._deferred_reference = None
        self._generations.clear()
        self.inbox.close()
        self._write_diagnostics(force=True)
