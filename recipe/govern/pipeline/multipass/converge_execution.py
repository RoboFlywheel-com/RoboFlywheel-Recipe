"""Logical Converge ports; executors own transport and resource allocation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from recipe.common.core.errors import ConfigurationError, DataInvariantError

if TYPE_CHECKING:
    from recipe.common.core import DatasetManifest
    from recipe.common.storage import StoreSet
    from recipe.govern.pipeline.multipass.converge import ConvergeOp
    from recipe.govern.pipeline.multipass.models import DecisionRecord, DecisionsManifest
    from recipe.govern.pipeline.multipass.provider import ConvergeInputProvider
    from recipe.govern.pipeline.task_plan_store import TaskPlanSource
    from recipe.govern.stages.writers.governance import GovernanceCollectionWriteResult


@dataclass(frozen=True, slots=True)
class ReadWorkerPlan:
    width: int
    block_bytes: int


def plan_read_workers(
    *,
    requested: int | None,
    capacity: int,
    block_count: int,
    max_working_set_bytes: int,
    replicated_bytes: int,
) -> ReadWorkerPlan:
    """Bound a read pool without changing block contents or ordered consumption.

    The byte limit covers payloads, not process RSS. Replicated state is charged
    to every worker; workers must still validate their actual response sizes.
    Capacity is an executor-provided per-pool ceiling, not a global reservation.
    """
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ConfigurationError("read worker limit must be a positive integer or omitted")
    if type(capacity) is not int or capacity < 1:
        raise ConfigurationError("read worker capacity must be a positive integer")
    if (
        type(block_count) is not int
        or block_count < 0
        or type(max_working_set_bytes) is not int
        or max_working_set_bytes < 1
        or type(replicated_bytes) is not int
        or replicated_bytes < 0
    ):
        raise ConfigurationError("invalid read worker workload or byte budget")
    if not block_count:
        return ReadWorkerPlan(0, 0)
    memory_width = max_working_set_bytes // (replicated_bytes + 1)
    if not memory_width:
        raise DataInvariantError("replicated read state exceeded the Worker byte budget")
    width = min(capacity, block_count, requested or capacity, memory_width)
    return ReadWorkerPlan(width, max_working_set_bytes // width - replicated_bytes)


class ReadWorkerBudgetExceeded(DataInvariantError):
    """A read-only block can be replayed with a larger share of the same budget."""


@dataclass(frozen=True, slots=True)
class ReadWorkerFactory:
    """Rebuild only unconsumed private read work after reducing pool width."""

    build: Callable[..., Any]
    width: int
    max_working_set_bytes: int
    replicated_bytes: int

    def __post_init__(self) -> None:
        plan = plan_read_workers(
            requested=self.width,
            capacity=self.width,
            block_count=self.width,
            max_working_set_bytes=self.max_working_set_bytes,
            replicated_bytes=self.replicated_bytes,
        )
        if plan.width != self.width:
            raise ConfigurationError("read worker factory exceeds its byte budget")

    def __call__(self) -> Any:
        return self.build(
            block_bytes=self.max_working_set_bytes // self.width - self.replicated_bytes
        )

    def with_width(self, width: int) -> ReadWorkerFactory:
        if type(width) is not int or not 1 <= width <= self.width:
            raise ConfigurationError("read pool resizing must reduce positive width")
        return replace(self, width=width)


class ConvergeExecutionMode(str, Enum):
    DRIVER = "driver"
    DATASET_WORKER = "dataset_worker"


@dataclass(frozen=True, slots=True)
class ConvergeExecutionContext:
    """Driver-owned request context, not a cross-process wire payload.

    An executor must transport verified references rather than serialize Driver
    stores, locks or local paths blindly. scratch_root is the Driver-local work
    root; an actual Worker allocates its own node-local scratch.
    """

    run_id: str
    segment: str
    dataset: DatasetManifest
    scratch_root: Path
    source: TaskPlanSource | None = None

    def __post_init__(self) -> None:
        if not self.run_id or not self.segment:
            raise ValueError("Converge execution requires run_id and segment")


@dataclass(frozen=True, slots=True)
class ConvergePublicationContext:
    """Committed facts available after Governance and before Dataset completion."""

    execution: ConvergeExecutionContext
    source: TaskPlanSource
    decisions_root: Path
    decisions: DecisionsManifest
    governance: GovernanceCollectionWriteResult
    stores: StoreSet


@runtime_checkable
class ConvergeDatasetPublisher(Protocol):
    def publish_dataset(self, context: ConvergePublicationContext) -> None:
        """Idempotently project final facts; return only after visibility confirmation.

        Failure blocks Dataset completion. Incomplete Dataset recovery may repeat
        this call; completed Dataset reuse must not replay an older projection.
        """


@runtime_checkable
class ConvergeWorkerExecutor(Protocol):
    """An execution adapter injected by the host, never selected in Recipe YAML."""

    def execute(
        self,
        operation: ConvergeOp,
        provider: ConvergeInputProvider,
        context: ConvergeExecutionContext,
    ) -> Iterable[DecisionRecord]:
        """Execute one Dataset; stream decisions under bounded transport ownership.

        The caller owns canonical validation, shard commit and completion. Exceptions
        must propagate without falling back to Driver execution or empty results.
        """

    def publish(
        self,
        operation: ConvergeDatasetPublisher,
        context: ConvergePublicationContext,
    ) -> None:
        """Execute final projection using the same publication contract."""


def converge_execution_mode(operation: object) -> ConvergeExecutionMode:
    """Existing components remain Driver-side unless they explicitly opt in."""
    mode = getattr(operation, "execution_mode", ConvergeExecutionMode.DRIVER)
    if not isinstance(mode, ConvergeExecutionMode):
        raise ConfigurationError("Converge execution_mode must be ConvergeExecutionMode")
    return mode


def requires_shared_write_coordination(operation: object) -> bool:
    """Keep existing protection unless an operation explicitly declares read-only work."""
    declaration = getattr(operation, "requires_shared_write_coordination", None)
    if declaration is None:
        return True
    if not callable(declaration):
        raise ConfigurationError("shared-write coordination declaration must be callable")
    required = declaration()
    if type(required) is not bool:
        raise ConfigurationError("shared-write coordination declaration must return a boolean")
    return required


@contextmanager
def cancel_converge_on_error(executor: object) -> Iterator[None]:
    """Notify running preparation before its enclosing thread pool waits for exit."""
    try:
        yield
    except BaseException:
        cancel = getattr(executor, "cancel", None)
        if callable(cancel):
            cancel()
        raise


def validate_converge_execution(
    operation: object, worker_executor: ConvergeWorkerExecutor | None
) -> None:
    requires_shared_write_coordination(operation)
    if worker_executor is not None and not isinstance(worker_executor, ConvergeWorkerExecutor):
        raise ConfigurationError("invalid Converge worker executor")
    if converge_execution_mode(operation) is ConvergeExecutionMode.DATASET_WORKER:
        from recipe.stage_extensions import bundles_for_objects

        if bundles_for_objects(type(operation)):
            raise ConfigurationError("external Converge operations run on the Driver only")
        if worker_executor is None:
            raise ConfigurationError(
                "Dataset Worker Converge requires a host-provided ConvergeWorkerExecutor; "
                "the concrete Worker adapter is not installed"
            )


def publish_converge_dataset(
    operation: object,
    context: ConvergePublicationContext,
    *,
    worker_executor: ConvergeWorkerExecutor | None = None,
) -> None:
    """Optional publication capability, with no vector-backend business branches."""
    if not isinstance(operation, ConvergeDatasetPublisher):
        return
    expected = context.execution
    datasets = context.governance.datasets
    if (
        context.source.manifests != (expected.dataset,)
        or context.decisions.run_id != expected.run_id
        or context.decisions.segment != expected.segment
        or len(datasets) != 1
        or datasets[0].dataset_id != expected.dataset.dataset_id
        or datasets[0].source_dataset_uri != expected.dataset.dataset_uri
        or datasets[0].run_id != expected.run_id
        or not datasets[0].published
    ):
        raise DataInvariantError("Converge projection requires matching published Dataset facts")
    validate_converge_execution(operation, worker_executor)
    if converge_execution_mode(operation) is ConvergeExecutionMode.DATASET_WORKER:
        assert worker_executor is not None
        worker_executor.publish(operation, context)
    else:
        operation.publish_dataset(context)
