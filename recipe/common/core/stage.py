"""Backend-independent Stage contracts."""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Generic, TypeVar

from recipe.common.core.errors import ContractError
from recipe.common.core.stage_runtime import PreparedStageRuntime, StageRuntimeBinding

InputTaskT = TypeVar("InputTaskT")
OutputTaskT = TypeVar("OutputTaskT")


class StageRole(str, Enum):
    """A Stage's explicit position in an executable Pipeline."""

    SOURCE = "source"
    PROCESSOR = "processor"
    SINK = "sink"


@dataclass(frozen=True, slots=True)
class StageResources:
    """Backend-independent resource request for one Stage worker."""

    cpus: float = 1.0
    gpus: float = 0.0
    gpu_memory_gb: float | None = None
    max_task_memory_gb: float | None = None
    custom_resources: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.cpus, bool) or self.cpus < 0:
            raise ValueError("cpus must be a non-negative number")
        if isinstance(self.gpus, bool) or self.gpus < 0:
            raise ValueError("gpus must be a non-negative number")
        if self.gpu_memory_gb is not None and (
            isinstance(self.gpu_memory_gb, bool) or self.gpu_memory_gb <= 0
        ):
            raise ValueError("gpu_memory_gb must be a positive number or null")
        if self.gpus > 0 and self.gpu_memory_gb is not None:
            raise ValueError("gpus and gpu_memory_gb are mutually exclusive")
        if self.max_task_memory_gb is not None and (
            isinstance(self.max_task_memory_gb, bool) or self.max_task_memory_gb <= 0
        ):
            raise ValueError("max_task_memory_gb must be a positive number or null")
        custom = self.custom_resources
        items = tuple(custom.items()) if isinstance(custom, Mapping) else tuple(custom)
        normalized: dict[str, float] = {}
        for name, amount in items:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("custom resource names must be non-empty strings")
            if name in {"CPU", "GPU", "memory", "object_store_memory"}:
                raise ValueError(f"custom resource {name!r} conflicts with a Ray built-in resource")
            if name in normalized:
                raise ValueError(f"custom resource {name!r} is duplicated")
            if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0:
                raise ValueError(f"custom resource {name!r} must request a positive number")
            normalized[name] = float(amount)
        object.__setattr__(self, "custom_resources", tuple(sorted(normalized.items())))


@dataclass(frozen=True, slots=True)
class PipelineStart:
    """Explicit seed passed to a source Stage during direct execution."""


@dataclass(frozen=True, slots=True)
class StageDescription:
    """Static execution address/resources; creating it never initializes a worker."""

    name: str
    resources: StageResources
    worker_setup_signature: tuple[bool, bool]


class Stage(ABC, Generic[InputTaskT, OutputTaskT]):
    """One backend-independent Task-to-Task processing boundary.

    A Stage processes one task at a time and may emit zero, one, or multiple
    output tasks. A tuple return value is reserved for deterministic fan-out,
    so a concrete Task type must not itself be a tuple. Distributed batching,
    retries, worker setup, and exception conversion belong to StageAdapter/
    Executor implementations rather than this contract.
    """

    CONFIGURATION_STAGE_NAME: ClassVar[str | None] = None
    dataset_plan_parallel_safe: ClassVar[bool] = False

    @classmethod
    def describe(
        cls,
        *,
        name: str,
        parameters: Mapping[str, Any],
        dataset_stages: tuple[StageDescription, ...] = (),
    ) -> tuple[StageDescription, ...]:
        """Describe a non-composite Stage without calling its constructor."""
        return (
            StageDescription(
                cls.CONFIGURATION_STAGE_NAME or name,
                cls.configuration_resources(parameters),
                (
                    bool(getattr(getattr(cls, "__component_declaration__", None), "runtime", None))
                    or cls.setup_on_node is not Stage.setup_on_node,
                    cls.setup is not Stage.setup,
                ),
            ),
        )

    @classmethod
    def configuration_resources(cls, parameters: Mapping[str, Any]) -> StageResources:
        return StageResources()

    def __init__(
        self,
        *,
        name: str,
        role: StageRole,
        resources: StageResources | None = None,
        batch_size: int = 1,
        is_resumable: bool = True,
        fusion_barrier: bool = False,
    ) -> None:
        if not name.strip():
            raise ValueError("stage name must not be empty")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.name = name
        self.role = role
        self.resources = resources or StageResources()
        self.batch_size = batch_size
        self.is_resumable = is_resumable
        if not isinstance(fusion_barrier, bool):
            raise TypeError("fusion_barrier must be a boolean")
        self.fusion_barrier = fusion_barrier
        self._dataset_media_publisher: Any | None = None
        self.work_scope_factories: tuple[Any, ...] = ()
        self._runtime_binding: StageRuntimeBinding | None = None
        self._prepared_runtime: PreparedStageRuntime | None = None
        self._runtime_state = "uninitialized"

    @property
    def worker_setup_signature(self) -> tuple[bool, bool]:
        return (
            self._runtime_binding is not None
            or bool(
                getattr(getattr(type(self), "__component_declaration__", None), "runtime", None)
            )
            or type(self).setup_on_node is not Stage.setup_on_node,
            type(self).setup is not Stage.setup,
        )

    def bind_runtime(self, binding: StageRuntimeBinding) -> None:
        if self._runtime_state != "uninitialized" or self._runtime_binding is not None:
            raise ContractError("Stage runtime may only be bound once before initialization")
        self._runtime_binding = binding
        self.fusion_barrier = True

    @property
    def runtime(self) -> PreparedStageRuntime:
        if self._prepared_runtime is None:
            raise ContractError("Stage model runtime is not prepared")
        return self._prepared_runtime

    @property
    def runtime_contract(self) -> dict[str, Any] | None:
        return None if self._runtime_binding is None else self._runtime_binding.identity

    def setup_on_node(self) -> None:
        """Perform optional worker-node setup before actor-local setup."""

    def setup(self) -> None:
        """Initialize actor-local state exactly once per worker actor."""

    @abstractmethod
    def process(self, task: InputTaskT) -> OutputTaskT | tuple[OutputTaskT, ...]:
        """Return one task, or a tuple of tasks for deterministic fan-out."""

    def process_batch(self, tasks: Iterable[InputTaskT]) -> tuple[OutputTaskT, ...]:
        """Apply ``process`` in order and flatten every tuple result as fan-out."""

        outputs: list[OutputTaskT] = []
        for task in tasks:
            result = self.process_task(task)
            if isinstance(result, tuple):
                outputs.extend(result)
            else:
                outputs.append(result)
        return tuple(outputs)

    def process_task(
        self, task: InputTaskT, *, process: Any = None
    ) -> OutputTaskT | tuple[OutputTaskT, ...]:
        """Framework invocation boundary shared by direct and adapted execution."""
        return self.process(task) if process is None else process(self, task)


class CompositeStage(Stage[InputTaskT, OutputTaskT], ABC):
    """A logical Stage that expands into concrete execution Stages."""

    @classmethod
    def describe(
        cls,
        *,
        name: str,
        parameters: Mapping[str, Any],
        dataset_stages: tuple[StageDescription, ...] = (),
    ) -> tuple[StageDescription, ...]:
        raise ContractError(f"composite stage {cls.__name__!r} must declare its static description")

    @abstractmethod
    def decompose(self) -> tuple[Stage[object, object], ...]:
        """Return non-composite Stages in execution order."""

    def process(self, task: InputTaskT) -> OutputTaskT | tuple[OutputTaskT, ...]:
        raise ContractError(f"composite stage {self.name!r} must be decomposed before execution")


def initialize_stage(stage: Stage[Any, Any]) -> None:
    """Preserve legacy hooks; prepare opt-in assets and load exactly once per instance."""
    binding = stage._runtime_binding
    if binding is None:
        declaration = getattr(type(stage), "__component_declaration__", None)
        if getattr(declaration, "runtime", None) is not None:
            raise ContractError(f"stage={stage.name}: declared runtime must be explicitly bound")
        stage.setup_on_node()
        stage.setup()
        return
    if stage._runtime_state == "ready":
        return
    if stage._runtime_state != "uninitialized":
        raise ContractError(f"stage={stage.name}: runtime is {stage._runtime_state}")
    stage._runtime_state = "initializing"
    started = time.monotonic()
    try:
        if binding.specification.identity(type(stage)) != binding.identity:
            raise ContractError("Stage implementation differs from frozen runtime identity")
        from recipe.common.model_assets.preparation import prepare_models

        stage._prepared_runtime = prepare_models(binding)
        stage.setup_on_node()
        stage.setup()
    except Exception as error:
        stage._runtime_state = "failed"
        raise ContractError(f"stage={stage.name}: model initialization failed: {error}") from error
    stage._runtime_state = "ready"
    logging.getLogger(__name__).info(
        "stage=%s worker_pid=%s model_runtime_ready initialization_seconds=%.3f",
        stage.name,
        os.getpid(),
        time.monotonic() - started,
    )
