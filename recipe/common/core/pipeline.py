"""Backend-independent Pipeline construction and direct execution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from recipe.common.core.errors import ContractError
from recipe.common.core.stage import CompositeStage, Stage, StageRole


@dataclass(frozen=True, slots=True)
class Pipeline:
    """A validated, ordered chain of concrete Stages.

    Composite Stages are expanded when the Pipeline is constructed. Source and
    sink roles must be declared explicitly; the framework never infers roles
    from list positions.
    """

    name: str
    stages: tuple[Stage[Any, Any], ...]
    decomposition: dict[str, tuple[str, ...]] = field(init=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("pipeline name must not be empty")
        if not self.stages:
            raise ContractError("pipeline must contain at least one Stage")

        execution_stages, decomposition = _decompose(self.stages)
        _validate_roles(execution_stages)
        object.__setattr__(self, "stages", execution_stages)
        object.__setattr__(self, "decomposition", decomposition)

    @classmethod
    def from_stages(
        cls,
        stages: Iterable[Stage[Any, Any]],
        *,
        name: str,
    ) -> Pipeline:
        return cls(name=name, stages=tuple(stages))

    def process(self, initial_tasks: Iterable[object]) -> tuple[object, ...]:
        """Execute the Stage chain directly without an execution backend.

        This method exists for contract tests and debugging. Production
        scheduling, retries, and resource admission are delegated to an
        Executor in later milestones.
        """

        tasks = tuple(initial_tasks)
        for stage in self.stages:
            tasks = stage.process_batch(tasks)
        return tasks


def _decompose(
    stages: tuple[Stage[Any, Any], ...],
) -> tuple[tuple[Stage[Any, Any], ...], dict[str, tuple[str, ...]]]:
    execution_stages: list[Stage[Any, Any]] = []
    decomposition: dict[str, tuple[str, ...]] = {}

    for stage in stages:
        if not isinstance(stage, CompositeStage):
            execution_stages.append(stage)
            continue

        children = stage.decompose()
        if not children:
            raise ContractError(f"composite stage {stage.name!r} produced no execution Stages")
        if any(isinstance(child, CompositeStage) for child in children):
            raise ContractError(
                f"composite stage {stage.name!r} must not decompose into another CompositeStage"
            )
        names = tuple(child.name for child in children)
        if len(names) != len(set(names)):
            raise ContractError(f"composite stage {stage.name!r} produced duplicate Stage names")
        decomposition[stage.name] = names
        execution_stages.extend(children)

    return tuple(execution_stages), decomposition


def _validate_roles(stages: tuple[Stage[Any, Any], ...]) -> None:
    sources = [stage for stage in stages if stage.role is StageRole.SOURCE]
    sinks = [stage for stage in stages if stage.role is StageRole.SINK]
    if len(sources) != 1:
        raise ContractError(f"pipeline must contain exactly one source Stage, got {len(sources)}")
    if len(sinks) != 1:
        raise ContractError(f"pipeline must contain exactly one sink Stage, got {len(sinks)}")
    if stages[0].role is not StageRole.SOURCE:
        raise ContractError("the source Stage must be first in the execution chain")
    if stages[-1].role is not StageRole.SINK:
        raise ContractError("the sink Stage must be last in the execution chain")
    if any(stage.role is not StageRole.PROCESSOR for stage in stages[1:-1]):
        raise ContractError("only processor Stages may appear between source and sink")
