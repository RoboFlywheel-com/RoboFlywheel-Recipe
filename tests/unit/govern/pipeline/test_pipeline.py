from typing import Any

import pytest

from recipe.common.core import ContractError
from recipe.common.core.stage import CompositeStage, PipelineStart, Stage, StageRole
from recipe.govern.pipeline import Pipeline


class SourceStage(Stage[PipelineStart, int]):
    def __init__(self) -> None:
        super().__init__(name="source", role=StageRole.SOURCE)

    def process(self, task: PipelineStart) -> tuple[int, ...]:
        return (1, 2)


class IncrementStage(Stage[int, int]):
    def __init__(self) -> None:
        super().__init__(name="increment", role=StageRole.PROCESSOR)

    def process(self, task: int) -> int:
        return task + 1


class SinkStage(Stage[int, str]):
    def __init__(self) -> None:
        super().__init__(name="sink", role=StageRole.SINK)

    def process(self, task: int) -> str:
        return str(task)


class CompositeReader(CompositeStage[PipelineStart, int]):
    def __init__(self) -> None:
        super().__init__(name="reader", role=StageRole.SOURCE)

    def decompose(self) -> tuple[Stage[object, object], ...]:
        return (SourceStage(), IncrementStage())  # type: ignore[return-value]


class GenericStage(Stage[Any, Any]):
    def __init__(self, name: str, role: StageRole) -> None:
        super().__init__(name=name, role=role)

    def process(self, task: Any) -> Any:
        return task


def test_stage_tuple_results_are_reserved_for_deterministic_fan_out() -> None:
    assert SourceStage().process_batch([PipelineStart()]) == (1, 2)


def test_pipeline_decomposes_reader_and_runs_stage_chain_directly() -> None:
    pipeline = Pipeline.from_stages([CompositeReader(), SinkStage()], name="test")

    result = pipeline.process([PipelineStart()])

    assert [stage.name for stage in pipeline.stages] == ["source", "increment", "sink"]
    assert pipeline.decomposition == {"reader": ("source", "increment")}
    assert result == ("2", "3")


def test_pipeline_requires_explicit_source_and_sink_roles() -> None:
    with pytest.raises(ContractError, match="exactly one source"):
        Pipeline.from_stages(
            [GenericStage("processor", StageRole.PROCESSOR), SinkStage()],
            name="missing-source",
        )

    with pytest.raises(ContractError, match="source Stage must be first"):
        Pipeline.from_stages(
            [IncrementStage(), SourceStage(), SinkStage()],
            name="misordered-source",
        )


def test_composite_stage_cannot_execute_without_pipeline_decomposition() -> None:
    with pytest.raises(ContractError, match="must be decomposed"):
        CompositeReader().process(PipelineStart())
