"""Base contract for dataset aggregation stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from recipe.common.core.aggregation import DatasetAggregateTask
from recipe.common.core.errors import ContractError
from recipe.common.core.stage import Stage, StageRole


class DatasetAggregateStage(Stage[DatasetAggregateTask, DatasetAggregateTask], ABC):
    """Reduce one dataset's episode facts into a named JSON-compatible result."""

    def __init__(self, *, name: str) -> None:
        super().__init__(
            name=name,
            role=StageRole.PROCESSOR,
            is_resumable=True,
            fusion_barrier=True,
        )

    def process(self, task: DatasetAggregateTask) -> DatasetAggregateTask:
        result = self.aggregate(task)
        if not isinstance(result, Mapping):
            raise ContractError(f"aggregate stage {self.name!r} must return a mapping")
        return task.with_operator_result(self.name, dict(result))

    @abstractmethod
    def aggregate(self, task: DatasetAggregateTask) -> Mapping[str, Any]:
        raise NotImplementedError
