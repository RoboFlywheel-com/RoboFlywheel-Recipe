"""The executable plan view shared by business modules and execution backends."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from recipe.common.core.errors import FailurePolicy
from recipe.common.core.fusion import PhysicalPlan
from recipe.common.core.pipeline import Pipeline


@runtime_checkable
class ExecutablePlan(Protocol):
    @property
    def pipeline(self) -> Pipeline: ...
    @property
    def physical_plan(self) -> PhysicalPlan: ...
    @property
    def failure_policy(self) -> FailurePolicy: ...
    @property
    def is_multi_pass(self) -> bool: ...
