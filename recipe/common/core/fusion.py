"""Conservative physical grouping for adjacent logical operator Stages."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from recipe.common.core.operator import Operator
from recipe.common.core.stage import Stage, StageResources, StageRole


@dataclass(frozen=True, slots=True)
class FusionDecision:
    left_stage_index: int
    right_stage_index: int
    fused: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "fused": self.fused,
            "left_stage_index": self.left_stage_index,
            "reason": self.reason,
            "right_stage_index": self.right_stage_index,
        }


@dataclass(frozen=True, slots=True)
class ExecutionGroup:
    index: int
    segment_index: int
    stage_indexes: tuple[int, ...]
    stages: tuple[Stage[Any, Any], ...] = field(repr=False, compare=False)
    planned_name: str | None = field(default=None, repr=False)
    ancestor_name: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.stages or len(self.stages) != len(self.stage_indexes):
            raise ValueError("execution group stages must match stage indexes")

    @property
    def name(self) -> str:
        return self.planned_name or (
            self.stages[0].name
            if len(self.stages) == 1
            else f"fusion[{'+'.join(s.name for s in self.stages)}]"
        )

    @property
    def resources(self) -> StageResources:
        return self.stages[0].resources

    @property
    def batch_size(self) -> int:
        return self.stages[0].batch_size

    @property
    def properties(self) -> object:
        return getattr(self.stages[0], "properties", None)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "segment_index": self.segment_index,
            "stage_indexes": list(self.stage_indexes),
            "stage_names": [stage.name for stage in self.stages],
        }


@dataclass(frozen=True, slots=True)
class PhysicalPlan:
    auto_fusion_enabled: bool
    groups: tuple[ExecutionGroup, ...]
    decisions: tuple[FusionDecision, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        payload = json.dumps(
            self.to_dict(include_fingerprint=False), separators=(",", ":"), sort_keys=True
        )
        object.__setattr__(self, "fingerprint", hashlib.sha256(payload.encode()).hexdigest())

    def to_dict(self, *, include_fingerprint: bool = True) -> dict[str, object]:
        result: dict[str, object] = {
            "auto_fusion_enabled": self.auto_fusion_enabled,
            "decisions": [decision.to_dict() for decision in self.decisions],
            "groups": [group.to_dict() for group in self.groups],
        }
        if include_fingerprint:
            result["fingerprint"] = self.fingerprint
        return result


def build_physical_plan(
    stages: tuple[Stage[Any, Any], ...],
    segment_stage_indexes: tuple[tuple[int, tuple[int, ...]], ...],
    *,
    enabled: bool,
) -> PhysicalPlan:
    segment_by_stage = {
        stage_index: segment_index
        for segment_index, indexes in segment_stage_indexes
        for stage_index in indexes
    }
    decisions: list[FusionDecision] = []
    decision_by_pair: dict[tuple[int, int], FusionDecision] = {}
    for left in range(len(stages) - 1):
        right = left + 1
        if segment_by_stage.get(left) != segment_by_stage.get(right):
            decision = FusionDecision(left, right, False, "segment_boundary")
        else:
            fused, reason = _can_fuse(stages[left], stages[right], enabled=enabled)
            decision = FusionDecision(left, right, fused, reason)
        decisions.append(decision)
        decision_by_pair[(left, right)] = decision

    groups: list[ExecutionGroup] = []
    for segment_index, indexes in segment_stage_indexes:
        current: list[int] = []
        for stage_index in indexes:
            if current and not decision_by_pair[(current[-1], stage_index)].fused:
                groups.append(_group(len(groups), segment_index, current, stages))
                current = []
            current.append(stage_index)
        if current:
            groups.append(_group(len(groups), segment_index, current, stages))
    return PhysicalPlan(enabled, tuple(groups), tuple(decisions))


def build_linear_groups(
    stages: tuple[Stage[Any, Any], ...], *, enabled: bool
) -> tuple[ExecutionGroup, ...]:
    return build_physical_plan(stages, ((0, tuple(range(len(stages)))),), enabled=enabled).groups


def slice_execution_groups(
    groups: tuple[ExecutionGroup, ...],
    *,
    start_stage_index: int,
    stop_stage_index: int,
) -> tuple[ExecutionGroup, ...]:
    """Select a contiguous logical Stage range without recomputing fusion.

    Resume may begin at a logical Stage inside an existing physical group. In
    that case the intersecting group is trimmed at the resume boundary; the
    remaining children stay fused exactly as recorded in the compiled plan.
    """

    if (
        not isinstance(start_stage_index, int)
        or isinstance(start_stage_index, bool)
        or not isinstance(stop_stage_index, int)
        or isinstance(stop_stage_index, bool)
        or start_stage_index < 0
        or stop_stage_index < start_stage_index
    ):
        raise ValueError("execution group slice must be a valid non-negative Stage range")

    selected: list[ExecutionGroup] = []
    for group in groups:
        children = tuple(
            (stage_index, stage)
            for stage_index, stage in zip(group.stage_indexes, group.stages, strict=True)
            if start_stage_index <= stage_index < stop_stage_index
        )
        if not children:
            continue
        stage_indexes, stages = zip(*children, strict=True)
        if stage_indexes == group.stage_indexes:
            selected.append(group)
            continue
        selected.append(
            ExecutionGroup(
                index=group.index,
                segment_index=group.segment_index,
                stage_indexes=stage_indexes,
                stages=stages,
                planned_name=group.name,
                ancestor_name=group.ancestor_name,
            )
        )
    return tuple(selected)


def _group(
    index: int, segment_index: int, indexes: list[int], stages: tuple[Stage[Any, Any], ...]
) -> ExecutionGroup:
    selected = tuple(stages[i] for i in indexes)
    return ExecutionGroup(index, segment_index, tuple(indexes), selected)


def _can_fuse(left: Stage[Any, Any], right: Stage[Any, Any], *, enabled: bool) -> tuple[bool, str]:
    if not enabled:
        return False, "auto_fusion_disabled"
    if not isinstance(left, Operator) or not isinstance(right, Operator):
        return False, "non_operator"
    if left.role is not StageRole.PROCESSOR or right.role is not StageRole.PROCESSOR:
        return False, "non_processor"
    if left.fusion_barrier or right.fusion_barrier:
        return False, "fusion_barrier"
    lp, rp = left.properties, right.properties
    if not lp.deterministic or not rp.deterministic:
        return False, "non_deterministic"
    if not lp.idempotent or not rp.idempotent:
        return False, "non_idempotent"
    if lp.has_side_effects or rp.has_side_effects:
        return False, "side_effects"
    if left.resources != right.resources:
        return False, "resources_mismatch"
    if left.batch_size != right.batch_size:
        return False, "batch_size_mismatch"
    if left.worker_setup_signature != right.worker_setup_signature:
        return False, "worker_lifecycle_mismatch"
    if lp.allows_retry != rp.allows_retry:
        return False, "retry_mismatch"
    if lp.allows_task_skip != rp.allows_task_skip:
        return False, "task_skip_mismatch"
    if left.is_resumable != right.is_resumable:
        return False, "resumability_mismatch"
    return True, "compatible"
