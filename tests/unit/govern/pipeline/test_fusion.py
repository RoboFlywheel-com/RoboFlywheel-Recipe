from __future__ import annotations

from typing import Any

import pytest

from recipe.common.core.fusion import PhysicalPlan, build_physical_plan, slice_execution_groups
from recipe.common.core.tasks import EpisodeTask
from recipe.govern.stages import Stage, StageResources, StageRole
from recipe.govern.stages.operators import Operator, OperatorProperties


class FusionProbeOperator(Operator):
    def __init__(
        self,
        name: str,
        *,
        deterministic: bool = True,
        idempotent: bool = True,
        has_side_effects: bool = False,
        allows_retry: bool = True,
        allows_task_skip: bool = False,
        resources: StageResources | None = None,
        batch_size: int = 1,
        is_resumable: bool = True,
        fusion_barrier: bool = False,
    ) -> None:
        super().__init__(
            name=name,
            properties=OperatorProperties(
                deterministic=deterministic,
                idempotent=idempotent,
                has_side_effects=has_side_effects,
                allows_retry=allows_retry,
                allows_task_skip=allows_task_skip,
            ),
            resources=resources,
            batch_size=batch_size,
            is_resumable=is_resumable,
            fusion_barrier=fusion_barrier,
        )

    def process_episode(self, episode: Any) -> None:
        del episode


class SetupFusionProbeOperator(FusionProbeOperator):
    def setup(self) -> None:
        pass


class PlainProcessor(Stage[EpisodeTask, EpisodeTask]):
    def __init__(self, name: str) -> None:
        super().__init__(name=name, role=StageRole.PROCESSOR)

    def process(self, task: EpisodeTask) -> EpisodeTask:
        return task


def _decision_reason(
    left: Stage[Any, Any],
    right: Stage[Any, Any],
    *,
    enabled: bool = True,
) -> str:
    plan = build_physical_plan((left, right), ((0, (0, 1)),), enabled=enabled)
    return plan.decisions[0].reason


@pytest.mark.parametrize(
    ("left", "right", "reason"),
    [
        (PlainProcessor("left"), FusionProbeOperator("right"), "non_operator"),
        (
            FusionProbeOperator("left", fusion_barrier=True),
            FusionProbeOperator("right"),
            "fusion_barrier",
        ),
        (
            FusionProbeOperator("left", deterministic=False),
            FusionProbeOperator("right"),
            "non_deterministic",
        ),
        (
            FusionProbeOperator("left", idempotent=False, allows_retry=False),
            FusionProbeOperator("right"),
            "non_idempotent",
        ),
        (
            FusionProbeOperator("left", has_side_effects=True),
            FusionProbeOperator("right"),
            "side_effects",
        ),
        (
            FusionProbeOperator("left", resources=StageResources(cpus=2)),
            FusionProbeOperator("right"),
            "resources_mismatch",
        ),
        (
            FusionProbeOperator("left", batch_size=2),
            FusionProbeOperator("right"),
            "batch_size_mismatch",
        ),
        (
            SetupFusionProbeOperator("left"),
            FusionProbeOperator("right"),
            "worker_lifecycle_mismatch",
        ),
        (
            FusionProbeOperator("left", allows_retry=False),
            FusionProbeOperator("right"),
            "retry_mismatch",
        ),
        (
            FusionProbeOperator("left", allows_task_skip=True),
            FusionProbeOperator("right"),
            "task_skip_mismatch",
        ),
        (
            FusionProbeOperator("left", is_resumable=False),
            FusionProbeOperator("right"),
            "resumability_mismatch",
        ),
    ],
)
def test_conservative_auto_fusion_rejects_incompatible_neighbors(
    left: Stage[Any, Any],
    right: Stage[Any, Any],
    reason: str,
) -> None:
    assert _decision_reason(left, right) == reason


def test_auto_fusion_rejects_non_processor_and_global_disable() -> None:
    left = FusionProbeOperator("left")
    left.role = StageRole.SOURCE

    assert _decision_reason(left, FusionProbeOperator("right")) == "non_processor"
    assert (
        _decision_reason(
            FusionProbeOperator("left"),
            FusionProbeOperator("right"),
            enabled=False,
        )
        == "auto_fusion_disabled"
    )


def test_physical_plan_does_not_fuse_across_segment_boundary() -> None:
    plan = build_physical_plan(
        (FusionProbeOperator("left"), FusionProbeOperator("right")),
        ((0, (0,)), (2, (1,))),
        enabled=True,
    )

    assert [group.stage_indexes for group in plan.groups] == [(0,), (1,)]
    assert plan.decisions[0].reason == "segment_boundary"


def test_physical_plan_fingerprint_is_stable_and_tracks_barriers_and_switch() -> None:
    def build(*, barrier: bool = False, enabled: bool = True) -> PhysicalPlan:
        return build_physical_plan(
            (
                FusionProbeOperator("left"),
                FusionProbeOperator("right", fusion_barrier=barrier),
            ),
            ((0, (0, 1)),),
            enabled=enabled,
        )

    first = build()
    second = build()
    barrier = build(barrier=True)
    disabled = build(enabled=False)

    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != barrier.fingerprint
    assert first.fingerprint != disabled.fingerprint


def test_resume_slice_trims_intersecting_group_without_replanning() -> None:
    plan = build_physical_plan(
        tuple(FusionProbeOperator(f"op-{index}") for index in range(3)),
        ((0, (0, 1, 2)),),
        enabled=True,
    )

    groups = slice_execution_groups(
        plan.groups,
        start_stage_index=1,
        stop_stage_index=3,
    )

    assert [group.stage_indexes for group in groups] == [(1, 2)]
    assert [stage.name for stage in groups[0].stages] == ["op-1", "op-2"]
    assert groups[0].name == "fusion[op-0+op-1+op-2]"
    assert plan.groups[0].stage_indexes == (0, 1, 2)
    assert plan.groups[0].to_dict()["name"] == groups[0].to_dict()["name"]

    single_child = slice_execution_groups(
        plan.groups,
        start_stage_index=2,
        stop_stage_index=3,
    )
    assert single_child[0].stage_indexes == (2,)
    assert single_child[0].name == "fusion[op-0+op-1+op-2]"
