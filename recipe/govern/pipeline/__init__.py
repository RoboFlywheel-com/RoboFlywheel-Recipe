"""Pipeline construction, planning, and Task-stream contracts."""

from recipe.common.core.fusion import ExecutionGroup, FusionDecision, PhysicalPlan
from recipe.common.core.pipeline import Pipeline
from recipe.govern.pipeline.planning import (
    ConvergeSegment,
    ExecutionPlan,
    ExecutionSegment,
    PipelineSegment,
    StageSpec,
    compile_execution_plan,
)
from recipe.govern.pipeline.planning_capacity import (
    DEFAULT_SAMPLE_EPISODE_LIMIT,
    DEFAULT_SCRATCH_HEADROOM_RATIO,
    PLANNING_EXECUTION_SCHEMA_VERSION,
    PLANNING_PREFLIGHT_SCHEMA_VERSION,
    PlanningCapacityError,
    PlanningCapacityGuard,
    PlanningExecutionCapacityReport,
    PlanningPreflightReport,
    PlanningRuntimeCapacityError,
    PlanningStorageAccounting,
    run_planning_preflight,
)
from recipe.govern.pipeline.task_plan_store import (
    TASK_PLAN_SCHEMA_VERSION,
    CollectionTaskSeal,
    DatasetTaskSeal,
    TaskPlanInput,
    TaskPlanPreparation,
    TaskPlanSource,
    TaskPlanStore,
    TaskSegment,
)

__all__ = [
    "CollectionTaskSeal",
    "ConvergeSegment",
    "DEFAULT_SAMPLE_EPISODE_LIMIT",
    "DEFAULT_SCRATCH_HEADROOM_RATIO",
    "DatasetTaskSeal",
    "ExecutionGroup",
    "ExecutionPlan",
    "ExecutionSegment",
    "FusionDecision",
    "PLANNING_EXECUTION_SCHEMA_VERSION",
    "PLANNING_PREFLIGHT_SCHEMA_VERSION",
    "PhysicalPlan",
    "Pipeline",
    "PipelineSegment",
    "PlanningCapacityError",
    "PlanningCapacityGuard",
    "PlanningExecutionCapacityReport",
    "PlanningPreflightReport",
    "PlanningRuntimeCapacityError",
    "PlanningStorageAccounting",
    "TaskPlanPreparation",
    "StageSpec",
    "TASK_PLAN_SCHEMA_VERSION",
    "TaskPlanInput",
    "TaskPlanSource",
    "TaskPlanStore",
    "TaskSegment",
    "compile_execution_plan",
    "run_planning_preflight",
]
