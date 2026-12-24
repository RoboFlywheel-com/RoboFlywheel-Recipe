"""Execution backend contracts."""

from recipe.executor.base import StageAdapter, StageBatchResult
from recipe.executor.flow_control import (
    ActorPoolMode,
    ActorPoolProfile,
    EffectiveStageFlow,
    RayDataExecutionProfile,
    RayDiagnosticsMode,
    StageFlowOverride,
    load_ray_data_execution_profile,
    resolve_effective_stage_flow,
)
from recipe.executor.memory import ExecutionMemoryProfile
from recipe.executor.oom import (
    OomCircuitBreakerError,
    OomEvidence,
    OomExecutionError,
    OomFlowAction,
    OomFlowController,
    OomFlowDecision,
    OomFlowState,
    extract_oom_evidence,
    is_out_of_memory_error,
)

__all__ = [
    "ActorPoolMode",
    "ActorPoolProfile",
    "EffectiveStageFlow",
    "ExecutionMemoryProfile",
    "OomCircuitBreakerError",
    "OomEvidence",
    "OomExecutionError",
    "OomFlowAction",
    "OomFlowController",
    "OomFlowDecision",
    "OomFlowState",
    "RayDataExecutionProfile",
    "RayDiagnosticsMode",
    "StageAdapter",
    "StageBatchResult",
    "StageFlowOverride",
    "extract_oom_evidence",
    "is_out_of_memory_error",
    "load_ray_data_execution_profile",
    "resolve_effective_stage_flow",
]
