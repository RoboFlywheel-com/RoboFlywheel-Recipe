"""Multi-pass persistence and Pass 2 planning contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from recipe.govern.pipeline.multipass.candidate_graph import (
    CANDIDATE_GRAPH_ARTIFACT_KIND,
    CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME,
    CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION,
    CandidateEpisodeIdentity,
    CandidateGraphProvider,
    CandidateGraphReference,
    CandidatePairRecord,
    load_candidate_graph_manifest,
)
from recipe.govern.pipeline.multipass.converge import (
    CONVERGE_COMPLETION_SCHEMA_VERSION,
    CONVERGE_OPERATION_IDENTITY_SCHEMA_VERSION,
    ConvergeContract,
    ConvergeOp,
    ConvergeOperationIdentity,
    ConvergeRunResult,
    ConvergeRuntime,
    ConvergeSegmentCompletion,
)
from recipe.govern.pipeline.multipass.inline_provider import (
    INLINE_EVIDENCE_SCHEMA_VERSION,
    InlineEvidenceAttempt,
    InlineEvidenceCoverageReport,
    InlineEvidenceProvider,
    InlineEvidenceRecord,
    InlineEvidenceStore,
    ProviderCommitError,
    reconcile_inline_evidence_coverage,
    select_inline_evidence_attempts,
)
from recipe.govern.pipeline.multipass.inline_sink import (
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
    InlineEvidenceProjection,
    InlineEvidenceSink,
)
from recipe.govern.pipeline.multipass.models import (
    ControlShard,
    DecisionOutcome,
    DecisionRecord,
    DecisionsManifest,
    Pass2PlanManifest,
    Pass2PlanningError,
    Pass2PlanRecord,
)
from recipe.govern.pipeline.multipass.planner import (
    FrozenPlanIdentity,
    build_pass2_plan,
    compute_frozen_plan_identity,
    iter_frozen_episode_index,
)
from recipe.govern.pipeline.multipass.provider import (
    PROVIDER_MANIFEST_SCHEMA_VERSION,
    ConvergeInputProvider,
    ProviderCoverage,
    ProviderKind,
    ProviderManifest,
    ProviderShard,
    validate_provider_identity,
)
from recipe.govern.pipeline.multipass.storage import CommittedControlStore

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.external_provider import (
        CandidateGraphPass1Runner,
        ExternalProviderRunResult,
        ExternalProviderSegmentCompletion,
    )
    from recipe.govern.pipeline.multipass.pass1 import (
        InlineEvidencePass1Runner,
        Pass1RunResult,
        Pass1SegmentCompletion,
        Pass1TerminalError,
        compute_frozen_source_identity,
    )
    from recipe.govern.pipeline.multipass.runtime import (
        DatasetMultiPassResult,
        MultiPassRuntime,
        MultiPassRuntimeResult,
    )


def __getattr__(name: str) -> Any:
    if name in {
        "EXTERNAL_PROVIDER_COMPLETION_SCHEMA_VERSION",
        "CandidateGraphPass1Runner",
        "ExternalProviderRunResult",
        "ExternalProviderSegmentCompletion",
    }:
        from recipe.govern.pipeline.multipass import external_provider

        return getattr(external_provider, name)
    if name in {"MultiPassRuntime", "MultiPassRuntimeResult", "DatasetMultiPassResult"}:
        from recipe.govern.pipeline.multipass import runtime

        return getattr(runtime, name)
    if name in {
        "PASS1_COMPLETION_SCHEMA_VERSION",
        "InlineEvidencePass1Runner",
        "compute_frozen_source_identity",
        "Pass1RunResult",
        "Pass1SegmentCompletion",
        "Pass1TerminalError",
    }:
        from recipe.govern.pipeline.multipass import pass1

        return getattr(pass1, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DatasetMultiPassResult",
    "CANDIDATE_GRAPH_ARTIFACT_KIND",
    "CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME",
    "CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION",
    "CandidateEpisodeIdentity",
    "CandidateGraphPass1Runner",
    "CandidateGraphProvider",
    "CandidateGraphReference",
    "CandidatePairRecord",
    "EXTERNAL_PROVIDER_COMPLETION_SCHEMA_VERSION",
    "ExternalProviderRunResult",
    "ExternalProviderSegmentCompletion",
    "ConvergeContract",
    "CONVERGE_COMPLETION_SCHEMA_VERSION",
    "CONVERGE_OPERATION_IDENTITY_SCHEMA_VERSION",
    "ConvergeOp",
    "ConvergeOperationIdentity",
    "ConvergeRunResult",
    "ConvergeRuntime",
    "ConvergeSegmentCompletion",
    "PASS1_COMPLETION_SCHEMA_VERSION",
    "InlineEvidencePass1Runner",
    "Pass1RunResult",
    "Pass1SegmentCompletion",
    "Pass1TerminalError",
    "MultiPassRuntime",
    "MultiPassRuntimeResult",
    "INLINE_EVIDENCE_SCHEMA_VERSION",
    "InlineEvidenceSink",
    "InlineEvidenceProjection",
    "INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION",
    "INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME",
    "InlineEvidenceAttempt",
    "InlineEvidenceCoverageReport",
    "InlineEvidenceProvider",
    "InlineEvidenceRecord",
    "InlineEvidenceStore",
    "reconcile_inline_evidence_coverage",
    "select_inline_evidence_attempts",
    "ProviderCommitError",
    "PROVIDER_MANIFEST_SCHEMA_VERSION",
    "ConvergeInputProvider",
    "ProviderCoverage",
    "ProviderKind",
    "ProviderManifest",
    "ProviderShard",
    "load_candidate_graph_manifest",
    "validate_provider_identity",
    "CommittedControlStore",
    "ControlShard",
    "DecisionOutcome",
    "DecisionRecord",
    "DecisionsManifest",
    "FrozenPlanIdentity",
    "Pass2PlanManifest",
    "Pass2PlanRecord",
    "Pass2PlanningError",
    "build_pass2_plan",
    "compute_frozen_plan_identity",
    "compute_frozen_source_identity",
    "iter_frozen_episode_index",
]
