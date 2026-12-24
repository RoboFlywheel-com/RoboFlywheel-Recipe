"""Pipeline-final global dedup declaration for committed video embeddings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from recipe.common.core.aggregation import DatasetAggregateTask
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.spec import PipelineOutputDeclaration, PipelineOutputs
from recipe.govern.stages.aggregates.base import DatasetAggregateStage


@component(name="embedding_dedup", kind=ComponentKind.AGGREGATE)
class EmbeddingDedupStage(DatasetAggregateStage):
    """Declare exact global FAISS dedup; the Governance Writer owns finalization."""

    GOVERNANCE_OUTPUTS = PipelineOutputs(
        attributes=tuple(
            PipelineOutputDeclaration(key=key, physical_name=key, physical_type=kind)
            for key, kind in (
                ("embedding_dedup_is_duplicate", GovernanceOutputType.BOOL),
                ("embedding_dedup_threshold", GovernanceOutputType.FLOAT64),
                ("embedding_duplicate_of_dataset_uri", GovernanceOutputType.STRING),
                ("embedding_duplicate_of_episode_uid", GovernanceOutputType.STRING),
                ("embedding_duplicate_of_run_id", GovernanceOutputType.STRING),
                ("embedding_duplicate_stream", GovernanceOutputType.STRING),
            )
        ),
        scores=(
            PipelineOutputDeclaration(
                key="embedding_duplicate_similarity", physical_name="embedding_duplicate_similarity"
            ),
        ),
        tags=tuple(
            PipelineOutputDeclaration(key=key, physical_name=key)
            for key in (
                "embedding_dedup_evaluated",
                "embedding_dedup_embedding_missing",
                "embedding_dedup_unique",
                "embedding_duplicate",
            )
        ),
    )

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, object], outputs: PipelineOutputs
    ) -> None:
        del parameters
        if outputs.is_empty:
            return
        # Writer finalization applies the complete canonical dedup patch.
        for kind in ("attributes", "scores", "tags"):
            expected = {item.key for item in getattr(EmbeddingDedupStage.GOVERNANCE_OUTPUTS, kind)}
            if {item.key for item in getattr(outputs, kind)} != expected:
                raise ValueError("embedding_dedup requires its complete governance output set")

    @staticmethod
    def validate_configuration(*, threshold: float = 0.98) -> None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 < float(threshold) <= 1
        ):
            raise ValueError("threshold must be a finite number in (0, 1]")

    def __init__(self, *, threshold: float = 0.98) -> None:
        EmbeddingDedupStage.validate_configuration(threshold=threshold)
        super().__init__(name="embedding_dedup")
        self.threshold = float(threshold)

    def aggregate(self, task: DatasetAggregateTask) -> Mapping[str, Any]:
        return {
            "success": True,
            "scope": "global",
            "threshold": self.threshold,
            "episode_count": len(task.episodes),
        }
