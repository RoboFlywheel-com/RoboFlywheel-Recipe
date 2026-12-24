from __future__ import annotations

from collections.abc import Iterable

from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.evidence.identity import _normalize_digest, canonical_sha256
from recipe.common.observability.evidence.run_models import PlanIdentity, StageIdentity
from recipe.govern.pipeline.planning import ExecutionPlan


def build_plan_identity(
    plan: ExecutionPlan,
    *,
    execution_condition_digests: Iterable[str] = (),
) -> PlanIdentity:
    recipe_fingerprint = canonical_sha256(plan.recipe_snapshot)
    stages = tuple(
        StageIdentity(
            index=stage.index,
            name=sanitize_text(stage.name, limit=512),
            role=sanitize_text(stage.role, limit=128),
            component_kind=sanitize_text(stage.component_kind, limit=128),
            component_name=sanitize_text(stage.component_name, limit=512),
            component_implementation=sanitize_text(stage.component_implementation, limit=1024),
            configuration_digest=canonical_sha256(stage.component_parameters),
            cpus=stage.cpus,
            gpus=stage.gpus,
            max_task_memory_gb=stage.max_task_memory_gb,
            batch_size=stage.batch_size,
            resumable=stage.is_resumable,
            deterministic=stage.deterministic,
            idempotent=stage.idempotent,
            allows_retry=stage.allows_retry,
            allows_task_skip=stage.allows_task_skip,
        )
        for stage in plan.stages
    )
    return PlanIdentity(
        recipe_fingerprint=recipe_fingerprint,
        execution_plan_digest=_normalize_digest(plan.fingerprint),
        physical_plan_digest=_normalize_digest(plan.physical_plan.fingerprint),
        stages=stages,
        execution_condition_digests=tuple(
            sorted({_normalize_digest(value) for value in execution_condition_digests})
        ),
    )
