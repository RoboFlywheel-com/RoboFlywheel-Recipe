"""Effective PlanStore location and recovery-scope contract."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from recipe.common.checkpoint._paths import normalize_local_checkpoint_path

PLAN_STORE_SCHEMA_VERSION = "2"
PLAN_STORE_CONTRACT_DIGEST = hashlib.sha256(
    b"roboflywheel.plan-store.v2:ordered-task-segments+dataset-seal+collection-seal+source-identity"
).hexdigest()


class PlanStoreScope(str, Enum):
    """Recovery visibility promised by the configured PlanStore path."""

    NODE_LOCAL = "node_local"
    CLUSTER_SHARED = "cluster_shared"


@dataclass(frozen=True, slots=True)
class PlanStoreConfig:
    """Resolved, credential-free PlanStore configuration for one Runtime."""

    scope: PlanStoreScope
    path: Path
    plan_memory_budget_bytes: int
    schema_version: str = field(default=PLAN_STORE_SCHEMA_VERSION, init=False)
    contract_digest: str = field(default=PLAN_STORE_CONTRACT_DIGEST, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.scope, PlanStoreScope):
            raise ValueError("plan_store.scope must be node_local or cluster_shared")
        if (
            not isinstance(self.plan_memory_budget_bytes, int)
            or isinstance(self.plan_memory_budget_bytes, bool)
            or self.plan_memory_budget_bytes < 0
        ):
            raise ValueError("plan_store.plan_memory_budget_bytes must be a non-negative integer")
        try:
            path = normalize_local_checkpoint_path(self.path).expanduser().resolve(strict=False)
        except ValueError as error:
            raise ValueError("plan_store.path must be a local or POSIX path") from error
        object.__setattr__(self, "path", path)

    def to_dict(self) -> dict[str, str | int]:
        return {
            "scope": self.scope.value,
            "path": str(self.path),
            "plan_memory_budget_bytes": self.plan_memory_budget_bytes,
            "schema_version": self.schema_version,
            "contract_digest": self.contract_digest,
        }
