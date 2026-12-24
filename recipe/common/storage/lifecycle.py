"""Thin lifecycle envelope shared by domain-specific cleanup planners."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from recipe.common.storage.outputs import (
    ExecutionPlacement,
    OutputKind,
    ResourceLifecycle,
    ResourceOwnership,
)


class CleanupTrigger(str, Enum):
    POST_WRITER = "post_writer"
    MANUAL = "manual"
    RECOVERY_RECONCILE = "recovery_reconcile"
    HIGH_WATERMARK = "high_watermark"
    ALLOCATION_PRESSURE = "allocation_pressure"


class CleanupOperationScope(str, Enum):
    """Physical extent authorized by one cleanup intent."""

    EXACT_KEYS = "exact_keys"
    MANAGED_PREFIX = "managed_prefix"
    CACHE_TREE = "cache_tree"


@dataclass(frozen=True, slots=True)
class CleanupIntent:
    """Auditable authorization envelope; domain planners retain deletion semantics."""

    resource_identity: str
    output_kind: OutputKind
    operation_scope: CleanupOperationScope
    ownership: ResourceOwnership
    lifecycle: ResourceLifecycle
    placement: ExecutionPlacement
    trigger: CleanupTrigger
    policy: str
    reason: str
    receipt_id: str

    def __post_init__(self) -> None:
        for name in ("resource_identity", "policy", "reason", "receipt_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.ownership is ResourceOwnership.EXTERNAL:
            raise ValueError("cleanup intent cannot authorize deletion of external data")

    @property
    def resource_id(self) -> str:
        """Compatibility alias for callers that only need the stable identity string."""

        return self.resource_identity

    def to_dict(self) -> dict[str, str]:
        return {
            "resource_identity": self.resource_identity,
            "output_kind": self.output_kind.value,
            "operation_scope": self.operation_scope.value,
            "ownership": self.ownership.value,
            "lifecycle": self.lifecycle.value,
            "placement": self.placement.value,
            "trigger": self.trigger.value,
            "policy": self.policy,
            "reason": self.reason,
            "receipt_id": self.receipt_id,
        }
