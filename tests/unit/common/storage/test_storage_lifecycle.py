from __future__ import annotations

import pytest

from recipe.common.storage import (
    CleanupIntent,
    CleanupOperationScope,
    CleanupTrigger,
    ExecutionPlacement,
    OutputKind,
    ResourceLifecycle,
    ResourceOwnership,
)


def test_cleanup_intent_never_authorizes_external_data() -> None:
    with pytest.raises(ValueError, match="external"):
        CleanupIntent(
            resource_identity="dataset",
            output_kind=OutputKind.GOVERNANCE,
            operation_scope=CleanupOperationScope.MANAGED_PREFIX,
            ownership=ResourceOwnership.EXTERNAL,
            lifecycle=ResourceLifecycle.DURABLE,
            placement=ExecutionPlacement.DRIVER,
            trigger=CleanupTrigger.MANUAL,
            policy="manual",
            reason="requested",
            receipt_id="receipt",
        )
