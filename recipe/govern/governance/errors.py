"""Governance Sidecar failure categories."""

from recipe.common.core.errors import DataInvariantError


class GovernanceSchemaError(DataInvariantError):
    """Raised when a Governance row or Parquet file violates the frozen schema."""


class GovernanceCoverageError(DataInvariantError):
    """Raised when Governance rows do not exactly cover a dataset plan."""


class GovernancePublicationConflict(DataInvariantError):
    """Raised when one run_id has conflicting Governance physical formats."""


class GovernanceVerificationError(DataInvariantError):
    """Raised when a published Governance Sidecar fails integrity verification."""
