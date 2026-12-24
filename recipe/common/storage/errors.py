"""Storage-specific failure categories."""

from recipe.common.core.errors import CuratorError, TransientIOError


class StorageError(CuratorError):
    """Base class for durable storage failures."""


class InvalidStorageLocationError(StorageError):
    """Raised when a URI or key escapes its configured store root."""


class StorageNotFoundError(StorageError, FileNotFoundError):
    """Raised when an exact storage key does not exist."""


class StoragePermissionError(StorageError, PermissionError):
    """Raised for authentication or authorization failures."""


class StorageDeletionProhibitedError(StorageError, PermissionError):
    """Raised when framework policy prohibits deleting a storage object."""


class StorageWriteProhibitedError(StorageError, PermissionError):
    """Raised when a write target falls outside the configured safe namespace."""


class RetryableStorageError(TransientIOError, StorageError):
    """Raised for throttling and explicitly retryable provider failures."""


class ArtifactConflictError(StorageError):
    """Raised when an immutable key already contains different bytes."""


class ControlRecordConflictError(StorageError):
    """Raised when a control-record compare-and-swap token is stale."""


class StoragePreconditionFailedError(StorageError):
    """Low-level provider precondition failure used to resolve write races."""


class UnsupportedStorageCapabilityError(StorageError):
    """Raised when a provider cannot uphold a required storage semantic."""


class StorageConfigurationError(StorageError, ValueError):
    """Raised when a deployment storage profile is invalid or incomplete."""
