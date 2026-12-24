"""Catalog contract errors raised before projection or publication."""

from recipe.common.core.errors import CuratorError, DataInvariantError


class CatalogSchemaError(CuratorError):
    """Raised when a Catalog schema or declaration is invalid."""


class CatalogProjectionError(DataInvariantError):
    """Raised when Governance rows cannot be projected into a valid Catalog."""


class CatalogPublicationError(CuratorError):
    """Raised when a verified Catalog bundle cannot be published durably."""
