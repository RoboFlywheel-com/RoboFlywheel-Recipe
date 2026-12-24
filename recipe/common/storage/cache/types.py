"""Stable errors shared by Dataset cache implementations."""

from __future__ import annotations

from recipe.common.storage.errors import StorageError


class CacheError(StorageError):
    """Base failure for managed Dataset cache operations."""
