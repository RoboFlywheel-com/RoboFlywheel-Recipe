"""Managed Dataset cache public API (ADR 0047)."""

from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.common.storage.cache.immutable import FrozenCacheObject, ImmutableCacheStore
from recipe.common.storage.cache.types import CacheError

__all__ = [
    "CacheError",
    "FrozenCacheObject",
    "ImmutableCacheStore",
    "ManifestlessDatasetArtifactFileStore",
]
