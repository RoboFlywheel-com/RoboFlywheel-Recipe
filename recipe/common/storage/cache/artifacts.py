"""Lazy exact-object materialization into a Dataset-scoped managed cache."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage.cache.immutable import (
    CompleteCacheObject,
    FrozenCacheObject,
    ImmutableCacheStore,
)
from recipe.common.storage.dataset import uri_relative_to
from recipe.common.storage.download import download_frozen_artifact
from recipe.common.storage.models import ArtifactRef
from recipe.common.storage.sources import DatasetSource


class ManifestlessDatasetArtifactFileStore:
    """Exact-object OSS cache with no manifest writes or automatic eviction."""

    def __init__(
        self,
        dataset_views: Mapping[str, Path],
    ) -> None:
        if not dataset_views:
            raise ValueError("dataset_views must be non-empty")
        self._views = dict(dataset_views)
        self._store = ImmutableCacheStore()

    def acquire(
        self,
        source_ref: ArtifactRef,
        *,
        source_store: DatasetSource,
    ) -> CompleteCacheObject:
        if source_ref.sha256 is None and source_ref.version is None:
            raise DataInvariantError("cache source requires frozen version or SHA-256")
        for dataset_uri, view_root in self._views.items():
            try:
                relative = uri_relative_to(source_ref.location.uri, dataset_uri)
            except ValueError:
                continue
            source = FrozenCacheObject(
                dataset_uri=dataset_uri,
                relative_key=relative,
                source_identity=_source_identity(source_ref),
                size_bytes=source_ref.size_bytes,
                expected_sha256=source_ref.sha256,
            )
            self._store.bind_dataset_view(dataset_uri, view_root)

            def download(path: Path) -> None:
                download_frozen_artifact(source_ref, source_store=source_store, target_path=path)

            return self._store.materialize(
                source,
                path_downloader=download,
            )
        raise DataInvariantError(
            f"artifact URI does not belong to a configured Dataset: {source_ref.location.uri}"
        )


def _source_identity(source_ref: ArtifactRef) -> str:
    # Verification strength may be refined after the first exact download. Cache
    # identity must remain stable when the same frozen provider version gains a
    # content checksum or moves from present_unverified to verified.
    exact_identity = (
        {"version": source_ref.version}
        if source_ref.version is not None
        else {"sha256": source_ref.sha256}
    )
    return canonical_digest(
        {
            "exact_identity": exact_identity,
            "size_bytes": source_ref.size_bytes,
            "uri": source_ref.location.uri,
        }
    )
