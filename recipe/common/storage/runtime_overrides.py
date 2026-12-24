"""Runtime-only Deployment storage overrides shared by CLI and examples."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from recipe.common.storage.config import (
    CacheMode,
    PublicationMode,
    PublicationStorageProfile,
    StorageProfile,
    StoreProfile,
)
from recipe.common.storage.errors import StorageConfigurationError
from recipe.common.storage.models import StorageBackend, StorageScope, canonicalize_uri

RUNTIME_PUBLICATION_STORE = "run_publication"


def apply_runtime_storage_overrides(
    profile: StorageProfile,
    *,
    cache_mode: CacheMode | None = None,
    publication_mode: PublicationMode | None = None,
    publication_root: str | Path | None = None,
) -> StorageProfile:
    """Return a frozen profile with explicit per-invocation storage policy overrides."""

    if cache_mode is not None and profile.cache is None:
        raise StorageConfigurationError("cache_mode requires storage.cache in Deployment")
    publication = profile.publication
    annotation_formats = (
        ("parquet", "jsonl") if publication is None else publication.annotation_formats
    )
    effective_mode = (
        publication_mode
        if publication_mode is not None
        else PublicationMode.SIDECAR
        if publication is None
        else publication.mode
    )
    if publication_root is not None and effective_mode is not PublicationMode.UNIFIED:
        raise StorageConfigurationError("publication_root is only valid in unified mode")

    stores = dict(profile.stores)
    if effective_mode is PublicationMode.UNIFIED:
        if publication_root is not None:
            root_uri = _canonical_publication_root(publication_root)
            existing = stores.get(RUNTIME_PUBLICATION_STORE)
            expected = StoreProfile(
                provider="posix",
                root_uri=root_uri,
                scope=StorageScope.CLUSTER_SHARED,
                options={"create": True},
            )
            if existing is not None and existing != expected:
                raise StorageConfigurationError(
                    f"reserved runtime store {RUNTIME_PUBLICATION_STORE!r} "
                    "conflicts with deployment"
                )
            stores[RUNTIME_PUBLICATION_STORE] = expected
            publication = PublicationStorageProfile(
                mode=PublicationMode.UNIFIED,
                store=RUNTIME_PUBLICATION_STORE,
                governance_format=(
                    None if profile.publication is None else profile.publication.governance_format
                ),
                annotation_formats=annotation_formats,
            )
        elif publication is None or publication.mode is not PublicationMode.UNIFIED:
            raise StorageConfigurationError(
                "unified publication requires deployment publication.store or publication_root"
            )
    elif publication_mode is PublicationMode.SIDECAR:
        publication = PublicationStorageProfile(
            mode=PublicationMode.SIDECAR,
            governance_format=(
                None if profile.publication is None else profile.publication.governance_format
            ),
            annotation_formats=annotation_formats,
        )

    return replace(
        profile,
        stores=stores,
        publication=publication,
        cache=(
            None
            if profile.cache is None
            else replace(profile.cache, mode=cache_mode)
            if cache_mode is not None
            else profile.cache
        ),
    )


def _canonical_publication_root(value: str | Path) -> str:
    if isinstance(value, Path):
        if not value.is_absolute():
            raise StorageConfigurationError(
                "publication_root must be an absolute canonical file:// URI"
            )
        raw = value.resolve(strict=False).as_uri()
    else:
        raw = value
    if not isinstance(raw, str) or urlsplit(raw).scheme != "file":
        raise StorageConfigurationError(
            "publication_root must be an absolute canonical file:// URI"
        )
    try:
        canonical = canonicalize_uri(raw, backend=StorageBackend.POSIX)
    except (TypeError, ValueError) as error:
        raise StorageConfigurationError(
            "publication_root must be an absolute canonical file:// URI"
        ) from error
    if canonical != raw:
        raise StorageConfigurationError(
            "publication_root must be an absolute canonical file:// URI"
        )
    return canonical


__all__ = ["RUNTIME_PUBLICATION_STORE", "apply_runtime_storage_overrides"]
