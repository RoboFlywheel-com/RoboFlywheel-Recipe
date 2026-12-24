from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.storage import (
    RUNTIME_PUBLICATION_STORE,
    CacheMode,
    PublicationMode,
    StorageConfigurationError,
    StorageProfile,
    apply_runtime_storage_overrides,
)


def _profile(tmp_path: Path) -> StorageProfile:
    return StorageProfile.from_dict(
        {
            "stores": {
                "dataset": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://example-bucket/input",
                    "credential_profile": "reader",
                    "options": {},
                }
            },
            "cache": {
                "local_root": str((tmp_path / "cache").resolve()),
                "scope": "node_local",
            },
            "datasets": [
                {
                    "source_root_uri": "oss://example-bucket/input",
                    "publish_root_uri": "oss://example-bucket/input",
                }
            ],
            "publication": {"mode": "sidecar"},
        }
    )


def test_runtime_overrides_select_local_publication(tmp_path: Path) -> None:
    publication_root = (tmp_path / "run" / "artifacts").resolve()

    profile = apply_runtime_storage_overrides(
        _profile(tmp_path),
        publication_mode=PublicationMode.UNIFIED,
        publication_root=publication_root,
    )

    assert profile.cache is not None
    assert profile.publication is not None
    assert profile.publication.mode is PublicationMode.UNIFIED
    assert profile.publication.store == RUNTIME_PUBLICATION_STORE
    assert profile.stores[RUNTIME_PUBLICATION_STORE].root_uri == publication_root.as_uri()
    assert profile.stores[RUNTIME_PUBLICATION_STORE].scope.value == "cluster_shared"


def test_cache_mode_override_preserves_configured_roots(tmp_path: Path) -> None:
    source = _profile(tmp_path)
    profile = apply_runtime_storage_overrides(source, cache_mode=CacheMode.REUSABLE)

    assert profile.cache is not None and source.cache is not None
    assert profile.cache.mode is CacheMode.REUSABLE
    assert profile.cache.local_root == source.cache.local_root
    assert source.cache.mode is CacheMode.RUN_SCOPED


def test_runtime_override_can_restore_sidecar_publication(tmp_path: Path) -> None:
    local_profile = apply_runtime_storage_overrides(
        _profile(tmp_path),
        publication_mode=PublicationMode.UNIFIED,
        publication_root=(tmp_path / "publication").resolve(),
    )

    profile = apply_runtime_storage_overrides(
        local_profile,
        publication_mode=PublicationMode.SIDECAR,
    )

    assert profile.publication is not None
    assert profile.publication.mode is PublicationMode.SIDECAR
    assert profile.publication.store is None


@pytest.mark.parametrize(
    "publication_root",
    [
        "relative/publication",
        "/absolute/path/string",
        "oss://bucket/publication",
        "file:///tmp/../publication",
    ],
)
def test_runtime_publication_root_requires_canonical_file_uri(
    tmp_path: Path,
    publication_root: str,
) -> None:
    with pytest.raises(StorageConfigurationError, match="canonical file:// URI"):
        apply_runtime_storage_overrides(
            _profile(tmp_path),
            publication_mode=PublicationMode.UNIFIED,
            publication_root=publication_root,
        )


def test_runtime_publication_root_rejects_relative_path(tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError, match="absolute canonical file:// URI"):
        apply_runtime_storage_overrides(
            _profile(tmp_path),
            publication_mode=PublicationMode.UNIFIED,
            publication_root=Path("relative/publication"),
        )


def test_runtime_publication_root_is_invalid_in_sidecar_mode(tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError, match="only valid in unified mode"):
        apply_runtime_storage_overrides(
            _profile(tmp_path),
            publication_mode=PublicationMode.SIDECAR,
            publication_root=(tmp_path / "publication").resolve().as_uri(),
        )


def test_unified_override_requires_deployment_store_or_runtime_root(tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError, match="publication.store or publication_root"):
        apply_runtime_storage_overrides(
            _profile(tmp_path),
            publication_mode=PublicationMode.UNIFIED,
        )
