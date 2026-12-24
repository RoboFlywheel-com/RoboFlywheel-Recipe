from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DataInvariantError
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.pipeline.multipass import (
    ConvergeInputProvider,
    ProviderCoverage,
    ProviderKind,
    ProviderManifest,
    ProviderShard,
    validate_provider_identity,
)


def _artifact(path: Path, *, sha256: str = "a" * 64) -> ArtifactRef:
    return ArtifactRef(
        location=StorageLocation(
            uri=path.resolve().as_uri(),
            backend=StorageBackend.POSIX,
            scope=StorageScope.CLUSTER_SHARED,
            role=StorageRole.ARTIFACT,
        ),
        kind="inline-evidence-jsonl",
        size_bytes=123,
        state=ArtifactState.COMMITTED,
        sha256=sha256,
        version="1",
    )


def _manifest(tmp_path: Path) -> ProviderManifest:
    return ProviderManifest(
        run_id="run-1",
        segment="pass1",
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        provider_name="inline-jsonl",
        provider_version="1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        payload_schema_name="demo-score",
        payload_schema_version="1",
        coverage=ProviderCoverage(
            expected_episode_count=2,
            covered_episode_count=2,
            missing_episode_count=0,
        ),
        shards=(
            ProviderShard(
                logical_shard_id="part-00000000",
                artifact=_artifact(tmp_path / "part-00000000.jsonl"),
                record_count=2,
            ),
        ),
    )


class _Provider:
    def __init__(self, manifest: ProviderManifest) -> None:
        self._manifest = manifest
        self.iterated = False

    @property
    def manifest(self) -> ProviderManifest:
        return self._manifest

    def iter_records(self, shard: ProviderShard) -> Iterator[Mapping[str, object]]:
        self.iterated = True
        yield {"logical_shard_id": shard.logical_shard_id}


def test_provider_manifest_round_trip_and_digest_are_deterministic(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)

    assert ProviderManifest.from_dict(manifest.to_dict()) == manifest
    assert manifest.record_count == 2
    assert manifest.referenced_size_bytes == 123
    assert len(manifest.manifest_digest) == 64


def test_provider_manifest_rejects_weak_and_duplicate_artifacts(tmp_path: Path) -> None:
    weak = replace(_artifact(tmp_path / "weak.jsonl"), state=ArtifactState.PRESENT_UNVERIFIED)
    with pytest.raises(ValueError, match="committed or verified"):
        ProviderShard(logical_shard_id="part-0", artifact=weak, record_count=1)

    shard = ProviderShard(
        logical_shard_id="part-0",
        artifact=_artifact(tmp_path / "same.jsonl"),
        record_count=1,
    )
    with pytest.raises(ValueError, match="duplicate logical_shard_id"):
        replace(_manifest(tmp_path), shards=(shard, shard))


def test_provider_coverage_distinguishes_payload_rows_from_episode_identity() -> None:
    graph_coverage = ProviderCoverage(
        expected_episode_count=10,
        covered_episode_count=10,
        missing_episode_count=0,
    )

    assert graph_coverage.is_complete is True
    assert graph_coverage.expected_episode_count == 10

    with pytest.raises(ValueError, match="must equal"):
        ProviderCoverage(
            expected_episode_count=10,
            covered_episode_count=8,
            missing_episode_count=1,
        )


def test_validate_provider_identity_fails_before_reading_payload(tmp_path: Path) -> None:
    provider = _Provider(_manifest(tmp_path))
    assert isinstance(provider, ConvergeInputProvider)

    with pytest.raises(DataInvariantError, match="source_fingerprint") as captured:
        validate_provider_identity(
            provider,
            source_fingerprint="changed",
            dataset_catalog_digest="catalog-digest",
            episode_index_manifest_digest="index-digest",
        )

    message = str(captured.value)
    assert "provider_manifest='source-fingerprint'" in message
    assert "current_reader='changed'" in message
    assert f"provider_manifest_digest={provider.manifest.manifest_digest!r}" in message
    assert "Recovery:" in message
    assert provider.iterated is False


def test_validate_provider_identity_enforces_strict_coverage(tmp_path: Path) -> None:
    incomplete = replace(
        _manifest(tmp_path),
        coverage=ProviderCoverage(
            expected_episode_count=2,
            covered_episode_count=1,
            missing_episode_count=1,
            duplicate_record_count=1,
        ),
        manifest_digest="",
    )
    provider = _Provider(incomplete)

    with pytest.raises(
        DataInvariantError,
        match=r"missing=1, duplicate=1, unknown=0, invalid=0",
    ):
        validate_provider_identity(
            provider,
            source_fingerprint="source-fingerprint",
            dataset_catalog_digest="catalog-digest",
            episode_index_manifest_digest="index-digest",
        )

    assert (
        validate_provider_identity(
            provider,
            source_fingerprint="source-fingerprint",
            dataset_catalog_digest="catalog-digest",
            episode_index_manifest_digest="index-digest",
            require_complete_coverage=False,
        )
        == incomplete
    )
