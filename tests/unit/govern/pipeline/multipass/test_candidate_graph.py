from __future__ import annotations

import hashlib
import json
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
    CANDIDATE_GRAPH_ARTIFACT_KIND,
    CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME,
    CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION,
    CandidateEpisodeIdentity,
    CandidateGraphProvider,
    CandidateGraphReference,
    CandidatePairRecord,
    ProviderCoverage,
    ProviderKind,
    ProviderManifest,
    ProviderShard,
)
from recipe.govern.pipeline.multipass.models import canonical_json_bytes


def _pair() -> CandidatePairRecord:
    return CandidatePairRecord(
        left=CandidateEpisodeIdentity("dataset-1", 0, "episode-0"),
        right=CandidateEpisodeIdentity("dataset-1", 1, "episode-1"),
        score=0.98,
    )


def _write_provider(tmp_path: Path) -> tuple[CandidateGraphReference, ProviderManifest, Path]:
    root = tmp_path / "external"
    root.mkdir()
    shard_path = root / "part-00000000.jsonl"
    payload = canonical_json_bytes(_pair().to_dict()) + b"\n"
    shard_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    artifact = ArtifactRef(
        location=StorageLocation(
            uri=shard_path.resolve().as_uri(),
            backend=StorageBackend.POSIX,
            scope=StorageScope.CLUSTER_SHARED,
            role=StorageRole.ARTIFACT,
        ),
        kind=CANDIDATE_GRAPH_ARTIFACT_KIND,
        size_bytes=len(payload),
        state=ArtifactState.COMMITTED,
        sha256=digest,
        version=digest,
    )
    manifest = ProviderManifest(
        run_id="external-build-1",
        segment="candidate-search",
        provider_kind=ProviderKind.CANDIDATE_GRAPH,
        provider_name="demo-candidate-builder",
        provider_version="1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        payload_schema_name=CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME,
        payload_schema_version=CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION,
        coverage=ProviderCoverage(
            expected_episode_count=2,
            covered_episode_count=2,
            missing_episode_count=0,
        ),
        shards=(
            ProviderShard(
                logical_shard_id="part-00000000",
                artifact=artifact,
                record_count=1,
            ),
        ),
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest.to_dict()) + b"\n")
    return (
        CandidateGraphReference(
            manifest_path=str(manifest_path),
            manifest_digest=manifest.manifest_digest,
        ),
        manifest,
        shard_path,
    )


def test_candidate_graph_provider_streams_verified_pairs_without_copying_payload(
    tmp_path: Path,
) -> None:
    reference, manifest, shard_path = _write_provider(tmp_path)

    provider = CandidateGraphProvider(reference)
    records = tuple(provider.iter_records(provider.manifest.shards[0]))

    assert provider.manifest == manifest
    assert records == (_pair().to_dict(),)
    assert shard_path.is_file()
    assert not (tmp_path / "run" / "segments" / "pass1" / "provider").exists()


def test_candidate_graph_provider_defers_shard_io_until_iteration(tmp_path: Path) -> None:
    reference, _, shard_path = _write_provider(tmp_path)
    provider = CandidateGraphProvider(reference)
    shard_path.unlink()

    with pytest.raises(DataInvariantError, match="failed to read candidate graph shard"):
        tuple(provider.iter_records(provider.manifest.shards[0]))


def test_candidate_graph_provider_detects_tampered_payload(tmp_path: Path) -> None:
    reference, _, shard_path = _write_provider(tmp_path)
    provider = CandidateGraphProvider(reference)
    shard_path.write_bytes(shard_path.read_bytes().replace(b"0.98", b"0.97"))

    with pytest.raises(DataInvariantError, match="digest mismatch"):
        tuple(provider.iter_records(provider.manifest.shards[0]))


def test_candidate_graph_reference_rejects_manifest_identity_mismatch(tmp_path: Path) -> None:
    reference, manifest, _ = _write_provider(tmp_path)
    wrong_digest = "f" * 64

    with pytest.raises(DataInvariantError, match="manifest_digest") as captured:
        CandidateGraphProvider(replace(reference, manifest_digest=wrong_digest))

    message = str(captured.value)
    assert f"manifest={manifest.manifest_digest!r}" in message
    assert f"reference={wrong_digest!r}" in message
    assert f"manifest_path={reference.manifest_path}" in message
    assert "Recovery:" in message


def test_candidate_pairs_require_canonical_distinct_endpoints_and_finite_score() -> None:
    episode = CandidateEpisodeIdentity("dataset-1", 0, "episode-0")
    later = CandidateEpisodeIdentity("dataset-1", 1, "episode-1")

    with pytest.raises(ValueError, match="canonical ascending"):
        CandidatePairRecord(left=later, right=episode, score=0.5)
    with pytest.raises(ValueError, match="canonical ascending"):
        CandidatePairRecord(left=episode, right=episode, score=0.5)
    with pytest.raises(ValueError, match="finite number"):
        CandidatePairRecord(left=episode, right=later, score=float("nan"))


def test_candidate_graph_manifest_rejects_wrong_kind(tmp_path: Path) -> None:
    reference, manifest, _ = _write_provider(tmp_path)
    changed = replace(manifest, provider_kind=ProviderKind.FEATURE_ARTIFACT, manifest_digest="")
    Path(reference.manifest_path).write_text(json.dumps(changed.to_dict()), encoding="utf-8")
    changed_reference = replace(reference, manifest_digest=changed.manifest_digest)

    with pytest.raises(DataInvariantError, match="provider_kind"):
        CandidateGraphProvider(changed_reference)
