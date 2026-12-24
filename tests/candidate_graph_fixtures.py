"""Test-only builders for external CandidateGraph provider protocol coverage."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from recipe.common.core import ComponentKind, ComponentRegistry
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
    CandidateGraphReference,
    CandidatePairRecord,
    ConvergeContract,
    ConvergeInputProvider,
    DecisionRecord,
    ProviderCoverage,
    ProviderKind,
    ProviderManifest,
    ProviderShard,
    compute_frozen_source_identity,
)
from recipe.govern.pipeline.multipass.models import canonical_json_bytes
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from tests.lerobot_test_data import write_lerobot_dataset


class CandidateGraphFixtureConverge:
    """Contract-only Converge used to compile external-provider unit fixtures."""

    contract = ConvergeContract(
        provider_kind=ProviderKind.CANDIDATE_GRAPH,
        payload_schema_name=CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME,
        payload_schema_version=CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION,
        partitioning="provider_shard",
        max_working_set_bytes=1024 * 1024,
    )

    def __init__(self, *, threshold: float) -> None:
        self.threshold = float(threshold)

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        raise AssertionError("the external-provider fixture Converge must not execute")


def create_candidate_graph_fixture_registry() -> ComponentRegistry:
    registry = create_builtin_registry()
    registry.register(
        name="candidate_graph_fixture_converge",
        kind=ComponentKind.CONVERGE_OP,
        factory=CandidateGraphFixtureConverge,
    )
    return registry


def candidate_graph_recipe_mapping(
    *,
    output_path: Path,
    source_path: Path,
    reference: CandidateGraphReference | None = None,
) -> dict[str, Any]:
    del output_path
    provider = (
        reference.to_dict()
        if reference is not None
        else {
            "type": "candidate_graph",
            "manifest_path": "/tmp/candidate-graph-fixture-placeholder.json",
            "manifest_digest": "0" * 64,
            "payload_schema_name": CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME,
            "payload_schema_version": CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION,
        }
    )
    return {
        "name": "candidate_graph_fixture",
        "reader": {
            "type": "lerobot",
            "paths": [str(source_path)],
            "semantic_map": {},
            "validators": [],
            "max_episodes_per_task": 1,
            "max_frames_per_task": None,
        },
        "pipeline": [
            {
                "converge": {
                    "op": "candidate_graph_fixture_converge",
                    "provider": provider,
                    "threshold": 0.9,
                }
            }
        ],
        "writer": {
            "type": "governance_sidecar",
            "format": "parquet",
        },
    }


def prepare_external_candidate_graph(
    tmp_path: Path,
) -> tuple[GovernSpec, ComponentRegistry, CandidateGraphReference]:
    registry = create_candidate_graph_fixture_registry()
    source = tmp_path / "source"
    write_lerobot_dataset(source)
    template = GovernSpec.from_dict(
        candidate_graph_recipe_mapping(output_path=tmp_path / "output", source_path=source)
    )
    components = template.bind(registry)
    if not isinstance(components.reader, LeRobotReader):
        raise TypeError("candidate graph fixture requires LeRobotReader")

    frozen_plan = components.reader.freeze_task_plan()
    source_fingerprint, identity = compute_frozen_source_identity(frozen_plan)
    episodes = tuple(
        CandidateEpisodeIdentity(
            dataset_id=manifest.dataset_id,
            source_order=ref.source_ref.source_order,
            episode_uid=ref.episode_uid,
        )
        for manifest in frozen_plan.manifests
        for task in frozen_plan.iter_dataset_tasks(manifest)
        for ref in task.episode_refs
    )
    if len(episodes) != 2:
        raise ValueError("candidate graph fixture requires exactly two Episodes")

    reference = write_candidate_graph_fixture(
        tmp_path / "external-candidate-graph",
        pair=CandidatePairRecord(left=min(episodes), right=max(episodes), score=0.98),
        source_fingerprint=source_fingerprint,
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        expected_episode_count=identity.total_count,
    )
    recipe = GovernSpec.from_dict(
        candidate_graph_recipe_mapping(
            output_path=tmp_path / "output",
            source_path=source,
            reference=reference,
        )
    )
    return recipe, registry, reference


def write_candidate_graph_fixture(
    root: Path,
    *,
    pair: CandidatePairRecord,
    source_fingerprint: str,
    dataset_catalog_digest: str,
    episode_index_manifest_digest: str,
    expected_episode_count: int,
) -> CandidateGraphReference:
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    shard_path = root / "part-00000000.jsonl"
    payload = canonical_json_bytes(pair.to_dict()) + b"\n"
    shard_path.write_bytes(payload)
    payload_digest = hashlib.sha256(payload).hexdigest()
    artifact = ArtifactRef(
        location=StorageLocation(
            uri=shard_path.as_uri(),
            backend=StorageBackend.POSIX,
            scope=StorageScope.CLUSTER_SHARED,
            role=StorageRole.ARTIFACT,
        ),
        kind=CANDIDATE_GRAPH_ARTIFACT_KIND,
        size_bytes=len(payload),
        state=ArtifactState.COMMITTED,
        sha256=payload_digest,
        version=payload_digest,
    )
    manifest = ProviderManifest(
        run_id="external-candidate-build",
        segment="candidate-search",
        provider_kind=ProviderKind.CANDIDATE_GRAPH,
        provider_name="candidate-graph-fixture",
        provider_version="1",
        source_fingerprint=source_fingerprint,
        dataset_catalog_digest=dataset_catalog_digest,
        episode_index_manifest_digest=episode_index_manifest_digest,
        payload_schema_name=CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME,
        payload_schema_version=CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION,
        coverage=ProviderCoverage(
            expected_episode_count=expected_episode_count,
            covered_episode_count=expected_episode_count,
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
    return CandidateGraphReference(
        manifest_path=str(manifest_path),
        manifest_digest=manifest.manifest_digest,
    )
