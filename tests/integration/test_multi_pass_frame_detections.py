"""Conditional quality publication and completed recovery through the public Runtime."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from tests.lerobot_test_data import write_lerobot_dataset
from tests.multipass_fixtures import DEFAULT_RECIPE, create_executable_multi_pass_registry

from recipe.common.core import DataInvariantError
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterClient, ClusterState
from recipe.govern.governance import read_governance_file
from recipe.govern.governance.frame_detections import load_frame_index, read_frame_block
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.ray


def _quality_entries():
    return [
        {
            "action_trajectory_quality": {},
            "requires": ["pipeline.0.demo_signature"],
            "outputs": {
                "scores": [
                    "action_smoothness_score",
                    "action_path_efficiency_score",
                    "action_collision_score",
                    "action_joint_stability_score",
                    "action_gripper_consistency_score",
                    "action_actuator_saturation_score",
                    "action_sudden_change_score",
                    "action_trend_alignment_score",
                    "action_extreme_value_score",
                    "action_static_score",
                    "action_quality_score",
                ],
                "tags": [
                    "action_trajectory_evaluated",
                    "action_trajectory_passed",
                    "action_collision_detected",
                    "action_sudden_change_detected",
                    "action_extreme_value_detected",
                    "action_static_detected",
                ],
                "attributes": [
                    {"key": "action_quality_frame_count", "type": "int64"},
                    {"key": "action_quality_dimension_count", "type": "int64"},
                    {"key": "action_extreme_value_scope", "type": "string"},
                ],
            },
        },
        {
            "video_quality": {"sample_frame_interval": 1},
            "when": {
                "field": {
                    "stage": "pipeline.2.action_trajectory_quality",
                    "kind": "score",
                    "key": "action_quality_score",
                },
                "range": {"min": 0, "max": 1},
            },
            "outputs": {
                "scores": [
                    "video_blur_score",
                    "video_exposure_score",
                    "video_low_contrast_score",
                    "video_frozen_frame_score",
                    "video_dropped_frame_score",
                    "video_corrupted_frame_score",
                    "video_multiview_sync_offset_seconds",
                ],
                "tags": [
                    "video_quality_evaluated",
                    "video_quality_passed",
                    "video_quality_failed",
                    "video_blur_detected",
                    "video_exposure_detected",
                    "video_low_contrast_detected",
                    "video_frozen_frame_detected",
                    "video_dropped_frame_detected",
                    "video_corrupted_frame_detected",
                ],
                "attributes": [{"key": "video_quality_stream_count", "type": "int64"}],
            },
        },
    ]


@pytest.mark.parametrize("module_address,threshold", [(None, 0.0), ("govern.conditional", 0.9)])
def test_conditional_quality_keeps_artifacts_and_task_counts_on_completed_resume(
    tmp_path: Path,
    module_address: str | None,
    threshold: float,
) -> None:
    sources = [tmp_path / "input/a", tmp_path / "input/b"]
    for source in sources:
        write_lerobot_dataset(source, episode_count=2, frames_per_episode=10, video_key="camera")
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"].update(paths=[str(path) for path in sources], max_episodes_per_task=2)
    document["pipeline"][1]["converge"]["threshold"] = threshold
    document["pipeline"][2:] = _quality_entries()
    spec = replace(GovernSpec.from_dict(document), module_address=module_address)
    artifact_store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    stores = StoreSet({"workspace": artifact_store})
    environment = {"EC_RUN_DIR": str(tmp_path), "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints")}

    def run():
        cluster = ClusterClient(num_cpus=2)
        result = Runtime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            environment=environment,
            stores=stores,
            governance_scratch_root=tmp_path / "governance-scratch",
        ).run(spec, run_id="conditional-quality")
        return result, cluster

    first, _ = run()
    assert first.output.total_episodes == 4
    assert first.execution.output_count == 2  # Task count; each Task contains two Episodes.
    assert sum(item.pass2.processed_episodes for item in first.dataset_results) == 4
    assert len(first.output.datasets) == 2
    identities = []
    artifacts = []
    for dataset in first.output.datasets:
        reference = dataset.frame_detection_index_ref
        assert reference is not None
        identities.append(reference.identity)
        root = Path(unquote(urlsplit(dataset.source_dataset_uri).path))
        index = load_frame_index(artifact_store, dataset.source_dataset_uri, first.run_id)
        records = tuple(
            record
            for block in index["blocks"]
            for record in read_frame_block(block, artifact_store, dataset.source_dataset_uri)
        )
        assert len(records) == 2
        for record in records:
            if record["source_order"] == 0 or threshold == 0.0:
                assert record["action"]["status"] == 1
                assert record["streams"]["camera"]["status"] == 1
            else:
                assert record["action"]["status"] == 0
                assert record["streams"] == {}
        _, governance = read_governance_file(
            Path(unquote(urlsplit(dataset.artifact_ref.location.uri).path)),
            storage_format=dataset.storage_format,
        )
        prefix = f"{module_address}/" if module_address else ""
        for episode in governance:
            facts = {record.stage_name: record.outcome.value for record in episode.records}
            expected = (
                "passed" if episode.source_ref.source_order == 0 or threshold == 0.0 else "skipped"
            )
            assert facts[f"{prefix}pipeline.2.action_trajectory_quality"] == expected
            assert facts[f"{prefix}pipeline.3.video_quality"] == expected
        artifacts.extend(
            (Path(unquote(urlsplit(reference.location.uri).path)), root / index["blocks"][0]["key"])
        )
    for completion in (tmp_path / "runs").glob("*/datasets/*/dataset-completion.json"):
        assert "frame_detection_index_ref" not in json.dumps(
            json.loads(completion.read_bytes())["output_summary"]
        )
    repeated, cluster = run()
    assert cluster.state is ClusterState.NEW
    assert repeated.execution.output_count == 0
    assert sum(item.pass2.processed_episodes for item in repeated.dataset_results) == 0
    assert sum(item.pass2.restored_episodes for item in repeated.dataset_results) == 4
    assert [
        dataset.frame_detection_index_ref.identity for dataset in repeated.output.datasets
    ] == identities
    for path in artifacts:
        original = path.read_bytes()
        try:
            path.unlink()
            with pytest.raises(DataInvariantError, match="completed Dataset auxiliary artifacts"):
                run()
            path.write_bytes(b"x" * len(original))
            with pytest.raises(DataInvariantError, match="completed Dataset auxiliary artifacts"):
                run()
        finally:
            path.write_bytes(original)
    final, _ = run()
    assert final.execution.output_count == 0
