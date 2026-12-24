from __future__ import annotations

import json
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("scipy")

from recipe.common.core import ComponentRegistry
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterState
from recipe.executor.ray_data import ExecutionResult
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.aggregates import TrajectoryClusteringStage
from recipe.govern.stages.operators import EpisodeTaggingOperator, episode_tagging
from recipe.govern.stages.operators._video import SampledVideoFrames

_TAGGING_RESPONSE = json.dumps(
    {
        "action_tag": ["pick"],
        "env_tag": ["lab"],
        "object_tag": {
            "physical": ["rigid"],
            "functional": ["tool"],
            "difficulty": ["easy"],
        },
    }
)
_EMPTY_TAGGING_RESPONSE = json.dumps(
    {
        "action_tag": [],
        "env_tag": [],
        "object_tag": {
            "physical": [],
            "functional": [],
            "difficulty": [],
        },
    }
)


class _NoopCluster:
    state = ClusterState.NEW
    num_cpus: int | None = None
    object_store_memory_bytes: int | None = None
    state = ClusterState.NEW

    def __enter__(self) -> _NoopCluster:
        return self

    def __exit__(self, *_: object) -> None:
        return None


class _DirectExecutor:
    """Exercise the compiled stages without starting Ray for this integration test."""

    enable_auto_fusion = True
    ray_data_profile = SimpleNamespace(max_active_datasets=2, max_inflight_tasks=4)
    last_dataset_task_report = None

    def execute(
        self,
        plan: object,
        *,
        initial_tasks: Iterable[object],
        start_stage_index: int,
        end_stage_index: int | None = None,
        **_: object,
    ) -> ExecutionResult:
        pipeline = plan.pipeline
        stages = pipeline.stages[start_stage_index:end_stage_index]
        tasks = tuple(initial_tasks)
        for stage in stages:
            stage.setup_on_node()
            stage.setup()
            tasks = stage.process_batch(tasks)
        return ExecutionResult(outputs=tasks, failures=(), skipped=())

    def execute_task_stream(
        self,
        pipeline: Any,
        *,
        tasks: Iterable[object],
        terminal_event_consumer: Any,
        **_: object,
    ) -> ExecutionResult:
        count = 0
        for task in tasks:
            for item in pipeline.process((task,)):
                terminal_event_consumer(item)
                count += 1
        return ExecutionResult(outputs=(), failures=(), skipped=(), output_count=count)

    def execute_dataset_task_stream(
        self,
        plan: object,
        *,
        datasets: Iterable[tuple[str, Iterable[object]]],
        start_stage_index: int,
        terminal_event_consumer: Any,
        dataset_completion_consumer: Any,
        **_: object,
    ) -> ExecutionResult:
        output_count = 0
        for dataset_id, tasks in datasets:
            result = self.execute(
                plan,
                initial_tasks=tasks,
                start_stage_index=start_stage_index,
            )
            for item in result.outputs:
                terminal_event_consumer(item)
                output_count += 1
            dataset_completion_consumer(dataset_id)
        return ExecutionResult(
            outputs=(),
            failures=(),
            skipped=(),
            output_count=output_count,
            failure_count=0,
            skipped_count=0,
        )


class _FakeVLM:
    def __init__(self, response: str = _TAGGING_RESPONSE) -> None:
        self.response = response

    def call(self, messages: list[dict[str, Any]], **_: object) -> str:
        assert messages[0]["role"] == "system"
        return self.response


def _registry(
    artifact_store: PosixArtifactStore, *, tagging_response: str = _TAGGING_RESPONSE
) -> ComponentRegistry:
    registry = ComponentRegistry()
    for registration in create_builtin_registry().registrations():
        factory = registration.factory
        if registration.name == "episode_tagging":
            factory = partial(
                EpisodeTaggingOperator,
                media_accessor_factory=None,
                _client_factory=lambda **_: _FakeVLM(tagging_response),
            )
        elif registration.name == "trajectory_clustering":
            factory = partial(
                TrajectoryClusteringStage,
                artifact_store_factory=lambda: artifact_store,
                source_stores_factory=None,
            )
        registry.register(name=registration.name, kind=registration.kind, factory=factory)
    return registry


def _write_lerobot_dataset(root: Path, *, offset: float) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "total_episodes": 2,
        "total_frames": 4,
        "total_tasks": 1,
        "total_videos": 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": {
            "action": {"dtype": "float32", "shape": [8]},
            "observation.state": {"dtype": "float32", "shape": [1]},
            "observation.images.top_head": {"dtype": "video", "shape": [16, 16, 3]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "tasks": ["pick"], "length": 2}) + "\n"
            for index in range(2)
        ),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "pick"}) + "\n", encoding="utf-8"
    )
    for index in range(2):
        data_path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        trajectory = [
            [offset + index, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [offset + index + 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        ]
        pq.write_table(
            pa.table({"action": trajectory, "observation.state": [[0.0], [1.0]]}), data_path
        )
        video_path = (
            root / "videos/chunk-000/observation.images.top_head" / f"episode_{index:06d}.mp4"
        )
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.touch()


def _recipe_for(
    source_paths: tuple[Path, Path],
    *,
    writer: dict[str, object],
) -> GovernSpec:
    document = {
        "name": "dataset_aggregation_test",
        "reader": {
            "type": "lerobot",
            "paths": [str(path) for path in source_paths],
            "semantic_map": {},
            "validators": [],
            "max_episodes_per_task": 2,
        },
        "pipeline": [
            {
                "episode_tagging": {
                    "model": "test-model",
                    "base_url": "https://example.test/v1",
                },
                "outputs": {
                    "tags": [{"key": "episode_tagging_available"}],
                    "attributes": [
                        {"key": "episode_action_tag_count", "type": "int64"},
                        {"key": "episode_environment_tag_count", "type": "int64"},
                        {"key": "episode_object_tag_count", "type": "int64"},
                    ],
                },
            }
        ],
        "aggregate": [
            {
                "task_diversity": {},
                "outputs": {
                    "scores": [{"key": "task_diversity_duration_cv"}],
                    "tags": [
                        {"key": "task_diversity_evaluated"},
                        {"key": "task_diversity_passed"},
                        {"key": "task_diversity_underrepresented"},
                        {"key": "task_diversity_untagged"},
                    ],
                    "attributes": [{"key": "task_diversity_task_count", "type": "int64"}],
                },
            },
            {
                "trajectory_clustering": {
                    "arms": {
                        "right": {
                            "position_ref": {"field": "action", "start": 0, "end": 3},
                            "rotation_ref": {"field": "action", "start": 3, "end": 7},
                            "gripper_ref": {"field": "action", "start": 7, "end": 8},
                        }
                    }
                },
                "outputs": {
                    "scores": [{"key": "trajectory_distance_to_representative"}],
                    "tags": [
                        {"key": "trajectory_clustering_evaluated"},
                        {"key": "trajectory_clustering_skipped"},
                        {"key": "trajectory_clustered"},
                        {"key": "trajectory_cluster_representative"},
                    ],
                    "attributes": [{"key": "trajectory_cluster_id", "type": "string"}],
                },
            },
        ],
        "writer": writer,
    }
    return GovernSpec.from_dict(document)


def test_yaml_dataset_aggregation_pipeline_publishes_governance_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources_root = tmp_path / "sources"
    source_paths = (sources_root / "first", sources_root / "second")
    _write_lerobot_dataset(source_paths[0], offset=0.0)
    _write_lerobot_dataset(source_paths[1], offset=10.0)
    expected_source_uris = {path.resolve().as_uri() for path in source_paths}
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(4, (0, 1, 2, 3), (None,) * 4),
    )
    monkeypatch.setattr(
        episode_tagging,
        "_jpeg_data_url",
        lambda _frame: "data:image/jpeg;base64,AA==",
    )
    artifact_store = PosixArtifactStore(
        tmp_path / "fake-oss-artifacts",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    registry = _registry(artifact_store)

    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                sources_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    sidecar = Runtime(
        registry=registry,
        cluster_client=_NoopCluster(),
        executor=_DirectExecutor(),
        environment={"EC_RUN_DIR": str(tmp_path / "run-control")},
        stores=stores,
        governance_scratch_root=tmp_path / "governance-scratch",
    ).run(
        _recipe_for(source_paths, writer={"type": "governance_sidecar", "format": "jsonl"}),
        run_id="dataset-aggregation-sidecar",
    )

    assert {
        dataset.source_dataset_uri for dataset in sidecar.output.datasets
    } == expected_source_uris
    for dataset in sidecar.output.datasets:
        source = Path(dataset.source_dataset_uri.removeprefix("file://"))
        governance_path = source / (
            "meta/roboflywheel/governance/dataset-aggregation-sidecar.jsonl"
        )
        _, rows = read_governance_file(
            governance_path,
            storage_format=GovernanceFormat.JSONL,
        )
        assert len(rows) == 2
        assert dataset.artifact_ref.location.uri == governance_path.resolve().as_uri()
        for row in rows:
            outputs = row.output_mapping
            assert outputs["task_diversity_evaluated"] is True
            assert outputs["task_diversity_task_count"] == 1
            assert outputs["trajectory_clustering_evaluated"] is True
            assert outputs["trajectory_clustered"] is True
            assert isinstance(outputs["trajectory_cluster_id"], str)


def test_yaml_dataset_aggregation_pipeline_survives_empty_tagging_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources_root = tmp_path / "sources"
    source_paths = (sources_root / "first", sources_root / "second")
    _write_lerobot_dataset(source_paths[0], offset=0.0)
    _write_lerobot_dataset(source_paths[1], offset=10.0)
    monkeypatch.setattr(
        episode_tagging,
        "sample_uniform_rgb_frames",
        lambda *_args, **_kwargs: SampledVideoFrames(4, (0, 1, 2, 3), (None,) * 4),
    )
    monkeypatch.setattr(
        episode_tagging,
        "_jpeg_data_url",
        lambda _frame: "data:image/jpeg;base64,AA==",
    )
    artifact_store = PosixArtifactStore(
        tmp_path / "fake-oss-artifacts",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    registry = _registry(artifact_store, tagging_response=_EMPTY_TAGGING_RESPONSE)

    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                sources_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    sidecar = Runtime(
        registry=registry,
        cluster_client=_NoopCluster(),
        executor=_DirectExecutor(),
        environment={"EC_RUN_DIR": str(tmp_path / "run-control")},
        stores=stores,
        governance_scratch_root=tmp_path / "governance-scratch",
    ).run(
        _recipe_for(source_paths, writer={"type": "governance_sidecar", "format": "jsonl"}),
        run_id="dataset-aggregation-empty-tagging",
    )

    for dataset in sidecar.output.datasets:
        source = Path(dataset.source_dataset_uri.removeprefix("file://"))
        _, rows = read_governance_file(
            source / "meta/roboflywheel/governance/dataset-aggregation-empty-tagging.jsonl",
            storage_format=GovernanceFormat.JSONL,
        )
        assert len(rows) == 2
        for row in rows:
            outputs = row.output_mapping
            assert outputs["task_diversity_evaluated"] is True
            assert outputs["task_diversity_passed"] is False
            assert outputs["task_diversity_task_count"] == 0
            assert outputs["task_diversity_untagged"] is True
