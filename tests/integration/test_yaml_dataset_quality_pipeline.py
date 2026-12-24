from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import yaml
from tests.collection_fixtures import load_operator_fixture
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset
from tests.sparse_lerobot_fixtures import write_sparse_dataset

from recipe.common.core import ComponentRegistry
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterClient
from recipe.govern.execution import RunRequest, run_govern
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.governance.frame_detections import load_frame_index, read_frame_hit
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.writers import GovernanceFinalizationSession

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


@pytest.mark.ray
def test_finalized_checkpoint_reads_frame_indexes_from_materialized_datasets(
    tmp_path: Path,
) -> None:
    sources = tmp_path / "sources"
    for name in ("first", "second"):
        write_sparse_dataset(sources / name, (0,))
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        yaml.safe_dump(deployment_document(tmp_path / "workspace", source=sources.as_uri()))
    )
    example = yaml.safe_load(Path(str(load_operator_fixture())).read_text())
    quality = next(
        stage
        for stage in example["govern"]["operators"]["pipeline"]
        if "action_trajectory_quality" in stage
    )
    recipe = GovernSpec.from_dict(
        {
            "name": "quality-with-materialization",
            "reader": {"type": "lerobot", "paths": [str(sources)]},
            "pipeline": [
                quality,
                {
                    "action_transform": {
                        "fields": {
                            "action": {
                                "inputs": [{"field": "action", "indices": [0]}],
                                "components": [{"name": "x", "unit": "m"}],
                            }
                        }
                    }
                },
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )
    request = RunRequest(
        recipe=recipe, deployment=deployment, run_id="quality-with-materialization"
    )
    first = run_govern(request).output
    assert len(first.dataset_publications) == 2
    for dataset, publication in zip(first.datasets, first.dataset_publications, strict=True):
        assert publication.dataset_status == "complete"
        assert dataset.frame_detection_index_ref is not None
        assert dataset.frame_detection_index_ref.location.uri.startswith(
            publication.dataset_root_uri + "/meta/"
        )

    restored = run_govern(request).output
    assert restored.total_episodes == first.total_episodes == 2
    for dataset, original in zip(restored.datasets, first.datasets, strict=True):
        index = dataset.frame_detection_index_ref
        published = original.frame_detection_index_ref
        assert index is not None and published is not None
        assert index.location == published.location
        assert index.identity == published.identity


def _write_dataset(root: Path) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 2,
        "total_frames": 6,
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
            "action.raw": {"dtype": "float32", "shape": [2]},
            "observation.raw_state": {"dtype": "float32", "shape": [2]},
            "observation.images.cam": {"dtype": "video", "shape": [8, 8, 3]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    episodes = [{"episode_index": index, "tasks": ["test"], "length": 3} for index in range(2)]
    (meta / "episodes.jsonl").write_text(
        "".join(f"{json.dumps(episode)}\n" for episode in episodes),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'test'})}\n",
        encoding="utf-8",
    )
    for index in range(2):
        data_path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "action.raw": [[10.0, 0.0], [20.0, 1.0], [30.0, 2.0]],
                    "observation.raw_state": [[5.0, 0.0], [6.0, 1.0], [7.0, 2.0]],
                }
            ),
            data_path,
        )
        video_path = root / f"videos/chunk-000/observation.images.cam/episode_{index:06d}.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.touch()


def _registry_with_fake_llm(
    marker: Path, artifact_store: PosixArtifactStore, *, response: str | None = None
) -> ComponentRegistry:
    class FakeClient:
        def call(
            self,
            messages: list[dict[str, str]],
            **parameters: object,
        ) -> str:
            assert [message["role"] for message in messages] == ["system", "user"]
            assert parameters["model"] == "qwen3.8-max"
            previous = marker.read_text(encoding="utf-8") if marker.exists() else ""
            marker.write_text(previous + "call\n", encoding="utf-8")
            if response is not None:
                return response
            return (
                '{"ee_pose": [{"side": "right", '
                '"rotation_type": "axis_angle", "rotation_order": "xyz", '
                '"rotation_confidence": "high", '
                '"action": [{"pair_id": "arm", "data": '
                '[{"col_idx": 0, "shape": [2], "col_arr_idx": [1, 2]}]}], '
                '"observation": [{"pair_id": "arm", "data": '
                '[{"col_idx": 1, "col_arr_idx": [1, 2]}]}]}], '
                '"gripper": [], "hands": [], "arm_joint": [], "head": {}, "waist": {}, '
                '"mobile_base": {}, "mano": [], "others": [], '
                '"main_video_view": [{"key_name": "observation.images.cam", "side": "front", '
                '"type": "image", "distort": "common", "camera_extrinsics": null, '
                '"camera_intrinsics": null, '
                '"undistorted_from": null}], "wrist_video_view": [], "other_video_view": []}'
            )

    def factory(**_: object) -> FakeClient:
        return FakeClient()

    registry = ComponentRegistry()
    for registration in create_builtin_registry(
        artifact_store_factory=lambda: artifact_store
    ).registrations():
        component_factory = registration.factory
        if registration.name == "dataset_semantic_parsing":
            component_factory = partial(
                component_factory,
                _client_factory=factory,
                dataset_root_resolver=None,
                dataset_artifact_loader=None,
            )
        registry.register(
            name=registration.name,
            kind=registration.kind,
            factory=component_factory,
        )
    return registry


@pytest.mark.ray
def test_invalid_dataset_semantics_are_reported_without_stopping_other_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("EC_RUN_DIR", str(tmp_path / "run-control"))
    monkeypatch.setenv("EC_CHECKPOINT_DIR", str(tmp_path / "checkpoint"))
    sources = [tmp_path / "source-a", tmp_path / "source-b"]
    for source in sources:
        _write_dataset(source)
    invalid_info_path = sources[0] / "meta/info.json"
    invalid_info = json.loads(invalid_info_path.read_text())
    invalid_info["features"]["action.raw"]["shape"] = [3]
    invalid_info_path.write_text(json.dumps(invalid_info))
    for episode_index in range(2):
        path = sources[0] / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        table = pq.read_table(path)
        table = table.set_column(0, "action.raw", pa.array([[1.0, 2.0, 3.0]] * table.num_rows))
        pq.write_table(table, path)
    spec = GovernSpec.from_dict(
        {
            "name": "semantic-skip",
            "reader": {
                "type": "lerobot",
                "paths": [str(source) for source in sources],
                "dataset_pipeline": [
                    {
                        "dataset_semantic_parsing": {
                            "model": "qwen3.8-max",
                            "base_url": "https://llm.example/v1",
                            "max_validation_attempts": 1,
                        },
                        "outputs": {
                            "tags": ["dataset_semantics_available"],
                            "attributes": [
                                {"key": "dataset_semantic_group_count", "type": "int64"}
                            ],
                        },
                    }
                ],
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar", "format": "jsonl"},
        }
    )
    artifact_store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    result = spec.run(
        registry=_registry_with_fake_llm(tmp_path / "llm-calls.txt", artifact_store),
        cluster_client=ClusterClient(num_cpus=2),
        stores=StoreSet({"datasets": artifact_store}),
        governance_scratch_root=tmp_path / "governance-scratch",
        run_id="semantic-skip-test",
    )

    assert result.output.total_episodes == 2
    assert not (sources[0] / "meta/roboflywheel").exists()
    _, episodes = read_governance_file(
        sources[1] / "meta/roboflywheel/governance/semantic-skip-test.jsonl",
        storage_format=GovernanceFormat.JSONL,
    )
    assert len(episodes) == 2
    assert all(row.output_mapping["dataset_semantics_available"] is True for row in episodes)
    assert (
        sources[1] / "meta/roboflywheel/semantic-parsing/semantic-skip-test/schema.json"
    ).is_file()
    skip_report = json.loads(
        (tmp_path / "run-control/runs/semantic-skip-test/dataset-plan-skips.json").read_text()
    )
    assert skip_report["skipped_dataset_count"] == 1
    assert skip_report["skipped_datasets"][0]["dataset_uri"] == sources[0].as_uri()


@pytest.mark.parametrize("storage_format", (GovernanceFormat.JSONL, GovernanceFormat.PARQUET))
@pytest.mark.ray
def test_yaml_dataset_quality_pipeline_runs_once_and_persists_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage_format: GovernanceFormat,
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("EC_RUN_DIR", str(tmp_path / "run-control"))
    monkeypatch.setenv("EC_CHECKPOINT_DIR", str(tmp_path / "checkpoint"))
    sources = [tmp_path / name for name in ("lerobot_pusht", "lerobot_sample_dataset")]
    marker = tmp_path / "llm-calls.txt"
    for source in sources:
        _write_dataset(source)
    recipe = GovernSpec.from_dict(
        {
            "name": "dataset-quality",
            "reader": {
                "type": "lerobot",
                "paths": [str(source) for source in sources],
                "semantic_map": {
                    "action.raw": "action",
                    "observation.raw_state": "observation.state",
                    "observation.images.cam": "observation.images.cam",
                },
                "dataset_pipeline": [
                    {
                        "dataset_format_validation": {"is_ego": False},
                        "outputs": {
                            "tags": ["dataset_format_valid"],
                            "attributes": [
                                {"key": "dataset_format_issue_count", "type": "int64"},
                                {"key": "dataset_episode_count", "type": "int64"},
                                {"key": "dataset_task_count", "type": "int64"},
                                {"key": "dataset_video_stream_count", "type": "int64"},
                            ],
                        },
                    },
                    {
                        "dataset_semantic_parsing": {
                            "model": "qwen3.8-max",
                            "base_url": "https://llm.example/v1",
                        },
                        "outputs": {
                            "tags": ["dataset_semantics_available"],
                            "attributes": [
                                {"key": "dataset_semantic_group_count", "type": "int64"}
                            ],
                        },
                    },
                    {
                        "action_trajectory_statistics": {},
                        "outputs": {
                            "tags": ["dataset_action_statistics_available"],
                            "attributes": [
                                {
                                    "key": "dataset_action_statistics_episode_count",
                                    "type": "int64",
                                },
                                {
                                    "key": "dataset_action_statistics_frame_count",
                                    "type": "int64",
                                },
                            ],
                        },
                    },
                ],
            },
            "pipeline": [
                {
                    "action_trajectory_quality": {},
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
                }
            ],
            "writer": {
                "type": "governance_sidecar",
                "format": storage_format.value,
            },
        }
    )
    recipe = replace(recipe, module_address="govern.operators")

    artifact_store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    result = recipe.run(
        registry=_registry_with_fake_llm(marker, artifact_store),
        cluster_client=ClusterClient(num_cpus=2),
        stores=StoreSet({"datasets": artifact_store}),
        governance_scratch_root=tmp_path / "governance-scratch",
        run_id="dataset-quality-test",
    )

    assert result.output.total_episodes == 4
    assert marker.read_text(encoding="utf-8").splitlines() == ["call", "call"]
    schemas = {}
    for source in sources:
        path = source / "meta/roboflywheel/semantic-parsing/dataset-quality-test/schema.json"
        schema = json.loads(path.read_text())
        assert schema["ee_pose"][0]["action"][0]["data"][0] == {
            "col_idx": 0,
            "col_name": "action.raw",
            "shape": [2],
            "col_arr_idx": [1, 2],
        }
        assert schema["main_video_view"][0]["key_name"] == "observation.images.cam"
        assert not (source / "meta/schema.json").exists()
        schemas[path] = path.read_bytes()
    checkpoint_summary = json.loads(
        (tmp_path / "checkpoint" / "dataset-quality-test" / "run.json").read_text()
    )["output_summary"]
    assert "frame_detection_index_ref" not in json.dumps(checkpoint_summary)
    repeated = recipe.run(
        registry=_registry_with_fake_llm(marker, artifact_store),
        cluster_client=ClusterClient(num_cpus=2),
        stores=StoreSet({"datasets": artifact_store}),
        governance_scratch_root=tmp_path / "governance-scratch",
        run_id="dataset-quality-test",
    )
    assert marker.read_text(encoding="utf-8").splitlines() == ["call", "call"]
    assert all(path.read_bytes() == payload for path, payload in schemas.items())
    assert [item.frame_detection_index_ref.identity for item in repeated.output.datasets] == [
        item.frame_detection_index_ref.identity for item in result.output.datasets
    ]
    for source in sources:
        index = load_frame_index(artifact_store, source.resolve().as_uri(), "dataset-quality-test")
        assert index["expected_episode_count"] == 2
        assert len(index["blocks"]) == 1
        _, episode_governance = read_governance_file(
            source / f"meta/roboflywheel/governance/dataset-quality-test.{storage_format.value}",
            storage_format=storage_format,
        )
        assert len(episode_governance) == 2
        for record in episode_governance:
            assert not record.artifact_refs
            assert (
                read_frame_hit(
                    index,
                    record.episode_uid,
                    None,
                    0,
                    "action.sudden_change",
                    artifact_store,
                    source.resolve().as_uri(),
                )
                is False
            )
            assert read_frame_hit(
                index,
                record.episode_uid,
                None,
                2,
                "action.extreme_value",
                artifact_store,
                source.resolve().as_uri(),
            ) in {True, False}
            outputs = record.output_mapping
            assert outputs["dataset_format_valid"] is True
            assert outputs["dataset_semantics_available"] is True
            assert outputs["dataset_semantic_group_count"] == 2
            assert outputs["dataset_action_statistics_available"] is True
            assert outputs["dataset_action_statistics_episode_count"] == 2
            assert outputs["dataset_action_statistics_frame_count"] == 6
            assert outputs["action_trajectory_evaluated"] is True
            assert outputs["action_extreme_value_scope"] == "dataset"
            assert outputs["action_path_efficiency_score"] == pytest.approx(1.0)


@pytest.mark.ray
def test_frame_bitmap_resume_restores_committed_task_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("EC_RUN_DIR", str(tmp_path / "run-control"))
    monkeypatch.setenv("EC_CHECKPOINT_DIR", str(tmp_path / "checkpoint"))
    sources = [tmp_path / "source-a", tmp_path / "source-b"]
    frame_count = 200
    spike_frame = 100
    trajectory = pa.table(
        {
            "action": [[5.0 if frame == spike_frame else 0.0] for frame in range(frame_count)],
            "observation.state": [[0.0] for _ in range(frame_count)],
        }
    )
    for source in sources:
        write_lerobot_dataset(source, frames_per_episode=frame_count)
        for episode in (source / "data").glob("chunk-*/episode_*.parquet"):
            pq.write_table(trajectory, episode)
    recipe = GovernSpec.from_dict(
        {
            "name": "frame-bitmap-resume",
            "reader": {
                "type": "lerobot",
                "paths": [str(source) for source in sources],
            },
            "pipeline": [
                {
                    "action_trajectory_quality": {},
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
                }
            ],
            "writer": {"type": "governance_sidecar", "format": "parquet"},
        }
    )
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    stores = StoreSet({"datasets": store})
    run_id = "frame-bitmap-resume"

    def interrupt(_self: GovernanceFinalizationSession) -> None:
        raise RuntimeError("interrupt after Task checkpoint commits")

    with monkeypatch.context() as seed:
        seed.setattr(
            GovernanceFinalizationSession, "_admit_dataset_publications", lambda self: None
        )
        seed.setattr(GovernanceFinalizationSession, "poll_dataset_publication", lambda *args: True)
        seed.setattr(GovernanceFinalizationSession, "finish", interrupt)
        with pytest.raises(RuntimeError, match="interrupt after Task checkpoint commits"):
            recipe.run(
                cluster_client=ClusterClient(num_cpus=2),
                stores=stores,
                governance_scratch_root=tmp_path / "governance-scratch",
                run_id=run_id,
            )

    result = recipe.run(
        cluster_client=ClusterClient(num_cpus=2),
        stores=stores,
        governance_scratch_root=tmp_path / "governance-scratch",
        run_id=run_id,
    )
    assert result.resume is not None
    assert result.resume.restored_episodes == 4
    assert result.resume.processed_episodes == 0
    for source in sources:
        index = load_frame_index(store, source.resolve().as_uri(), run_id)
        assert index["expected_episode_count"] == 2
        _, rows = read_governance_file(
            source / f"meta/roboflywheel/governance/{run_id}.parquet",
            storage_format=GovernanceFormat.PARQUET,
        )
        assert len(rows) == 2
        for row in rows:
            assert row.output_mapping["action_sudden_change_score"] < 0.5
            assert row.output_mapping["action_sudden_change_detected"] is True
            assert (
                read_frame_hit(
                    index,
                    row.episode_uid,
                    None,
                    spike_frame,
                    "action.sudden_change",
                    store,
                    source.resolve().as_uri(),
                )
                is True
            )
