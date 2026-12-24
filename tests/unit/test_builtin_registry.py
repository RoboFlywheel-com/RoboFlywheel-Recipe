import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from recipe.common.core import ComponentKind
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import discover_components
from recipe.common.core.stage_runtime import ModelAssetsPolicy
from recipe.govern.registry import _BUILTIN_PACKAGES, create_builtin_registry
from recipe.govern.stages.aggregates import TaskDiversityStage
from recipe.govern.stages.datasets import (
    ActionTrajectoryStatisticsStage,
    DatasetFormatValidationStage,
    DatasetSemanticParsingStage,
    FKCalibratorStage,
)
from recipe.govern.stages.operators import (
    DynHamerHandPoseOperator,
    EpisodeTaggingOperator,
    FKConsistencyValidateOperator,
    ManoSGSlerpOperator,
    ManoVisualizationOperator,
    PoseRepresentationConversionOperator,
    Track4WorldTraceOperator,
    VideoCaptionOperator,
    VideoEmbeddingOperator,
    VideoUndistortionOperator,
    VipeCameraPoseOperator,
)
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceSidecarWriter


def test_builtin_stages_have_one_declaration_per_module() -> None:
    by_module = Counter(stage.__module__ for stage in discover_components(_BUILTIN_PACKAGES))
    assert {module: count for module, count in by_module.items() if count != 1} == {}


def test_only_video_undistortion_is_registered() -> None:
    registry = create_builtin_registry()
    assert registry.resolve("video_undistortion", kind=ComponentKind.OPERATOR)
    with pytest.raises(ConfigurationError, match="unknown operator component"):
        registry.resolve("fisheye_undistort", kind=ComponentKind.OPERATOR)


def test_create_builtin_registry_returns_fresh_registered_components(tmp_path: Path) -> None:
    first = create_builtin_registry(
        track4world_model_paths=("/models/Track4World", "/models/track4world_da3.pth"),
        dynhamer_runtime_paths=("python", "/public/Dyn-HaMR", "/public/Dyn-HaMR-checkpoints"),
        model_assets=ModelAssetsPolicy(tmp_path / "models"),
    )
    second = create_builtin_registry()

    reader = first.create(
        "lerobot",
        kind=ComponentKind.READER,
        parameters={"paths": ["dataset"]},
    )
    writer = first.create(
        "governance_sidecar",
        kind=ComponentKind.WRITER,
        parameters={"format": "parquet"},
    )
    video_embedding = first.create(
        "video_embedding",
        kind=ComponentKind.OPERATOR,
        parameters={
            "streams": ["camera"],
            "model_id": "qwen3-vl-embedding",
            "base_url": "https://embedding.example/v1",
        },
    )
    vipe = first.create(
        "vipe_camera_pose",
        kind=ComponentKind.OPERATOR,
        parameters={"streams": ["camera"]},
    )
    trace = first.create(
        "track4world_trace",
        kind=ComponentKind.OPERATOR,
        parameters={},
    )
    dynhamer = first.create(
        "dynhamer_hand_pose",
        kind=ComponentKind.OPERATOR,
        parameters={"stream": "camera"},
    )
    dataset_validation = first.create(
        "dataset_format_validation",
        kind=ComponentKind.STAGE,
        parameters={},
    )
    dataset_semantics = first.create(
        "dataset_semantic_parsing",
        kind=ComponentKind.STAGE,
        parameters={"model": "model", "base_url": "https://llm.example/v1"},
    )
    action_statistics = first.create(
        "action_trajectory_statistics",
        kind=ComponentKind.STAGE,
        parameters={"motion_end": 14},
    )
    fk_calibrator = first.create(
        "fk_calibrator",
        kind=ComponentKind.STAGE,
        parameters={
            "profile": {
                "name": "test",
                "robot_type": "test",
                "end_effector": "gripper",
                "urdf_path": "/models/robot.urdf",
                "arms": [
                    {
                        "name": "left",
                        "urdf_joint_names": ["joint"],
                        "ee_frame": "tool",
                        "joint_ref": {"abs_start": 0, "abs_end": 1},
                        "ee_pos_ref": {"abs_start": 1, "abs_end": 4},
                        "ee_quat_ref": {"abs_start": 4, "abs_end": 8},
                    }
                ],
            }
        },
    )
    action_quality = first.create(
        "action_trajectory_quality",
        kind=ComponentKind.OPERATOR,
        parameters={"motion_end": 14},
    )
    episode_tagging = first.create(
        "episode_tagging",
        kind=ComponentKind.OPERATOR,
        parameters={
            "stream": "camera",
            "model": "model",
            "base_url": "https://llm.example/v1",
        },
    )
    task_diversity = first.create(
        "task_diversity",
        kind=ComponentKind.AGGREGATE,
        parameters={"min_episodes_per_task": 1},
    )
    pose_conversion = first.create(
        "pose_representation_conversion",
        kind=ComponentKind.OPERATOR,
        parameters={
            "conversions": [
                {
                    "name": "rotation",
                    "field": "action",
                    "rotation_slice": [0, 4],
                    "source_type": "quaternion",
                    "target_type": "axis_angle",
                }
            ]
        },
    )
    fk = first.create(
        "fk_consistency_validate",
        kind=ComponentKind.OPERATOR,
        parameters={
            "profile": {
                "name": "test_gripper",
                "robot_type": "test",
                "end_effector": "gripper",
                "urdf_path": "/path/to/robot.urdf",
                "arms": [
                    {
                        "name": "arm",
                        "urdf_joint_names": ["joint"],
                        "ee_frame": "tool",
                        "joint_ref": {"abs_start": 0, "abs_end": 1},
                        "ee_pos_ref": {"abs_start": 1, "abs_end": 4},
                        "ee_quat_ref": {"abs_start": 4, "abs_end": 8},
                    }
                ],
            }
        },
    )
    video_caption = first.create(
        "video_caption",
        kind=ComponentKind.OPERATOR,
        parameters={
            "streams": ["camera"],
            "model": "model",
            "base_url": "http://localhost:8000/v1",
        },
    )
    undistortion = first.create(
        "video_undistortion",
        kind=ComponentKind.OPERATOR,
        parameters={"intrinsics_path": "/models/intrinsic.json"},
    )
    mano_sgslerp = first.create("mano_sgslerp", kind=ComponentKind.OPERATOR, parameters={})
    mano_visualization = first.create(
        "mano_visualization",
        kind=ComponentKind.OPERATOR,
        parameters={"intrinsics_path": "/models/intrinsic.json"},
    )

    assert isinstance(reader, LeRobotReader)
    assert isinstance(writer, GovernanceSidecarWriter)
    assert isinstance(video_embedding, VideoEmbeddingOperator)
    assert isinstance(vipe, VipeCameraPoseOperator)
    assert isinstance(trace, Track4WorldTraceOperator)
    assert isinstance(dynhamer, DynHamerHandPoseOperator)
    assert isinstance(dataset_validation, DatasetFormatValidationStage)
    assert isinstance(dataset_semantics, DatasetSemanticParsingStage)
    assert isinstance(action_statistics, ActionTrajectoryStatisticsStage)
    assert isinstance(fk_calibrator, FKCalibratorStage)
    assert type(action_quality).__name__ == "ActionTrajectoryQualityOperator"
    assert isinstance(episode_tagging, EpisodeTaggingOperator)
    assert isinstance(task_diversity, TaskDiversityStage)
    assert isinstance(pose_conversion, PoseRepresentationConversionOperator)
    assert isinstance(fk, FKConsistencyValidateOperator)
    assert isinstance(video_caption, VideoCaptionOperator)
    assert isinstance(undistortion, VideoUndistortionOperator)
    assert isinstance(mano_sgslerp, ManoSGSlerpOperator)
    assert isinstance(mano_visualization, ManoVisualizationOperator)
    assert video_embedding._embed_batch is None
    assert first is not second
    assert [(item.name, item.kind) for item in first.registrations()] == [
        ("action_trajectory_quality", ComponentKind.OPERATOR),
        ("action_trajectory_statistics", ComponentKind.STAGE),
        ("action_transform", ComponentKind.OPERATOR),
        ("camera_motion_filter", ComponentKind.OPERATOR),
        ("dataset_embedding_dedup", ComponentKind.CONVERGE_OP),
        ("dataset_format_validation", ComponentKind.STAGE),
        ("dataset_semantic_parsing", ComponentKind.STAGE),
        ("dynhamer_hand_pose", ComponentKind.OPERATOR),
        ("embedding_dedup", ComponentKind.AGGREGATE),
        ("embedding_dedup_verification", ComponentKind.OPERATOR),
        ("episode_format_validation", ComponentKind.OPERATOR),
        ("episode_tagging", ComponentKind.OPERATOR),
        ("field_statistics", ComponentKind.OPERATOR),
        ("fisheye_calibration", ComponentKind.STAGE),
        ("fk_calibrator", ComponentKind.STAGE),
        ("fk_consistency_validate", ComponentKind.OPERATOR),
        ("governance_sidecar", ComponentKind.WRITER),
        ("hand_bbox", ComponentKind.OPERATOR),
        ("lerobot", ComponentKind.READER),
        ("lerobot_repeat_benchmark", ComponentKind.READER),
        ("mano_sgslerp", ComponentKind.OPERATOR),
        ("mano_visualization", ComponentKind.OPERATOR),
        ("opensearch_embedding_similarity", ComponentKind.OPERATOR),
        ("pose_representation_conversion", ComponentKind.OPERATOR),
        ("robot_alignment", ComponentKind.OPERATOR),
        ("subtask_annotation", ComponentKind.OPERATOR),
        ("task_diversity", ComponentKind.AGGREGATE),
        ("track4world_trace", ComponentKind.OPERATOR),
        ("trajectory_clustering", ComponentKind.AGGREGATE),
        ("video_caption", ComponentKind.OPERATOR),
        ("video_embedding", ComponentKind.OPERATOR),
        ("video_keyframe_detection", ComponentKind.OPERATOR),
        ("video_quality", ComponentKind.OPERATOR),
        ("video_resize_encode", ComponentKind.OPERATOR),
        ("video_undistortion", ComponentKind.OPERATOR),
        ("vipe_camera_pose", ComponentKind.OPERATOR),
    ]


def test_track4world_model_paths_cannot_be_overridden_by_recipe() -> None:
    registry = create_builtin_registry(
        track4world_model_paths=("/models/Track4World", "/models/track4world_da3.pth")
    )
    with pytest.raises(ConfigurationError, match="cannot override injected parameters"):
        registry.create(
            "track4world_trace",
            kind=ComponentKind.OPERATOR,
            parameters={"_model_paths": ("/other/repo", "/other/weights.pth")},
        )


def test_dynhamer_runtime_paths_are_injected_and_cannot_be_overridden(tmp_path: Path) -> None:
    paths = ("/opt/venv/bin/python", "/opt/Dyn-HaMR", "/models/dynhamer")
    registry = create_builtin_registry(
        dynhamer_runtime_paths=paths, model_assets=ModelAssetsPolicy(tmp_path / "models")
    )
    operator = registry.create(
        "dynhamer_hand_pose",
        kind=ComponentKind.OPERATOR,
        parameters={"run_prior": False},
    )
    assert isinstance(operator, DynHamerHandPoseOperator)
    assert (operator.python_executable, operator.repository_root, operator.checkpoint_root) == paths
    with pytest.raises(ConfigurationError, match="cannot override injected parameters"):
        registry.validate_parameters(
            "dynhamer_hand_pose",
            kind=ComponentKind.OPERATOR,
            parameters={"repository_root": "/other"},
        )
    with pytest.raises(ConfigurationError, match="CURATOR_DYNHAMER_ROOT"):
        create_builtin_registry().validate_parameters(
            "dynhamer_hand_pose", kind=ComponentKind.OPERATOR, parameters={}
        )


def test_builtin_registry_injects_faiss_coordinator_into_video_embedding() -> None:
    coordinator = object()
    registry = create_builtin_registry(faiss_index_coordinator=coordinator)  # type: ignore[arg-type]

    operator = registry.create(
        "video_embedding",
        kind=ComponentKind.OPERATOR,
        parameters={
            "model_id": "recipe-model",
            "base_url": "https://embedding.example/v1",
            "output_mode": "faiss",
        },
    )

    assert isinstance(operator, VideoEmbeddingOperator)
    assert operator._faiss_index_coordinator is coordinator


def test_builtin_registry_injects_media_accessor_into_episode_tagging() -> None:
    def media_accessor_factory() -> object:
        return object()

    registry = create_builtin_registry(
        media_accessor_factory=media_accessor_factory,  # type: ignore[arg-type]
    )

    operator = registry.create(
        "episode_tagging",
        kind=ComponentKind.OPERATOR,
        parameters={
            "stream": "camera",
            "model": "model",
            "base_url": "https://llm.example/v1",
        },
    )

    assert isinstance(operator, EpisodeTaggingOperator)
    assert operator._media_accessor_factory is media_accessor_factory


def test_builtin_registry_does_not_import_optional_faiss_runtime() -> None:
    script = (
        "import sys; "
        "from recipe.govern.registry import create_builtin_registry; "
        "create_builtin_registry(); "
        "assert 'ray' not in sys.modules; "
        "assert 'faiss' not in sys.modules; "
        "assert 'recipe.govern.vector.faiss_ray' not in sys.modules"
        "; assert not {'av', 'cv2', 'pyarrow', 'torch', 'sklearn', 'matplotlib'}"
        " & sys.modules.keys()"
    )

    subprocess.run([sys.executable, "-c", script], check=True)


def test_every_media_stage_receives_the_same_accessor_binding():
    def factory():
        raise AssertionError("registry construction called a dependency factory")

    registry = create_builtin_registry(media_accessor_factory=factory)
    stage = registry.create("video_quality", kind=ComponentKind.OPERATOR)
    assert stage._media_accessor_factory is factory


def test_builtin_registry_injects_trajectory_dependencies_and_keeps_optional_imports_lazy() -> None:
    from recipe.govern.stages.aggregates import TrajectoryClusteringStage

    def artifact_factory():
        return object()

    def source_factory():
        return object()

    registry = create_builtin_registry(
        artifact_store_factory=artifact_factory,
        source_stores_factory=source_factory,
    )
    stage = registry.create(
        "trajectory_clustering",
        kind=ComponentKind.AGGREGATE,
        parameters={
            "representation": "joint",
            "arms": {
                "right": {
                    "joint_ref": {"field": "action", "start": 0, "end": 2},
                    "gripper_ref": {"field": "action", "start": 2, "end": 3},
                }
            },
        },
    )
    assert isinstance(stage, TrajectoryClusteringStage)
    assert stage._artifact_store_factory is artifact_factory
    assert stage._source_stores_factory is source_factory
    script = """
import sys
from recipe.common.core import ComponentKind
from recipe.govern.registry import create_builtin_registry
create_builtin_registry().create('trajectory_clustering', kind=ComponentKind.AGGREGATE, parameters={
    'representation': 'joint', 'arms': {'right': {
        'joint_ref': {'field': 'action', 'start': 0, 'end': 2},
        'gripper_ref': {'field': 'action', 'start': 2, 'end': 3},
    }},
})
assert not {'matplotlib', 'seaborn', 'sklearn'} & sys.modules.keys()
assert not {'scipy.cluster.hierarchy', 'scipy.spatial.transform'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True)
