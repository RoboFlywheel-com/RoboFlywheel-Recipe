from functools import wraps
from pathlib import Path

import pytest
from tests.collection_fixtures import load_test_collection
from tests.stage_fixtures.example_dataset import ExampleDatasetOutputOperator
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageDescription
from recipe.common.core.stage_runtime import ModelAssetsPolicy
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stage_inventory import build_stage_inventory
from recipe.govern.stages.operators.video_quality import VideoQualityOperator
from recipe.govern.stages.readers.lerobot_v21 import LeRobotReader
from recipe.govern.stages.writers.governance import GovernanceSidecarWriter
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def recipe():
    return Recipe.from_dict(
        {
            "recipe": {"name": "static", "schema_version": "1.0"},
            "govern": {
                "a": {
                    "reader": {
                        "type": "lerobot",
                        "paths": ["fixture"],
                        "dataset_pipeline": [{"dataset_format_validation": {}}],
                    },
                    "pipeline": [{"video_quality": {}}, {"example_dataset_output": {}}],
                    "writer": {"type": "governance_sidecar"},
                }
            },
            "mixes": {"one": {"sources": [{"use": "a", "weight": 1}]}},
        }
    )


def test_inventory_never_constructs_components_or_loads_media(monkeypatch):
    registry = create_builtin_registry()
    for cls in (
        LeRobotReader,
        VideoQualityOperator,
        ExampleDatasetOutputOperator,
        GovernanceSidecarWriter,
    ):

        @wraps(cls.__init__)
        def forbidden(*args, **kwargs):
            pytest.fail("static inventory constructed a component")

        monkeypatch.setattr(cls, "__init__", forbidden)
    inventory = build_stage_inventory(recipe().govern, registry)
    assert "govern.a/reader.dataset_pipeline.0.dataset_format_validation" in inventory
    assert "govern.a/pipeline.0.video_quality" in inventory
    assert "govern.a/dataset_sink" in inventory
    assert "govern.a/governance_writer" in inventory


def test_static_inventory_matches_actual_composite_and_output_stages():
    registry = create_builtin_registry()
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"][0] = {"example_tag": {"tag": "test"}}
    value = Recipe.from_dict(document)
    expected = {}
    for name, leaf in value.govern:
        bound = leaf.bind(registry)
        for stage in bound.compile_stage_inventory(name=leaf.name).stages:
            address = (
                stage.name if stage.name.startswith("govern.") else f"govern.{name}/{stage.name}"
            )
            expected[address] = StageDescription(
                stage.name, stage.resources, stage.worker_setup_signature
            )
    assert build_stage_inventory(value.govern, registry) == expected


def test_static_inventory_rejects_unknown_and_injected_parameters():
    registry = create_builtin_registry()
    for parameter, message in (
        ("unknown", "invalid parameters"),
        ("media_accessor_factory", "cannot override injected"),
    ):
        document = recipe().to_dict()
        document["govern"]["a"]["pipeline"][0]["video_quality"][parameter] = None
        with pytest.raises(ConfigurationError, match=message):
            build_stage_inventory(Recipe.from_dict(document).govern, registry)


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"example_tag": {"tag": ""}}, "tag must be a non-empty"),
        ({"video_undistortion": {"output_fps": 0}}, "output_fps"),
        ({"video_undistortion": {"fov_degrees": 180}}, "fov_degrees"),
        ({"action_trajectory_quality": {"dual_arm_policy": "invalid"}}, "dual_arm_policy"),
        ({"subtask_annotation": {"model": "m", "base_url": "invalid"}}, "base_url"),
        ({"video_quality": {"sample_frame_interval": 0}}, "sample_frame_interval"),
        ({"vipe_camera_pose": {"gpu_memory_gb": False}}, "gpu_memory_gb"),
        ({"field_statistics": {}}, "requires either fields or dataset_fields"),
        ({"video_resize_encode": {"views": {}}}, "views cannot be empty"),
        ({"action_transform": {"fields": {}}}, "requires action or state"),
        (
            {"video_keyframe_detection": {"gripper_threshold": 0}},
            "gripper_threshold",
        ),
    ],
)
def test_static_inventory_preserves_parameter_value_validation(spec, message):
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"] = [spec]
    with pytest.raises(ConfigurationError, match=message):
        build_stage_inventory(Recipe.from_dict(document).govern, create_builtin_registry())


def test_function_factory_can_declare_static_validation_and_description():
    @component(
        name="factory_tag",
        kind=ComponentKind.OPERATOR,
        configuration_validator=ExampleTagOperator.validate_configuration,
        stage_description=ExampleTagOperator.describe,
    )
    def factory_tag(*, tag, stress_100_columns=False, delay_seconds=0.0):
        pytest.fail("static preparation called the factory")

    registry = create_builtin_registry()
    registry.register_declared(factory_tag, dependencies={})
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"] = [{"factory_tag": {"tag": "static"}}]
    inventory = build_stage_inventory(Recipe.from_dict(document).govern, registry)
    assert "govern.a/pipeline.0.factory_tag" in inventory
    document["govern"]["a"]["pipeline"][0]["factory_tag"]["tag"] = ""
    with pytest.raises(ConfigurationError, match="tag must be a non-empty"):
        build_stage_inventory(Recipe.from_dict(document).govern, registry)


@pytest.mark.parametrize(
    "name, parameters",
    [
        ("vipe_camera_pose", {"gpu_memory_gb": 5}),
        (
            "dynhamer_hand_pose",
            {"gpu_memory_gb": 7},
        ),
        (
            "mano_visualization",
            {"gpu_memory_gb": 8},
        ),
    ],
)
def test_static_gpu_resource_and_setup_description_matches_execution(name, parameters, tmp_path):
    registry = create_builtin_registry(
        dynhamer_runtime_paths=("python", "repo", "weights"),
        model_assets=ModelAssetsPolicy(tmp_path / "models"),
    )
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"] = [{name: parameters}]
    inventory = build_stage_inventory(Recipe.from_dict(document).govern, registry)
    stage = registry.create(name, kind=ComponentKind.OPERATOR, parameters=parameters)
    description = inventory[f"govern.a/pipeline.0.{name}"]
    assert description.resources == stage.resources
    assert description.worker_setup_signature == stage.worker_setup_signature


def test_mix_bootstrap_has_zero_component_construction_in_fresh_process(tmp_path):
    import json
    import subprocess
    import sys

    import yaml
    from tests.deployment_fixtures import deployment_document

    dataset_root = load_test_collection()
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        yaml.safe_dump(deployment_document(tmp_path / "workspace", source=dataset_root.as_uri()))
    )
    document = recipe().to_dict()
    document["govern"]["a"]["reader"]["paths"] = [
        str(dataset_root / "lerobot_pusht"),
        str(dataset_root / "lerobot_sample_dataset"),
    ]
    source = tmp_path / "recipe.json"
    source.write_text(json.dumps(document))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
from functools import wraps
from pathlib import Path
from recipe.schema import Recipe
from recipe.execution_bootstrap import compile_execution_bootstrap
from recipe.govern.registry import create_registry
from recipe.stage_extensions import ExtensionSet
extensions = ExtensionSet.from_files((sys.argv[3],))
registry = create_registry(extensions)
for item in registry.registrations():
    cls = item.component
    @wraps(cls.__init__)
    def forbidden(*args, **kwargs):
        raise AssertionError("preparation constructed a component")
    cls.__init__ = forbidden
recipe = Recipe.from_dict(json.loads(Path(sys.argv[1]).read_text()))
bootstrap = compile_execution_bootstrap(
    recipe, sys.argv[2], modules=["mix.one"], environment={}, extensions=extensions
)
try:
    assert "govern.a/dataset_sink" in bootstrap.stage_bindings["a"].values()
    assert not {"av", "cv2", "pyarrow", "torch", "ray"} & sys.modules.keys()
finally:
    bootstrap.close()
""",
            str(source),
            str(deployment),
            str(Path(__file__).resolve().parents[2] / "stage_fixtures/example_dataset.py"),
        ],
        check=True,
    )


def test_static_description_uses_partial_bound_configuration():
    from functools import partial

    from recipe.govern.stages.operators.vipe_camera_pose import VipeCameraPoseOperator

    registry = create_builtin_registry()
    registry.register(
        name="partial_vipe",
        kind=ComponentKind.OPERATOR,
        factory=partial(VipeCameraPoseOperator, gpu_memory_gb=12),
        dependencies={"media_accessor_factory": None, "artifact_store_factory": None},
    )
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"] = [{"partial_vipe": {}}]
    leaf = Recipe.from_dict(document).govern
    entry = build_stage_inventory(leaf, registry)["govern.a/pipeline.0.partial_vipe"]
    actual = registry.create("partial_vipe", kind=ComponentKind.OPERATOR)
    assert entry.resources == actual.resources
    assert entry.resources.gpu_memory_gb == 12


def test_kwargs_factory_keeps_dynamic_outputs_in_recipe_binding_and_inventory():
    from recipe.govern.stages.operators.video_resize_encode import (
        VideoResizeEncodeOperator,
        resolve_outputs,
    )

    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return VideoResizeEncodeOperator(**kwargs)

    registry = create_builtin_registry()
    registry.register(
        name="wrapped_resize",
        kind=ComponentKind.OPERATOR,
        factory=factory,
        dataset_output_resolver=resolve_outputs,
        stage_description=VideoResizeEncodeOperator.describe,
    )
    views = {"camera": {"width": 16, "height": 16}}
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"] = [{"wrapped_resize": {"views": views}}]
    leaf = Recipe.from_dict(document).govern
    inventory = build_stage_inventory(leaf, registry)
    assert "govern.a/dataset_sink" in inventory
    assert calls == []
    bound = leaf[0][1].bind(registry)
    assert calls == [{"views": views}]
    assert bound.pipeline_components[0].dataset_outputs == resolve_outputs({"views": views})


@pytest.mark.parametrize("packing", [{}, {"max_episodes_per_task": 7, "max_frames_per_task": 500}])
def test_static_reader_uses_same_effective_parameters_as_actual_binding(packing, monkeypatch):
    from tests.unit.govern.test_spec import ReaderStage

    from recipe.common.core.tasks import DEFAULT_MAX_EPISODES_PER_TASK

    registry = create_builtin_registry()
    described = []

    def describe_reader(*, name, parameters, dataset_stages):
        described.append(parameters)
        return ReaderStage.describe(name=name, parameters=parameters, dataset_stages=dataset_stages)

    registry.register(
        name="reader",
        kind=ComponentKind.READER,
        factory=ReaderStage,
        stage_description=describe_reader,
    )
    document = recipe().to_dict()
    document["govern"]["a"]["reader"] = {"type": "reader", "paths": ["fixture"], **packing}
    document["govern"]["a"]["pipeline"] = []
    leaf = Recipe.from_dict(document).govern
    actual = leaf[0][1].bind(registry).reader

    @wraps(ReaderStage.__init__)
    def forbidden(*args, **kwargs):
        pytest.fail("static Reader preparation constructed a component")

    monkeypatch.setattr(ReaderStage, "__init__", forbidden)
    inventory = build_stage_inventory(leaf, registry)
    assert "govern.a/reader" in inventory
    assert described == [
        {
            "paths": actual.paths,
            "semantic_map": actual.semantic_map,
            "max_episodes_per_task": actual.max_episodes_per_task,
            "max_frames_per_task": actual.max_frames_per_task,
        }
    ]
    assert actual.max_episodes_per_task == packing.get(
        "max_episodes_per_task", DEFAULT_MAX_EPISODES_PER_TASK
    )
    assert actual.max_frames_per_task == packing.get("max_frames_per_task")


def test_track4world_static_inventory_preserves_gpu_resources() -> None:
    registry = create_builtin_registry(
        track4world_model_paths=("/models/Track4World", "/models/weights.pth")
    )
    document = recipe().to_dict()
    document["govern"]["a"]["pipeline"] = [{"track4world_trace": {}}]
    value = Recipe.from_dict(document)
    inventory = build_stage_inventory(value.govern, registry)
    description = inventory["govern.a/pipeline.0.track4world_trace"]
    operator = value.govern[0][1].bind(registry).operators[0]
    assert description.resources == operator.resources
    assert description.resources.gpus == 1
    assert description.worker_setup_signature == operator.worker_setup_signature
