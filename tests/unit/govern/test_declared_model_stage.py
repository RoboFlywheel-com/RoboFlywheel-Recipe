import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind
from recipe.common.core.stage_runtime import ModelAssetsPolicy, StageRuntimeSpec
from recipe.deployment.configuration import DeploymentProfile, load_deployment_profile
from recipe.deployment.docker import DockerContextError, create_docker_context
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators.hand_bbox import SAM3_RUNTIME, HandBBoxOperator
from recipe.loader import load_recipe
from recipe.stage import (
    Episode,
    GovernanceOutputType,
    ModelAssetSpec,
    ModelFileSpec,
    Operator,
    OperatorProperties,
    PipelineOutputDeclaration,
    PipelineOutputs,
    component,
)

ASSET_RUNTIME = StageRuntimeSpec(
    contract_version=1,
    models=(
        ModelAssetSpec(
            "model", (ModelFileSpec("weights", "0" * 64, "https://example.invalid/weights"),)
        ),
    ),
)


@component(name="asset_only", kind=ComponentKind.OPERATOR, runtime=ASSET_RUNTIME)
class AssetOnly(Operator):
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        scores=(PipelineOutputDeclaration("quality", "quality"),),
        attributes=(
            PipelineOutputDeclaration(
                "summary", "summary", physical_type=GovernanceOutputType.STRING
            ),
        ),
    )

    def __init__(self):
        super().__init__(
            name="asset_only",
            properties=OperatorProperties(True, True, False, True),
            fusion_barrier=True,
        )

    def process_episode(self, episode: Episode):
        pass


def model_registry(tmp_path):
    registry = create_builtin_registry(model_assets=ModelAssetsPolicy(tmp_path))
    registry.register_declared(AssetOnly, dependencies={})
    return registry


def test_default_outputs_resolved_before_plan_and_explicit_outputs_replace(tmp_path):
    registry = model_registry(tmp_path)
    leaf = load_recipe("tests/fixtures/recipes/declared_model.yaml", registry=registry).govern[0][1]
    resolved = leaf.with_component_defaults(registry)
    assert resolved.pipeline[0].outputs == AssetOnly.GOVERNANCE_OUTPUTS
    assert resolved.with_component_defaults(registry) is resolved
    assert "summary" in resolved.pipeline_outputs.attribute_keys
    plan = resolved.compile_plan(registry)
    model = next(s for s in plan.stages if s.component_name == "asset_only")
    assert model.runtime_contract == ASSET_RUNTIME.identity(AssetOnly)
    assert model.fusion_barrier
    assert all("runtime_contract" not in s.to_dict() for s in plan.stages if s is not model)
    raw = leaf.to_dict()
    raw["pipeline"][0]["outputs"] = {"scores": ["quality"]}
    explicit = GovernSpec.from_dict(raw).with_component_defaults(registry)
    assert explicit.pipeline_outputs.score_keys == ("quality",)
    assert not explicit.pipeline_outputs.attribute_keys
    instance = explicit.bind(registry).pipeline_components[0].component
    assert instance._selected_governance_outputs == frozenset({("scores", "quality")})
    raw["pipeline"][0]["outputs"] = {}
    with pytest.raises(ConfigurationError, match="at least one"):
        GovernSpec.from_dict(raw)


def test_model_policy_author_effective_frozen_roundtrip_and_old_absence(tmp_path):
    raw = deployment_document(tmp_path)
    old = DeploymentProfile.from_dict(raw)
    assert "model_assets" not in old.to_dict()["runtime"]
    assert "model_assets" not in old.to_effective_dict()["runtime"]
    raw["runtime"]["model_assets"] = {
        "contract_version": 1,
        "offline": True,
        "prepare_python": "/explicit/venv/bin/python",
        "bindings": [{"stage": "hand_bbox", "model": "sam3", "root": str(tmp_path / "ready")}],
    }
    profile = DeploymentProfile.from_dict(raw)
    assert profile.runtime.model_assets.cache_root == tmp_path / "workers/model-cache"
    assert profile.freeze().thaw().to_dict() == profile.to_dict()
    assert DeploymentProfile.from_dict(profile.to_dict()).freeze() == profile.freeze()
    with pytest.raises(ValueError, match="undeclared"):
        create_builtin_registry(
            model_assets=replace(
                profile.runtime.model_assets, bindings=(("typo", "model", tmp_path),)
            )
        )


def test_converter_interpreter_keeps_venv_symlink_identity(tmp_path):
    interpreter = tmp_path / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to("/usr/bin/python3")
    raw = deployment_document(tmp_path)
    raw["runtime"]["model_assets"] = {"contract_version": 1, "prepare_python": "venv/bin/python"}
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(raw))
    profile = load_deployment_profile(path)
    assert profile.runtime.model_assets.prepare_python == str(interpreter)


def test_v2_seed_paths_resolve_relative_to_deployment_and_survive_freeze(tmp_path):
    raw = deployment_document(tmp_path / "run")
    raw["runtime"]["model_assets"] = {
        "contract_version": 2,
        "cache_root": "models",
        "seed_roots": ["image-seed"],
        "offline": True,
    }
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(raw))
    profile = load_deployment_profile(path)
    assert profile.runtime.model_assets.seed_roots == (tmp_path / "image-seed",)
    assert profile.runtime.model_assets.cache_root == tmp_path / "models"
    assert profile.freeze().thaw().to_dict() == profile.to_dict()
    assert DeploymentProfile.from_dict(profile.to_dict()).freeze() == profile.freeze()


def test_defaults_are_resolved_before_resume_and_code_changes_are_rejected(monkeypatch, tmp_path):
    registry = model_registry(tmp_path)
    filename = "tests/fixtures/recipes/declared_model.yaml"
    frozen = load_recipe(filename, registry=registry)
    repeated = load_recipe(filename, context=frozen, registry=registry)
    assert repeated.to_dict() == frozen.to_dict()
    spec_type = type(ASSET_RUNTIME)
    original = spec_type.identity

    def changed(self, component):
        return {**original(self, component), "implementation_sha256": "f" * 64}

    monkeypatch.setattr(spec_type, "identity", changed)
    with pytest.raises(ConfigurationError, match="configuration changed"):
        load_recipe(filename, context=frozen, registry=registry)


@pytest.mark.parametrize("schema", ["1", "2"])
def test_docker_collects_selected_stage_without_model_specific_fields(tmp_path, schema):
    stage = Path("recipe/govern/stages/operators/hand_bbox.py")
    wheel = tmp_path / "recipe-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.write(stage, stage.as_posix())
    raw = {
        "schema_version": schema,
        "base_image": "python:3.12-slim",
        "system_packages": ["ffmpeg", "tini"],
        "stages": ["hand_bbox"],
    }
    if schema == "2":
        raw["variant"] = "cpu"
    path = tmp_path / "docker.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "context"
    result = create_docker_context(config_path=path, wheel_path=wheel, output_path=output)
    requirements = (output / "dependencies/stage-runtime.txt").read_text()
    assert "huggingface-hub" not in requirements
    for requirement in SAM3_RUNTIME.dependencies:
        assert requirement in requirements
    assert "stage-runtime.txt" in (output / "Dockerfile").read_text()
    assert not result.manifest["locked"]["image_reproducible"]
    assert result.manifest["stage_runtime_contracts"]["hand_bbox"] == SAM3_RUNTIME.identity(
        HandBBoxOperator
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(stage.as_posix(), "different code")
    with pytest.raises(DockerContextError, match="differs"):
        create_docker_context(
            config_path=path, wheel_path=wheel, output_path=tmp_path / "bad-context"
        )


def test_declaration_alone_requires_worker_initialization(tmp_path):
    # A Stage author need not override a hook just to force the Actor path.
    assert AssetOnly.describe(name="asset_only", parameters={})[0].worker_setup_signature == (
        True,
        False,
    )
    assert AssetOnly().worker_setup_signature == (True, False)
