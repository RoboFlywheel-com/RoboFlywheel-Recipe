from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import load_test_collection
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.resume import record_compatible_deployment_resume
from recipe.execution import run_recipe
from recipe.execution_bootstrap import compile_execution_bootstrap
from recipe.execution_context import register_execution
from recipe.govern.stages.operators.camera_motion_filter import CameraMotionFilterOperator
from recipe.schema import Recipe


@pytest.mark.parametrize("full_submission", [False, True])
def test_downstream_can_read_frozen_stage_with_former_recipe_parameters(
    tmp_path: Path, full_submission: bool
) -> None:
    source = tmp_path / "input"
    source.mkdir()
    workspace = tmp_path / "workspace"
    profile = deployment_document(workspace, source=source.as_uri())
    profile["execution"] = {
        "stage_overrides": {"govern.old/pipeline.mano_visualization": {"cpus": 1}}
    }
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(profile))
    metadata = {"name": "historic", "schema_version": "1.0"}
    leaf = {
        "reader": {"type": "lerobot", "paths": [source.as_uri()]},
        "pipeline": [
            {
                "mano_visualization": {
                    "python_executable": "/old/bin/python",
                    "repository_root": "/old/model",
                    "checkpoint_root": "/old/checkpoints",
                }
            },
            {"camera_motion_filter": {}},
        ],
        "writer": {"type": "governance_sidecar"},
    }
    frozen_leaf = {
        **leaf,
        "pipeline": [
            leaf["pipeline"][0],
            {
                "camera_motion_filter": {},
                "outputs": CameraMotionFilterOperator.GOVERNANCE_OUTPUTS.to_dict(),
            },
        ],
    }
    frozen = Recipe.from_dict({"recipe": metadata, "govern": {"old": frozen_leaf}})
    root = workspace / "executions/historic"
    root.mkdir(parents=True)
    register_execution(root, frozen, "historic")
    original = json.loads((root / "execution-plan.json").read_text())
    snapshot = (root / "recipe.yaml").read_bytes()
    document = {
        "recipe": metadata,
        "mixes": {"new": {"sources": [{"use": "old", "weight": 1}]}},
    }
    if full_submission:
        document["govern"] = {"old": leaf}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(document))

    # Downstream reaches the receipt check without starting the old Govern.
    result = run_recipe(
        path, deployment, modules=["mix.new"], execution_id="historic", environment={}
    )
    assert result.modules["mix.new"] == "failed"
    error = json.loads((root / "errors.jsonl").read_text())
    assert "Mix requires a Govern Receipt in this Execution: govern.old" in error["message"]
    assert (root / "recipe.yaml").read_bytes() == snapshot
    plan = json.loads((root / "execution-plan.json").read_text())
    assert plan["recipe_digest"] == original["recipe_digest"]
    assert plan["module_configs"]["govern.old"] == original["module_configs"]["govern.old"]
    with pytest.raises(ConfigurationError, match="cannot override injected"):
        run_recipe(
            path, deployment, modules=["govern.old"], execution_id="historic", environment={}
        )
    if full_submission:
        with pytest.raises(ConfigurationError, match="cannot override injected"):
            run_recipe(path, deployment, modules=["mix.new"], execution_id="fresh", environment={})
        with pytest.raises(ConfigurationError, match="cannot override injected"):
            run_recipe(
                path,
                deployment,
                modules=["mix.new"],
                execution_id="historic",
                environment={},
                overrides=["govern.old.pipeline.0.mano_visualization.repository_root=/other"],
            )
    profile["execution"]["stage_overrides"] = {"govern.old/pipeline.unknown": {"cpus": 1}}
    deployment.write_text(yaml.safe_dump(profile))
    with pytest.raises(ConfigurationError, match="unknown Stage addresses"):
        run_recipe(path, deployment, modules=["mix.new"], execution_id="historic", environment={})


@pytest.mark.parametrize(
    "operator", ["mano_visualization", "dynhamer_hand_pose", "track4world_trace"]
)
def test_only_selected_govern_needs_its_model_environment(tmp_path: Path, operator: str) -> None:
    source = tmp_path / "input"
    source.mkdir()
    deployment = deployment_document(tmp_path / "workspace", source=source.as_uri())
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment))
    leaf = {
        "reader": {"type": "lerobot", "paths": [source.as_uri()]},
        "pipeline": [],
        "writer": {"type": "governance_sidecar"},
    }
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "selection", "schema_version": "1.0"},
            "govern": {"cpu": leaf, "model": {**leaf, "pipeline": [{operator: {}}]}},
            "mixes": {"published": {"sources": [{"use": "model", "weight": 1}]}},
        }
    )
    for selection in ("govern.cpu", "mix.published"):
        bootstrap = compile_execution_bootstrap(recipe, path, modules=[selection], environment={})
        bootstrap.close()
    with pytest.raises(ConfigurationError, match="CURATOR_DYNHAMER_ROOT|EC_TRACK4WORLD_REPO"):
        compile_execution_bootstrap(recipe, path, modules=["govern.model"], environment={})


def test_unselected_renderer_still_validates_business_parameters(tmp_path: Path) -> None:
    from recipe.govern.registry import create_builtin_registry
    from recipe.govern.stage_inventory import build_stage_inventory

    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "selection", "schema_version": "1.0"},
            "govern": {
                "model": {
                    "reader": {"type": "lerobot", "paths": [tmp_path.as_uri()]},
                    "pipeline": [{"mano_visualization": {"max_frames": -2}}],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )
    with pytest.raises(ConfigurationError, match="max_frames"):
        build_stage_inventory(recipe.govern, create_builtin_registry())


@pytest.mark.parametrize(
    "model_stage,explicit_policy", [(True, False), (True, True), (False, False)]
)
def test_model_policy_is_stable_across_module_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_stage: bool, explicit_policy: bool
) -> None:
    def forbidden_prepare(*args: object, **kwargs: object) -> None:
        raise AssertionError("bootstrap must not prepare models")

    monkeypatch.setattr("recipe.common.model_assets.preparation.prepare_models", forbidden_prepare)
    source = tmp_path / "data"
    source.mkdir()
    deployment = deployment_document(tmp_path / "workspace", source=source.as_uri())
    if explicit_policy:
        deployment["runtime"]["model_assets"] = {
            "contract_version": 1,
            "cache_root": str(tmp_path / "custom-cache"),
            "offline": True,
            "prepare_python": "/not-needed-at-bootstrap/python",
        }
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment))
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "split", "schema_version": "1.0"},
            "govern": {
                name: {
                    "reader": {"type": "lerobot", "paths": [source.as_uri()]},
                    "pipeline": [{"hand_bbox": {}}] if model_stage and name == "a" else [],
                    "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
                }
                for name in ("a", "b")
            },
            "mixes": {"base": {"sources": [{"use": "a", "weight": 1}]}},
            "training": {
                "base": {
                    "use": "base",
                    "format": "evo1_pickle_v1",
                    "image_size": 8,
                    "jpeg_quality": 90,
                    "action_horizon": 1,
                    "bindings": {
                        "a": {"state": "observation.state", "action": "action", "views": ["image"]}
                    },
                }
            },
        }
    )
    snapshot = tmp_path / "frozen.yaml"
    frozen = None
    for modules in (["govern.a"], ["govern.b"], ["mix.base"], ["training.base"], None):
        bootstrap = compile_execution_bootstrap(
            recipe, path, environment={}, modules=modules, execution_id="split"
        )
        try:
            requested = bootstrap.deployment.to_dict()
            if frozen is None:
                frozen = requested
                snapshot.write_text(yaml.safe_dump(frozen))
            record_compatible_deployment_resume(snapshot, requested)
            assert requested == frozen
            assert (bootstrap.deployment.runtime.model_assets is not None) == model_stage
        finally:
            bootstrap.close()
    assert not (tmp_path / "workspace/workers/model-cache").exists()
    assert not (tmp_path / "custom-cache").exists()


def test_full_recipe_bootstrap_builds_stores_without_ray(tmp_path: Path) -> None:
    dataset_root = load_test_collection()
    workspace = tmp_path / "workspace"
    deployment = deployment_document(tmp_path / "workspace", source=dataset_root.as_uri())
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "demo", "schema_version": "1.0"},
            "govern": {
                "a": {
                    "reader": {"type": "lerobot", "paths": [dataset_root.as_uri()]},
                    "pipeline": [],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )

    bootstrap = compile_execution_bootstrap(recipe, path, environment={})
    try:
        assert bootstrap.run_root == workspace
        assert bootstrap.stores["a"] is not None
        assert bootstrap.deployment_for_govern("a", recipe).ray_data.stage_overrides == {}
    finally:
        bootstrap.close()


def test_independent_governs_may_read_overlapping_roots(tmp_path: Path) -> None:
    dataset_root = load_test_collection()
    deployment = deployment_document(tmp_path / "workspace", source=dataset_root.as_uri())
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "demo", "schema_version": "1.0"},
            "govern": {
                name: {
                    "reader": {"type": "lerobot", "paths": [path.as_uri()]},
                    "pipeline": [],
                    "writer": {"type": "governance_sidecar"},
                }
                for name, path in (
                    ("all", dataset_root),
                    ("sample", dataset_root / "lerobot_sample_dataset"),
                )
            },
        }
    )

    bootstrap = compile_execution_bootstrap(recipe, path, environment={})
    try:
        assert set(bootstrap.stores) == {"all", "sample"}
        assert bootstrap.stores["all"] is not bootstrap.stores["sample"]
    finally:
        bootstrap.close()


def test_full_recipe_bootstrap_binds_track4world_model_paths(tmp_path: Path) -> None:
    dataset_root = load_test_collection()
    deployment = deployment_document(tmp_path / "workspace", source=dataset_root.as_uri())
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "trace", "schema_version": "1.0"},
            "govern": {
                "trace": {
                    "reader": {"type": "lerobot", "paths": [dataset_root.as_uri()]},
                    "pipeline": [{"track4world_trace": {}}],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )

    with pytest.raises(ConfigurationError, match="EC_TRACK4WORLD_REPO"):
        compile_execution_bootstrap(recipe, path, environment={})

    bootstrap = compile_execution_bootstrap(
        recipe,
        path,
        environment={
            "EC_TRACK4WORLD_REPO": "/preinstalled/Track4World",
            "EC_TRACK4WORLD_WEIGHTS": "/preinstalled/track4world_da3.pth",
        },
    )
    bootstrap.close()


def test_full_recipe_bootstrap_binds_dynhamer_runtime_paths(tmp_path: Path) -> None:
    dataset_root = load_test_collection()
    deployment = deployment_document(tmp_path / "workspace", source=dataset_root.as_uri())
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "hands", "schema_version": "1.0"},
            "govern": {
                "hands": {
                    "reader": {"type": "lerobot", "paths": [dataset_root.as_uri()]},
                    "pipeline": [{"dynhamer_hand_pose": {"run_prior": False}}],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )
    with pytest.raises(ConfigurationError, match="CURATOR_DYNHAMER_ROOT"):
        compile_execution_bootstrap(recipe, path, environment={})

    bootstrap = compile_execution_bootstrap(
        recipe,
        path,
        environment={
            "CURATOR_DYNHAMER_PYTHON": "/opt/venv/bin/python",
            "CURATOR_DYNHAMER_ROOT": "/opt/Dyn-HaMR",
            "CURATOR_DYNHAMER_CHECKPOINT_ROOT": "/models/dynhamer",
        },
    )
    bootstrap.close()
