import json

import pytest
import yaml
from tests.robot_alignment_fixtures import alignment_contract

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind, ComponentRegistry
from recipe.govern.execution import RunRequest, prepare_govern
from recipe.govern.registry import create_builtin_registry
from recipe.loader import load_recipe


@pytest.mark.parametrize("resolve_at_load", [False, True])
def test_alignment_path_is_relative_to_recipe_and_frozen_by_content(
    tmp_path, monkeypatch, resolve_at_load
):
    directory = tmp_path / "recipes"
    directory.mkdir()
    path = directory / "alignment.json"
    contract = alignment_contract()
    path.write_text(json.dumps(contract))
    document = {
        "recipe": {"name": "alignment", "schema_version": "1.0"},
        "govern": {
            "align": {
                "reader": {"type": "lerobot", "paths": ["file:///dataset"]},
                "pipeline": [{"robot_alignment": {"alignment_path": "alignment.json"}}],
                "writer": {"type": "governance_sidecar"},
            }
        },
    }
    recipe_path = directory / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(document))
    monkeypatch.chdir(tmp_path)
    registry = create_builtin_registry()
    recipe = load_recipe(recipe_path, registry=registry if resolve_at_load else None)
    dict(recipe.govern)["align"].validate_registry(registry)
    leaf = dict(recipe.govern)["align"].with_component_defaults(registry)
    assert leaf.pipeline[0].parameters["alignment"] == contract
    assert "alignment_path" not in leaf.pipeline[0].parameters
    leaf.validate_registry(registry)
    path.unlink()
    leaf.bind(registry)


@pytest.mark.parametrize(
    "path", ["https://example.invalid/alignment.json", "oss://bucket/a?token=x"]
)
def test_unsupported_alignment_path_fails_before_io(path):
    registry = create_builtin_registry()
    with pytest.raises(ConfigurationError, match="alignment_path"):
        registry.validate_parameters(
            "robot_alignment",
            kind=ComponentKind.OPERATOR,
            parameters={
                "alignment_path": path,
            },
        )


def test_invalid_file_is_rejected_before_bootstrap_or_component_construction(tmp_path, monkeypatch):
    from tests.deployment_fixtures import deployment_document

    from recipe.deployment import DeploymentProfile
    from recipe.govern.runtime import RuntimeBootstrapCompiler
    from recipe.govern.spec import GovernSpec

    path = tmp_path / "bad.json"
    path.write_text("[]")
    leaf = GovernSpec.from_dict(
        {
            "name": "align",
            "reader": {"type": "lerobot", "paths": ["/must-not-read"]},
            "pipeline": [{"robot_alignment": {"alignment_path": str(path)}}],
            "writer": {"type": "governance_sidecar"},
        }
    )

    def forbidden(*args, **kwargs):
        pytest.fail("invalid file reached construction or bootstrap")

    monkeypatch.setattr(ComponentRegistry, "create", forbidden)
    monkeypatch.setattr(RuntimeBootstrapCompiler, "compile", forbidden)
    with pytest.raises(ConfigurationError, match="alignment"):
        prepare_govern(
            RunRequest(
                leaf,
                DeploymentProfile.from_dict(deployment_document(tmp_path)),
                run_id="invalid-file",
            ),
            environment={},
        )
