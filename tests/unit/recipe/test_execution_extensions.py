import json
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document
from tests.unit.recipe.test_execution_coordinator import FakeDriver

from recipe.common.core.errors import ConfigurationError
from recipe.deployment import DeploymentProfile, load_deployment_profile
from recipe.execution_context import register_execution
from recipe.execution_coordinator import RecipeExecutionCoordinator
from recipe.execution_extensions import prepare_execution_extensions
from recipe.schema import Recipe
from recipe.stage_extensions import ExtensionSet, StageExtensionFile

STAGE = Path(__file__).resolve().parents[2] / "fixtures/stages/recovery_probe.py"


def recipe_for(name="quality", stage="customer_quality"):
    return Recipe.from_dict(
        {
            "recipe": {"name": "external", "schema_version": "1.0"},
            "govern": {
                name: {
                    "reader": {"type": "lerobot", "paths": ["file:///data/a"]},
                    "pipeline": [{stage: {}}],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )


def test_author_effective_path_resolution_and_old_encoding(tmp_path):
    raw = deployment_document(tmp_path)
    previous = DeploymentProfile.from_dict(raw)
    assert "stage_extensions" not in previous.to_dict()["runtime"]
    assert "stage_extensions" not in previous.to_effective_dict()["runtime"]
    raw["runtime"]["stage_extensions"] = {"contract_version": 1, "files": [{"path": "stage.py"}]}
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(raw))
    profile = load_deployment_profile(path)
    assert profile.runtime.stage_extensions.files[0].path == tmp_path / "stage.py"
    assert profile.to_dict()["runtime"]["stage_extensions"]["files"][0]["path"] == str(
        tmp_path / "stage.py"
    )


def test_frozen_recovery_removal_changed_source_and_corruption(tmp_path):
    source = tmp_path / "stage.py"
    source.write_bytes(STAGE.read_bytes())
    extensions = ExtensionSet.from_files([source])
    root = tmp_path / "executions/shared"
    driver = FakeDriver()
    RecipeExecutionCoordinator(
        recipe=recipe_for(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=driver,
        extensions=extensions,
    ).run(execution_id="shared")
    source.unlink()
    recovered = prepare_execution_extensions(root, [])
    assert recovered.bundles == extensions.bundles
    recovered = prepare_execution_extensions(
        root, [], configured_files=[StageExtensionFile(source)]
    )
    assert recovered.bundles == extensions.bundles
    with pytest.raises(ConfigurationError, match="regular .py file"):
        prepare_execution_extensions(root, [source])
    with pytest.raises(ConfigurationError, match="regular .py file"):
        prepare_execution_extensions(
            root, [], configured_files=[StageExtensionFile(tmp_path / "unknown.py")]
        )
    register_execution(root, recipe_for(), "shared")
    assert json.loads((root / "execution-plan.json").read_text())["stage_extensions"]
    source.write_bytes(STAGE.read_bytes() + b"\n# changed\n")
    with pytest.raises(ConfigurationError, match="old SHA.*new SHA.*new execution_id"):
        prepare_execution_extensions(root, [source])
    bundle_source = next((root / "extensions").rglob("stage.py"))
    bundle_source.write_bytes(b"corrupted")
    with pytest.raises(ConfigurationError):
        prepare_execution_extensions(root, [STAGE])


def test_append_unrelated_extension_preserves_original_module_refs(tmp_path):
    first = ExtensionSet.from_files([STAGE])
    driver = FakeDriver()
    kwargs = dict(deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver)
    RecipeExecutionCoordinator(recipe=recipe_for(), extensions=first, **kwargs).run(
        execution_id="shared"
    )
    root = tmp_path / "executions/shared"
    original = json.loads((root / "execution-plan.json").read_text())["stage_extensions"]
    second_file = tmp_path / "second.py"
    second_file.write_bytes(STAGE.read_bytes().replace(b"customer_quality", b"customer_second"))
    combined = prepare_execution_extensions(root, [second_file])
    document = recipe_for().to_dict()
    document["govern"].update(recipe_for("second", "customer_second").to_dict()["govern"])
    result = RecipeExecutionCoordinator(
        recipe=Recipe.from_dict(document), extensions=combined, **kwargs
    ).run(execution_id="shared")
    assert result.status == "executed"
    assert len(driver.calls) == 2
    current = json.loads((root / "execution-plan.json").read_text())["stage_extensions"]
    assert current["govern.quality"] == original["govern.quality"]
    assert current["govern.second"] != current["govern.quality"]


def test_standalone_govern_freezes_code_and_recovers_without_source(tmp_path):
    from tests.lerobot_test_data import write_lerobot_dataset

    from recipe.govern.execution import RunRequest, prepare_govern
    from recipe.govern.spec import GovernSpec

    data = tmp_path / "data"
    write_lerobot_dataset(data)
    raw = deployment_document(tmp_path / "workspace", source=data.as_uri())
    source = tmp_path / "user.py"
    source.write_bytes(STAGE.read_bytes())
    raw["runtime"]["stage_extensions"] = {"contract_version": 1, "files": [{"path": str(source)}]}
    profile = DeploymentProfile.from_dict(raw)
    leaf = recipe_for().to_dict()["govern"]["quality"]
    leaf["name"] = "standalone"
    leaf["reader"]["paths"] = [str(data)]
    request = RunRequest(recipe=GovernSpec.from_dict(leaf), deployment=profile, run_id="standalone")
    prepared = prepare_govern(request, environment={})
    root = prepared.runtime_context.layout.directory
    prepared.close()
    assert len(list((root / "extensions").rglob("stage.py"))) == 1
    source.unlink()
    recovered = prepare_govern(request, environment={})
    recovered.close()
    source.write_bytes(STAGE.read_bytes() + b"\n# changed standalone\n")
    with pytest.raises(ConfigurationError, match="new execution_id"):
        prepare_govern(request, environment={})
