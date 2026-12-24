from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document
from tests.unit.recipe.test_full_recipe import _document

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.configuration import DeploymentProfile
from recipe.execution import run_recipe
from recipe.execution_context import module_configs
from recipe.execution_identity import private_run_id
from recipe.schema import Recipe


@pytest.mark.parametrize("view", ["author", "effective"])
def test_retired_storage_export_is_rejected(tmp_path: Path, view: str) -> None:
    raw = deployment_document(tmp_path)
    if view == "effective":
        raw = DeploymentProfile.from_dict(raw).to_dict()
    raw["storage"]["export"] = {"shard_size_mib": 256}
    with pytest.raises((ConfigurationError, ValueError), match="unknown.*export"):
        DeploymentProfile.from_dict(raw)


@pytest.mark.parametrize("legacy_location", ["snapshot", "registered_module"])
def test_old_export_execution_is_rejected_before_bootstrap_without_rewriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_location: str
) -> None:
    import recipe.execution_bootstrap as bootstrap

    def reject_bootstrap(*args, **kwargs):
        pytest.fail("retired Execution must fail before allocating runtime resources")

    monkeypatch.setattr(bootstrap, "compile_execution_bootstrap", reject_bootstrap)
    workspace = tmp_path / "workspace"
    root = workspace / "executions/old"
    root.mkdir(parents=True)
    document = _document()
    recipe = Recipe.from_dict(document)
    if legacy_location == "snapshot":
        document["export"] = {}
    else:
        configs = {**module_configs(recipe), "export.legacy": {}}
        (root / "execution-plan.json").write_text(
            json.dumps(
                {
                    "schema_version": "recipe-execution-plan/v1",
                    "execution_id": "old",
                    "recipe_digest": recipe.digest,
                    "module_configs": configs,
                    "modules": list(configs),
                    "private_run_ids": {
                        f"govern.{name}": private_run_id("old", name) for name, _ in recipe.govern
                    },
                }
            )
        )
    (root / "recipe.yaml").write_text(yaml.safe_dump(document))
    result = root / "modules/export/legacy/result.json"
    result.parent.mkdir(parents=True)
    result.write_text('{"historical_result": true}\n')
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(deployment_document(workspace)))
    with pytest.raises(
        ConfigurationError, match="(unknown fields|invalid registered module).*export"
    ):
        run_recipe(root / "recipe.yaml", deployment, execution_id="old", modules=["training"])
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert not (root / "modules/training").exists()
