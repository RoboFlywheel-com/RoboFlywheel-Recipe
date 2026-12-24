"""Core coordinator and schema rejection checks independent of private continuation tools."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError


def test_ordinary_export_entrypoints_remain_rejected(tmp_path):
    from recipe.deployment import DeploymentProfile
    from recipe.schema import Recipe

    with pytest.raises(ConfigurationError, match="export"):
        Recipe.from_dict(
            {
                "recipe": {"name": "old", "schema_version": "1.0"},
                "export": {"old": {}},
            }
        )
    document = deployment_document(tmp_path / "workspace")
    document["storage"]["export"] = {"store": "old"}
    with pytest.raises(ConfigurationError, match="export"):
        DeploymentProfile.from_dict(document)


def test_ordinary_coordinator_ignores_old_training_registration(tmp_path):
    from recipe.execution_context import register_execution
    from recipe.execution_coordinator import RecipeExecutionCoordinator
    from recipe.govern.governance.schema import GovernanceCounts
    from recipe.schema import Recipe

    recipe = Recipe.from_dict(
        {
            "recipe": {"name": "frozen_result", "schema_version": "1.0"},
            "govern": {
                "historical": {
                    "reader": {"type": "lerobot_repeat_benchmark", "paths": ["file:///data"]},
                    "pipeline": [],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )
    execution_id = "frozen-result"
    root = tmp_path / "executions" / execution_id
    register_execution(root, recipe, execution_id)
    result_path = root / "modules/govern/historical/result.json"
    result_path.parent.mkdir(parents=True)
    receipt_digest = "a" * 64
    original = json.dumps({"receipt_digest": receipt_digest, "reused": False}, indent=4).encode()
    result_path.write_bytes(original)
    registration = root / "training-continuations/historical.json"
    registration.parent.mkdir()
    registration.write_bytes(b"legacy-registration-is-not-a-runtime-input")
    verified = []

    class EnrichingDriver:
        def execute(self, *args, **kwargs):
            raise AssertionError("explicitly selecting committed Govern must not execute it")

        def verify(self, result, address):
            verified.append(address)
            assert result.receipt_digest == receipt_digest
            return replace(result, counts=GovernanceCounts(active=12, filtered=0, failed=0))

    result = RecipeExecutionCoordinator(
        recipe=recipe,
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=EnrichingDriver(),
    ).run(execution_id=execution_id, modules=["govern.historical"])
    assert result.status == "executed"
    assert verified == ["govern.historical"]
    assert result.receipts == {"govern.historical": receipt_digest}
    assert registration.read_bytes() == b"legacy-registration-is-not-a-runtime-input"
    assert json.loads(result_path.read_bytes())["counts"] == {
        "active": 12,
        "filtered": 0,
        "failed": 0,
    }
