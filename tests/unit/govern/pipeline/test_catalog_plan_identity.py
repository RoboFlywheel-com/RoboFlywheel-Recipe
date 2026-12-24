from __future__ import annotations

import pytest

from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def _recipe(*, enabled: bool, tag_key: str) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "catalog-identity",
            "reader": {"type": "lerobot", "paths": ["/input"]},
            "pipeline": [
                {
                    "example_tag": {"tag": "reviewed"},
                    "outputs": {
                        "tags": [
                            {"key": "approved", "catalog_visible": tag_key == "approved"},
                            {"key": "reviewed", "catalog_visible": tag_key == "reviewed"},
                        ]
                    },
                }
            ],
            "writer": {
                "type": "governance_sidecar",
                "format": "parquet",
                "catalog": {"enabled": enabled},
            },
        }
    )


def test_catalog_settings_are_visible_but_excluded_from_plan_fingerprint() -> None:
    first = _recipe(enabled=True, tag_key="reviewed")
    changed = _recipe(enabled=True, tag_key="approved")

    registry = create_builtin_registry()
    first_plan = first.compile_plan(registry)
    changed_plan = changed.compile_plan(registry)
    _, first_profile = first.resolve_governance_schema(first.bind(registry))
    _, changed_profile = changed.resolve_governance_schema(changed.bind(registry))

    assert first_plan.fingerprint == changed_plan.fingerprint
    assert (
        first_plan.to_dict()["recipe"]["pipeline"] != changed_plan.to_dict()["recipe"]["pipeline"]
    )
    assert (
        first_plan.stages[-1].component_parameters == changed_plan.stages[-1].component_parameters
    )
    assert first_profile.digest != changed_profile.digest
