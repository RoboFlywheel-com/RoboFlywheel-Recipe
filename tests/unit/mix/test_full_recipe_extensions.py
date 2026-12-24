"""Additive full Recipe validation; unchanged leaves and fail-fast parameter binding."""

from copy import deepcopy

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def test_training_extensions_preserve_positional_result_arguments():
    from recipe.execution_coordinator import (
        ModuleExecutionResult,
        RecipeExecutionResult,
    )
    from recipe.govern.governance.schema import GovernanceCounts

    counts = GovernanceCounts(active=2, filtered=1, failed=0)
    result = ModuleExecutionResult("receipt", False, None, None, counts, None)
    assert result.counts == counts
    assert result.training_sample_digest is None
    assert ModuleExecutionResult.from_dict(result.to_dict()) == result
    summary = {"counts": counts.to_dict()}
    execution = RecipeExecutionResult("execution", "executed", {}, {}, None, summary)
    assert execution.summary == summary
    assert execution.training is None


def document():
    return {
        "recipe": {"name": "test", "schema_version": "1.0"},
        "govern": {
            "arms": {
                "reader": {"type": "lerobot", "paths": ["fixture"]},
                "pipeline": [{"example_tag": {"tag": "reviewed"}}],
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        },
        "mixes": {"one": {"sources": [{"use": "arms", "weight": 1}]}},
    }


def test_extensions_leave_original_leaf_parameters_unchanged():
    raw = document()
    original = Recipe.from_dict(raw)
    from tests.unit.training.test_samples import sample_spec

    spec = sample_spec()
    spec["use"] = "one"
    spec["bindings"] = {"arms": spec["bindings"]["source"]}
    raw["training"] = {"train": spec}
    raw["mixes"]["one"]["sources"][0].update(frac=0.3, seed=42)
    parsed = Recipe.from_dict(raw)
    assert parsed.govern == original.govern
    assert Recipe.from_dict(parsed.to_dict()).to_dict() == parsed.to_dict()
    assert parsed.mixes[0][1].normalized_weights() == ("1",)


@pytest.mark.parametrize(
    "patch",
    [
        {"frac": -1},
        {"frac": 1.1},
        {"frac": float("nan")},
        {"frac": True},
        {"seed": "42"},
        {"seed": True},
        {"normalization": None},
        {"normalization": "missing"},
        {"unknown": 1},
    ],
)
def test_invalid_selection_rejected_during_loading(patch):
    raw = document()
    raw["mixes"]["one"]["sources"][0].update(patch)
    with pytest.raises(ConfigurationError):
        Recipe.from_dict(raw)


@pytest.mark.parametrize("key", ["samples", "normalization_profiles"])
def test_retired_top_level_keys_are_rejected(key):
    raw = document()
    raw[key] = {}
    with pytest.raises(ConfigurationError, match="unknown"):
        Recipe.from_dict(raw)


def test_govern_statistics_remain_independent_of_normalization():
    raw = document()
    fields = {"action": {"components": [{"name": "x", "unit": "test_only"}]}}
    raw["govern"]["arms"]["statistics"] = {"fields": fields}
    parsed = Recipe.from_dict(raw)
    assert parsed.govern[0][1].pipeline[-1].type == "field_statistics"
    duplicate = deepcopy(raw)
    duplicate["govern"]["arms"]["pipeline"].append({"field_statistics": {"fields": fields}})
    with pytest.raises(ConfigurationError, match="duplicate"):
        Recipe.from_dict(duplicate)
