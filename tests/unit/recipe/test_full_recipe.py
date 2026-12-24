from __future__ import annotations

from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.execution_identity import parse_private_run_id, private_run_id
from recipe.executor.flow_control import (
    ActorPoolProfile,
    RayDataExecutionProfile,
    StageFlowOverride,
)
from recipe.govern.registry import create_builtin_registry
from recipe.loader import load_recipe
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def _document() -> dict[str, object]:
    return {
        "recipe": {"name": "training", "schema_version": "1.0"},
        "govern": {
            "a": {
                "reader": {"type": "lerobot", "paths": ["data/a"]},
                "pipeline": [],
                "writer": {"type": "governance_sidecar"},
            },
            "b": {
                "reader": {"type": "lerobot", "paths": ["data/b"]},
                "pipeline": [],
                "writer": {"type": "governance_sidecar"},
            },
        },
    }


def test_full_recipe_round_trip_and_selection() -> None:
    recipe = Recipe.from_dict(_document())
    assert Recipe.from_dict(recipe.to_dict()).digest == recipe.digest
    assert tuple(name for name, _ in recipe.select(None)) == ("a", "b")
    assert tuple(name for name, _ in recipe.select(["govern.b"])) == ("b",)
    with pytest.raises(ConfigurationError, match="unknown or unsupported"):
        recipe.select(["mixes.other"])
    with pytest.raises(ConfigurationError, match="sample selector requires"):
        recipe.select(["training"])


def test_video_downsample_is_frozen_per_govern_and_validated() -> None:
    document = _document()
    document["govern"]["a"]["video_downsample"] = {  # type: ignore[index]
        "enabled": True,
        "threshold": 1080,
        "target_resolution": [1280, 720],
        "path": "downsampled",
    }
    recipe = Recipe.from_dict(document)
    assert dict(recipe.govern)["a"].video_downsample.enabled
    assert not dict(recipe.govern)["b"].video_downsample.enabled
    assert Recipe.from_dict(recipe.to_dict()).digest == recipe.digest
    assert recipe.digest != Recipe.from_dict(_document()).digest
    document["govern"]["a"]["video_downsample"]["path"] = "../escape"  # type: ignore[index]
    with pytest.raises(ConfigurationError, match="relative cache path"):
        Recipe.from_dict(document)


def test_full_recipe_applies_raw_override_before_defaults_and_resolves_paths(
    tmp_path: Path,
) -> None:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(_document()), encoding="utf-8")
    recipe = load_recipe(path, overrides=["govern.a.reader.paths.0=data/changed"])
    assert recipe.govern[0][1].reader_paths == (str(tmp_path / "data/changed"),)
    with pytest.raises(ConfigurationError, match="unknown --set path"):
        load_recipe(path, overrides=["govern.a.failure_policy.mode=terminate"])


def test_full_recipe_validates_mix_and_rejects_deferred_sections() -> None:
    document = _document()
    document["mixes"] = {
        "base": {"sources": [{"use": "a", "weight": 2}, {"use": "b", "weight": 1}]}
    }
    recipe = Recipe.from_dict(document)
    assert recipe.select_mixes(["mix.base"])[0][1].normalized_weights() == (
        "0.6666666666666666666666666667",
        "0.3333333333333333333333333333",
    )
    assert recipe.select(["mix.base"]) == ()
    assert Recipe.from_dict(recipe.to_dict()).digest == recipe.digest
    document["mixes"] = {"base": {"sources": [{"use": "missing", "weight": 1}]}}
    with pytest.raises(ConfigurationError, match="unknown or duplicate"):
        Recipe.from_dict(document)
    document.pop("mixes")
    document["training_samples"] = {}
    with pytest.raises(ConfigurationError, match="unknown fields"):
        Recipe.from_dict(document)
    document.pop("training_samples")
    document["govern"]["a"]["outputs"] = {}  # type: ignore[index]
    with pytest.raises(ConfigurationError, match="unknown fields"):
        Recipe.from_dict(document)


def test_out_of_range_integer_fraction_is_a_configuration_error() -> None:
    document = _document()
    document["mixes"] = {"base": {"sources": [{"use": "a", "frac": 10**400}]}}
    with pytest.raises(ConfigurationError, match="frac"):
        Recipe.from_dict(document)


def test_private_run_id_is_reversible_and_rejects_overlength() -> None:
    assert private_run_id("a_b", "c") == "a_b.c"
    assert private_run_id("a", "b_c") == "a.b_c"
    assert parse_private_run_id("a_b.c") == ("a_b", "c")
    assert parse_private_run_id("a.b_c") == ("a", "b_c")
    with pytest.raises(ConfigurationError, match="execution_id.govern_name"):
        parse_private_run_id("g11_oss-100-001_hundred_columns")
    with pytest.raises(ConfigurationError, match="128-character"):
        private_run_id("e" * 123, "govern")


def test_duplicate_components_have_distinct_indexed_stage_addresses() -> None:
    document = _document()
    document["govern"]["a"]["pipeline"] = [  # type: ignore[index]
        {"example_tag": {"tag": "first"}},
        {"example_tag": {"tag": "second"}},
    ]
    recipe = Recipe.from_dict(document)
    registry = create_builtin_registry()
    addresses = recipe.stage_addresses(registry)
    assert "govern.a/pipeline.0.example_tag" in addresses
    assert "govern.a/pipeline.1.example_tag" in addresses
    plan = recipe.govern[0][1].compile_plan(registry)
    assert "govern.a/pipeline.0.example_tag" in {stage.name for stage in plan.stages}
    assert "govern.a/pipeline.1.example_tag" in {stage.name for stage in plan.stages}
    recipe.validate_stage_overrides(registry, {"govern.a/pipeline.1.example_tag": object()})
    with pytest.raises(ConfigurationError, match="ambiguous Stage selector"):
        recipe.validate_stage_overrides(registry, {"govern.a/pipeline.example_tag": object()})


def test_full_recipe_rejects_wrong_stage_override_kind_before_executor() -> None:
    document = _document()
    document["govern"]["a"]["pipeline"] = [{"example_tag": {"tag": "first"}}]  # type: ignore[index]
    recipe = Recipe.from_dict(document)
    registry = create_builtin_registry()
    address = "govern.a/pipeline.0.example_tag"
    profile = RayDataExecutionProfile(
        stage_overrides={address: StageFlowOverride(actor_pool=ActorPoolProfile.fixed(1))}
    )
    with pytest.raises(ConfigurationError, match="cannot set actor_pool"):
        recipe.validate_stage_overrides(registry, profile.stage_overrides, profile)


def test_dataset_sink_has_independent_stage_override_address() -> None:
    document = _document()
    document["govern"]["a"]["pipeline"] = [  # type: ignore[index]
        {"example_dataset_output": {}}
    ]
    recipe = Recipe.from_dict(document)
    registry = create_builtin_registry()
    address = "govern.a/dataset_sink"
    assert address in recipe.stage_addresses(registry)
    profile = RayDataExecutionProfile(
        stage_overrides={address: StageFlowOverride(task_pool_max_workers=2)}
    )
    recipe.validate_stage_overrides(registry, profile.stage_overrides, profile)
    invalid = RayDataExecutionProfile(
        stage_overrides={address: StageFlowOverride(actor_pool=ActorPoolProfile.fixed(1))}
    )
    with pytest.raises(ConfigurationError, match="cannot set actor_pool"):
        recipe.validate_stage_overrides(registry, invalid.stage_overrides, invalid)


def test_small_recipe_requires_explicit_context_and_does_not_select_inherited_modules() -> None:
    context = Recipe.from_dict(_document())
    small = {
        "recipe": {"name": context.name, "schema_version": "1.0"},
        "mixes": {"new": {"sources": [{"use": "a"}]}},
    }
    with pytest.raises(ConfigurationError, match="explicit execution_id"):
        Recipe.from_dict(small)
    resolved = Recipe.from_dict(small, context=context)
    assert resolved.select(None) == ()
    assert [name for name, _ in resolved.select_mixes(None)] == ["new"]
    assert [name for name, _ in resolved.select(["govern.a"])] == ["a"]
    small["recipe"]["name"] = "different"
    with pytest.raises(ConfigurationError, match="recipe.name differs.*new execution_id"):
        Recipe.from_dict(small, context=context)


def test_recipe_digest_uses_the_canonical_serializer() -> None:
    from recipe.common.core.contracts import digest as canonical_digest

    document = _document()
    document["govern"]["a"]["reader"]["paths"] = ["data/中文数据集"]  # type: ignore[index]
    recipe = Recipe.from_dict(document)

    assert recipe.digest == canonical_digest(recipe.to_dict())
    assert Recipe.from_dict(recipe.to_dict()).digest == recipe.digest
