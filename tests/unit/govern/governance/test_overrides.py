from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.overrides import apply_overrides, parse_override
from recipe.govern.loader import load_govern_recipe
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.usefixtures("example_stage_registry")

RECIPE_PATH = Path("tests/fixtures/recipes/minimal_lerobot.yaml")


def test_apply_overrides_preserves_yaml_value_types_and_list_paths() -> None:
    document = GovernSpec.from_yaml(RECIPE_PATH).to_dict()
    document["reader"]["max_episodes_per_task"] = 1

    updated = apply_overrides(
        document,
        (
            "reader.max_episodes_per_task=2",
            "failure_policy.allow_skip=true",
            "failure_policy.max_backoff_seconds=3.5",
            "pipeline.0.example_tag.tag=cli-tag",
        ),
    )

    assert updated["reader"]["max_episodes_per_task"] == 2
    assert updated["failure_policy"]["allow_skip"] is True
    assert updated["failure_policy"]["max_backoff_seconds"] == 3.5
    assert updated["pipeline"][0]["example_tag"]["tag"] == "cli-tag"
    assert document["reader"]["max_episodes_per_task"] == 1


def test_load_recipe_with_overrides_revalidates_the_result(tmp_path: Path) -> None:
    legacy_recipe = GovernSpec.from_yaml(RECIPE_PATH).to_dict()
    legacy_recipe["reader"]["max_episodes_per_task"] = 1
    legacy_recipe["reader"]["max_frames_per_task"] = None
    legacy_recipe["writer"]["format"] = "jsonl"
    recipe_path = tmp_path / "legacy-recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(legacy_recipe), encoding="utf-8")
    recipe = load_govern_recipe(
        str(recipe_path),
        ("writer.format=parquet", "reader.max_frames_per_task=20"),
    )

    assert recipe.writer.parameters["format"] == "parquet"
    assert recipe.reader.parameters["max_frames_per_task"] == 20

    with pytest.raises(ConfigurationError, match="positive integer"):
        load_govern_recipe(
            str(recipe_path),
            ("reader.max_episodes_per_task=false",),
        )


def test_load_recipe_with_overrides_rejects_default_only_paths(tmp_path: Path) -> None:
    raw = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    raw["reader"]["paths"] = ["relative-dataset"]
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    recipe = load_govern_recipe(str(recipe_path), ("reader.paths.0=changed-dataset",))
    assert recipe.reader_paths == (str(tmp_path / "changed-dataset"),)
    with pytest.raises(ConfigurationError, match="unknown --set path"):
        load_govern_recipe(str(recipe_path), ("failure_policy.allow_skip=true",))


def test_overrides_reject_unknown_or_malformed_paths() -> None:
    document = GovernSpec.from_yaml(RECIPE_PATH).to_dict()

    for override in (
        "writer.unknown=value",
        "pipeline.9.example_tag.tag=value",
        "pipeline.example_tag.tag=value",
        "writer..format=parquet",
        "missing-equals",
    ):
        with pytest.raises(ConfigurationError):
            apply_overrides(document, (override,))


def test_parse_override_accepts_structured_yaml_values() -> None:
    path, value = parse_override("reader.semantic_map={action: policy.action}")

    assert path == ("reader", "semantic_map")
    assert value == {"action": "policy.action"}
