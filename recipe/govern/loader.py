"""Load an explicit single-Govern specification for Govern tools and execution."""

from __future__ import annotations

from collections.abc import Sequence

from recipe.govern.spec import GovernSpec


def load_govern_recipe(
    config_path: str,
    overrides: Sequence[str] = (),
) -> GovernSpec:
    """Apply overrides to author YAML before defaults are filled by Recipe."""

    return GovernSpec._from_yaml(config_path, overrides)
