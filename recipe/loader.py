"""Full Recipe loading and execution for selected Govern modules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.overrides import apply_overrides
from recipe.common.core.registry import ComponentRegistry
from recipe.configuration_source import (
    DEFAULT_CONFIGURATION_TIMEOUT,
    configuration_location,
    read_configuration_text,
)
from recipe.govern.spec import _resolve_recipe_local_paths
from recipe.schema import Recipe


def load_recipe(
    path: str | Path,
    *,
    overrides: Sequence[str] = (),
    context: Recipe | None = None,
    modules: Sequence[str] | None = None,
    registry: ComponentRegistry | None = None,
    multipass_schedule: str | None = None,
    configuration_timeout: float = DEFAULT_CONFIGURATION_TIMEOUT,
) -> Recipe:
    """Apply existing-path overrides to raw YAML before strict schema parsing."""

    try:
        content, base = read_configuration_text(path, timeout=configuration_timeout)
        raw = yaml.safe_load(content)
    except OSError as error:
        raise ConfigurationError(
            f"failed to read Recipe YAML: {configuration_location(path)}"
        ) from error
    except yaml.YAMLError as error:
        raise ConfigurationError(f"invalid Recipe YAML: {error}") from error
    if not isinstance(raw, Mapping):
        raise ConfigurationError("full Recipe document must be a mapping")
    metadata = raw.get("recipe")
    if not isinstance(metadata, Mapping) or metadata.get("schema_version") != "1.0":
        raise ConfigurationError("public Recipe schema_version must be '1.0'")
    document = apply_overrides(raw, overrides)
    govern = document.get("govern")
    if isinstance(govern, Mapping):
        document["govern"] = {
            name: _resolve_recipe_local_paths(leaf, base=base)
            if isinstance(leaf, Mapping)
            else leaf
            for name, leaf in govern.items()
        }
    recipe = Recipe.from_dict(document, context=context)
    recipe = replace(
        recipe,
        govern=tuple(
            (name, replace(leaf, _configuration_base=base)) for name, leaf in recipe.govern
        ),
    )
    if registry is not None:
        if multipass_schedule is not None:
            for _, leaf in recipe.govern:
                leaf.validate_multipass_schedule(registry, multipass_schedule)
        registered = {} if context is None else dict(context.govern)
        selected = {name for name, _ in recipe.select(modules)} if registered else set()
        recipe = replace(
            recipe,
            govern=tuple(
                (
                    name,
                    leaf.with_component_defaults(
                        registry,
                        base=base,
                        frozen=None if name in selected else registered.get(name),
                    ),
                )
                for name, leaf in recipe.govern
            ),
        )
    if context is not None:
        from recipe.execution_context import validate_registered_modules

        validate_registered_modules(context, recipe)
    return recipe
