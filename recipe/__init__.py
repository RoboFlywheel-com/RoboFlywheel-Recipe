"""RoboFlywheel Curator public package."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

__version__ = "0.1.0.dev1"

if TYPE_CHECKING:
    from recipe.execution_result import RecipeExecutionResult


def run(
    recipe: str | Path,
    deployment: str | Path,
    *,
    execution_id: str | None = None,
    modules: Sequence[str] | None = None,
    stage_files: Sequence[str | Path] = (),
    result_consumer: str | None = None,
    configuration_timeout: float | None = None,
) -> RecipeExecutionResult:
    """Run selected modules of one full Recipe Execution."""

    from recipe.configuration_source import DEFAULT_CONFIGURATION_TIMEOUT
    from recipe.execution import run_recipe

    return run_recipe(
        recipe,
        deployment,
        execution_id=execution_id,
        modules=modules,
        stage_files=stage_files,
        result_consumer=result_consumer,
        configuration_timeout=(
            DEFAULT_CONFIGURATION_TIMEOUT
            if configuration_timeout is None
            else configuration_timeout
        ),
    )


__all__ = ["__version__", "run"]
