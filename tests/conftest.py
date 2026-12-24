import pytest

import recipe.govern.registry


@pytest.fixture
def example_stage_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make synthetic Stages available to tests that use the production entry points."""
    monkeypatch.setattr(
        recipe.govern.registry,
        "_BUILTIN_PACKAGES",
        (*recipe.govern.registry._BUILTIN_PACKAGES, "tests.stage_fixtures"),
    )
