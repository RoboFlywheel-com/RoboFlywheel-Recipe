from pathlib import Path

OBSERVABILITY_PACKAGE = Path(__file__).parents[4] / "recipe" / "common" / "observability"


def test_observability_implementation_is_partitioned_by_domain() -> None:
    top_level_modules = {
        path.name for path in OBSERVABILITY_PACKAGE.glob("*.py") if path.name != "__init__.py"
    }

    assert top_level_modules == {"finalization_profile.py"}
    assert {
        "common",
        "diagnostics",
        "evidence",
        "logging",
        "metrics",
        "status",
    } <= {
        path.name
        for path in OBSERVABILITY_PACKAGE.iterdir()
        if path.is_dir() and not path.name.startswith("__")
    }
