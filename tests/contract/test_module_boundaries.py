from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage.config import StorageProfile
from recipe.schema import Recipe


def _imports(path: Path):
    tree = ast.parse(path.read_text())
    package = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
    if path.name != "__init__.py":
        package = package.rsplit(".", 1)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = importlib.util.resolve_name("." * node.level + module, package)
            yield module
        elif isinstance(node, ast.Call):
            name = (
                node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            )
            if name in {"import_module", "__import__"} and node.args:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    yield argument.value


def test_runtime_package_does_not_import_checkout_only_modules() -> None:
    checkout_only = {"tools", "examples", "tests", "internal"}
    violations = [
        (str(path), module)
        for path in Path("recipe").rglob("*.py")
        for module in _imports(path)
        if module.split(".", 1)[0] in checkout_only
    ]
    assert not violations


@pytest.mark.parametrize("area", ["common", "executor", "mix", "training"])
def test_module_ownership_includes_type_and_dynamic_imports(area: str) -> None:
    forbidden = {
        "executor": ("recipe.govern", "recipe.mix", "recipe.training"),
        "mix": (
            "recipe.schema",
            "recipe.loader",
            "recipe.execution",
            "recipe.execution_bootstrap",
            "recipe.execution_coordinator",
            "recipe.govern.runtime",
            "recipe.govern.pipeline",
            "recipe.govern.checkpoint",
            "recipe.govern.stages",
            "recipe.executor",
        ),
        "training": (
            "recipe.schema",
            "recipe.loader",
            "recipe.execution",
            "recipe.execution_bootstrap",
            "recipe.execution_coordinator",
            "recipe.govern.runtime",
            "recipe.govern.pipeline",
            "recipe.govern.checkpoint",
            "recipe.govern.stages",
        ),
    }
    violations = []
    for path in Path("recipe", area).rglob("*.py"):
        for module in _imports(path):
            if area == "common":
                invalid = module.startswith("recipe.") and not module.startswith("recipe.common.")
            else:
                invalid = any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in forbidden[area]
                )
            if invalid:
                violations.append(f"{path}: {module}")
    assert not violations, "\n".join(violations)


def test_retired_python_packages_have_no_aliases() -> None:
    for module in (
        "curator",
        "recipe.application",
        "recipe.export",
        "recipe.core",
        "recipe.export_driver",
    ):
        assert importlib.util.find_spec(module) is None


@pytest.mark.parametrize("retired", ["export", "training_samples"])
def test_retired_training_fields_are_rejected(retired: str) -> None:
    from tests.unit.recipe.test_full_recipe import _document

    raw = _document()
    raw[retired] = {}
    with pytest.raises(ConfigurationError, match=f"unknown fields.*{retired}"):
        Recipe.from_dict(raw)
    with pytest.raises(ValueError, match=f"unknown fields.*{retired}"):
        StorageProfile.from_dict({retired: {"store": "output"}})
    recipe = Recipe.from_dict(_document())
    with pytest.raises(ConfigurationError, match="unknown or unsupported"):
        recipe.select([retired])


def test_pass2_control_descriptor_uses_shared_episode_count_contract() -> None:
    from recipe.executor.base import _episode_count
    from recipe.govern.stages.readers.ref_source import Pass2PlanShardTask

    task = Pass2PlanShardTask(
        plan_uri="file:///plan",
        logical_shard_id="shard-0",
        sha256="a" * 64,
        row_count=1,
        dataset_id="dataset",
        first_source_order=0,
        last_source_order=0,
        pending_episode_uids=("episode",),
    )
    assert task.episode_uids == ()
    assert _episode_count(task) == 0


@pytest.mark.parametrize("module", ["recipe.mix.mix", "recipe.training.driver"])
def test_domain_imports_do_not_load_govern_runtime_or_recipe_assembly(module: str) -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib, sys; "
                f"importlib.import_module({module!r}); "
                "forbidden = ('recipe.govern.runtime', 'recipe.govern.pipeline', "
                "'recipe.govern.checkpoint', 'recipe.execution_bootstrap', "
                "'recipe.execution_coordinator', "
                "'recipe.execution', 'recipe.schema'); "
                "loaded = [name for name in sys.modules if any("
                "name == prefix or name.startswith(prefix + '.') for prefix in forbidden)]; "
                "assert not loaded, loaded"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
