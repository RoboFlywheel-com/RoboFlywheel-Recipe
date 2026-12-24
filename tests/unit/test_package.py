import subprocess
import sys
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from recipe import __version__


@pytest.mark.parametrize("extra", ["models", "media"])
def test_remote_embedding_transport_is_in_runtime_extras(extra: str) -> None:
    metadata = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    dependencies = metadata["project"]["optional-dependencies"][extra]
    names = {Requirement(requirement).name for requirement in dependencies}
    assert {"aiohttp", "aiodns"} <= names


def test_package_exposes_version() -> None:
    assert __version__ == "0.1.0.dev1"


def test_ray_extra_matches_certified_executor_version() -> None:
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    requirements = project["project"]["optional-dependencies"]["ray"]
    ray = next(req for req in map(Requirement, requirements) if req.name == "ray")
    assert ray.extras == {"default", "data"}
    assert str(ray.specifier) == "==2.58.0"


def test_hub_client_and_progress_dependency_stay_external() -> None:
    root = Path(__file__).resolve().parents[2]
    packages = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]
    assert {"huggingface-hub", "tqdm"}.isdisjoint(p["name"] for p in packages)


def test_linux_training_loader_locks_cpu_torch() -> None:
    root = Path(__file__).resolve().parents[2]
    packages = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]
    recipe = next(p for p in packages if p["name"] == "roboflywheel-recipe")
    (torch,) = (
        dep
        for dep in recipe["optional-dependencies"]["training-loader"]
        if dep["name"] == "torch"
        and ("marker" not in dep or Marker(dep["marker"]).evaluate({"sys_platform": "linux"}))
    )
    assert torch["source"]["registry"] == "https://download.pytorch.org/whl/cpu"
    assert torch["version"].endswith("+cpu")


def test_pipeline_public_package_imports_in_a_cold_interpreter() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import recipe.govern.pipeline; "
                "from recipe.govern.pipeline import PhysicalPlan, TaskPlanStore; "
                "assert PhysicalPlan is not None and TaskPlanStore is not None"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
