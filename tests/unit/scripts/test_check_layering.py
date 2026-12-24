from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.check_layering import (
    LEAF_MODULES,
    STAGE_BACKEND_DEBT,
    check_leaves,
    check_stage_backends,
    discover_modules,
    find_cycles,
    runtime_edges,
)


def _tree(tmp_path: Path, files: dict[str, str]) -> dict[str, Path]:
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return discover_modules(tmp_path)


def test_deferred_and_type_only_imports_are_not_runtime_edges(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "a.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from recipe.b import Thing\n"
                "def load():\n"
                "    from recipe.c import other\n"
            ),
            "b.py": "Thing = object\n",
            "c.py": "other = object\n",
        },
    )

    assert runtime_edges(modules) == {}


def test_relative_imports_resolve_to_absolute_modules(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "pkg/__init__.py": "VERSION = 1\n",
            "pkg/a.py": "from . import b, VERSION\nfrom .b import Thing\n",
            "pkg/b.py": "Thing = object\n",
        },
    )

    edges = runtime_edges(modules)

    assert ("recipe.pkg.a", "recipe.pkg.b") in edges
    assert ("recipe.pkg.a", "recipe.pkg") in edges


def test_find_cycles_reports_a_runtime_cycle(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "a.py": "from recipe.b import thing\n",
            "b.py": "from recipe.a import other\n",
            "c.py": "from recipe.a import other\n",
        },
    )

    cycles = find_cycles(modules, runtime_edges(modules))

    assert cycles == [["recipe.a", "recipe.b"]]


def test_package_from_imports_expose_the_cycle_that_breaks_python(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path / "recipe",
        {
            "__init__.py": "",
            "a.py": "from recipe import b\nREADY = True\n",
            "b.py": "from . import a\nVALUE = a.READY\n",
        },
    )
    result = subprocess.run(
        [sys.executable, "-c", "from recipe import a"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "partially initialized" in result.stderr
    assert find_cycles(modules, runtime_edges(modules)) == [["recipe.a", "recipe.b"]]


def test_package_reexport_and_deferred_loaders_do_not_introduce_cycles(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "pkg/__init__.py": "from .reader import load, available\n",
            "pkg/reader.py": (
                "from importlib import import_module as get_module\n"
                "from . import config\n"
                "load = lambda: get_module('.backend', __package__)\n"
                "available = (get_module('.backend', __package__) for _ in config.names)\n"
            ),
            "pkg/config.py": "names = []\n",
            "pkg/backend.py": "from .reader import load\n",
        },
    )
    edges = runtime_edges(modules)
    assert ("recipe.pkg.reader", "recipe.pkg.config") in edges
    assert ("recipe.pkg.reader", "recipe.pkg.backend") not in edges
    assert find_cycles(modules, edges) == []
    assert ("recipe.pkg.reader", "recipe.pkg.backend") in runtime_edges(
        modules, include_deferred=True
    )


def test_only_statically_type_only_branches_are_skipped(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "probe.py": (
                "import typing as t\n"
                "from typing import TYPE_CHECKING as types_only\n"
                "from elsewhere import TYPE_CHECKING\n"
                "if t.TYPE_CHECKING and enabled:\n"
                "    if types_only:\n"
                "        import recipe.dead\n"
                "    import recipe.dead\n"
                "if not t.TYPE_CHECKING:\n"
                "    import recipe.live1\n"
                "else:\n"
                "    import recipe.dead\n"
                "if types_only or enabled:\n"
                "    import recipe.live2\n"
                "if TYPE_CHECKING:\n"
                "    import recipe.live3\n"
                "if 'TYPE_CHECKING' in flags:\n"
                "    import recipe.live4\n"
            ),
            "dead.py": "",
            **{f"live{i}.py": "" for i in range(1, 5)},
        },
    )
    assert runtime_edges(modules) == {
        ("recipe.probe", "recipe.live1"): [9],
        ("recipe.probe", "recipe.live2"): [13],
        ("recipe.probe", "recipe.live3"): [15],
        ("recipe.probe", "recipe.live4"): [17],
    }


def test_stage_runtime_dependencies_include_local_but_not_type_only_imports(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "__init__.py": "",
            "govern/stages/probe.py": (
                "import typing\n"
                "import importlib as loader\n"
                "def run():\n"
                "    from ... import executor\n"
                "    loader.import_module('optional_media')\n"
                "    loader.import_module(configured_name)\n"
                "async def setup():\n"
                "    if not typing.TYPE_CHECKING:\n"
                "        loader.import_module('recipe.deployment.worker')\n"
                "    else:\n"
                "        from recipe.deployment import typing_only\n"
            ),
            "govern/stages_extra/probe.py": "from recipe.executor import Backend\n",
            "govern/stages/similar.py": "import recipe.executor_utils\n",
            "executor/__init__.py": "",
            "executor_utils.py": "",
            "deployment/__init__.py": "",
            "deployment/worker.py": "",
            "deployment/typing_only.py": "",
        },
    )
    assert ("recipe.govern.stages.probe", "recipe.executor") not in runtime_edges(modules)
    failures, _ = check_stage_backends(runtime_edges(modules, include_deferred=True))
    assert len(failures) == 2
    assert any("recipe.executor at line(s) 4" in failure for failure in failures)
    assert any("recipe.deployment.worker at line(s) 9" in failure for failure in failures)


def test_existing_stage_debt_does_not_permit_another_backend_module(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "govern/stages/datasets/publication.py": (
                "from recipe.deployment import build_worker_stores\n"
                "from recipe.deployment.other import NewDependency\n"
            ),
            "deployment/__init__.py": "build_worker_stores = object()\n",
            "deployment/other.py": "NewDependency = object()\n",
        },
    )
    failures, _ = check_stage_backends(runtime_edges(modules))
    assert len(failures) == 1
    assert "recipe.deployment.other at line(s) 2" in failures[0]


def test_check_leaves_rejects_an_upward_import(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "common/__init__.py": "",
            "common/core/__init__.py": "",
            "common/core/errors.py": "",
            "common/core/contracts.py": "from recipe.common.storage import Store\n",
            "common/storage/__init__.py": "Store = object\n",
        },
    )

    failures = check_leaves(runtime_edges(modules))

    assert len(failures) == 1
    assert "recipe.common.core.contracts must stay a leaf" in failures[0]
    assert "recipe.common.storage" in failures[0]


def test_check_leaves_accepts_the_declared_contract_dependencies(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "common/__init__.py": "",
            "common/core/__init__.py": "",
            "common/core/errors.py": "",
            "common/core/contracts.py": (
                "from recipe.common.core.errors import ConfigurationError\n"
            ),
        },
    )

    assert check_leaves(runtime_edges(modules)) == []


def test_check_stage_backends_rejects_a_new_backend_import(tmp_path: Path) -> None:
    modules = _tree(
        tmp_path,
        {
            "govern/__init__.py": "",
            "govern/stages/__init__.py": "",
            "govern/stages/operators/__init__.py": "",
            "govern/stages/operators/new_stage.py": "from recipe.executor.cluster import Client\n",
            "govern/stages/datasets/__init__.py": "",
            "govern/stages/datasets/publication.py": (
                "from recipe.deployment import build_worker_stores\n"
            ),
            "govern/stages/operators/opensearch_embedding_similarity.py": (
                "from recipe.deployment.profiles import OpenSearchProfile\n"
            ),
            "govern/stages/readers/lerobot_remote.py": (
                "def run():\n    from recipe.deployment.worker import build_worker_stores\n"
            ),
            "govern/stages/readers/lerobot_v21.py": (
                "def run():\n    from recipe.deployment import build_worker_stores\n"
            ),
            "executor/__init__.py": "",
            "executor/cluster.py": "Client = object\n",
            "deployment/__init__.py": "build_worker_stores = object\n",
            "deployment/profiles.py": "OpenSearchProfile = object\n",
            "deployment/worker.py": "build_worker_stores = object\n",
        },
    )

    failures, stale = check_stage_backends(runtime_edges(modules, include_deferred=True))

    assert stale == []
    assert len(failures) == 1
    assert "recipe.govern.stages.operators.new_stage imports backend recipe.executor" in failures[0]


def test_check_stage_backends_rejects_a_stale_debt_entry(tmp_path: Path) -> None:
    modules = _tree(tmp_path, {"govern/__init__.py": "", "govern/stages/__init__.py": ""})

    failures, stale = check_stage_backends(runtime_edges(modules))

    assert failures == []
    assert len(stale) == len(STAGE_BACKEND_DEBT)
    assert all("remove it from STAGE_BACKEND_DEBT" in entry for entry in stale)


def test_repository_import_graph_passes_every_rule() -> None:
    modules = discover_modules(Path("recipe"))
    edges = runtime_edges(modules)

    assert find_cycles(modules, edges) == []
    assert check_leaves(edges) == []
    failures, stale = check_stage_backends(runtime_edges(modules, include_deferred=True))
    assert failures == []
    assert stale == []
    assert LEAF_MODULES["recipe"] == frozenset()
