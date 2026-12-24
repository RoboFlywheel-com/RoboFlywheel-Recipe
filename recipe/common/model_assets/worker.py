"""Run a Curator model Worker with the dependencies of its selected interpreter."""

from __future__ import annotations

import runpy
import sys
from importlib import import_module
from pathlib import Path


def worker_command(python: str, script: Path) -> list[str]:
    from recipe.common.core.layout import import_root

    return [python, "-I", "-B", "-X", "faulthandler", __file__, str(import_root()), str(script)]


if __name__ == "__main__":
    curator_root, script_name, *arguments = sys.argv[1:]
    # Bind just the selected Curator package. Its wheel can share a site-packages
    # directory with different versions of the model's dependencies.
    sys.path.insert(0, curator_root)
    import_module("recipe")
    sys.path.pop(0)
    sys.argv = [script_name, *arguments]
    runpy.run_path(script_name, run_name="__main__")
