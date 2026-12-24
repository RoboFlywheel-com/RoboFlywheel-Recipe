"""Layout-independent roots of the installed or source ``recipe`` package."""

from __future__ import annotations

from pathlib import Path

import recipe


def package_root() -> Path:
    """Return the directory holding this package's modules.

    Resolves to ``recipe/`` in a source checkout and to ``site-packages/recipe/``
    in an installed wheel, so callers never depend on the surrounding layout.
    """

    return Path(recipe.__file__).resolve().parent


def import_root() -> Path:
    """Return the directory that makes ``import recipe`` resolve to this package."""

    return package_root().parent
