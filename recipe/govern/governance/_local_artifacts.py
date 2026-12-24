"""Run-scoped retention of already verified Governance data files."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from recipe.common.core.errors import DataInvariantError


def retain_verified_data_files(
    paths: Iterable[Path],
    destination: Path | None,
) -> tuple[Path, ...]:
    """Atomically retain files for same-finalize consumers on the same filesystem/device."""

    if destination is None:
        return ()
    destination.mkdir(parents=True, exist_ok=True)
    retained: list[Path] = []
    for source in paths:
        target = destination / source.name
        if target.exists():
            raise DataInvariantError(f"retained Governance path already exists: {target}")
        os.replace(source, target)
        retained.append(target)
    return tuple(retained)
