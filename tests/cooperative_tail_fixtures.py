"""Isolated local Ray roots and healthy helper admission for cooperative execution tests."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest


@contextmanager
def cooperative_ray_environment() -> Iterator[tuple[str, dict[str, Any]]]:
    def _worker_memory_headroom() -> None:
        from recipe.executor import memory_pressure
        from recipe.executor.ray_data import cooperative_tail

        def healthy_memory():
            return memory_pressure.MemoryHeadroom(8 * 1024**3, 7 * 1024**3)

        # These cases exercise eligible helpers, including the separate parent and helper processes.
        memory_pressure.read_memory_headroom = healthy_memory
        cooperative_tail.read_memory_headroom = healthy_memory

    with (
        tempfile.TemporaryDirectory(prefix="rfc-tail-", dir="/tmp") as directory,
        pytest.MonkeyPatch.context() as environment,
    ):
        environment.setenv("RAY_TMPDIR", directory)
        environment.delenv("RAY_OVERRIDE_RESOURCES", raising=False)
        (Path(directory) / "ray").mkdir()
        yield directory, {"worker_process_setup_hook": _worker_memory_headroom}
