"""Bounded external merge sorting; run size and merge fan-in are deployment limits."""

from __future__ import annotations

import heapq
import json
import tempfile
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core.contracts import canonical_bytes, mapping


@dataclass(frozen=True, slots=True)
class TrainingResources:
    batch_size: int = 65_536
    sort_budget_bytes: int = 64 * 1024 * 1024
    merge_fan_in: int = 16

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x <= 0
            for x in (self.batch_size, self.sort_budget_bytes, self.merge_fan_in)
        ):
            raise ValueError("training resource limits must be positive integers")
        if self.merge_fan_in < 2:
            raise ValueError("merge_fan_in must be at least 2")

    @classmethod
    def from_dict(cls, raw: object) -> TrainingResources:
        return cls(
            **mapping(
                raw, "training resources", keys={"batch_size", "sort_budget_bytes", "merge_fan_in"}
            )
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "batch_size": self.batch_size,
            "sort_budget_bytes": self.sort_budget_bytes,
            "merge_fan_in": self.merge_fan_in,
        }


def external_sort(
    rows: Iterable[dict[str, Any]],
    *,
    key: Callable[[dict[str, Any]], Any],
    scratch: Path,
    resources: TrainingResources,
) -> Generator[dict[str, Any], None, None]:
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sort-", dir=scratch) as directory:
        root = Path(directory)
        runs: list[Path] = []
        buffer: list[tuple[Any, bytes]] = []
        size = 0

        def flush() -> None:
            nonlocal size
            if not buffer:
                return
            buffer.sort(key=lambda item: item[0])
            target = root / f"run-{len(runs):08d}"
            with target.open("wb") as output:
                for _, encoded in buffer:
                    output.write(encoded)
                    output.write(b"\n")
            runs.append(target)
            buffer.clear()
            size = 0

        for row in rows:
            order = key(row)
            encoded = canonical_bytes([order, row])
            # Budget the Python container overhead as well as serialized payload.
            size += len(encoded) * 2 + 256
            buffer.append((order, encoded))
            if size >= resources.sort_budget_bytes:
                flush()
        flush()
        generation = 0
        while len(runs) > 1:
            next_runs = []
            for offset in range(0, len(runs), resources.merge_fan_in):
                group = runs[offset : offset + resources.merge_fan_in]
                target = root / f"merge-{generation}-{offset}"
                with target.open("wb") as output:
                    for line in _merge(group):
                        output.write(line)
                next_runs.append(target)
                for path in group:
                    path.unlink()
            runs = next_runs
            generation += 1
        if runs:
            with runs[0].open("rb") as stream:
                for line in stream:
                    yield json.loads(line)[1]


def _merge(paths: list[Path]) -> Iterator[bytes]:
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open("rb")) for p in paths]
        heap: list[tuple[Any, int, bytes]] = []
        for index, stream in enumerate(streams):
            line = stream.readline()
            if line:
                heapq.heappush(heap, (json.loads(line)[0], index, line))
        while heap:
            _, index, line = heapq.heappop(heap)
            yield line
            following = streams[index].readline()
            if following:
                heapq.heappush(heap, (json.loads(following)[0], index, following))
