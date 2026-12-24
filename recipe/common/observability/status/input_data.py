"""Dataset-metadata input duration summaries produced during Reader planning."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast


@dataclass(frozen=True, slots=True)
class InputRootDataSummary:
    input_root_uri: str
    dataset_count: int = 0
    episode_count: int = 0
    known_duration_seconds: float = 0.0
    unknown_duration_datasets: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.input_root_uri, str) or not self.input_root_uri:
            raise ValueError("input_root_uri must be non-empty")
        for name in ("dataset_count", "episode_count", "unknown_duration_datasets"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.unknown_duration_datasets > self.dataset_count:
            raise ValueError("unknown_duration_datasets exceeds dataset_count")
        if (
            not isinstance(self.known_duration_seconds, (int, float))
            or isinstance(self.known_duration_seconds, bool)
            or not math.isfinite(self.known_duration_seconds)
            or self.known_duration_seconds < 0
        ):
            raise ValueError("known_duration_seconds must be finite and non-negative")

    def totals(self) -> dict[str, object]:
        complete = self.unknown_duration_datasets == 0
        return {
            "dataset_count": self.dataset_count,
            "episode_count": self.episode_count,
            "known_duration_seconds": self.known_duration_seconds,
            "unknown_duration_datasets": self.unknown_duration_datasets,
            "duration_seconds": self.known_duration_seconds if complete else None,
            "complete": complete,
        }

    def to_dict(self) -> dict[str, object]:
        return {"input_root_uri": self.input_root_uri, **self.totals()}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> InputRootDataSummary:
        result = cls(
            input_root_uri=cast(str, raw["input_root_uri"]),
            dataset_count=cast(int, raw["dataset_count"]),
            episode_count=cast(int, raw["episode_count"]),
            known_duration_seconds=cast(float, raw["known_duration_seconds"]),
            unknown_duration_datasets=cast(int, raw["unknown_duration_datasets"]),
        )
        if result.to_dict() != raw:
            raise ValueError("input root summary totals differ")
        return result


@dataclass(frozen=True, slots=True)
class InputDataSummary:
    roots: tuple[InputRootDataSummary, ...]

    def __post_init__(self) -> None:
        uris = tuple(root.input_root_uri for root in self.roots)
        if len(set(uris)) != len(uris):
            raise ValueError("input data summary contains duplicate roots")

    def to_dict(self) -> dict[str, object]:
        total = InputRootDataSummary(
            "total",
            dataset_count=sum(root.dataset_count for root in self.roots),
            episode_count=sum(root.episode_count for root in self.roots),
            known_duration_seconds=math.fsum(root.known_duration_seconds for root in self.roots),
            unknown_duration_datasets=sum(root.unknown_duration_datasets for root in self.roots),
        )
        return {
            "schema_version": "input-data-summary/v1",
            "scope": "reader_plan",
            "roots": [root.to_dict() for root in self.roots],
            "total": total.totals(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> InputDataSummary:
        roots = raw.get("roots")
        if not isinstance(roots, list) or any(not isinstance(root, Mapping) for root in roots):
            raise ValueError("input data summary roots must be objects")
        result = cls(tuple(InputRootDataSummary.from_dict(root) for root in roots))
        if result.to_dict() != raw:
            raise ValueError("input data summary schema or totals differ")
        return result


def load_input_data_summary(run_directory: Path) -> InputDataSummary | None:
    path = run_directory / "input-data-summary.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("input data summary must be an object")
    return InputDataSummary.from_dict(raw)


def log_input_data_summary(
    logger: logging.Logger, summary: InputDataSummary | None, *, run_id: str
) -> None:
    if summary is None:
        logger.info(
            "input data duration unavailable run_id=%s: frozen plan has no metadata summary",
            run_id,
            extra={"event": "run.input_data.total", "component": "runtime"},
        )
        return
    rows = [(root.input_root_uri, root.totals()) for root in summary.roots]
    rows.append(("total", cast(dict[str, object], summary.to_dict()["total"])))
    for root_uri, totals in rows:
        seconds = cast(float | None, totals["duration_seconds"])
        logger.info(
            "input data summary run_id=%s input_root_uri=%s datasets=%d episodes=%d "
            "data_duration_seconds=%s data_duration_hours=%s "
            "known_duration_seconds=%.3f unknown_duration_datasets=%d",
            run_id,
            root_uri,
            totals["dataset_count"],
            totals["episode_count"],
            "unknown" if seconds is None else f"{seconds:.3f}",
            "unknown" if seconds is None else f"{seconds / 3600:.6f}",
            totals["known_duration_seconds"],
            totals["unknown_duration_datasets"],
            extra={
                "event": "run.input_data.total" if root_uri == "total" else "run.input_data.root",
                "component": "runtime",
            },
        )
