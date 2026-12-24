"""Optional, model-independent PyTorch consumption of an immutable local delivery.

Records and statistics retain the Training format's raw semantics. Sampling,
decoding, normalization and model-specific batching belong to the caller.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from copy import deepcopy
from multiprocessing.context import BaseContext
from operator import index as integer_index
from pathlib import Path
from typing import Any

from torch import Generator
from torch.utils.data import DataLoader, Dataset

from recipe.training._loader_lifecycle import _TrainingDataLoader
from recipe.training.local_samples import LocalTrainingSamples


class TrainingDataset(Dataset[dict[str, Any]]):  # type: ignore[misc]
    """Read raw six-field records without transformations or implicit sampling.

    Construction validates metadata, then closes the temporary reader. Each
    process lazily opens its own reader. ``sources`` exposes copies of the
    existing source/manifest/statistics metadata, in delivery order.

    Only trusted, immutable local deliveries are supported. Validation and I/O
    exceptions propagate; corrupt records are never randomly replaced.
    """

    def __init__(self, delivery: str | Path, *, include_trace: bool = False) -> None:
        if type(include_trace) is not bool:
            raise TypeError("include_trace must be boolean")
        self.include_trace = include_trace
        self.path = Path(delivery).resolve()
        reader = LocalTrainingSamples(self.path)
        try:
            if include_trace and any("trace" not in source for source in reader.sources):
                raise ValueError("requested trace is missing from delivery")
            self._digest: str = reader.value["digest"]
            self._sources = deepcopy(reader.sources)
            self._bounds = tuple(reader.bounds)
            self._embodiment_map = dict(reader.embodiment_map)
        finally:
            reader.close()
        self._reader: LocalTrainingSamples | None = None
        self._pid: int | None = None

    @property
    def sources(self) -> list[dict[str, Any]]:
        """Return detached source metadata, including weights and exact stats."""
        return deepcopy(self._sources)

    @property
    def bounds(self) -> tuple[int, ...]:
        return self._bounds

    @property
    def embodiment_map(self) -> dict[str, int]:
        return dict(self._embodiment_map)

    @property
    def normstats_paths_by_dataset(self) -> dict[str, Path]:
        """Return verified files for the algorithm's stats_path configuration."""
        return self._process_reader().normstats_paths_by_dataset

    @property
    def normstats_by_dataset(self) -> dict[str, Any]:
        return self._process_reader().normstats_by_dataset

    def __len__(self) -> int:
        return self._bounds[-1]

    def _process_reader(self) -> LocalTrainingSamples:
        pid = os.getpid()
        if self._pid != pid:
            self.close()
        if self._reader is None:
            reader = LocalTrainingSamples(self.path)
            if reader.value["digest"] != self._digest:
                reader.close()
                raise ValueError("local delivery changed after Dataset construction")
            self._reader, self._pid = reader, pid
        return self._reader

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = integer_index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        reader = self._process_reader()
        record = reader[index]
        if self.include_trace:
            record["trace"] = reader.read_trace(index)
        return record

    def close(self) -> None:
        """Close this process's reader; a subsequent access reopens it lazily.

        Does not shut down DataLoader workers or delete delivery files. Worker
        lifetime is owned by the native DataLoader, not the parent Dataset.
        """
        if self._reader is not None:
            self._reader.close()
        self._reader, self._pid = None, None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.update(_reader=None, _pid=None)
        return state


def collate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve record order, bytes, native dimensions and Python value types."""
    return records


def build_dataloader(
    dataset: Dataset[Any],
    *,
    sampler: Iterable[int],
    batch_size: int,
    num_workers: int = 0,
    collate_fn: Callable[[list[Any]], Any] = collate_records,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    pin_memory: bool = False,
    drop_last: bool = False,
    generator: Generator | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    multiprocessing_context: str | BaseContext | None = None,
) -> DataLoader[Any]:
    """Build an ordered DataLoader with an explicit caller-owned sampler.

    No shuffle, reweighting, seeding or epoch/rank management is added. None is
    not a sampler. The caller's callbacks and generator are passed unchanged.
    Final cleanup finishes pending result transfers without dispatching samples.
    Use native DataLoader directly for batch_sampler or other advanced options.
    """
    if sampler is None:
        raise ValueError("sampler must be explicit (use SequentialSampler for sequential reads)")
    if collate_fn is None:
        raise ValueError("collate_fn must be explicit; use collate_records for raw records")
    if num_workers == 0 and (
        prefetch_factor is not None or persistent_workers or multiprocessing_context is not None
    ):
        raise ValueError("prefetch, persistent workers and process context require num_workers > 0")
    return _TrainingDataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=worker_init_fn,
        multiprocessing_context=multiprocessing_context,
    )
