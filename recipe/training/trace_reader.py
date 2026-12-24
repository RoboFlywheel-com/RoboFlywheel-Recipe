"""Process-local, bounded random access to prepared trace sidecars."""

from __future__ import annotations

import bisect
from collections import OrderedDict
from typing import Any

import numpy as np

from recipe.common.core.contracts import digest
from recipe.training.trace_storage import TRACE_SCHEMA, read_trace_row, validate_trace_receipt

# The two open handles have their own metadata. Budget additional reusable
# footers by serialized bytes per worker, including those for closed shards.
_FOOTER_BUDGET = 16 * 1024**2


class LocalTraceReader:
    def __init__(self, samples: Any) -> None:
        self.samples = samples
        self.episodes: dict[int, Any] = {}
        self.receipts: dict[int, Any] = {}
        self.stops: dict[int, tuple[int, ...]] = {}
        self.footers: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self.footer_bytes = 0
        self.files: OrderedDict[tuple[int, int], Any] = OrderedDict()

    def _source(self, ordinal: int) -> dict[str, Any]:
        source: dict[str, Any] = self.samples.sources[ordinal]
        if "trace" not in source:
            raise ValueError("requested trace is missing from delivery")
        if ordinal not in self.receipts:
            receipt = self.samples.read_json(source["trace"]["receipt"])
            validate_trace_receipt(receipt)
            manifest = source["manifest_value"]
            if any(
                receipt[k] != manifest[k]
                for k in ("source_id", "selection_digest", "frame_count", "episode_count")
            ):
                raise ValueError("local trace coverage differs from sample library")
            view = self.samples.receipt["config"]["bindings"][source["source_id"]]["trace_view"]
            if receipt["view"] != view or receipt["inputs"]["view"] != view:
                raise ValueError("local trace view differs from training binding")
            expected = self.samples.receipt.get("trace_identity")
            if not isinstance(expected, dict) or any(
                receipt["inputs"][k] != expected[k] for k in ("model", "implementation")
            ):
                raise ValueError("local trace model/implementation differs")
            if digest(receipt["inputs"]) != receipt["identity"]:
                raise ValueError("trace library identity differs")
            local = source["trace"]["shards"]
            if len(local) != len(receipt["shards"]):
                raise ValueError("local trace shard count differs")
            for prepared, original in zip(local, receipt["shards"], strict=True):
                if any(prepared[k] != original[k] for k in ("start", "stop")):
                    raise ValueError("local trace shard ranges differ")
                self.samples.match_ref(prepared["artifact"], original["artifact"])
            self.episodes[ordinal] = np.load(
                self.samples.verify(source["episodes"]), mmap_mode="r", allow_pickle=False
            )
            self.stops[ordinal] = tuple(shard["stop"] for shard in local)
            self.receipts[ordinal] = receipt
        return source

    def read(self, index: int) -> dict[str, Any]:
        import pyarrow.parquet as pq

        ordinal = bisect.bisect_right(self.samples.bounds, index) - 1
        source = self._source(ordinal)
        local_index = index - self.samples.bounds[ordinal]
        episodes = self.episodes[ordinal]
        episode = int(np.searchsorted(episodes["stop"], np.uint64(local_index), side="right"))
        start, stop = int(episodes[episode]["start"]), int(episodes[episode]["stop"])
        frame_count = stop - start - 1
        terminal = local_index == stop - 1
        anchor = min(local_index - start, frame_count - 1)
        trace_index = start - episode + anchor
        shards = source["trace"]["shards"]
        shard_index = bisect.bisect_right(self.stops[ordinal], trace_index)
        shard = shards[shard_index]
        key = ordinal, shard_index
        if key not in self.files:
            if len(self.files) == 2:
                _, previous = self.files.popitem(last=False)
                previous.close()
            metadata = self.footers.get(key)
            parquet = pq.ParquetFile(self.samples.verify(shard["artifact"]), metadata=metadata)
            if parquet.num_row_groups != shard["stop"] - shard["start"]:
                parquet.close()
                raise ValueError("trace row groups differ from shard range")
            if metadata is not None:
                self.footers.move_to_end(key)
            else:
                metadata = parquet.metadata
                size = metadata.serialized_size
                if 0 < size <= _FOOTER_BUDGET:
                    while self.footer_bytes + size > _FOOTER_BUDGET:
                        _, old = self.footers.popitem(last=False)
                        self.footer_bytes -= old.serialized_size
                    self.footers[key] = metadata
                    self.footer_bytes += size
            self.files[key] = parquet
        self.files.move_to_end(key)
        trace = read_trace_row(self.files[key], trace_index - shard["start"])
        if trace["data_frame_index"] != anchor:
            raise ValueError("trace frame does not match sample anchor")
        if terminal:
            trace["valid"].fill(0)
        trace.update(
            schema_version=TRACE_SCHEMA, view=self.receipts[ordinal]["view"], terminal=terminal
        )
        return trace

    def close(self) -> None:
        for parquet in self.files.values():
            parquet.close()
        self.files.clear()
        for episodes in self.episodes.values():
            episodes._mmap.close()
        self.episodes.clear()
        self.receipts.clear()
        self.stops.clear()
        self.footers.clear()
        self.footer_bytes = 0
