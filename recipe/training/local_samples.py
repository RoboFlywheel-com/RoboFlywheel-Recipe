"""Portable raw-sample reader. No Ray, governance runtime, storage credentials or raw media."""

from __future__ import annotations

import bisect
import hashlib
import io
import json
import pickle
from collections.abc import Mapping
from operator import index as integer_index
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from recipe.common.core.contracts import digest
from recipe.training.delivery_sources import validate_delivery_sources
from recipe.training.sample_manifest import validate_sample_manifest
from recipe.training.sample_statistics import (
    validate_sample_contract,
    validate_sample_statistics,
    validate_statistics_coverage,
)

if TYPE_CHECKING:
    from recipe.training.trace_reader import LocalTraceReader

INDEX_DTYPE = np.dtype([("file_id", "<u4"), ("offset", "<u8"), ("size", "<u4")])
EPISODE_DTYPE = np.dtype([("start", "<u8"), ("stop", "<u8")])


class LocalTrainingSamples:
    """Random-access, process-local mmaps; all file hashes checked before their first use."""

    def __init__(self, delivery: str | Path) -> None:
        self.path = Path(delivery).resolve()
        self.root = self.path.parents[2]
        self.checked: set[str] = set()
        self._indexes: dict[int, Any] = {}
        self._trace_reader: LocalTraceReader | None = None
        try:
            self._load_delivery()
        except BaseException:
            self.close()
            raise

    def _load_delivery(self) -> None:
        self.value = json.loads(self.path.read_bytes())
        version = validate_sample_contract(self.value.get("schema_version"))
        expected = dict(self.value)
        if (
            expected.pop("digest", None) != digest(expected)
            or self.value.get("kind") != "curator-local-delivery"
        ):
            raise ValueError("invalid local delivery manifest")
        self.receipt = self.read_json(self.value["receipt"])
        payload = dict(self.receipt)
        if (
            payload.pop("receipt_digest", None) != digest(payload)
            or self.receipt.get("trainable") is not True
            or validate_sample_contract(self.receipt.get("sample_contract")) != version
        ):
            raise ValueError("invalid original delivery receipt")
        self.embodiment_map = self.receipt["embodiment_map"]
        validate_delivery_sources(self.receipt)
        if self.embodiment_map != self.value["embodiment_map"]:
            raise ValueError("local embodiment map differs")
        self.sources: list[dict[str, Any]] = []
        self.bounds = [0]
        originals = {s["source_id"]: s for s in self.receipt["sources"]}
        if len(originals) != len(self.receipt["sources"]) or [
            s["source_id"] for s in self.value["sources"]
        ] != list(originals):
            raise ValueError("local delivery source order differs from unique receipt sources")
        geometry = set()
        for entry in self.value["sources"]:
            original = originals[entry["source_id"]]
            if ("trace" in entry) != ("trace" in original):
                raise ValueError("local trace reference differs from delivery")
            if "trace" in entry:
                self.match_ref(entry["trace"]["receipt"], original["trace"])
            if entry["weight"] != original["weight"]:
                raise ValueError("local source weight differs")
            self.match_ref(entry["stats"], original["stats"])
            self.match_ref(entry["library_receipt"], original["library"])
            library = self.read_json(entry["library_receipt"])
            candidate = dict(library)
            if candidate.pop("receipt_digest", None) != digest(candidate):
                raise ValueError("invalid library receipt")
            if validate_sample_contract(library.get("sample_contract")) != version:
                raise ValueError("unsupported sample library contract")
            for key in ("manifest", "index", "episodes", "stats"):
                self.match_ref(entry[key], library[key])
            manifest = self.read_json(entry["manifest"])
            stats = self.read_json(entry["stats"])
            validate_sample_statistics(stats, manifest)
            validate_sample_manifest(manifest)
            normstats = None
            for key in ("trace_stats", "normstats"):
                if (key in entry) != (key in original):
                    raise ValueError("local normstats reference differs from delivery")
            if "trace_normstats" in self.receipt:
                from recipe.training.trace_normstats import (
                    combine_normstats,
                    validate_trace_statistics,
                )

                if "trace" not in entry or any(
                    k not in entry for k in ("trace_stats", "normstats")
                ):
                    raise ValueError("local trace normstats are missing")
                for key in ("trace_stats", "normstats"):
                    self.match_ref(entry[key], original[key])
                trace_stats = self.read_json(entry["trace_stats"])
                trace_receipt = self.read_json(entry["trace"]["receipt"])
                validate_trace_statistics(
                    trace_stats, trace_receipt, self.receipt["trace_normstats"]
                )
                normstats = self.read_json(entry["normstats"])
                if normstats != combine_normstats(stats, trace_stats):
                    raise ValueError("local combined normstats differ")
            elif "trace_stats" in entry or "normstats" in entry:
                raise ValueError("unversioned local normstats")
            if manifest["curator_library_schema"] != version:
                raise ValueError("sample library contract differs from manifest")
            if manifest["library_digest"] != library["identity"]:
                raise ValueError("sample library identity differs from manifest")
            for role in ("state", "action"):
                if (
                    not 1 <= manifest[role + "_dim"] <= 24
                    or len(manifest["fields"][role]["components"]) != manifest[role + "_dim"]
                ):
                    raise ValueError("invalid native dimensions")
            if not 1 <= len(manifest["view_order"]) <= 3:
                raise ValueError("invalid view count")
            if stats["_meta"]["selection_digest"] != original["selection_digest"]:
                raise ValueError("local statistics selection differs")
            geometry.add((manifest["image_size"], manifest["action_horizon"]))
            files = self.read_json(entry["files"])
            source = {
                **entry,
                "manifest_value": manifest,
                "stats_value": stats,
                **({"normstats_value": normstats} if normstats is not None else {}),
                "file_refs": files,
            }
            self.sources.append(source)
            self.bounds.append(self.bounds[-1] + library["sample_count"])
            idx = self.index(len(self.sources) - 1)
            eps = np.load(self.verify(entry["episodes"]), mmap_mode="r", allow_pickle=False)
            try:
                if (
                    idx.dtype != INDEX_DTYPE
                    or eps.dtype != EPISODE_DTYPE
                    or len(idx) != library["sample_count"]
                    or len(eps) != library["episode_count"]
                ):
                    raise ValueError("invalid sample index")
                if len(eps) and (
                    eps["start"][0] != 0
                    or np.any(eps["stop"] <= eps["start"])
                    or np.any(eps["start"][1:] != eps["stop"][:-1])
                    or eps["stop"][-1] != len(idx)
                ):
                    raise ValueError("invalid episode intervals")
                validate_statistics_coverage(
                    manifest, (int(ep["stop"] - ep["start"]) - 1 for ep in eps)
                )
            finally:
                eps._mmap.close()
        if len(geometry) != 1:
            raise ValueError("delivery image sizes/horizons differ")
        self.image_size, self.action_horizon = geometry.pop()
        weights = np.asarray([float(s["weight"]) for s in self.sources])
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("invalid delivery weights")
        if any(w > 0 and self.bounds[i + 1] == self.bounds[i] for i, w in enumerate(weights)):
            raise ValueError("positive-weight source has no samples")

    @staticmethod
    def match_ref(local: Mapping[str, Any], original: Mapping[str, Any]) -> None:
        if any(local[k] != original[k] for k in ("sha256", "size_bytes")):
            raise ValueError("local artifact differs from committed reference")

    def verify(self, ref: Mapping[str, Any]) -> Path:
        sha = ref["sha256"]
        if (
            len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
            or ref["path"] != "objects/" + sha
        ):
            raise ValueError("invalid local object path")
        path = self.root / str(ref["path"])
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("local object escaped cache")
        if sha not in self.checked:
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for data in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(data)
            if path.stat().st_size != ref["size_bytes"] or hasher.hexdigest() != sha:
                raise ValueError("local artifact checksum differs")
            self.checked.add(sha)
        return path

    def read_json(self, ref: Mapping[str, Any]) -> Any:
        return json.loads(self.verify(ref).read_bytes())

    def index(self, ordinal: int) -> Any:
        if ordinal not in self._indexes:
            self._indexes[ordinal] = np.load(
                self.verify(self.sources[ordinal]["index"]), mmap_mode="r", allow_pickle=False
            )
        return self._indexes[ordinal]

    def read_record(self, index: int) -> tuple[dict[str, Any], dict[str, Any]]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        ordinal = bisect.bisect_right(self.bounds, index) - 1
        source = self.sources[ordinal]
        row = self.index(ordinal)[index - self.bounds[ordinal]]
        ref = source["file_refs"][int(row["file_id"])]
        path = self.verify(ref)
        offset, size = int(row["offset"]), int(row["size"])
        if size <= 0 or offset + size > ref["size_bytes"]:
            raise ValueError("sample record outside shard")
        with path.open("rb") as stream:
            stream.seek(offset)
            record = pickle.load(io.BytesIO(stream.read(size)))
        if not isinstance(record, dict) or set(record) != {
            "dataset_key",
            "state",
            "action",
            "prompt",
            "image_bytes",
            "view_order",
        }:
            raise ValueError("invalid sample record keys")
        validate_record(record, source["manifest_value"])
        return record, source

    def read_trace(self, index: int) -> dict[str, Any]:
        index = integer_index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._trace_reader is None:
            from recipe.training.trace_reader import LocalTraceReader

            self._trace_reader = LocalTraceReader(self)
        return self._trace_reader.read(index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.read_record(index)[0]

    @property
    def stats_by_dataset(self) -> dict[str, Any]:
        return {s["manifest_value"]["dataset"]: s["stats_value"] for s in self.sources}

    @property
    def normstats_paths_by_dataset(self) -> dict[str, Path]:
        """Validated stats_path files; legacy trace deliveries require an explicit upgrade."""
        result = {}
        for source in self.sources:
            if "trace" in source and "normstats" not in source:
                raise ValueError("trace normstats missing from legacy delivery; no fallback")
            result[source["manifest_value"]["dataset"]] = self.verify(
                source.get("normstats", source["stats"])
            )
        return result

    @property
    def normstats_by_dataset(self) -> dict[str, Any]:
        return {
            name: json.loads(path.read_bytes())
            for name, path in self.normstats_paths_by_dataset.items()
        }

    def __len__(self) -> int:
        return self.bounds[-1]

    def __getstate__(self) -> dict[str, str]:
        return {"delivery": str(self.path)}

    def __setstate__(self, state: dict[str, str]) -> None:
        LocalTrainingSamples.__init__(self, state["delivery"])

    def close(self) -> None:
        if self._trace_reader is not None:
            self._trace_reader.close()
            self._trace_reader = None
        for index in self._indexes.values():
            index._mmap.close()
        self._indexes.clear()


def validate_record(record: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if (
        record["dataset_key"] != manifest["dataset"]
        or record["view_order"] != manifest["view_order"]
        or not isinstance(record["prompt"], str)
    ):
        raise ValueError("record source/views/prompt differ from library")
    for role in ("state", "action"):
        values = np.asarray(record[role], dtype=np.float64)
        shape = (
            (manifest[role + "_dim"],)
            if role == "state"
            else (manifest["action_horizon"], manifest[role + "_dim"])
        )
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError("record numeric shape/values differ from library")
    if set(record["image_bytes"]) != set(manifest["view_order"]):
        raise ValueError("record media keys differ from library")
