"""Prepare and verify a native RFW delivery against its committed artifacts."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.artifacts import TrainingArtifacts


def _delivery_document(
    final: Path,
    receipt: Mapping[str, Any],
    artifacts: TrainingArtifacts,
    *,
    stage: Path | None = None,
) -> dict[str, Any]:
    """Derive the entire layout from pinned references, optionally staging their bytes."""
    checksums = {}
    sources = []

    def artifact(relative: Path, ref: Mapping[str, Any]) -> None:
        if relative.is_absolute() or ".." in relative.parts or str(relative) in checksums:
            raise ValueError(f"invalid RFW delivery path: {relative}")
        checksums[str(relative)] = ref["sha256"]
        if stage is not None:
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with artifacts.local_file(ref) as src:
                shutil.copyfile(src, dest)

    for i, source in enumerate(receipt["sources"]):
        library = artifacts.read_json(source["library"])
        local = Path(f"source-{i}")
        index = local / "index"
        for field, filename in (
            ("index", "samples.npy"),
            ("episodes", "episodes.npy"),
            ("files", "files.json"),
        ):
            artifact(index / filename, library[field])
        for item in artifacts.iter_rows(library["catalog"]):
            artifact(local / "data" / item["name"], json.loads(item["ref_json"]))
        manifest = artifacts.read_json(library["manifest"])
        manifest["data_root"] = str(final / local / "data")
        checksums[str(index / "manifest.json")] = digest(manifest)
        if stage is not None:
            (stage / index / "manifest.json").write_bytes(canonical_bytes(manifest))
        entry = {
            "dataset_key": source["binding"]["dataset_key"],
            "index_dir": str(index),
            "source_id": source["source_id"],
            "weight": source["weight"],
        }
        if "trace" in source:
            trace = artifacts.read_json(source["trace"])
            trace_dir = local / "trace"
            for j, shard in enumerate(trace["shards"]):
                artifact(trace_dir / f"part-{j:08d}.parquet", shard["artifact"])
            artifact(trace_dir / "receipt.json", source["trace"])
            artifact(trace_dir / "normstats.json", source["normstats"])
            entry["trace_dir"] = str(trace_dir)
        sources.append(entry)
    doc = {
        "format": receipt["sample_contract"],
        "receipt_digest": receipt["receipt_digest"],
        "sources": sources,
        "checksums": checksums,
    }
    return {**doc, "digest": digest(doc)}


def _verify_delivery(path: Path, expected: dict[str, Any]) -> None:
    if path.resolve() != path or path.read_bytes() != canonical_bytes(expected):
        raise ValueError("RFW local delivery differs from committed receipt")
    for name, checksum in expected["checksums"].items():
        target = path.parent / name
        if (
            target.resolve() != target
            or not target.is_file()
            or compute_file_identity(target).sha256 != checksum
        ):
            raise ValueError(f"RFW local delivery content differs: {name}")


def read_delivery(
    path: Path, receipt: Mapping[str, Any], artifacts: TrainingArtifacts
) -> dict[str, Any]:
    expected = _delivery_document(path.parent, receipt, artifacts)
    _verify_delivery(path, expected)
    return expected


def prepare_rfw(receipt: Mapping[str, Any], artifacts: TrainingArtifacts, output: Path) -> Path:
    return prepare_rfw_with_digest(receipt, artifacts, output)[0]


def prepare_rfw_with_digest(
    receipt: Mapping[str, Any], artifacts: TrainingArtifacts, output: Path
) -> tuple[Path, str]:
    if output.is_symlink():
        raise ValueError("consumer root cannot be a symlink")
    root = output.resolve() / "deliveries"
    final = root / str(receipt["identity"])
    if final.resolve() != final or final.parent != root or len(final.name) != 64:
        raise ValueError("RFW consumer path differs from delivery identity")
    root.mkdir(parents=True, exist_ok=True)
    path = final / "delivery.json"
    if path.exists():
        return path, read_delivery(path, receipt, artifacts)["digest"]
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "delivery"
        staged.mkdir()
        doc = _delivery_document(final, receipt, artifacts, stage=staged)
        staged_path = staged / "delivery.json"
        staged_path.write_bytes(canonical_bytes(doc))
        _verify_delivery(staged_path, doc)
        try:
            staged.rename(final)
        except OSError:
            if not path.is_file():
                raise
            _verify_delivery(path, doc)
    return path, doc["digest"]
