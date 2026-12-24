"""Independently verify and consume committed Evo sample libraries from POSIX or OSS."""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import sqlite3
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from recipe.common.storage import (
    StorageFactory,
    StorageRole,
    TomlCredentialResolver,
    create_default_storage_registry,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.deployment import load_deployment_profile
from recipe.training.driver import validate_training_samples
from recipe.training.local_samples import validate_record
from recipe.training.sample_encoding import EPISODE_FIELDS, INDEX_FIELDS
from recipe.training.sample_manifest import validate_sample_manifest
from recipe.training.sample_statistics import (
    validate_sample_contract,
    validate_sample_statistics,
    validate_statistics_coverage,
)


class SampleLibraryReader:
    """Mmap indexes and cache one verified record shard; never needs source datasets."""

    def __init__(self, source: Mapping[str, Any], artifacts: TrainingArtifacts) -> None:
        import numpy as np

        self.source, self.artifacts = source, artifacts
        self.stack = ExitStack()
        self.shard_stack = ExitStack()
        self.cached_file: int | None = None
        self.cached_path: Path | None = None
        try:
            self.library = artifacts.read_json(source["library"])
            self.manifest = artifacts.read_json(self.library["manifest"])
            version = validate_sample_contract(self.library.get("sample_contract"))
            if source.get("stats") != self.library.get("stats"):
                raise ValueError("unsupported sample library/statistics reference")
            validate_sample_manifest(self.manifest)
            if self.manifest["curator_library_schema"] != version:
                raise ValueError("sample library contract differs from manifest")
            if self.manifest["library_digest"] != self.library["identity"]:
                raise ValueError("sample library identity differs from manifest")
            self.stats = artifacts.read_json(self.library["stats"])
            validate_sample_statistics(self.stats, self.manifest)
            self.index = np.load(
                self.stack.enter_context(artifacts.local_file(self.library["index"])),
                mmap_mode="r",
                allow_pickle=False,
            )
            self.episodes = np.load(
                self.stack.enter_context(artifacts.local_file(self.library["episodes"])),
                mmap_mode="r",
                allow_pickle=False,
            )
            self.stack.callback(self.index._mmap.close)
            self.stack.callback(self.episodes._mmap.close)
            if (
                self.index.dtype != np.dtype(INDEX_FIELDS)
                or self.episodes.dtype != np.dtype(EPISODE_FIELDS)
                or len(self.index) != self.library["sample_count"]
                or len(self.episodes) != self.library["episode_count"]
            ):
                raise ValueError("invalid Evo index dtype/count")
            cursor = 0
            for ep in self.episodes:
                if int(ep["start"]) != cursor or int(ep["stop"]) <= cursor:
                    raise ValueError("invalid Episode sample interval")
                cursor = int(ep["stop"])
            if cursor != len(self.index):
                raise ValueError("Episode sample coverage mismatch")
            validate_statistics_coverage(
                self.manifest, (int(ep["stop"] - ep["start"]) - 1 for ep in self.episodes)
            )
            cache = Path(
                self.stack.enter_context(tempfile.TemporaryDirectory(dir=artifacts.scratch))
            )
            self.catalog = sqlite3.connect(cache / "files.sqlite")
            self.stack.callback(self.catalog.close)
            self.catalog.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, ref TEXT NOT NULL)")
            for row in artifacts.iter_rows(self.library["file_catalog"]):
                self.catalog.execute(
                    "INSERT INTO files VALUES (?, ?)", (row["file_id"], row["ref_json"])
                )
            self.catalog.commit()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.shard_stack.close()
        self.stack.close()

    def __enter__(self) -> SampleLibraryReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def read_record(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self.index):
            raise IndexError(index)
        row = self.index[index]
        file_id = int(row["file_id"])
        if self.cached_file != file_id:
            self.shard_stack.close()
            self.cached_file, self.cached_path = None, None
            found = self.catalog.execute("SELECT ref FROM files WHERE id=?", (file_id,)).fetchone()
            if found is None:
                raise ValueError("sample index references an absent shard")
            self.cached_path = self.shard_stack.enter_context(
                self.artifacts.local_file(json.loads(found[0]))
            )
            self.cached_file = file_id
        assert self.cached_path is not None
        offset, size = int(row["offset"]), int(row["size"])
        if size <= 0 or offset + size > self.cached_path.stat().st_size:
            raise ValueError("sample record offset/size is outside its shard")
        with self.cached_path.open("rb") as stream:
            stream.seek(offset)
            record = pickle.loads(stream.read(size))
        if not isinstance(record, dict) or set(record) != {
            "dataset_key",
            "prompt",
            "state",
            "action",
            "view_order",
            "image_bytes",
        }:
            raise ValueError("invalid Evo record keys")
        validate_record(record, self.manifest)
        return record


def draw_samples(
    sources: Sequence[Mapping[str, Any]], counts: Mapping[str, int], *, count: int, seed: int
) -> Iterator[tuple[str, int]]:
    import numpy as np

    if count < 0:
        raise ValueError("sample draw count must be nonnegative")
    ordered = sorted(sources, key=lambda s: s["source_id"])
    weights = np.asarray([float(s["weight"]) for s in ordered])
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("invalid source weights")
    if any(w > 0 and counts[s["source_id"]] == 0 for s, w in zip(ordered, weights, strict=True)):
        raise ValueError("positive weight source is empty")
    rng = np.random.RandomState(seed)
    for _ in range(count):
        source = ordered[rng.choice(len(ordered), p=weights / weights.sum())]["source_id"]
        yield source, int(rng.randint(counts[source]))


def verify_samples(receipt: Mapping[str, Any], artifacts: TrainingArtifacts) -> dict[str, Any]:
    from PIL import Image

    validate_training_samples(receipt, artifacts)
    reports = []
    ordered = sorted(receipt["sources"], key=lambda s: s["source_id"])
    for source in ordered:
        with SampleLibraryReader(source, artifacts) as reader:
            missing = 0
            for i in range(len(reader.index)):
                record = reader.read_record(i)
                missing += int(not record["prompt"])
                for view in reader.manifest["view_order"]:
                    with Image.open(io.BytesIO(record["image_bytes"][view])) as image:
                        image.load()
                        if (
                            image.mode != "RGB"
                            or image.size != (reader.manifest["image_size"],) * 2
                        ):
                            raise ValueError("invalid sample image")
            reports.append(
                {
                    "source_id": source["source_id"],
                    "library_identity": reader.library["identity"],
                    "episode_count": len(reader.episodes),
                    "sample_count": len(reader.index),
                    "state_dim": reader.manifest["state_dim"],
                    "action_dim": reader.manifest["action_dim"],
                    "missing_prompts": missing,
                    "frame_count": reader.library["frame_count"],
                    "stats_sha256": reader.library["stats"]["sha256"],
                    "quantiles": reader.stats["_meta"]["quantiles"],
                }
            )
    return {
        "verified": True,
        "receipt_digest": receipt["receipt_digest"],
        "sources": reports,
        "sample_count": sum(s["sample_count"] for s in reports),
        "frame_count": sum(s["frame_count"] for s in reports),
        "values": "unnormalized",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    deployment = load_deployment_profile(args.deployment)
    if deployment.storage is None or deployment.storage.training is None:
        parser.error("requires storage.training")
    credential_path = os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
    credentials = None if credential_path is None else TomlCredentialResolver(credential_path)
    stores = StorageFactory(create_default_storage_registry(), credentials=credentials).build(
        deployment.storage
    )
    try:
        with tempfile.TemporaryDirectory(prefix="sample-consume-") as directory:
            artifacts = TrainingArtifacts(
                stores, deployment.storage.training.store, Path(directory)
            )
            uri = args.receipt if "://" in args.receipt else Path(args.receipt).resolve().as_uri()
            _, store = stores.select_for_uri(uri)
            with store.open_reader(store.parse_location(uri, role=StorageRole.ARTIFACT)) as stream:
                receipt = json.load(stream)
            report = verify_samples(receipt, artifacts)
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(report, ensure_ascii=False))
    finally:
        stores.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
