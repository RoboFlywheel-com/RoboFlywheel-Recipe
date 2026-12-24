"""Independent Manifest acceptance; no action windows, batching or training framework."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import (
    StorageFactory,
    StorageRole,
    TomlCredentialResolver,
    create_default_storage_registry,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.deployment import load_deployment_profile
from recipe.mix.selection import episode_key, validate_mix


@contextmanager
def source_file(reference: Mapping[str, Any], artifacts: TrainingArtifacts) -> Iterator[Path]:
    _, store = artifacts.stores.source_set.select_for_uri(reference["uri"])
    location = store.parse_location(reference["uri"], role=StorageRole.ARTIFACT)
    with tempfile.TemporaryDirectory(dir=artifacts.scratch) as directory:
        path = Path(directory) / "payload"
        with (
            store.open_reader(location, expected_version=reference.get("version")) as source,
            path.open("wb") as target,
        ):
            shutil.copyfileobj(source, target, 1024 * 1024)
        if "size_bytes" in reference and path.stat().st_size != reference["size_bytes"]:
            raise ValueError("frozen source metadata size differs")
        if "sha256" in reference:
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    checksum.update(chunk)
            if checksum.hexdigest() != reference["sha256"]:
                raise ValueError("frozen source metadata checksum differs")
        yield path


def verify_manifest(receipt: Mapping[str, Any], artifacts: TrainingArtifacts) -> dict[str, Any]:
    import av
    import pyarrow.parquet as pq

    expected = dict(receipt)
    received = expected.pop("receipt_digest", None)
    if received != digest(expected):
        raise ValueError("Mix Receipt digest mismatch")
    validate_mix(receipt, artifacts)
    if not receipt["trainable"]:
        raise ValueError(f"Manifest is not trainable: {receipt['untrainable_reasons']}")
    reports = []
    manifest_rows = iter(artifacts.iter_rows(receipt["manifest"]))
    row = next(manifest_rows, None)
    total = 0
    try:
        for source in receipt["sources"]:
            descriptor = artifacts.read_json(source["data_descriptor"])
            indexed = iter(artifacts.iter_rows(descriptor["index"]))
            indexed_row = next(indexed, None)
            previous = None
            count, frames, videos = 0, 0, 0
            selection_hash = hashlib.sha256()
            try:
                while row is not None and row["source_ordinal"] == source["source_ordinal"]:
                    key = episode_key(row)
                    if previous is not None and key <= previous:
                        raise ValueError(
                            "Manifest is not strictly ordered or contains duplicate Episodes"
                        )
                    previous = key
                    if (
                        row["source_id"] != source["source_id"]
                        or row["read_descriptor_id"] != source["data_descriptor"]["sha256"]
                    ):
                        raise ValueError("Manifest read descriptor/source identity differs")
                    selection_hash.update(canonical_bytes(key))
                    while indexed_row is not None and episode_key(indexed_row) < key:
                        indexed_row = next(indexed, None)
                    if (
                        indexed_row is None
                        or episode_key(indexed_row) != key
                        or indexed_row["frame_count"] != row["frame_count"]
                    ):
                        raise ValueError("Manifest Episode is absent from exact data index")
                    dataset = descriptor["datasets"][row["dataset_ordinal"]]
                    if row["dataset_id"] != dataset["dataset_id"]:
                        raise ValueError("Manifest Dataset identity differs")
                    if "dataset" in source and source["dataset"] != dataset["dataset_uri"]:
                        raise ValueError("Manifest row is outside its source Dataset")
                    files = json.loads(indexed_row["files_json"])
                    with source_file(files["data"], artifacts) as path:
                        table = pq.read_table(path)
                        if table.num_rows != row["frame_count"]:
                            raise ValueError("payload frame count differs")
                    for view, reference in files["media"].items():
                        with (
                            source_file(reference, artifacts) as path,
                            av.open(str(path)) as media,
                        ):
                            stream = media.streams.video[0]
                            if float(stream.average_rate) != float(dataset["info"]["fps"]):
                                raise ValueError(f"media fps differs: {view}")
                            decoded = sum(1 for _ in media.decode(stream))
                            if decoded != row["frame_count"]:
                                raise ValueError(f"media frame count differs: {view}")
                        videos += 1
                    count += 1
                    frames += row["frame_count"]
                    row = next(manifest_rows, None)
            finally:
                close = getattr(indexed, "close", None)
                if close is not None:
                    close()
            if (
                count != source["episode_count"]
                or selection_hash.hexdigest() != source["selection_digest"]
            ):
                raise ValueError("Manifest source coverage/selection digest differs")
            total += count
            reports.append(
                {
                    "source_id": source["source_id"],
                    "episode_count": count,
                    "frame_count": frames,
                    "media_count": videos,
                }
            )
        if row is not None or total != receipt["row_count"]:
            raise ValueError("Manifest overall row coverage differs")
    finally:
        close = getattr(manifest_rows, "close", None)
        if close is not None:
            close()
    return {
        "schema_version": "1",
        "verified": True,
        "mix_digest": receipt["receipt_digest"],
        "episode_count": total,
        "sources": reports,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    deployment = load_deployment_profile(args.deployment)
    if deployment.storage is None or deployment.storage.manifests is None:
        parser.error("requires a manifests Store")
    credential_path = os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
    credentials = None if credential_path is None else TomlCredentialResolver(credential_path)
    stores = StorageFactory(create_default_storage_registry(), credentials=credentials).build(
        deployment.storage
    )
    try:
        with tempfile.TemporaryDirectory() as directory:
            publication = deployment.storage.manifests.store
            assert publication is not None
            artifacts = TrainingArtifacts(stores, publication, Path(directory), deployment.training)
            uri = args.receipt if "://" in args.receipt else Path(args.receipt).resolve().as_uri()
            _, store = stores.select_for_uri(uri)
            with store.open_reader(store.parse_location(uri, role=StorageRole.ARTIFACT)) as stream:
                receipt = json.load(stream)
            report = verify_manifest(receipt, artifacts)
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(report, ensure_ascii=False))
    finally:
        stores.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
