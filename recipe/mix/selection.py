"""Compile exact multi-source selections without decoding source payloads or starting Ray."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from typing import Any

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.sorting import external_sort
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.mix.manifest import iter_filtered_catalog_batches, predicate_columns
from recipe.mix.mix_spec import compute_mix_identity


def episode_key(row: Mapping[str, Any]) -> tuple[int, int, str]:
    return row["dataset_ordinal"], row["source_order"], row["episode_uid"]


def manifest_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("source_id", pa.string()),
            ("source_ordinal", pa.int32()),
            ("dataset_ordinal", pa.int32()),
            ("dataset_id", pa.string()),
            ("episode_uid", pa.string()),
            ("episode_key", pa.string()),
            ("source_order", pa.int64()),
            ("frame_count", pa.int64()),
            ("data_path", pa.string()),
            ("read_descriptor_id", pa.string()),
        ],
        metadata={b"roboflywheel.training_manifest.schema_version": b"4"},
    )


def _candidates(
    artifacts: TrainingArtifacts, receipt: Mapping[str, Any], source: Mapping[str, Any]
) -> Iterator[dict[str, Any]]:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    active = {"column": "episode_state", "op": "eq", "value": "active"}
    predicate = {"all": [active, source["where"]]} if "where" in source else active
    if "dataset" in source:
        ordinal = next(
            i
            for i, dataset in enumerate(receipt["datasets"])
            if dataset["dataset_uri"] == source["dataset"]
        )
        predicate = {
            "all": [predicate, {"column": "dataset_ordinal", "op": "eq", "value": ordinal}]
        }
    previous = None
    for shard in receipt["catalog"]["shards"]:
        with artifacts.local_file(shard["artifact_ref"]) as path:
            schema = pq.ParquetFile(path).schema_arrow
            missing = predicate_columns(predicate) - set(schema.names)
            if missing:
                raise ValueError(f"filter references absent columns: {sorted(missing)}")
            columns = [
                "dataset_ordinal",
                "source_order",
                "episode_uid",
                "episode_key",
                "frame_count",
                "data_path",
            ]
            for batch in iter_filtered_catalog_batches(
                dataset_module=ds,
                paths=[path],
                source_schema=schema,
                scan_columns=list(dict.fromkeys([*columns, *predicate_columns(predicate)])),
                output_columns=columns,
                predicate=predicate,
            ):
                for row in batch.to_pylist():
                    key = episode_key(row)
                    if previous is not None and key <= previous:
                        raise ValueError("Catalog shard order/identity invalid")
                    previous = key
                    ordinal = row["dataset_ordinal"]
                    if not isinstance(ordinal, int) or not 0 <= ordinal < len(receipt["datasets"]):
                        raise ValueError("Catalog row has unknown Dataset ordinal")
                    if not isinstance(row["data_path"], str) or not row["data_path"]:
                        raise ValueError("selected Episode has no data_path")
                    from recipe.common.storage.models import validate_relative_key

                    validate_relative_key(row["data_path"])
                    dataset = receipt["datasets"][ordinal]
                    row["dataset_id"] = dataset["dataset_id"]
                    yield row


def _selected(
    artifacts: TrainingArtifacts, receipt: Mapping[str, Any], source: Mapping[str, Any]
) -> Iterator[dict[str, Any]]:
    count = 0

    def ranked() -> Iterator[dict[str, Any]]:
        nonlocal count
        for row in _candidates(artifacts, receipt, source):
            count += 1
            row["rank"] = hashlib.sha256(
                canonical_bytes([source["seed"], row["dataset_id"], row["episode_uid"]])
            ).hexdigest()
            yield row

    ordered = external_sort(
        ranked(),
        key=lambda row: (row["rank"], *episode_key(row)),
        scratch=artifacts.scratch,
        resources=artifacts.resources,
    )
    # Starting the iterator consumes all candidates into bounded runs and fixes N.
    first = next(ordered, None)
    # Preserve the decimal fraction from the canonical Recipe (e.g. 100 * .58 = 58).
    fraction = Fraction(str(source["frac"]))
    k = count * fraction.numerator // fraction.denominator
    try:
        chosen = itertools.islice(itertools.chain([] if first is None else [first], ordered), k)
        for row in external_sort(
            chosen, key=episode_key, scratch=artifacts.scratch, resources=artifacts.resources
        ):
            row.pop("rank")
            yield row
    finally:
        ordered.close()


def build_mix(
    name: str,
    spec: Mapping[str, Any],
    receipts: Mapping[str, Any],
    artifacts: TrainingArtifacts,
    *,
    assert_owned: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    from recipe.govern.govern_artifacts import validate_govern

    inputs = {}
    for source in spec["sources"]:
        source_name = source["use"]
        governed = receipts[source_name]
        validate_govern(governed, artifacts)
        _source_datasets(governed["datasets"], source)
        inputs[source_name] = governed["receipt_digest"]
    identity = compute_mix_identity(name, spec, inputs)
    prefix = f"roboflywheel/manifests/by-digest/{identity}"
    receipt_key = f"{prefix}/receipt.json"
    existing = artifacts.load_key(receipt_key)
    if existing is not None:
        validate_mix(existing, artifacts)
        return existing, True
    sources, reasons = [], []
    total_rows = 0

    def rows() -> Iterator[dict[str, Any]]:
        nonlocal total_rows
        for ordinal, source in enumerate(spec["sources"]):
            source_id = source["use"]
            govern = receipts[source_id]
            data = artifacts.read_json(govern["data_descriptor"])
            selected_hash = hashlib.sha256()
            count = 0
            for row in _selected(artifacts, govern, source):
                selected_hash.update(canonical_bytes(episode_key(row)))
                count += 1
                yield {
                    **row,
                    "source_id": source_id,
                    "source_ordinal": ordinal,
                    "read_descriptor_id": govern["data_descriptor"]["sha256"],
                }
            total_rows += count
            coverage = {
                "source_id": source_id,
                "govern_digest": govern["receipt_digest"],
                "selection_digest": selected_hash.hexdigest(),
                "episode_count": count,
            }
            if not count and source["weight"] > 0:
                reasons.append(f"positive_weight_source_empty:{source_id}")
            sources.append(
                {
                    **coverage,
                    "source_ordinal": ordinal,
                    "weight": source["normalized_weight"],
                    "datasets": [
                        {
                            "dataset_ordinal": i,
                            "dataset_uri": d["dataset_uri"],
                            "read_root_uri": d["read_root_uri"],
                            "format_name": d["format_name"],
                            "dataset_id": d["dataset_id"],
                        }
                        for i, d in enumerate(data["datasets"])
                    ],
                    "data_descriptor": govern["data_descriptor"],
                    **({"dataset": source["dataset"]} if "dataset" in source else {}),
                }
            )

    manifest_ref = artifacts.write_manifest(f"{prefix}/manifest.parquet", rows(), manifest_schema())
    shards = [manifest_ref]
    if assert_owned is not None:
        assert_owned()
    receipt = artifacts.commit_receipt(
        receipt_key,
        {
            "kind": "mix",
            "identity": identity,
            "name": name,
            "inputs": inputs,
            "sources": sources,
            "manifest": shards,
            "manifest_ref": manifest_ref,
            "row_count": total_rows,
            "trainable": not reasons,
            "untrainable_reasons": reasons,
        },
    )
    return receipt, False


def _source_datasets(
    datasets: list[dict[str, Any]], source: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if "dataset" not in source:
        return datasets
    matching = [d for d in datasets if d["dataset_uri"] == source["dataset"]]
    if len(matching) != 1:
        raise ValueError(f"{source['use']}: dataset must match exactly one governed Dataset")
    return matching


def validate_mix(receipt: Mapping[str, Any], artifacts: TrainingArtifacts) -> None:
    document = dict(receipt)
    expected = document.pop("receipt_digest", None)
    if expected != digest(document) or document.get("schema_version") != "1":
        raise ValueError("Mix Receipt identity/schema mismatch")
    if receipt.get("kind") != "mix":
        raise ValueError("not a Mix Receipt")
    if receipt["inputs"] != {
        source["source_id"]: source["govern_digest"] for source in receipt["sources"]
    }:
        raise ValueError("Mix inputs differ from their Govern Receipt digests")
    for ref in receipt["manifest"]:
        artifacts.verify(ref)
    for source in receipt["sources"]:
        artifacts.verify(source["data_descriptor"])
