"""Versioned, lossless trace rows and bounded Parquet shard publication."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage.artifacts import TrainingArtifacts

TRACE_SCHEMA = "track4world-trace/v1"
TRACE_FIELDS = {
    "uvz": ("float32", (256, 50, 3)),
    "valid": ("uint8", (256, 50)),
    "anchor_uvz": ("float32", (256, 3)),
    "anchor_valid": ("uint8", (256,)),
    "cls": ("int8", (256,)),
    "instance": ("int16", (256,)),
}


def trace_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("episode_uid", pa.string()),
            ("data_frame_index", pa.int64()),
            ("video_frame_index", pa.int64()),
            ("video_timestamp", pa.float64()),
            *[
                (
                    name,
                    pa.list_(pa.field("element", pa.from_numpy_dtype(dtype)), int(np.prod(shape))),
                )
                for name, (dtype, shape) in TRACE_FIELDS.items()
            ],
        ],
        metadata={b"trace_schema": TRACE_SCHEMA.encode(), b"shapes": canonical_bytes(TRACE_FIELDS)},
    )


def trace_table(
    uid: str, data_index: int, video_index: int, timestamp: float, trace: Mapping[str, Any]
) -> Any:
    import pyarrow as pa

    schema = trace_schema()
    columns = [
        pa.array([value], type=schema.field(name).type)
        for name, value in (
            ("episode_uid", uid),
            ("data_frame_index", data_index),
            ("video_frame_index", video_index),
            ("video_timestamp", timestamp),
        )
    ]
    for name, (dtype, shape) in TRACE_FIELDS.items():
        value = trace[name]
        if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
            raise ValueError(f"trace {name} shape/dtype differs from {TRACE_SCHEMA}")
        if not np.isfinite(value).all():
            raise ValueError(f"trace {name} has nonfinite values")
        if name in {"valid", "anchor_valid"} and np.any(value > 1):
            raise ValueError("trace masks must contain zero or one")
        if name in {"cls", "instance"} and np.any(value != -1):
            raise ValueError("trace class/instance placeholders must be -1")
        columns.append(pa.FixedSizeListArray.from_arrays(pa.array(value.ravel()), int(value.size)))
    return pa.Table.from_arrays(columns, schema=schema)


def parquet_writer(path: Path) -> Any:
    import pyarrow.parquet as pq

    # String identity stays PLAIN; BSS applies to numeric physical leaf columns.
    leaves = ["data_frame_index", "video_frame_index", "video_timestamp"] + [
        name + ".list.element" for name in TRACE_FIELDS
    ]
    return pq.ParquetWriter(
        path,
        trace_schema(),
        compression="zstd",
        compression_level=3,
        use_dictionary=False,
        use_byte_stream_split=leaves,
    )


def write_trace_shards(
    tables: Iterable[Any],
    artifacts: TrainingArtifacts,
    prefix: str,
    shard_bytes: int,
) -> list[dict[str, Any]]:
    """Stream one-anchor tables; shard boundaries do not imply Episode boundaries."""
    if shard_bytes <= 0:
        raise ValueError("trace shard budget must be positive")
    path = artifacts.scratch / "trace-shard.parquet"
    writer: Any = None
    result: list[dict[str, Any]] = []
    start = stop = 0

    def flush() -> None:
        nonlocal writer, start
        if writer is None:
            return
        writer.close()
        writer = None
        from recipe.common.storage._io import compute_file_identity

        sha = compute_file_identity(path).sha256
        ref = artifacts.commit_file(f"{prefix}/part-{len(result):08d}-{sha}.parquet", path)
        result.append({"start": start, "stop": stop, "artifact": ref})
        start = stop

    try:
        for table in tables:
            if table.num_rows != 1 or not table.schema.equals(trace_schema(), check_metadata=True):
                raise ValueError("trace writer requires one canonical anchor per table")
            if writer is None:
                writer = parquet_writer(path)
            writer.write_table(table, row_group_size=1)
            stop += 1
            if path.stat().st_size >= shard_bytes:
                flush()
        flush()
    finally:
        if writer is not None:
            writer.close()
        path.unlink(missing_ok=True)
    return result


def validate_trace_receipt(
    receipt: Mapping[str, Any], artifacts: TrainingArtifacts | None = None
) -> None:
    value = dict(receipt)
    if value.pop("receipt_digest", None) != digest(value) or value.get("kind") != "training_trace":
        raise ValueError("trace receipt digest/kind differs")
    if value.get("schema_version") != "1" or value.get("trace_schema") != TRACE_SCHEMA:
        raise ValueError("unsupported trace schema")
    if type(value.get("frame_count")) is not int or value["frame_count"] <= 0:
        raise ValueError("trace receipt must cover nonempty input")
    cursor = 0
    for shard in receipt["shards"]:
        if (
            type(shard["start"]) is not int
            or type(shard["stop"]) is not int
            or shard["start"] != cursor
            or shard["stop"] <= cursor
        ):
            raise ValueError("trace shard ranges are not contiguous")
        if artifacts is not None:
            import pyarrow.parquet as pq

            with artifacts.local_file(shard["artifact"]) as path, pq.ParquetFile(path) as parquet:
                if not parquet.schema_arrow.equals(trace_schema(), check_metadata=True):
                    raise ValueError("trace Parquet schema differs")
                if (
                    parquet.metadata.num_rows != shard["stop"] - cursor
                    or parquet.num_row_groups != parquet.metadata.num_rows
                ):
                    raise ValueError("trace row count/group layout differs")
        cursor = shard["stop"]
    if cursor != receipt["frame_count"]:
        raise ValueError("trace coverage differs from receipt")


def read_trace_row(parquet: Any, index: int) -> dict[str, Any]:
    table = parquet.read_row_group(index, use_threads=False)
    if table.num_rows != 1 or not table.schema.equals(trace_schema(), check_metadata=True):
        raise ValueError("invalid trace Parquet row/schema")
    result = {
        name: table[name][0].as_py()
        for name in (
            "episode_uid",
            "data_frame_index",
            "video_frame_index",
            "video_timestamp",
        )
    }
    for name, (dtype, shape) in TRACE_FIELDS.items():
        values = table[name].chunk(0).values.to_numpy(zero_copy_only=False).reshape(shape).copy()
        if values.dtype != dtype or not np.isfinite(values).all():
            raise ValueError(f"invalid trace {name}")
        result[name] = values
    return result
