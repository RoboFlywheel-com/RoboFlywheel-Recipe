"""Self-describing storage of structured Converge attributes in decision shards."""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from recipe.common.core.contracts import canonical_text
from recipe.common.core.errors import DataInvariantError
from recipe.govern.pipeline.multipass.models import (
    ControlShard,
    ConvergeOutputs,
    DecisionOutcome,
    DecisionRecord,
)

if TYPE_CHECKING:
    import pyarrow as pa

_FORMAT = {b"recipe.decisions": b"structured-json-attributes/v1"}
_ID_COLUMNS = (
    "dataset_id",
    "source_order",
    "episode_uid",
    "decision",
    "reason_code",
    "group_id",
    "representative_uid",
)

# Bound transfer objects independently of the number of narrow rows in the shard.
# A single wider Episode remains indivisible. Row groups bound selective decode.
SHARD_TARGET_BYTES = 64 * 1024 * 1024
_ROW_GROUP_TARGET_BYTES = 1024 * 1024


def _schema(attribute_types: Mapping[str, pa.DataType]) -> pa.Schema:
    import pyarrow as pa

    return pa.schema(
        [(name, pa.int64() if name == "source_order" else pa.string()) for name in _ID_COLUMNS]
        + [
            ("other_outputs", pa.binary()),
            ("structured_attributes", pa.struct(sorted(attribute_types.items()))),
        ],
        metadata=_FORMAT,
    )


def write_decision_payload(
    records: Sequence[DecisionRecord], attribute_types: Mapping[str, pa.DataType]
) -> bytes:
    """Encode canonical JSON object attributes as declared Arrow structs.

    The schema is supplied by the producer and travels with the immutable file.
    Check the decoded representation before publication: Arrow otherwise quietly
    discards unknown struct fields and coerces numbers or inserts missing keys.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = _schema(attribute_types)
    sink = pa.BufferOutputStream()
    rows: list[dict[str, Any]] = []
    original: list[dict[str, str]] = []
    batch_bytes = 0

    def flush(writer: pq.ParquetWriter) -> None:
        table = pa.Table.from_pylist(rows, schema=schema)
        for actual, expected in zip(table["structured_attributes"], original, strict=True):
            restored = {k: canonical_text(v) for k, v in actual.as_py().items() if v is not None}
            if restored != expected:
                raise DataInvariantError(
                    "structured decision attribute differs from its Arrow schema"
                )
        writer.write_table(table)
        rows.clear()
        original.clear()

    try:
        with pq.ParquetWriter(sink, schema, compression="zstd", write_statistics=False) as writer:
            for record in records:
                other = dict(record.outputs.attributes)
                attrs: dict[str, str] = {}
                for name in attribute_types:
                    if name in other:
                        value = other.pop(name)
                        if not isinstance(value, str):
                            raise DataInvariantError(
                                "structured decision attribute must be canonical JSON"
                            )
                        attrs[name] = value
                size = sum(len(value) for value in attrs.values())
                if rows and size + batch_bytes > _ROW_GROUP_TARGET_BYTES:
                    flush(writer)
                    batch_bytes = 0
                raw = record.to_dict()
                raw.pop("outputs", None)
                rest = ConvergeOutputs(
                    scores=record.outputs.scores, attributes=tuple(other.items())
                )
                raw["other_outputs"] = (
                    None if rest.is_empty else canonical_text(rest.to_dict()).encode()
                )
                raw["structured_attributes"] = {k: json.loads(v) for k, v in attrs.items()}
                rows.append(raw)
                original.append(attrs)
                batch_bytes += size
            if rows:
                flush(writer)
    except (ValueError, TypeError, OverflowError, pa.ArrowException) as error:
        raise DataInvariantError(f"invalid structured decision attribute: {error}") from error
    return cast(bytes, sink.getvalue().to_pybytes())


def iter_decision_rows(
    source: Path | bytes | memoryview | BinaryIO,
    shard: ControlShard,
    row_indices: Sequence[int] | None = None,
    *,
    include_outputs: bool = True,
) -> Iterator[DecisionRecord]:
    """Read selected ascending rows from an already authenticated Parquet shard.

    The transport verifies its immutable bytes once. Selected reads open only
    overlapping row groups, and planning can project out all output columns.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if row_indices is not None and any(
        type(index) is not int
        or index < 0
        or index >= shard.row_count
        or (position and index <= row_indices[position - 1])
        for position, index in enumerate(row_indices)
    ):
        raise DataInvariantError("decision row indices must be ascending and within the shard")
    try:
        with pq.ParquetFile(
            pa.BufferReader(source) if isinstance(source, (bytes, memoryview)) else source
        ) as file:
            schema = file.schema_arrow
            if file.metadata.num_rows != shard.row_count or schema.metadata != _FORMAT:
                raise DataInvariantError(f"Parquet decisions metadata mismatch: {shard.path}")
            columns = None if include_outputs else list(_ID_COLUMNS)
            start = 0
            for group in range(file.num_row_groups):
                stop = start + file.metadata.row_group(group).num_rows
                if row_indices is not None:
                    first = bisect_left(row_indices, start)
                    last = bisect_left(row_indices, stop, lo=first)
                    if first == len(row_indices):
                        break
                    if first == last:
                        start = stop
                        continue
                table = file.read_row_group(group, columns=columns, use_threads=False)
                if row_indices is not None and last - first < table.num_rows:
                    # Frozen Tasks usually occupy a contiguous slice. Arrow can
                    # expose it without copying nested buffers for every match.
                    offset = row_indices[first] - start
                    size = last - first
                    if row_indices[last - 1] - row_indices[first] + 1 == size:
                        table = table.slice(offset, size)
                    else:
                        table = table.take([index - start for index in row_indices[first:last]])
                for raw in table.to_pylist():
                    outputs = ConvergeOutputs()
                    if include_outputs:
                        other = raw.pop("other_outputs")
                        if other is not None:
                            outputs = ConvergeOutputs.from_dict(json.loads(other))
                        structured = raw.pop("structured_attributes")
                        attrs = tuple(
                            (k, canonical_text(v)) for k, v in structured.items() if v is not None
                        )
                        if attrs:
                            outputs = ConvergeOutputs(
                                scores=outputs.scores, attributes=outputs.attributes + attrs
                            )
                    raw["decision"] = DecisionOutcome(raw["decision"])
                    yield DecisionRecord(**raw, outputs=outputs)
                start = stop
    except (KeyError, ValueError, TypeError, OSError, pa.ArrowException) as error:
        raise DataInvariantError(f"invalid Parquet decision shard {shard.path}: {error}") from error
