"""Deterministic row conversion and Parquet/JSONL annotation codecs."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import zip_longest
from pathlib import Path
from typing import Any, cast

from recipe.common.core.contracts import canonical_text
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.models import DatasetManifest
from recipe.govern.governance.annotation.errors import AnnotationSchemaError
from recipe.govern.governance.annotation.models import DerivationProducer, EpisodeDerivation

ANNOTATION_SCHEMA_NAME = "roboflywheel.annotation"
ANNOTATION_SCHEMA_VERSION = "2"
ANNOTATION_PARQUET_ROW_GROUP_SIZE = 65_536
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class AnnotationFormat(str, Enum):
    """Supported physical representations of the same logical annotation rows."""

    PARQUET = "parquet"
    JSONL = "jsonl"


@dataclass(frozen=True, slots=True)
class AnnotationRow:
    """One fixed-schema annotation row.

    Child fields are all null for the single explanatory row emitted by an
    empty derivation result. ``sample_start`` and ``sample_end`` are otherwise
    either both present or both null for a non-media derivation.
    """

    dataset_id: str
    parent_episode_uid: str
    parent_episode_index: int
    child_key: str | None
    derivation_order: int | None
    sample_start: int | None
    sample_end: int | None
    producer: DerivationProducer
    empty_reason: str | None
    payload: Mapping[str, object]

    def __post_init__(self) -> None:
        _require_non_empty_string(self.dataset_id, "dataset_id")
        _require_non_empty_string(self.parent_episode_uid, "parent_episode_uid")
        _require_non_negative_integer(self.parent_episode_index, "parent_episode_index")
        if not isinstance(self.producer, DerivationProducer):
            raise AnnotationSchemaError("producer must be a DerivationProducer")
        payload = _copy_json_mapping(self.payload, "payload")

        if self.empty_reason is not None:
            _require_non_empty_string(self.empty_reason, "empty_reason")
            if any(
                value is not None
                for value in (
                    self.child_key,
                    self.derivation_order,
                    self.sample_start,
                    self.sample_end,
                )
            ):
                raise AnnotationSchemaError(
                    "empty annotation rows must have null child and sample fields"
                )
            if payload:
                raise AnnotationSchemaError("empty annotation rows must have an empty payload")
        else:
            _require_non_empty_string(self.child_key, "child_key")
            _require_non_negative_integer(self.derivation_order, "derivation_order")
            if (self.sample_start is None) != (self.sample_end is None):
                raise AnnotationSchemaError(
                    "sample_start and sample_end must either both be set or both be null"
                )
            if self.sample_start is not None and self.sample_end is not None:
                _require_non_negative_integer(self.sample_start, "sample_start")
                _require_non_negative_integer(self.sample_end, "sample_end")
                if self.sample_end <= self.sample_start:
                    raise AnnotationSchemaError("sample_end must be greater than sample_start")

        object.__setattr__(self, "payload", payload)

    @property
    def sort_key(self) -> tuple[object, ...]:
        return (
            self.parent_episode_index,
            self.parent_episode_uid,
            self.producer.name,
            self.producer.version,
            self.producer.parameters_sha256,
            -1 if self.derivation_order is None else self.derivation_order,
            "" if self.child_key is None else self.child_key,
        )

    @property
    def identity(self) -> tuple[str, str, str, str | None]:
        return (
            self.dataset_id,
            self.parent_episode_uid,
            self.producer.name,
            self.child_key,
        )

    def to_file_dict(self) -> dict[str, object]:
        """Return physical column values, including canonical JSON payload text."""

        return {
            "dataset_id": self.dataset_id,
            "parent_episode_uid": self.parent_episode_uid,
            "parent_episode_index": self.parent_episode_index,
            "child_key": self.child_key,
            "derivation_order": self.derivation_order,
            "sample_start": self.sample_start,
            "sample_end": self.sample_end,
            "producer": self.producer.to_dict(),
            "empty_reason": self.empty_reason,
            "payload": _canonical_json(self.payload),
        }

    @classmethod
    def from_file_dict(cls, raw: Mapping[str, object]) -> AnnotationRow:
        _require_exact_fields(
            raw,
            {
                "dataset_id",
                "parent_episode_uid",
                "parent_episode_index",
                "child_key",
                "derivation_order",
                "sample_start",
                "sample_end",
                "producer",
                "empty_reason",
                "payload",
            },
            "annotation row",
        )
        producer_raw = raw["producer"]
        if not isinstance(producer_raw, Mapping):
            raise AnnotationSchemaError("producer must be a mapping")
        payload_raw = raw["payload"]
        if not isinstance(payload_raw, str):
            raise AnnotationSchemaError("payload must be a canonical JSON string")
        try:
            payload = json.loads(payload_raw)
        except json.JSONDecodeError as error:
            raise AnnotationSchemaError("payload must be valid JSON") from error
        if not isinstance(payload, Mapping):
            raise AnnotationSchemaError("payload JSON must contain an object")
        try:
            producer = DerivationProducer.from_dict(producer_raw)
        except (TypeError, ValueError) as error:
            raise AnnotationSchemaError(
                "producer violates the derivation identity schema"
            ) from error
        return cls(
            dataset_id=_string_field(raw, "dataset_id"),
            parent_episode_uid=_string_field(raw, "parent_episode_uid"),
            parent_episode_index=_integer_field(raw, "parent_episode_index"),
            child_key=_optional_string_field(raw, "child_key"),
            derivation_order=_optional_integer_field(raw, "derivation_order"),
            sample_start=_optional_integer_field(raw, "sample_start"),
            sample_end=_optional_integer_field(raw, "sample_end"),
            producer=producer,
            empty_reason=_optional_string_field(raw, "empty_reason"),
            payload=cast(Mapping[str, object], payload),
        )


@dataclass(frozen=True, slots=True)
class AnnotationCounts:
    """Explain the relationship between derivation executions and persisted rows."""

    derivation_result_count: int
    non_empty_result_count: int
    empty_result_count: int
    child_row_count: int
    annotation_row_count: int

    def __post_init__(self) -> None:
        values = (
            self.derivation_result_count,
            self.non_empty_result_count,
            self.empty_result_count,
            self.child_row_count,
            self.annotation_row_count,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values
        ):
            raise AnnotationSchemaError("annotation counts must be non-negative integers")
        if self.derivation_result_count != self.non_empty_result_count + self.empty_result_count:
            raise AnnotationSchemaError("annotation derivation result count does not reconcile")
        if self.annotation_row_count != self.child_row_count + self.empty_result_count:
            raise AnnotationSchemaError("annotation row count does not reconcile")

    @classmethod
    def from_rows(cls, rows: Iterable[AnnotationRow]) -> AnnotationCounts:
        values = tuple(rows)
        result_kinds: dict[tuple[str, str], bool] = {}
        child_row_count = 0
        empty_result_count = 0
        for row in values:
            identity = (row.parent_episode_uid, row.producer.name)
            is_empty = row.empty_reason is not None
            previous = result_kinds.setdefault(identity, is_empty)
            if previous != is_empty:
                raise AnnotationSchemaError("one annotation result cannot mix child and empty rows")
            if is_empty:
                empty_result_count += 1
            else:
                child_row_count += 1
        non_empty_result_count = sum(not is_empty for is_empty in result_kinds.values())
        return cls(
            derivation_result_count=len(result_kinds),
            non_empty_result_count=non_empty_result_count,
            empty_result_count=empty_result_count,
            child_row_count=child_row_count,
            annotation_row_count=len(values),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "annotation_row_count": self.annotation_row_count,
            "child_row_count": self.child_row_count,
            "derivation_result_count": self.derivation_result_count,
            "empty_result_count": self.empty_result_count,
            "non_empty_result_count": self.non_empty_result_count,
        }


@dataclass(frozen=True, slots=True)
class AnnotationMaterializationResult:
    """Paths and counts for one local dual-format bundle."""

    run_id: str
    parquet_path: Path
    jsonl_path: Path
    row_count: int
    counts: AnnotationCounts


@dataclass(frozen=True, slots=True)
class AnnotationFileSummary:
    """Streaming counts for one canonical annotation representation."""

    row_count: int
    counts: AnnotationCounts


def rows_from_derivations(
    manifest: DatasetManifest,
    derivations: Iterable[EpisodeDerivation],
) -> tuple[AnnotationRow, ...]:
    """Convert parent-scoped derivations into one deterministic dataset row set."""

    if not isinstance(manifest, DatasetManifest):
        raise TypeError("manifest must be a DatasetManifest")
    rows: list[AnnotationRow] = []
    parent_producers: set[tuple[str, str]] = set()
    for derivation in derivations:
        if not isinstance(derivation, EpisodeDerivation):
            raise TypeError("derivations must contain EpisodeDerivation values")
        if derivation.dataset_uri != manifest.dataset_uri:
            raise AnnotationSchemaError(
                "annotation derivation dataset_uri differs from the target manifest"
            )
        parent_producer = (
            derivation.parent_episode_uid,
            derivation.producer.name,
        )
        if parent_producer in parent_producers:
            raise AnnotationSchemaError(
                "duplicate annotation result for one parent and producer is not allowed"
            )
        parent_producers.add(parent_producer)

        if not derivation.result.children:
            rows.append(
                AnnotationRow(
                    dataset_id=manifest.dataset_id,
                    parent_episode_uid=derivation.parent_episode_uid,
                    parent_episode_index=derivation.parent_episode_index,
                    child_key=None,
                    derivation_order=None,
                    sample_start=None,
                    sample_end=None,
                    producer=derivation.producer,
                    empty_reason=derivation.result.empty_reason,
                    payload={},
                )
            )
            continue

        for child in derivation.result.children:
            if (
                child.view_ref is not None
                and child.view_ref.parent_episode_uid != derivation.parent_episode_uid
            ):
                raise AnnotationSchemaError(
                    "derived annotation view_ref points to another parent Episode"
                )
            rows.append(
                AnnotationRow(
                    dataset_id=manifest.dataset_id,
                    parent_episode_uid=derivation.parent_episode_uid,
                    parent_episode_index=derivation.parent_episode_index,
                    child_key=child.child_key,
                    derivation_order=child.order,
                    sample_start=(
                        child.view_ref.sample_start if child.view_ref is not None else None
                    ),
                    sample_end=child.view_ref.sample_end if child.view_ref is not None else None,
                    producer=derivation.producer,
                    empty_reason=None,
                    # AnnotationRow takes an independent JSON copy; copying the
                    # child's public payload view here would duplicate that work.
                    payload={
                        "field_patch": child.field_patch,
                        "metadata_patch": child.metadata_patch,
                    },
                )
            )
    return canonicalize_annotation_rows(rows)


def canonicalize_annotation_rows(rows: Iterable[AnnotationRow]) -> tuple[AnnotationRow, ...]:
    values = tuple(rows)
    if any(not isinstance(row, AnnotationRow) for row in values):
        raise TypeError("rows must contain AnnotationRow values")
    identities = [row.identity for row in values]
    if len(identities) != len(set(identities)):
        raise AnnotationSchemaError("duplicate annotation row identity is not allowed")
    dataset_ids = {row.dataset_id for row in values}
    if len(dataset_ids) > 1:
        raise AnnotationSchemaError("one annotation file may contain only one dataset_id")
    return tuple(sorted(values, key=lambda row: row.sort_key))


def annotation_arrow_schema() -> Any:
    arrow, _ = _load_pyarrow()
    producer = arrow.struct(
        [
            arrow.field("name", arrow.string(), nullable=False),
            arrow.field("version", arrow.string(), nullable=False),
            arrow.field("parameters_sha256", arrow.string(), nullable=False),
        ]
    )
    return arrow.schema(
        [
            arrow.field("dataset_id", arrow.string(), nullable=False),
            arrow.field("parent_episode_uid", arrow.string(), nullable=False),
            arrow.field("parent_episode_index", arrow.int64(), nullable=False),
            arrow.field("child_key", arrow.string(), nullable=True),
            arrow.field("derivation_order", arrow.int64(), nullable=True),
            arrow.field("sample_start", arrow.int64(), nullable=True),
            arrow.field("sample_end", arrow.int64(), nullable=True),
            arrow.field("producer", producer, nullable=False),
            arrow.field("empty_reason", arrow.string(), nullable=True),
            arrow.field("payload", arrow.string(), nullable=False),
        ]
    )


def write_annotation_file(
    path: str | Path,
    *,
    rows: Iterable[AnnotationRow],
    storage_format: AnnotationFormat,
) -> tuple[AnnotationRow, ...]:
    """Write one deterministic physical representation and return canonical rows."""

    if not isinstance(storage_format, AnnotationFormat):
        raise AnnotationSchemaError("storage_format must be an AnnotationFormat")
    ordered = canonicalize_annotation_rows(rows)
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise AnnotationSchemaError(
            f"failed to create annotation output directory: {target.parent}"
        ) from error
    if storage_format is AnnotationFormat.PARQUET:
        _write_parquet(target, ordered)
    else:
        _write_jsonl(target, ordered)
    return ordered


def read_annotation_file(
    path: str | Path,
    *,
    storage_format: AnnotationFormat,
) -> tuple[AnnotationRow, ...]:
    if not isinstance(storage_format, AnnotationFormat):
        raise AnnotationSchemaError("storage_format must be an AnnotationFormat")
    rows = (
        _read_parquet(Path(path))
        if storage_format is AnnotationFormat.PARQUET
        else _read_jsonl(Path(path))
    )
    ordered = canonicalize_annotation_rows(rows)
    if rows != ordered:
        raise AnnotationSchemaError("annotation rows are not in canonical order")
    return ordered


def write_annotation_bundle(
    output_dir: str | Path,
    *,
    run_id: str,
    rows: Iterable[AnnotationRow],
) -> AnnotationMaterializationResult:
    """Replace one run's local Parquet/JSONL files after dual read-back verification."""

    normalized_run_id = validate_annotation_run_id(run_id)
    ordered = canonicalize_annotation_rows(rows)
    output_root = Path(output_dir)
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise AnnotationSchemaError(
            f"failed to create annotation output directory: {output_root}"
        ) from error

    parquet_path = output_root / f"{normalized_run_id}.{AnnotationFormat.PARQUET.value}"
    jsonl_path = output_root / f"{normalized_run_id}.{AnnotationFormat.JSONL.value}"
    with tempfile.TemporaryDirectory(
        dir=output_root,
        prefix=f".{normalized_run_id}.",
    ) as directory:
        scratch = Path(directory)
        scratch_parquet = scratch / parquet_path.name
        scratch_jsonl = scratch / jsonl_path.name
        write_annotation_file(
            scratch_parquet,
            rows=ordered,
            storage_format=AnnotationFormat.PARQUET,
        )
        write_annotation_file(
            scratch_jsonl,
            rows=ordered,
            storage_format=AnnotationFormat.JSONL,
        )
        parquet_rows = read_annotation_file(
            scratch_parquet,
            storage_format=AnnotationFormat.PARQUET,
        )
        jsonl_rows = read_annotation_file(
            scratch_jsonl,
            storage_format=AnnotationFormat.JSONL,
        )
        if parquet_rows != ordered or jsonl_rows != ordered:
            raise AnnotationSchemaError(
                "annotation Parquet/JSONL read-back differs from materialized rows"
            )
        try:
            os.replace(scratch_parquet, parquet_path)
            os.replace(scratch_jsonl, jsonl_path)
        except OSError as error:
            raise AnnotationSchemaError(
                f"failed to replace annotation files for run {normalized_run_id!r}"
            ) from error

    return AnnotationMaterializationResult(
        run_id=normalized_run_id,
        parquet_path=parquet_path,
        jsonl_path=jsonl_path,
        row_count=len(ordered),
        counts=AnnotationCounts.from_rows(ordered),
    )


def validate_annotation_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        raise AnnotationSchemaError(
            "run_id must be 1-128 path-safe ASCII characters and not start with punctuation"
        )
    return run_id


def write_ordered_annotation_file(
    path: str | Path,
    *,
    rows: Iterable[AnnotationRow],
    storage_format: AnnotationFormat,
) -> AnnotationFileSummary:
    """Stream canonical rows to one file without retaining the dataset in memory."""

    if not isinstance(storage_format, AnnotationFormat):
        raise AnnotationSchemaError("storage_format must be an AnnotationFormat")
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise AnnotationSchemaError(
            f"failed to create annotation output directory: {target.parent}"
        ) from error
    accumulator = _AnnotationStreamAccumulator()
    observed_rows = _observe_annotation_rows(rows, accumulator)
    if storage_format is AnnotationFormat.PARQUET:
        _write_parquet_stream(target, observed_rows)
    else:
        _write_jsonl_stream(target, observed_rows)
    return accumulator.finish()


def iter_annotation_file(
    path: str | Path,
    *,
    storage_format: AnnotationFormat,
) -> Iterator[AnnotationRow]:
    """Yield physical rows incrementally; canonical-order validation is separate."""

    if not isinstance(storage_format, AnnotationFormat):
        raise AnnotationSchemaError("storage_format must be an AnnotationFormat")
    if storage_format is AnnotationFormat.PARQUET:
        yield from _iter_parquet(Path(path))
    else:
        yield from _iter_jsonl(Path(path))


def summarize_annotation_rows(rows: Iterable[AnnotationRow]) -> AnnotationFileSummary:
    """Validate canonical order while computing counts incrementally."""

    accumulator = _AnnotationStreamAccumulator()
    for _ in _observe_annotation_rows(rows, accumulator):
        pass
    return accumulator.finish()


def verify_annotation_file(
    path: str | Path,
    *,
    storage_format: AnnotationFormat,
    expected: AnnotationFileSummary,
    expected_rows: Iterable[AnnotationRow] | None = None,
) -> AnnotationFileSummary:
    rows = iter_annotation_file(path, storage_format=storage_format)
    if expected_rows is not None:
        source_rows = rows
        missing = object()

        def checked_rows() -> Iterator[AnnotationRow]:
            for actual, wanted in zip_longest(source_rows, expected_rows, fillvalue=missing):
                if actual != wanted:
                    raise AnnotationSchemaError("annotation file read-back row differs")
                assert isinstance(actual, AnnotationRow)
                yield actual

        rows = checked_rows()
    observed = summarize_annotation_rows(rows)
    if observed != expected:
        raise AnnotationSchemaError(
            "annotation file read-back differs from expected count or accounting"
        )
    return observed


class _AnnotationStreamAccumulator:
    def __init__(self) -> None:
        self._row_count = 0
        self._non_empty_result_count = 0
        self._empty_result_count = 0
        self._child_row_count = 0
        self._current_result: tuple[str, str] | None = None
        self._current_result_empty: bool | None = None
        self._dataset_id: str | None = None
        self._previous_sort_key: tuple[object, ...] | None = None
        self._previous_identity: tuple[str, str, str, str | None] | None = None

    def observe(self, row: AnnotationRow) -> None:
        if not isinstance(row, AnnotationRow):
            raise TypeError("rows must contain AnnotationRow values")
        self._observe(
            row.dataset_id,
            row.sort_key,
            row.identity,
            (row.parent_episode_uid, row.producer.name),
            row.empty_reason is not None,
        )

    def observe_record(self, row: Mapping[str, Any]) -> None:
        """Account a physical row matched against already validated input bytes."""
        producer = row["producer"]
        identity = (
            row["dataset_id"],
            row["parent_episode_uid"],
            producer["name"],
            row["child_key"],
        )
        key = (
            row["parent_episode_index"],
            row["parent_episode_uid"],
            producer["name"],
            producer["version"],
            producer["parameters_sha256"],
            -1 if row["derivation_order"] is None else row["derivation_order"],
            "" if row["child_key"] is None else row["child_key"],
        )
        self._observe(
            row["dataset_id"],
            key,
            identity,
            (row["parent_episode_uid"], producer["name"]),
            row["empty_reason"] is not None,
        )

    def _observe(
        self,
        dataset_id: str,
        sort_key: tuple[object, ...],
        identity: tuple[str, str, str, str | None],
        result_identity: tuple[str, str],
        is_empty: bool,
    ) -> None:
        if self._dataset_id is None:
            self._dataset_id = dataset_id
        elif self._dataset_id != dataset_id:
            raise AnnotationSchemaError("one annotation file may contain only one dataset_id")
        if self._previous_sort_key is not None and sort_key < self._previous_sort_key:
            raise AnnotationSchemaError("annotation rows are not in canonical order")
        if self._previous_identity == identity:
            raise AnnotationSchemaError("duplicate annotation row identity is not allowed")

        if result_identity != self._current_result:
            if self._current_result is not None:
                if self._current_result_empty:
                    self._empty_result_count += 1
                else:
                    self._non_empty_result_count += 1
            self._current_result = result_identity
            self._current_result_empty = is_empty
        elif self._current_result_empty != is_empty:
            raise AnnotationSchemaError("one annotation result cannot mix child and empty rows")
        if is_empty:
            if result_identity == self._current_result and self._previous_identity is not None:
                previous_result = (self._previous_identity[1], self._previous_identity[2])
                if previous_result == result_identity:
                    raise AnnotationSchemaError(
                        "empty annotation result must contain exactly one row"
                    )
        else:
            self._child_row_count += 1

        self._row_count += 1
        self._previous_sort_key = sort_key
        self._previous_identity = identity

    def finish(self) -> AnnotationFileSummary:
        non_empty = self._non_empty_result_count
        empty = self._empty_result_count
        if self._current_result is not None:
            if self._current_result_empty:
                empty += 1
            else:
                non_empty += 1
        counts = AnnotationCounts(
            derivation_result_count=non_empty + empty,
            non_empty_result_count=non_empty,
            empty_result_count=empty,
            child_row_count=self._child_row_count,
            annotation_row_count=self._row_count,
        )
        return AnnotationFileSummary(
            row_count=self._row_count,
            counts=counts,
        )


def _observe_annotation_rows(
    rows: Iterable[AnnotationRow], accumulator: _AnnotationStreamAccumulator
) -> Iterator[AnnotationRow]:
    for row in rows:
        accumulator.observe(row)
        yield row


def _write_parquet(path: Path, rows: tuple[AnnotationRow, ...]) -> None:
    _write_parquet_stream(path, iter(rows))


def _write_parquet_stream(path: Path, rows: Iterable[AnnotationRow]) -> None:
    _write_parquet_records(path, (row.to_file_dict() for row in rows))


def _write_parquet_records(path: Path, records: Iterable[dict[str, object]]) -> None:
    arrow, parquet = _load_pyarrow()
    schema = annotation_arrow_schema().with_metadata(
        {
            b"roboflywheel.annotation.schema_name": ANNOTATION_SCHEMA_NAME.encode("ascii"),
            b"roboflywheel.annotation.schema_version": ANNOTATION_SCHEMA_VERSION.encode("ascii"),
        }
    )
    writer = None
    batch: list[dict[str, object]] = []
    try:
        writer = parquet.ParquetWriter(
            path,
            schema,
            compression="zstd",
            use_dictionary=False,
            write_statistics=True,
            data_page_version="1.0",
        )
        for record in records:
            batch.append(record)
            if len(batch) >= ANNOTATION_PARQUET_ROW_GROUP_SIZE:
                writer.write_table(
                    arrow.Table.from_pylist(batch, schema=schema),
                    row_group_size=ANNOTATION_PARQUET_ROW_GROUP_SIZE,
                )
                batch.clear()
        if batch:
            writer.write_table(
                arrow.Table.from_pylist(batch, schema=schema),
                row_group_size=ANNOTATION_PARQUET_ROW_GROUP_SIZE,
            )
    except Exception as error:
        raise AnnotationSchemaError(f"failed to write annotation Parquet file: {path}") from error
    finally:
        if writer is not None:
            writer.close()


def _read_parquet(path: Path) -> tuple[AnnotationRow, ...]:
    return tuple(_iter_parquet(path))


def _iter_parquet(
    path: Path, *, row_batch_size: int = ANNOTATION_PARQUET_ROW_GROUP_SIZE
) -> Iterator[AnnotationRow]:
    for item in _iter_parquet_records(path, row_batch_size=row_batch_size):
        yield AnnotationRow.from_file_dict(item)


def _iter_parquet_records(
    path: Path, *, row_batch_size: int = ANNOTATION_PARQUET_ROW_GROUP_SIZE
) -> Iterator[dict[str, Any]]:
    if type(row_batch_size) is not int or row_batch_size <= 0:
        raise ValueError("annotation row batch size must be a positive integer")
    _, parquet = _load_pyarrow()
    try:
        parquet_file = parquet.ParquetFile(path)
    except Exception as error:
        raise AnnotationSchemaError(f"failed to read annotation Parquet file: {path}") from error
    schema = parquet_file.schema_arrow
    if not schema.remove_metadata().equals(annotation_arrow_schema(), check_metadata=False):
        raise AnnotationSchemaError(
            f"annotation Parquet physical schema does not match version {ANNOTATION_SCHEMA_VERSION}"
        )
    metadata = schema.metadata or {}
    if metadata.get(b"roboflywheel.annotation.schema_name") != ANNOTATION_SCHEMA_NAME.encode(
        "ascii"
    ) or metadata.get(
        b"roboflywheel.annotation.schema_version"
    ) != ANNOTATION_SCHEMA_VERSION.encode("ascii"):
        raise AnnotationSchemaError("annotation Parquet schema metadata is missing or unsupported")
    try:
        for batch in parquet_file.iter_batches(batch_size=row_batch_size):
            yield from batch.to_pylist()
    except AnnotationSchemaError:
        raise
    except Exception as error:
        raise AnnotationSchemaError(f"failed to read annotation Parquet file: {path}") from error


def _verify_parquet_records(
    path: Path, expected_records: Iterable[dict[str, object]], expected: AnnotationFileSummary
) -> AnnotationFileSummary:
    accumulator = _AnnotationStreamAccumulator()
    missing = object()
    for actual, wanted in zip_longest(
        _iter_parquet_records(path), expected_records, fillvalue=missing
    ):
        if not isinstance(actual, dict) or not isinstance(wanted, dict):
            raise AnnotationSchemaError("annotation file read-back row differs")
        logical = []
        for record in (actual, wanted):
            payload = record.get("payload")
            if not isinstance(payload, str):
                raise AnnotationSchemaError("payload must be a canonical JSON string")
            try:
                decoded = json.loads(payload)
            except ValueError as error:
                raise AnnotationSchemaError("payload must be valid JSON") from error
            if not isinstance(decoded, dict):
                raise AnnotationSchemaError("payload JSON must contain an object")
            logical.append({**record, "payload": decoded})
        if _canonical_json(logical[0]) != _canonical_json(logical[1]):
            raise AnnotationSchemaError("annotation file read-back row differs")
        accumulator.observe_record(actual)
    observed = accumulator.finish()
    if observed != expected:
        raise AnnotationSchemaError(
            "annotation file read-back differs from expected count or accounting"
        )
    return observed


def _write_jsonl(path: Path, rows: tuple[AnnotationRow, ...]) -> None:
    _write_jsonl_stream(path, iter(rows))


def _write_jsonl_stream(path: Path, rows: Iterable[AnnotationRow]) -> None:
    try:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(_canonical_json(row.to_file_dict()) + "\n")
    except OSError as error:
        raise AnnotationSchemaError(f"failed to write annotation JSONL file: {path}") from error


def _read_jsonl(path: Path) -> tuple[AnnotationRow, ...]:
    return tuple(_iter_jsonl(path))


def _iter_jsonl(path: Path) -> Iterator[AnnotationRow]:
    try:
        stream = path.open("r", encoding="utf-8")
    except OSError as error:
        raise AnnotationSchemaError(f"failed to read annotation JSONL file: {path}") from error
    with stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise AnnotationSchemaError(
                    f"invalid annotation JSONL object at line {line_number}"
                ) from error
            if not isinstance(raw, Mapping):
                raise AnnotationSchemaError(
                    f"annotation JSONL line {line_number} must contain an object"
                )
            yield AnnotationRow.from_file_dict(raw)


def _canonical_json(value: object) -> str:
    try:
        return canonical_text(value)
    except (TypeError, ValueError) as error:
        raise AnnotationSchemaError("annotation value must be JSON-compatible") from error


def _copy_json_mapping(value: Mapping[str, object], field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise AnnotationSchemaError(f"{field_name} must be a mapping")
    try:
        copied = json.loads(_canonical_json(value))
    except AnnotationSchemaError as error:
        raise AnnotationSchemaError(f"{field_name} must contain JSON-compatible values") from error
    if not isinstance(copied, dict):  # pragma: no cover
        raise AnnotationSchemaError(f"{field_name} must be a mapping")
    return cast(dict[str, Any], copied)


def _load_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "annotation Parquet support requires the 'lerobot' extra"
        ) from error
    return arrow, parquet


def _require_exact_fields(raw: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing or unknown:
        raise AnnotationSchemaError(f"invalid {name} fields: missing={missing}, unknown={unknown}")


def _require_non_empty_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise AnnotationSchemaError(f"{name} must be a non-empty string")


def _require_non_negative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AnnotationSchemaError(f"{name} must be a non-negative integer")


def _string_field(raw: Mapping[str, object], name: str) -> str:
    value = raw[name]
    _require_non_empty_string(value, name)
    return cast(str, value)


def _optional_string_field(raw: Mapping[str, object], name: str) -> str | None:
    value = raw[name]
    if value is not None:
        _require_non_empty_string(value, name)
    return cast(str | None, value)


def _integer_field(raw: Mapping[str, object], name: str) -> int:
    value = raw[name]
    _require_non_negative_integer(value, name)
    return cast(int, value)


def _optional_integer_field(raw: Mapping[str, object], name: str) -> int | None:
    value = raw[name]
    if value is not None:
        _require_non_negative_integer(value, name)
    return cast(int | None, value)
