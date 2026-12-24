"""Build a deterministic Training Manifest from a finalized Collection Catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml  # type: ignore[import-untyped]

from recipe.common.core import EpisodeRef, SourceRef
from recipe.common.core.contracts import canonical_bytes
from recipe.common.storage import join_uri
from recipe.common.utils.filesystem import sha256_file
from recipe.govern.governance.catalog import (
    CATALOG_SCHEMA_NAME,
    CATALOG_SCHEMA_VERSION,
    CATALOG_SHARD_SORT_KEY,
)

TRAINING_MANIFEST_SCHEMA_NAME = "roboflywheel.training_manifest"
TRAINING_MANIFEST_SCHEMA_VERSION = "2"
TRAINING_MANIFEST_ROW_GROUP_SIZE = 65_536
_LOCATOR_COLUMNS = ("episode_uid", "dataset_ordinal", "episode_key", "source_order", "data_path")
_FILTER_SCHEMA_VERSION = "1"
_CATALOG_FILE_RE = re.compile(r"^catalog-(?P<run_id>.+)-(?P<index>[0-9]{4})\.parquet$")
_LEAF_OPERATORS = frozenset(
    {
        "contains",
        "contains_all",
        "contains_any",
        "eq",
        "ge",
        "gt",
        "in",
        "is_null",
        "le",
        "lt",
        "ne",
        "not_in",
        "not_null",
    }
)
_SCALAR_TYPES = (str, int, float, bool)


class TrainingManifestError(ValueError):
    """Raised when a Catalog or filter specification cannot produce a manifest."""


@dataclass(frozen=True, slots=True)
class FilterSpec:
    """Validated, declarative filter and output projection."""

    columns: tuple[str, ...]
    predicate: dict[str, object]
    digest: str


@dataclass(frozen=True, slots=True)
class TrainingManifestSummary:
    """Stable identity and size information for one written manifest."""

    output_path: Path
    source_run_id: str
    row_count: int
    size_bytes: int
    sha256: str
    filter_spec_digest: str
    metadata_path: Path

    def to_dict(self) -> dict[str, object]:
        return {
            "filter_spec_digest": self.filter_spec_digest,
            "metadata_path": str(self.metadata_path),
            "output_path": str(self.output_path),
            "row_count": self.row_count,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "source_run_id": self.source_run_id,
        }


def load_filter_spec(path: str | Path) -> FilterSpec:
    """Load and validate a versioned YAML filter specification."""

    spec_path = Path(path)
    try:
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TrainingManifestError(f"cannot read filter spec {spec_path}: {error}") from error
    except yaml.YAMLError as error:
        raise TrainingManifestError(f"invalid YAML filter spec {spec_path}: {error}") from error

    mapping = _require_mapping(raw, "filter spec")
    _require_exact_keys(mapping, {"columns", "predicate", "schema_version"}, "filter spec")
    if mapping["schema_version"] != _FILTER_SCHEMA_VERSION:
        raise TrainingManifestError(
            "filter spec schema_version must be "
            f"{_FILTER_SCHEMA_VERSION!r}, got {mapping['schema_version']!r}"
        )

    raw_columns = mapping["columns"]
    if not isinstance(raw_columns, list) or not raw_columns:
        raise TrainingManifestError("filter spec columns must be a non-empty list")
    columns: list[str] = []
    for index, value in enumerate(raw_columns):
        if not isinstance(value, str) or not value.strip():
            raise TrainingManifestError(f"filter spec columns[{index}] must be a non-empty string")
        columns.append(value)
    if len(columns) != len(set(columns)):
        raise TrainingManifestError("filter spec columns must not contain duplicates")

    predicate = parse_predicate(mapping["predicate"], path="predicate")
    canonical = {
        "columns": columns,
        "predicate": predicate,
        "schema_version": _FILTER_SCHEMA_VERSION,
    }
    try:
        encoded = json.dumps(
            canonical,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TrainingManifestError(f"filter spec is not canonical JSON data: {error}") from error
    return FilterSpec(tuple(columns), predicate, hashlib.sha256(encoded).hexdigest())


def build_training_manifest(
    *,
    catalog_dir: str | Path | Sequence[str | Path],
    spec: FilterSpec | str | Path,
    output_path: str | Path,
) -> TrainingManifestSummary:
    """Filter one Catalog generation into a self-contained two-file manifest."""

    dataset_module, parquet = _load_pyarrow()
    catalog_paths = _normalize_catalog_dirs(catalog_dir)
    if len(catalog_paths) != 1:
        raise TrainingManifestError("one Training Manifest requires exactly one Catalog generation")
    inspected = tuple(inspect_catalog_run(path, parquet=parquet) for path in catalog_paths)
    paths = tuple(path for item in inspected for path in item[0])
    run_ids = {item[1] for item in inspected}
    if len(run_ids) != 1:
        raise TrainingManifestError(
            "Catalog directories must belong to the same run: " + ", ".join(sorted(run_ids))
        )
    run_id = next(iter(run_ids))
    source_schema = inspected[0][2]
    source_digest = inspected[0][3]
    source_manifest, source_manifest_sha256 = load_catalog_manifest(
        catalog_paths[0], run_id=run_id, query_profile_digest=source_digest, paths=paths
    )
    filter_spec = spec if isinstance(spec, FilterSpec) else load_filter_spec(spec)

    available_columns = frozenset(source_schema.names)
    missing_output = sorted(set(filter_spec.columns) - available_columns)
    if missing_output:
        raise TrainingManifestError(
            "filter spec output columns are absent from Catalog: " + ", ".join(missing_output)
        )
    required_predicate_columns = predicate_columns(filter_spec.predicate)
    missing_predicate = sorted(required_predicate_columns - available_columns)
    if missing_predicate:
        raise TrainingManifestError(
            "filter predicate columns are absent from Catalog: " + ", ".join(missing_predicate)
        )

    output_columns = tuple(dict.fromkeys((*_LOCATOR_COLUMNS, *filter_spec.columns)))
    scan_columns = list(
        dict.fromkeys(
            (
                *output_columns,
                *predicate_columns(filter_spec.predicate),
                *CATALOG_SHARD_SORT_KEY,
            )
        )
    )
    metadata = {
        b"roboflywheel.training_manifest.schema_name": TRAINING_MANIFEST_SCHEMA_NAME.encode(),
        b"roboflywheel.training_manifest.schema_version": (
            TRAINING_MANIFEST_SCHEMA_VERSION.encode()
        ),
        b"roboflywheel.training_manifest.source_catalog_schema_version": (
            CATALOG_SCHEMA_VERSION.encode()
        ),
        b"roboflywheel.training_manifest.source_catalog_query_profile_digest": (
            source_digest.encode("ascii")
        ),
        b"roboflywheel.training_manifest.filter_spec_digest": filter_spec.digest.encode("ascii"),
        b"roboflywheel.training_manifest.source_run_id": run_id.encode("utf-8"),
        b"roboflywheel.training_manifest.source_catalog_manifest_sha256": (
            source_manifest_sha256.encode("ascii")
        ),
        b"roboflywheel.training_manifest.source_catalog_generation_id": (
            str(source_manifest["generation_id"]).encode("utf-8")
        ),
    }
    destination = Path(output_path)
    if any(_same_path(destination, source) for source in paths):
        raise TrainingManifestError("output_path must not replace a source Catalog shard")
    output_schema = (
        source_schema.empty_table().select(list(output_columns)).schema.with_metadata(metadata)
    )
    batches = iter_filtered_catalog_batches(
        dataset_module=dataset_module,
        paths=paths,
        source_schema=source_schema,
        scan_columns=scan_columns,
        output_columns=output_columns,
        predicate=filter_spec.predicate,
    )
    used_ordinals: set[int] = set()

    def tracked_batches() -> Any:
        for batch in batches:
            ordinals = batch.column(batch.schema.get_field_index("dataset_ordinal")).to_pylist()
            if batch.column(batch.schema.get_field_index("data_path")).null_count:
                raise TrainingManifestError(
                    "selected Episode has no data_path; "
                    "cannot deliver a source-resolvable Training Manifest"
                )
            datasets = source_manifest["datasets"]
            assert isinstance(datasets, list)
            if any(
                not isinstance(ordinal, int) or ordinal < 0 or ordinal >= len(datasets)
                for ordinal in ordinals
            ):
                raise TrainingManifestError("Catalog row references an unknown Dataset ordinal")
            used_ordinals.update(ordinals)
            yield batch

    metadata_path = destination.with_suffix(destination.suffix + ".meta.json")
    selected_datasets: dict[str, dict[str, object]] = {}

    def final_footer_metadata() -> Mapping[bytes, bytes]:
        nonlocal selected_datasets
        datasets = source_manifest["datasets"]
        assert isinstance(datasets, list)
        selected_datasets = {
            str(item["dataset_ordinal"]): {
                key: item[key]
                for key in ("dataset_uri", "format_name", "source_dataset_fingerprint")
            }
            for item in datasets
            if isinstance(item, dict) and item["dataset_ordinal"] in used_ordinals
        }
        if len(selected_datasets) != len(used_ordinals):
            raise TrainingManifestError(
                "selected Catalog row references an unknown Dataset ordinal"
            )
        digest = hashlib.sha256(canonical_bytes(selected_datasets)).hexdigest()
        return {b"roboflywheel.training_manifest.dataset_map_sha256": digest.encode("ascii")}

    row_count = _write_manifest_atomic(
        tracked_batches(),
        destination,
        schema=output_schema,
        parquet=parquet,
        final_footer_metadata=final_footer_metadata,
    )

    size_bytes = destination.stat().st_size
    output_sha256 = sha256_file(destination)
    _write_metadata_atomic(
        metadata_path,
        {
            "schema_name": TRAINING_MANIFEST_SCHEMA_NAME,
            "schema_version": TRAINING_MANIFEST_SCHEMA_VERSION,
            "parquet_file_name": destination.name,
            "parquet_sha256": output_sha256,
            "row_count": row_count,
            "source_run_id": run_id,
            "source_catalog_collection_id": source_manifest["collection_id"],
            "source_catalog_generation_id": source_manifest["generation_id"],
            "source_catalog_manifest_sha256": source_manifest_sha256,
            "datasets": selected_datasets,
        },
    )
    return TrainingManifestSummary(
        output_path=destination,
        source_run_id=run_id,
        row_count=row_count,
        size_bytes=size_bytes,
        sha256=output_sha256,
        filter_spec_digest=filter_spec.digest,
        metadata_path=metadata_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Filter one local RoboFlywheel Catalog run into a Training Manifest"
    )
    parser.add_argument(
        "--catalog",
        required=True,
        type=Path,
        help="local directory containing one run's catalog-<run_id>-NNNN.parquet shards",
    )
    parser.add_argument("--spec", required=True, type=Path, help="versioned YAML filter spec")
    parser.add_argument("--output", required=True, type=Path, help="output Parquet manifest path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = build_training_manifest(
            catalog_dir=args.catalog,
            spec=args.spec,
            output_path=args.output,
        )
    except TrainingManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary.to_dict(), ensure_ascii=False, sort_keys=True))
    return 0


def _normalize_catalog_dirs(
    catalog_dir: str | Path | Sequence[str | Path],
) -> tuple[Path, ...]:
    paths: tuple[Path, ...]
    if isinstance(catalog_dir, (str, Path)):
        paths = (Path(catalog_dir),)
    else:
        paths = tuple(Path(item) for item in catalog_dir)
    if not paths:
        raise TrainingManifestError("at least one Catalog directory is required")
    if len(set(paths)) != len(paths):
        raise TrainingManifestError("Catalog directories must not contain duplicates")
    return paths


def _load_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow.dataset as dataset_module
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover - exercised in minimal installations
        raise TrainingManifestError(
            "Training Manifest support requires pyarrow; install roboflywheel-recipe[lerobot]"
        ) from error
    return dataset_module, parquet


def inspect_catalog_run(
    catalog_dir: Path, *, parquet: Any
) -> tuple[tuple[Path, ...], str, Any, str]:
    if not catalog_dir.is_dir():
        raise TrainingManifestError(
            f"catalog must be an existing local run directory: {catalog_dir}"
        )
    paths = tuple(sorted(catalog_dir.glob("catalog-*.parquet")))
    if not paths:
        raise TrainingManifestError(
            f"catalog run directory contains no Parquet shards: {catalog_dir}"
        )

    parsed: list[tuple[Path, str, int]] = []
    for path in paths:
        match = _CATALOG_FILE_RE.fullmatch(path.name)
        if match is None:
            raise TrainingManifestError(f"invalid Catalog shard name: {path.name}")
        parsed.append((path, match.group("run_id"), int(match.group("index"))))

    run_ids = {run_id for _, run_id, _ in parsed}
    if len(run_ids) != 1:
        raise TrainingManifestError(
            "catalog run directory mixes run IDs: " + ", ".join(sorted(run_ids))
        )
    run_id = next(iter(run_ids))
    observed_indices = [index for _, _, index in parsed]
    expected_indices = list(range(len(parsed)))
    if observed_indices != expected_indices:
        raise TrainingManifestError(
            "Catalog shard indices must be contiguous from 0000: "
            f"expected={expected_indices!r} observed={observed_indices!r}"
        )

    reference_schema = None
    source_digest = ""
    for path, _, _ in parsed:
        try:
            schema = parquet.ParquetFile(path).schema_arrow
        except Exception as error:
            raise TrainingManifestError(f"cannot read Catalog shard {path}: {error}") from error
        metadata = schema.metadata or {}
        schema_name = _metadata_text(metadata, b"roboflywheel.catalog.schema_name", path)
        schema_version = _metadata_text(metadata, b"roboflywheel.catalog.schema_version", path)
        query_profile_digest = _metadata_text(
            metadata, b"roboflywheel.catalog.query_profile_digest", path
        )
        if schema_name != CATALOG_SCHEMA_NAME:
            raise TrainingManifestError(
                f"unsupported Catalog schema name in {path.name}: {schema_name!r}"
            )
        if schema_version != CATALOG_SCHEMA_VERSION:
            raise TrainingManifestError(
                f"unsupported Catalog schema version in {path.name}: {schema_version!r}"
            )
        if re.fullmatch(r"[0-9a-f]{64}", query_profile_digest) is None:
            raise TrainingManifestError(
                f"invalid Catalog Query profile digest in {path.name}: {query_profile_digest!r}"
            )
        if reference_schema is None:
            reference_schema = schema
            source_digest = query_profile_digest
        elif not schema.equals(reference_schema, check_metadata=True):
            raise TrainingManifestError(
                f"Catalog shard schema or metadata differs from {paths[0].name}: {path.name}"
            )

    assert reference_schema is not None
    return tuple(path for path, _, _ in parsed), run_id, reference_schema, source_digest


def load_catalog_manifest(
    catalog_dir: Path, *, run_id: str, query_profile_digest: str, paths: Sequence[Path]
) -> tuple[dict[str, object], str]:
    path = catalog_dir / "catalog_manifest.json"
    try:
        payload = path.read_bytes()
        document = json.loads(payload)
    except (OSError, ValueError) as error:
        raise TrainingManifestError(f"cannot read Catalog manifest {path}: {error}") from error
    if not isinstance(document, dict):
        raise TrainingManifestError("Catalog manifest must be an object")
    if (
        document.get("run_id") != run_id
        or document.get("query_profile_digest") != query_profile_digest
        or document.get("table_schema_version") != CATALOG_SCHEMA_VERSION
        or document.get("schema_version") not in {"1", "2"}
        or not isinstance(document.get("collection_id"), str)
        or not isinstance(document.get("generation_id"), str)
    ):
        raise TrainingManifestError("Catalog manifest identity differs from its Parquet shards")
    shards = document.get("shards")
    if not isinstance(shards, list) or len(shards) != len(paths):
        raise TrainingManifestError("Catalog manifest shard list differs from local shards")
    for shard, local_path in zip(shards, paths, strict=True):
        if (
            not isinstance(shard, dict)
            or shard.get("file_name") != local_path.name
            or shard.get("size_bytes") != local_path.stat().st_size
        ):
            raise TrainingManifestError("Catalog manifest shard list differs from local shards")
    datasets = document.get("datasets")
    if not isinstance(datasets, list):
        raise TrainingManifestError("Catalog manifest datasets must be a list")
    for ordinal, dataset in enumerate(datasets):
        if (
            not isinstance(dataset, dict)
            or dataset.get("dataset_ordinal") != ordinal
            or not isinstance(dataset.get("dataset_uri"), str)
            or not dataset["dataset_uri"]
            or not isinstance(dataset.get("format_name"), str)
            or not isinstance(dataset.get("source_dataset_fingerprint"), str)
        ):
            raise TrainingManifestError("Catalog manifest has an invalid Dataset descriptor")
    return document, hashlib.sha256(payload).hexdigest()


def _write_metadata_atomic(path: Path, document: Mapping[str, object]) -> None:
    payload = canonical_bytes(document) + b"\n"
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError as error:
        raise TrainingManifestError(
            f"cannot write Training Manifest metadata {path}: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_training_manifest_metadata(parquet_path: str | Path) -> dict[str, object]:
    """Validate the relocatable Training Manifest bundle before source resolution."""

    source = Path(parquet_path)
    metadata_path = source.with_suffix(source.suffix + ".meta.json")
    try:
        document = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TrainingManifestError(
            f"cannot read Training Manifest metadata {metadata_path}: {error}"
        ) from error
    try:
        parquet_sha256 = sha256_file(source)
    except OSError as error:
        raise TrainingManifestError(f"cannot read Training Manifest {source}: {error}") from error
    if (
        not isinstance(document, dict)
        or document.get("schema_name") != TRAINING_MANIFEST_SCHEMA_NAME
        or document.get("schema_version") != TRAINING_MANIFEST_SCHEMA_VERSION
        or document.get("parquet_file_name") != source.name
        or document.get("parquet_sha256") != parquet_sha256
    ):
        raise TrainingManifestError("Training Manifest metadata does not match its Parquet file")
    _, parquet = _load_pyarrow()
    try:
        source_file = parquet.ParquetFile(source)
        footer = source_file.metadata.metadata or {}
        if (
            footer.get(b"roboflywheel.training_manifest.schema_version")
            != TRAINING_MANIFEST_SCHEMA_VERSION.encode()
            or footer.get(b"roboflywheel.training_manifest.source_run_id")
            != str(document.get("source_run_id")).encode()
            or footer.get(b"roboflywheel.training_manifest.source_catalog_generation_id")
            != str(document.get("source_catalog_generation_id")).encode()
            or footer.get(b"roboflywheel.training_manifest.source_catalog_manifest_sha256")
            != str(document.get("source_catalog_manifest_sha256")).encode()
            or footer.get(b"roboflywheel.training_manifest.dataset_map_sha256")
            != hashlib.sha256(canonical_bytes(document.get("datasets"))).hexdigest().encode()
            or source_file.metadata.num_rows != document.get("row_count")
        ):
            raise TrainingManifestError("Training Manifest footer differs from its metadata")
    except TrainingManifestError:
        raise
    except Exception as error:
        raise TrainingManifestError(f"cannot read Training Manifest footer: {error}") from error
    return document


def resolve_training_source_uri(metadata: Mapping[str, object], row: Mapping[str, object]) -> str:
    """Resolve one selected Episode's original data file from the bundle."""

    ordinal = row.get("dataset_ordinal")
    relative_path = row.get("data_path")
    if not isinstance(ordinal, int) or isinstance(ordinal, bool):
        raise TrainingManifestError("Training Manifest row has invalid dataset_ordinal")
    if not isinstance(relative_path, str) or not relative_path:
        raise TrainingManifestError("Training Manifest row has no data_path")
    if PurePosixPath(relative_path).as_posix() != relative_path:
        raise TrainingManifestError("Training Manifest row has a non-canonical data_path")
    datasets = metadata.get("datasets")
    if not isinstance(datasets, dict):
        raise TrainingManifestError("Training Manifest metadata has no Dataset mapping")
    dataset = datasets.get(str(ordinal))
    if not isinstance(dataset, dict) or not isinstance(dataset.get("dataset_uri"), str):
        raise TrainingManifestError(f"Training Manifest has no Dataset for ordinal {ordinal}")
    try:
        source_uri = join_uri(dataset["dataset_uri"], relative_path)
    except ValueError as error:
        raise TrainingManifestError(f"invalid training data_path: {error}") from error
    episode_key = row.get("episode_key")
    source_order = row.get("source_order")
    episode_uid = row.get("episode_uid")
    if (
        not isinstance(episode_key, str)
        or not isinstance(source_order, int)
        or isinstance(source_order, bool)
        or not isinstance(episode_uid, str)
        or not isinstance(dataset.get("format_name"), str)
    ):
        raise TrainingManifestError("Training Manifest row has incomplete source identity")
    try:
        source_ref = SourceRef(
            format_name=dataset["format_name"],
            dataset_uri=dataset["dataset_uri"],
            episode_key=episode_key,
            source_order=source_order,
            data_path=relative_path,
        )
    except ValueError as error:
        raise TrainingManifestError(
            f"invalid Training Manifest source identity: {error}"
        ) from error
    if EpisodeRef.from_source(source_ref).episode_uid != episode_uid:
        raise TrainingManifestError("Training Manifest Episode UID differs from source locator")
    return source_uri


def parse_predicate(raw: object, *, path: str) -> dict[str, object]:
    mapping = _require_mapping(raw, path)
    keys = set(mapping)
    logical = keys & {"all", "any", "not"}
    if logical:
        if len(keys) != 1:
            raise TrainingManifestError(f"{path} logical predicate must have exactly one key")
        operator = next(iter(logical))
        value = mapping[operator]
        if operator == "not":
            return {operator: parse_predicate(value, path=f"{path}.not")}
        if not isinstance(value, list) or not value:
            raise TrainingManifestError(f"{path}.{operator} must be a non-empty list")
        return {
            operator: [
                parse_predicate(child, path=f"{path}.{operator}[{index}]")
                for index, child in enumerate(value)
            ]
        }

    if "op" not in mapping:
        raise TrainingManifestError(f"{path}.op is required")
    leaf_operator = mapping["op"]
    expected = (
        {"column", "op"}
        if leaf_operator in {"is_null", "not_null"}
        else {
            "column",
            "op",
            "value",
        }
    )
    _require_exact_keys(mapping, expected, path)
    column = mapping["column"]
    if not isinstance(column, str) or not column.strip():
        raise TrainingManifestError(f"{path}.column must be a non-empty string")
    if not isinstance(leaf_operator, str) or leaf_operator not in _LEAF_OPERATORS:
        raise TrainingManifestError(
            f"{path}.op must be one of {sorted(_LEAF_OPERATORS)!r}, got {leaf_operator!r}"
        )
    if leaf_operator in {"is_null", "not_null"}:
        return {"column": column, "op": leaf_operator}
    value = mapping["value"]
    normalized_value: object
    if leaf_operator in {"contains_all", "contains_any", "in", "not_in"}:
        if not isinstance(value, list) or not value:
            raise TrainingManifestError(
                f"{path}.value must be a non-empty list for {leaf_operator}"
            )
        normalized_value = [
            _require_scalar(item, f"{path}.value[{index}]") for index, item in enumerate(value)
        ]
    else:
        normalized_value = _require_scalar(value, f"{path}.value")
    return {"column": column, "op": leaf_operator, "value": normalized_value}


def split_pushdown_predicate(
    predicate: Mapping[str, object],
    dataset_module: Any,
) -> tuple[Any | None, Mapping[str, object] | None]:
    """Split a predicate into a safe Dataset filter and a Python residual.

    Scalar leaves are evaluated by PyArrow so Parquet row-group statistics and
    column pruning remain effective. List-membership leaves are evaluated from
    projected record batches because PyArrow Dataset does not expose the needed
    list-element predicates. Only conjunctions can safely push a scalar subset
    while retaining a residual predicate.
    """

    if "all" in predicate:
        children = predicate["all"]
        assert isinstance(children, list)
        pushdown = None
        residuals: list[Mapping[str, object]] = []
        for child in children:
            expression, residual = split_pushdown_predicate(child, dataset_module)
            if expression is not None:
                pushdown = expression if pushdown is None else pushdown & expression
            if residual is not None:
                residuals.append(residual)
        if not residuals:
            residual = None
        elif len(residuals) == 1:
            residual = residuals[0]
        else:
            residual = {"all": residuals}
        return pushdown, residual

    if "any" in predicate:
        children = predicate["any"]
        assert isinstance(children, list)
        expressions = []
        for child in children:
            expression, residual = split_pushdown_predicate(child, dataset_module)
            if expression is None or residual is not None:
                return None, predicate
            expressions.append(expression)
        combined = expressions[0]
        for expression in expressions[1:]:
            combined = combined | expression
        return combined, None

    if "not" in predicate:
        child = predicate["not"]
        assert isinstance(child, Mapping)
        expression, residual = split_pushdown_predicate(child, dataset_module)
        if expression is None or residual is not None:
            return None, predicate
        return ~expression, None

    operator = predicate["op"]
    if operator in {"contains", "contains_any", "contains_all"}:
        return None, predicate

    column = predicate["column"]
    assert isinstance(column, str)
    field = dataset_module.field(column)
    if operator == "is_null":
        return field.is_null(), None
    if operator == "not_null":
        return field.is_valid(), None

    value = predicate["value"]
    if operator == "eq":
        return field == value, None
    if operator == "ne":
        return field != value, None
    if operator == "lt":
        return field < value, None
    if operator == "le":
        return field <= value, None
    if operator == "gt":
        return field > value, None
    if operator == "ge":
        return field >= value, None
    assert operator in {"in", "not_in"}
    assert isinstance(value, list)
    membership = field.isin(value)
    return (membership if operator == "in" else ~membership), None


def evaluate_predicate(predicate: Mapping[str, object], row: Mapping[str, object]) -> bool:
    if "all" in predicate:
        children = predicate["all"]
        assert isinstance(children, list)
        return all(evaluate_predicate(child, row) for child in children)
    if "any" in predicate:
        children = predicate["any"]
        assert isinstance(children, list)
        return any(evaluate_predicate(child, row) for child in children)
    if "not" in predicate:
        child = predicate["not"]
        assert isinstance(child, Mapping)
        return not evaluate_predicate(child, row)

    column = predicate["column"]
    operator = predicate["op"]
    assert isinstance(column, str)
    actual = row.get(column)
    if operator == "is_null":
        return actual is None
    if operator == "not_null":
        return actual is not None
    value = predicate["value"]
    if operator == "eq":
        return actual == value
    if operator == "ne":
        return actual != value
    if operator == "lt":
        return actual is not None and actual < value  # type: ignore[operator]
    if operator == "le":
        return actual is not None and actual <= value  # type: ignore[operator]
    if operator == "gt":
        return actual is not None and actual > value  # type: ignore[operator]
    if operator == "ge":
        return actual is not None and actual >= value  # type: ignore[operator]
    if operator in {"in", "not_in"}:
        assert isinstance(value, list)
        membership = actual in value
        return membership if operator == "in" else not membership
    if not isinstance(actual, list):
        return False
    if operator == "contains":
        return value in actual
    assert isinstance(value, list)
    if operator == "contains_any":
        return any(item in actual for item in value)
    return all(item in actual for item in value)


def iter_filtered_catalog_batches(
    *,
    dataset_module: Any,
    paths: Sequence[Path],
    source_schema: Any,
    scan_columns: Sequence[str],
    output_columns: Sequence[str],
    predicate: Mapping[str, object],
) -> Any:
    """Yield bounded filtered batches while preserving canonical Catalog order."""

    try:
        import pyarrow as arrow

        pushdown, residual = split_pushdown_predicate(predicate, dataset_module)
        previous: tuple[int, int, str] | None = None
        for path in paths:
            catalog = dataset_module.dataset(
                str(path),
                format="parquet",
                schema=source_schema,
            )
            scanner_options: dict[str, object] = {
                "columns": list(scan_columns),
                "batch_size": TRAINING_MANIFEST_ROW_GROUP_SIZE,
                "use_threads": False,
            }
            if pushdown is not None:
                scanner_options["filter"] = pushdown
            scanner = catalog.scanner(**scanner_options)
            for batch in scanner.to_batches():
                selected = batch
                if residual is not None:
                    mask = [evaluate_predicate(residual, row) for row in batch.to_pylist()]
                    if not any(mask):
                        continue
                    selected = batch.filter(arrow.array(mask, type=arrow.bool_()))
                for row in selected.select(list(CATALOG_SHARD_SORT_KEY)).to_pylist():
                    key = (row["dataset_ordinal"], row["source_order"], row["episode_uid"])
                    if previous is not None and key <= previous:
                        raise TrainingManifestError(
                            "Catalog rows are not strictly ordered by "
                            + ", ".join(CATALOG_SHARD_SORT_KEY)
                        )
                    previous = key
                yield selected.select(list(output_columns))
    except TrainingManifestError:
        raise
    except Exception as error:
        raise TrainingManifestError(f"cannot evaluate Catalog predicate: {error}") from error


def predicate_columns(predicate: Mapping[str, object]) -> frozenset[str]:
    if "column" in predicate:
        column = predicate["column"]
        assert isinstance(column, str)
        return frozenset({column})
    if "not" in predicate:
        child = predicate["not"]
        assert isinstance(child, Mapping)
        return predicate_columns(child)
    operator = "all" if "all" in predicate else "any"
    children = predicate[operator]
    assert isinstance(children, list)
    return frozenset().union(*(predicate_columns(child) for child in children))


def _write_manifest_atomic(
    batches: Any,
    output_path: Path,
    *,
    schema: Any,
    parquet: Any,
    final_footer_metadata: Callable[[], Mapping[bytes, bytes]],
) -> int:
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise TrainingManifestError(
            f"cannot create manifest parent directory {output_path.parent}: {error}"
        ) from error
    temporary_path: Path | None = None
    row_count = 0
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        with parquet.ParquetWriter(
            temporary_path,
            schema,
            compression="zstd",
            use_dictionary=False,
            write_statistics=True,
            data_page_version="1.0",
        ) as writer:
            for batch in batches:
                writer.write_batch(batch, row_group_size=TRAINING_MANIFEST_ROW_GROUP_SIZE)
                row_count += batch.num_rows
            writer.add_key_value_metadata(final_footer_metadata())
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
        temporary_path = None
        directory_fd = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except TrainingManifestError:
        raise
    except Exception as error:
        raise TrainingManifestError(
            f"cannot write Training Manifest {output_path}: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return row_count


def _metadata_text(metadata: Mapping[bytes, bytes], key: bytes, path: Path) -> str:
    value = metadata.get(key)
    if value is None:
        raise TrainingManifestError(f"Catalog shard {path.name} is missing metadata {key.decode()}")
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise TrainingManifestError(
            f"Catalog shard {path.name} has non-UTF-8 metadata {key.decode()}"
        ) from error


def _require_mapping(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TrainingManifestError(f"{path} must be a mapping with string keys")
    return value


def _require_exact_keys(mapping: Mapping[str, object], expected: set[str], path: str) -> None:
    actual = set(mapping)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    details = []
    if missing:
        details.append("missing=" + ",".join(missing))
    if extra:
        details.append("unknown=" + ",".join(extra))
    raise TrainingManifestError(f"{path} fields are invalid: " + "; ".join(details))


def _require_scalar(value: object, path: str) -> str | int | float | bool:
    if not isinstance(value, _SCALAR_TYPES):
        raise TrainingManifestError(f"{path} must be a string, integer, float, or boolean")
    if isinstance(value, float) and not (float("-inf") < value < float("inf")):
        raise TrainingManifestError(f"{path} must be finite")
    return value


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
