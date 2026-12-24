"""Example Operator that materializes lazy Parquet fields and records a compact summary."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, cast

from recipe.common.core import DataInvariantError, Episode, EpisodeDataError, EpisodeFields
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, component


@component(name="example_parquet", kind=ComponentKind.OPERATOR)
class ExampleParquetOperator(Operator):
    """Exercise ``Episode.fields`` lazy loading without retaining its full payload.

    The first mapping access triggers the Reader-provided fields loader. The stage records
    row counts, first/last previews, and a digest of every projected column so the example
    verifies actual Parquet content while keeping Governance messages compact. It does not
    call ``promote()``; the default cross-stage contract may therefore discard the payload.
    """

    METADATA_KEY = "example_parquet"

    def __init__(self) -> None:
        super().__init__(
            name="example_parquet",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=True,
                allows_retry=True,
            ),
            fusion_barrier=True,
        )

    def process_episode(self, episode: Episode) -> None:
        """Materialize projected fields once and retain only deterministic evidence."""

        episode_fields = cast(EpisodeFields, episode.fields)
        materialized_before = episode_fields.is_materialized
        try:
            fields = dict(episode_fields)
        except DataInvariantError as error:
            raise EpisodeDataError(str(error)) from error
        if not fields:
            raise EpisodeDataError("episode does not contain any projected Parquet fields")

        expected_rows = episode.ref.frame_count
        row_count: int | None = None
        columns: dict[str, object] = {}
        for name in sorted(fields):
            values = fields[name]
            if not isinstance(values, list):
                raise EpisodeDataError(
                    f"Parquet field {name!r} must materialize as a list, "
                    f"got {type(values).__name__}"
                )
            if row_count is None:
                row_count = len(values)
            elif len(values) != row_count:
                raise EpisodeDataError(
                    f"Parquet field {name!r} contains {len(values)} rows, expected {row_count}"
                )
            columns[name] = {
                "first": _preview(values[0]) if values else None,
                "last": _preview(values[-1]) if values else None,
                "row_count": len(values),
                "sha256": hashlib.sha256(_canonical_json(values).encode("utf-8")).hexdigest(),
            }

        assert row_count is not None
        if expected_rows is not None and row_count != expected_rows:
            raise EpisodeDataError(
                f"Parquet fields contain {row_count} rows, EpisodeRef declares {expected_rows}"
            )

        summary: dict[str, object] = {
            "column_count": len(columns),
            "columns": columns,
            "data_path": episode.source_ref.data_path,
            "materialized_after": episode_fields.is_materialized,
            "materialized_before": materialized_before,
            "row_count": row_count,
        }
        episode.metadata[self.METADATA_KEY] = summary
        episode.record_passed(self.name, _canonical_json(summary))


def _canonical_json(value: object) -> str:
    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _json_value(value: object) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"__float__": str(value)}
    if isinstance(value, bytes):
        return {"__bytes_hex__": value.hex()}
    if isinstance(value, Decimal):
        return {"__decimal__": str(value)}
    if isinstance(value, (datetime, date, time)):
        return {f"__{type(value).__name__}__": value.isoformat()}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence):
        return [_json_value(item) for item in value]
    raise EpisodeDataError(
        f"Parquet field value of type {type(value).__name__} cannot be summarized deterministically"
    )


def _preview(value: Any, *, max_items: int = 8) -> object:
    normalized = _json_value(value)
    if isinstance(normalized, list) and len(normalized) > max_items:
        return {
            "items": normalized[:max_items],
            "total_items": len(normalized),
            "truncated": True,
        }
    if isinstance(normalized, dict) and len(normalized) > max_items:
        keys = sorted(normalized)[:max_items]
        return {
            "items": {key: normalized[key] for key in keys},
            "total_items": len(normalized),
            "truncated": True,
        }
    return normalized


__all__ = ["ExampleParquetOperator"]
