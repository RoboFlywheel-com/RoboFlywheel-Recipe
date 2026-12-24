"""Result memory estimates and Dataset completion notifications."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from recipe.common.core.aggregation import AggregateEpisodeRecord
from recipe.govern.governance.descriptor import GovernanceOutputType, GovernanceSchemaDescriptor
from recipe.govern.stages.writers.governance import GovernanceTaskResult

# Shared Driver lanes; multi-pass does not define an independent concurrency policy.
RESULT_TRANSFER_WORKERS = 2
RESULT_COMMIT_WORKERS = 2


@dataclass(frozen=True)
class ResultMeasurement:
    raw_bytes: int
    encoded_hint_bytes: int
    dataset_id: str
    rows: int


class ResultMemoryEstimator:
    """Cache fixed typed-column costs; only measure variable payloads per result.

    Numeric columns have validated, bounded primitive values. Their row cost
    comes from the frozen schema, without visiting every numeric output pair.
    JSON size hints are used only until the owner's existing canonical encoding
    supplies the actual byte count. Reservations are estimates, not RSS limits.
    """

    def __init__(self) -> None:
        self._schemas: dict[str, tuple[int, int, tuple[int, ...], int]] = {}
        self._schema_lock = threading.Lock()
        self._source_field_maps: dict[tuple[tuple[str, str], ...], tuple[int, int]] = {}

    def _schema_cost(
        self, schema: GovernanceSchemaDescriptor
    ) -> tuple[int, int, tuple[int, ...], int]:
        with self._schema_lock:
            cached = self._schemas.get(schema.digest)
        if cached is not None:
            return cached
        fixed = sum(56 + sys.getsizeof(column.physical_name) + 36 for column in schema.outputs)
        encoded = len(json.dumps(schema.to_dict(), ensure_ascii=False).encode("utf-8"))
        encoded += sum(len(column.physical_name.encode("utf-8")) + 32 for column in schema.outputs)
        strings = tuple(
            index
            for index, column in enumerate(schema.outputs)
            if column.physical_type is GovernanceOutputType.STRING
        )
        schema_raw = sys.getsizeof(schema) + sys.getsizeof(schema.outputs)
        schema_raw += sum(
            sys.getsizeof(column) + sum(sys.getsizeof(v) for v in column.to_dict().values())
            for column in schema.outputs
        )
        cached = fixed, encoded, strings, schema_raw
        with self._schema_lock:
            # A Run has a frozen schema set. Bound the cache for direct helper use.
            if len(self._schemas) >= 128:
                self._schemas.clear()
            self._schemas[schema.digest] = cached
        return cached

    def estimate_input_workspace(
        self, schema: GovernanceSchemaDescriptor, rows: int, payload_bytes: int
    ) -> int:
        """Uncalibrated cold estimate; descriptors refine it before consumption.

        Input bytes proxy variable lineage/records until the output exists. Schema
        costs and the same live R/H factors cover fixed columns and conversion.
        This is an admission estimate, never a physical RSS guarantee.
        """
        fixed, encoded, _, schema_raw = self._schema_cost(schema)
        raw = 2 * schema_raw + rows * (fixed + 8192) + 4 * payload_bytes
        hint = rows * (encoded + 1024) + 6 * payload_bytes
        return 4 * raw + 6 * max(64 * 1024, hint)

    def _source_field_cost(self, mapping: Mapping[str, str]) -> tuple[int, int]:
        signature = tuple(mapping.items())
        with self._schema_lock:
            cached = self._source_field_maps.get(signature)
        if cached is not None:
            return cached
        strings = sum(sys.getsizeof(key) + sys.getsizeof(value) for key, value in signature)
        # MappingProxyType owns a backing dict. Count repeated schema strings
        # conservatively per mapping, without revisiting them recursively.
        cached = (
            sys.getsizeof(mapping) + sys.getsizeof(dict.fromkeys(mapping)) + strings,
            sys.getsizeof(mapping) + strings,
        )
        if len(signature) > 256 or strings > 64 * 1024:
            return cached
        with self._schema_lock:
            if len(self._source_field_maps) >= 128:
                self._source_field_maps.clear()
            self._source_field_maps[signature] = cached
        return cached

    def measure(self, item: object) -> ResultMeasurement:
        seen: set[int] = set()
        expanded: dict[int, int] = {}
        field_names: dict[type, tuple[str, ...]] = {}

        def variable(value: object) -> tuple[int, int]:
            key = id(value)
            if key in seen:
                return 0, expanded.get(key, 0)
            seen.add(key)
            expanded[key] = 0
            raw = size = sys.getsizeof(value)
            kind = type(value)
            if kind in (str, int, float, bool, bytes, type(None)):
                expanded[key] = size
                return raw, size
            children: Any = ()
            if isinstance(value, AggregateEpisodeRecord):
                mapping_raw, mapping_size = self._source_field_cost(value.source_to_episode_fields)
                raw += mapping_raw
                size += mapping_size
                children = (
                    value.episode_uid,
                    value.source_ref,
                    value.activity,
                    value.terminal_outcome,
                    value.frame_count,
                    value.fps,
                    value.task_description,
                    value.operator_results,
                )
            elif isinstance(value, Mapping):
                children = (v for pair in value.items() for v in pair)
            elif isinstance(value, (tuple, list, set, frozenset)):
                children = value
            elif is_dataclass(value) and not isinstance(value, type):
                names = field_names.get(kind)
                if names is None:
                    names = tuple(field.name for field in fields(value))
                    field_names[kind] = names
                children = (getattr(value, name) for name in names)
            for child in children:
                child_raw, child_size = variable(child)
                raw += child_raw
                size += child_size
            expanded[key] = size
            return raw, size

        result = item if isinstance(item, GovernanceTaskResult) else getattr(item, "result", None)
        if not isinstance(result, GovernanceTaskResult):
            raw, size = variable(item)
            return ResultMeasurement(max(4096, raw), max(1024, size * 2), "", 0)
        raw = sys.getsizeof(result) + sys.getsizeof(result.rows)
        hint = 512
        value: object
        for value in (result.task_id, result.dataset_uri):
            amount, size = variable(value)
            raw += amount
            hint += size * 6
        for row in result.rows:
            fixed, encoded, string_positions, schema_raw = self._schema_cost(row.schema_descriptor)
            raw += (
                sys.getsizeof(row)
                + sys.getsizeof(row.source_ref)
                + sys.getsizeof(row.episode_uid)
                + sys.getsizeof(row.source_ref.episode_key)
                + sys.getsizeof(row.source_ref.data_path)
                + sys.getsizeof(row.output_values)
                + fixed
                + 128
            )
            hint += (
                encoded
                + 1024
                + 6
                * (
                    len(row.episode_uid)
                    + len(row.source_ref.episode_key)
                    + len(row.source_ref.data_path or "")
                )
            )
            for source_value in (
                row.source_ref.format_name,
                row.source_ref.dataset_uri,
                row.source_ref.data_version,
                row.source_ref.data_sha256,
                row.source_ref.media_refs,
            ):
                amount, _ = variable(source_value)
                raw += amount
            # The URI occurs in both row lineage and the serialized identity.
            hint += 12 * len(row.source_ref.dataset_uri) + 6 * len(row.source_ref.format_name)
            # Identity and schema objects may be shared across all rows.
            amount, _ = variable(row.identity)
            raw += amount
            if id(row.schema_descriptor) not in seen:
                seen.add(id(row.schema_descriptor))
                raw += schema_raw
            for index in string_positions:
                value = row.output_values[index][1]
                amount, size = variable(value)
                raw += amount
                hint += size * 6
            for value in (
                row.task_names,
                row.records,
                row.artifact_refs,
                row.error,
                row.lineage,
                row.derived_artifacts,
            ):
                amount, size = variable(value)
                raw += amount
                hint += size * 6
        for value in (
            result.derivations,
            result.dataset_outputs,
            result.aggregate_episodes,
            result.publication_results,
            result.frame_detections,
            result.completion_credentials,
        ):
            amount, size = variable(value)
            raw += amount
            hint += size * 6
        # Restore envelopes contain a frozen-plan Task as well as the result.
        if item is not result:
            amount, _ = variable(getattr(item, "task", None))
            raw += amount + sys.getsizeof(item)
        return ResultMeasurement(
            max(4096, raw),
            max(1024, hint),
            result.rows[0].identity.dataset_id if result.rows else "",
            len(result.rows),
        )


def estimate_result_memory(item: object) -> int:
    """Estimate retained raw objects; writing workspaces are reserved separately."""
    return ResultMemoryEstimator().measure(item).raw_bytes


@dataclass(frozen=True)
class DatasetCompletion:
    dataset_id: str
    future: Future[None]
