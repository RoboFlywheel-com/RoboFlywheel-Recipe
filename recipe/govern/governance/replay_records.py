"""Transient canonical records prepared after immutable Task validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, SourceRef
from recipe.govern.governance.descriptor import CATALOG_CORE_COLUMNS, GovernanceSchemaDescriptor
from recipe.govern.governance.schema import GovernanceEpisodeState, GovernanceFileIdentity

if TYPE_CHECKING:
    from recipe.govern.stages.writers.governance import GovernanceTaskResult


def _json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


class PreparedGovernanceRow(NamedTuple):
    source_ref: SourceRef
    identity: GovernanceFileIdentity
    schema_descriptor: GovernanceSchemaDescriptor
    episode_uid: str
    episode_state: GovernanceEpisodeState
    source_ref_json: str
    payload_json: str
    payload_digest: bytes
    payload_size_bytes: int
    catalog_json: str | None


class PreparedAnnotationResult(NamedTuple):
    dataset_id: str
    parent_episode_uid: str
    producer_name: str
    is_empty: int
    child_count: int


class PreparedAnnotationRow(NamedTuple):
    dataset_id: str
    parent_episode_index: int
    parent_episode_uid: str
    producer_name: str
    producer_version: str
    producer_parameters_sha256: str
    derivation_sort_order: int
    child_sort_key: str
    row_json: str
    file_json: str
    payload_size_bytes: int


@dataclass(frozen=True, slots=True)
class ReplayEncodingSpec:
    manifest: DatasetManifest
    catalog_ordinal: int
    catalog_columns: tuple[str, ...] | None

    def __post_init__(self) -> None:
        if type(self.catalog_ordinal) is not int or self.catalog_ordinal < 0:
            raise ValueError("replay Catalog ordinal must be a non-negative integer")
        if self.catalog_columns is not None and (
            any(not isinstance(name, str) or not name for name in self.catalog_columns)
            or len(set(self.catalog_columns)) != len(self.catalog_columns)
        ):
            raise ValueError("replay Catalog columns must be unique nonempty names")

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest": self.manifest.to_dict(),
            "catalog_ordinal": self.catalog_ordinal,
            "catalog_columns": None if self.catalog_columns is None else list(self.catalog_columns),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReplayEncodingSpec:
        if set(raw) != {"manifest", "catalog_ordinal", "catalog_columns"}:
            raise DataInvariantError("replay encoding specification fields differ")
        if not isinstance(raw["manifest"], dict) or (
            raw["catalog_columns"] is not None and not isinstance(raw["catalog_columns"], list)
        ):
            raise DataInvariantError("replay encoding specification types differ")
        manifest_raw = dict(raw["manifest"])
        dataset_id = manifest_raw.pop("dataset_id", None)
        if set(manifest_raw) != {
            "format_name",
            "dataset_uri",
            "episode_index_uri",
            "schema_version",
            "expected_episode_count",
        }:
            raise DataInvariantError("replay encoding Dataset fields differ")
        manifest = DatasetManifest(**manifest_raw)
        if manifest.dataset_id != dataset_id:
            raise DataInvariantError("replay encoding Dataset identity differs")
        return cls(
            manifest,
            raw["catalog_ordinal"],
            None if raw["catalog_columns"] is None else tuple(raw["catalog_columns"]),
        )


@dataclass(frozen=True, slots=True)
class PreparedTaskReplay:
    dataset_uri: str
    task_id: str
    identity: GovernanceFileIdentity
    schema_descriptor: GovernanceSchemaDescriptor
    rows: tuple[PreparedGovernanceRow, ...]
    annotation_results: tuple[PreparedAnnotationResult, ...]
    annotation_rows: tuple[PreparedAnnotationRow, ...]


def prepare_task_replay(
    result: GovernanceTaskResult, spec: ReplayEncodingSpec
) -> PreparedTaskReplay:
    """Encode only; callers retain Task accounting, SQL and publication ownership."""
    from recipe.govern.governance.annotation.materialization import rows_from_derivations

    if result.dataset_uri != spec.manifest.dataset_uri:
        raise DataInvariantError("replay encoding Dataset differs from validated Task")
    identity = result.rows[0].identity
    descriptor = result.rows[0].schema_descriptor
    if spec.catalog_columns is not None and not set(spec.catalog_columns).issubset(
        descriptor.by_physical_name
    ):
        raise DataInvariantError("replay Catalog columns differ from validated schema")
    rows = []
    for row in result.rows:
        if row.identity != identity or row.schema_descriptor != descriptor:
            raise DataInvariantError("replay Task has inconsistent file context")
        raw = row.to_file_dict()
        payload = _json(raw)
        encoded = payload.encode("utf-8")
        catalog = None
        if spec.catalog_columns is not None:
            projected = {
                name: spec.catalog_ordinal if name == "dataset_ordinal" else raw[name]
                for name in CATALOG_CORE_COLUMNS
            }
            projected.update((name, raw[name]) for name in spec.catalog_columns)
            catalog = _json(projected)
        rows.append(
            PreparedGovernanceRow(
                row.source_ref,
                identity,
                descriptor,
                row.episode_uid,
                row.episode_state,
                _json(row.source_ref.to_dict()),
                payload,
                hashlib.sha256(encoded).digest(),
                len(encoded),
                catalog,
            )
        )
    annotations = rows_from_derivations(spec.manifest, result.derivations)
    annotation_rows = []
    for annotation in annotations:
        payload = _json(annotation.to_file_dict())
        annotation_rows.append(
            PreparedAnnotationRow(
                annotation.dataset_id,
                annotation.parent_episode_index,
                annotation.parent_episode_uid,
                annotation.producer.name,
                annotation.producer.version,
                annotation.producer.parameters_sha256,
                -1 if annotation.derivation_order is None else annotation.derivation_order,
                "" if annotation.child_key is None else annotation.child_key,
                payload,
                payload,
                len(payload.encode("utf-8")),
            )
        )
    return PreparedTaskReplay(
        result.dataset_uri,
        result.task_id,
        identity,
        descriptor,
        tuple(rows),
        tuple(
            PreparedAnnotationResult(
                spec.manifest.dataset_id,
                item.parent_episode_uid,
                item.producer.name,
                int(not item.result.children),
                len(item.result.children),
            )
            for item in result.derivations
        ),
        tuple(annotation_rows),
    )
