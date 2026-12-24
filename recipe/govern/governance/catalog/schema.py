"""Thin Collection Catalog schema derived from a Governance query profile."""

from __future__ import annotations

from typing import Any

from recipe.common.core.contracts import canonical_bytes
from recipe.govern.governance.descriptor import (
    CATALOG_CORE_COLUMNS,
    CatalogQueryProfile,
    GovernanceSchemaDescriptor,
    governance_output_arrow_type,
)

CATALOG_SCHEMA_NAME = "roboflywheel.catalog"
CATALOG_SCHEMA_VERSION = "1"
CATALOG_SHARD_SORT_KEY = ("dataset_ordinal", "source_order", "episode_uid")
CATALOG_FIXED_COLUMNS = CATALOG_CORE_COLUMNS
CATALOG_SCHEMA_METADATA_KEYS = {
    "schema_name": b"roboflywheel.catalog.schema_name",
    "schema_version": b"roboflywheel.catalog.schema_version",
    "query_profile_digest": b"roboflywheel.catalog.query_profile_digest",
    "query_profile": b"roboflywheel.catalog.query_profile",
}


def catalog_arrow_schema(profile: CatalogQueryProfile | None = None) -> Any:
    """Return the thin Catalog physical schema for one immutable Query profile."""

    resolved = profile or CatalogQueryProfile(GovernanceSchemaDescriptor())
    try:
        import pyarrow as arrow
    except ImportError as error:  # pragma: no cover - minimal installation
        raise RuntimeError("Catalog Parquet support requires the 'lerobot' extra") from error
    fields = [
        arrow.field("episode_uid", arrow.string(), nullable=False),
        arrow.field("dataset_ordinal", arrow.int32(), nullable=False),
        arrow.field("episode_key", arrow.string(), nullable=False),
        arrow.field("source_order", arrow.int64(), nullable=False),
        arrow.field("data_path", arrow.string(), nullable=True),
        arrow.field("frame_count", arrow.int64(), nullable=True),
        arrow.field(
            "task_names",
            arrow.list_(arrow.field("item", arrow.string(), nullable=False)),
            nullable=False,
        ),
        arrow.field("task_count", arrow.int64(), nullable=False),
        arrow.field("episode_state", arrow.string(), nullable=False),
    ]
    fields.extend(
        arrow.field(item.physical_name, governance_output_arrow_type(arrow, item), nullable=True)
        for item in resolved.outputs
    )
    metadata = {
        CATALOG_SCHEMA_METADATA_KEYS["schema_name"]: CATALOG_SCHEMA_NAME.encode("ascii"),
        CATALOG_SCHEMA_METADATA_KEYS["schema_version"]: CATALOG_SCHEMA_VERSION.encode("ascii"),
        CATALOG_SCHEMA_METADATA_KEYS["query_profile_digest"]: resolved.digest.encode("ascii"),
        CATALOG_SCHEMA_METADATA_KEYS["query_profile"]: canonical_bytes(resolved.to_dict()),
    }
    return arrow.schema(fields, metadata=metadata)
