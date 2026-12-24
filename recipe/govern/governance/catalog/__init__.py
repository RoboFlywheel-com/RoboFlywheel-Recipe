"""Thin Collection Catalog contracts."""

from recipe.govern.governance.catalog.errors import (
    CatalogProjectionError,
    CatalogPublicationError,
    CatalogSchemaError,
)
from recipe.govern.governance.catalog.models import (
    CatalogCollection,
    CatalogDataset,
    collection_id_for_root,
)
from recipe.govern.governance.catalog.projection import (
    CATALOG_PARQUET_ROW_GROUP_SIZE,
    DEFAULT_CATALOG_SHARD_ROWS,
    CatalogProjectionResult,
    CatalogProjector,
    CatalogShard,
)
from recipe.govern.governance.catalog.publication import (
    CatalogPublicationResult,
    CatalogPublishedShard,
    CatalogPublisher,
)
from recipe.govern.governance.catalog.schema import (
    CATALOG_FIXED_COLUMNS,
    CATALOG_SCHEMA_NAME,
    CATALOG_SCHEMA_VERSION,
    CATALOG_SHARD_SORT_KEY,
    catalog_arrow_schema,
)

__all__ = [
    "CATALOG_FIXED_COLUMNS",
    "CATALOG_PARQUET_ROW_GROUP_SIZE",
    "CATALOG_SCHEMA_NAME",
    "CATALOG_SCHEMA_VERSION",
    "CATALOG_SHARD_SORT_KEY",
    "DEFAULT_CATALOG_SHARD_ROWS",
    "CatalogCollection",
    "CatalogDataset",
    "CatalogProjectionError",
    "CatalogProjectionResult",
    "CatalogProjector",
    "CatalogPublicationError",
    "CatalogPublicationResult",
    "CatalogPublishedShard",
    "CatalogPublisher",
    "CatalogSchemaError",
    "CatalogShard",
    "catalog_arrow_schema",
    "collection_id_for_root",
]
