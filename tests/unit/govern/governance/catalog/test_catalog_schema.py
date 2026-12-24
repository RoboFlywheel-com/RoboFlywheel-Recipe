from __future__ import annotations

import json

import pytest

from recipe.govern.governance import (
    CATALOG_FIXED_COLUMNS,
    CATALOG_SCHEMA_NAME,
    CATALOG_SCHEMA_VERSION,
    CATALOG_SHARD_SORT_KEY,
    CatalogQueryProfile,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceSchemaDescriptor,
    catalog_arrow_schema,
)

arrow = pytest.importorskip("pyarrow")


def _governance_schema() -> GovernanceSchemaDescriptor:
    return GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                stage_index=0,
                stage_name="quality",
                source=GovernanceOutputSource.SCORE,
                key="quality",
                physical_name="quality_score",
                physical_type=GovernanceOutputType.FLOAT64,
            ),
            GovernanceOutputDescriptor(
                stage_index=1,
                stage_name="review",
                source=GovernanceOutputSource.TAG,
                key="reviewed",
                physical_name="reviewed",
                physical_type=GovernanceOutputType.BOOL,
            ),
            GovernanceOutputDescriptor(
                stage_index=2,
                stage_name="audit",
                source=GovernanceOutputSource.TAG,
                key="audited",
                physical_name="audited",
                physical_type=GovernanceOutputType.BOOL,
            ),
        )
    )


def test_catalog_schema_is_thin_and_profile_driven() -> None:
    profile = CatalogQueryProfile(_governance_schema(), ("reviewed", "quality_score"))

    schema = catalog_arrow_schema(profile)

    assert schema.names == [*CATALOG_FIXED_COLUMNS, "quality_score", "reviewed"]
    assert CATALOG_SCHEMA_NAME == "roboflywheel.catalog"
    assert CATALOG_SCHEMA_VERSION == "1"
    assert CATALOG_SHARD_SORT_KEY == ("dataset_ordinal", "source_order", "episode_uid")
    assert schema.field("dataset_ordinal").type == arrow.int32()
    assert schema.field("source_order").type == arrow.int64()
    assert schema.field("quality_score").type == arrow.float64()
    assert schema.field("reviewed").type == arrow.bool_()
    assert "audited" not in schema.names
    assert "dataset_uri" not in schema.names
    assert "scores" not in schema.names
    assert "tags" not in schema.names

    metadata = schema.metadata or {}
    assert metadata[b"roboflywheel.catalog.schema_name"] == b"roboflywheel.catalog"
    assert metadata[b"roboflywheel.catalog.schema_version"] == b"1"
    assert metadata[b"roboflywheel.catalog.query_profile_digest"] == profile.digest.encode()
    assert json.loads(metadata[b"roboflywheel.catalog.query_profile"]) == profile.to_dict()


def test_catalog_visibility_changes_profile_not_governance_schema_digest() -> None:
    governance_schema = _governance_schema()

    score_only = CatalogQueryProfile(governance_schema, ("quality_score",))
    score_and_tag = CatalogQueryProfile(governance_schema, ("quality_score", "reviewed"))

    assert score_only.governance_schema.digest == score_and_tag.governance_schema.digest
    assert score_only.digest != score_and_tag.digest
    assert (
        CatalogQueryProfile.from_dict(score_and_tag.to_dict(), governance_schema=governance_schema)
        == score_and_tag
    )


def test_query_profile_rejects_unknown_governance_column() -> None:
    with pytest.raises(Exception, match="unknown Governance columns: missing"):
        CatalogQueryProfile(_governance_schema(), ("missing",))
