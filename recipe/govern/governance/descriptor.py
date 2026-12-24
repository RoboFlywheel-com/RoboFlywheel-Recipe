"""Unified Governance Episode Table schema and Catalog query-profile contracts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from recipe.common.core.contracts import digest as canonical_digest
from recipe.govern.governance.errors import GovernanceSchemaError

_COLUMN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GOVERNANCE_DESCRIPTOR_NAME = "roboflywheel.governance.episode_table"
GOVERNANCE_DESCRIPTOR_VERSION = "1"
CATALOG_QUERY_PROFILE_NAME = "roboflywheel.catalog.query_profile"
CATALOG_QUERY_PROFILE_VERSION = "1"
CATALOG_CORE_COLUMNS = (
    "episode_uid",
    "dataset_ordinal",
    "episode_key",
    "source_order",
    "data_path",
    "frame_count",
    "task_names",
    "task_count",
    "episode_state",
)
CATALOG_GENERATION_METADATA_FIELDS = (
    "collection_id",
    "collection_root_uri",
    "run_id",
    "datasets",
)
CATALOG_MULTI_ROOT_GENERATION_METADATA_FIELDS = (
    "collection_id",
    "input_roots",
    "run_id",
    "datasets",
)


class GovernanceOutputSource(str, Enum):
    SCORE = "score"
    TAG = "tag"
    ATTRIBUTE = "attribute"


class GovernanceOutputType(str, Enum):
    STRING = "string"
    INT64 = "int64"
    FLOAT64 = "float64"
    BOOL = "bool"


@dataclass(frozen=True, slots=True)
class GovernanceOutputDescriptor:
    """One stage-qualified, typed Governance business-output column."""

    stage_index: int
    stage_name: str
    source: GovernanceOutputSource
    key: str
    physical_name: str
    physical_type: GovernanceOutputType
    nullable: bool = True
    required: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.stage_index, int)
            or isinstance(self.stage_index, bool)
            or self.stage_index < 0
        ):
            raise GovernanceSchemaError("output stage_index must be a non-negative integer")
        _require_non_empty(self.stage_name, "output stage_name")
        _require_non_empty(self.key, "output key")
        _require_column_name(self.physical_name)
        if not isinstance(self.source, GovernanceOutputSource):
            raise GovernanceSchemaError("output source must be score, tag, or attribute")
        if not isinstance(self.physical_type, GovernanceOutputType):
            raise GovernanceSchemaError(
                "output physical_type must be string, int64, float64, or bool"
            )
        expected = {
            GovernanceOutputSource.SCORE: (GovernanceOutputType.FLOAT64,),
            GovernanceOutputSource.TAG: (GovernanceOutputType.BOOL,),
            GovernanceOutputSource.ATTRIBUTE: tuple(GovernanceOutputType),
        }[self.source]
        if self.physical_type not in expected:
            raise GovernanceSchemaError(
                f"{self.source.value} output {self.physical_name!r} cannot use "
                f"{self.physical_type.value}"
            )
        if not isinstance(self.nullable, bool) or not isinstance(self.required, bool):
            raise GovernanceSchemaError("output nullable and required must be booleans")
        if not self.nullable:
            raise GovernanceSchemaError("Governance Stage output columns must be nullable")

    @property
    def producer_identity(self) -> tuple[int, str, str, str]:
        return self.stage_index, self.stage_name, self.source.value, self.key

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "nullable": self.nullable,
            "physical_name": self.physical_name,
            "physical_type": self.physical_type.value,
            "required": self.required,
            "source": self.source.value,
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceOutputDescriptor:
        expected = {
            "key",
            "nullable",
            "physical_name",
            "physical_type",
            "required",
            "source",
            "stage_index",
            "stage_name",
        }
        _require_exact_fields(raw, expected, "Governance output descriptor")
        try:
            source = GovernanceOutputSource(_string_field(raw, "source"))
            physical_type = GovernanceOutputType(_string_field(raw, "physical_type"))
        except ValueError as error:
            raise GovernanceSchemaError(
                "invalid Governance output source or physical_type"
            ) from error
        return cls(
            stage_index=_non_negative_int(raw, "stage_index"),
            stage_name=_string_field(raw, "stage_name"),
            source=source,
            key=_string_field(raw, "key"),
            physical_name=_string_field(raw, "physical_name"),
            physical_type=physical_type,
            nullable=_bool_field(raw, "nullable"),
            required=_bool_field(raw, "required"),
        )


@dataclass(frozen=True, slots=True)
class GovernanceSchemaDescriptor:
    """Closed-world dynamic columns for one Governance Episode Table schema."""

    outputs: tuple[GovernanceOutputDescriptor, ...] = ()
    _cached_digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if any(not isinstance(item, GovernanceOutputDescriptor) for item in self.outputs):
            raise GovernanceSchemaError(
                "Governance schema outputs must contain GovernanceOutputDescriptor values"
            )
        physical_names = [item.physical_name for item in self.outputs]
        if len(physical_names) != len(set(physical_names)):
            raise GovernanceSchemaError("Governance output physical names must be globally unique")
        producers = [item.producer_identity for item in self.outputs]
        if len(producers) != len(set(producers)):
            raise GovernanceSchemaError("Governance output producer identities must be unique")
        object.__setattr__(
            self,
            "outputs",
            tuple(sorted(self.outputs, key=lambda item: (item.stage_index, item.physical_name))),
        )
        object.__setattr__(
            self,
            "_cached_digest",
            canonical_digest(
                {
                    "name": GOVERNANCE_DESCRIPTOR_NAME,
                    "outputs": [item.to_dict() for item in self.outputs],
                    "version": GOVERNANCE_DESCRIPTOR_VERSION,
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self._cached_digest

    @property
    def by_physical_name(self) -> dict[str, GovernanceOutputDescriptor]:
        return {item.physical_name: item for item in self.outputs}

    def to_dict(self) -> dict[str, object]:
        return {
            "digest": self.digest,
            "name": GOVERNANCE_DESCRIPTOR_NAME,
            "outputs": [item.to_dict() for item in self.outputs],
            "version": GOVERNANCE_DESCRIPTOR_VERSION,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceSchemaDescriptor:
        _require_exact_fields(raw, {"digest", "name", "outputs", "version"}, "Governance schema")
        if raw.get("name") != GOVERNANCE_DESCRIPTOR_NAME:
            raise GovernanceSchemaError("unsupported Governance descriptor name")
        if raw.get("version") != GOVERNANCE_DESCRIPTOR_VERSION:
            raise GovernanceSchemaError("unsupported Governance descriptor version")
        outputs_raw = raw.get("outputs")
        if not isinstance(outputs_raw, list) or any(
            not isinstance(item, Mapping) for item in outputs_raw
        ):
            raise GovernanceSchemaError("Governance schema outputs must be a list of mappings")
        descriptor = cls(tuple(GovernanceOutputDescriptor.from_dict(item) for item in outputs_raw))
        if raw.get("digest") != descriptor.digest:
            raise GovernanceSchemaError("Governance schema digest does not match descriptor")
        return descriptor


@dataclass(frozen=True, slots=True)
class CatalogQueryProfile:
    """Column-selection identity for a Collection Catalog generation."""

    governance_schema: GovernanceSchemaDescriptor
    visible_outputs: tuple[str, ...] = ()
    generation_metadata_fields: tuple[str, ...] = CATALOG_GENERATION_METADATA_FIELDS

    def __post_init__(self) -> None:
        if not isinstance(self.governance_schema, GovernanceSchemaDescriptor):
            raise GovernanceSchemaError("Catalog query profile requires a Governance schema")
        if self.generation_metadata_fields not in {
            CATALOG_GENERATION_METADATA_FIELDS,
            CATALOG_MULTI_ROOT_GENERATION_METADATA_FIELDS,
        }:
            raise GovernanceSchemaError("unsupported Catalog generation metadata fields")
        if any(not isinstance(value, str) or not value.strip() for value in self.visible_outputs):
            raise GovernanceSchemaError("Catalog visible outputs must be non-empty strings")
        values = tuple(sorted(set(self.visible_outputs)))
        missing = sorted(set(values) - set(self.governance_schema.by_physical_name))
        if missing:
            raise GovernanceSchemaError(
                "Catalog query profile references unknown Governance columns: " + ", ".join(missing)
            )
        object.__setattr__(self, "visible_outputs", values)

    @property
    def outputs(self) -> tuple[GovernanceOutputDescriptor, ...]:
        selected = set(self.visible_outputs)
        return tuple(
            item for item in self.governance_schema.outputs if item.physical_name in selected
        )

    @property
    def version(self) -> str:
        return (
            CATALOG_QUERY_PROFILE_VERSION
            if self.generation_metadata_fields == CATALOG_GENERATION_METADATA_FIELDS
            else "2"
        )

    def for_multi_root(self) -> CatalogQueryProfile:
        return CatalogQueryProfile(
            self.governance_schema,
            self.visible_outputs,
            CATALOG_MULTI_ROOT_GENERATION_METADATA_FIELDS,
        )

    @property
    def digest(self) -> str:
        return canonical_digest(
            {
                "core_columns": list(CATALOG_CORE_COLUMNS),
                "generation_metadata_fields": list(self.generation_metadata_fields),
                "name": CATALOG_QUERY_PROFILE_NAME,
                "outputs": [item.to_dict() for item in self.outputs],
                "version": self.version,
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "core_columns": list(CATALOG_CORE_COLUMNS),
            "digest": self.digest,
            "generation_metadata_fields": list(self.generation_metadata_fields),
            "governance_schema_digest": self.governance_schema.digest,
            "name": CATALOG_QUERY_PROFILE_NAME,
            "outputs": [item.to_dict() for item in self.outputs],
            "version": self.version,
        }

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, object],
        *,
        governance_schema: GovernanceSchemaDescriptor,
    ) -> CatalogQueryProfile:
        expected = {
            "core_columns",
            "digest",
            "generation_metadata_fields",
            "governance_schema_digest",
            "name",
            "outputs",
            "version",
        }
        _require_exact_fields(raw, expected, "Catalog query profile")
        if raw.get("name") != CATALOG_QUERY_PROFILE_NAME:
            raise GovernanceSchemaError("unsupported Catalog query profile name")
        if raw.get("version") not in {CATALOG_QUERY_PROFILE_VERSION, "2"}:
            raise GovernanceSchemaError("unsupported Catalog query profile version")
        if raw.get("core_columns") != list(CATALOG_CORE_COLUMNS):
            raise GovernanceSchemaError("Catalog query profile core columns differ")
        metadata_fields = (
            CATALOG_GENERATION_METADATA_FIELDS
            if raw.get("version") == CATALOG_QUERY_PROFILE_VERSION
            else CATALOG_MULTI_ROOT_GENERATION_METADATA_FIELDS
        )
        if raw.get("generation_metadata_fields") != list(metadata_fields):
            raise GovernanceSchemaError("Catalog query profile generation metadata differs")
        if raw.get("governance_schema_digest") != governance_schema.digest:
            raise GovernanceSchemaError("Catalog query profile Governance schema differs")
        outputs_raw = raw.get("outputs")
        if not isinstance(outputs_raw, list) or any(
            not isinstance(item, Mapping) for item in outputs_raw
        ):
            raise GovernanceSchemaError("Catalog query profile outputs must be mappings")
        outputs = tuple(GovernanceOutputDescriptor.from_dict(item) for item in outputs_raw)
        visible = tuple(item.physical_name for item in outputs)
        profile = cls(governance_schema, visible, metadata_fields)
        if outputs != profile.outputs:
            raise GovernanceSchemaError("Catalog query profile outputs differ from schema")
        if raw.get("digest") != profile.digest:
            raise GovernanceSchemaError("Catalog query profile digest does not match profile")
        return profile


def governance_output_arrow_type(arrow: Any, descriptor: GovernanceOutputDescriptor) -> Any:
    if descriptor.physical_type is GovernanceOutputType.STRING:
        return arrow.string()
    if descriptor.physical_type is GovernanceOutputType.INT64:
        return arrow.int64()
    if descriptor.physical_type is GovernanceOutputType.FLOAT64:
        return arrow.float64()
    return arrow.bool_()


def is_valid_governance_column_name(value: object) -> bool:
    """Return whether a value is a portable Governance physical column name."""

    return isinstance(value, str) and _COLUMN_NAME_RE.fullmatch(value) is not None


def _require_column_name(value: object) -> str:
    name = _require_non_empty(value, "output physical_name")
    if not is_valid_governance_column_name(name):
        raise GovernanceSchemaError(
            f"output physical_name must match {_COLUMN_NAME_RE.pattern!r}, got {name!r}"
        )
    return name


def _require_non_empty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GovernanceSchemaError(f"{name} must be a non-empty string")
    return value


def _string_field(raw: Mapping[str, object], name: str) -> str:
    return _require_non_empty(raw.get(name), name)


def _bool_field(raw: Mapping[str, object], name: str) -> bool:
    value = raw.get(name)
    if not isinstance(value, bool):
        raise GovernanceSchemaError(f"{name} must be a boolean")
    return value


def _non_negative_int(raw: Mapping[str, object], name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise GovernanceSchemaError(f"{name} must be a non-negative integer")
    return value


def _require_exact_fields(raw: Mapping[str, object], expected: set[str], section: str) -> None:
    actual = set(raw)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        detail = []
        if missing:
            detail.append("missing=" + ",".join(missing))
        if extra:
            detail.append("unknown=" + ",".join(extra))
        raise GovernanceSchemaError(f"{section} fields are invalid: " + "; ".join(detail))
