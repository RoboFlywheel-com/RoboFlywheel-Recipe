"""Unified Governance Episode Table and deterministic Parquet/JSONL codecs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, BinaryIO, cast
from urllib.parse import unquote, urlparse

from recipe.common.core.contracts import canonical_text
from recipe.common.core.dataset_outputs import DerivedArtifactRecord
from recipe.common.core.models import (
    DatasetManifest,
    EpisodeRef,
    GovernanceAttribute,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.storage import ArtifactIdentity, ArtifactRef, ArtifactState, StorageRole
from recipe.govern.governance.descriptor import (
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceSchemaDescriptor,
    governance_output_arrow_type,
)
from recipe.govern.governance.errors import GovernanceCoverageError, GovernanceSchemaError

GOVERNANCE_SCHEMA_NAME = "roboflywheel.governance"
GOVERNANCE_SCHEMA_VERSION = "2"
GOVERNANCE_PARQUET_ROW_GROUP_SIZE = 65_536
_METADATA_KEY = b"roboflywheel.governance.meta"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_EMPTY_SCHEMA_DIGEST = GovernanceSchemaDescriptor().digest


class GovernanceFormat(str, Enum):
    PARQUET = "parquet"
    JSONL = "jsonl"


class GovernanceEpisodeState(str, Enum):
    ACTIVE = "active"
    FILTERED = "filtered"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class GovernanceErrorSummary:
    code: str
    message: str
    stage_name: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.code, "error.code")
        _require_non_empty(self.message, "error.message")
        _validate_optional_string(self.stage_name, "error.stage_name")

    def to_dict(self) -> dict[str, str | None]:
        return {"code": self.code, "message": self.message, "stage_name": self.stage_name}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceErrorSummary:
        _require_exact_fields(raw, {"code", "message", "stage_name"}, "error")
        return cls(
            code=_string_field(raw, "code"),
            message=_string_field(raw, "message"),
            stage_name=_optional_string_field(raw, "stage_name"),
        )


@dataclass(frozen=True, slots=True)
class GovernanceScore:
    """Logical score view reconstructed from one typed output column."""

    name: str
    value: float
    stage_name: str

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "score.name")
        _require_non_empty(self.stage_name, "score.stage_name")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise GovernanceSchemaError("score.value must be a finite number")
        value = float(self.value)
        if not math.isfinite(value):
            raise GovernanceSchemaError("score.value must be a finite number")
        object.__setattr__(self, "value", value)

    @property
    def identity(self) -> tuple[str, str]:
        return self.name, self.stage_name

    def to_dict(self) -> dict[str, str | float]:
        return {"name": self.name, "stage_name": self.stage_name, "value": self.value}


@dataclass(frozen=True, slots=True)
class GovernanceStageRecord:
    stage_index: int
    stage_name: str
    outcome: GovernanceOutcome
    message: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.stage_index, int)
            or isinstance(self.stage_index, bool)
            or self.stage_index < 0
        ):
            raise GovernanceSchemaError("record.stage_index must be a non-negative integer")
        _require_non_empty(self.stage_name, "record.stage_name")
        if not isinstance(self.outcome, GovernanceOutcome):
            raise GovernanceSchemaError("record.outcome must be a GovernanceOutcome")
        _validate_optional_string(self.message, "record.message")

    def to_dict(self) -> dict[str, object]:
        return {
            "message": self.message,
            "outcome": self.outcome.value,
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceStageRecord:
        _require_exact_fields(raw, {"message", "outcome", "stage_index", "stage_name"}, "record")
        try:
            outcome = GovernanceOutcome(_string_field(raw, "outcome"))
        except ValueError as error:
            raise GovernanceSchemaError(
                f"unsupported record outcome: {raw.get('outcome')!r}"
            ) from error
        return cls(
            stage_index=_integer_field(raw, "stage_index"),
            stage_name=_string_field(raw, "stage_name"),
            outcome=outcome,
            message=_optional_string_field(raw, "message"),
        )


@dataclass(frozen=True, slots=True)
class GovernanceLineage:
    parent_episode_uid: str | None = None

    def __post_init__(self) -> None:
        _validate_optional_string(self.parent_episode_uid, "lineage.parent_episode_uid")

    def to_dict(self) -> dict[str, str | None]:
        return {"parent_episode_uid": self.parent_episode_uid}


@dataclass(frozen=True, slots=True)
class GovernanceCounts:
    active: int
    filtered: int
    failed: int
    skipped: int = 0

    def __post_init__(self) -> None:
        for name in ("active", "filtered", "failed", "skipped"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise GovernanceSchemaError(f"counts.{name} must be a non-negative integer")

    @property
    def total(self) -> int:
        return self.active + self.filtered + self.failed + self.skipped

    def to_dict(self) -> dict[str, int]:
        return {
            "active": self.active,
            "failed": self.failed,
            "filtered": self.filtered,
            **({"skipped": self.skipped} if self.skipped else {}),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceCounts:
        _require_exact_fields(
            raw,
            {"active", "filtered", "failed"} | ({"skipped"} if "skipped" in raw else set()),
            "counts",
        )
        return cls(
            active=_non_negative_integer_field(raw, "active"),
            filtered=_non_negative_integer_field(raw, "filtered"),
            failed=_non_negative_integer_field(raw, "failed"),
            skipped=_non_negative_integer_field(raw, "skipped") if "skipped" in raw else 0,
        )

    @classmethod
    def from_rows(cls, rows: Iterable[GovernanceRow]) -> GovernanceCounts:
        values = tuple(rows)
        return cls(
            active=sum(row.episode_state is GovernanceEpisodeState.ACTIVE for row in values),
            filtered=sum(row.episode_state is GovernanceEpisodeState.FILTERED for row in values),
            failed=sum(row.episode_state is GovernanceEpisodeState.FAILED for row in values),
            skipped=sum(row.episode_state is GovernanceEpisodeState.SKIPPED for row in values),
        )


@dataclass(frozen=True, slots=True)
class GovernanceFileIdentity:
    run_id: str
    dataset_id: str
    dataset_uri: str
    format_name: str
    source_dataset_fingerprint: str
    governance_plan_fingerprint: str
    governance_schema_digest: str = _EMPTY_SCHEMA_DIGEST

    def __post_init__(self) -> None:
        validate_governance_run_id(self.run_id)
        _require_non_empty(self.dataset_id, "dataset_id")
        _require_non_empty(self.dataset_uri, "dataset_uri")
        _require_non_empty(self.format_name, "format_name")
        _validate_sha256(self.source_dataset_fingerprint, "source_dataset_fingerprint")
        _validate_sha256(self.governance_plan_fingerprint, "governance_plan_fingerprint")
        _validate_sha256(self.governance_schema_digest, "governance_schema_digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_uri": self.dataset_uri,
            "format_name": self.format_name,
            "governance_plan_fingerprint": self.governance_plan_fingerprint,
            "governance_schema_digest": self.governance_schema_digest,
            "run_id": self.run_id,
            "source_dataset_fingerprint": self.source_dataset_fingerprint,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceFileIdentity:
        expected = {
            "dataset_id",
            "dataset_uri",
            "format_name",
            "governance_plan_fingerprint",
            "governance_schema_digest",
            "run_id",
            "source_dataset_fingerprint",
        }
        _require_exact_fields(raw, expected, "identity")
        return cls(**{name: _string_field(raw, name) for name in expected})


@dataclass(frozen=True, slots=True)
class GovernanceFileMetadata:
    identity: GovernanceFileIdentity
    storage_format: GovernanceFormat
    row_count: int
    counts: GovernanceCounts
    schema_descriptor: GovernanceSchemaDescriptor = field(
        default_factory=GovernanceSchemaDescriptor
    )

    def __post_init__(self) -> None:
        if not isinstance(self.identity, GovernanceFileIdentity):
            raise GovernanceSchemaError("identity must be a GovernanceFileIdentity")
        if not isinstance(self.storage_format, GovernanceFormat):
            raise GovernanceSchemaError("storage_format must be a GovernanceFormat")
        if (
            not isinstance(self.row_count, int)
            or isinstance(self.row_count, bool)
            or self.row_count < 0
        ):
            raise GovernanceSchemaError("row_count must be a non-negative integer")
        if not isinstance(self.counts, GovernanceCounts):
            raise GovernanceSchemaError("counts must be GovernanceCounts")
        if self.row_count != self.counts.total:
            raise GovernanceSchemaError("row_count must equal counts total")
        if not isinstance(self.schema_descriptor, GovernanceSchemaDescriptor):
            raise GovernanceSchemaError("schema_descriptor must be a GovernanceSchemaDescriptor")
        if self.identity.governance_schema_digest != self.schema_descriptor.digest:
            raise GovernanceSchemaError(
                "Governance identity schema digest does not match descriptor"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "counts": self.counts.to_dict(),
            **self.identity.to_dict(),
            "governance_schema": self.schema_descriptor.to_dict(),
            "row_count": self.row_count,
            "schema_name": GOVERNANCE_SCHEMA_NAME,
            "schema_version": "3" if self.counts.skipped else GOVERNANCE_SCHEMA_VERSION,
            "storage_format": self.storage_format.value,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceFileMetadata:
        identity_names = {
            "dataset_id",
            "dataset_uri",
            "format_name",
            "governance_plan_fingerprint",
            "governance_schema_digest",
            "run_id",
            "source_dataset_fingerprint",
        }
        expected = identity_names | {
            "counts",
            "governance_schema",
            "row_count",
            "schema_name",
            "schema_version",
            "storage_format",
        }
        _require_exact_fields(raw, expected, "metadata")
        if raw.get("schema_name") != GOVERNANCE_SCHEMA_NAME or raw.get("schema_version") not in {
            GOVERNANCE_SCHEMA_VERSION,
            "3",
        }:
            raise GovernanceSchemaError("unsupported Governance schema identity")
        counts_raw = _require_mapping(raw.get("counts"), "counts")
        if (raw["schema_version"] == "3") != ("skipped" in counts_raw):
            raise GovernanceSchemaError("Governance state counts differ from schema version")
        try:
            storage_format = GovernanceFormat(_string_field(raw, "storage_format"))
        except ValueError as error:
            raise GovernanceSchemaError("unsupported Governance storage_format") from error
        descriptor = GovernanceSchemaDescriptor.from_dict(
            _require_mapping(raw.get("governance_schema"), "governance_schema")
        )
        return cls(
            identity=GovernanceFileIdentity.from_dict({name: raw[name] for name in identity_names}),
            storage_format=storage_format,
            row_count=_non_negative_integer_field(raw, "row_count"),
            counts=GovernanceCounts.from_dict(_require_mapping(raw.get("counts"), "counts")),
            schema_descriptor=descriptor,
        )


OutputValue = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class GovernanceRow:
    identity: GovernanceFileIdentity
    episode_uid: str
    source_ref: SourceRef
    episode_state: GovernanceEpisodeState
    schema_descriptor: GovernanceSchemaDescriptor = field(
        default_factory=GovernanceSchemaDescriptor
    )
    frame_count: int | None = None
    task_names: tuple[str, ...] = ()
    output_values: tuple[tuple[str, OutputValue], ...] = ()
    records: tuple[GovernanceStageRecord, ...] = ()
    artifact_refs: tuple[ArtifactRef, ...] = ()
    error: GovernanceErrorSummary | None = None
    lineage: GovernanceLineage = field(default_factory=GovernanceLineage)
    derived_artifacts: tuple[DerivedArtifactRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.identity, GovernanceFileIdentity):
            raise GovernanceSchemaError("identity must be a GovernanceFileIdentity")
        if not isinstance(self.source_ref, SourceRef):
            raise GovernanceSchemaError("source_ref must be a SourceRef")
        if not isinstance(self.episode_state, GovernanceEpisodeState):
            raise GovernanceSchemaError("episode_state must be a GovernanceEpisodeState")
        if not isinstance(self.schema_descriptor, GovernanceSchemaDescriptor):
            raise GovernanceSchemaError("schema_descriptor must be a GovernanceSchemaDescriptor")
        if self.identity.governance_schema_digest != self.schema_descriptor.digest:
            raise GovernanceSchemaError("row Governance schema differs from file identity")
        _require_non_empty(self.episode_uid, "episode_uid")
        if self.episode_uid != EpisodeRef.from_source(self.source_ref).episode_uid:
            raise GovernanceSchemaError("episode_uid does not match source_ref")
        if self.source_ref.dataset_uri != self.identity.dataset_uri:
            raise GovernanceSchemaError("source_ref.dataset_uri does not match file identity")
        if self.frame_count is not None and (
            not isinstance(self.frame_count, int)
            or isinstance(self.frame_count, bool)
            or self.frame_count < 0
        ):
            raise GovernanceSchemaError("frame_count must be a non-negative integer or null")
        object.__setattr__(self, "task_names", _canonical_task_names(self.task_names))
        object.__setattr__(
            self,
            "output_values",
            _canonical_output_values(self.output_values, self.schema_descriptor),
        )
        object.__setattr__(self, "records", _canonical_records(self.records))
        object.__setattr__(self, "artifact_refs", _canonical_artifact_refs(self.artifact_refs))
        object.__setattr__(
            self,
            "derived_artifacts",
            _canonical_derived_artifacts(getattr(self, "derived_artifacts", None)),
        )
        if not isinstance(self.lineage, GovernanceLineage):
            raise GovernanceSchemaError("lineage must be GovernanceLineage")
        failed_record = any(record.outcome is GovernanceOutcome.FAILED for record in self.records)
        filtered_record = any(
            record.outcome is GovernanceOutcome.FILTERED for record in self.records
        )
        if self.episode_state is GovernanceEpisodeState.FAILED:
            if self.error is None or not failed_record:
                raise GovernanceSchemaError("failed rows require an error and a failed record")
        elif self.error is not None or failed_record:
            raise GovernanceSchemaError(
                "non-failed rows must not contain an error or failed record"
            )
        if self.episode_state is GovernanceEpisodeState.FILTERED and not filtered_record:
            raise GovernanceSchemaError("filtered rows require a filtered record")
        if self.episode_state is GovernanceEpisodeState.ACTIVE and filtered_record:
            raise GovernanceSchemaError("active rows must not contain a filtered record")
        if self.episode_state is GovernanceEpisodeState.SKIPPED and (
            filtered_record or not any(r.outcome is GovernanceOutcome.SKIPPED for r in self.records)
        ):
            raise GovernanceSchemaError("skipped rows require skip records and no filter decision")

    @property
    def output_mapping(self) -> dict[str, OutputValue]:
        return dict(self.output_values)

    @property
    def scores(self) -> tuple[GovernanceScore, ...]:
        values = self.output_mapping
        return tuple(
            GovernanceScore(item.key, cast(float, values[item.physical_name]), item.stage_name)
            for item in self.schema_descriptor.outputs
            if item.source is GovernanceOutputSource.SCORE
            and values[item.physical_name] is not None
        )

    @property
    def tags(self) -> tuple[str, ...]:
        values = self.output_mapping
        return tuple(
            item.key
            for item in self.schema_descriptor.outputs
            if item.source is GovernanceOutputSource.TAG and values[item.physical_name] is True
        )

    @property
    def attributes(self) -> tuple[GovernanceAttribute, ...]:
        values = self.output_mapping
        return tuple(
            GovernanceAttribute(item.key, value, item.stage_name)
            for item in self.schema_descriptor.outputs
            if item.source is GovernanceOutputSource.ATTRIBUTE
            and (value := values[item.physical_name]) is not None
        )

    @classmethod
    def create(
        cls,
        identity: GovernanceFileIdentity,
        *,
        episode_uid: str,
        source_ref: SourceRef,
        episode_state: GovernanceEpisodeState,
        schema_descriptor: GovernanceSchemaDescriptor | None = None,
        frame_count: int | None = None,
        task_names: Iterable[str] = (),
        output_values: Mapping[str, OutputValue] | Iterable[tuple[str, OutputValue]] = (),
        records: Iterable[GovernanceStageRecord] = (),
        artifact_refs: Iterable[ArtifactRef] = (),
        derived_artifacts: Iterable[DerivedArtifactRecord] = (),
        error: GovernanceErrorSummary | None = None,
        lineage: GovernanceLineage | None = None,
    ) -> GovernanceRow:
        values = (
            tuple(output_values.items())
            if isinstance(output_values, Mapping)
            else tuple(output_values)
        )
        return cls(
            identity=identity,
            episode_uid=episode_uid,
            source_ref=source_ref,
            episode_state=episode_state,
            schema_descriptor=schema_descriptor or GovernanceSchemaDescriptor(),
            frame_count=frame_count,
            task_names=tuple(task_names),
            output_values=values,
            records=tuple(records),
            artifact_refs=tuple(artifact_refs),
            derived_artifacts=tuple(derived_artifacts),
            error=error,
            lineage=lineage or GovernanceLineage(),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "identity": self.identity.to_dict(),
            "governance_schema": self.schema_descriptor.to_dict(),
            **self.to_file_dict(),
        }

    def to_file_dict(self) -> dict[str, object]:
        derived_artifacts = _canonical_derived_artifacts(getattr(self, "derived_artifacts", None))
        values: dict[str, object] = {
            "artifact_refs": [ref.to_dict() for ref in self.artifact_refs],
            "data_path": self.source_ref.data_path,
            "dataset_id": self.identity.dataset_id,
            "dataset_name": _dataset_name(self.identity.dataset_uri),
            "dataset_uri": self.identity.dataset_uri,
            "derived_artifacts": [item.to_dict() for item in derived_artifacts],
            "episode_key": self.source_ref.episode_key,
            "episode_state": self.episode_state.value,
            "episode_uid": self.episode_uid,
            "error_code": None if self.error is None else self.error.code,
            "error_message": None if self.error is None else self.error.message,
            "error_stage": None if self.error is None else self.error.stage_name,
            "format_name": self.identity.format_name,
            "format_version": None,
            "frame_count": self.frame_count,
            "parent_episode_uid": self.lineage.parent_episode_uid,
            "records": [record.to_dict() for record in self.records],
            "run_id": self.identity.run_id,
            "source_order": self.source_ref.source_order,
            "task_count": len(self.task_names),
            "task_names": list(self.task_names),
        }
        values.update(self.output_mapping)
        return values

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceRow:
        identity = GovernanceFileIdentity.from_dict(
            _require_mapping(raw.get("identity"), "identity")
        )
        descriptor = GovernanceSchemaDescriptor.from_dict(
            _require_mapping(raw.get("governance_schema"), "governance_schema")
        )
        row_raw = {
            key: value for key, value in raw.items() if key not in {"identity", "governance_schema"}
        }
        return cls.from_file_dict(row_raw, identity=identity, schema_descriptor=descriptor)

    @classmethod
    def from_file_dict(
        cls,
        raw: Mapping[str, object],
        *,
        identity: GovernanceFileIdentity,
        schema_descriptor: GovernanceSchemaDescriptor,
    ) -> GovernanceRow:
        fixed = {
            "artifact_refs",
            "data_path",
            "dataset_id",
            "dataset_name",
            "dataset_uri",
            "derived_artifacts",
            "episode_key",
            "episode_state",
            "episode_uid",
            "error_code",
            "error_message",
            "error_stage",
            "format_name",
            "format_version",
            "frame_count",
            "parent_episode_uid",
            "records",
            "run_id",
            "source_order",
            "task_count",
            "task_names",
        }
        expected = fixed | set(schema_descriptor.by_physical_name)
        legacy_expected = expected - {"derived_artifacts"}
        if set(raw) not in (expected, legacy_expected):
            _require_exact_fields(raw, expected, "row")
        for name, expected_value in (
            ("run_id", identity.run_id),
            ("dataset_id", identity.dataset_id),
            ("dataset_uri", identity.dataset_uri),
            ("format_name", identity.format_name),
            ("dataset_name", _dataset_name(identity.dataset_uri)),
        ):
            if raw.get(name) != expected_value:
                raise GovernanceSchemaError(f"row {name} differs from file identity")
        task_names = _string_list_field(raw, "task_names")
        if _non_negative_integer_field(raw, "task_count") != len(task_names):
            raise GovernanceSchemaError("task_count does not match task_names")
        source_ref = SourceRef(
            format_name=identity.format_name,
            dataset_uri=identity.dataset_uri,
            episode_key=_string_field(raw, "episode_key"),
            source_order=_integer_field(raw, "source_order"),
            data_path=_optional_string_field(raw, "data_path"),
        )
        if raw.get("episode_uid") != EpisodeRef.from_source(source_ref).episode_uid:
            raise GovernanceSchemaError("episode_uid does not match source columns")
        try:
            state = GovernanceEpisodeState(_string_field(raw, "episode_state"))
        except ValueError as state_error:
            raise GovernanceSchemaError("unsupported episode_state") from state_error
        error_code = _optional_string_field(raw, "error_code")
        error_message = _optional_string_field(raw, "error_message")
        error_stage = _optional_string_field(raw, "error_stage")
        if (error_code is None) != (error_message is None):
            raise GovernanceSchemaError("error_code and error_message must both be null or set")
        error_summary = (
            None
            if error_code is None
            else GovernanceErrorSummary(error_code, cast(str, error_message), error_stage)
        )
        artifact_refs = tuple(
            ArtifactRef.from_dict(
                _json_mapping(item, "artifact_ref")
                if isinstance(item, str)
                else _require_mapping(item, "artifact_ref")
            )
            for item in _list_field(raw, "artifact_refs")
        )
        derived_artifacts = (
            tuple(
                DerivedArtifactRecord.from_dict(
                    _json_mapping(item, "derived_artifact")
                    if isinstance(item, str)
                    else _require_mapping(item, "derived_artifact")
                )
                for item in _list_field(raw, "derived_artifacts")
            )
            if "derived_artifacts" in raw
            else ()
        )
        return cls.create(
            identity,
            episode_uid=_string_field(raw, "episode_uid"),
            source_ref=source_ref,
            episode_state=state,
            schema_descriptor=schema_descriptor,
            frame_count=_optional_integer_field(raw, "frame_count"),
            task_names=task_names,
            output_values=(
                (
                    item.physical_name,
                    cast(OutputValue, raw[item.physical_name]),
                )
                for item in schema_descriptor.outputs
            ),
            records=(
                GovernanceStageRecord.from_dict(item)
                for item in _mapping_list_field(raw, "records")
            ),
            artifact_refs=artifact_refs,
            derived_artifacts=derived_artifacts,
            error=error_summary,
            lineage=GovernanceLineage(_optional_string_field(raw, "parent_episode_uid")),
        )


def validate_governance_run_id(run_id: str) -> str:
    _require_non_empty(run_id, "run_id")
    normalized = unicodedata.normalize("NFC", run_id.strip())
    if run_id != normalized:
        raise GovernanceSchemaError("run_id must be trimmed and Unicode NFC-normalized")
    if _RUN_ID_RE.fullmatch(run_id) is None or run_id.startswith("."):
        raise GovernanceSchemaError(
            "run_id must be 1-128 path-safe characters [A-Za-z0-9._-] and not start with '.'"
        )
    return run_id


def canonicalize_governance_rows(
    rows: Iterable[GovernanceRow], *, identity: GovernanceFileIdentity
) -> tuple[GovernanceRow, ...]:
    values = tuple(rows)
    if any(row.identity != identity for row in values):
        raise GovernanceSchemaError("Governance rows contain another file identity")
    uids = [row.episode_uid for row in values]
    keys = [row.source_ref.episode_key for row in values]
    if len(uids) != len(set(uids)) or len(keys) != len(set(keys)):
        raise GovernanceCoverageError("duplicate Governance row identity is not allowed")
    return tuple(sorted(values, key=lambda row: (row.source_ref.source_order, row.episode_uid)))


def validate_governance_coverage(
    rows: Iterable[GovernanceRow],
    *,
    manifest: DatasetManifest,
    expected_episode_refs: Iterable[EpisodeRef],
    identity: GovernanceFileIdentity,
) -> tuple[GovernanceRow, ...]:
    if identity.dataset_id != manifest.dataset_id or identity.dataset_uri != manifest.dataset_uri:
        raise GovernanceCoverageError("Governance file identity differs from the source manifest")
    expected = tuple(expected_episode_refs)
    expected_by_uid = {ref.episode_uid: ref for ref in expected}
    if len(expected_by_uid) != len(expected):
        raise GovernanceCoverageError("frozen input contains duplicate episode_uid")
    ordered = canonicalize_governance_rows(rows, identity=identity)
    actual_by_uid = {row.episode_uid: row for row in ordered}
    missing = sorted(set(expected_by_uid) - set(actual_by_uid))
    unexpected = sorted(set(actual_by_uid) - set(expected_by_uid))
    if missing or unexpected:
        raise GovernanceCoverageError(
            f"Governance coverage mismatch: missing={missing}, unexpected={unexpected}"
        )
    for uid, row in actual_by_uid.items():
        if row.source_ref != expected_by_uid[uid].source_ref:
            raise GovernanceCoverageError(f"Governance source_ref differs for episode {uid}")
    if (
        manifest.expected_episode_count is not None
        and len(ordered) != manifest.expected_episode_count
    ):
        raise GovernanceCoverageError(
            "Governance row count differs from manifest expected_episode_count"
        )
    return ordered


def governance_arrow_schema(
    schema_descriptor: GovernanceSchemaDescriptor | None = None,
    *,
    include_derived_artifacts: bool = True,
) -> Any:
    descriptor = schema_descriptor or GovernanceSchemaDescriptor()
    arrow, _ = _load_pyarrow()
    record = arrow.struct(
        [
            arrow.field("message", arrow.string(), nullable=True),
            arrow.field("outcome", arrow.string(), nullable=False),
            arrow.field("stage_index", arrow.int64(), nullable=False),
            arrow.field("stage_name", arrow.string(), nullable=False),
        ]
    )
    fields = [
        arrow.field(
            "artifact_refs",
            arrow.list_(arrow.field("item", arrow.string(), nullable=False)),
            nullable=False,
        ),
        arrow.field("data_path", arrow.string(), nullable=True),
        arrow.field("dataset_id", arrow.string(), nullable=False),
        arrow.field("dataset_name", arrow.string(), nullable=False),
        arrow.field("dataset_uri", arrow.string(), nullable=False),
    ]
    if include_derived_artifacts:
        fields.append(
            arrow.field(
                "derived_artifacts",
                arrow.list_(arrow.field("item", arrow.string(), nullable=False)),
                nullable=False,
            )
        )
    fields.extend(
        [
            arrow.field("episode_key", arrow.string(), nullable=False),
            arrow.field("episode_state", arrow.string(), nullable=False),
            arrow.field("episode_uid", arrow.string(), nullable=False),
            arrow.field("error_code", arrow.string(), nullable=True),
            arrow.field("error_message", arrow.string(), nullable=True),
            arrow.field("error_stage", arrow.string(), nullable=True),
            arrow.field("format_name", arrow.string(), nullable=False),
            arrow.field("format_version", arrow.string(), nullable=True),
            arrow.field("frame_count", arrow.int64(), nullable=True),
            arrow.field("parent_episode_uid", arrow.string(), nullable=True),
            arrow.field(
                "records", arrow.list_(arrow.field("item", record, nullable=False)), nullable=False
            ),
            arrow.field("run_id", arrow.string(), nullable=False),
            arrow.field("source_order", arrow.int64(), nullable=False),
            arrow.field("task_count", arrow.int64(), nullable=False),
            arrow.field(
                "task_names",
                arrow.list_(arrow.field("item", arrow.string(), nullable=False)),
                nullable=False,
            ),
        ]
    )
    fields.extend(
        arrow.field(item.physical_name, governance_output_arrow_type(arrow, item), nullable=True)
        for item in descriptor.outputs
    )
    return arrow.schema(fields)


def compute_governance_file_metadata(
    *,
    identity: GovernanceFileIdentity,
    storage_format: GovernanceFormat,
    rows: Iterable[GovernanceRow],
    row_count: int,
    counts: GovernanceCounts,
    schema_descriptor: GovernanceSchemaDescriptor | None = None,
) -> GovernanceFileMetadata:
    descriptor = schema_descriptor or GovernanceSchemaDescriptor()
    metadata = GovernanceFileMetadata(identity, storage_format, row_count, counts, descriptor)
    for _ in iter_verified_governance_rows(metadata, rows):
        pass
    return metadata


def iter_verified_governance_rows(
    metadata: GovernanceFileMetadata, rows: Iterable[GovernanceRow]
) -> Iterator[GovernanceRow]:
    """Yield checked rows; full consumption also validates declared counts."""

    observed = {state: 0 for state in GovernanceEpisodeState}
    observed_count = 0
    previous_sort_key: tuple[int, str] | None = None
    for row in rows:
        if row.identity != metadata.identity or row.schema_descriptor != metadata.schema_descriptor:
            raise GovernanceSchemaError("Governance rows contain another file identity or schema")
        sort_key = (row.source_ref.source_order, row.episode_uid)
        if previous_sort_key is not None and sort_key <= previous_sort_key:
            raise GovernanceCoverageError(
                "Governance canonical row stream contains a duplicate or out-of-order key"
            )
        previous_sort_key = sort_key
        observed_count += 1
        observed[row.episode_state] += 1
        yield row
    observed_counts = GovernanceCounts(
        active=observed[GovernanceEpisodeState.ACTIVE],
        filtered=observed[GovernanceEpisodeState.FILTERED],
        failed=observed[GovernanceEpisodeState.FAILED],
        skipped=observed[GovernanceEpisodeState.SKIPPED],
    )
    if observed_count != metadata.row_count or observed_counts != metadata.counts:
        raise GovernanceSchemaError(
            "Governance row stream differs from declared row count or state counts"
        )


def write_canonical_governance_file(
    path: str | Path, *, metadata: GovernanceFileMetadata, rows: Iterable[GovernanceRow]
) -> ArtifactIdentity:
    return _write_canonical_governance_records(
        path, metadata=metadata, records=(row.to_file_dict() for row in rows)
    )


def _write_canonical_governance_records(
    path: str | Path,
    *,
    metadata: GovernanceFileMetadata,
    records: Iterable[dict[str, object]],
) -> ArtifactIdentity:
    """Encode canonical columns; internal callers must fully verify before publication."""
    if metadata.storage_format is GovernanceFormat.PARQUET:
        return _write_parquet_stream(Path(path), metadata, records)
    return _write_jsonl_stream(Path(path), metadata, records)


def stream_governance_file(
    path: str | Path, *, storage_format: GovernanceFormat
) -> tuple[GovernanceFileMetadata, Iterable[GovernanceRow]]:
    return (
        _stream_parquet(Path(path))
        if storage_format is GovernanceFormat.PARQUET
        else _stream_jsonl(Path(path))
    )


def verify_governance_file(
    path: str | Path,
    *,
    storage_format: GovernanceFormat,
    expected_metadata: GovernanceFileMetadata | None = None,
) -> GovernanceFileMetadata:
    metadata, rows = stream_governance_file(path, storage_format=storage_format)
    if metadata.storage_format is not storage_format:
        raise GovernanceSchemaError(
            "Governance file storage_format does not match requested format"
        )
    observed = compute_governance_file_metadata(
        identity=metadata.identity,
        storage_format=storage_format,
        rows=rows,
        row_count=metadata.row_count,
        counts=metadata.counts,
        schema_descriptor=metadata.schema_descriptor,
    )
    if observed != metadata:
        raise GovernanceSchemaError("Governance metadata or counts are inconsistent")
    if expected_metadata is not None and metadata != expected_metadata:
        raise GovernanceSchemaError("Governance read-back metadata differs from materialized input")
    return metadata


def write_governance_file(
    path: str | Path,
    *,
    identity: GovernanceFileIdentity,
    rows: Iterable[GovernanceRow],
    storage_format: GovernanceFormat,
    schema_descriptor: GovernanceSchemaDescriptor | None = None,
) -> tuple[GovernanceFileMetadata, tuple[GovernanceRow, ...]]:
    descriptor = schema_descriptor or GovernanceSchemaDescriptor()
    ordered = canonicalize_governance_rows(rows, identity=identity)
    counts = GovernanceCounts.from_rows(ordered)
    metadata = compute_governance_file_metadata(
        identity=identity,
        storage_format=storage_format,
        rows=ordered,
        row_count=len(ordered),
        counts=counts,
        schema_descriptor=descriptor,
    )
    write_canonical_governance_file(path, metadata=metadata, rows=ordered)
    return metadata, ordered


def read_governance_file(
    path: str | Path, *, storage_format: GovernanceFormat
) -> tuple[GovernanceFileMetadata, tuple[GovernanceRow, ...]]:
    metadata, rows = (
        _read_parquet(Path(path))
        if storage_format is GovernanceFormat.PARQUET
        else _read_jsonl(Path(path))
    )
    if metadata.storage_format is not storage_format:
        raise GovernanceSchemaError(
            "Governance file storage_format does not match requested format"
        )
    ordered = canonicalize_governance_rows(rows, identity=metadata.identity)
    observed = _build_metadata(
        metadata.identity, storage_format, ordered, metadata.schema_descriptor
    )
    if observed != metadata:
        raise GovernanceSchemaError("Governance metadata or counts are inconsistent")
    return metadata, ordered


def write_governance_parquet(
    path: str | Path,
    *,
    identity: GovernanceFileIdentity,
    rows: Iterable[GovernanceRow],
    schema_descriptor: GovernanceSchemaDescriptor | None = None,
) -> tuple[GovernanceRow, ...]:
    _, ordered = write_governance_file(
        path,
        identity=identity,
        rows=rows,
        storage_format=GovernanceFormat.PARQUET,
        schema_descriptor=schema_descriptor,
    )
    return ordered


def read_governance_parquet(
    path: str | Path,
) -> tuple[GovernanceFileIdentity, tuple[GovernanceRow, ...]]:
    metadata, rows = read_governance_file(path, storage_format=GovernanceFormat.PARQUET)
    return metadata.identity, rows


def _build_metadata(
    identity: GovernanceFileIdentity,
    storage_format: GovernanceFormat,
    rows: tuple[GovernanceRow, ...],
    schema_descriptor: GovernanceSchemaDescriptor,
) -> GovernanceFileMetadata:
    return compute_governance_file_metadata(
        identity=identity,
        storage_format=storage_format,
        rows=rows,
        row_count=len(rows),
        counts=GovernanceCounts.from_rows(rows),
        schema_descriptor=schema_descriptor,
    )


class _HashingSink:
    def __init__(self, output: BinaryIO) -> None:
        self._output = output
        self._digest = hashlib.sha256()
        self._size_bytes = 0

    def write(self, payload: bytes) -> int:
        written = self._output.write(payload)
        self._digest.update(payload[:written])
        self._size_bytes += written
        return written

    def tell(self) -> int:
        return self._output.tell()

    @property
    def closed(self) -> bool:
        return self._output.closed

    @property
    def identity(self) -> ArtifactIdentity:
        return ArtifactIdentity(self._size_bytes, self._digest.hexdigest())


def _write_parquet_stream(
    path: Path, metadata: GovernanceFileMetadata, records: Iterable[dict[str, object]]
) -> ArtifactIdentity:
    arrow, _ = _load_pyarrow()
    schema = governance_arrow_schema(metadata.schema_descriptor)

    def batches() -> Iterable[Any]:
        batch: list[dict[str, object]] = []
        for record in records:
            batch.append(_parquet_record(record))
            if len(batch) == GOVERNANCE_PARQUET_ROW_GROUP_SIZE:
                yield arrow.Table.from_pylist(batch, schema=schema)
                batch.clear()
        if batch:
            yield arrow.Table.from_pylist(batch, schema=schema)

    return _write_parquet_batches(path, metadata, batches())


def _parquet_record(record: Mapping[str, object]) -> dict[str, object]:
    raw = dict(record)
    for name in ("artifact_refs", "derived_artifacts"):
        raw[name] = [canonical_text(item) for item in cast(list[object], raw[name])]
    return raw


def _write_parquet_batches(
    path: Path,
    metadata: GovernanceFileMetadata,
    batches: Iterable[Any],
    *,
    row_group_size: int | None = None,
) -> ArtifactIdentity:
    if row_group_size is None:
        row_group_size = GOVERNANCE_PARQUET_ROW_GROUP_SIZE
    if type(row_group_size) is not int or row_group_size <= 0:
        raise ValueError("row_group_size must be a positive integer")
    arrow, parquet = _load_pyarrow()
    schema = governance_arrow_schema(metadata.schema_descriptor).with_metadata(
        {_METADATA_KEY: canonical_text(metadata.to_dict()).encode("utf-8")}
    )
    try:
        with path.open("wb") as output:
            sink = _HashingSink(output)
            with parquet.ParquetWriter(
                sink,
                schema,
                compression="zstd",
                use_dictionary=True,
                write_statistics=True,
                data_page_version="1.0",
            ) as writer:
                pending: list[Any] = []
                rows = 0
                for table in batches:
                    table = table.cast(schema, safe=True)
                    offset = 0
                    while offset < table.num_rows:
                        take = min(row_group_size - rows, table.num_rows - offset)
                        pending.append(table.slice(offset, take))
                        rows += take
                        offset += take
                        if rows == row_group_size:
                            writer.write_table(
                                arrow.concat_tables(pending).combine_chunks(),
                                row_group_size=row_group_size,
                            )
                            pending.clear()
                            rows = 0
                if pending:
                    writer.write_table(
                        arrow.concat_tables(pending).combine_chunks(),
                        row_group_size=row_group_size,
                    )
        if path.stat().st_size != sink.identity.size_bytes:
            raise GovernanceSchemaError("Governance Parquet write size differs from streamed hash")
        return sink.identity
    except Exception as error:
        raise GovernanceSchemaError(f"failed to write Governance Parquet file: {path}") from error


def _write_jsonl_stream(
    path: Path, metadata: GovernanceFileMetadata, records: Iterable[dict[str, object]]
) -> ArtifactIdentity:
    try:
        with path.open("wb") as output:
            sink = _HashingSink(output)
            sink.write(
                (canonical_text({"_type": "meta", **metadata.to_dict()}) + "\n").encode("utf-8")
            )
            for record in records:
                sink.write((canonical_text({"_type": "episode", **record}) + "\n").encode("utf-8"))
    except OSError as error:
        raise GovernanceSchemaError(f"failed to write Governance JSONL file: {path}") from error
    if path.stat().st_size != sink.identity.size_bytes:
        raise GovernanceSchemaError("Governance JSONL write size differs from streamed hash")
    return sink.identity


def _stream_parquet(
    path: Path, *, row_batch_size: int = GOVERNANCE_PARQUET_ROW_GROUP_SIZE
) -> tuple[GovernanceFileMetadata, Iterable[GovernanceRow]]:
    metadata, records = _stream_parquet_records(path, row_batch_size=row_batch_size)

    def iter_rows() -> Iterable[GovernanceRow]:
        for raw in records:
            yield GovernanceRow.from_file_dict(
                raw, identity=metadata.identity, schema_descriptor=metadata.schema_descriptor
            )

    return metadata, iter_rows()


def _stream_parquet_records(
    path: Path, *, row_batch_size: int = GOVERNANCE_PARQUET_ROW_GROUP_SIZE
) -> tuple[GovernanceFileMetadata, Iterable[dict[str, Any]]]:
    _, parquet = _load_pyarrow()
    try:
        parquet_file = parquet.ParquetFile(path)
    except Exception as error:
        raise GovernanceSchemaError(f"failed to read Governance Parquet file: {path}") from error
    metadata = _parquet_metadata(parquet_file.schema_arrow)
    observed_schema = parquet_file.schema_arrow.remove_metadata()
    expected = governance_arrow_schema(metadata.schema_descriptor)
    legacy = governance_arrow_schema(
        metadata.schema_descriptor,
        include_derived_artifacts=False,
    )
    if not observed_schema.equals(expected, check_metadata=False) and not observed_schema.equals(
        legacy, check_metadata=False
    ):
        raise GovernanceSchemaError(
            f"Governance Parquet physical schema does not match version {GOVERNANCE_SCHEMA_VERSION}"
        )

    def iter_records() -> Iterable[dict[str, Any]]:
        for batch in parquet_file.iter_batches(batch_size=row_batch_size):
            yield from batch.to_pylist()

    return metadata, iter_records()


def _stream_jsonl(path: Path) -> tuple[GovernanceFileMetadata, Iterable[GovernanceRow]]:
    try:
        stream = path.open("r", encoding="utf-8")
        first = stream.readline()
    except OSError as error:
        raise GovernanceSchemaError(f"failed to read Governance JSONL file: {path}") from error
    if not first:
        stream.close()
        raise GovernanceSchemaError("Governance JSONL is empty")
    meta_raw = dict(_json_mapping(first, "metadata envelope"))
    if meta_raw.pop("_type", None) != "meta":
        stream.close()
        raise GovernanceSchemaError("Governance JSONL first line must be a meta envelope")
    metadata = GovernanceFileMetadata.from_dict(meta_raw)

    def iter_rows() -> Iterable[GovernanceRow]:
        try:
            for line in stream:
                raw = dict(_json_mapping(line, "episode envelope"))
                if raw.pop("_type", None) != "episode":
                    raise GovernanceSchemaError(
                        "Governance JSONL data lines must be episode envelopes"
                    )
                yield GovernanceRow.from_file_dict(
                    raw, identity=metadata.identity, schema_descriptor=metadata.schema_descriptor
                )
        finally:
            stream.close()

    return metadata, iter_rows()


def _read_parquet(path: Path) -> tuple[GovernanceFileMetadata, tuple[GovernanceRow, ...]]:
    metadata, rows = _stream_parquet(path)
    return metadata, tuple(rows)


def _read_jsonl(path: Path) -> tuple[GovernanceFileMetadata, tuple[GovernanceRow, ...]]:
    metadata, rows = _stream_jsonl(path)
    return metadata, tuple(rows)


def _parquet_metadata(schema: Any) -> GovernanceFileMetadata:
    raw_meta = (schema.metadata or {}).get(_METADATA_KEY)
    if raw_meta is None:
        raise GovernanceSchemaError("Governance Parquet is missing file metadata")
    return GovernanceFileMetadata.from_dict(_json_mapping(raw_meta.decode("utf-8"), "metadata"))


def _canonical_output_values(
    values: Iterable[tuple[str, OutputValue]], descriptor: GovernanceSchemaDescriptor
) -> tuple[tuple[str, OutputValue], ...]:
    raw = tuple(values)
    if any(not isinstance(item, tuple) or len(item) != 2 for item in raw):
        raise GovernanceSchemaError("output_values must contain name/value pairs")
    mapping: dict[str, OutputValue] = {}
    for name, value in raw:
        if not isinstance(name, str) or name in mapping:
            raise GovernanceSchemaError("output_values names must be unique strings")
        mapping[name] = value
    expected = set(descriptor.by_physical_name)
    if set(mapping) != expected:
        missing = sorted(expected - set(mapping))
        unknown = sorted(set(mapping) - expected)
        raise GovernanceSchemaError(
            "output_values must exactly match Governance schema: "
            f"missing={missing}, unknown={unknown}"
        )
    result: list[tuple[str, OutputValue]] = []
    for item in descriptor.outputs:
        value = mapping[item.physical_name]
        if value is not None:
            if item.physical_type is GovernanceOutputType.FLOAT64:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise GovernanceSchemaError(
                        f"output {item.physical_name!r} must be a finite float or null"
                    )
                value = float(value)
            elif item.physical_type is GovernanceOutputType.INT64:
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or not -(1 << 63) <= value < (1 << 63)
                ):
                    raise GovernanceSchemaError(
                        f"output {item.physical_name!r} must be an int64 or null"
                    )
            elif item.physical_type is GovernanceOutputType.STRING:
                if not isinstance(value, str) or not value.strip():
                    raise GovernanceSchemaError(
                        f"output {item.physical_name!r} must be a non-empty string or null"
                    )
            elif not isinstance(value, bool):
                raise GovernanceSchemaError(
                    f"output {item.physical_name!r} must be a boolean or null"
                )
        result.append((item.physical_name, value))
    return tuple(result)


def _canonical_task_names(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise GovernanceSchemaError("task_names must be an iterable of strings")
    result: list[str] = []
    observed: set[str] = set()
    for value in values:
        _require_non_empty(value, "task_name")
        normalized = value.strip()
        if normalized not in observed:
            observed.add(normalized)
            result.append(normalized)
    return tuple(result)


def _canonical_records(
    values: Iterable[GovernanceStageRecord],
) -> tuple[GovernanceStageRecord, ...]:
    result = tuple(values)
    indexes = [record.stage_index for record in result]
    if any(not isinstance(record, GovernanceStageRecord) for record in result) or len(
        indexes
    ) != len(set(indexes)):
        raise GovernanceSchemaError("records must have unique stage_index values")
    return tuple(sorted(result, key=lambda record: record.stage_index))


def _canonical_artifact_refs(values: Iterable[ArtifactRef]) -> tuple[ArtifactRef, ...]:
    result = tuple(values)
    locations: set[str] = set()
    for ref in result:
        if (
            not isinstance(ref, ArtifactRef)
            or ref.state is ArtifactState.PRESENT_UNVERIFIED
            or ref.identity is None
        ):
            raise GovernanceSchemaError("artifact_refs must be committed ArtifactRef values")
        if ref.location.role in {
            StorageRole.SCRATCH,
            StorageRole.CHECKPOINT,
            StorageRole.RUN_METADATA,
        }:
            raise GovernanceSchemaError("artifact_refs must not expose transient storage")
        if ref.location.uri in locations:
            raise GovernanceSchemaError("duplicate artifact_ref location is not allowed")
        locations.add(ref.location.uri)
    return tuple(sorted(result, key=lambda ref: (ref.location.uri, ref.kind)))


def _canonical_derived_artifacts(
    values: Iterable[DerivedArtifactRecord] | None,
) -> tuple[DerivedArtifactRecord, ...]:
    if values is None:
        return ()
    result = tuple(values)
    keys: set[str] = set()
    for record in result:
        if not isinstance(record, DerivedArtifactRecord):
            raise GovernanceSchemaError(
                "derived_artifacts must contain DerivedArtifactRecord values"
            )
        if record.output_key in keys:
            raise GovernanceSchemaError("derived_artifacts output keys must be unique")
        keys.add(record.output_key)
    return tuple(sorted(result, key=lambda record: record.output_key))


def _dataset_name(uri: str) -> str:
    path = unquote(urlparse(uri).path).rstrip("/")
    name = path.rsplit("/", 1)[-1] if path else uri.rstrip("/").rsplit("/", 1)[-1]
    return name or "dataset"


def _json_mapping(value: str, name: str) -> Mapping[str, object]:
    try:
        raw = json.loads(value)
    except json.JSONDecodeError as error:
        raise GovernanceSchemaError(f"invalid Governance {name} JSON") from error
    return _require_mapping(raw, name)


def _load_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as error:
        from recipe.common.core.errors import ConfigurationError

        raise ConfigurationError(
            "Governance Parquet support requires the 'lerobot' extra"
        ) from error
    return arrow, parquet


def _validate_sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise GovernanceSchemaError(f"{name} must be a lowercase SHA-256 digest")


def _require_non_empty(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise GovernanceSchemaError(f"{name} must be a non-empty string")


def _validate_optional_string(value: object, name: str) -> None:
    if value is not None:
        _require_non_empty(value, name)


def _require_exact_fields(raw: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing or unknown:
        raise GovernanceSchemaError(f"invalid {name} fields: missing={missing}, unknown={unknown}")


def _string_field(raw: Mapping[str, object], name: str) -> str:
    value = raw.get(name)
    _require_non_empty(value, name)
    return cast(str, value)


def _optional_string_field(raw: Mapping[str, object], name: str) -> str | None:
    value = raw.get(name)
    _validate_optional_string(value, name)
    return cast(str | None, value)


def _integer_field(raw: Mapping[str, object], name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise GovernanceSchemaError(f"{name} must be an integer")
    return value


def _optional_integer_field(raw: Mapping[str, object], name: str) -> int | None:
    value = raw.get(name)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise GovernanceSchemaError(f"{name} must be a non-negative integer or null")
    return value


def _non_negative_integer_field(raw: Mapping[str, object], name: str) -> int:
    value = _integer_field(raw, name)
    if value < 0:
        raise GovernanceSchemaError(f"{name} must be non-negative")
    return value


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise GovernanceSchemaError(f"{name} must be a mapping")
    return cast(Mapping[str, object], value)


def _list_field(raw: Mapping[str, object], name: str) -> list[object]:
    value = raw.get(name)
    if not isinstance(value, list):
        raise GovernanceSchemaError(f"{name} must be a list")
    return cast(list[object], value)


def _mapping_list_field(raw: Mapping[str, object], name: str) -> tuple[Mapping[str, object], ...]:
    return tuple(_require_mapping(item, f"{name} item") for item in _list_field(raw, name))


def _string_list_field(raw: Mapping[str, object], name: str) -> tuple[str, ...]:
    value = raw.get(name)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise GovernanceSchemaError(f"{name} must be a list of strings")
    return tuple(cast(list[str], value))
