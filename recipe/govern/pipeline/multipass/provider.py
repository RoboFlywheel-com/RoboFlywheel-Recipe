"""Stable, backend-independent inputs for Driver-side Converge operations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, cast, runtime_checkable

from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ArtifactRef, ArtifactState
from recipe.govern.pipeline.multipass._diagnostics import (
    collect_field_mismatches,
    format_field_mismatches,
)
from recipe.govern.pipeline.multipass.models import digest_json

PROVIDER_MANIFEST_SCHEMA_VERSION = "1"


class ProviderKind(str, Enum):
    """Payload families supported without forcing one physical representation."""

    INLINE_EVIDENCE = "inline_evidence"
    FEATURE_ARTIFACT = "feature_artifact"
    CANDIDATE_GRAPH = "candidate_graph"


@dataclass(frozen=True, slots=True)
class ProviderCoverage:
    """Episode-identity coverage independent of provider payload row cardinality.

    Candidate graphs may contain many rows per Episode and feature manifests may contain
    fewer rows than Episodes. Coverage therefore counts unique, valid frozen Episode
    identities rather than payload rows.
    """

    expected_episode_count: int
    covered_episode_count: int
    missing_episode_count: int
    duplicate_record_count: int = 0
    unknown_record_count: int = 0
    invalid_record_count: int = 0

    def __post_init__(self) -> None:
        for name in (
            "expected_episode_count",
            "covered_episode_count",
            "missing_episode_count",
            "duplicate_record_count",
            "unknown_record_count",
            "invalid_record_count",
        ):
            _require_non_negative_integer(getattr(self, name), name)
        if self.covered_episode_count + self.missing_episode_count != self.expected_episode_count:
            raise ValueError(
                "covered_episode_count plus missing_episode_count must equal expected_episode_count"
            )

    @property
    def is_complete(self) -> bool:
        return (
            self.missing_episode_count == 0
            and self.duplicate_record_count == 0
            and self.unknown_record_count == 0
            and self.invalid_record_count == 0
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "covered_episode_count": self.covered_episode_count,
            "duplicate_record_count": self.duplicate_record_count,
            "expected_episode_count": self.expected_episode_count,
            "invalid_record_count": self.invalid_record_count,
            "missing_episode_count": self.missing_episode_count,
            "unknown_record_count": self.unknown_record_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ProviderCoverage:
        _require_exact_fields(
            raw,
            {
                "covered_episode_count",
                "duplicate_record_count",
                "expected_episode_count",
                "invalid_record_count",
                "missing_episode_count",
                "unknown_record_count",
            },
            "provider coverage",
        )
        try:
            return cls(**cast(dict[str, int], dict(raw)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid provider coverage: {error}") from error


@dataclass(frozen=True, slots=True)
class ProviderShard:
    """One immutable logical provider partition backed by an exact ArtifactRef."""

    logical_shard_id: str
    artifact: ArtifactRef
    record_count: int

    def __post_init__(self) -> None:
        _require_string(self.logical_shard_id, "logical_shard_id")
        _require_non_negative_integer(self.record_count, "record_count")
        _require_strong_artifact(self.artifact, name="provider shard")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact": self.artifact.to_dict(),
            "logical_shard_id": self.logical_shard_id,
            "record_count": self.record_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ProviderShard:
        _require_exact_fields(
            raw,
            {"artifact", "logical_shard_id", "record_count"},
            "provider shard",
        )
        artifact = raw["artifact"]
        if not isinstance(artifact, Mapping):
            raise ValueError("provider shard artifact must be a mapping")
        try:
            return cls(
                logical_shard_id=cast(str, raw["logical_shard_id"]),
                artifact=ArtifactRef.from_dict(artifact),
                record_count=cast(int, raw["record_count"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid provider shard: {error}") from error


@dataclass(frozen=True, slots=True)
class ProviderManifest:
    """Committed provider identity, payload schema, coverage, and shard inventory."""

    run_id: str
    segment: str
    provider_kind: ProviderKind
    provider_name: str
    provider_version: str
    source_fingerprint: str
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    payload_schema_name: str
    payload_schema_version: str
    coverage: ProviderCoverage
    shards: tuple[ProviderShard, ...]
    diagnostics: tuple[ArtifactRef, ...] = ()
    schema_version: str = PROVIDER_MANIFEST_SCHEMA_VERSION
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "segment",
            "provider_name",
            "provider_version",
            "source_fingerprint",
            "dataset_catalog_digest",
            "episode_index_manifest_digest",
            "payload_schema_name",
            "payload_schema_version",
        ):
            _require_string(cast(str, getattr(self, name)), name)
        if not isinstance(self.provider_kind, ProviderKind):
            raise TypeError("provider_kind must be a ProviderKind")
        if self.schema_version != PROVIDER_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported provider manifest schema {self.schema_version!r}")
        logical_ids = [shard.logical_shard_id for shard in self.shards]
        if len(logical_ids) != len(set(logical_ids)):
            raise ValueError("provider manifest contains duplicate logical_shard_id values")
        artifact_locations = [shard.artifact.location.uri for shard in self.shards]
        if len(artifact_locations) != len(set(artifact_locations)):
            raise ValueError("provider manifest contains duplicate shard artifact locations")
        if self.record_count and not self.shards:
            raise ValueError("provider manifest with records must contain at least one shard")
        for diagnostic in self.diagnostics:
            _require_strong_artifact(diagnostic, name="provider diagnostic")
        expected = self.compute_digest()
        if self.manifest_digest and self.manifest_digest != expected:
            raise ValueError(
                "provider manifest_digest does not match manifest contents: "
                f"stored_manifest_digest={self.manifest_digest!r}, "
                f"computed_manifest_digest={expected!r}"
            )
        object.__setattr__(self, "manifest_digest", expected)

    @property
    def record_count(self) -> int:
        return sum(shard.record_count for shard in self.shards)

    @property
    def referenced_size_bytes(self) -> int:
        """Return referenced payload bytes, excluding diagnostic artifacts."""

        return sum(shard.artifact.size_bytes for shard in self.shards)

    def payload(self) -> dict[str, object]:
        return {
            "coverage": self.coverage.to_dict(),
            "dataset_catalog_digest": self.dataset_catalog_digest,
            "diagnostics": [artifact.to_dict() for artifact in self.diagnostics],
            "episode_index_manifest_digest": self.episode_index_manifest_digest,
            "payload_schema_name": self.payload_schema_name,
            "payload_schema_version": self.payload_schema_version,
            "provider_kind": self.provider_kind.value,
            "provider_name": self.provider_name,
            "provider_version": self.provider_version,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "shards": [shard.to_dict() for shard in self.shards],
            "source_fingerprint": self.source_fingerprint,
        }

    def compute_digest(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "manifest_digest": self.manifest_digest}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ProviderManifest:
        _require_exact_fields(
            raw,
            {
                "coverage",
                "dataset_catalog_digest",
                "diagnostics",
                "episode_index_manifest_digest",
                "manifest_digest",
                "payload_schema_name",
                "payload_schema_version",
                "provider_kind",
                "provider_name",
                "provider_version",
                "run_id",
                "schema_version",
                "segment",
                "shards",
                "source_fingerprint",
            },
            "provider manifest",
        )
        coverage = raw["coverage"]
        shards = raw["shards"]
        diagnostics = raw["diagnostics"]
        if not isinstance(coverage, Mapping):
            raise ValueError("provider manifest coverage must be a mapping")
        if not isinstance(shards, list) or any(not isinstance(item, Mapping) for item in shards):
            raise ValueError("provider manifest shards must be a list of mappings")
        if not isinstance(diagnostics, list) or any(
            not isinstance(item, Mapping) for item in diagnostics
        ):
            raise ValueError("provider manifest diagnostics must be a list of mappings")
        try:
            return cls(
                run_id=cast(str, raw["run_id"]),
                segment=cast(str, raw["segment"]),
                provider_kind=ProviderKind(raw["provider_kind"]),
                provider_name=cast(str, raw["provider_name"]),
                provider_version=cast(str, raw["provider_version"]),
                source_fingerprint=cast(str, raw["source_fingerprint"]),
                dataset_catalog_digest=cast(str, raw["dataset_catalog_digest"]),
                episode_index_manifest_digest=cast(str, raw["episode_index_manifest_digest"]),
                payload_schema_name=cast(str, raw["payload_schema_name"]),
                payload_schema_version=cast(str, raw["payload_schema_version"]),
                coverage=ProviderCoverage.from_dict(coverage),
                shards=tuple(ProviderShard.from_dict(item) for item in shards),
                diagnostics=tuple(ArtifactRef.from_dict(item) for item in diagnostics),
                schema_version=cast(str, raw["schema_version"]),
                manifest_digest=cast(str, raw["manifest_digest"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid provider manifest: {error}") from error


@runtime_checkable
class ConvergeInputProvider(Protocol):
    """Verified, shard-streaming input contract consumed by a Converge operation.

    Implementations own payload decoding and storage access. The Runtime and Converge
    operation consume records through this interface instead of bypassing the provider
    to read an unverified directory.
    """

    @property
    def manifest(self) -> ProviderManifest:
        """Return the immutable committed provider manifest."""

    def iter_records(self, shard: ProviderShard) -> Iterator[Mapping[str, object]]:
        """Validate and stream records from exactly one manifest shard."""


def validate_provider_identity(
    provider: ConvergeInputProvider,
    *,
    source_fingerprint: str,
    dataset_catalog_digest: str,
    episode_index_manifest_digest: str,
    require_complete_coverage: bool = True,
) -> ProviderManifest:
    """Fail before Converge reads payloads when identity or strict coverage differs."""

    manifest = provider.manifest
    current = {
        "source_fingerprint": source_fingerprint,
        "dataset_catalog_digest": dataset_catalog_digest,
        "episode_index_manifest_digest": episode_index_manifest_digest,
    }
    persisted = {name: getattr(manifest, name) for name in current}
    mismatches = collect_field_mismatches(persisted, current)
    if mismatches:
        raise DataInvariantError(
            "Converge input provider cannot be used because its frozen source identity "
            "differs from the current Reader plan: "
            + format_field_mismatches(
                mismatches,
                persisted_label="provider_manifest",
                current_label="current_reader",
            )
            + f"; provider_manifest_digest={manifest.manifest_digest!r}. Recovery: bind a "
            "Provider generated from the current Reader plan, or restore the original input."
        )
    if require_complete_coverage and not manifest.coverage.is_complete:
        coverage = manifest.coverage
        raise DataInvariantError(
            "Converge input provider coverage is incomplete: "
            f"missing={coverage.missing_episode_count}, "
            f"duplicate={coverage.duplicate_record_count}, "
            f"unknown={coverage.unknown_record_count}, "
            f"invalid={coverage.invalid_record_count}"
        )
    return manifest


def _require_strong_artifact(artifact: ArtifactRef, *, name: str) -> None:
    if artifact.state not in {ArtifactState.COMMITTED, ArtifactState.VERIFIED}:
        raise ValueError(f"{name} must be committed or verified")
    if artifact.sha256 is None:
        raise ValueError(f"{name} must contain a sha256 identity")


def _require_exact_fields(raw: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown fields: {', '.join(unknown)}")
        raise ValueError(f"invalid {name}: {'; '.join(details)}")


def _require_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_non_negative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
