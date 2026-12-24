"""Stable Stage-owned contracts for standard Dataset materialization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from recipe.common.storage.models import ArtifactRef, ArtifactState


class DatasetOutputKind(str, Enum):
    NON_MEDIA = "non_media"
    MEDIA = "media"


class DatasetWriteMode(str, Enum):
    ADD = "add"
    REPLACE = "replace"
    UPSERT = "upsert"


class DatasetSourcePassthrough(str, Enum):
    NONE = "none"
    ALL = "all"


class DatasetOutputFallbackKind(str, Enum):
    CONSTANT = "constant"
    SOURCE = "source"


@dataclass(frozen=True, slots=True)
class DatasetMaterializationPolicy:
    """Recipe-owned logical content policy for a materialized Dataset."""

    source_passthrough: DatasetSourcePassthrough = DatasetSourcePassthrough.NONE

    def __post_init__(self) -> None:
        if not isinstance(self.source_passthrough, DatasetSourcePassthrough):
            raise TypeError("source_passthrough must be a DatasetSourcePassthrough")

    def to_dict(self) -> dict[str, str]:
        return {"source_passthrough": self.source_passthrough.value}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetMaterializationPolicy:
        if not raw:
            return cls()
        if set(raw) != {"source_passthrough"}:
            raise ValueError("invalid Dataset materialization policy fields")
        value = raw["source_passthrough"]
        if not isinstance(value, str):
            raise ValueError("source_passthrough must be a string")
        try:
            return cls(source_passthrough=DatasetSourcePassthrough(value))
        except ValueError as error:
            raise ValueError("source_passthrough must be 'none' or 'all'") from error


@dataclass(frozen=True, slots=True)
class DatasetOutputFallback:
    """Stage-owned deterministic fallback for one Episode output."""

    kind: DatasetOutputFallbackKind
    source_keys: tuple[str, ...] = ()
    value: object | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DatasetOutputFallbackKind):
            raise TypeError("Dataset output fallback kind must be a DatasetOutputFallbackKind")
        if not isinstance(self.source_keys, tuple) or any(
            not isinstance(key, str) or not key.strip() or key != key.strip()
            for key in self.source_keys
        ):
            raise TypeError("Dataset output fallback source_keys must be trimmed strings")
        if len(self.source_keys) != len(set(self.source_keys)):
            raise ValueError("Dataset output fallback source_keys must be unique")
        if self.kind is DatasetOutputFallbackKind.SOURCE:
            if not self.source_keys or self.value is not None:
                raise ValueError("source fallback requires source_keys and no value")
            return
        if self.source_keys or self.value is None:
            raise ValueError("constant fallback requires a value and no source_keys")
        try:
            json.dumps(self.value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Dataset output fallback value must be JSON serializable") from error

    @classmethod
    def constant(cls, value: object) -> DatasetOutputFallback:
        return cls(DatasetOutputFallbackKind.CONSTANT, value=value)

    @classmethod
    def source(cls, *keys: str) -> DatasetOutputFallback:
        return cls(DatasetOutputFallbackKind.SOURCE, source_keys=tuple(keys))

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "source_keys": list(self.source_keys),
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetOutputFallback:
        if set(raw) != {"kind", "source_keys", "value"}:
            raise ValueError("invalid DatasetOutputFallback fields")
        kind = raw["kind"]
        source_keys = raw["source_keys"]
        if not isinstance(kind, str):
            raise ValueError("Dataset output fallback kind must be a string")
        if not isinstance(source_keys, list) or any(
            not isinstance(key, str) for key in source_keys
        ):
            raise ValueError("Dataset output fallback source_keys must be strings")
        try:
            return cls(
                kind=DatasetOutputFallbackKind(kind),
                source_keys=tuple(source_keys),
                value=raw["value"],
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid Dataset output fallback: {error}") from error


@dataclass(frozen=True, slots=True)
class DatasetOutputDescriptor:
    """One immutable semantic output declared by a registered Stage."""

    key: str
    schema: Mapping[str, Any]
    kind: DatasetOutputKind
    write_mode: DatasetWriteMode
    required: bool = True
    fallback: DatasetOutputFallback | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip() or self.key != self.key.strip():
            raise ValueError("Dataset output key must be a trimmed non-empty string")
        if not isinstance(self.kind, DatasetOutputKind):
            raise TypeError("Dataset output kind must be a DatasetOutputKind")
        if not isinstance(self.write_mode, DatasetWriteMode):
            raise TypeError("Dataset output write_mode must be a DatasetWriteMode")
        if not isinstance(self.required, bool):
            raise TypeError("Dataset output required must be a boolean")
        if self.write_mode is DatasetWriteMode.UPSERT and (
            self.kind is not DatasetOutputKind.NON_MEDIA or not self.required
        ):
            raise ValueError("Dataset upsert requires a required non-media output")
        if self.fallback is not None and not isinstance(self.fallback, DatasetOutputFallback):
            raise TypeError("Dataset output fallback must be a DatasetOutputFallback or null")
        if (
            self.kind is DatasetOutputKind.MEDIA
            and self.fallback is not None
            and self.fallback.kind is not DatasetOutputFallbackKind.SOURCE
        ):
            raise ValueError("media Dataset outputs support only source fallback")
        try:
            normalized = json.loads(
                json.dumps(dict(self.schema), ensure_ascii=False, sort_keys=True)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Dataset output schema must be JSON serializable") from error
        if not isinstance(normalized, dict) or not normalized:
            raise ValueError("Dataset output schema must be a non-empty mapping")
        dtype = normalized.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError("Dataset output schema requires a non-empty dtype")
        if (dtype == "video") != (self.kind is DatasetOutputKind.MEDIA):
            raise ValueError("Dataset output kind must agree with schema dtype='video'")
        object.__setattr__(self, "schema", MappingProxyType(normalized))

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "kind": self.kind.value,
            "required": self.required,
            "schema": dict(self.schema),
            "write_mode": self.write_mode.value,
            "fallback": None if self.fallback is None else self.fallback.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetOutputDescriptor:
        legacy = {"key", "kind", "required", "schema", "write_mode"}
        current = {*legacy, "fallback"}
        if set(raw) not in (legacy, current):
            raise ValueError("invalid DatasetOutputDescriptor fields")
        schema = raw["schema"]
        if not isinstance(schema, Mapping):
            raise ValueError("Dataset output schema must be a mapping")
        required = raw["required"]
        if not isinstance(required, bool):
            raise ValueError("Dataset output required must be a boolean")
        fallback_raw = raw.get("fallback")
        if fallback_raw is not None and not isinstance(fallback_raw, Mapping):
            raise ValueError("Dataset output fallback must be a mapping or null")
        try:
            return cls(
                key=_string(raw, "key"),
                schema=schema,
                kind=DatasetOutputKind(_string(raw, "kind")),
                write_mode=DatasetWriteMode(_string(raw, "write_mode")),
                required=required,
                fallback=(
                    None if fallback_raw is None else DatasetOutputFallback.from_dict(fallback_raw)
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid Dataset output descriptor: {error}") from error


@dataclass(frozen=True, slots=True)
class DatasetOutputValue:
    """One Episode-scoped runtime value for a frozen Dataset output key."""

    key: str
    stage_name: str
    value: object | None = None
    media_path: str | None = None
    artifact_ref: ArtifactRef | None = None
    fallback: DatasetOutputFallback | None = None

    def __post_init__(self) -> None:
        for value, name in ((self.key, "key"), (self.stage_name, "stage_name")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Dataset output {name} must be non-empty")
        sources = sum(item is not None for item in (self.value, self.media_path, self.artifact_ref))
        if sources != 1:
            raise ValueError(
                "Dataset output value requires exactly one of value, media_path, or artifact_ref"
            )
        if self.media_path is not None:
            path = Path(self.media_path)
            if not path.is_absolute():
                raise ValueError("Dataset output media_path must be absolute")
        if self.artifact_ref is not None and self.artifact_ref.kind != "media":
            raise ValueError("Dataset output artifact_ref must have kind='media'")
        if self.value is not None:
            try:
                json.dumps(self.value, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError) as error:
                raise ValueError("Dataset output value must be JSON serializable") from error
        if self.fallback is not None and not isinstance(self.fallback, DatasetOutputFallback):
            raise TypeError("Dataset output value fallback must be a DatasetOutputFallback or null")

    @property
    def is_media(self) -> bool:
        return self.media_path is not None or self.artifact_ref is not None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"key": self.key, "stage_name": self.stage_name}
        if self.fallback is not None:
            result["fallback"] = self.fallback.to_dict()
        if self.value is not None:
            result["value"] = self.value
        elif self.media_path is not None:
            result["media_path"] = self.media_path
        else:
            assert self.artifact_ref is not None
            result["artifact_ref"] = self.artifact_ref.to_dict()
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetOutputValue:
        allowed = {"artifact_ref", "fallback", "key", "media_path", "stage_name", "value"}
        if not set(raw).issubset(allowed):
            raise ValueError("invalid DatasetOutputValue fields")
        artifact_raw = raw.get("artifact_ref")
        if artifact_raw is not None and not isinstance(artifact_raw, Mapping):
            raise ValueError("Dataset output artifact_ref must be a mapping")
        media_path = raw.get("media_path")
        if media_path is not None and not isinstance(media_path, str):
            raise ValueError("Dataset output media_path must be a string")
        fallback_raw = raw.get("fallback")
        if fallback_raw is not None and not isinstance(fallback_raw, Mapping):
            raise ValueError("Dataset output value fallback must be a mapping")
        return cls(
            key=_string(raw, "key"),
            stage_name=_string(raw, "stage_name"),
            value=raw.get("value"),
            media_path=media_path,
            artifact_ref=(None if artifact_raw is None else ArtifactRef.from_dict(artifact_raw)),
            fallback=(
                None if fallback_raw is None else DatasetOutputFallback.from_dict(fallback_raw)
            ),
        )


@dataclass(frozen=True, slots=True)
class EpisodePublicationResult:
    """One durable, versioned outcome for a frozen Episode Dataset payload."""

    run_id: str
    dataset_id: str
    dataset_uri: str
    episode_uid: str
    plan_fingerprint: str
    status: str
    expected_paths: tuple[str, ...]
    artifact_refs: tuple[tuple[str, ArtifactRef], ...] = ()
    source_objects: tuple[tuple[str, str, int, str | None], ...] = ()
    error: str | None = None
    schema_version: str = "1"

    def __post_init__(self) -> None:
        if self.schema_version != "1":
            raise ValueError("unsupported EpisodePublicationResult schema_version")
        for name in ("run_id", "dataset_id", "dataset_uri", "episode_uid"):
            if not getattr(self, name).strip():
                raise ValueError(f"EpisodePublicationResult {name} must be non-empty")
        if len(self.plan_fingerprint) != 64 or any(
            char not in "0123456789abcdef" for char in self.plan_fingerprint
        ):
            raise ValueError("EpisodePublicationResult plan_fingerprint must be SHA-256")
        if self.status not in {"committed", "failed"}:
            raise ValueError("invalid EpisodePublicationResult status")
        if (
            not self.expected_paths
            or tuple(sorted(set(self.expected_paths))) != self.expected_paths
        ):
            raise ValueError("EpisodePublicationResult expected_paths must be sorted and unique")
        for path in self.expected_paths:
            relative = PurePosixPath(path)
            if (
                not path
                or relative.is_absolute()
                or relative.as_posix() != path
                or "\\" in path
                or any(part in {"", ".", ".."} for part in path.split("/"))
            ):
                raise ValueError("EpisodePublicationResult contains an unsafe relative path")
        ref_paths = tuple(path for path, _ in self.artifact_refs)
        if tuple(sorted(set(ref_paths))) != ref_paths or any(
            path not in self.expected_paths for path in ref_paths
        ):
            raise ValueError("EpisodePublicationResult artifact_refs conflict with expected_paths")
        if any(
            ref.identity is None or ref.state is ArtifactState.PRESENT_UNVERIFIED
            for _, ref in self.artifact_refs
        ):
            raise ValueError("EpisodePublicationResult requires strong ArtifactRefs")
        source_paths = tuple(item[0] for item in self.source_objects)
        if source_paths != tuple(sorted(set(source_paths))):
            raise ValueError("EpisodePublicationResult source_objects must be sorted and unique")
        for path, version, size, checksum in self.source_objects:
            relative = PurePosixPath(path)
            if (
                not path
                or relative.is_absolute()
                or relative.as_posix() != path
                or "\\" in path
                or any(part in {"", ".", ".."} for part in path.split("/"))
                or not version
                or size < 0
                or (
                    checksum is not None
                    and (
                        len(checksum) != 64
                        or any(char not in "0123456789abcdef" for char in checksum)
                    )
                )
            ):
                raise ValueError("EpisodePublicationResult contains invalid source object")
        if self.status == "committed" and (
            ref_paths != self.expected_paths or self.error is not None
        ):
            raise ValueError("committed EpisodePublicationResult requires all refs and no error")
        if self.status == "failed" and (self.error is None or not self.error.strip()):
            raise ValueError("failed EpisodePublicationResult requires an error")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "dataset_uri": self.dataset_uri,
            "episode_uid": self.episode_uid,
            "plan_fingerprint": self.plan_fingerprint,
            "status": self.status,
            "expected_paths": list(self.expected_paths),
            "artifact_refs": [
                {"path": path, "ref": ref.to_dict()} for path, ref in self.artifact_refs
            ],
            "source_objects": [
                {"path": path, "version": version, "size_bytes": size, "sha256": checksum}
                for path, version, size, checksum in self.source_objects
            ],
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EpisodePublicationResult:
        if set(raw) != {
            "schema_version",
            "run_id",
            "dataset_id",
            "dataset_uri",
            "episode_uid",
            "plan_fingerprint",
            "status",
            "expected_paths",
            "artifact_refs",
            "source_objects",
            "error",
        }:
            raise ValueError("invalid EpisodePublicationResult fields")
        paths = raw["expected_paths"]
        refs = raw["artifact_refs"]
        sources = raw["source_objects"]
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise ValueError("EpisodePublicationResult expected_paths must be strings")
        if not isinstance(refs, list) or any(
            not isinstance(item, Mapping)
            or set(item) != {"path", "ref"}
            or not isinstance(item["path"], str)
            or not isinstance(item["ref"], Mapping)
            for item in refs
        ):
            raise ValueError("EpisodePublicationResult artifact_refs must be mappings")
        if not isinstance(sources, list) or any(
            not isinstance(item, Mapping)
            or set(item) != {"path", "version", "size_bytes", "sha256"}
            or not isinstance(item["path"], str)
            or not isinstance(item["version"], str)
            or not isinstance(item["size_bytes"], int)
            or isinstance(item["size_bytes"], bool)
            or (item["sha256"] is not None and not isinstance(item["sha256"], str))
            for item in sources
        ):
            raise ValueError("EpisodePublicationResult source_objects must be mappings")
        error = raw["error"]
        if error is not None and not isinstance(error, str):
            raise ValueError("EpisodePublicationResult error must be a string or null")
        return cls(
            run_id=_string(raw, "run_id"),
            dataset_id=_string(raw, "dataset_id"),
            dataset_uri=_string(raw, "dataset_uri"),
            episode_uid=_string(raw, "episode_uid"),
            plan_fingerprint=_string(raw, "plan_fingerprint"),
            status=_string(raw, "status"),
            expected_paths=tuple(paths),
            artifact_refs=tuple(
                (item["path"], ArtifactRef.from_dict(item["ref"])) for item in refs
            ),
            source_objects=tuple(
                (item["path"], item["version"], item["size_bytes"], item["sha256"])
                for item in sources
            ),
            error=error,
            schema_version=_string(raw, "schema_version"),
        )


@dataclass(frozen=True, slots=True)
class DerivedArtifactProducer:
    stage_name: str
    implementation_digest: str

    def __post_init__(self) -> None:
        if not self.stage_name.strip():
            raise ValueError("producer stage_name must not be empty")
        if len(self.implementation_digest) != 64 or any(
            char not in "0123456789abcdef" for char in self.implementation_digest
        ):
            raise ValueError("producer implementation_digest must be SHA-256")

    def to_dict(self) -> dict[str, str]:
        return {
            "implementation_digest": self.implementation_digest,
            "stage_name": self.stage_name,
        }


@dataclass(frozen=True, slots=True)
class DerivedArtifactRecord:
    """Closed-world persisted lineage record for one Stage-produced media file."""

    dataset_identity: str
    output_key: str
    producer_run_id: str
    producer: DerivedArtifactProducer
    source_refs: tuple[ArtifactRef, ...]
    artifact_ref: ArtifactRef
    schema_name: str = "roboflywheel.derived_artifact_record"
    schema_version: str = "1"

    def __post_init__(self) -> None:
        if self.schema_name != "roboflywheel.derived_artifact_record":
            raise ValueError("unsupported DerivedArtifactRecord schema_name")
        if self.schema_version != "1":
            raise ValueError("unsupported DerivedArtifactRecord schema_version")
        for value, name in (
            (self.dataset_identity, "dataset_identity"),
            (self.output_key, "output_key"),
            (self.producer_run_id, "producer_run_id"),
        ):
            if not value.strip():
                raise ValueError(f"{name} must not be empty")
        if self.artifact_ref.state is ArtifactState.PRESENT_UNVERIFIED:
            raise ValueError("DerivedArtifactRecord requires a strong committed ArtifactRef")
        if self.artifact_ref.identity is None:
            raise ValueError("DerivedArtifactRecord ArtifactRef requires strong identity")
        if any(ref.identity is None for ref in self.source_refs):
            raise ValueError("DerivedArtifactRecord source_refs require strong identity")

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_ref": self.artifact_ref.to_dict(),
            "dataset_identity": self.dataset_identity,
            "output_key": self.output_key,
            "producer": self.producer.to_dict(),
            "producer_run_id": self.producer_run_id,
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "source_refs": [ref.to_dict() for ref in self.source_refs],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DerivedArtifactRecord:
        fields = {
            "artifact_ref",
            "dataset_identity",
            "output_key",
            "producer",
            "producer_run_id",
            "schema_name",
            "schema_version",
            "source_refs",
        }
        if set(raw) != fields:
            raise ValueError("invalid DerivedArtifactRecord fields")
        producer = raw["producer"]
        artifact = raw["artifact_ref"]
        sources = raw["source_refs"]
        if not isinstance(producer, Mapping) or set(producer) != {
            "implementation_digest",
            "stage_name",
        }:
            raise ValueError("invalid DerivedArtifactRecord producer")
        if not isinstance(artifact, Mapping):
            raise ValueError("invalid DerivedArtifactRecord artifact_ref")
        if not isinstance(sources, list) or any(not isinstance(item, Mapping) for item in sources):
            raise ValueError("invalid DerivedArtifactRecord source_refs")
        return cls(
            dataset_identity=_string(raw, "dataset_identity"),
            output_key=_string(raw, "output_key"),
            producer_run_id=_string(raw, "producer_run_id"),
            producer=DerivedArtifactProducer(
                stage_name=_string(producer, "stage_name"),
                implementation_digest=_string(producer, "implementation_digest"),
            ),
            source_refs=tuple(ArtifactRef.from_dict(item) for item in sources),
            artifact_ref=ArtifactRef.from_dict(artifact),
            schema_name=_string(raw, "schema_name"),
            schema_version=_string(raw, "schema_version"),
        )


def _string(raw: Mapping[str, object], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def canonical_dataset_output_descriptors(
    values: object,
) -> tuple[DatasetOutputDescriptor, ...]:
    if values is None:
        return ()
    if not isinstance(values, (tuple, list)):
        raise TypeError("dataset_outputs must be a tuple or list")
    descriptors = tuple(values)
    if any(not isinstance(item, DatasetOutputDescriptor) for item in descriptors):
        raise TypeError("dataset_outputs must contain DatasetOutputDescriptor values")
    keys = [item.key for item in descriptors]
    if len(keys) != len(set(keys)):
        raise ValueError("dataset_outputs contains duplicate keys")
    return tuple(sorted(descriptors, key=lambda item: item.key))
