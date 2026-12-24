"""Deployment-only configuration for named storage providers."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from urllib.parse import unquote, urlsplit

import yaml  # type: ignore[import-untyped]

from recipe.common.storage.errors import StorageConfigurationError
from recipe.common.storage.models import StorageBackend, StorageScope, canonicalize_uri
from recipe.common.storage.qualification import QualificationReceipt

_PROVIDER_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_CREDENTIAL_KEYS = {
    "access_key",
    "access_key_id",
    "access_key_secret",
    "aws_access_key_id",
    "aws_secret_access_key",
    "secret",
    "secret_access_key",
    "security_token",
    "session_token",
    "token",
}
_CREDENTIAL_NAME_PARTS = {"credential", "password", "secret", "token"}
_STORE_FIELDS = {
    "auth_strategy",
    "credential_profile",
    "options",
    "provider",
    "qualification",
    "root_uri",
    "scope",
}
_QUALIFICATION_FIELDS = {"max_age_seconds", "receipt", "required_probes"}
_STORAGE_FIELDS = {
    "bound_input_roots",
    "cache",
    "catalog",
    "datasets",
    "discovery_exclude_paths",
    "manifests",
    "training",
    "publication",
    "receipts",
    "sources",
    "stores",
    "transfer",
    "worker_scratch_root",
}
_CACHE_FIELDS = {"scope", "local_root", "mode", "delete_concurrency"}
_OLD_CACHE_FIELDS = {
    "max_bytes",
    "max_size_mib",
    "max_filesystem_utilization",
    "high_watermark",
    "low_watermark",
    "cleanup_parallelism",
    "cleanup_batch_size",
    "lease_timeout_seconds",
    "run_pin_timeout_seconds",
    "cleanup_max_attempts",
}
_CATALOG_FIELDS = {"local_root", "max_bytes"}
_TRANSFER_FIELDS = {
    "max_concurrent_requests",
    "max_concurrent_upload_requests",
    "max_transfer_workers",
    "max_pending_transfers",
    "multipart_download_threshold_bytes",
    "download_part_size_bytes",
    "max_download_parts_per_object",
    "multipart_upload_threshold_bytes",
    "multipart_upload_threads",
}
_PUBLICATION_FIELDS = {"annotation_formats", "governance_format", "mode", "store"}
_DATASET_ROUTE_FIELDS = {"mirror_root_uri", "publish_root_uri", "source_root_uri"}
_COMPATIBILITY_PROVIDER_SCHEMES = {"posix": "file", "aliyun_oss": "oss", "s3": "s3"}


@dataclass(frozen=True, slots=True)
class StoreQualificationPolicy:
    """Deployment gate for one provider qualification receipt."""

    receipt: QualificationReceipt
    max_age_seconds: int
    required_probes: frozenset[str]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_age_seconds, int)
            or isinstance(self.max_age_seconds, bool)
            or self.max_age_seconds <= 0
        ):
            raise StorageConfigurationError(
                "storage qualification max_age_seconds must be positive"
            )
        if not self.required_probes or any(
            not isinstance(name, str) or not name for name in self.required_probes
        ):
            raise StorageConfigurationError(
                "storage qualification required_probes must be non-empty strings"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> StoreQualificationPolicy:
        _reject_unknown(raw, _QUALIFICATION_FIELDS, "store qualification")
        receipt_raw = raw.get("receipt")
        max_age_seconds = raw.get("max_age_seconds")
        required_probes = raw.get("required_probes")
        if not isinstance(receipt_raw, Mapping):
            raise StorageConfigurationError("store qualification receipt must be a mapping")
        if not isinstance(max_age_seconds, int) or isinstance(max_age_seconds, bool):
            raise StorageConfigurationError(
                "store qualification max_age_seconds must be an integer"
            )
        if not isinstance(required_probes, list) or any(
            not isinstance(name, str) for name in required_probes
        ):
            raise StorageConfigurationError(
                "store qualification required_probes must be a string list"
            )
        return cls(
            receipt=QualificationReceipt.from_dict(receipt_raw),
            max_age_seconds=max_age_seconds,
            required_probes=frozenset(required_probes),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "receipt": self.receipt.to_dict(),
            "max_age_seconds": self.max_age_seconds,
            "required_probes": sorted(self.required_probes),
        }


@dataclass(frozen=True, slots=True)
class StoreProfile:
    """Configuration for one named store, excluding credential material."""

    provider: str
    root_uri: str | None = None
    scope: StorageScope | None = None
    credential_profile: str | None = None
    auth_strategy: str | None = None
    qualification: StoreQualificationPolicy | None = None
    options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not _PROVIDER_RE.fullmatch(self.provider):
            raise StorageConfigurationError("storage provider must match [a-z][a-z0-9_]*")
        if self.root_uri is not None and (not isinstance(self.root_uri, str) or not self.root_uri):
            raise StorageConfigurationError("storage root_uri must be a non-empty string")
        if self.credential_profile is not None and (
            not isinstance(self.credential_profile, str) or not self.credential_profile.strip()
        ):
            raise StorageConfigurationError(
                "credential_profile must be a non-empty string when configured"
            )
        if self.auth_strategy is not None and (
            not isinstance(self.auth_strategy, str)
            or _PROVIDER_RE.fullmatch(self.auth_strategy) is None
        ):
            raise StorageConfigurationError(
                "auth_strategy must match [a-z][a-z0-9_]* when configured"
            )
        if self.qualification is not None and not isinstance(
            self.qualification, StoreQualificationPolicy
        ):
            raise StorageConfigurationError(
                "qualification must be a StoreQualificationPolicy or null"
            )
        if not isinstance(self.options, Mapping):
            raise StorageConfigurationError("storage options must be a mapping")
        normalized_options: dict[str, object] = {}
        for key, value in self.options.items():
            if not isinstance(key, str) or not key:
                raise StorageConfigurationError("storage option names must be non-empty strings")
            if _is_credential_option_name(key):
                raise StorageConfigurationError(
                    f"credential material {key!r} must use credential_profile, not storage options"
                )
            normalized_options[key] = value
        object.__setattr__(self, "options", MappingProxyType(normalized_options))
        self._validate_location()

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> StoreProfile:
        if not isinstance(raw, Mapping):
            raise StorageConfigurationError("store profile must be a mapping")
        unknown = sorted(str(key) for key in raw if key not in _STORE_FIELDS)
        if unknown:
            raise StorageConfigurationError(
                "store profile has unknown fields: " + ", ".join(unknown)
            )
        forbidden = sorted(str(key) for key in raw if str(key).lower() in _CREDENTIAL_KEYS)
        if forbidden:
            raise StorageConfigurationError(
                "credential material must not be embedded in storage profile: "
                + ", ".join(forbidden)
            )
        provider = raw.get("provider")
        root_uri = raw.get("root_uri")
        scope_raw = raw.get("scope")
        credential_profile = raw.get("credential_profile")
        auth_strategy = raw.get("auth_strategy")
        options = raw.get("options", {})
        qualification_raw = raw.get("qualification")
        if not isinstance(provider, str):
            raise StorageConfigurationError("store profile provider must be a string")
        if root_uri is not None and not isinstance(root_uri, str):
            raise StorageConfigurationError("store profile root_uri must be a string or null")
        if scope_raw is not None and not isinstance(scope_raw, str):
            raise StorageConfigurationError("store profile scope must be a string")
        if credential_profile is not None and not isinstance(credential_profile, str):
            raise StorageConfigurationError("credential_profile must be a string")
        if auth_strategy is not None and not isinstance(auth_strategy, str):
            raise StorageConfigurationError("auth_strategy must be a string")
        if not isinstance(options, Mapping):
            raise StorageConfigurationError("store profile options must be a mapping")
        if qualification_raw is not None and not isinstance(qualification_raw, Mapping):
            raise StorageConfigurationError("store profile qualification must be a mapping")
        try:
            scope = None if scope_raw is None else StorageScope(scope_raw)
        except ValueError as error:
            raise StorageConfigurationError(f"invalid storage scope: {scope_raw!r}") from error
        return cls(
            provider=provider,
            root_uri=root_uri,
            scope=scope,
            credential_profile=credential_profile,
            auth_strategy=auth_strategy,
            qualification=(
                None
                if qualification_raw is None
                else StoreQualificationPolicy.from_dict(qualification_raw)
            ),
            options=options,
        )

    def to_dict(self) -> dict[str, object]:
        """Return the validated secret-free deployment representation."""

        result: dict[str, object] = {
            "provider": self.provider,
            "options": dict(self.options),
        }
        if self.root_uri is not None:
            result["root_uri"] = self.root_uri
        if self.scope is not None:
            result["scope"] = self.scope.value
        if self.credential_profile is not None:
            result["credential_profile"] = self.credential_profile
        if self.auth_strategy is not None:
            result["auth_strategy"] = self.auth_strategy
        if self.qualification is not None:
            result["qualification"] = self.qualification.to_dict()
        return result

    def _validate_location(self) -> None:
        if self.root_uri is None:
            return
        scheme = urlsplit(self.root_uri).scheme
        backend = StorageBackend.POSIX if scheme == "file" else StorageBackend.OBJECT
        try:
            canonical = canonicalize_uri(self.root_uri, backend=backend)
        except ValueError as error:
            raise StorageConfigurationError(str(error)) from error
        if canonical != self.root_uri:
            raise StorageConfigurationError(
                f"storage root_uri must be canonical: expected {canonical!r}"
            )
        expected = _COMPATIBILITY_PROVIDER_SCHEMES.get(self.provider)
        if expected is not None and scheme != expected:
            raise StorageConfigurationError(
                f"provider {self.provider!r} requires a {expected}:// root_uri"
            )
        if backend is StorageBackend.POSIX:
            if self.scope not in {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}:
                raise StorageConfigurationError(
                    "POSIX store scope must be node_local or cluster_shared"
                )
            if self.credential_profile is not None:
                raise StorageConfigurationError("POSIX store must not configure credential_profile")
            if self.auth_strategy not in {None, "none"}:
                raise StorageConfigurationError("POSIX store auth_strategy must be none")
        elif self.scope not in {None, StorageScope.SERVICE_SHARED}:
            raise StorageConfigurationError(
                "object store scope is service_shared and must not be overridden"
            )


def _is_credential_option_name(name: str) -> bool:
    normalized = name.lower()
    return normalized in _CREDENTIAL_KEYS or bool(
        _CREDENTIAL_NAME_PARTS.intersection(normalized.split("_"))
    )


class PublicationMode(str, Enum):
    """Deployment-selected Governance/Annotation/Catalog publication destination."""

    SIDECAR = "sidecar"
    UNIFIED = "unified"


@dataclass(frozen=True, slots=True)
class PublicationStorageProfile:
    """Route metadata beside sources or below one explicit unified Store root."""

    mode: PublicationMode = PublicationMode.SIDECAR
    store: str | None = None
    governance_format: str | None = None
    annotation_formats: tuple[str, ...] = ("parquet", "jsonl")

    def __post_init__(self) -> None:
        if not isinstance(self.mode, PublicationMode):
            raise StorageConfigurationError("publication.mode must be sidecar or unified")
        if self.mode is PublicationMode.UNIFIED:
            if not isinstance(self.store, str) or not _PROVIDER_RE.fullmatch(self.store):
                raise StorageConfigurationError(
                    "publication.store must name a configured Store in unified mode"
                )
        elif self.store is not None:
            raise StorageConfigurationError(
                "publication.store is only valid when publication.mode is unified"
            )
        if self.governance_format is not None and self.governance_format not in {
            "parquet",
            "jsonl",
        }:
            raise StorageConfigurationError(
                "publication.governance_format must be parquet or jsonl"
            )
        if not isinstance(self.annotation_formats, tuple) or not self.annotation_formats:
            raise StorageConfigurationError(
                "publication.annotation_formats must be a non-empty list"
            )
        if any(not isinstance(value, str) for value in self.annotation_formats):
            raise StorageConfigurationError(
                "publication.annotation_formats must contain only strings"
            )
        if len(set(self.annotation_formats)) != len(self.annotation_formats):
            raise StorageConfigurationError(
                "publication.annotation_formats must not contain duplicates"
            )
        allowed = {"parquet", "jsonl"}
        unknown = sorted(set(self.annotation_formats) - allowed)
        if unknown:
            raise StorageConfigurationError(
                "publication.annotation_formats supports only parquet and jsonl"
            )
        if "parquet" not in self.annotation_formats:
            raise StorageConfigurationError(
                "publication.annotation_formats must include authoritative parquet"
            )
        object.__setattr__(
            self,
            "annotation_formats",
            tuple(value for value in ("parquet", "jsonl") if value in self.annotation_formats),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> PublicationStorageProfile:
        if "local_store" in raw:
            raise StorageConfigurationError(
                "storage.publication.local_store was replaced by store; migrate "
                "local_only to unified"
            )
        _reject_unknown(raw, _PUBLICATION_FIELDS, "storage.publication")
        mode_raw = raw.get("mode", PublicationMode.SIDECAR.value)
        if not isinstance(mode_raw, str):
            raise StorageConfigurationError("storage.publication.mode must be a string")
        if mode_raw in {"configured", "local_only"}:
            replacement = "sidecar" if mode_raw == "configured" else "unified"
            raise StorageConfigurationError(
                f"storage.publication.mode {mode_raw!r} was replaced by {replacement!r}"
            )
        try:
            mode = PublicationMode(mode_raw)
        except ValueError as error:
            raise StorageConfigurationError(
                "storage.publication.mode must be sidecar or unified"
            ) from error
        store = raw.get("store")
        if store is not None and not isinstance(store, str):
            raise StorageConfigurationError("storage.publication.store must be a string")
        formats_raw = raw.get("annotation_formats", ["parquet", "jsonl"])
        if not isinstance(formats_raw, list):
            raise StorageConfigurationError("storage.publication.annotation_formats must be a list")
        governance_format = None
        if "governance_format" in raw:
            raw_format = raw["governance_format"]
            if not isinstance(raw_format, str):
                raise StorageConfigurationError(
                    "storage.publication.governance_format must be a string"
                )
            governance_format = raw_format
        return cls(
            mode=mode,
            store=store,
            governance_format=governance_format,
            annotation_formats=tuple(formats_raw),
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "mode": self.mode.value,
            "annotation_formats": list(self.annotation_formats),
        }
        if self.governance_format is not None:
            result["governance_format"] = self.governance_format
        if self.store is not None:
            result["store"] = self.store
        return result


@dataclass(frozen=True, slots=True)
class ReceiptStorageProfile:
    """One durable Store reserved for cross-Execution Govern Receipts."""

    store: str

    def __post_init__(self) -> None:
        if not isinstance(self.store, str) or not _PROVIDER_RE.fullmatch(self.store):
            raise StorageConfigurationError("storage.receipts.store must name a configured Store")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ReceiptStorageProfile:
        _reject_unknown(raw, {"store"}, "storage.receipts")
        store = raw.get("store")
        if not isinstance(store, str):
            raise StorageConfigurationError("storage.receipts.store must be a string")
        return cls(store)

    def to_dict(self) -> dict[str, str]:
        return {"store": self.store}


@dataclass(frozen=True, slots=True)
class ManifestStorageProfile:
    """Durable Store for cross-Execution Training Manifests."""

    store: str

    def __post_init__(self) -> None:
        if not isinstance(self.store, str) or not _PROVIDER_RE.fullmatch(self.store):
            raise StorageConfigurationError("storage.manifests.store must name a configured Store")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ManifestStorageProfile:
        _reject_unknown(raw, {"store"}, "storage.manifests")
        store = raw.get("store")
        if not isinstance(store, str):
            raise StorageConfigurationError("storage.manifests.store must be a string")
        return cls(store)

    def to_dict(self) -> dict[str, str]:
        return {"store": self.store}


@dataclass(frozen=True, slots=True)
class TrainingSampleStorageProfile:
    """Durable sample library route and bounded shard size."""

    store: str
    shard_size_mib: int = 256
    require_nas_mount: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.store, str) or not _PROVIDER_RE.fullmatch(self.store):
            raise StorageConfigurationError("storage.training.store must name a configured Store")
        if type(self.shard_size_mib) is not int or self.shard_size_mib <= 0:
            raise StorageConfigurationError("storage.training.shard_size_mib must be positive")
        if type(self.require_nas_mount) is not bool:
            raise StorageConfigurationError("storage.training.require_nas_mount must be boolean")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TrainingSampleStorageProfile:
        _reject_unknown(raw, {"store", "shard_size_mib", "require_nas_mount"}, "storage.training")
        store, size = raw.get("store"), raw.get("shard_size_mib", 256)
        if not isinstance(store, str) or not isinstance(size, int):
            raise StorageConfigurationError("invalid storage.training")
        nas = raw.get("require_nas_mount", False)
        if not isinstance(nas, bool):
            raise StorageConfigurationError("storage.training.require_nas_mount must be boolean")
        return cls(store, size, nas)

    def to_dict(self) -> dict[str, object]:
        return {
            "store": self.store,
            "shard_size_mib": self.shard_size_mib,
            "require_nas_mount": self.require_nas_mount,
        }


@dataclass(frozen=True, slots=True)
class TransferStorageProfile:
    """Driver-process OSS transfer, queue, and Dataset lifecycle hard limits."""

    max_concurrent_requests: int = 16
    max_concurrent_upload_requests: int = 8
    max_transfer_workers: int = 16
    max_pending_transfers: int = 32
    multipart_download_threshold_bytes: int = 64 * 1024 * 1024
    download_part_size_bytes: int = 32 * 1024 * 1024
    max_download_parts_per_object: int = 4
    multipart_upload_threshold_bytes: int = 100 * 1024 * 1024
    multipart_upload_threads: int = 4

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise StorageConfigurationError(
                    f"storage.transfer.{name} must be a positive integer"
                )
        if self.max_concurrent_requests > 32:
            raise StorageConfigurationError(
                "storage.transfer.max_concurrent_requests must not exceed 32"
            )
        if self.max_concurrent_upload_requests > self.max_concurrent_requests:
            raise StorageConfigurationError(
                "storage.transfer.max_concurrent_upload_requests must not exceed "
                "max_concurrent_requests"
            )
        if self.max_transfer_workers > 32:
            raise StorageConfigurationError(
                "storage.transfer.max_transfer_workers must not exceed 32"
            )
        if self.max_pending_transfers < self.max_transfer_workers:
            raise StorageConfigurationError(
                "storage.transfer.max_pending_transfers must be at least max_transfer_workers"
            )
        if self.max_download_parts_per_object > self.max_concurrent_requests:
            raise StorageConfigurationError(
                "storage.transfer.max_download_parts_per_object must not exceed "
                "max_concurrent_requests"
            )
        if self.multipart_upload_threads > min(8, self.max_concurrent_upload_requests):
            raise StorageConfigurationError(
                "storage.transfer.multipart_upload_threads must not exceed min(8, "
                "max_concurrent_upload_requests)"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TransferStorageProfile:
        _reject_unknown(raw, _TRANSFER_FIELDS, "storage.transfer")
        defaults = cls()
        values: dict[str, int] = {}
        for name in _TRANSFER_FIELDS:
            value = raw.get(name, getattr(defaults, name))
            if not isinstance(value, int) or isinstance(value, bool):
                raise StorageConfigurationError(
                    f"storage.transfer.{name} must be a positive integer"
                )
            values[name] = value
        return cls(**values)

    def to_dict(self) -> dict[str, int]:
        return {
            "max_concurrent_requests": self.max_concurrent_requests,
            "max_concurrent_upload_requests": self.max_concurrent_upload_requests,
            "max_transfer_workers": self.max_transfer_workers,
            "max_pending_transfers": self.max_pending_transfers,
            "multipart_download_threshold_bytes": self.multipart_download_threshold_bytes,
            "download_part_size_bytes": self.download_part_size_bytes,
            "max_download_parts_per_object": self.max_download_parts_per_object,
            "multipart_upload_threshold_bytes": self.multipart_upload_threshold_bytes,
            "multipart_upload_threads": self.multipart_upload_threads,
        }


@dataclass(frozen=True, slots=True)
class CatalogStorageProfile:
    """Driver-local persistent Catalog storage and hard capacity limit."""

    local_root: Path
    max_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "local_root", _absolute_path(self.local_root, "catalog.local_root")
        )
        _positive_integer(self.max_bytes, "catalog.max_bytes")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CatalogStorageProfile:
        _reject_unknown(raw, _CATALOG_FIELDS, "storage.catalog")
        return cls(
            local_root=_required_path(raw, "local_root", "storage.catalog"),
            max_bytes=_required_positive_integer(raw, "max_bytes", "storage.catalog"),
        )

    def to_dict(self) -> dict[str, object]:
        return {"local_root": str(self.local_root), "max_bytes": self.max_bytes}


class CacheMode(str, Enum):
    RUN_SCOPED = "run_scoped"
    REUSABLE = "reusable"


@dataclass(frozen=True, slots=True)
class CacheStorageProfile:
    """Location and post-Writer lifetime of managed Dataset input copies."""

    local_root: Path
    scope: StorageScope
    mode: CacheMode = CacheMode.RUN_SCOPED
    delete_concurrency: int = 8

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "local_root",
            _absolute_lexical_path(self.local_root, "cache.local_root"),
        )
        if self.scope not in {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}:
            raise StorageConfigurationError("cache.scope must be node_local or cluster_shared")
        if not isinstance(self.mode, CacheMode):
            raise StorageConfigurationError("cache.mode must be run_scoped or reusable")
        _positive_integer(self.delete_concurrency, "cache.delete_concurrency")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CacheStorageProfile:
        old_fields = sorted(_OLD_CACHE_FIELDS.intersection(raw))
        if old_fields:
            raise StorageConfigurationError(
                "storage.cache uses retired ADR 0047 fields "
                f"{old_fields}; remove retired capacity/lease fields and use "
                "delete_concurrency for the current deletion limit"
            )
        _reject_unknown(raw, _CACHE_FIELDS, "storage.cache")
        scope_raw = raw.get("scope")
        if not isinstance(scope_raw, str):
            raise StorageConfigurationError(
                "storage.cache.scope is required and must be node_local or cluster_shared"
            )
        try:
            scope = StorageScope(scope_raw)
        except ValueError as error:
            raise StorageConfigurationError(
                "storage.cache.scope must be node_local or cluster_shared"
            ) from error
        if scope not in {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}:
            raise StorageConfigurationError(
                "storage.cache.scope must be node_local or cluster_shared"
            )
        mode_raw = raw.get("mode", CacheMode.RUN_SCOPED.value)
        try:
            mode = CacheMode(mode_raw)
        except (TypeError, ValueError) as error:
            raise StorageConfigurationError(
                "storage.cache.mode must be run_scoped or reusable"
            ) from error
        return cls(
            local_root=_required_path(raw, "local_root", "storage.cache"),
            scope=scope,
            mode=mode,
            delete_concurrency=_positive_integer_value(
                raw, "delete_concurrency", section="storage.cache", default=8
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete frozen cache policy used by Worker bootstrap."""

        return {
            "local_root": str(self.local_root),
            "scope": self.scope.value,
            "mode": self.mode.value,
            "delete_concurrency": self.delete_concurrency,
        }


@dataclass(frozen=True, slots=True)
class DatasetRoute:
    """Longest-prefix route from Dataset sources to optional publish/cache roots."""

    source_root_uri: str | None = None
    publish_root_uri: str | None = None
    mirror_root_uri: str | None = None

    def __post_init__(self) -> None:
        source = self.source_root_uri
        if source is not None:
            source = _canonical_uri(source, "dataset source_root_uri")
            object.__setattr__(self, "source_root_uri", source)
        if self.publish_root_uri is not None:
            publish = _canonical_uri(
                self.publish_root_uri,
                "dataset publish_root_uri",
                required_backend=StorageBackend.OBJECT,
            )
            object.__setattr__(self, "publish_root_uri", publish)
        if self.mirror_root_uri is not None:
            mirror = _canonical_uri(
                self.mirror_root_uri,
                "dataset mirror_root_uri",
                required_backend=StorageBackend.POSIX,
            )
            if source is not None and urlsplit(source).scheme == "file":
                source_path = Path(unquote(urlsplit(source).path))
                mirror_path = Path(unquote(urlsplit(mirror).path))
                if (
                    source_path == mirror_path
                    or source_path in mirror_path.parents
                    or mirror_path in source_path.parents
                ):
                    raise StorageConfigurationError(
                        "dataset mirror_root_uri must not overlap the local source_root_uri"
                    )
            object.__setattr__(self, "mirror_root_uri", mirror)
        if self.publish_root_uri is None and self.mirror_root_uri is None and source is None:
            raise StorageConfigurationError(
                "dataset route without source_root_uri requires publish_root_uri or mirror_root_uri"
            )

    @property
    def bound_source_root_uri(self) -> str:
        if self.source_root_uri is None:
            raise StorageConfigurationError(
                "dataset route source_root_uri must be bound from Recipe inputs before use"
            )
        return self.source_root_uri

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetRoute:
        _reject_unknown(raw, _DATASET_ROUTE_FIELDS, "storage.datasets[]")
        source = raw.get("source_root_uri")
        publish = raw.get("publish_root_uri")
        mirror = raw.get("mirror_root_uri")
        if source is not None and (not isinstance(source, str) or not source):
            raise StorageConfigurationError(
                "storage.datasets[].source_root_uri must be a non-empty string or null"
            )
        for name, value in (("publish_root_uri", publish), ("mirror_root_uri", mirror)):
            if value is not None and (not isinstance(value, str) or not value):
                raise StorageConfigurationError(
                    f"storage.datasets[].{name} must be a non-empty string or null"
                )
        return cls(
            source,
            publish if isinstance(publish, str) else None,
            mirror if isinstance(mirror, str) else None,
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self.source_root_uri is not None:
            result["source_root_uri"] = self.source_root_uri
        if self.publish_root_uri is not None:
            result["publish_root_uri"] = self.publish_root_uri
        if self.mirror_root_uri is not None:
            result["mirror_root_uri"] = self.mirror_root_uri
        return result


@dataclass(frozen=True, slots=True)
class StorageProfile:
    """Deployment profile containing stores, Dataset routes, and local quotas."""

    stores: Mapping[str, StoreProfile]
    sources: Mapping[str, StoreProfile] = field(default_factory=dict)
    datasets: tuple[DatasetRoute, ...] = ()
    bound_input_roots: tuple[str, ...] = ()
    cache: CacheStorageProfile | None = None
    catalog: CatalogStorageProfile | None = None
    publication: PublicationStorageProfile | None = None
    receipts: ReceiptStorageProfile | None = None
    manifests: ManifestStorageProfile | None = None
    transfer: TransferStorageProfile = field(default_factory=TransferStorageProfile)
    worker_scratch_root: Path | None = None
    training: TrainingSampleStorageProfile | None = None
    discovery_exclude_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.discovery_exclude_paths, tuple) or any(
            not isinstance(uri, str) or not urlsplit(uri).scheme
            for uri in self.discovery_exclude_paths
        ):
            raise StorageConfigurationError(
                "storage.discovery_exclude_paths must contain explicit canonical URIs"
            )
        for uri in self.discovery_exclude_paths:
            if _canonical_dataset_input_uri(uri) != uri:
                raise StorageConfigurationError(
                    f"storage.discovery_exclude_paths URI must be canonical: {uri!r}"
                )
        object.__setattr__(
            self, "discovery_exclude_paths", tuple(sorted(set(self.discovery_exclude_paths)))
        )
        if not isinstance(self.stores, Mapping) or not self.stores:
            raise StorageConfigurationError("storage profile must define at least one named store")
        normalized: dict[str, StoreProfile] = {}
        for name, profile in self.stores.items():
            if not isinstance(name, str) or not _PROVIDER_RE.fullmatch(name):
                raise StorageConfigurationError("store names must match [a-z][a-z0-9_]*")
            if not isinstance(profile, StoreProfile):
                raise StorageConfigurationError("stores must contain StoreProfile values")
            normalized[name] = profile
        normalized_sources: dict[str, StoreProfile] = {}
        for name, profile in self.sources.items():
            if not isinstance(name, str) or not _PROVIDER_RE.fullmatch(name):
                raise StorageConfigurationError("source names must match [a-z][a-z0-9_]*")
            if not isinstance(profile, StoreProfile) or profile.root_uri is None:
                raise StorageConfigurationError(
                    "sources require StoreProfile with explicit root_uri"
                )
            normalized_sources[name] = profile
        roots = [profile.root_uri for profile in normalized_sources.values()]
        if len(roots) != len(set(roots)):
            raise StorageConfigurationError("Dataset source roots must be unique")
        for store_name, store_profile in normalized.items():
            alias = f"store_{store_name}"
            explicit = normalized_sources.get(alias)
            if explicit is not None and explicit.root_uri != store_profile.root_uri:
                raise StorageConfigurationError(
                    f"Dataset source name {alias!r} conflicts with Store {store_name!r}"
                )
        if any(not isinstance(route, DatasetRoute) for route in self.datasets):
            raise StorageConfigurationError("datasets must contain DatasetRoute values")
        if len(self.datasets) > 1 and any(route.source_root_uri is None for route in self.datasets):
            raise StorageConfigurationError(
                "dataset route without source_root_uri must be the only configured route"
            )
        source_roots = [route.source_root_uri for route in self.datasets]
        if len(source_roots) != len(set(source_roots)):
            raise StorageConfigurationError("dataset source_root_uri values must be unique")
        if any(
            not isinstance(root, str) or _canonical_dataset_input_uri(root) != root
            for root in self.bound_input_roots
        ) or len(self.bound_input_roots) != len(set(self.bound_input_roots)):
            raise StorageConfigurationError("bound_input_roots must contain unique canonical URIs")
        if any(
            _uris_overlap(left, right)
            for index, left in enumerate(self.bound_input_roots)
            for right in self.bound_input_roots[index + 1 :]
        ):
            raise StorageConfigurationError("bound_input_roots must not overlap")
        if not isinstance(self.transfer, TransferStorageProfile):
            raise StorageConfigurationError("transfer must be a TransferStorageProfile")
        if self.worker_scratch_root is not None:
            object.__setattr__(
                self,
                "worker_scratch_root",
                _absolute_lexical_path(self.worker_scratch_root, "worker_scratch_root"),
            )
        if self.publication is not None and not isinstance(
            self.publication, PublicationStorageProfile
        ):
            raise StorageConfigurationError("publication must be a PublicationStorageProfile")
        if self.receipts is not None:
            if not isinstance(self.receipts, ReceiptStorageProfile):
                raise StorageConfigurationError("receipts must be a ReceiptStorageProfile")
            try:
                receipt_store = normalized[self.receipts.store]
            except KeyError as error:
                raise StorageConfigurationError(
                    "receipts.store must name a configured Store"
                ) from error
            if receipt_store.root_uri is None:
                raise StorageConfigurationError("receipts.store must define an explicit root_uri")
            allowed_scopes = (
                {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}
                if receipt_store.provider == "posix"
                else {StorageScope.SERVICE_SHARED}
            )
            if receipt_store.scope not in allowed_scopes:
                raise StorageConfigurationError(
                    "receipts.store scope must match its provider and Driver placement"
                )
            _require_object_store_write_prefix(
                receipt_store, route="receipts.store", key="govern/receipt.json"
            )
            if self.publication is not None and self.receipts.store == self.publication.store:
                raise StorageConfigurationError(
                    "receipts.store must be separate from publication.store"
                )
            if self.publication is not None and self.publication.store in normalized:
                publication_store = normalized[self.publication.store]
                if receipt_store.root_uri == publication_store.root_uri:
                    raise StorageConfigurationError(
                        "receipts.store root_uri must differ from publication.store root_uri"
                    )
        if self.training is not None:
            if not isinstance(self.training, TrainingSampleStorageProfile):
                raise StorageConfigurationError("training must be a TrainingSampleStorageProfile")
            sample_store = normalized.get(self.training.store)
            if sample_store is None or sample_store.root_uri is None:
                raise StorageConfigurationError("training.store must define an explicit root_uri")
            if self.training.require_nas_mount and sample_store.provider != "posix":
                raise StorageConfigurationError(
                    "NAS mount constraint requires a POSIX Training store"
                )
            if any(
                other.root_uri == sample_store.root_uri
                for name, other in normalized.items()
                if name != self.training.store
            ):
                raise StorageConfigurationError("training.store root_uri must be unique")
            allowed_scopes = (
                {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}
                if sample_store.provider == "posix"
                else {StorageScope.SERVICE_SHARED}
            )
            if sample_store.scope not in allowed_scopes:
                raise StorageConfigurationError(
                    "training.store scope must match its provider and Driver placement"
                )
            _validate_unified_publication_root(
                sample_store.root_uri,
                datasets=self.datasets,
                bound_input_roots=self.bound_input_roots,
                cache=self.cache,
                worker_scratch_root=self.worker_scratch_root,
                label="Training",
            )
            _require_object_store_write_prefix(
                sample_store,
                route="training.store",
                key="roboflywheel/training_samples/receipt.json",
            )
        if self.manifests is not None:
            if not isinstance(self.manifests, ManifestStorageProfile):
                raise StorageConfigurationError("manifests must be a ManifestStorageProfile")
            try:
                manifest_store = normalized[self.manifests.store]
            except KeyError as error:
                raise StorageConfigurationError(
                    "manifests.store must name a configured Store"
                ) from error
            if manifest_store.root_uri is None:
                raise StorageConfigurationError("manifests.store must define an explicit root_uri")
            allowed_scopes = (
                {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}
                if manifest_store.provider == "posix"
                else {StorageScope.SERVICE_SHARED}
            )
            if manifest_store.scope not in allowed_scopes:
                raise StorageConfigurationError(
                    "manifests.store scope must match its provider and Driver placement"
                )
            _require_object_store_write_prefix(
                manifest_store,
                route="manifests.store",
                key="roboflywheel/manifests/receipt.json",
            )
            for route in (self.receipts, self.publication):
                if route is not None and route.store in normalized:
                    other = normalized[route.store]
                    if (
                        self.manifests.store == route.store
                        or manifest_store.root_uri == other.root_uri
                    ):
                        raise StorageConfigurationError(
                            "manifests.store root_uri must differ from receipts/publication"
                        )
        if self.publication is not None and self.publication.mode is PublicationMode.UNIFIED:
            assert self.publication.store is not None
            try:
                publication_store = normalized[self.publication.store]
            except KeyError as error:
                raise StorageConfigurationError(
                    "publication.store must name a configured Store"
                ) from error
            if publication_store.root_uri is None:
                raise StorageConfigurationError(
                    "publication.store must define an explicit root_uri"
                )
            if publication_store.provider == "posix" and publication_store.scope not in {
                StorageScope.NODE_LOCAL,
                StorageScope.CLUSTER_SHARED,
            }:
                raise StorageConfigurationError(
                    "unified POSIX publication.store must use node_local or cluster_shared scope"
                )
            if publication_store.provider != "posix" and publication_store.scope not in {
                None,
                StorageScope.SERVICE_SHARED,
            }:
                raise StorageConfigurationError(
                    "unified object publication.store must use service_shared scope"
                )
            _validate_unified_publication_root(
                publication_store.root_uri,
                datasets=self.datasets,
                bound_input_roots=self.bound_input_roots,
                cache=self.cache,
                worker_scratch_root=self.worker_scratch_root,
            )
            if urlsplit(publication_store.root_uri).scheme != "file":
                normalized[self.publication.store] = _with_unified_object_write_fence(
                    publication_store
                )
        object.__setattr__(self, "stores", MappingProxyType(normalized))
        object.__setattr__(self, "sources", MappingProxyType(normalized_sources))
        object.__setattr__(
            self,
            "datasets",
            tuple(
                sorted(
                    self.datasets,
                    key=lambda route: len(route.source_root_uri or ""),
                    reverse=True,
                )
            ),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> StorageProfile:
        if not isinstance(raw, Mapping):
            raise StorageConfigurationError("storage profile must be a mapping")
        _reject_unknown(raw, _STORAGE_FIELDS, "storage profile")
        excluded = raw.get("discovery_exclude_paths", [])
        if not isinstance(excluded, list):
            raise StorageConfigurationError("storage.discovery_exclude_paths must be a URI list")
        stores_raw = raw.get("stores")
        if not isinstance(stores_raw, Mapping) or not stores_raw:
            raise StorageConfigurationError("storage profile requires a non-empty stores mapping")
        stores: dict[str, StoreProfile] = {}
        for name, value in stores_raw.items():
            if not isinstance(name, str):
                raise StorageConfigurationError("store names must be strings")
            if not isinstance(value, Mapping):
                raise StorageConfigurationError(f"store {name!r} profile must be a mapping")
            stores[name] = StoreProfile.from_dict(value)
        sources_raw = raw.get("sources", {})
        sources: dict[str, StoreProfile] = {}
        if isinstance(sources_raw, list):
            for value in sources_raw:
                if not isinstance(value, Mapping):
                    raise StorageConfigurationError("storage.sources entries must be mappings")
                source = StoreProfile.from_dict(value)
                if source.root_uri is None:
                    raise StorageConfigurationError("storage.sources entries require root_uri")
                name = "source_" + hashlib.sha256(source.root_uri.encode()).hexdigest()[:16]
                if name in sources:
                    raise StorageConfigurationError("Dataset source roots must be unique")
                sources[name] = source
        elif isinstance(sources_raw, Mapping):
            for name, value in sources_raw.items():
                if not isinstance(name, str) or not isinstance(value, Mapping):
                    raise StorageConfigurationError(
                        "storage.sources entries must be named mappings"
                    )
                sources[name] = StoreProfile.from_dict(value)
        else:
            raise StorageConfigurationError("storage.sources must be a list or mapping")
        datasets_raw = raw.get("datasets", [])
        if not isinstance(datasets_raw, list) or any(
            not isinstance(item, Mapping) for item in datasets_raw
        ):
            raise StorageConfigurationError("storage.datasets must be a list of mappings")
        bound_input_roots = raw.get("bound_input_roots", [])
        if not isinstance(bound_input_roots, list) or any(
            not isinstance(root, str) for root in bound_input_roots
        ):
            raise StorageConfigurationError("storage.bound_input_roots must be a list of URIs")
        cache_raw = raw.get("cache")
        catalog_raw = raw.get("catalog")
        publication_raw = raw.get("publication")
        receipts_raw = raw.get("receipts")
        manifests_raw = raw.get("manifests")
        samples_raw = raw.get("training")
        if samples_raw is not None and not isinstance(samples_raw, Mapping):
            raise StorageConfigurationError("storage.training must be a mapping")
        transfer_raw = raw.get("transfer", {})
        if cache_raw is not None and not isinstance(cache_raw, Mapping):
            raise StorageConfigurationError("storage.cache must be a mapping")
        if catalog_raw is not None and not isinstance(catalog_raw, Mapping):
            raise StorageConfigurationError("storage.catalog must be a mapping")
        if publication_raw is not None and not isinstance(publication_raw, Mapping):
            raise StorageConfigurationError("storage.publication must be a mapping")
        if receipts_raw is not None and not isinstance(receipts_raw, Mapping):
            raise StorageConfigurationError("storage.receipts must be a mapping")
        if manifests_raw is not None and not isinstance(manifests_raw, Mapping):
            raise StorageConfigurationError("storage.manifests must be a mapping")
        if not isinstance(transfer_raw, Mapping):
            raise StorageConfigurationError("storage.transfer must be a mapping")
        return cls(
            stores=stores,
            sources=sources,
            discovery_exclude_paths=tuple(excluded),
            datasets=tuple(DatasetRoute.from_dict(item) for item in datasets_raw),
            bound_input_roots=tuple(bound_input_roots),
            cache=None if cache_raw is None else CacheStorageProfile.from_dict(cache_raw),
            catalog=(None if catalog_raw is None else CatalogStorageProfile.from_dict(catalog_raw)),
            publication=(
                None
                if publication_raw is None
                else PublicationStorageProfile.from_dict(publication_raw)
            ),
            receipts=(
                None if receipts_raw is None else ReceiptStorageProfile.from_dict(receipts_raw)
            ),
            manifests=(
                None if manifests_raw is None else ManifestStorageProfile.from_dict(manifests_raw)
            ),
            training=None
            if samples_raw is None
            else TrainingSampleStorageProfile.from_dict(samples_raw),
            transfer=TransferStorageProfile.from_dict(transfer_raw),
            worker_scratch_root=(
                None
                if raw.get("worker_scratch_root") is None
                else _required_path(raw, "worker_scratch_root", "storage")
            ),
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "stores": {name: profile.to_dict() for name, profile in self.stores.items()},
            "datasets": [route.to_dict() for route in self.datasets],
            "transfer": self.transfer.to_dict(),
        }
        if self.bound_input_roots:
            result["bound_input_roots"] = list(self.bound_input_roots)
        if self.discovery_exclude_paths:
            result["discovery_exclude_paths"] = list(self.discovery_exclude_paths)
        if self.sources:
            result["sources"] = {name: profile.to_dict() for name, profile in self.sources.items()}
        if self.cache is not None:
            result["cache"] = self.cache.to_dict()
        if self.worker_scratch_root is not None:
            result["worker_scratch_root"] = str(self.worker_scratch_root)
        if self.catalog is not None:
            result["catalog"] = self.catalog.to_dict()
        if self.publication is not None:
            result["publication"] = self.publication.to_dict()
        if self.receipts is not None:
            result["receipts"] = self.receipts.to_dict()
        if self.manifests is not None:
            result["manifests"] = self.manifests.to_dict()
        if self.training is not None:
            result["training"] = self.training.to_dict()
        return result


def bind_storage_profile_dataset_inputs(
    profile: StorageProfile,
    dataset_input_uris: Iterable[str],
    source_revisions: Mapping[str, str] | None = None,
) -> StorageProfile:
    """Bind a deployment storage template to Recipe-owned Dataset input URIs."""

    revisions = dict(source_revisions or {})
    sources = dict(profile.sources)
    for root, revision in revisions.items():
        canonical = _canonical_dataset_input_uri(root)
        if canonical != root or not isinstance(revision, str) or not revision.strip():
            raise StorageConfigurationError(
                "source revisions require canonical roots and non-empty refs"
            )
        matches = [name for name, source in sources.items() if source.root_uri == root]
        if len(matches) != 1:
            raise StorageConfigurationError(
                f"source revision root has no unique source binding: {root}"
            )
        name = matches[0]
        sources[name] = replace(
            sources[name], options={**sources[name].options, "revision": revision}
        )
    profile = replace(profile, sources=sources, bound_input_roots=())
    canonical_inputs = tuple(
        sorted({_canonical_dataset_input_uri(uri) for uri in dataset_input_uris})
    )
    for root in revisions:
        if not any(
            input_uri == root or input_uri.startswith(root.rstrip("/") + "/")
            for input_uri in canonical_inputs
        ):
            raise StorageConfigurationError(
                f"source revision root is absent from reader.paths: {root}"
            )
    if profile.sources:
        for input_uri in canonical_inputs:
            if not any(
                input_uri == source.root_uri
                or input_uri.startswith(str(source.root_uri).rstrip("/") + "/")
                for source in profile.sources.values()
            ):
                raise StorageConfigurationError(
                    f"no source StoreProfile contains input root: {input_uri}"
                )
    for index, left in enumerate(canonical_inputs):
        for right in canonical_inputs[index + 1 :]:
            if _uris_overlap(left, right):
                raise StorageConfigurationError(
                    f"dataset input roots overlap: {left!r} and {right!r}"
                )
    unbound = [name for name, store in profile.stores.items() if store.root_uri is None]
    if not canonical_inputs:
        if (
            unbound
            or not profile.datasets
            or any(route.source_root_uri is None for route in profile.datasets)
        ):
            raise StorageConfigurationError(
                "dataset input URIs are required to bind the storage deployment template"
            )
        return profile
    if len(unbound) > 1:
        names = ", ".join(sorted(unbound))
        raise StorageConfigurationError(
            f"dataset inputs cannot bind multiple unbound stores: {names}"
        )

    stores = dict(profile.stores)
    if unbound:
        store_name = unbound[0]
        store = stores[store_name]
        if store.provider == "posix":
            root_uri = _common_posix_uri_root(canonical_inputs, store_name=store_name)
        else:
            expected_scheme = _COMPATIBILITY_PROVIDER_SCHEMES.get(store.provider)
            if expected_scheme is None:
                schemes = {urlsplit(uri).scheme for uri in canonical_inputs}
                if len(schemes) != 1:
                    raise StorageConfigurationError(
                        f"dataset inputs for store {store_name!r} must use one scheme"
                    )
                expected_scheme = next(iter(schemes))
            root_uri = _common_object_uri_root(
                canonical_inputs,
                expected_scheme=expected_scheme,
                store_name=store_name,
            )
        stores[store_name] = replace(store, root_uri=root_uri)

    datasets = profile.datasets
    if len(canonical_inputs) > 1:
        if datasets and datasets[0].source_root_uri is None:
            raise StorageConfigurationError(
                "multi-root inputs require explicit storage.datasets source_root_uri routes"
            )
        if datasets:
            configured_roots = {route.bound_source_root_uri for route in datasets}
            if configured_roots != set(canonical_inputs):
                raise StorageConfigurationError(
                    "multi-root storage.datasets source_root_uri routes must match reader.paths"
                )
        else:
            authorities = {(urlsplit(uri).scheme, urlsplit(uri).netloc) for uri in canonical_inputs}
            if len(authorities) > 1 and not profile.sources:
                raise StorageConfigurationError(
                    "cross-bucket inputs require explicit storage.datasets source_root_uri routes"
                )
            datasets = tuple(DatasetRoute(source_root_uri=uri) for uri in canonical_inputs)
    elif not datasets or datasets[0].source_root_uri is None:
        scheme = urlsplit(canonical_inputs[0]).scheme
        if scheme == "file":
            source_root_uri = _common_posix_uri_root(canonical_inputs, store_name="datasets")
        else:
            source_root_uri = _common_object_uri_root(
                canonical_inputs,
                expected_scheme=scheme,
                store_name="datasets",
            )
        if datasets:
            datasets = (replace(datasets[0], source_root_uri=source_root_uri),)
        else:
            datasets = (DatasetRoute(source_root_uri=source_root_uri),)
    elif len(datasets) > 1:
        input_root = canonical_inputs[0]
        datasets = tuple(
            route for route in datasets if _uris_overlap(route.bound_source_root_uri, input_root)
        )
        if not datasets:
            raise StorageConfigurationError(
                f"dataset input root {input_root!r} has no matching storage.datasets route"
            )
    return replace(
        profile,
        stores=stores,
        datasets=datasets,
        bound_input_roots=canonical_inputs,
    )


def _validate_unified_publication_root(
    publication_root_uri: str,
    *,
    datasets: tuple[DatasetRoute, ...],
    bound_input_roots: tuple[str, ...],
    cache: CacheStorageProfile | None,
    worker_scratch_root: Path | None,
    label: str = "unified publication",
) -> None:
    compared: list[tuple[str, str]] = [("reader input", root) for root in bound_input_roots]
    for route in datasets:
        if route.source_root_uri is not None:
            compared.append(("source_root_uri", route.source_root_uri))
        if route.mirror_root_uri is not None:
            compared.append(("mirror_root_uri", route.mirror_root_uri))
    if cache is not None:
        compared.append(("cache.local_root", cache.local_root.as_uri()))
    if worker_scratch_root is not None:
        compared.append(("worker_scratch_root", worker_scratch_root.as_uri()))
    for name, root_uri in compared:
        if _uris_overlap(publication_root_uri, root_uri):
            raise StorageConfigurationError(f"{label} root must not overlap {name}: {root_uri!r}")


def _with_unified_object_write_fence(profile: StoreProfile) -> StoreProfile:
    options = dict(profile.options)
    mode = options.get("write_prefix_mode")
    prefixes = options.get("write_prefixes")
    expected = ["datasets", "collections", "roboflywheel/operators"]
    if mode is not None and mode != "store_relative":
        raise StorageConfigurationError(
            "unified object publication.store requires write_prefix_mode=store_relative"
        )
    if prefixes is not None:
        if not isinstance(prefixes, list) or any(not isinstance(item, str) for item in prefixes):
            raise StorageConfigurationError(
                "unified object publication.store write_prefixes must be a string list"
            )
        if set(prefixes) != set(expected):
            raise StorageConfigurationError(
                "unified publication write_prefixes must be datasets, collections, "
                "and roboflywheel/operators"
            )
    options["write_prefix_mode"] = "store_relative"
    options["write_prefixes"] = expected
    return replace(profile, options=options)


def _require_object_store_write_prefix(profile: StoreProfile, *, route: str, key: str) -> None:
    if profile.provider != "aliyun_oss":
        return
    options = profile.options
    prefixes = options.get("write_prefixes", ["roboflywheel", "meta/roboflywheel"])
    if (
        options.get("write_prefix_mode", "store_relative") != "store_relative"
        or not isinstance(prefixes, list)
        or not all(isinstance(prefix, str) for prefix in prefixes)
        or not any(
            key == prefix.rstrip("/") or key.startswith(prefix.rstrip("/") + "/")
            for prefix in prefixes
        )
    ):
        raise StorageConfigurationError(f"{route} OSS write_prefixes must permit {key!r}")


def _uris_overlap(left_uri: str, right_uri: str) -> bool:
    left = urlsplit(left_uri)
    right = urlsplit(right_uri)
    if (left.scheme, left.hostname) != (right.scheme, right.hostname):
        return False
    if left.scheme == "file":
        left_path = Path(unquote(left.path))
        right_path = Path(unquote(right.path))
        return _paths_overlap(left_path, right_path)
    left_parts = tuple(part for part in unquote(left.path).split("/") if part)
    right_parts = tuple(part for part in unquote(right.path).split("/") if part)
    return (
        left_parts[: len(right_parts)] == right_parts
        or right_parts[: len(left_parts)] == left_parts
    )


def _paths_overlap(left: Path, right: Path) -> bool:
    try:
        left.relative_to(right)
        return True
    except ValueError:
        pass
    try:
        right.relative_to(left)
        return True
    except ValueError:
        return False


def _canonical_dataset_input_uri(uri: str) -> str:
    if not isinstance(uri, str) or not uri:
        raise StorageConfigurationError("dataset input URI must be a non-empty string")
    scheme = urlsplit(uri).scheme
    if not scheme:
        return Path(uri).expanduser().resolve(strict=False).as_uri()
    backend = StorageBackend.POSIX if scheme == "file" else StorageBackend.OBJECT
    try:
        return canonicalize_uri(uri, backend=backend)
    except ValueError as error:
        raise StorageConfigurationError(f"invalid dataset input URI: {error}") from error


def _common_posix_uri_root(uris: tuple[str, ...], *, store_name: str) -> str:
    parsed = [urlsplit(uri) for uri in uris]
    if any(item.scheme != "file" for item in parsed):
        raise StorageConfigurationError(
            f"dataset inputs for store {store_name!r} must use filesystem paths or file://"
        )
    path_parts = [tuple(part for part in unquote(item.path).split("/") if part) for item in parsed]
    common: list[str] = []
    for parts in zip(*path_parts, strict=False):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    if not common:
        return Path("/").as_uri()
    return Path("/", *common).as_uri()


def _common_object_uri_root(
    uris: tuple[str, ...],
    *,
    expected_scheme: str,
    store_name: str,
) -> str:
    parsed = [urlsplit(uri) for uri in uris]
    authorities = {(item.scheme, item.hostname) for item in parsed}
    if len(authorities) != 1:
        raise StorageConfigurationError(
            f"dataset inputs for store {store_name!r} must use one scheme and bucket"
        )
    scheme, bucket = next(iter(authorities))
    if scheme != expected_scheme:
        raise StorageConfigurationError(
            f"dataset inputs for store {store_name!r} must use {expected_scheme}://"
        )
    path_parts = [tuple(part for part in unquote(item.path).split("/") if part) for item in parsed]
    common: list[str] = []
    for parts in zip(*path_parts, strict=False):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    root = f"{scheme}://{bucket}/" + "/".join(common)
    return canonicalize_uri(root, backend=StorageBackend.OBJECT)


def _reject_unknown(raw: Mapping[str, object], allowed: set[str], section: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise StorageConfigurationError(f"{section} has unknown fields: {', '.join(unknown)}")


def _absolute_lexical_path(value: object, name: str) -> Path:
    """Normalize an absolute path without erasing a symlink at the configured root."""

    path = value if isinstance(value, Path) else Path(value) if isinstance(value, str) else None
    if path is None or not path.is_absolute():
        raise StorageConfigurationError(f"{name} must be an absolute path")
    return path.expanduser().absolute()


def _absolute_path(value: object, name: str) -> Path:
    path = value if isinstance(value, Path) else Path(value) if isinstance(value, str) else None
    if path is None or not path.is_absolute():
        raise StorageConfigurationError(f"{name} must be an absolute path")
    return path.expanduser().resolve(strict=False)


def _required_path(raw: Mapping[str, object], name: str, section: str) -> Path:
    if name not in raw:
        raise StorageConfigurationError(f"{section}.{name} is required")
    return _absolute_path(raw[name], f"{section}.{name}")


def _positive_integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise StorageConfigurationError(f"{name} must be a positive integer")
    return value


def _required_positive_integer(raw: Mapping[str, object], name: str, section: str) -> int:
    if name not in raw:
        raise StorageConfigurationError(f"{section}.{name} is required")
    return _positive_integer(raw[name], f"{section}.{name}")


def _positive_integer_value(
    raw: Mapping[str, object], name: str, *, default: int, section: str
) -> int:
    return _positive_integer(raw.get(name, default), f"{section}.{name}")


def _number(raw: Mapping[str, object], name: str, *, default: float) -> float:
    value = raw.get(name, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise StorageConfigurationError(f"storage.cache.{name} must be a number")
    return float(value)


def _canonical_uri(
    value: object,
    name: str,
    *,
    required_backend: StorageBackend | None = None,
) -> str:
    if not isinstance(value, str) or not value:
        raise StorageConfigurationError(f"{name} must be a non-empty URI")
    scheme = urlsplit(value).scheme
    backend = StorageBackend.POSIX if scheme == "file" else StorageBackend.OBJECT
    if required_backend is not None and backend is not required_backend:
        raise StorageConfigurationError(f"{name} uses the wrong storage backend")
    try:
        canonical = canonicalize_uri(value, backend=backend)
    except ValueError as error:
        raise StorageConfigurationError(f"invalid {name}: {error}") from error
    if canonical != value:
        raise StorageConfigurationError(f"{name} must be canonical: expected {canonical!r}")
    return canonical


def load_storage_profile(path: str | Path) -> StorageProfile:
    """Load the ``storage`` section of a deployment YAML file."""

    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise StorageConfigurationError(
            f"cannot load storage profile from {config_path}: {error}"
        ) from error
    if not isinstance(raw, Mapping):
        raise StorageConfigurationError("deployment configuration must be a mapping")
    storage_raw = raw.get("storage", raw)
    if not isinstance(storage_raw, Mapping):
        raise StorageConfigurationError("deployment storage section must be a mapping")
    return StorageProfile.from_dict(storage_raw)
