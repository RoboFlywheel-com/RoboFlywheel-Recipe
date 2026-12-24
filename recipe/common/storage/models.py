"""Backend-independent storage identities and locations."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from urllib.parse import quote, unquote, urlsplit

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OBJECT_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")
_URI_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*$")


class StorageBackend(str, Enum):
    """Physical access primitive used by a store."""

    POSIX = "posix"
    OBJECT = "object"


class StorageScope(str, Enum):
    """Deployment visibility supplied by the environment profile."""

    NODE_LOCAL = "node_local"
    CLUSTER_SHARED = "cluster_shared"
    SERVICE_SHARED = "service_shared"


class StorageRole(str, Enum):
    """Logical durability and lifecycle role of a stored object."""

    SCRATCH = "scratch"
    CHECKPOINT = "checkpoint"
    RUN_METADATA = "run_metadata"
    SNAPSHOT = "snapshot"
    ARTIFACT = "artifact"
    EXPORT = "export"
    GOVERNANCE = "governance"
    GOVERN_RECEIPT = "govern_receipt"
    TRAINING_MANIFEST = "training_manifest"
    RELEASE_CATALOG = "release_catalog"


class ArtifactState(str, Enum):
    """Strength of the persisted artifact identity."""

    PRESENT_UNVERIFIED = "present_unverified"
    COMMITTED = "committed"
    VERIFIED = "verified"


class VerificationLevel(str, Enum):
    """Amount of I/O used to verify an artifact.

    ``IDENTITY`` uses the strongest identity available without downloading an
    object solely for verification. POSIX stores therefore hash file content,
    while object stores may trust provider metadata written at commit time.
    ``CONTENT`` always streams and hashes the full payload.
    """

    EXISTENCE = "existence"
    IDENTITY = "identity"
    CONTENT = "content"


class VerificationStatus(str, Enum):
    """Structured outcome category independent of the requested level."""

    MISSING = "missing"
    PRESENT_UNVERIFIED = "present_unverified"
    VERIFIED = "verified"
    CONFLICT = "conflict"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class ByteRange:
    """Half-open byte range ``[start, end)``."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or isinstance(self.start, bool) or self.start < 0:
            raise ValueError("byte range start must be a non-negative integer")
        if not isinstance(self.end, int) or isinstance(self.end, bool) or self.end <= self.start:
            raise ValueError("byte range end must be an integer greater than start")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    """Strong byte identity used by immutable commit operations."""

    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_size(self.size_bytes)
        _validate_sha256(self.sha256)

    def to_dict(self) -> dict[str, object]:
        return {"sha256": self.sha256, "size_bytes": self.size_bytes}


@dataclass(frozen=True, slots=True)
class ProducerIdentity:
    """Stable producer coordinates attached to a committed artifact."""

    run_id: str
    stage_name: str
    task_id: str | None = None
    attempt_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.run_id, "run_id")
        _require_non_empty(self.stage_name, "stage_name")
        if self.task_id is not None:
            _require_non_empty(self.task_id, "task_id")
        if self.attempt_id is not None:
            _require_non_empty(self.attempt_id, "attempt_id")

    def to_dict(self) -> dict[str, str]:
        result = {"run_id": self.run_id, "stage_name": self.stage_name}
        if self.task_id is not None:
            result["task_id"] = self.task_id
        if self.attempt_id is not None:
            result["attempt_id"] = self.attempt_id
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ProducerIdentity:
        return cls(
            run_id=_require_string_field(raw, "run_id"),
            stage_name=_require_string_field(raw, "stage_name"),
            task_id=_optional_string_field(raw, "task_id"),
            attempt_id=_optional_string_field(raw, "attempt_id"),
        )


@dataclass(frozen=True, slots=True)
class StorageLocation:
    """Canonical URI plus explicit deployment semantics."""

    uri: str
    backend: StorageBackend
    scope: StorageScope
    role: StorageRole

    def __post_init__(self) -> None:
        if not isinstance(self.backend, StorageBackend):
            raise TypeError("backend must be a StorageBackend")
        if not isinstance(self.scope, StorageScope):
            raise TypeError("scope must be a StorageScope")
        if not isinstance(self.role, StorageRole):
            raise TypeError("role must be a StorageRole")
        canonical = canonicalize_uri(self.uri, backend=self.backend)
        if canonical != self.uri:
            raise ValueError(f"storage URI is not canonical: expected {canonical!r}")
        if self.backend is StorageBackend.POSIX and self.scope is StorageScope.SERVICE_SHARED:
            raise ValueError("POSIX locations cannot use service_shared scope")
        if self.backend is StorageBackend.OBJECT and self.scope is not StorageScope.SERVICE_SHARED:
            raise ValueError("object locations must use service_shared scope")

    def to_dict(self) -> dict[str, str]:
        return {
            "backend": self.backend.value,
            "role": self.role.value,
            "scope": self.scope.value,
            "uri": self.uri,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> StorageLocation:
        try:
            return cls(
                uri=_require_string_field(raw, "uri"),
                backend=StorageBackend(_require_string_field(raw, "backend")),
                scope=StorageScope(_require_string_field(raw, "scope")),
                role=StorageRole(_require_string_field(raw, "role")),
            )
        except ValueError as error:
            raise ValueError(f"invalid storage location: {error}") from error


@dataclass(frozen=True, slots=True)
class ObjectStat:
    """Metadata returned by an exact-key lookup."""

    location: StorageLocation
    size_bytes: int
    version: str
    sha256: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def matches_version(self, expected: str) -> bool:
        """Compare file versions without treating a client's device number as durable."""
        if self.version == expected:
            return True
        if (
            self.location.backend is not StorageBackend.POSIX
            or self.location.scope is not StorageScope.CLUSTER_SHARED
        ):
            return False
        observed_parts, expected_parts = self.version.split(":"), expected.split(":")
        if any(
            len(parts) != 4 or any(re.fullmatch(r"[0-9a-f]+", part) is None for part in parts)
            for parts in (observed_parts, expected_parts)
        ):
            return False
        # The Store root/mount establishes the filesystem; inode/size/mtime establish
        # its file version. CONTENT verification still checks the complete SHA256.
        return observed_parts[1:] == expected_parts[1:]

    def __post_init__(self) -> None:
        _validate_size(self.size_bytes)
        _require_non_empty(self.version, "version")
        if self.sha256 is not None:
            _validate_sha256(self.sha256)
        normalized: dict[str, str] = {}
        for key, value in self.metadata.items():
            _require_non_empty(key, "metadata key")
            if not isinstance(value, str):
                raise TypeError("metadata values must be strings")
            normalized[key.lower()] = value
        object.__setattr__(self, "metadata", MappingProxyType(normalized))


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Persistable reference to an exact immutable artifact key."""

    location: StorageLocation
    kind: str
    size_bytes: int
    state: ArtifactState
    sha256: str | None = None
    version: str | None = None
    producer: ProducerIdentity | None = None
    source_identity: ArtifactIdentity | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.kind, "kind")
        _validate_size(self.size_bytes)
        if not isinstance(self.state, ArtifactState):
            raise TypeError("state must be an ArtifactState")
        if self.sha256 is not None:
            _validate_sha256(self.sha256)
        if self.state is not ArtifactState.PRESENT_UNVERIFIED and self.sha256 is None:
            raise ValueError("committed and verified artifacts require sha256")
        if self.version is not None:
            _require_non_empty(self.version, "version")

    @property
    def identity(self) -> ArtifactIdentity | None:
        if self.sha256 is None:
            return None
        return ArtifactIdentity(size_bytes=self.size_bytes, sha256=self.sha256)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "kind": self.kind,
            "location": self.location.to_dict(),
            "size_bytes": self.size_bytes,
            "state": self.state.value,
        }
        if self.sha256 is not None:
            result["sha256"] = self.sha256
        if self.version is not None:
            result["version"] = self.version
        if self.producer is not None:
            result["producer"] = self.producer.to_dict()
        if self.source_identity is not None:
            result["source_identity"] = self.source_identity.to_dict()
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ArtifactRef:
        location_raw = raw.get("location")
        if not isinstance(location_raw, Mapping):
            raise ValueError("artifact ref location must be a mapping")
        producer_raw = raw.get("producer")
        source_raw = raw.get("source_identity")
        producer = None
        if producer_raw is not None:
            if not isinstance(producer_raw, Mapping):
                raise ValueError("artifact ref producer must be a mapping")
            producer = ProducerIdentity.from_dict(producer_raw)
        source_identity = None
        if source_raw is not None:
            if not isinstance(source_raw, Mapping):
                raise ValueError("artifact ref source_identity must be a mapping")
            source_identity = ArtifactIdentity(
                size_bytes=_require_integer_field(source_raw, "size_bytes"),
                sha256=_require_string_field(source_raw, "sha256"),
            )
        try:
            return cls(
                location=StorageLocation.from_dict(location_raw),
                kind=_require_string_field(raw, "kind"),
                size_bytes=_require_integer_field(raw, "size_bytes"),
                state=ArtifactState(_require_string_field(raw, "state")),
                sha256=_optional_string_field(raw, "sha256"),
                version=_optional_string_field(raw, "version"),
                producer=producer,
                source_identity=source_identity,
            )
        except ValueError as error:
            raise ValueError(f"invalid artifact ref: {error}") from error


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Result of verifying one persisted reference."""

    valid: bool
    level: VerificationLevel
    status: VerificationStatus
    observed: ObjectStat | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.level, VerificationLevel):
            raise TypeError("level must be a VerificationLevel")
        if not isinstance(self.status, VerificationStatus):
            raise TypeError("status must be a VerificationStatus")
        if self.valid and self.status not in {
            VerificationStatus.PRESENT_UNVERIFIED,
            VerificationStatus.VERIFIED,
        }:
            raise ValueError("successful verification has an invalid status")


@dataclass(frozen=True, slots=True)
class ControlRecord:
    """Small control-record payload and its CAS token."""

    payload: bytes
    version: str

    def __post_init__(self) -> None:
        _require_non_empty(self.version, "version")


def canonicalize_uri(uri: str, *, backend: StorageBackend) -> str:
    """Return the canonical persistent URI for one backend."""

    _require_non_empty(uri, "uri")
    parsed = urlsplit(uri)
    if parsed.query or parsed.fragment:
        raise ValueError("storage URI must not contain query or fragment data")
    if backend is StorageBackend.POSIX:
        if parsed.scheme != "file" or parsed.netloc not in {"", "localhost"}:
            raise ValueError("POSIX storage URI must use local file:// syntax")
        decoded = unquote(parsed.path)
        path = Path(decoded)
        if not path.is_absolute():
            raise ValueError("POSIX storage URI must contain an absolute path")
        return path.resolve(strict=False).as_uri()
    if _URI_SCHEME_RE.fullmatch(parsed.scheme) is None or parsed.scheme == "file":
        raise ValueError("object storage URI must use a hierarchical non-file scheme")
    if parsed.username or parsed.password or parsed.port:
        raise ValueError("object storage URI must not contain credentials or ports")
    bucket = parsed.hostname or ""
    if not _OBJECT_BUCKET_RE.fullmatch(bucket):
        raise ValueError("object storage URI contains an invalid bucket name")
    # Trailing slashes carry no meaning for root-style URIs; canonical form drops them.
    key = unquote(parsed.path.lstrip("/")).rstrip("/")
    if not key:
        return f"{parsed.scheme}://{bucket}/"
    if "\\" in key:
        raise ValueError("object storage key must not contain backslashes")
    normalized = PurePosixPath(key)
    if normalized.is_absolute() or any(part in {"", ".", ".."} for part in normalized.parts):
        raise ValueError("object storage key must be a normalized relative POSIX path")
    normalized_key = normalized.as_posix()
    if normalized_key != key:
        raise ValueError("object storage key must be a normalized relative POSIX path")
    return f"{parsed.scheme}://{bucket}/{quote(normalized_key, safe='/-._~')}"


def validate_relative_key(key: str) -> str:
    """Validate a store-relative key without backend-specific assumptions."""

    _require_non_empty(key, "key")
    if "\\" in key:
        raise ValueError("storage key must not contain backslashes")
    path = PurePosixPath(key)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("storage key must be a normalized relative POSIX path")
    normalized = path.as_posix()
    if normalized != key:
        raise ValueError("storage key must be a normalized relative POSIX path")
    return normalized


def _validate_size(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("size_bytes must be a non-negative integer")


def _validate_sha256(value: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError("sha256 must be a lowercase 64-character hexadecimal digest")


def _require_non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_string_field(raw: Mapping[str, object], name: str) -> str:
    try:
        value = raw[name]
    except KeyError as error:
        raise ValueError(f"missing field {name!r}") from error
    if not isinstance(value, str):
        raise ValueError(f"field {name!r} must be a string")
    return value


def _optional_string_field(raw: Mapping[str, object], name: str) -> str | None:
    value = raw.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"field {name!r} must be a string or null")
    return value


def _require_integer_field(raw: Mapping[str, object], name: str) -> int:
    try:
        value = raw[name]
    except KeyError as error:
        raise ValueError(f"missing field {name!r}") from error
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"field {name!r} must be an integer")
    return value
