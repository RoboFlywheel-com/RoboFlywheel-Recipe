"""Provider-neutral object ArtifactStore and transport contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable
from urllib.parse import quote, unquote, urlsplit

from recipe.common.storage._io import compute_file_identity, compute_stream_identity
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.errors import (
    ArtifactConflictError,
    ControlRecordConflictError,
    InvalidStorageLocationError,
    RetryableStorageError,
    StorageError,
    StorageNotFoundError,
    StoragePermissionError,
    StoragePreconditionFailedError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.models import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactState,
    ByteRange,
    ControlRecord,
    ObjectStat,
    ProducerIdentity,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
    VerificationLevel,
    VerificationResult,
    VerificationStatus,
    canonicalize_uri,
    validate_relative_key,
)
from recipe.common.storage.transfer import TransferBudget


@dataclass(frozen=True, slots=True)
class ObjectStoreCapabilities:
    """Provider primitives whose absence changes durable semantics."""

    multipart_upload: bool
    conditional_create: bool
    conditional_replace: bool
    server_side_copy: bool
    content_version: bool = False


@dataclass(frozen=True, slots=True)
class ObjectInfo:
    """Normalized exact-key metadata returned by an object-storage transport."""

    size_bytes: int
    etag: str
    metadata: Mapping[str, str]


@runtime_checkable
class AtomicControlObjectReader(Protocol):
    """Return complete control bytes and their version from one object response."""

    def read_control_object(self, *, bucket: str, key: str) -> ControlRecord: ...


class ObjectTransport(Protocol):
    """Narrow provider boundary implemented by provider SDK adapters and test fakes."""

    @property
    def capabilities(self) -> ObjectStoreCapabilities: ...

    def head_object(self, *, bucket: str, key: str) -> ObjectInfo: ...

    def list_common_prefixes(
        self,
        *,
        bucket: str,
        key_prefix: str,
        delimiter: str,
    ) -> tuple[str, ...]: ...

    def open_object(
        self,
        *,
        bucket: str,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None = None,
    ) -> BinaryIO: ...

    def upload_file(
        self,
        *,
        bucket: str,
        key: str,
        local_path: Path,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str: ...

    def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
        expected_etag: str | None,
    ) -> str: ...

    def copy_object(
        self,
        *,
        source_bucket: str,
        source_key: str,
        target_bucket: str,
        target_key: str,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str: ...

    def delete_object(self, *, bucket: str, key: str) -> None: ...

    def probe_multipart(self, *, bucket: str, key: str, payload: bytes) -> None: ...


class ObjectArtifactStore(ArtifactStore):
    """Immutable object store rooted at one object-storage bucket prefix."""

    def __init__(
        self,
        root_uri: str,
        *,
        transport: ObjectTransport,
        scheme: str | None = None,
    ) -> None:
        try:
            canonical = canonicalize_uri(root_uri, backend=StorageBackend.OBJECT)
        except ValueError as error:
            raise InvalidStorageLocationError(str(error)) from error
        if canonical != root_uri:
            raise InvalidStorageLocationError(
                f"object-store root URI must be canonical: expected {canonical!r}"
            )
        parsed = urlsplit(canonical)
        if scheme is not None and parsed.scheme != scheme:
            raise InvalidStorageLocationError(
                f"object-store provider requires {scheme}://, got {parsed.scheme}://"
            )
        self._scheme = parsed.scheme
        self._bucket = parsed.hostname or ""
        self._prefix = unquote(parsed.path.lstrip("/")).rstrip("/")
        self._root_uri = canonical
        self._transport = transport

    @property
    def output_capabilities(self) -> frozenset[StoreCapability]:
        capabilities = {
            StoreCapability.READ_WRITE,
            StoreCapability.CROSS_NODE_VISIBILITY,
            StoreCapability.ATOMIC_REPLACE,
            StoreCapability.EXACT_KEY_DELETE,
            StoreCapability.READBACK_VERIFY,
        }
        if self.capabilities.content_version:
            capabilities.add(StoreCapability.CONTENT_VERSION)
        if self.capabilities.conditional_create and self.capabilities.conditional_replace:
            capabilities.add(StoreCapability.COMPARE_AND_SWAP)
        return frozenset(capabilities)

    @property
    def backend(self) -> StorageBackend:
        return StorageBackend.OBJECT

    @property
    def scope(self) -> StorageScope:
        return StorageScope.SERVICE_SHARED

    @property
    def root_uri(self) -> str:
        return self._root_uri

    @property
    def capabilities(self) -> ObjectStoreCapabilities:
        return self._transport.capabilities

    @property
    def transfer_budget(self) -> TransferBudget | None:
        """Return the shared run budget when the provider exposes one."""

        budget = getattr(self._transport, "transfer_budget", None)
        return budget if isinstance(budget, TransferBudget) else None

    def close(self, *, wait: bool = True) -> None:
        """Release resources owned by the provider transport, if any."""

        close = getattr(self._transport, "close", None)
        if close is not None:
            close(wait=wait)

    def resolve(self, key: str, *, role: StorageRole) -> StorageLocation:
        normalized = validate_relative_key(key)
        full_key = f"{self._prefix}/{normalized}" if self._prefix else normalized
        uri = canonicalize_uri(
            f"{self._scheme}://{self._bucket}/{quote(full_key, safe='/')}",
            backend=self.backend,
        )
        return StorageLocation(
            uri=uri,
            backend=self.backend,
            scope=self.scope,
            role=role,
        )

    def parse_location(self, uri: str, *, role: StorageRole) -> StorageLocation:
        try:
            canonical = canonicalize_uri(uri, backend=self.backend)
            location = StorageLocation(
                uri=canonical,
                backend=self.backend,
                scope=self.scope,
                role=role,
            )
            self._coordinates(location)
        except (TypeError, ValueError) as error:
            raise InvalidStorageLocationError(str(error)) from error
        if canonical != uri:
            raise InvalidStorageLocationError(
                f"object-store location must be canonical: expected {canonical!r}"
            )
        return location

    def list_child_prefixes(self, prefix: str = "") -> tuple[str, ...]:
        """List immediate child prefixes below one store-relative object prefix."""

        normalized = "" if not prefix else validate_relative_key(prefix.rstrip("/"))
        full_prefix = self._prefix
        if normalized:
            full_prefix = f"{full_prefix}/{normalized}" if full_prefix else normalized
        key_prefix = f"{full_prefix}/" if full_prefix else ""
        raw_prefixes = self._transport.list_common_prefixes(
            bucket=self._bucket,
            key_prefix=key_prefix,
            delimiter="/",
        )
        children: list[str] = []
        for raw_prefix in raw_prefixes:
            if not raw_prefix.startswith(key_prefix) or not raw_prefix.endswith("/"):
                raise StorageError(
                    "object transport returned a common prefix outside the requested root: "
                    f"requested={key_prefix!r}, observed={raw_prefix!r}"
                )
            child_name = raw_prefix[len(key_prefix) : -1]
            if not child_name or "/" in child_name:
                raise StorageError(
                    "object transport returned a non-immediate common prefix: "
                    f"requested={key_prefix!r}, observed={raw_prefix!r}"
                )
            relative = f"{normalized}/{child_name}" if normalized else child_name
            children.append(validate_relative_key(relative))
        return tuple(sorted(set(children)))

    def stat(self, location: StorageLocation) -> ObjectStat:
        bucket, key = self._coordinates(location)
        info = self._transport.head_object(bucket=bucket, key=key)
        metadata = {name.lower(): value for name, value in info.metadata.items()}
        return ObjectStat(
            location=location,
            size_bytes=info.size_bytes,
            version=info.etag,
            sha256=metadata.get("sha256"),
            metadata=metadata,
        )

    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        bucket, key = self._coordinates(location)
        return self._transport.open_object(
            bucket=bucket,
            key=key,
            byte_range=byte_range,
            expected_version=expected_version,
        )

    def commit_file(
        self,
        local_path: str | Path,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str = "file",
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        self._validate_write_target(target)
        source = Path(local_path)
        if compute_file_identity(source) != expected_identity:
            raise ArtifactConflictError(
                f"local source identity does not match expected identity for {target.uri}"
            )
        existing = self._stat_if_present(target)
        if existing is not None:
            return self._verify_existing_commit(
                target,
                existing,
                expected_identity,
                kind=kind,
                producer=producer,
            )
        if not self.capabilities.conditional_create:
            raise UnsupportedStorageCapabilityError(
                "object-storage transport does not support atomic create-if-absent"
            )
        bucket, key = self._coordinates(target)
        metadata = self._artifact_metadata(expected_identity, kind=kind, producer=producer)
        try:
            self._transport.upload_file(
                bucket=bucket,
                key=key,
                local_path=source,
                metadata=metadata,
                forbid_overwrite=True,
            )
        except StoragePreconditionFailedError:
            existing = self.stat(target)
            return self._verify_existing_commit(
                target,
                existing,
                expected_identity,
                kind=kind,
                producer=producer,
            )
        observed = self.stat(target)
        return self._verify_existing_commit(
            target,
            observed,
            expected_identity,
            kind=kind,
            producer=producer,
        )

    def replace_file(
        self,
        local_path: str | Path,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str = "file",
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        self._validate_write_target(target)
        source = Path(local_path)
        if compute_file_identity(source) != expected_identity:
            raise ArtifactConflictError(
                f"local source identity does not match expected identity for {target.uri}"
            )
        existing = self._stat_if_present(target)
        if (
            existing is not None
            and existing.size_bytes == expected_identity.size_bytes
            and existing.sha256 == expected_identity.sha256
        ):
            return self._verify_existing_commit(
                target,
                existing,
                expected_identity,
                kind=kind,
                producer=producer,
            )
        bucket, key = self._coordinates(target)
        metadata = self._artifact_metadata(expected_identity, kind=kind, producer=producer)
        self._transport.upload_file(
            bucket=bucket,
            key=key,
            local_path=source,
            metadata=metadata,
            forbid_overwrite=False,
        )
        return self._verify_existing_commit(
            target,
            self.stat(target),
            expected_identity,
            kind=kind,
            producer=producer,
        )

    def copy_committed(
        self,
        source_ref: ArtifactRef,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str | None = None,
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        self._validate_write_target(target)
        if source_ref.identity != expected_identity:
            raise ArtifactConflictError("source ArtifactRef does not match expected copy identity")
        if source_ref.location.backend is not StorageBackend.OBJECT:
            raise UnsupportedStorageCapabilityError(
                "server-side copy requires a source ArtifactRef from the same object provider"
            )
        if not self.capabilities.server_side_copy:
            raise UnsupportedStorageCapabilityError("object-store server-side copy is unavailable")
        if not self.capabilities.conditional_create:
            raise UnsupportedStorageCapabilityError(
                "object-storage transport does not support atomic create-if-absent"
            )
        existing = self._stat_if_present(target)
        copy_kind = kind or source_ref.kind
        if existing is not None:
            return self._verify_existing_commit(
                target,
                existing,
                expected_identity,
                kind=copy_kind,
                producer=producer,
                source_identity=expected_identity,
            )
        source_bucket, source_key = self._object_coordinates(source_ref.location)
        target_bucket, target_key = self._coordinates(target)
        metadata = self._artifact_metadata(expected_identity, kind=copy_kind, producer=producer)
        with suppress(StoragePreconditionFailedError):
            self._transport.copy_object(
                source_bucket=source_bucket,
                source_key=source_key,
                target_bucket=target_bucket,
                target_key=target_key,
                metadata=metadata,
                forbid_overwrite=True,
            )
        observed = self.stat(target)
        return self._verify_existing_commit(
            target,
            observed,
            expected_identity,
            kind=copy_kind,
            producer=producer,
            source_identity=expected_identity,
        )

    def verify(
        self,
        ref: ArtifactRef,
        *,
        level: VerificationLevel = VerificationLevel.IDENTITY,
    ) -> VerificationResult:
        try:
            observed = self.stat(ref.location)
        except StorageNotFoundError as error:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.MISSING,
                message=str(error),
            )
        except (RetryableStorageError, StoragePermissionError) as error:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.UNAVAILABLE,
                message=str(error),
            )
        if observed.size_bytes != ref.size_bytes:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.CONFLICT,
                observed=observed,
                message="artifact size does not match its persisted reference",
            )
        if ref.version is not None and observed.version != ref.version:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.CONFLICT,
                observed=observed,
                message="object-store version does not match its persisted reference",
            )
        if level is VerificationLevel.EXISTENCE:
            return VerificationResult(
                valid=True,
                level=level,
                status=VerificationStatus.PRESENT_UNVERIFIED,
                observed=observed,
            )
        expected = ref.identity
        if expected is None:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.PRESENT_UNVERIFIED,
                observed=observed,
                message="artifact has no strong identity",
            )
        if observed.sha256 != expected.sha256:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.CONFLICT,
                observed=observed,
                message="object-store checksum metadata does not match its persisted reference",
            )
        if level is VerificationLevel.CONTENT:
            try:
                with self.open_reader(
                    ref.location,
                    expected_version=ref.version,
                ) as stream:
                    content_identity = compute_stream_identity(stream)
            except StoragePreconditionFailedError:
                return VerificationResult(
                    valid=False,
                    level=level,
                    status=VerificationStatus.CONFLICT,
                    observed=observed,
                    message="object-store version changed during content verification",
                )
            if content_identity != expected:
                return VerificationResult(
                    valid=False,
                    level=level,
                    status=VerificationStatus.CONFLICT,
                    observed=observed,
                    message="object-store content identity does not match its persisted reference",
                )
        return VerificationResult(
            valid=True,
            level=level,
            status=VerificationStatus.VERIFIED,
            observed=observed,
        )

    def read_control_record(self, target: StorageLocation) -> ControlRecord:
        if isinstance(self._transport, AtomicControlObjectReader):
            bucket, key = self._coordinates(target)
            return self._transport.read_control_object(bucket=bucket, key=key)
        observed = self.stat(target)
        with self.open_reader(target, expected_version=observed.version) as stream:
            payload = stream.read()
        return ControlRecord(payload=payload, version=observed.version)

    def write_control_record(
        self,
        target: StorageLocation,
        payload: bytes,
        *,
        expected_version: str | None = None,
    ) -> str:
        self._validate_write_target(target)
        if not isinstance(payload, bytes):
            raise TypeError("control-record payload must be bytes")
        if expected_version is None and not self.capabilities.conditional_create:
            raise UnsupportedStorageCapabilityError(
                "object-storage transport does not support atomic control-record creation"
            )
        if expected_version is not None and not self.capabilities.conditional_replace:
            raise UnsupportedStorageCapabilityError(
                "object-storage transport does not support conditional control-record replacement"
            )
        bucket, key = self._coordinates(target)
        try:
            self._transport.put_bytes(
                bucket=bucket,
                key=key,
                payload=payload,
                metadata={"record-type": "control"},
                forbid_overwrite=expected_version is None,
                expected_etag=expected_version,
            )
        except StoragePreconditionFailedError as error:
            raise ControlRecordConflictError(
                f"control-record version changed for {target.uri}"
            ) from error
        observed = self.stat(target)
        return observed.version

    def probe_multipart(self, target: StorageLocation, payload: bytes) -> None:
        """Exercise provider multipart complete/abort below an exact probe key."""

        self._validate_write_target(target)
        if not self.capabilities.multipart_upload:
            raise UnsupportedStorageCapabilityError("object-store multipart upload is unavailable")
        bucket, key = self._coordinates(target)
        self._transport.probe_multipart(bucket=bucket, key=key, payload=payload)
        with self.open_reader(target) as stream:
            if stream.read() != payload:
                raise StorageError("object-store multipart probe returned different bytes")

    def remove(self, ref_or_location: ArtifactRef | StorageLocation, *, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("storage removal requires a non-empty reason")
        location = (
            ref_or_location.location
            if isinstance(ref_or_location, ArtifactRef)
            else ref_or_location
        )
        bucket, key = self._coordinates(location)
        self._transport.delete_object(bucket=bucket, key=key)

    def _validate_write_target(self, target: StorageLocation) -> None:
        """Apply provider-specific write fencing before any mutating SDK call."""

        self._coordinates(target)

    def _relative_key(self, location: StorageLocation) -> str:
        """Return one validated key relative to this store's configured root."""

        _, key = self._coordinates(location)
        if not self._prefix:
            return key
        return key[len(self._prefix) + 1 :]

    def _verify_existing_commit(
        self,
        target: StorageLocation,
        observed: ObjectStat,
        expected: ArtifactIdentity,
        *,
        kind: str,
        producer: ProducerIdentity | None,
        source_identity: ArtifactIdentity | None = None,
    ) -> ArtifactRef:
        if observed.size_bytes != expected.size_bytes or observed.sha256 != expected.sha256:
            raise ArtifactConflictError(
                f"immutable target already exists with different identity: {target.uri}"
            )
        return ArtifactRef(
            location=target,
            kind=kind,
            size_bytes=expected.size_bytes,
            sha256=expected.sha256,
            state=ArtifactState.COMMITTED,
            version=observed.version,
            producer=producer,
            source_identity=source_identity,
        )

    def _stat_if_present(self, target: StorageLocation) -> ObjectStat | None:
        try:
            return self.stat(target)
        except StorageNotFoundError:
            return None

    @staticmethod
    def _artifact_metadata(
        identity: ArtifactIdentity,
        *,
        kind: str,
        producer: ProducerIdentity | None,
    ) -> dict[str, str]:
        metadata = {
            "kind": kind,
            "sha256": identity.sha256,
            "size-bytes": str(identity.size_bytes),
        }
        if producer is not None:
            metadata["producer"] = json.dumps(
                producer.to_dict(), separators=(",", ":"), sort_keys=True
            )
        return metadata

    def _coordinates(self, location: StorageLocation) -> tuple[str, str]:
        if location.backend is not self.backend or location.scope is not self.scope:
            raise InvalidStorageLocationError(
                "storage location does not belong to this object store"
            )
        bucket, key = self._object_coordinates(location)
        if bucket != self._bucket:
            raise InvalidStorageLocationError(
                f"object-store bucket differs from configured root: {location.uri}"
            )
        if self._prefix:
            prefix = f"{self._prefix}/"
            if not key.startswith(prefix):
                raise InvalidStorageLocationError(
                    f"object-store location escapes configured root {self.root_uri}: {location.uri}"
                )
        if not key:
            raise InvalidStorageLocationError("storage location must identify a key below the root")
        return bucket, key

    def _object_coordinates(self, location: StorageLocation) -> tuple[str, str]:
        try:
            canonical = canonicalize_uri(location.uri, backend=StorageBackend.OBJECT)
        except ValueError as error:
            raise InvalidStorageLocationError(str(error)) from error
        if canonical != location.uri:
            raise InvalidStorageLocationError("storage location URI is not canonical")
        parsed = urlsplit(canonical)
        if parsed.scheme != self._scheme:
            raise InvalidStorageLocationError(
                f"object-store location scheme differs from configured root: {location.uri}"
            )
        return parsed.hostname or "", unquote(parsed.path.lstrip("/"))
