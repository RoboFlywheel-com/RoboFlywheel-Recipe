"""POSIX ArtifactStore used by node-local and qualified NAS roots."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import io
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from urllib.parse import unquote, urlsplit

from recipe.common.storage._io import BoundedReader, compute_file_identity, compute_stream_identity
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.errors import (
    ArtifactConflictError,
    ControlRecordConflictError,
    InvalidStorageLocationError,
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
from recipe.common.utils.filesystem import fsync_directory


class PosixArtifactStore(ArtifactStore):
    """Exact-key immutable store over one local or cluster-shared POSIX root."""

    def __init__(
        self,
        root: str | Path,
        *,
        scope: StorageScope,
        create: bool = False,
    ) -> None:
        if scope not in {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}:
            raise ValueError("POSIX store scope must be node_local or cluster_shared")
        candidate = Path(root).expanduser()
        if create:
            candidate.mkdir(parents=True, exist_ok=True)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as error:
            raise InvalidStorageLocationError(
                f"POSIX store root is unavailable: {candidate}"
            ) from error
        if not resolved.is_dir():
            raise InvalidStorageLocationError(f"POSIX store root is not a directory: {resolved}")
        self._root = resolved
        self._scope = scope

    @property
    def output_capabilities(self) -> frozenset[StoreCapability]:
        capabilities = {
            StoreCapability.READ_WRITE,
            StoreCapability.ATOMIC_REPLACE,
            StoreCapability.COMPARE_AND_SWAP,
            StoreCapability.EXACT_KEY_DELETE,
            StoreCapability.READBACK_VERIFY,
        }
        if self.scope is StorageScope.CLUSTER_SHARED:
            capabilities.add(StoreCapability.CROSS_NODE_VISIBILITY)
        return frozenset(capabilities)

    @property
    def backend(self) -> StorageBackend:
        return StorageBackend.POSIX

    @property
    def scope(self) -> StorageScope:
        return self._scope

    @property
    def root_uri(self) -> str:
        return self._root.as_uri()

    def resolve(self, key: str, *, role: StorageRole) -> StorageLocation:
        normalized = validate_relative_key(key)
        path = self._root.joinpath(*normalized.split("/"))
        return StorageLocation(
            uri=path.as_uri(),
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
            self._path_for(location)
        except (TypeError, ValueError) as error:
            raise InvalidStorageLocationError(str(error)) from error
        if canonical != uri:
            raise InvalidStorageLocationError(
                f"POSIX location must be canonical: expected {canonical!r}"
            )
        return location

    def stat(self, location: StorageLocation) -> ObjectStat:
        path = self._path_for(location)
        try:
            info = path.stat()
        except FileNotFoundError as error:
            raise StorageNotFoundError(f"storage object does not exist: {location.uri}") from error
        except PermissionError as error:
            raise StoragePermissionError(f"cannot stat storage object: {location.uri}") from error
        if not path.is_file():
            raise StorageNotFoundError(f"storage object is not a regular file: {location.uri}")
        version = self._version(info)
        return ObjectStat(location=location, size_bytes=info.st_size, version=version)

    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        path = self._path_for(location)
        try:
            stream = path.open("rb")
        except FileNotFoundError as error:
            raise StorageNotFoundError(f"storage object does not exist: {location.uri}") from error
        except PermissionError as error:
            raise StoragePermissionError(f"cannot read storage object: {location.uri}") from error
        try:
            info = os.fstat(stream.fileno())
            observed_version = self._version(info)
            observed = ObjectStat(
                location=location, size_bytes=info.st_size, version=observed_version
            )
            if expected_version is not None and not observed.matches_version(expected_version):
                raise StoragePreconditionFailedError(
                    f"storage object version changed before read: {location.uri}"
                )
            if byte_range is None:
                return stream
            size_bytes = info.st_size
            if byte_range.end > size_bytes:
                raise ValueError(
                    f"byte range [{byte_range.start}, {byte_range.end}) exceeds object size "
                    f"{size_bytes}"
                )
            stream.seek(byte_range.start)
            return io.BufferedReader(BoundedReader(stream, byte_range.length))
        except BaseException:
            stream.close()
            raise

    def _version(self, info: os.stat_result) -> str:
        return f"{info.st_dev:x}:{info.st_ino:x}:{info.st_size:x}:{info.st_mtime_ns:x}"

    def commit_file(
        self,
        local_path: str | Path,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str = "file",
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        source = Path(local_path)
        observed_source = compute_file_identity(source)
        if observed_source != expected_identity:
            raise ArtifactConflictError(
                f"local source identity does not match expected identity for {target.uri}"
            )
        target_path = self._path_for(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_no_symlink_components(target_path.parent)

        if target_path.exists():
            return self._verify_existing_commit(
                target,
                target_path,
                expected_identity,
                kind=kind,
                producer=producer,
            )

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target_path.parent,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                with source.open("rb") as source_stream:
                    shutil.copyfileobj(source_stream, temporary_file, length=1024 * 1024)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            if compute_file_identity(temporary_path) != expected_identity:
                raise ArtifactConflictError(
                    f"temporary object identity changed while committing {target.uri}"
                )
            try:
                os.link(temporary_path, target_path)
                fsync_directory(target_path.parent)
            except FileExistsError:
                return self._verify_existing_commit(
                    target,
                    target_path,
                    expected_identity,
                    kind=kind,
                    producer=producer,
                )
            except OSError as error:
                if error.errno in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP}:
                    raise UnsupportedStorageCapabilityError(
                        "POSIX create-or-verify requires same-filesystem hard-link support"
                    ) from error
                raise
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return self._artifact_ref(
            target,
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
        source = Path(local_path)
        if compute_file_identity(source) != expected_identity:
            raise ArtifactConflictError(
                f"local source identity does not match expected identity for {target.uri}"
            )
        target_path = self._path_for(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_no_symlink_components(target_path.parent)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target_path.parent,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                with source.open("rb") as source_stream:
                    shutil.copyfileobj(source_stream, temporary_file, length=1024 * 1024)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            if compute_file_identity(temporary_path) != expected_identity:
                raise ArtifactConflictError(
                    f"temporary object identity changed while replacing {target.uri}"
                )
            os.replace(temporary_path, target_path)
            temporary_path = None
            fsync_directory(target_path.parent)
            return self._artifact_ref(target, expected_identity, kind=kind, producer=producer)
        except PermissionError as error:
            raise StoragePermissionError(f"cannot replace storage object: {target.uri}") from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def copy_committed(
        self,
        source_ref: ArtifactRef,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str | None = None,
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        if source_ref.identity != expected_identity:
            raise ArtifactConflictError("source ArtifactRef does not match expected copy identity")
        source_path = self._path_for(source_ref.location)
        with tempfile.NamedTemporaryFile(mode="wb", delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with source_path.open("rb") as source_stream:
                shutil.copyfileobj(source_stream, temporary_file, length=1024 * 1024)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        try:
            copied = self.commit_file(
                temporary_path,
                target,
                expected_identity,
                kind=kind or source_ref.kind,
                producer=producer,
            )
            return ArtifactRef(
                location=copied.location,
                kind=copied.kind,
                size_bytes=copied.size_bytes,
                sha256=copied.sha256,
                state=copied.state,
                version=copied.version,
                producer=copied.producer,
                source_identity=expected_identity,
            )
        finally:
            temporary_path.unlink(missing_ok=True)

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
        except StoragePermissionError as error:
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
        if ref.version is not None and not observed.matches_version(ref.version):
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.CONFLICT,
                observed=observed,
                message="artifact version does not match its persisted reference",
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
        try:
            with self.open_reader(
                ref.location,
                expected_version=ref.version,
            ) as stream:
                identity = compute_stream_identity(stream)
        except StoragePreconditionFailedError:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.CONFLICT,
                observed=observed,
                message="artifact version changed during content verification",
            )
        if identity != expected:
            return VerificationResult(
                valid=False,
                level=level,
                status=VerificationStatus.CONFLICT,
                observed=observed,
                message="artifact content identity does not match its persisted reference",
            )
        return VerificationResult(
            valid=True,
            level=level,
            status=VerificationStatus.VERIFIED,
            observed=observed,
        )

    def read_control_record(self, target: StorageLocation) -> ControlRecord:
        with self.open_reader(target) as stream:
            payload = stream.read()
        return ControlRecord(payload=payload, version=hashlib.sha256(payload).hexdigest())

    def write_control_record(
        self,
        target: StorageLocation,
        payload: bytes,
        *,
        expected_version: str | None = None,
    ) -> str:
        if not isinstance(payload, bytes):
            raise TypeError("control-record payload must be bytes")
        target_path = self._path_for(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_no_symlink_components(target_path.parent)
        lock_path = target_path.with_name(f".{target_path.name}.lock")
        with self._exclusive_lock(lock_path):
            current_version: str | None = None
            if target_path.exists():
                if target_path.is_symlink() or not target_path.is_file():
                    raise InvalidStorageLocationError(
                        f"control-record target is not a regular file: {target.uri}"
                    )
                current_version = hashlib.sha256(target_path.read_bytes()).hexdigest()
            if current_version != expected_version:
                raise ControlRecordConflictError(
                    f"control-record version changed for {target.uri}: "
                    f"expected {expected_version!r}, observed {current_version!r}"
                )
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target_path.parent,
                    prefix=f".{target_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    temporary_file.write(payload)
                    temporary_file.flush()
                    os.fsync(temporary_file.fileno())
                os.replace(temporary_path, target_path)
                fsync_directory(target_path.parent)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        return hashlib.sha256(payload).hexdigest()

    def remove(self, ref_or_location: ArtifactRef | StorageLocation, *, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("storage removal requires a non-empty reason")
        location = (
            ref_or_location.location
            if isinstance(ref_or_location, ArtifactRef)
            else ref_or_location
        )
        path = self._path_for(location)
        try:
            path.unlink()
            fsync_directory(path.parent)
        except FileNotFoundError:
            return
        except PermissionError as error:
            raise StoragePermissionError(f"cannot remove storage object: {location.uri}") from error

    def _verify_existing_commit(
        self,
        target: StorageLocation,
        target_path: Path,
        expected_identity: ArtifactIdentity,
        *,
        kind: str,
        producer: ProducerIdentity | None,
    ) -> ArtifactRef:
        if target_path.is_symlink() or not target_path.is_file():
            raise ArtifactConflictError(f"immutable target is not a regular file: {target.uri}")
        if compute_file_identity(target_path) != expected_identity:
            raise ArtifactConflictError(
                f"immutable target already exists with different content: {target.uri}"
            )
        return self._artifact_ref(target, expected_identity, kind=kind, producer=producer)

    def _artifact_ref(
        self,
        target: StorageLocation,
        identity: ArtifactIdentity,
        *,
        kind: str,
        producer: ProducerIdentity | None,
    ) -> ArtifactRef:
        observed = self.stat(target)
        return ArtifactRef(
            location=target,
            kind=kind,
            size_bytes=identity.size_bytes,
            sha256=identity.sha256,
            state=ArtifactState.COMMITTED,
            version=observed.version,
            producer=producer,
        )

    def _path_for(self, location: StorageLocation) -> Path:
        if location.backend is not self.backend or location.scope is not self.scope:
            raise InvalidStorageLocationError(
                "storage location does not belong to this POSIX store"
            )
        try:
            canonical = canonicalize_uri(location.uri, backend=self.backend)
        except ValueError as error:
            raise InvalidStorageLocationError(str(error)) from error
        if canonical != location.uri:
            raise InvalidStorageLocationError("storage location URI is not canonical")
        path = Path(unquote(urlsplit(location.uri).path))
        try:
            path.relative_to(self._root)
        except ValueError as error:
            raise InvalidStorageLocationError(
                f"storage location escapes configured root {self.root_uri}: {location.uri}"
            ) from error
        if path == self._root:
            raise InvalidStorageLocationError("storage location must identify a key below the root")
        self._ensure_no_symlink_components(path)
        return path

    def _ensure_no_symlink_components(self, path: Path) -> None:
        try:
            relative = path.relative_to(self._root)
        except ValueError as error:
            raise InvalidStorageLocationError(f"path escapes configured root: {path}") from error
        current = self._root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise InvalidStorageLocationError(
                    f"storage paths must not traverse symbolic links: {current}"
                )

    @staticmethod
    @contextmanager
    def _exclusive_lock(path: Path) -> Iterator[None]:
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
