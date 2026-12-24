"""Minimal exact-key ArtifactStore contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO

from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.models import (
    ArtifactIdentity,
    ArtifactRef,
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
)


class ArtifactStore(ABC):
    """Backend-independent immutable artifact and control-record operations."""

    @property
    @abstractmethod
    def output_capabilities(self) -> frozenset[StoreCapability]:
        """Return the durable output primitives implemented by this Store."""

    @property
    @abstractmethod
    def backend(self) -> StorageBackend:
        """Return the physical access backend."""

    @property
    @abstractmethod
    def scope(self) -> StorageScope:
        """Return the deployment visibility configured for this store."""

    @property
    @abstractmethod
    def root_uri(self) -> str:
        """Return the canonical configured root URI."""

    @abstractmethod
    def resolve(self, key: str, *, role: StorageRole) -> StorageLocation:
        """Resolve one normalized relative key below this store root."""

    @abstractmethod
    def parse_location(self, uri: str, *, role: StorageRole) -> StorageLocation:
        """Validate an exact URI is canonical and contained by this store."""

    @abstractmethod
    def stat(self, location: StorageLocation) -> ObjectStat:
        """Inspect one exact key without using directory/prefix listing."""

    @abstractmethod
    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        """Open an exact version, optionally restricted to a half-open range."""

    @abstractmethod
    def commit_file(
        self,
        local_path: str | Path,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str = "file",
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        """Create an immutable key or verify an identical existing object."""

    @abstractmethod
    def replace_file(
        self,
        local_path: str | Path,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str = "file",
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        """Atomically replace one exact key and verify the published identity."""

    @abstractmethod
    def copy_committed(
        self,
        source_ref: ArtifactRef,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str | None = None,
        producer: ProducerIdentity | None = None,
    ) -> ArtifactRef:
        """Copy committed bytes without weakening their expected identity."""

    @abstractmethod
    def verify(
        self,
        ref: ArtifactRef,
        *,
        level: VerificationLevel = VerificationLevel.IDENTITY,
    ) -> VerificationResult:
        """Verify one exact reference at the requested strength."""

    @abstractmethod
    def read_control_record(self, target: StorageLocation) -> ControlRecord:
        """Read a small control record and its compare-and-swap token."""

    @abstractmethod
    def write_control_record(
        self,
        target: StorageLocation,
        payload: bytes,
        *,
        expected_version: str | None = None,
    ) -> str:
        """Create when version is null, otherwise atomically replace by CAS."""

    @abstractmethod
    def remove(self, ref_or_location: ArtifactRef | StorageLocation, *, reason: str) -> None:
        """Remove an exact key for an explicit GC or probe-cleanup reason."""

    def close(self, *, wait: bool = True) -> None:
        """Release process-local resources owned by this Store."""

        del wait
