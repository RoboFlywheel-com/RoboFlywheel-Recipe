"""Runtime-checkable optional storage capabilities.

The baseline :class:`ArtifactStore` contract stays deliberately small.  Callers
that can exploit provider-specific optimisations depend on these narrow
protocols instead of concrete object-store implementations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, BinaryIO, Protocol, runtime_checkable

from recipe.common.storage.models import ArtifactIdentity, ArtifactRef, ByteRange, StorageLocation

if TYPE_CHECKING:
    from recipe.common.storage.object import ObjectStoreCapabilities
    from recipe.common.storage.transfer import TransferBudget


@runtime_checkable
class RangeReadableStore(Protocol):
    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO: ...


@runtime_checkable
class PrefixDiscoveryStore(Protocol):
    def list_child_prefixes(self, prefix: str = "") -> tuple[str, ...]: ...


@runtime_checkable
class ServerSideCopyStore(Protocol):
    def copy_committed(
        self,
        source_ref: ArtifactRef,
        target: StorageLocation,
        expected_identity: ArtifactIdentity,
        *,
        kind: str | None = None,
        producer: object | None = None,
    ) -> ArtifactRef: ...


@runtime_checkable
class MultipartProbeStore(Protocol):
    def probe_multipart(self, target: StorageLocation, payload: bytes) -> None: ...


@runtime_checkable
class ObjectPrimitiveStore(Protocol):
    @property
    def capabilities(self) -> ObjectStoreCapabilities: ...


@runtime_checkable
class TransferBudgetStore(Protocol):
    @property
    def transfer_budget(self) -> TransferBudget | None: ...


__all__ = [
    "MultipartProbeStore",
    "ObjectPrimitiveStore",
    "PrefixDiscoveryStore",
    "RangeReadableStore",
    "ServerSideCopyStore",
    "TransferBudgetStore",
]
