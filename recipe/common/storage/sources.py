"""Read-only Dataset sources and URI routing independent of output Stores."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import BinaryIO, Protocol, runtime_checkable

from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.errors import (
    StorageConfigurationError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.models import (
    ByteRange,
    ObjectStat,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
    canonicalize_uri,
)
from recipe.common.storage.protocols import PrefixDiscoveryStore
from recipe.common.storage.transfer import TransferBudget


@runtime_checkable
class DatasetSource(Protocol):
    """Exact-file reads and bounded child-prefix discovery for a Dataset root."""

    @property
    def root_uri(self) -> str: ...

    @property
    def backend(self) -> StorageBackend: ...

    @property
    def scope(self) -> StorageScope: ...

    def parse_location(self, uri: str, *, role: StorageRole) -> StorageLocation: ...

    def stat(self, location: StorageLocation) -> ObjectStat: ...

    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO: ...

    def close(self, *, wait: bool = True) -> None: ...


class ArtifactStoreDatasetSource:
    """Expose only the read side of an existing Store to Dataset consumers."""

    def __init__(self, store: ArtifactStore, *, owned: bool = False) -> None:
        self._store = store
        self._owned = owned

    @property
    def root_uri(self) -> str:
        return self._store.root_uri

    @property
    def backend(self) -> StorageBackend:
        return self._store.backend

    @property
    def scope(self) -> StorageScope:
        return self._store.scope

    @property
    def transfer_budget(self) -> TransferBudget | None:
        return getattr(self._store, "transfer_budget", None)

    def parse_location(self, uri: str, *, role: StorageRole) -> StorageLocation:
        return self._store.parse_location(uri, role=role)

    def stat(self, location: StorageLocation) -> ObjectStat:
        return self._store.stat(location)

    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        return self._store.open_reader(
            location, byte_range=byte_range, expected_version=expected_version
        )

    def list_child_prefixes(self, prefix: str = "") -> tuple[str, ...]:
        if not isinstance(self._store, PrefixDiscoveryStore):
            raise UnsupportedStorageCapabilityError("Dataset source lacks prefix discovery")
        return self._store.list_child_prefixes(prefix)

    def close(self, *, wait: bool = True) -> None:
        if self._owned:
            self._store.close(wait=wait)


@dataclass(frozen=True, slots=True)
class SourceSet(Mapping[str, DatasetSource]):
    """Resolve one configured source root without exposing provider details."""

    sources: Mapping[str, DatasetSource]

    def __post_init__(self) -> None:
        normalized = dict(self.sources)
        roots = [source.root_uri for source in normalized.values()]
        if len(roots) != len(set(roots)):
            raise StorageConfigurationError("Dataset source roots must be unique")
        object.__setattr__(self, "sources", MappingProxyType(normalized))

    def __getitem__(self, name: str) -> DatasetSource:
        return self.sources[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.sources)

    def __len__(self) -> int:
        return len(self.sources)

    def select_for_uri(self, uri: str) -> tuple[str, DatasetSource]:
        matches: list[tuple[int, str, DatasetSource]] = []
        for name, source in self.sources.items():
            try:
                canonical = canonicalize_uri(uri, backend=source.backend)
                root = source.root_uri
                if canonical != uri or not (uri == root or uri.startswith(root.rstrip("/") + "/")):
                    continue
            except (TypeError, ValueError):
                continue
            matches.append((len(root), name, source))
        if not matches:
            raise StorageConfigurationError(f"no configured Dataset source contains URI {uri!r}")
        longest = max(length for length, _, _ in matches)
        winners = [(name, source) for length, name, source in matches if length == longest]
        if len(winners) != 1:
            raise StorageConfigurationError(f"ambiguous Dataset source for URI {uri!r}")
        return winners[0]

    def close(self, *, wait: bool = True) -> None:
        from contextlib import ExitStack

        with ExitStack() as stack:
            for source in {id(item): item for item in self.sources.values()}.values():
                stack.callback(source.close, wait=wait)
