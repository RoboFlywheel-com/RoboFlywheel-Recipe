"""Lazy, load-on-use Episode fields container (ADR 0028).

Reader stages attach references instead of projected Parquet columns. Any
stage that actually reads or writes ``Episode.fields`` triggers exactly one
load; fields stay unmaterialized until accessed. Reader task names and indices
are prepared in the Driver before S2; field access does not resolve task
descriptions. Loader
configuration travels with Episode serialization while storage clients are
rebuilt on the consuming worker — no operator-side dependency injection.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, replace
from typing import Any, Protocol

from recipe.common.core.errors import DataInvariantError


@dataclass(frozen=True, slots=True)
class EpisodeFieldsRequest:
    """Per-episode coordinates a loader needs to materialize fields.

    Requests stay small; the shared loader carries dataset-level
    configuration so one task's serialization memoizes a single loader.
    """

    data_key: str
    columns: tuple[str, ...]
    field_map: Mapping[str, str]
    expected_frame_count: int | None
    episode_uid: str
    source_version: str | None = None
    source_size_bytes: int | None = None
    source_sha256: str | None = None


class EpisodeFieldsLoader(Protocol):
    """Shared picklable fields source; storage clients are rebuilt per worker."""

    def load_fields(self, request: EpisodeFieldsRequest) -> Mapping[str, Any]:
        """Return projected fields for one episode, raising on invariant violations."""
        ...


class EpisodeFields(MutableMapping[str, Any]):
    """Episode fields that materialize on first access (ADR 0028).

    Any read, write, membership test, or iteration triggers exactly one
    load. Cross-stage serialization carries only the loader and request
    unless ``promote()`` was called; a promoted payload travels with the
    Episode so downstream stages read it from memory instead of re-reading
    local storage.
    """

    __slots__ = ("_loader", "_request", "_data", "_promoted")

    def __init__(self, initial: Mapping[str, Any] | None = None) -> None:
        self._loader: EpisodeFieldsLoader | None = None
        self._request: EpisodeFieldsRequest | None = None
        self._data: dict[str, Any] | None = dict(initial) if initial is not None else {}
        self._promoted = False

    @classmethod
    def lazy(cls, *, loader: EpisodeFieldsLoader, request: EpisodeFieldsRequest) -> EpisodeFields:
        if not isinstance(request, EpisodeFieldsRequest):
            raise TypeError("request must be an EpisodeFieldsRequest")
        if not callable(getattr(loader, "load_fields", None)):
            raise TypeError("loader must implement load_fields(request)")
        instance = cls()
        instance._loader = loader
        instance._request = request
        instance._data = None
        return instance

    @property
    def is_materialized(self) -> bool:
        return self._data is not None

    @property
    def is_promoted(self) -> bool:
        return self._promoted

    def retained_payload(self) -> Mapping[str, Any] | None:
        """Return the materialized payload without triggering a load."""
        return self._data

    def promote(self) -> None:
        """Include the materialized payload in the next cross-stage transfer."""
        self._promoted = True

    def pin_source(self, *, version: str, size_bytes: int, sha256: str) -> None:
        """Bind the pending source read to an independently recorded object identity."""
        request = self._request
        if request is None:
            raise DataInvariantError("cannot pin Episode fields without a source request")
        pinned = replace(
            request, source_version=version, source_size_bytes=size_bytes, source_sha256=sha256
        )
        if request == pinned:
            return
        if self._data is not None or any(
            old is not None and old != new
            for old, new in (
                (request.source_version, version),
                (request.source_size_bytes, size_bytes),
                (request.source_sha256, sha256),
            )
        ):
            raise DataInvariantError(f"cannot change the source identity for {request.episode_uid}")
        self._request = pinned

    def _materialize(self) -> dict[str, Any]:
        data = self._data
        if data is None:
            loader = self._loader
            request = self._request
            if loader is None or request is None:
                raise DataInvariantError("EpisodeFields has neither payload nor loader")
            loaded = loader.load_fields(request)
            if not isinstance(loaded, Mapping):
                raise TypeError("EpisodeFieldsLoader.load_fields must return a Mapping")
            data = dict(loaded)
            self._data = data
        return data

    def __getitem__(self, key: str) -> Any:
        return self._materialize()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._materialize()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._materialize()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._materialize())

    def __len__(self) -> int:
        return len(self._materialize())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return self._materialize() == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        if self._data is None:
            episode_uid = self._request.episode_uid if self._request is not None else "<unknown>"
            return f"EpisodeFields(lazy, episode_uid={episode_uid!r})"
        return f"EpisodeFields({self._data!r})"

    def __getstate__(self) -> dict[str, Any]:
        if self._data is not None and self._promoted:
            return {"loader": None, "request": None, "data": self._data, "promoted": True}
        if self._loader is None:
            return {
                "loader": None,
                "request": None,
                "data": self._data or {},
                "promoted": self._promoted,
            }
        return {"loader": self._loader, "request": self._request, "data": None, "promoted": False}

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self._loader = state["loader"]
        self._request = state["request"]
        self._data = state["data"]
        self._promoted = state["promoted"]
