"""Dataset publication, mirror, and Collection Catalog path derivation."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from recipe.common.storage.config import DatasetRoute, PublicationMode, StorageProfile
from recipe.common.storage.errors import StorageConfigurationError
from recipe.common.storage.models import StorageBackend, canonicalize_uri

if TYPE_CHECKING:
    from recipe.common.storage.base import ArtifactStore
    from recipe.common.storage.registry import StoreSet


@dataclass(frozen=True, slots=True)
class DatasetStorageContext:
    """Resolved physical roots for one canonical Dataset URI."""

    dataset_uri: str
    identity_path: PurePosixPath
    publish_root_uri: str | None
    mirror_root: Path
    mirror_is_shared: bool
    mirror_relative_path: PurePosixPath

    def catalog_local_run_root(self, catalog_root: Path, run_id: str) -> Path:
        _validate_segment(run_id, "run_id")
        return catalog_root.joinpath(*self.identity_path.parts) / run_id

    def catalog_publish_run_uri(self, run_id: str) -> str:
        _validate_segment(run_id, "run_id")
        if self.publish_root_uri is None:
            raise StorageConfigurationError(
                f"Dataset {self.dataset_uri!r} has no object-store publish root mapping"
            )
        return join_uri(self.publish_root_uri, f"roboflywheel/catalogs/{run_id}")


@dataclass(frozen=True, slots=True)
class DatasetPublicationTarget:
    """Resolved final-publication root and the store that owns it."""

    source_dataset_uri: str
    root_uri: str
    store_name: str
    store: ArtifactStore


@dataclass(frozen=True, slots=True)
class CollectionStorageContext:
    """Resolved source, publication, and local identity roots for one input Collection."""

    source_root_uri: str | None
    publish_root_uri: str
    identity_path: PurePosixPath
    input_roots: tuple[str, ...] = ()

    def catalog_local_run_root(self, catalog_root: Path, run_id: str) -> Path:
        _validate_segment(run_id, "run_id")
        return catalog_root.joinpath(*self.identity_path.parts) / run_id

    def catalog_publish_run_uri(self, run_id: str) -> str:
        _validate_segment(run_id, "run_id")
        return join_uri(self.publish_root_uri, f"roboflywheel/catalogs/{run_id}")


def resolve_dataset_publication_target(
    stores: StoreSet,
    dataset_uri: str,
    *,
    require_publish_root: bool = False,
    publication_kind: str = "governance",
    run_id: str | None = None,
    resolver: DatasetRouteResolver | None = None,
) -> DatasetPublicationTarget:
    """Resolve a Dataset publication root without changing its source identity.

    Dataset-scoped Governance and Annotation honor the deployment publication
    mode. Catalog uses :meth:`DatasetRouteResolver.resolve_collection`.
    """

    if publication_kind not in {"annotation", "dataset", "governance"}:
        raise ValueError("publication_kind must be governance, annotation, or dataset")
    source_uri = _canonical_dataset_uri(dataset_uri)
    profile = stores.profile
    route_resolver = (
        resolver
        if resolver is not None
        else None
        if profile is None
        else DatasetRouteResolver(profile)
    )
    if (
        profile is not None
        and profile.publication is not None
        and profile.publication.mode is PublicationMode.UNIFIED
    ):
        publication_store_name = profile.publication.store
        assert publication_store_name is not None
        assert route_resolver is not None
        relative_path = route_resolver.resolve_dataset_relative_path(source_uri)
        publication_store_profile = profile.stores[publication_store_name]
        assert publication_store_profile.root_uri is not None
        root_uri = join_uri(
            publication_store_profile.root_uri,
            f"datasets/{relative_path.as_posix()}",
        )
        if run_id is not None or publication_kind == "dataset":
            _validate_derived_run_id(run_id)
            assert run_id is not None
            root_uri = join_uri(root_uri, run_id)
        return DatasetPublicationTarget(
            source_dataset_uri=source_uri,
            root_uri=root_uri,
            store_name=publication_store_name,
            store=stores.require(publication_store_name),
        )
    if publication_kind == "dataset":
        raise StorageConfigurationError(
            "standard Dataset publication requires storage.publication.mode=unified"
        )
    publish_root_uri = (
        None if route_resolver is None else route_resolver.resolve_publish_root(source_uri)
    )
    if publish_root_uri is None and require_publish_root:
        raise StorageConfigurationError(
            f"Dataset {dataset_uri!r} has no object-store publish root mapping"
        )
    root_uri = publish_root_uri or source_uri
    store_name, store = stores.select_for_uri(root_uri)
    return DatasetPublicationTarget(
        source_dataset_uri=source_uri,
        root_uri=root_uri,
        store_name=store_name,
        store=store,
    )


class DatasetRouteResolver:
    """Resolve Dataset roots by canonical URI-segment longest-prefix matching."""

    def __init__(self, profile: StorageProfile) -> None:
        if any(route.source_root_uri is None for route in profile.datasets):
            raise StorageConfigurationError(
                "dataset routes must be bound from Recipe inputs before resolution"
            )
        self._profile = profile
        self._routes = profile.datasets
        self._multi_root_mode = any(
            not uri_contains(left.bound_source_root_uri, right.bound_source_root_uri)
            and not uri_contains(right.bound_source_root_uri, left.bound_source_root_uri)
            for index, left in enumerate(self._routes)
            for right in self._routes[index + 1 :]
        )
        self._cache = profile.cache
        self._bound_input_roots = profile.bound_input_roots
        self._input_root_names: dict[str, str] = {}
        self._claimed_mirror_roots: dict[Path, str] = {}
        self._claimed_mirror_descendants: dict[Path, str] = {}
        self._mirror_claim_lock = threading.Lock()

    def resolve(self, dataset_uri: str) -> DatasetStorageContext:
        canonical = _canonical_dataset_uri(dataset_uri)
        route = self._matching_route(canonical)
        relative = "" if route is None else uri_relative_to(canonical, route.bound_source_root_uri)
        publish = _publish_root(canonical, route, relative)
        identity = self._identity_path(canonical, route)
        mirror_relative = self._dataset_relative_path(canonical, route)
        mirror, shared = self._mirror_root(route, mirror_relative)
        self._claim_mirror_root(mirror, dataset_uri=canonical)
        return DatasetStorageContext(
            dataset_uri=canonical,
            identity_path=identity,
            publish_root_uri=publish,
            mirror_root=mirror,
            mirror_relative_path=mirror_relative,
            mirror_is_shared=shared,
        )

    def resolve_identity_path(self, dataset_uri: str) -> PurePosixPath:
        """Resolve the workspace identity without requiring a Dataset mirror."""

        canonical = _canonical_dataset_uri(dataset_uri)
        route = self._matching_route(canonical)
        return self._identity_path(canonical, route)

    def resolve_dataset_relative_path(self, dataset_uri: str) -> PurePosixPath:
        """Resolve the shared cache/publication suffix without creating a mirror."""

        canonical = _canonical_dataset_uri(dataset_uri)
        return self._dataset_relative_path(canonical, self._matching_route(canonical))

    def resolve_publish_root(self, dataset_uri: str) -> str | None:
        """Resolve only the final publication root without requiring a cache profile."""

        canonical = _canonical_dataset_uri(dataset_uri)
        route = self._matching_route(canonical)
        relative = "" if route is None else uri_relative_to(canonical, route.bound_source_root_uri)
        return _publish_root(canonical, route, relative)

    def uses_managed_cache(self, dataset_uri: str) -> bool:
        """Return whether the Dataset uses a framework-owned mirror/cache root."""

        canonical = _canonical_dataset_uri(dataset_uri)
        route = self._matching_route(canonical)
        if route is not None and route.mirror_root_uri is not None:
            return True
        return urlsplit(canonical).scheme != "file"

    def resolve_collection(self, dataset_uris: Iterable[str]) -> CollectionStorageContext:
        """Resolve one Catalog publication root for the input Collection."""

        canonical_uris, configured, input_roots = self.resolve_source_collection(dataset_uris)
        source_root_uri = input_roots[0] if len(input_roots) == 1 else None
        publication = self._profile.publication
        if source_root_uri is None and (
            publication is None or publication.mode is not PublicationMode.UNIFIED
        ):
            raise StorageConfigurationError("multi-root Collection requires unified publication")
        if publication is not None and publication.mode is PublicationMode.UNIFIED:
            assert publication.store is not None
            store_root_uri = self._profile.stores[publication.store].root_uri
            assert store_root_uri is not None
            identity = collection_identity_path(input_roots)
            return CollectionStorageContext(
                source_root_uri=source_root_uri,
                publish_root_uri=join_uri(
                    store_root_uri,
                    f"collections/{identity.as_posix()}",
                ),
                identity_path=identity,
                input_roots=input_roots,
            )
        publish_roots = {
            route.publish_root_uri
            if route.publish_root_uri is not None
            else route.bound_source_root_uri
            for route in configured
        }
        if None in publish_roots or len(publish_roots) != 1:
            raise StorageConfigurationError(
                f"Catalog Collection {source_root_uri!r} requires one configured publish root"
            )
        publish_root_uri = next(root for root in publish_roots if root is not None)
        assert source_root_uri is not None
        return CollectionStorageContext(
            source_root_uri=source_root_uri,
            publish_root_uri=publish_root_uri,
            identity_path=collection_identity_path(input_roots),
            input_roots=input_roots,
        )

    def resolve_source_collection(
        self,
        dataset_uris: Iterable[str],
    ) -> tuple[tuple[str, ...], tuple[DatasetRoute, ...], tuple[str, ...]]:
        """Resolve the configured source roots of an input Collection."""

        canonical_uris = tuple(_canonical_dataset_uri(uri) for uri in dataset_uris)
        if not canonical_uris:
            raise StorageConfigurationError("Collection requires at least one Dataset URI")
        routes = tuple(self._matching_route(uri) for uri in canonical_uris)
        if any(route is None for route in routes):
            missing = canonical_uris[routes.index(None)]
            raise StorageConfigurationError(
                f"Collection Dataset {missing!r} is not contained by a configured storage root"
            )
        configured = tuple(route for route in routes if route is not None)
        source_roots = tuple(sorted({route.bound_source_root_uri for route in configured}))
        for index, left in enumerate(source_roots):
            for right in source_roots[index + 1 :]:
                if uri_contains(left, right):
                    raise StorageConfigurationError(
                        f"Collection storage source roots overlap: {left!r} and {right!r}"
                    )
        return canonical_uris, configured, source_roots

    def _identity_path(
        self,
        canonical: str,
        route: DatasetRoute | None,
    ) -> PurePosixPath:
        if self._multi_root_mode:
            if route is not None and urlsplit(canonical).scheme != "file":
                return dataset_identity_path(canonical)
            return source_dataset_path(canonical)
        return dataset_identity_path(
            canonical,
            source_root_uri=None if route is None else route.bound_source_root_uri,
        )

    def _claim_mirror_root(self, mirror_root: Path, *, dataset_uri: str) -> None:
        canonical_root = mirror_root.expanduser().resolve()
        with self._mirror_claim_lock:
            self._claim_canonical_mirror_root(canonical_root, dataset_uri=dataset_uri)

    def _claim_canonical_mirror_root(self, canonical_root: Path, *, dataset_uri: str) -> None:
        conflicting_uri = self._claimed_mirror_roots.get(canonical_root)
        if conflicting_uri == dataset_uri:
            return
        if conflicting_uri is None:
            conflicting_uri = self._claimed_mirror_descendants.get(canonical_root)
        if conflicting_uri is None:
            conflicting_uri = next(
                (
                    self._claimed_mirror_roots[parent]
                    for parent in canonical_root.parents
                    if parent in self._claimed_mirror_roots
                ),
                None,
            )
        if conflicting_uri is not None and conflicting_uri != dataset_uri:
            raise StorageConfigurationError(
                "Dataset mirror mapping collision: "
                f"{conflicting_uri!r} and {dataset_uri!r} overlap at {canonical_root}"
            )
        self._claimed_mirror_roots[canonical_root] = dataset_uri
        for parent in canonical_root.parents:
            self._claimed_mirror_descendants.setdefault(parent, dataset_uri)

    def _matching_route(self, canonical: str) -> DatasetRoute | None:
        return next(
            (
                candidate
                for candidate in self._routes
                if uri_contains(candidate.bound_source_root_uri, canonical)
            ),
            None,
        )

    def _mirror_input_root(self, canonical: str, route: DatasetRoute | None) -> str:
        if self._bound_input_roots:
            for root in self._bound_input_roots:
                if uri_contains(root, canonical):
                    return root
            raise StorageConfigurationError(
                f"Dataset {canonical!r} is outside bound reader input roots"
            )
        return canonical if route is None else route.bound_source_root_uri

    def _dataset_relative_path(self, canonical: str, route: DatasetRoute | None) -> PurePosixPath:
        input_root = self._mirror_input_root(canonical, route)
        relative = uri_relative_to(canonical, input_root)
        if input_root not in self._input_root_names:
            self._input_root_names[input_root] = _input_root_name(input_root)
        return PurePosixPath(
            self._input_root_names[input_root],
            *(_quote_segment(part) for part in PurePosixPath(relative).parts),
        )

    def _mirror_root(
        self,
        route: DatasetRoute | None,
        mirror_relative: PurePosixPath,
    ) -> tuple[Path, bool]:
        if route is not None and route.mirror_root_uri is not None:
            root = _path_from_file_uri(route.mirror_root_uri)
            return root.joinpath(*mirror_relative.parts), True
        if self._cache is None:
            raise StorageConfigurationError(
                "Dataset has no NAS route and storage.cache is not configured"
            )
        return self._cache.local_root.joinpath(*mirror_relative.parts), False


def dataset_identity_path(
    dataset_uri: str,
    *,
    source_root_uri: str | None = None,
) -> PurePosixPath:
    """Return the Dataset path relative to its user-configured input root.

    When the configured root is the Dataset itself, retain its original final
    directory name. Scheme, bucket, and machine-specific absolute path prefixes
    are deliberately excluded from the workspace identity.
    """

    canonical = _canonical_dataset_uri(dataset_uri)
    parts: tuple[str, ...] = ()
    if source_root_uri is not None:
        root = _canonical_dataset_uri(source_root_uri)
        relative = uri_relative_to(canonical, root)
        parts = tuple(PurePosixPath(relative).parts) if relative else ()
    if not parts:
        parsed = urlsplit(canonical)
        path_parts = tuple(part for part in unquote(parsed.path).split("/") if part)
        if not path_parts:
            raise StorageConfigurationError(
                f"Dataset URI must end with a Dataset directory name: {dataset_uri!r}"
            )
        parts = (path_parts[-1],)
    return PurePosixPath(*(_quote_segment(part) for part in parts))


def _input_root_name(canonical_input_root: str) -> str:
    """Keep source identity in one portable, deterministic directory name."""

    encoded = quote(canonical_input_root, safe="")
    if len(encoded) <= 255:
        return encoded
    prefix = encoded[:190]
    last_escape = prefix.rfind("%")
    if last_escape >= len(prefix) - 2:
        prefix = prefix[:last_escape]
    digest = hashlib.sha256(canonical_input_root.encode("utf-8")).hexdigest()
    # quote(..., safe="") never emits '@', distinguishing truncated from full names.
    return f"{prefix}@{digest}"


def source_dataset_path(dataset_uri: str) -> PurePosixPath:
    """Map the full canonical source URI to readable path segments."""

    canonical = _canonical_dataset_uri(dataset_uri)
    parsed = urlsplit(canonical)
    parts = [parsed.scheme]
    if parsed.netloc:
        parts.append(parsed.netloc)
    parts.extend(_object_parts(canonical))
    if len(parts) < 2:
        raise StorageConfigurationError(f"Dataset URI has no path: {dataset_uri!r}")
    return PurePosixPath(*(_quote_segment(part) for part in parts))


def collection_identity_path(input_roots: tuple[str, ...]) -> PurePosixPath:
    if len(input_roots) == 1 and PurePosixPath(unquote(urlsplit(input_roots[0]).path)).name:
        return dataset_identity_path(input_roots[0])
    if not input_roots or input_roots != tuple(sorted(set(input_roots))):
        raise StorageConfigurationError("Collection input roots must be canonical and sorted")
    payload = json.dumps(input_roots, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return PurePosixPath("collection-" + hashlib.sha256(payload).hexdigest()[:32])


def join_uri(root_uri: str, relative_key: str) -> str:
    """Append a validated relative POSIX key to one canonical storage URI."""

    relative = PurePosixPath(relative_key)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError("relative_key must be a normalized relative path")
    parsed = urlsplit(root_uri)
    base = unquote(parsed.path).rstrip("/")
    path = "/".join((base, *relative.parts)) if base else "/" + "/".join(relative.parts)
    if not path.startswith("/"):
        path = "/" + path
    candidate = urlunsplit((parsed.scheme, parsed.netloc, quote(path, safe="/"), "", ""))
    backend = StorageBackend.POSIX if parsed.scheme == "file" else StorageBackend.OBJECT
    return canonicalize_uri(candidate, backend=backend)


def uri_contains(root_uri: str, candidate_uri: str) -> bool:
    root = urlsplit(root_uri)
    candidate = urlsplit(candidate_uri)
    if (root.scheme, root.hostname) != (candidate.scheme, candidate.hostname):
        return False
    if root.scheme == "file":
        try:
            _path_from_file_uri(candidate_uri).relative_to(_path_from_file_uri(root_uri))
        except ValueError:
            return False
        return True
    root_parts = _object_parts(root_uri)
    candidate_parts = _object_parts(candidate_uri)
    return candidate_parts[: len(root_parts)] == root_parts


def uri_relative_to(candidate_uri: str, root_uri: str) -> str:
    if not uri_contains(root_uri, candidate_uri):
        raise ValueError(f"URI {candidate_uri!r} is outside root {root_uri!r}")
    root = urlsplit(root_uri)
    if root.scheme == "file":
        relative = _path_from_file_uri(candidate_uri).relative_to(_path_from_file_uri(root_uri))
        return PurePosixPath(*relative.parts).as_posix() if relative.parts else ""
    candidate_parts = _object_parts(candidate_uri)
    root_parts = _object_parts(root_uri)
    remaining = candidate_parts[len(root_parts) :]
    return PurePosixPath(*remaining).as_posix() if remaining else ""


def _publish_root(
    dataset_uri: str,
    route: DatasetRoute | None,
    relative: str,
) -> str | None:
    if route is not None and route.publish_root_uri is not None:
        return (
            route.publish_root_uri if not relative else join_uri(route.publish_root_uri, relative)
        )
    if urlsplit(dataset_uri).scheme != "file":
        return dataset_uri
    return None


def _canonical_dataset_uri(value: str) -> str:
    scheme = urlsplit(value).scheme
    backend = StorageBackend.POSIX if scheme == "file" else StorageBackend.OBJECT
    try:
        canonical = canonicalize_uri(value, backend=backend)
    except (TypeError, ValueError) as error:
        raise StorageConfigurationError(f"invalid Dataset URI {value!r}: {error}") from error
    if canonical != value:
        raise StorageConfigurationError(f"Dataset URI must be canonical: expected {canonical!r}")
    return canonical


def _path_from_file_uri(uri: str) -> Path:
    parsed = urlsplit(uri)
    return Path(unquote(parsed.path))


def _object_parts(uri: str) -> tuple[str, ...]:
    return tuple(part for part in unquote(urlsplit(uri).path).split("/") if part)


def _quote_segment(value: str) -> str:
    if not value:
        return "_empty"
    return quote(value, safe="-._~")


def _validate_segment(value: str, name: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"{name} must be one non-empty path segment")


def _validate_derived_run_id(run_id: str | None) -> None:
    if (
        not isinstance(run_id, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None
        or run_id in {"data", "videos", "meta"}
    ):
        raise StorageConfigurationError(
            "standard Dataset publication requires a path-safe run_id other than "
            "data, videos, or meta"
        )
