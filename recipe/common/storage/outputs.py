"""Typed output routing independent of source, container, or cluster execution mode."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.config import CacheMode, CacheStorageProfile
from recipe.common.storage.dataset import (
    CollectionStorageContext,
    DatasetRouteResolver,
    resolve_dataset_publication_target,
    uri_contains,
    uri_relative_to,
)
from recipe.common.storage.errors import StorageConfigurationError
from recipe.common.storage.models import StorageScope
from recipe.common.storage.registry import StoreSet


class OutputKind(str, Enum):
    GOVERNANCE = "governance"
    ANNOTATION = "annotation"
    DATASET = "dataset"
    CATALOG = "catalog"
    CHECKPOINT = "checkpoint"
    CACHE = "cache"
    RUN_CONTROL = "run_control"
    EVIDENCE = "evidence"
    EXPORT = "export"
    GOVERN_RECEIPT = "govern_receipt"


@dataclass(frozen=True, slots=True)
class StoreDescriptor:
    """Credential-free description of one effective named Store."""

    name: str
    provider: str
    contract_id: str
    implementation_version: str
    root_uri: str
    canonical_root: str
    scope: StorageScope
    capabilities: frozenset[StoreCapability]
    policy_fingerprint: str
    provider_profile_fingerprint: str
    auth_strategy: str
    credential_profile: str | None
    binding_fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "provider": self.provider,
            "contract_id": self.contract_id,
            "implementation_version": self.implementation_version,
            "root_uri": self.root_uri,
            "canonical_root": self.canonical_root,
            "scope": self.scope.value,
            "capabilities": sorted(item.value for item in self.capabilities),
            "policy_fingerprint": self.policy_fingerprint,
            "provider_profile_fingerprint": self.provider_profile_fingerprint,
            "auth_strategy": self.auth_strategy,
            "credential_profile": self.credential_profile,
            "binding_fingerprint": self.binding_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class StoragePlan:
    """Serializable, credential-free description of effective storage bindings."""

    stores: Mapping[str, StoreDescriptor]
    profile: Mapping[str, object] | None
    profile_fingerprint: str | None
    source: str
    binding_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("source must be non-empty")
        object.__setattr__(self, "stores", MappingProxyType(dict(self.stores)))
        if self.profile is not None:
            object.__setattr__(self, "profile", MappingProxyType(dict(self.profile)))

    @classmethod
    def from_stores(cls, stores: StoreSet | None, *, source: str) -> StoragePlan:
        if stores is None:
            return cls(stores={}, profile=None, profile_fingerprint=None, source=source)
        profile_payload = None if stores.profile is None else stores.profile.to_dict()
        fingerprint_payload = _without_qualification_evidence(profile_payload)
        fingerprint = None if fingerprint_payload is None else canonical_digest(fingerprint_payload)
        descriptors: dict[str, StoreDescriptor] = {}
        for name, store in stores.items():
            configured = None if stores.profile is None else stores.profile.stores.get(name)
            registration = (
                None
                if configured is None or stores.registry is None
                else stores.registry.require(configured.provider)
            )
            provider = store.backend.value if configured is None else configured.provider
            contract_id = "unregistered" if registration is None else registration.contract_id
            implementation_version = (
                "unknown" if registration is None else registration.implementation_version
            )
            policy_fingerprint = getattr(store, "policy_fingerprint", None)
            if not isinstance(policy_fingerprint, str):
                policy_fingerprint = _stable_digest(
                    {"capabilities": sorted(item.value for item in store_capabilities(store))}
                )
            auth_strategy = (
                "none"
                if configured is None
                else (
                    configured.auth_strategy
                    or ("none" if registration is None else registration.default_auth_strategy)
                )
            )
            credential_profile = None if configured is None else configured.credential_profile
            provider_profile_fingerprint = _stable_digest(
                {
                    "provider": provider,
                    "root_uri": store.root_uri,
                    "scope": store.scope.value,
                    "auth_strategy": auth_strategy,
                    "credential_profile": credential_profile,
                    "options": {} if configured is None else dict(configured.options),
                }
            )
            binding_payload = {
                "auth_strategy": auth_strategy,
                "capabilities": sorted(item.value for item in store_capabilities(store)),
                "contract_id": contract_id,
                "credential_profile": credential_profile,
                "name": name,
                "policy_fingerprint": policy_fingerprint,
                "provider_profile_fingerprint": provider_profile_fingerprint,
                "provider": provider,
                "root_uri": store.root_uri,
                "scope": store.scope.value,
            }
            descriptors[name] = StoreDescriptor(
                name=name,
                provider=provider,
                contract_id=contract_id,
                implementation_version=implementation_version,
                root_uri=store.root_uri,
                canonical_root=store.root_uri,
                scope=store.scope,
                capabilities=store_capabilities(store),
                policy_fingerprint=policy_fingerprint,
                provider_profile_fingerprint=provider_profile_fingerprint,
                auth_strategy=auth_strategy,
                credential_profile=credential_profile,
                binding_fingerprint=_stable_digest(binding_payload),
            )
        binding_fingerprint = _stable_digest(
            {
                name: descriptor.binding_fingerprint
                for name, descriptor in sorted(descriptors.items())
            }
        )
        return cls(
            stores=descriptors,
            profile=profile_payload,
            profile_fingerprint=fingerprint,
            source=source,
            binding_fingerprint=binding_fingerprint,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "binding_fingerprint": self.binding_fingerprint,
            "profile_fingerprint": self.profile_fingerprint,
            "profile": None if self.profile is None else dict(self.profile),
            "stores": {name: descriptor.to_dict() for name, descriptor in self.stores.items()},
        }


def _stable_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _without_qualification_evidence(
    profile: Mapping[str, object] | None,
) -> dict[str, object] | None:
    if profile is None:
        return None
    normalized = json.loads(json.dumps(profile, sort_keys=True, default=str))
    if not isinstance(normalized, dict):
        return None
    stores = normalized.get("stores")
    if isinstance(stores, dict):
        for store in stores.values():
            if isinstance(store, dict):
                store.pop("qualification", None)
    return normalized


class ResourceOwnership(str, Enum):
    FRAMEWORK_MANAGED = "framework_managed"
    EXTERNAL = "external"


class ResourceLifecycle(str, Enum):
    TEMPORARY = "temporary"
    RUN_SCOPED = "run_scoped"
    REUSABLE = "reusable"
    DURABLE = "durable"


class ExecutionPlacement(str, Enum):
    DRIVER = "driver"
    DATA_NODE = "data_node"
    ANY_SHARED_NODE = "any_shared_node"


@dataclass(frozen=True, slots=True)
class OutputBinding:
    """Logical output requirements compiled independently from a concrete Store."""

    kind: OutputKind
    scope: StorageScope
    ownership: ResourceOwnership
    lifecycle: ResourceLifecycle
    placement: ExecutionPlacement
    required_capabilities: frozenset[StoreCapability]
    store_name: str | None = None
    relative_prefix: PurePosixPath = PurePosixPath(".")

    def __post_init__(self) -> None:
        if self.store_name is not None and not self.store_name.strip():
            raise ValueError("store_name must be non-empty or null")
        if self.relative_prefix.is_absolute() or ".." in self.relative_prefix.parts:
            raise ValueError("relative_prefix must be a store-relative path")


@dataclass(frozen=True, slots=True)
class ResolvedOutputTarget:
    """One output function bound to an exact store and physical root URI."""

    binding: OutputBinding
    store_name: str
    store: ArtifactStore
    root_uri: str
    source_uri: str | None = None
    relative_key: PurePosixPath = PurePosixPath(".")

    def __post_init__(self) -> None:
        _validate_resolved_store(self.binding, self.store_name, self.store)


def require_dataset_output_target(
    *,
    target: ResolvedOutputTarget | None,
    router: OutputRouter,
    stores: StoreSet,
    kind: OutputKind,
    dataset_uri: str,
) -> ResolvedOutputTarget:
    """Resolve and validate one Dataset-scoped output target at a domain boundary."""

    resolved = target or router.resolve_dataset(kind, dataset_uri)
    if resolved.binding.kind is not kind:
        raise ValueError(f"target must be a {kind.value} output target")
    if stores.require(resolved.store_name) is not resolved.store:
        raise ValueError("target must resolve from the same StoreSet")
    if resolved.source_uri != dataset_uri:
        raise ValueError("target must belong to the requested Dataset")
    return resolved


@dataclass(frozen=True, slots=True)
class ResolvedCollectionTarget:
    binding: OutputBinding
    store_name: str
    store: ArtifactStore
    source_root_uri: str | None
    root_uri: str
    identity_path: PurePosixPath
    relative_key: PurePosixPath = PurePosixPath(".")
    input_roots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_resolved_store(self.binding, self.store_name, self.store)

    def catalog_publish_run_uri(self, run_id: str) -> str:
        return self._storage_context().catalog_publish_run_uri(run_id)

    def catalog_local_run_root(self, catalog_root: Path, run_id: str) -> Path:
        return self._storage_context().catalog_local_run_root(catalog_root, run_id)

    def _storage_context(self) -> CollectionStorageContext:
        return CollectionStorageContext(
            source_root_uri=self.source_root_uri,
            publish_root_uri=self.root_uri,
            identity_path=self.identity_path,
            input_roots=self.input_roots,
        )


@dataclass(frozen=True, slots=True)
class ResolvedCacheTarget:
    """One Dataset bound to the compiled managed-cache policy."""

    binding: OutputBinding
    dataset_uri: str
    root: Path
    relative_key: PurePosixPath = PurePosixPath(".")


@dataclass(frozen=True, slots=True)
class ResolvedDatasetOutputs:
    dataset_uri: str
    targets: Mapping[OutputKind, ResolvedOutputTarget]
    cache: ResolvedCacheTarget | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", MappingProxyType(dict(self.targets)))

    def require(self, kind: OutputKind) -> ResolvedOutputTarget:
        try:
            return self.targets[kind]
        except KeyError as error:
            raise StorageConfigurationError(
                f"Dataset {self.dataset_uri!r} has no resolved {kind.value} output"
            ) from error

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_uri": self.dataset_uri,
            "targets": {
                kind.value: _target_to_dict(target)
                for kind, target in sorted(self.targets.items(), key=lambda item: item[0].value)
            },
            "cache": None if self.cache is None else _cache_target_to_dict(self.cache),
        }


@dataclass(frozen=True, slots=True)
class ResolvedOutputPlan:
    """Immutable Dataset-bound output plan compiled before business tasks start."""

    datasets: tuple[ResolvedDatasetOutputs, ...]
    collection: ResolvedCollectionTarget | None = None

    def __post_init__(self) -> None:
        uris = tuple(item.dataset_uri for item in self.datasets)
        if not uris:
            raise StorageConfigurationError("resolved output plan requires at least one Dataset")
        if len(uris) != len(set(uris)):
            raise StorageConfigurationError("resolved output plan Dataset URIs must be unique")
        if uris != tuple(sorted(uris)):
            raise StorageConfigurationError("resolved output plan Dataset URIs must be sorted")

    def for_dataset(self, dataset_uri: str) -> ResolvedDatasetOutputs:
        for item in self.datasets:
            if item.dataset_uri == dataset_uri:
                return item
        raise StorageConfigurationError(f"Dataset {dataset_uri!r} is absent from output plan")

    def to_dict(self) -> dict[str, object]:
        return {
            "datasets": [item.to_dict() for item in self.datasets],
            "collection": (
                None if self.collection is None else _collection_target_to_dict(self.collection)
            ),
        }


class OutputRouter:
    """Compile output policy once, then resolve Dataset-specific physical targets."""

    def __init__(self, stores: StoreSet) -> None:
        if not isinstance(stores, StoreSet):
            raise TypeError("stores must be a StoreSet")
        self._stores = stores
        profile = stores.profile
        self._resolver = None if profile is None else DatasetRouteResolver(profile)
        self._cache_binding = (
            None
            if profile is None or profile.cache is None
            else cache_output_binding(profile.cache)
        )
        self._bindings: dict[tuple[OutputKind, str], OutputBinding] = {}
        self._dataset_targets: dict[tuple[OutputKind, str, str | None], ResolvedOutputTarget] = {}
        self._collection_targets: dict[tuple[str, ...], ResolvedCollectionTarget] = {}
        self._cache_targets: dict[str, ResolvedCacheTarget | None] = {}

    @property
    def stores(self) -> StoreSet:
        return self._stores

    @property
    def cache_profile(self) -> CacheStorageProfile | None:
        profile = self._stores.profile
        return None if profile is None else profile.cache

    def compile_for_datasets(
        self,
        dataset_uris: Iterable[str],
        *,
        include_catalog: bool = False,
        include_dataset: bool = False,
        run_id: str | None = None,
    ) -> ResolvedOutputPlan:
        """Resolve all Dataset outputs once and reject ambiguous physical targets."""

        requested = tuple(dict.fromkeys(dataset_uris))
        if not requested:
            raise StorageConfigurationError("output plan requires at least one Dataset URI")
        if self._resolver is not None:
            self._resolver.resolve_source_collection(requested)
        datasets: list[ResolvedDatasetOutputs] = []
        claimed: dict[tuple[OutputKind, str, str], str] = {}
        derived_roots: list[tuple[str, str, str]] = []
        for requested_uri in requested:
            dataset_kinds = [OutputKind.GOVERNANCE, OutputKind.ANNOTATION]
            if include_dataset:
                dataset_kinds.append(OutputKind.DATASET)
            targets = {
                kind: self.resolve_dataset(
                    kind, requested_uri, run_id=run_id if include_dataset else None
                )
                for kind in dataset_kinds
            }
            canonical_uri = targets[OutputKind.GOVERNANCE].source_uri
            assert canonical_uri is not None
            if include_dataset:
                derived = targets[OutputKind.DATASET]
                for store_name, root_uri, owner in derived_roots:
                    if store_name == derived.store_name and (
                        uri_contains(root_uri, derived.root_uri)
                        or uri_contains(derived.root_uri, root_uri)
                    ):
                        raise StorageConfigurationError(
                            f"standard Dataset roots {root_uri!r} and {derived.root_uri!r} "
                            f"overlap for Datasets {owner!r} and {canonical_uri!r}"
                        )
                derived_roots.append((derived.store_name, derived.root_uri, canonical_uri))
            for kind, target in targets.items():
                key = (kind, target.store_name, target.root_uri)
                owner = claimed.setdefault(key, canonical_uri)
                if owner != canonical_uri:
                    raise StorageConfigurationError(
                        f"output {kind.value} target {target.root_uri!r} is shared by "
                        f"Datasets {owner!r} and {canonical_uri!r}"
                    )
            datasets.append(
                ResolvedDatasetOutputs(
                    dataset_uri=canonical_uri,
                    targets=targets,
                    cache=self.resolve_cache(canonical_uri),
                )
            )
        datasets.sort(key=lambda item: item.dataset_uri)
        collection = (
            self.resolve_collection(item.dataset_uri for item in datasets)
            if include_catalog
            else None
        )
        return ResolvedOutputPlan(tuple(datasets), collection)

    def resolve_dataset(
        self, kind: OutputKind, dataset_uri: str, *, run_id: str | None = None
    ) -> ResolvedOutputTarget:
        if kind not in {OutputKind.GOVERNANCE, OutputKind.ANNOTATION, OutputKind.DATASET}:
            raise ValueError("Dataset output routing supports governance, annotation, or dataset")
        cache_key = (kind, dataset_uri, run_id)
        cached = self._dataset_targets.get(cache_key)
        if cached is not None:
            return cached
        legacy = resolve_dataset_publication_target(
            self._stores,
            dataset_uri,
            publication_kind=kind.value,
            run_id=run_id,
            resolver=self._resolver,
        )
        binding = self._binding(kind, legacy.store_name, legacy.store)
        target = ResolvedOutputTarget(
            binding=binding,
            store_name=legacy.store_name,
            store=legacy.store,
            root_uri=legacy.root_uri,
            source_uri=legacy.source_dataset_uri,
            relative_key=_relative_store_key(legacy.root_uri, legacy.store),
        )
        self._dataset_targets[cache_key] = target
        return target

    def resolve_collection(self, dataset_uris: Iterable[str]) -> ResolvedCollectionTarget:
        if self._resolver is None:
            raise StorageConfigurationError("Catalog routing requires a storage profile")
        datasets = tuple(dict.fromkeys(dataset_uris))
        cache_key = tuple(sorted(datasets))
        cached = self._collection_targets.get(cache_key)
        if cached is not None:
            return cached
        context = self._resolver.resolve_collection(datasets)
        store_name, store = self._stores.select_for_uri(context.publish_root_uri)
        target = ResolvedCollectionTarget(
            binding=self._binding(OutputKind.CATALOG, store_name, store),
            store_name=store_name,
            store=store,
            source_root_uri=context.source_root_uri,
            root_uri=context.publish_root_uri,
            identity_path=context.identity_path,
            relative_key=_relative_store_key(context.publish_root_uri, store),
            input_roots=context.input_roots,
        )
        self._collection_targets[cache_key] = target
        return target

    def resolve_cache(self, dataset_uri: str) -> ResolvedCacheTarget | None:
        """Resolve a managed cache target with the router's compiled Dataset rules."""

        if dataset_uri in self._cache_targets:
            return self._cache_targets[dataset_uri]
        if (
            self._resolver is None
            or self._cache_binding is None
            or not self._resolver.uses_managed_cache(dataset_uri)
        ):
            self._cache_targets[dataset_uri] = None
            return None
        context = self._resolver.resolve(dataset_uri)
        relative = context.mirror_relative_path
        cache_profile = self.cache_profile
        assert cache_profile is not None
        if context.mirror_root.is_relative_to(cache_profile.local_root):
            relative = PurePosixPath(
                *context.mirror_root.relative_to(cache_profile.local_root).parts
            )
        target = ResolvedCacheTarget(
            binding=self._cache_binding,
            dataset_uri=context.dataset_uri,
            root=context.mirror_root,
            relative_key=_join_relative_key(
                self._cache_binding.relative_prefix,
                relative,
            ),
        )
        self._cache_targets[dataset_uri] = target
        return target

    def _binding(
        self,
        kind: OutputKind,
        store_name: str,
        store: ArtifactStore,
    ) -> OutputBinding:
        key = (kind, store_name)
        binding = self._bindings.get(key)
        if binding is None:
            binding = _publication_binding(
                kind,
                store_name,
                scope=_configured_store_scope(self._stores, store_name, store),
            )
            self._bindings[key] = binding
        return binding


def cache_output_binding(profile: CacheStorageProfile) -> OutputBinding:
    """Compile cache policy into the common output-binding model."""

    if not isinstance(profile, CacheStorageProfile):
        raise TypeError("profile must be a CacheStorageProfile")
    required = {
        StoreCapability.READ_WRITE,
        StoreCapability.EXACT_KEY_DELETE,
    }
    if profile.scope is StorageScope.CLUSTER_SHARED:
        required.add(StoreCapability.CROSS_NODE_VISIBILITY)
    return OutputBinding(
        kind=OutputKind.CACHE,
        scope=profile.scope,
        ownership=ResourceOwnership.FRAMEWORK_MANAGED,
        lifecycle=(
            ResourceLifecycle.RUN_SCOPED
            if profile.mode is CacheMode.RUN_SCOPED
            else ResourceLifecycle.REUSABLE
        ),
        placement=(
            ExecutionPlacement.DATA_NODE
            if profile.scope is StorageScope.NODE_LOCAL
            else ExecutionPlacement.ANY_SHARED_NODE
        ),
        required_capabilities=frozenset(required),
    )


def store_capabilities(store: ArtifactStore) -> frozenset[StoreCapability]:
    """Return capabilities declared by the concrete Store implementation."""

    capabilities = store.output_capabilities
    if not isinstance(capabilities, frozenset) or any(
        not isinstance(item, StoreCapability) for item in capabilities
    ):
        raise TypeError("ArtifactStore.output_capabilities must be a frozenset[StoreCapability]")
    return capabilities


def validate_store_capabilities(
    store: ArtifactStore,
    required: Iterable[StoreCapability],
    *,
    output_kind: OutputKind,
) -> None:
    missing = frozenset(required).difference(store_capabilities(store))
    if missing:
        values = ", ".join(sorted(item.value for item in missing))
        raise StorageConfigurationError(
            f"output {output_kind.value} requires unsupported store capabilities: {values}"
        )


def _relative_store_key(uri: str, store: ArtifactStore) -> PurePosixPath:
    relative = uri_relative_to(uri, store.root_uri)
    return PurePosixPath(relative or ".")


def _join_relative_key(prefix: PurePosixPath, suffix: PurePosixPath) -> PurePosixPath:
    if prefix == PurePosixPath("."):
        return suffix
    return prefix / suffix


def _binding_to_dict(binding: OutputBinding) -> dict[str, object]:
    return {
        "kind": binding.kind.value,
        "store_name": binding.store_name,
        "scope": binding.scope.value,
        "ownership": binding.ownership.value,
        "lifecycle": binding.lifecycle.value,
        "placement": binding.placement.value,
        "relative_prefix": binding.relative_prefix.as_posix(),
        "required_capabilities": sorted(item.value for item in binding.required_capabilities),
    }


def _target_to_dict(target: ResolvedOutputTarget) -> dict[str, object]:
    return {
        "binding": _binding_to_dict(target.binding),
        "store_name": target.store_name,
        "root_uri": target.root_uri,
        "source_uri": target.source_uri,
        "relative_key": target.relative_key.as_posix(),
    }


def _collection_target_to_dict(target: ResolvedCollectionTarget) -> dict[str, object]:
    result: dict[str, object] = {
        "binding": _binding_to_dict(target.binding),
        "store_name": target.store_name,
        "source_root_uri": target.source_root_uri,
        "root_uri": target.root_uri,
        "identity_path": target.identity_path.as_posix(),
        "relative_key": target.relative_key.as_posix(),
    }
    if len(target.input_roots) > 1:
        result["input_roots"] = list(target.input_roots)
    return result


def _cache_target_to_dict(target: ResolvedCacheTarget) -> dict[str, object]:
    return {
        "binding": _binding_to_dict(target.binding),
        "dataset_uri": target.dataset_uri,
        "root": str(target.root),
        "relative_key": target.relative_key.as_posix(),
    }


def _publication_binding(
    kind: OutputKind,
    store_name: str,
    *,
    scope: StorageScope,
) -> OutputBinding:
    # Publication/finalization is Driver-owned. A cluster-shared physical Store does
    # not imply a cross-node requirement unless a future output policy declares one.
    required = {
        StoreCapability.READ_WRITE,
        StoreCapability.ATOMIC_REPLACE,
        StoreCapability.READBACK_VERIFY,
    }
    if kind is OutputKind.CATALOG:
        required.add(StoreCapability.COMPARE_AND_SWAP)
    return OutputBinding(
        kind=kind,
        store_name=store_name,
        scope=scope,
        ownership=ResourceOwnership.FRAMEWORK_MANAGED,
        lifecycle=ResourceLifecycle.DURABLE,
        placement=ExecutionPlacement.DRIVER,
        required_capabilities=frozenset(required),
    )


def _configured_store_scope(
    stores: StoreSet,
    store_name: str,
    store: ArtifactStore,
) -> StorageScope:
    profile = stores.profile
    if profile is None:
        return store.scope
    configured = profile.stores[store_name].scope
    return StorageScope.SERVICE_SHARED if configured is None else configured


def _validate_resolved_store(
    binding: OutputBinding,
    store_name: str,
    store: ArtifactStore,
) -> None:
    if binding.store_name not in {None, store_name}:
        raise StorageConfigurationError(
            f"output {binding.kind.value} binding store {binding.store_name!r} "
            f"differs from resolved store {store_name!r}"
        )
    if store.scope is not binding.scope:
        raise StorageConfigurationError(
            f"output {binding.kind.value} binding scope {binding.scope.value} "
            f"differs from store {store_name!r} scope {store.scope.value}"
        )
    validate_store_capabilities(
        store,
        binding.required_capabilities,
        output_kind=binding.kind,
    )
