"""Explicit storage-provider registrations and named Store construction."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, TypeAlias
from urllib.parse import unquote, urlsplit

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.config import _PROVIDER_RE, PublicationMode, StorageProfile, StoreProfile
from recipe.common.storage.credentials import NodeCredentialResolver
from recipe.common.storage.errors import (
    StorageConfigurationError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.models import StorageBackend, StorageScope, canonicalize_uri
from recipe.common.storage.policy import DATASET_WRITE_ROOTS
from recipe.common.storage.protocols import PrefixDiscoveryStore
from recipe.common.storage.sources import ArtifactStoreDatasetSource, DatasetSource, SourceSet
from recipe.common.storage.transfer import TransferBudget


class CredentialResolver(Protocol):
    """Resolve runtime-only credentials by profile/provider/auth strategy."""

    def resolve(
        self,
        profile_name: str,
        *,
        provider: str,
        auth_strategy: str | None = None,
    ) -> Mapping[str, str]: ...


class RejectingCredentialResolver:
    def resolve(
        self,
        profile_name: str,
        *,
        provider: str,
        auth_strategy: str | None = None,
    ) -> Mapping[str, str]:
        del auth_strategy
        raise StorageConfigurationError(
            f"credential profile {profile_name!r} for provider {provider!r} has no resolver"
        )


class MappingCredentialResolver:
    def __init__(self, profiles: Mapping[str, Mapping[str, str]]) -> None:
        self._profiles = {
            name: MappingProxyType(dict(credentials)) for name, credentials in profiles.items()
        }

    def resolve(
        self,
        profile_name: str,
        *,
        provider: str,
        auth_strategy: str | None = None,
    ) -> Mapping[str, str]:
        del auth_strategy
        try:
            credentials = self._profiles[profile_name]
        except KeyError as error:
            raise StorageConfigurationError(
                f"unknown credential profile {profile_name!r} for provider {provider!r}"
            ) from error
        for name, value in credentials.items():
            if not isinstance(name, str) or not isinstance(value, str) or not value:
                raise StorageConfigurationError(
                    f"credential profile {profile_name!r} must contain non-empty strings"
                )
        return credentials


StorageProviderFactory = Callable[[StoreProfile, Mapping[str, str], TransferBudget], ArtifactStore]
DatasetSourceFactory = Callable[[StoreProfile, Mapping[str, str], TransferBudget], DatasetSource]
SourceProfileFreezer = Callable[[StoreProfile, Mapping[str, str]], StoreProfile]
SourceProfileRestorer = Callable[[StoreProfile, StoreProfile], StoreProfile]
ProfileValidator: TypeAlias = Callable[[StoreProfile], None]
CredentialStrategyValidator: TypeAlias = Callable[[StoreProfile, Mapping[str, str]], None]
StoreQualifier: TypeAlias = Callable[[ArtifactStore], object]


def _noop_profile_validator(profile: StoreProfile) -> None:
    del profile


def _noop_credential_validator(
    profile: StoreProfile,
    credentials: Mapping[str, str],
) -> None:
    del profile, credentials


def _unsupported_qualifier(store: ArtifactStore) -> object:
    del store
    raise UnsupportedStorageCapabilityError("provider has no storage qualifier")


@dataclass(frozen=True, slots=True)
class StorageProviderRegistration:
    """Frozen provider identity, validation, build, and qualification hooks."""

    name: str
    uri_schemes: frozenset[str]
    backend: StorageBackend
    contract_id: str
    implementation_version: str
    build: StorageProviderFactory | None = None
    build_source: DatasetSourceFactory | None = None
    freeze_source: SourceProfileFreezer | None = None
    restore_source: SourceProfileRestorer | None = None
    validate_profile: ProfileValidator = _noop_profile_validator
    validate_credential_strategy: CredentialStrategyValidator = _noop_credential_validator
    qualify: StoreQualifier = _unsupported_qualifier
    default_auth_strategy: str = "none"

    def __post_init__(self) -> None:
        if self.build is None and self.build_source is None:
            raise StorageConfigurationError("provider requires output or Dataset source capability")
        if _PROVIDER_RE.fullmatch(self.name) is None:
            raise StorageConfigurationError("provider name must be non-empty and stable")
        if not self.contract_id.strip():
            raise StorageConfigurationError("provider contract_id must be non-empty")
        if not self.implementation_version.strip():
            raise StorageConfigurationError("provider implementation_version must be non-empty")
        if not isinstance(self.backend, StorageBackend):
            raise StorageConfigurationError("provider backend must be a StorageBackend")
        if not self.default_auth_strategy.strip():
            raise StorageConfigurationError("default_auth_strategy must be non-empty")
        for scheme in self.uri_schemes:
            if not scheme or scheme.lower() != scheme:
                raise StorageConfigurationError("provider URI schemes must be lowercase")
            if self.backend is StorageBackend.POSIX and scheme != "file":
                raise StorageConfigurationError("POSIX providers may own only file://")
            if self.backend is StorageBackend.OBJECT and scheme == "file":
                raise StorageConfigurationError("object providers must not own file://")

    def effective_auth_strategy(self, profile: StoreProfile) -> str:
        return profile.auth_strategy or self.default_auth_strategy


class StorageProviderRegistry:
    """Composition-root registry; no import-path or entry-point discovery occurs."""

    def __init__(self) -> None:
        self._registrations: dict[str, StorageProviderRegistration] = {}
        self._scheme_owners: dict[str, str] = {}
        self._frozen = False

    def register(self, registration: StorageProviderRegistration) -> None:
        if self._frozen:
            raise StorageConfigurationError("storage provider registry is frozen")
        if not isinstance(registration, StorageProviderRegistration):
            raise TypeError("registration must be a StorageProviderRegistration")
        if registration.name in self._registrations:
            raise StorageConfigurationError(
                f"storage provider {registration.name!r} is already registered"
            )
        for scheme in registration.uri_schemes:
            owner = self._scheme_owners.get(scheme)
            if owner is not None:
                raise StorageConfigurationError(
                    f"storage URI scheme {scheme!r} is already owned by provider {owner!r}"
                )
        self._registrations[registration.name] = registration
        for scheme in registration.uri_schemes:
            self._scheme_owners[scheme] = registration.name

    def freeze(self) -> StorageProviderRegistry:
        self._frozen = True
        return self

    def with_registration(
        self,
        registration: StorageProviderRegistration,
    ) -> StorageProviderRegistry:
        """Return a new frozen registry with one explicit additive registration."""

        extended = StorageProviderRegistry()
        for existing in self._registrations.values():
            extended.register(existing)
        extended.register(registration)
        return extended.freeze()

    @property
    def frozen(self) -> bool:
        return self._frozen

    def require(self, name: str) -> StorageProviderRegistration:
        try:
            return self._registrations[name]
        except KeyError as error:
            known = ", ".join(sorted(self._registrations)) or "<none>"
            raise StorageConfigurationError(
                f"unknown storage provider {name!r}; registered providers: {known}"
            ) from error

    def registration_for_scheme(self, scheme: str) -> StorageProviderRegistration:
        try:
            owner = self._scheme_owners[scheme]
        except KeyError as error:
            raise StorageConfigurationError(
                f"unregistered storage URI scheme {scheme!r}"
            ) from error
        return self.require(owner)

    def validate_profile(self, profile: StoreProfile) -> StorageProviderRegistration:
        registration = self.require(profile.provider)
        if profile.root_uri is not None and registration.uri_schemes:
            scheme = urlsplit(profile.root_uri).scheme
            if scheme not in registration.uri_schemes:
                owned = ", ".join(sorted(registration.uri_schemes))
                raise StorageConfigurationError(
                    f"provider {profile.provider!r} requires one of these URI schemes: {owned}"
                )
        registration.validate_profile(profile)
        if registration.backend is StorageBackend.OBJECT:
            options = profile.options
            prefixes = options.get("write_prefixes")
            if prefixes is not None:
                if not isinstance(prefixes, (list, tuple)) or not all(
                    isinstance(prefix, str) for prefix in prefixes
                ):
                    raise StorageConfigurationError("write_prefixes must be a list of strings")
                from recipe.common.storage.policy import validate_dataset_policy_prefixes

                mode = options.get("write_prefix_mode", "store_relative")
                if not isinstance(mode, str):
                    raise StorageConfigurationError("write_prefix_mode must be a string")
                try:
                    validate_dataset_policy_prefixes(prefixes, mode=mode)
                except ValueError as error:
                    raise StorageConfigurationError(f"invalid write_prefixes: {error}") from error
        return registration

    def build(
        self,
        profile: StoreProfile,
        credentials: CredentialResolver,
        transfer_budget: TransferBudget,
    ) -> ArtifactStore:
        if not self._frozen:
            raise StorageConfigurationError("storage provider registry must be frozen before build")
        registration = self.validate_profile(profile)
        if registration.build is None:
            raise StorageConfigurationError(
                f"provider {registration.name!r} does not support Artifact output"
            )
        resolved = self._resolved_credentials(profile, registration, credentials)
        store = registration.build(profile, resolved, transfer_budget)
        if store.backend is not registration.backend:
            raise StorageConfigurationError(
                f"provider {registration.name!r} built a Store with a different backend"
            )
        if registration.backend is StorageBackend.OBJECT:
            from recipe.common.storage.policy import validate_dataset_policy_prefixes

            prefixes = getattr(store, "write_prefixes", None)
            if prefixes is not None:
                mode = getattr(store, "write_prefix_mode", "store_relative")
                try:
                    validate_dataset_policy_prefixes(prefixes, mode=mode)
                except ValueError as error:
                    raise StorageConfigurationError(
                        f"provider {registration.name!r} built an invalid storage policy: {error}"
                    ) from error
        return store

    def build_source(
        self,
        profile: StoreProfile,
        credentials: CredentialResolver,
        transfer_budget: TransferBudget,
    ) -> DatasetSource:
        if not self._frozen:
            raise StorageConfigurationError("storage provider registry must be frozen before build")
        registration = self.validate_profile(profile)
        resolved = self._resolved_credentials(profile, registration, credentials)
        return self._build_source_resolved(profile, resolved, transfer_budget)

    def _build_source_resolved(
        self,
        profile: StoreProfile,
        resolved: Mapping[str, str],
        transfer_budget: TransferBudget,
    ) -> DatasetSource:
        registration = self.validate_profile(profile)
        if registration.build_source is None:
            raise StorageConfigurationError(
                f"provider {registration.name!r} does not support Dataset sources"
            )
        registration.validate_credential_strategy(profile, resolved)
        source = registration.build_source(profile, resolved, transfer_budget)
        if not isinstance(source, DatasetSource) or not isinstance(source, PrefixDiscoveryStore):
            raise StorageConfigurationError(
                f"provider {registration.name!r} built an incomplete Dataset source"
            )
        if source.backend is not registration.backend:
            raise StorageConfigurationError(
                f"provider {registration.name!r} built a source with a different backend"
            )
        return source

    @staticmethod
    def _resolved_credentials(
        profile: StoreProfile,
        registration: StorageProviderRegistration,
        resolver: CredentialResolver,
    ) -> Mapping[str, str]:
        resolved: Mapping[str, str] = MappingProxyType({})
        if profile.credential_profile is not None:
            resolved = MappingProxyType(
                dict(
                    resolver.resolve(
                        profile.credential_profile,
                        provider=profile.provider,
                        auth_strategy=registration.effective_auth_strategy(profile),
                    )
                )
            )
        registration.validate_credential_strategy(profile, resolved)
        return resolved

    @property
    def provider_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._registrations))


@dataclass(frozen=True, slots=True)
class StoreSet(Mapping[str, ArtifactStore]):
    stores: Mapping[str, ArtifactStore]
    profile: StorageProfile | None = None
    transfer_budget: TransferBudget | None = None
    registry: StorageProviderRegistry | None = None
    sources: SourceSet | None = None
    training_mount: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stores", MappingProxyType(dict(self.stores)))
        if self.training_mount is not None:
            object.__setattr__(self, "training_mount", MappingProxyType(dict(self.training_mount)))
        if self.profile is not None and not isinstance(self.profile, StorageProfile):
            raise TypeError("profile must be a StorageProfile or null")
        if self.transfer_budget is not None and not isinstance(
            self.transfer_budget, TransferBudget
        ):
            raise TypeError("transfer_budget must be a TransferBudget or null")
        if self.registry is not None and not self.registry.frozen:
            raise TypeError("StoreSet registry must be frozen")
        if self.sources is not None and not isinstance(self.sources, SourceSet):
            raise TypeError("StoreSet sources must be a SourceSet or null")
        if self.sources is None:
            projected: dict[str, DatasetSource] = {}
            seen_roots: set[str] = set()
            for name in sorted(self.stores):
                store = self.stores[name]
                if store.root_uri in seen_roots:
                    continue
                projected[name] = ArtifactStoreDatasetSource(store)
                seen_roots.add(store.root_uri)
            object.__setattr__(
                self,
                "sources",
                SourceSet(projected),
            )

    def __getitem__(self, name: str) -> ArtifactStore:
        return self.stores[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.stores)

    def __len__(self) -> int:
        return len(self.stores)

    def require(self, name: str) -> ArtifactStore:
        try:
            return self.stores[name]
        except KeyError as error:
            raise StorageConfigurationError(
                f"required named store {name!r} is not configured"
            ) from error

    def close(self, *, wait: bool = True) -> None:
        with ExitStack() as stack:
            if self.transfer_budget is not None:
                stack.callback(self.transfer_budget.close, wait=wait)
            for store in {id(store): store for store in self.stores.values()}.values():
                stack.callback(store.close, wait=wait)
            stack.callback(self.source_set.close, wait=wait)

    def select_for_uri(self, uri: str) -> tuple[str, ArtifactStore]:
        matches: list[tuple[int, str, ArtifactStore]] = []
        for name, store in self.stores.items():
            try:
                candidate = canonicalize_uri(uri, backend=store.backend)
            except (TypeError, ValueError):
                continue
            if candidate != uri or not _uri_is_within_root(
                candidate, store.root_uri, store.backend
            ):
                continue
            matches.append((_root_specificity(store.root_uri, store.backend), name, store))
        if not matches:
            raise StorageConfigurationError(
                f"no configured storage root contains dataset URI {uri!r}"
            )
        longest = max(item[0] for item in matches)
        winners = [(name, store) for length, name, store in matches if length == longest]
        if len(winners) != 1:
            names = ", ".join(sorted(name for name, _ in winners))
            raise StorageConfigurationError(
                f"multiple equally specific storage roots match dataset URI {uri!r}: {names}"
            )
        return winners[0]

    @property
    def source_set(self) -> SourceSet:
        assert self.sources is not None
        return self.sources

    def is_discovery_excluded(self, uri: str) -> bool:
        """Match canonical directory URIs before Reader discovery performs I/O."""

        return self.profile is not None and any(
            uri == root or uri.startswith(root.rstrip("/") + "/")
            for root in self.profile.discovery_exclude_paths
        )

    def source_bindings(self, roots: Iterable[str]) -> dict[str, dict[str, object]]:
        """Secret-free explicit source identities for remote metadata recovery."""

        if self.profile is None:
            return {}
        roots = tuple(roots)
        bindings: dict[str, dict[str, object]] = {
            root: {"discovery_exclude_paths": list(self.profile.discovery_exclude_paths)}
            for root in roots
            if self.profile.discovery_exclude_paths
        }
        if self.registry is None:
            return bindings
        for root in roots:
            name, _ = self.source_set.select_for_uri(root)
            configured = self.profile.sources.get(name)
            if configured is None:
                continue
            registration = self.registry.require(configured.provider)
            bindings[root] = {
                **bindings.get(root, {}),
                "provider": configured.provider,
                "contract_id": registration.contract_id,
                "root_uri": configured.root_uri,
                "scope": StorageScope.SERVICE_SHARED.value
                if configured.scope is None
                else configured.scope.value,
                "auth_strategy": (
                    "none"
                    if configured.credential_profile is None
                    else registration.effective_auth_strategy(configured)
                ),
                "credential_profile": configured.credential_profile,
                "options": dict(configured.options),
            }
        return dict(sorted(bindings.items()))


class StorageFactory:
    def __init__(
        self,
        registry: StorageProviderRegistry,
        *,
        credentials: CredentialResolver | None = None,
    ) -> None:
        if not registry.frozen:
            raise StorageConfigurationError("storage provider registry must be frozen before build")
        self._registry = registry
        self._credentials = credentials or RejectingCredentialResolver()

    def build(
        self,
        profile: StorageProfile,
        *,
        expected_training_target: Mapping[str, object] | None = None,
    ) -> StoreSet:
        training_mount = None
        if profile.training is not None and profile.training.require_nas_mount:
            from recipe.common.storage.nas_mount import require_nas_mount

            root = profile.stores[profile.training.store].root_uri
            assert root is not None
            training_mount = require_nas_mount(root)
        if expected_training_target is not None:
            if profile.training is None:
                raise StorageConfigurationError("Training Worker lacks its target profile")
            target = profile.stores[profile.training.store]
            observed = {
                "provider": target.provider,
                "root_uri": target.root_uri,
                "nas_mount": training_mount,
            }
            if observed != dict(expected_training_target):
                raise StorageConfigurationError("Training Worker target differs from Driver")
        if profile.publication is None or profile.publication.mode is PublicationMode.SIDECAR:
            for route in profile.datasets:
                root = route.source_root_uri
                if root is None:
                    continue
                for source in profile.sources.values():
                    if (
                        source.root_uri is not None
                        and _uri_is_within_root(root, source.root_uri, StorageBackend.OBJECT)
                        and self._registry.require(source.provider).build is None
                    ):
                        raise StorageConfigurationError(
                            "read-only Dataset source requires unified publication"
                        )
        unbound = sorted(
            name for name, store_profile in profile.stores.items() if store_profile.root_uri is None
        )
        if unbound:
            names = ", ".join(unbound)
            raise StorageConfigurationError(
                f"storage stores must be bound to root_uri before construction: {names}"
            )
        transfer_budget = TransferBudget(profile.transfer)
        stores: dict[str, ArtifactStore] = {}
        sources: dict[str, DatasetSource] = {}
        try:
            frozen_sources: dict[str, StoreProfile] = {}
            source_credentials: dict[str, Mapping[str, str]] = {}
            for name, source_profile in profile.sources.items():
                registration = self._registry.validate_profile(source_profile)
                resolved = self._registry._resolved_credentials(
                    source_profile, registration, self._credentials
                )
                frozen = source_profile
                if registration.freeze_source is not None:
                    frozen = registration.freeze_source(source_profile, resolved)
                frozen_sources[name] = frozen
                source_credentials[name] = resolved
            profile = replace(profile, sources=frozen_sources)
            for name, store_profile in profile.stores.items():
                stores[name] = self._registry.build(
                    store_profile, self._credentials, transfer_budget
                )
            for name, source_profile in profile.sources.items():
                sources[name] = self._registry._build_source_resolved(
                    source_profile, source_credentials[name], transfer_budget
                )
            seen_roots = {source.root_uri for source in sources.values()}
            for name in sorted(stores):
                store = stores[name]
                if store.root_uri in seen_roots:
                    continue
                alias = f"store_{name}"
                if alias in sources:
                    raise StorageConfigurationError(
                        f"Dataset source name {alias!r} conflicts with Store {name!r}"
                    )
                sources[alias] = ArtifactStoreDatasetSource(store)
                seen_roots.add(store.root_uri)
            source_set = SourceSet(sources)
        except BaseException:
            try:
                with ExitStack() as cleanup:
                    cleanup.callback(transfer_budget.close, wait=False)
                    for store in stores.values():
                        cleanup.callback(store.close, wait=False)
                    for built_source in sources.values():
                        cleanup.callback(built_source.close, wait=False)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Storage construction resource cleanup failed"
                )
            raise
        return StoreSet(
            stores,
            profile=profile,
            transfer_budget=transfer_budget,
            registry=self._registry,
            sources=source_set,
            training_mount=training_mount,
        )


def restore_frozen_source_profiles(
    profile: StorageProfile,
    previous: StorageProfile,
    registry: StorageProviderRegistry,
) -> StorageProfile:
    """Reuse the Run's source commit while validating current source settings."""

    if profile.discovery_exclude_paths != previous.discovery_exclude_paths:
        raise StorageConfigurationError(
            "storage.discovery_exclude_paths changed during Run recovery; start a new Run"
        )
    if set(profile.sources) != set(previous.sources):
        raise StorageConfigurationError("Dataset source bindings changed during Run recovery")
    restored: dict[str, StoreProfile] = {}
    for name, current in profile.sources.items():
        frozen = previous.sources[name]
        if current.provider != frozen.provider:
            raise StorageConfigurationError("Dataset source provider changed during Run recovery")
        registration = registry.require(current.provider)
        if registration.restore_source is None:
            if current != frozen:
                raise StorageConfigurationError(
                    f"Dataset source {name!r} changed during Run recovery"
                )
            restored[name] = current
        else:
            restored[name] = registration.restore_source(current, frozen)
    return replace(profile, sources=restored)


@contextmanager
def configuration_sources(
    storage: StorageProfile | None,
    registry: StorageProviderRegistry,
    environment: Mapping[str, str],
    *,
    stores: StoreSet | None = None,
) -> Iterator[Callable[[], StoreSet]]:
    """Lazily borrow or own sources only while freezing external configuration."""
    with ExitStack() as stack:
        resolved = stores

        def source_stores() -> StoreSet:
            nonlocal resolved
            if resolved is None:
                if storage is None:
                    raise ConfigurationError("external configuration requires source storage")
                resolved = StorageFactory(
                    registry, credentials=NodeCredentialResolver(environment)
                ).build(storage)
                stack.callback(resolved.close)
            return resolved

        yield source_stores


def create_default_storage_registry(
    *, include_oss: bool = True, include_modelscope: bool = True
) -> StorageProviderRegistry:
    """Compose independent output and Dataset source providers at startup."""

    registry = StorageProviderRegistry()
    registry.register(
        StorageProviderRegistration(
            name="posix",
            uri_schemes=frozenset({"file"}),
            backend=StorageBackend.POSIX,
            contract_id="roboflywheel.posix.v1",
            implementation_version="builtin",
            build=_build_posix,
            build_source=_build_posix_source,
            validate_profile=_validate_posix_profile,
            default_auth_strategy="none",
        )
    )
    if include_oss:
        from recipe.common.storage.preflight import probe_object_store

        registry.register(
            StorageProviderRegistration(
                name="aliyun_oss",
                uri_schemes=frozenset({"oss"}),
                backend=StorageBackend.OBJECT,
                contract_id="roboflywheel.aliyun-oss.v1",
                implementation_version="builtin",
                build=_build_aliyun_oss,
                build_source=_build_aliyun_source,
                validate_profile=_validate_aliyun_profile,
                validate_credential_strategy=_validate_aliyun_credentials,
                qualify=probe_object_store,
                default_auth_strategy="access_key",
            )
        )
    if include_modelscope:
        from recipe.common.storage.providers.modelscope import (
            build_modelscope_source,
            freeze_modelscope_profile,
            restore_modelscope_profile,
            validate_modelscope_profile,
        )

        registry.register(
            StorageProviderRegistration(
                name="modelscope",
                uri_schemes=frozenset({"modelscope"}),
                backend=StorageBackend.OBJECT,
                contract_id="roboflywheel.modelscope-dataset-source.v1",
                implementation_version="builtin",
                build_source=build_modelscope_source,
                freeze_source=freeze_modelscope_profile,
                restore_source=restore_modelscope_profile,
                validate_profile=validate_modelscope_profile,
                default_auth_strategy="token",
            )
        )
    return registry.freeze()


def _validate_posix_profile(profile: StoreProfile) -> None:
    _checked_options(profile, {"create"})
    if profile.scope not in {StorageScope.NODE_LOCAL, StorageScope.CLUSTER_SHARED}:
        raise StorageConfigurationError("POSIX profile requires node_local or cluster_shared scope")
    if profile.credential_profile is not None:
        raise StorageConfigurationError("POSIX profile must not configure credential_profile")
    if (profile.auth_strategy or "none") != "none":
        raise StorageConfigurationError("POSIX profile auth_strategy must be none")


def _validate_aliyun_profile(profile: StoreProfile) -> None:
    _checked_options(
        profile,
        {
            "conditional_replace",
            "endpoint",
            "multipart_checkpoint_root",
            "write_prefix_mode",
            "write_prefixes",
        },
    )
    strategy = profile.auth_strategy or "access_key"
    if strategy not in {"access_key", "sts"}:
        raise StorageConfigurationError("aliyun_oss auth_strategy must be access_key or sts")
    if profile.credential_profile is None:
        raise StorageConfigurationError("aliyun_oss profile requires credential_profile")


def _validate_aliyun_credentials(
    profile: StoreProfile,
    credentials: Mapping[str, str],
) -> None:
    assert profile.credential_profile is not None
    _required_credential(credentials, "access_key_id", profile.credential_profile)
    _required_credential(credentials, "access_key_secret", profile.credential_profile)
    strategy = profile.auth_strategy or "access_key"
    token = credentials.get("security_token")
    if strategy == "sts" and not token:
        raise StorageConfigurationError(
            f"credential profile {profile.credential_profile!r} requires 'security_token'"
        )
    if strategy == "access_key" and token:
        raise StorageConfigurationError(
            f"credential profile {profile.credential_profile!r} must not contain "
            "'security_token' for access_key auth"
        )


def _build_posix(
    profile: StoreProfile,
    credentials: Mapping[str, str],
    transfer_budget: TransferBudget,
) -> ArtifactStore:
    from recipe.common.storage.providers.posix import PosixArtifactStore

    del credentials, transfer_budget
    root_uri = _bound_root_uri(profile)
    options = _checked_options(profile, {"create"})
    create = _bool_option(options, "create", default=False)
    root = Path(unquote(urlsplit(root_uri).path))
    assert profile.scope is not None
    return PosixArtifactStore(root, scope=profile.scope, create=create)


def _build_posix_source(
    profile: StoreProfile,
    credentials: Mapping[str, str],
    transfer_budget: TransferBudget,
) -> DatasetSource:
    return ArtifactStoreDatasetSource(
        _build_posix(profile, credentials, transfer_budget), owned=True
    )


def _build_aliyun_oss(
    profile: StoreProfile,
    credentials: Mapping[str, str],
    transfer_budget: TransferBudget,
) -> ArtifactStore:
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport, OssArtifactStore

    root_uri = _bound_root_uri(profile)
    options = _checked_options(
        profile,
        {
            "conditional_replace",
            "endpoint",
            "multipart_checkpoint_root",
            "write_prefix_mode",
            "write_prefixes",
        },
    )
    endpoint = _string_option(options, "endpoint", required=True)
    multipart_checkpoint_root = _string_option(options, "multipart_checkpoint_root", required=True)
    assert endpoint is not None and multipart_checkpoint_root is not None
    assert profile.credential_profile is not None
    resolved = credentials
    bucket = urlsplit(root_uri).hostname or ""
    transport = AliyunOss2Transport.from_credentials(
        endpoint=endpoint,
        bucket=bucket,
        access_key_id=_required_credential(resolved, "access_key_id", profile.credential_profile),
        access_key_secret=_required_credential(
            resolved, "access_key_secret", profile.credential_profile
        ),
        security_token=resolved.get("security_token"),
        conditional_replace=False,
        multipart_threshold_bytes=transfer_budget.profile.multipart_upload_threshold_bytes,
        multipart_checkpoint_root=Path(multipart_checkpoint_root),
        transfer_budget=transfer_budget,
    )
    write_prefixes = (
        _string_list_option(options, "write_prefixes", required=True, allow_empty=True)
        if "write_prefixes" in options
        else DATASET_WRITE_ROOTS
    )
    return OssArtifactStore(
        root_uri,
        transport=transport,
        write_prefixes=write_prefixes,
        write_prefix_mode=_write_prefix_mode_option(options),
    )


def _build_aliyun_source(
    profile: StoreProfile,
    credentials: Mapping[str, str],
    transfer_budget: TransferBudget,
) -> DatasetSource:
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport, OssArtifactStore

    root_uri = _bound_root_uri(profile)
    options = _checked_options(profile, {"endpoint"})
    endpoint = _string_option(options, "endpoint", required=True)
    assert endpoint is not None and profile.credential_profile is not None
    transport = AliyunOss2Transport.from_credentials(
        endpoint=endpoint,
        bucket=urlsplit(root_uri).hostname or "",
        access_key_id=_required_credential(
            credentials, "access_key_id", profile.credential_profile
        ),
        access_key_secret=_required_credential(
            credentials, "access_key_secret", profile.credential_profile
        ),
        security_token=credentials.get("security_token"),
        transfer_budget=transfer_budget,
    )
    return ArtifactStoreDatasetSource(
        OssArtifactStore(root_uri, transport=transport, write_prefixes=()),
        owned=True,
    )


def _bound_root_uri(profile: StoreProfile) -> str:
    if profile.root_uri is None:
        raise StorageConfigurationError(
            f"{profile.provider} storage profile must be bound to root_uri before construction"
        )
    return profile.root_uri


def _write_prefix_mode_option(options: Mapping[str, object]) -> str:
    mode = _string_option(options, "write_prefix_mode")
    if mode is None:
        return "store_relative"
    if mode not in {"store_relative", "dataset_relative"}:
        raise StorageConfigurationError(
            "storage option 'write_prefix_mode' must be store_relative or dataset_relative"
        )
    return mode


def _checked_options(profile: StoreProfile, allowed: set[str]) -> Mapping[str, object]:
    unknown = sorted(set(profile.options) - allowed)
    if unknown:
        raise StorageConfigurationError(
            f"provider {profile.provider!r} has unknown options: {', '.join(unknown)}"
        )
    return profile.options


def _bool_option(options: Mapping[str, object], name: str, *, default: bool) -> bool:
    value = options.get(name, default)
    if not isinstance(value, bool):
        raise StorageConfigurationError(f"storage option {name!r} must be boolean")
    return value


def _string_option(
    options: Mapping[str, object],
    name: str,
    *,
    required: bool = False,
) -> str | None:
    value = options.get(name)
    if value is None:
        if required:
            raise StorageConfigurationError(f"storage option {name!r} is required")
        return None
    if not isinstance(value, str) or not value:
        raise StorageConfigurationError(f"storage option {name!r} must be a non-empty string")
    return value


def _string_list_option(
    options: Mapping[str, object],
    name: str,
    *,
    required: bool = False,
    allow_empty: bool = False,
) -> tuple[str, ...] | None:
    value = options.get(name)
    if value is None:
        if required:
            raise StorageConfigurationError(f"storage option {name!r} is required")
        return None
    if not isinstance(value, list) or (not value and not allow_empty):
        raise StorageConfigurationError(
            f"storage option {name!r} must be a non-empty list of strings"
        )
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise StorageConfigurationError(f"storage option {name!r} must contain non-empty strings")
    return tuple(value)


def _required_credential(
    credentials: Mapping[str, str],
    name: str,
    profile_name: str,
) -> str:
    value = credentials.get(name)
    if not value:
        raise StorageConfigurationError(f"credential profile {profile_name!r} requires {name!r}")
    return value


def _uri_is_within_root(uri: str, root_uri: str, backend: StorageBackend) -> bool:
    if backend is StorageBackend.POSIX:
        candidate = Path(unquote(urlsplit(uri).path))
        root = Path(unquote(urlsplit(root_uri).path))
        try:
            candidate.relative_to(root)
        except ValueError:
            return False
        return True
    candidate_parts = urlsplit(uri)
    root_parts = urlsplit(root_uri)
    if (candidate_parts.scheme, candidate_parts.hostname) != (
        root_parts.scheme,
        root_parts.hostname,
    ):
        return False
    candidate_key = unquote(candidate_parts.path.lstrip("/"))
    root_key = unquote(root_parts.path.lstrip("/")).rstrip("/")
    return not root_key or candidate_key == root_key or candidate_key.startswith(f"{root_key}/")


def _root_specificity(root_uri: str, backend: StorageBackend) -> int:
    parsed = urlsplit(root_uri)
    if backend is StorageBackend.POSIX:
        return len(Path(unquote(parsed.path)).parts)
    return len(tuple(part for part in unquote(parsed.path).split("/") if part))
