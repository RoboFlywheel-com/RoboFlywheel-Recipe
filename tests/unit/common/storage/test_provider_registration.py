from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from tests.deployment_fixtures import deployment_document
from tests.storage_fakes import FakeOssTransport

from recipe.cli.verify import verify_storage
from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    MappingCredentialResolver,
    OutputRouter,
    PolicyObjectArtifactStore,
    QualificationReceipt,
    StorageBackend,
    StorageConfigurationError,
    StorageFactory,
    StoragePlan,
    StoragePolicy,
    StorageProfile,
    StorageProviderRegistration,
    StorageProviderRegistry,
    StorageScope,
    StoreCapability,
    StoreProfile,
    StoreSet,
    TransferBudget,
    configuration_sources,
    create_default_storage_registry,
    probe_object_store,
    run_bound_store_smoke_checks,
    run_store_smoke_check,
)
from recipe.common.storage.sources import ArtifactStoreDatasetSource
from recipe.deployment import DeploymentProfile
from recipe.govern.execution import RunRequest, prepare_govern
from recipe.govern.runtime import RuntimeBootstrapCompiler, RuntimeContextCompiler
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.readers.lerobot_remote import RemoteEpisodeFieldsLoader


def _second_registration(
    transport: FakeOssTransport,
    *,
    implementation_version: str = "test-1",
) -> StorageProviderRegistration:
    def validate(profile: StoreProfile) -> None:
        unknown = set(profile.options) - {"write_prefixes"}
        if unknown:
            raise StorageConfigurationError(
                "second provider has unknown options: " + ", ".join(sorted(unknown))
            )
        if (profile.auth_strategy or "anonymous") != "anonymous":
            raise StorageConfigurationError("second provider requires anonymous auth")

    def build(
        profile: StoreProfile,
        credentials: object,
        transfer_budget: TransferBudget,
    ) -> PolicyObjectArtifactStore:
        del credentials, transfer_budget
        assert profile.root_uri is not None
        prefixes = profile.options.get("write_prefixes")
        assert prefixes is None or isinstance(prefixes, list)
        return PolicyObjectArtifactStore(
            profile.root_uri,
            transport=transport,
            scheme="blobx",
            policy=StoragePolicy(
                write_prefixes=None if prefixes is None else tuple(prefixes),
                allow_exact_key_delete=False,
            ),
        )

    return StorageProviderRegistration(
        name="second_object",
        uri_schemes=frozenset({"blobx"}),
        backend=StorageBackend.OBJECT,
        contract_id="test.second-object.v1",
        implementation_version=implementation_version,
        build=build,
        validate_profile=validate,
        qualify=probe_object_store,
        default_auth_strategy="anonymous",
        build_source=lambda profile, credentials, budget: ArtifactStoreDatasetSource(
            build(profile, credentials, budget), owned=True
        ),
    )


def _profile() -> StorageProfile:
    return StorageProfile.from_dict(
        {
            "stores": {
                "datasets": {
                    "provider": "second_object",
                    "root_uri": "blobx://sample-bucket/repositories",
                    "auth_strategy": "anonymous",
                    "options": {},
                }
            },
            "datasets": [
                {
                    "source_root_uri": "blobx://sample-bucket/repositories",
                    "publish_root_uri": "blobx://sample-bucket/repositories",
                }
            ],
        }
    )


def test_registration_freeze_and_scheme_ownership_are_enforced() -> None:
    registration = _second_registration(FakeOssTransport())
    registry = StorageProviderRegistry()
    registry.register(registration)

    with pytest.raises(StorageConfigurationError, match="already registered"):
        registry.register(registration)
    with pytest.raises(StorageConfigurationError, match="already owned"):
        registry.register(replace(registration, name="scheme_collision"))

    registry.freeze()
    with pytest.raises(StorageConfigurationError, match="registry is frozen"):
        registry.register(replace(registration, name="late", uri_schemes=frozenset({"late"})))


def test_arbitrary_registered_object_scheme_builds_with_effective_policy() -> None:
    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )

    stores = StorageFactory(registry, credentials=MappingCredentialResolver({})).build(_profile())
    store = stores.require("datasets")

    assert store.root_uri == "blobx://sample-bucket/repositories"
    assert StoreCapability.EXACT_KEY_DELETE not in store.output_capabilities
    descriptor = StoragePlan.from_stores(stores, source="test").stores["datasets"]
    assert descriptor.provider == "second_object"
    assert descriptor.contract_id == "test.second-object.v1"
    assert descriptor.auth_strategy == "anonymous"
    assert descriptor.implementation_version == "test-1"
    assert len(descriptor.provider_profile_fingerprint) == 64


def test_unregistered_provider_scheme_and_unknown_option_fail_before_build() -> None:
    with pytest.raises(StorageConfigurationError, match="unknown storage provider"):
        StorageFactory(create_default_storage_registry()).build(_profile())

    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    wrong_scheme = replace(
        _profile().stores["datasets"],
        root_uri="otherx://sample-bucket/repositories",
    )
    with pytest.raises(StorageConfigurationError, match="requires one of these URI schemes"):
        StorageFactory(registry).build(StorageProfile(stores={"datasets": wrong_scheme}))
    unknown_option = replace(_profile().stores["datasets"], options={"surprise": True})
    with pytest.raises(StorageConfigurationError, match="unknown options"):
        StorageFactory(registry).build(StorageProfile(stores={"datasets": unknown_option}))
    invalid_prefix = replace(_profile().stores["datasets"], options={"write_prefixes": ["outside"]})
    with pytest.raises(StorageConfigurationError, match="reserved roots"):
        StorageFactory(registry).build(StorageProfile(stores={"datasets": invalid_prefix}))


def test_registry_rejects_invalid_policy_returned_by_second_provider() -> None:
    registration = _second_registration(FakeOssTransport())
    invalid_store = PolicyObjectArtifactStore(
        "blobx://sample-bucket/repositories",
        transport=FakeOssTransport(),
        scheme="blobx",
        policy=StoragePolicy(write_prefixes=("outside",)),
    )
    registry = create_default_storage_registry().with_registration(
        replace(registration, build=lambda profile, credentials, budget: invalid_store)
    )
    with pytest.raises(StorageConfigurationError, match="invalid storage policy"):
        StorageFactory(registry).build(_profile())


def test_builtin_aliyun_registration_preserves_access_key_default_and_supports_sts() -> None:
    registration = create_default_storage_registry().require("aliyun_oss")
    base = StoreProfile(
        provider="aliyun_oss",
        root_uri="oss://sample-bucket/repositories",
        scope=StorageScope.SERVICE_SHARED,
        credential_profile="oss-profile",
        options={
            "endpoint": "https://oss.example.invalid",
            "multipart_checkpoint_root": "/tmp/checkpoints",
            "conditional_replace": True,
        },
    )
    registration.validate_profile(base)
    registration.validate_credential_strategy(
        base,
        {"access_key_id": "id", "access_key_secret": "secret"},
    )
    with pytest.raises(StorageConfigurationError, match="must not contain"):
        registration.validate_credential_strategy(
            base,
            {
                "access_key_id": "id",
                "access_key_secret": "secret",
                "security_token": "token",
            },
        )

    sts = replace(base, auth_strategy="sts")
    registration.validate_credential_strategy(
        sts,
        {
            "access_key_id": "id",
            "access_key_secret": "secret",
            "security_token": "token",
        },
    )
    with pytest.raises(StorageConfigurationError, match="requires 'security_token'"):
        registration.validate_credential_strategy(
            sts,
            {"access_key_id": "id", "access_key_secret": "secret"},
        )


def test_bootstrap_uses_injected_frozen_registry_for_second_provider(tmp_path: Path) -> None:
    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    from recipe.deployment import DeploymentProfile

    bootstrap = RuntimeBootstrapCompiler(
        {"EC_RUN_DIR": str(tmp_path / "run")},
        deployment=DeploymentProfile(storage=_profile()),
        storage_registry=registry,
        cluster_client=object(),  # type: ignore[arg-type]
        executor=object(),  # type: ignore[arg-type]
    ).compile("provider-run", generate=False)

    assert bootstrap.storage_registry is registry
    assert bootstrap.stores is not None
    assert bootstrap.stores.registry is registry
    assert bootstrap.stores.require("datasets").backend is StorageBackend.OBJECT

    from recipe.deployment import build_worker_stores

    worker_stores = build_worker_stores(
        DeploymentProfile(storage=_profile()).freeze(),
        environment={},
        storage_registry=registry,
    )
    assert worker_stores is not None
    assert worker_stores.registry is registry


def test_serialized_remote_reader_retains_run_registry_and_rejects_missing_one() -> None:
    from recipe.deployment import DeploymentProfile

    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    profile = _profile()
    stores = StorageFactory(registry).build(profile)
    deployment = DeploymentProfile(storage=profile).freeze()
    reader = LeRobotReader(["blobx://sample-bucket/repositories"])
    reader.configure_runtime_storage(
        stores=stores,
        router=OutputRouter(stores),
        deployment=deployment,
    )
    restored = LeRobotReader.__new__(LeRobotReader)
    restored.__setstate__(reader.__getstate__())
    assert restored._runtime_stores().registry is registry

    unregistered = StoreSet({"datasets": stores.require("datasets")}, profile=profile)
    reader.configure_runtime_storage(
        stores=unregistered,
        router=OutputRouter(unregistered),
        deployment=deployment,
    )
    restored.__setstate__(reader.__getstate__())
    with pytest.raises(ConfigurationError, match="Run storage registry"):
        restored._runtime_stores()


def test_serialized_remote_fields_loader_uses_run_registry(tmp_path: Path) -> None:
    from recipe.deployment import DeploymentProfile

    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    raw = _profile().to_dict()
    raw["cache"] = {
        "scope": "node_local",
        "local_root": str(tmp_path / "cache"),
    }
    profile = StorageProfile.from_dict(raw)
    deployment = DeploymentProfile(storage=profile).freeze()
    loader = RemoteEpisodeFieldsLoader(
        deployment=deployment,
        dataset_uri="blobx://sample-bucket/repositories/example",
        cache_root=tmp_path / "cache" / "example",
        storage_registry=registry,
    )
    restored = RemoteEpisodeFieldsLoader.__new__(RemoteEpisodeFieldsLoader)
    restored.__setstate__(loader.__getstate__())
    worker_stores, _ = restored._runtime_dependencies()
    assert worker_stores.registry is registry


@pytest.mark.parametrize("borrowed, explicit", [(False, True), (True, False), (True, True)])
def test_prepare_govern_preserves_registry_in_worker_dependencies(
    tmp_path: Path, borrowed: bool, explicit: bool
) -> None:
    from recipe.deployment import load_deployment_profile
    from recipe.govern.runtime.bootstrap import build_deployment_stores

    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    from tests.deployment_fixtures import deployment_document

    raw = deployment_document(tmp_path / "workspace")
    workspace = tmp_path / "workspace"
    raw["paths"] = {"local_root": str(workspace), "worker_root": str(workspace / "workers")}
    source = _profile().stores["datasets"].to_dict()
    source.pop("scope", None)
    source.pop("auth_strategy", None)
    source["options"].pop("multipart_checkpoint_root", None)
    raw["storage"]["sources"] = [source]
    raw["storage"]["publication"]["root_uri"] = (workspace / "publication").as_uri()
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    recipe_path = tmp_path / "recipe.yaml"
    recipe = yaml.safe_load(Path("tests/fixtures/recipes/govern_local.yaml").read_text())
    recipe["reader"]["paths"] = [source["root_uri"]]
    recipe["reader"].pop("max_episodes_per_task", None)
    recipe["reader"].pop("max_frames_per_task", None)
    recipe["writer"].pop("format", None)
    recipe["pipeline"] = [
        {"video_resize_encode": {"views": {"observation.images.front": {"width": 8, "height": 8}}}}
    ]
    recipe_path.write_text(yaml.safe_dump(recipe))
    profile = load_deployment_profile(deployment)
    supplied_stores = None
    if borrowed:
        assert profile.storage is not None
        supplied_stores = build_deployment_stores(
            profile.storage,
            registry=registry,
            credentials=None,
            dataset_input_uris=[source["root_uri"]],
        )
        profile = replace(profile, storage=supplied_stores.profile)
    explicit_registry = (
        create_default_storage_registry().with_registration(
            _second_registration(FakeOssTransport())
        )
        if explicit
        else None
    )
    expected_registry = explicit_registry if explicit else registry
    prepared = prepare_govern(
        RunRequest(recipe=recipe_path, deployment=profile, run_id="provider-prepare"),
        environment={},
        stores=supplied_stores,
        storage_registry=explicit_registry,
    )
    worker_stores = None
    try:
        operator = prepared.components.operators[0]
        operator.setup_on_node()
        worker_stores = operator._store_factory.__self__.source_stores()
        assert prepared.runtime_bootstrap.storage_registry is expected_registry
        assert worker_stores.registry is expected_registry
        assert prepared.runtime_bootstrap.stores is not None
        if borrowed:
            assert prepared.runtime_bootstrap.stores is supplied_stores
        else:
            assert prepared.runtime_bootstrap.stores.registry is expected_registry
        assert next(iter(worker_stores.source_set.values())).root_uri.startswith("blobx://")
    finally:
        if worker_stores is not None:
            worker_stores.close()
        prepared.close()
        if supplied_stores is not None:
            supplied_stores.close()


def test_verify_storage_dispatches_through_injected_registration(tmp_path: Path) -> None:
    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        "storage:\n"
        "  stores:\n"
        "    datasets:\n"
        "      provider: second_object\n"
        "      root_uri: blobx://sample-bucket/repositories\n"
        "      auth_strategy: anonymous\n"
        "      options: {}\n",
        encoding="utf-8",
    )

    result = verify_storage(
        deployment,
        store_name="datasets",
        credentials_path=None,
        storage_registry=registry,
    )

    assert result.probe.conditional_create is True
    assert result.receipt.provider == "second_object"
    assert result.receipt.contract_id == "test.second-object.v1"


def test_implementation_version_does_not_change_binding_fingerprint() -> None:
    first_registry = StorageProviderRegistry()
    first_registry.register(_second_registration(FakeOssTransport(), implementation_version="1"))
    second_registry = StorageProviderRegistry()
    second_registry.register(_second_registration(FakeOssTransport(), implementation_version="2"))

    first = StoragePlan.from_stores(
        StorageFactory(first_registry.freeze()).build(_profile()), source="test"
    )
    second = StoragePlan.from_stores(
        StorageFactory(second_registry.freeze()).build(_profile()), source="test"
    )

    assert first.binding_fingerprint == second.binding_fingerprint
    assert (
        first.stores["datasets"].implementation_version
        != second.stores["datasets"].implementation_version
    )


def test_same_run_recovery_accepts_only_implementation_version_change(tmp_path: Path) -> None:
    first_registry = StorageProviderRegistry()
    first_registry.register(_second_registration(FakeOssTransport(), implementation_version="1"))
    second_registry = StorageProviderRegistry()
    second_registry.register(_second_registration(FakeOssTransport(), implementation_version="2"))
    first = StoragePlan.from_stores(
        StorageFactory(first_registry.freeze()).build(_profile()), source="deployment"
    )
    second = StoragePlan.from_stores(
        StorageFactory(second_registry.freeze()).build(_profile()), source="deployment"
    )
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)})
        .compile()
        .bind("same-run", generate=False)
    )

    target = context.persist_effective_plan(storage_plan=first)
    assert context.persist_effective_plan(storage_plan=second) == target

    changed_store = replace(_profile().stores["datasets"], root_uri="blobx://sample-bucket/other")
    changed = StoragePlan.from_stores(
        StorageFactory(second_registry).build(StorageProfile(stores={"datasets": changed_store})),
        source="deployment",
    )
    with pytest.raises(ConfigurationError, match="immutable and differs"):
        context.persist_effective_plan(storage_plan=changed)

    descriptor = second.stores["datasets"]
    incompatible_descriptors = (
        replace(descriptor, contract_id="changed-contract"),
        replace(descriptor, provider_profile_fingerprint="0" * 64),
        replace(descriptor, scope=StorageScope.CLUSTER_SHARED),
        replace(descriptor, capabilities=frozenset()),
        replace(descriptor, policy_fingerprint="1" * 64),
    )
    for incompatible in incompatible_descriptors:
        incompatible_plan = replace(second, stores={"datasets": incompatible})
        with pytest.raises(ConfigurationError, match="immutable and differs"):
            context.persist_effective_plan(storage_plan=incompatible_plan)


def test_qualification_receipt_binds_identity_and_expiry(tmp_path: Path) -> None:
    registry = create_default_storage_registry().with_registration(
        _second_registration(FakeOssTransport())
    )
    stores = StorageFactory(registry).build(_profile())
    descriptor = StoragePlan.from_stores(stores, source="test").stores["datasets"]
    issued = datetime(2026, 9, 20, tzinfo=timezone.utc)
    receipt = QualificationReceipt.issue(
        descriptor,
        probes={"exact_read": True, "conditional_create": True},
        issued_at=issued,
    )

    receipt.validate(
        descriptor,
        required_probes=frozenset({"exact_read", "conditional_create"}),
        max_age_seconds=3600,
        now=issued + timedelta(minutes=30),
    )
    with pytest.raises(StorageConfigurationError, match="expired"):
        receipt.validate(
            descriptor,
            required_probes=frozenset({"exact_read"}),
            max_age_seconds=60,
            now=issued + timedelta(minutes=2),
        )
    with pytest.raises(StorageConfigurationError, match="identity mismatch"):
        receipt.validate(
            replace(descriptor, contract_id="changed-contract"),
            required_probes=frozenset({"exact_read"}),
            max_age_seconds=3600,
            now=issued,
        )
    for changed in (
        replace(descriptor, implementation_version="changed-version"),
        replace(descriptor, canonical_root="blobx://other-bucket/repositories"),
        replace(descriptor, capabilities=frozenset()),
        replace(descriptor, policy_fingerprint="0" * 64),
        replace(descriptor, provider_profile_fingerprint="1" * 64),
    ):
        with pytest.raises(StorageConfigurationError, match="identity mismatch"):
            receipt.validate(
                changed,
                required_probes=frozenset({"exact_read"}),
                max_age_seconds=3600,
                now=issued,
            )
    with pytest.raises(StorageConfigurationError, match="lacks successful required probes"):
        receipt.validate(
            descriptor,
            required_probes=frozenset({"multipart_abort"}),
            max_age_seconds=3600,
            now=issued,
        )
    assert "sample-bucket" not in str(receipt.to_dict())
    assert str(tmp_path) not in str(receipt.to_dict())


def test_valid_receipt_cannot_bypass_failed_per_run_smoke() -> None:
    class FailingTransport(FakeOssTransport):
        def upload_file(self, **kwargs: object) -> str:
            del kwargs
            raise RuntimeError("simulated connectivity failure")

    registry = create_default_storage_registry().with_registration(
        _second_registration(FailingTransport())
    )
    stores = StorageFactory(registry).build(_profile())
    descriptor = StoragePlan.from_stores(stores, source="test").stores["datasets"]
    receipt = QualificationReceipt.issue(descriptor, probes={"exact_read": True})
    receipt.validate(
        descriptor,
        required_probes=frozenset({"exact_read"}),
        max_age_seconds=3600,
    )

    with pytest.raises(RuntimeError, match="simulated connectivity failure"):
        run_store_smoke_check(
            "datasets",
            stores.require("datasets"),
            run_id="mandatory-smoke",
        )


def test_read_only_per_run_smoke_performs_provider_connectivity_probe() -> None:
    transport = FakeOssTransport()
    store = PolicyObjectArtifactStore(
        "blobx://sample-bucket/repositories",
        transport=transport,
        scheme="blobx",
        policy=StoragePolicy(write_prefixes=()),
    )

    result = run_store_smoke_check("source", store, run_id="read-only-smoke")

    assert result.connectivity is True
    assert result.exact_key_verified is False
    assert transport.listed_prefixes == [
        ("sample-bucket", "repositories/", "/"),
    ]


def test_smoke_writes_only_bound_store_and_reuses_non_deletable_probe_key() -> None:
    transport = FakeOssTransport()
    unused_transport = FakeOssTransport()
    registry = create_default_storage_registry().with_registration(_second_registration(transport))
    profile = _profile()
    stores = StorageFactory(registry).build(profile)
    unused = PolicyObjectArtifactStore(
        "blobx://other-bucket/unbound",
        transport=unused_transport,
        scheme="blobx",
    )
    stores = StoreSet(
        {"datasets": stores.require("datasets"), "unused": unused},
        profile=profile,
        registry=registry,
    )
    plan = OutputRouter(stores).compile_for_datasets(
        ("blobx://sample-bucket/repositories/example",), include_catalog=False
    )

    first = run_bound_store_smoke_checks(stores, plan, run_id="first")
    second = run_bound_store_smoke_checks(stores, plan, run_id="second")

    assert {item.store_name: item.exact_key_verified for item in first} == {
        "datasets": True,
        "unused": False,
    }
    assert second == first
    assert len(transport.objects) == 1
    assert unused_transport.objects == {}

    snapshot = run_bound_store_smoke_checks(
        stores,
        plan,
        run_id="with-snapshot",
        additional_write_uris=("blobx://other-bucket/unbound/runs",),
    )
    assert {item.store_name: item.exact_key_verified for item in snapshot} == {
        "datasets": True,
        "unused": True,
    }
    assert len(unused_transport.objects) == 1


def test_non_deletable_smoke_uses_distinct_keys_for_store_names_sharing_root() -> None:
    transport = FakeOssTransport()
    store = PolicyObjectArtifactStore(
        "blobx://sample-bucket/shared",
        transport=transport,
        scheme="blobx",
        policy=StoragePolicy(write_prefixes=("datasets",), allow_exact_key_delete=False),
    )

    run_store_smoke_check("governance_results", store, run_id="oss-run")
    run_store_smoke_check("publication", store, run_id="modelscope-run")
    run_store_smoke_check("publication", store, run_id="modelscope-retry")

    assert len(transport.objects) == 2
    assert all(key.startswith("shared/datasets/.curator-smoke/") for _, key in transport.objects)


def test_shared_store_root_projects_one_deterministic_dataset_source() -> None:
    transport = FakeOssTransport()
    registry = create_default_storage_registry().with_registration(_second_registration(transport))
    store_profile = _profile().stores["datasets"]
    profile = StorageProfile(stores={"publication": store_profile, "datasets": store_profile})
    stores = StorageFactory(registry).build(profile)
    try:
        assert set(stores) == {"publication", "datasets"}
        assert tuple(stores.source_set) == ("store_datasets",)
        assert (
            stores.source_set.select_for_uri(
                "blobx://sample-bucket/repositories/example/meta/info.json"
            )[0]
            == "store_datasets"
        )
    finally:
        stores.close()

    direct = StoreSet({"publication": stores["publication"], "datasets": stores["datasets"]})
    assert tuple(direct.source_set) == ("datasets",)


def test_explicit_source_name_cannot_shadow_store_source(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    shared_root = (tmp_path / "results").as_uri()
    shared = StoreProfile(
        provider="posix",
        root_uri=shared_root,
        scope=StorageScope.CLUSTER_SHARED,
    )
    stores = StorageFactory(create_default_storage_registry()).build(
        StorageProfile(stores={"results": shared}, sources={"store_results": shared})
    )
    try:
        assert stores.source_set.select_for_uri(shared_root + "/meta/info.json")[0] == (
            "store_results"
        )
    finally:
        stores.close()

    with pytest.raises(StorageConfigurationError, match="conflicts with Store 'results'"):
        StorageProfile(
            stores={"results": shared},
            sources={
                "store_results": StoreProfile(
                    provider="posix",
                    root_uri=(tmp_path / "other").as_uri(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            },
        )


def test_provider_credentials_are_resolved_once_per_build() -> None:
    class CountingResolver:
        calls = 0

        def resolve(
            self, profile_name: str, *, provider: str, auth_strategy: str | None = None
        ) -> dict[str, str]:
            del profile_name, provider, auth_strategy
            self.calls += 1
            return {"session_token": "one"}

    observed: list[dict[str, str]] = []
    registration = _second_registration(FakeOssTransport())

    def build(
        profile: StoreProfile, credentials: dict[str, str], budget: TransferBudget
    ) -> PolicyObjectArtifactStore:
        observed.append(dict(credentials))
        return registration.build(profile, credentials, budget)  # type: ignore[arg-type]

    registry = create_default_storage_registry().with_registration(
        replace(registration, build=build)
    )
    profile = replace(_profile().stores["datasets"], credential_profile="test-profile")
    resolver = CountingResolver()
    StorageFactory(registry, credentials=resolver).build(
        StorageProfile(stores={"datasets": profile})
    )
    assert resolver.calls == 1
    assert observed == [{"session_token": "one"}]


def test_configuration_sources_are_lazy_and_close_only_owned_stores(tmp_path, monkeypatch):
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    registry = create_default_storage_registry()
    built, closed = [], []
    original_build, original_close = StorageFactory.build, StoreSet.close

    def build(self, storage):
        result = original_build(self, storage)
        built.append(result)
        return result

    def close(self, **kwargs):
        closed.append(self)
        return original_close(self, **kwargs)

    monkeypatch.setattr(StorageFactory, "build", build)
    monkeypatch.setattr(StoreSet, "close", close)
    with configuration_sources(profile.storage, registry, {}) as factory:
        assert not built
        own = factory()
        assert factory() is own and len(built) == 1
    assert closed == [own]
    with configuration_sources(None, registry, {}, stores=own) as factory:
        assert factory() is own
    assert closed == [own]
