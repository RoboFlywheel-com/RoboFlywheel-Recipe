from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import create_default_storage_registry
from recipe.deployment.configuration import (
    DeploymentProfile,
    FrozenDeploymentView,
    load_deployment_profile,
    write_deployment_profile,
)
from recipe.deployment.worker import build_worker_stores


def test_fixed_layout_and_defaults(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw.pop("runtime")
    raw["paths"].update(
        shared_root=str(tmp_path / "shared"), workspace="shared", dataset_cache="shared"
    )
    profile = DeploymentProfile.from_dict(raw)
    assert profile.runtime.run_root == tmp_path / "shared"
    assert profile.runtime.driver_work_root == tmp_path
    assert profile.runtime.checkpoint.path == tmp_path / "checkpoints"
    assert profile.runtime.plan_store.path == tmp_path / "plans"
    assert profile.runtime.plan_store.plan_memory_budget_bytes == 1024**2
    assert profile.to_dict()["runtime"]["plan_memory_budget_mib"] == 1
    assert profile.freeze().thaw().runtime.plan_store.plan_memory_budget_bytes == 1024**2
    assert profile.runtime.checkpoint.lmdb_map_size_bytes == 64 * 1024**3
    assert profile.storage.cache.local_root == tmp_path / "shared/cache"
    assert profile.storage.worker_scratch_root == tmp_path / "workers/scratch"
    assert profile.memory.ray_spill_directory == tmp_path / "workers/ray-spill"
    assert profile.storage.stores["receipts"].root_uri.endswith("/publication/receipts")
    assert profile.storage.stores["manifests"].qualification is None
    assert profile.storage.transfer.max_pending_transfers == 32


@pytest.mark.parametrize("schedule", ["dataset", "all_pass1"])
def test_multipass_schedule_round_trip(tmp_path: Path, schedule: str) -> None:
    raw = deployment_document(tmp_path)
    raw["runtime"]["multipass_schedule"] = schedule
    profile = DeploymentProfile.from_dict(raw)
    assert profile.runtime.multipass_schedule == schedule
    assert profile.freeze().thaw().runtime.multipass_schedule == schedule
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    plan = profile.runtime.to_runtime_plan()
    assert plan.multipass_schedule == schedule
    assert type(profile.runtime).from_runtime_plan(plan).multipass_schedule == schedule
    if schedule == "dataset":
        assert "multipass_schedule" not in profile.to_dict()["runtime"]
        assert "multipass_schedule" not in plan.to_dict()


@pytest.mark.parametrize("value", [None, True, 1, [], {}, "", "global"])
def test_invalid_multipass_schedule_fails_at_configuration_boundary(
    tmp_path: Path, value: object
) -> None:
    raw = deployment_document(tmp_path)
    raw["runtime"]["multipass_schedule"] = value
    with pytest.raises(ConfigurationError, match="multipass_schedule"):
        DeploymentProfile.from_dict(raw)


def test_frozen_round_trip_and_tampering(tmp_path: Path) -> None:
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    frozen = profile.freeze()
    assert frozen.schema_version == "4"
    assert FrozenDeploymentView.from_dict(frozen.to_dict()).thaw() == profile
    with pytest.raises(ConfigurationError, match="digest"):
        FrozenDeploymentView(frozen.schema_version, frozen.deployment_json, "0" * 64)
    payload = profile.to_effective_dict()
    payload.pop("contract_versions")
    with pytest.raises(ConfigurationError, match="old"):
        DeploymentProfile.from_effective_dict(payload)


def test_worker_uses_only_frozen_config(tmp_path: Path) -> None:
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    stores = build_worker_stores(
        profile.freeze(), environment={}, storage_registry=create_default_storage_registry()
    )
    try:
        assert stores.profile.stores["publication"].root_uri == (tmp_path / "publication").as_uri()
    finally:
        stores.close()


def test_loader_resolves_paths_relative_to_yaml(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["paths"] = {"local_root": "local", "worker_root": "workers"}
    raw["storage"]["publication"]["root_uri"] = "publication"
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(raw))
    profile = load_deployment_profile(target)
    assert profile.paths.local_root == tmp_path / "local"
    assert profile.storage.stores["publication"].root_uri == (tmp_path / "publication").as_uri()


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("runtime", "checkpoint", {}),
        ("execution", "dataset_window", {}),
        ("execution", "memory", {}),
        ("storage", "stores", {}),
        ("storage", "datasets", []),
    ],
)
def test_retired_author_fields_fail(
    tmp_path: Path, section: str, field: str, value: object
) -> None:
    raw = deployment_document(tmp_path)
    raw.setdefault(section, {})[field] = value
    with pytest.raises(ConfigurationError, match="unknown"):
        DeploymentProfile.from_dict(raw)


def test_source_order_has_stable_identity_and_duplicates_fail(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["storage"]["sources"] = [
        {"provider": "posix", "scope": "cluster_shared", "root_uri": str(tmp_path / name)}
        for name in ("a", "b")
    ]
    first = DeploymentProfile.from_dict(raw)
    raw["storage"]["sources"].reverse()
    assert first.storage.sources == DeploymentProfile.from_dict(raw).storage.sources
    raw["storage"]["sources"].append(deepcopy(raw["storage"]["sources"][0]))
    with pytest.raises(ConfigurationError, match="unique"):
        DeploymentProfile.from_dict(raw)


def test_old_run_is_rejected_without_rewriting_file(tmp_path: Path) -> None:
    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    target = tmp_path / "deployment.yaml"
    payload = "schema_version: '2'\n"
    target.write_text(payload)
    with pytest.raises(ConfigurationError, match="old"):
        write_deployment_profile(target, profile)
    assert target.read_text() == payload


def test_concurrent_deployment_write_preserves_first_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.deployment import configuration

    target = tmp_path / "run" / "deployment.yaml"
    requested = DeploymentProfile.from_dict(deployment_document(tmp_path / "requested"))
    competing = DeploymentProfile.from_dict(deployment_document(tmp_path / "competing"))
    competing_payload = yaml.safe_dump(
        competing.to_effective_dict(), sort_keys=False, allow_unicode=True
    )
    real_link = configuration.os.link

    def competing_first_write(source: str | Path, destination: str | Path) -> None:
        target.write_text(competing_payload, encoding="utf-8")
        real_link(source, destination)

    monkeypatch.setattr(configuration.os, "link", competing_first_write)
    with pytest.raises(ConfigurationError, match="incompatible changes"):
        write_deployment_profile(target, requested)
    assert target.read_text(encoding="utf-8") == competing_payload


def test_training_limits_survive_author_and_worker_round_trips(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["training"] = {"batch_size": 3, "sort_budget_bytes": 4096, "merge_fan_in": 2}
    raw["storage"]["training"] = {"shard_size_mib": 1}
    profile = DeploymentProfile.from_dict(raw)
    assert profile.training.to_dict() == raw["training"]
    assert profile.storage.training.shard_size_mib == 1
    assert (
        profile.storage.stores["training"].root_uri
        == (tmp_path / "publication/training_samples").as_uri()
    )
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert profile.freeze().thaw() == profile


def test_training_rejects_arbitrary_store_reference(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["storage"]["training"] = {"store": "other"}
    with pytest.raises(ConfigurationError, match="unknown"):
        DeploymentProfile.from_dict(raw)


@pytest.mark.parametrize("remote", [False, True])
def test_operator_artifacts_use_manifest_binding_without_widening_publication(tmp_path, remote):
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.media._artifacts import publish_operator_files, read_operator_file
    from recipe.common.storage import OssArtifactStore, PosixArtifactStore, StorageScope, StoreSet
    from recipe.common.storage.errors import StorageWriteProhibitedError
    from recipe.deployment.worker import WorkerOperatorResources

    raw = deployment_document(tmp_path)
    if remote:
        raw["storage"]["publication"] = {
            "provider": "aliyun_oss",
            "root_uri": "oss://output-test/publication",
            "credential_profile": "test",
            "options": {"endpoint": "https://oss.example.com"},
        }
    profile = DeploymentProfile.from_dict(raw)
    transport = FakeOssTransport()
    stores = {}
    for name in ("publication", "manifests"):
        binding = profile.storage.stores[name]
        stores[name] = (
            OssArtifactStore(
                binding.root_uri,
                transport=transport,
                write_prefixes=tuple(binding.options["write_prefixes"]),
                write_prefix_mode="store_relative",
            )
            if remote
            else PosixArtifactStore(tmp_path / name, scope=StorageScope.CLUSTER_SHARED, create=True)
        )
    resources = WorkerOperatorResources(
        profile.freeze(),
        create_default_storage_registry(),
        _stores=StoreSet(stores, profile=profile.storage),
    )
    chosen = resources.artifact_store()
    assert chosen is stores["manifests"]
    record = publish_operator_files({"clip.mp4": b"immutable-video"}, chosen)[0]
    assert read_operator_file(record, chosen) == b"immutable-video"
    assert publish_operator_files({"clip.mp4": b"immutable-video"}, chosen)[0] == record
    if remote:
        assert profile.storage.stores["publication"].options["write_prefixes"] == [
            "datasets",
            "collections",
            "roboflywheel/operators",
        ]
        assert all(
            key.startswith("publication/manifests/roboflywheel/operators/")
            for _, key in transport.objects
        )
        from recipe.common.storage import StorageRole

        with pytest.raises(StorageWriteProhibitedError, match="write"):
            stores["publication"].write_control_record(
                stores["publication"].resolve("outside/state.json", role=StorageRole.RUN_METADATA),
                b"{}",
            )


def test_schema3_oss_converge_claim_has_narrow_write_scope(tmp_path, monkeypatch):
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage import (
        MappingCredentialResolver,
        OssArtifactStore,
        StorageRole,
        TransferBudget,
    )
    from recipe.common.storage.artifacts import exclusive_claim
    from recipe.common.storage.errors import StorageWriteProhibitedError
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport

    raw = deployment_document(tmp_path)
    raw["storage"]["sources"] = [
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://source-test/input",
            "credential_profile": "test",
            "options": {"endpoint": "https://oss.example.invalid"},
        }
    ]
    raw["storage"]["publication"] = {
        "provider": "aliyun_oss",
        "root_uri": "oss://output-test/publication",
        "credential_profile": "test",
        "options": {"endpoint": "https://oss.example.invalid"},
    }
    profile = DeploymentProfile.from_dict(raw)
    binding = profile.storage.stores["manifests"]
    transport = FakeOssTransport()
    store = OssArtifactStore(
        binding.root_uri,
        transport=transport,
        write_prefixes=tuple(binding.options["write_prefixes"]),
        write_prefix_mode=binding.options["write_prefix_mode"],
    )
    with exclusive_claim(store, "converge/claims/dataset.json", "dataset") as guard:
        guard()
    for key in ("outside/state.json", "converge-other/claims/dataset.json", "converge/state.json"):
        with pytest.raises(StorageWriteProhibitedError):
            store.write_control_record(store.resolve(key, role=StorageRole.RUN_METADATA), b"{}")
    assert profile.storage.stores["publication"].options["write_prefixes"] == [
        "datasets",
        "collections",
        "roboflywheel/operators",
    ]
    monkeypatch.setattr(AliyunOss2Transport, "from_credentials", lambda **kwargs: transport)
    source = create_default_storage_registry().build_source(
        next(iter(profile.storage.sources.values())),
        MappingCredentialResolver({"test": {"access_key_id": "id", "access_key_secret": "secret"}}),
        TransferBudget(profile.storage.transfer),
    )
    assert not hasattr(source, "write_control_record")
    with pytest.raises(StorageWriteProhibitedError):
        source._store.write_control_record(
            source.parse_location(
                "oss://source-test/input/converge/claims/dataset.json",
                role=StorageRole.RUN_METADATA,
            ),
            b"{}",
        )
    source.close()
    store.close()


def test_driver_local_publication_freezes_without_shared_claim(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    raw["storage"]["publication"]["scope"] = "node_local"
    profile = DeploymentProfile.from_dict(raw)
    restored = FrozenDeploymentView.from_dict(profile.freeze().to_dict()).thaw()
    from recipe.common.storage import StorageScope

    for name in ("publication", "receipts", "manifests", "training"):
        assert restored.storage.stores[name].scope is StorageScope.NODE_LOCAL
