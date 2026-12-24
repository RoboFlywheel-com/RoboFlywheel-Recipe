"""Independent output routing, verified producer preparation, and NAS admission."""

import errno
import hashlib
import json
import os
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from tests.deployment_fixtures import deployment_document
from tests.training_loader_fixtures import make_loader_delivery

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.sorting import TrainingResources
from recipe.common.storage import (
    StorageFactory,
    StorageScope,
    StoreSet,
    create_default_storage_registry,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.config import TrainingSampleStorageProfile
from recipe.common.storage.errors import StorageConfigurationError
from recipe.common.storage.nas_mount import _mount_identity
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.deployment.configuration import DeploymentProfile
from recipe.training.delivery_sources import validate_delivery_sources
from recipe.training.driver import TrainingDriver
from recipe.training.local_samples import LocalTrainingSamples
from recipe.training.prepare_evo import prepare_delivery


def test_independent_target_roundtrip_and_unchanged_other_routes(tmp_path):
    raw = deployment_document(tmp_path)
    original = DeploymentProfile.from_dict(raw)
    raw["storage"]["training"] = dict(
        provider="posix",
        root_uri=str(tmp_path / "nas"),
        scope="cluster_shared",
        require_nas_mount=True,
        shard_size_mib=8,
    )
    profile = DeploymentProfile.from_dict(raw)
    for name in ("publication", "receipts", "manifests"):
        assert original.storage.stores[name] == profile.storage.stores[name]
    assert profile.storage.stores["training"].root_uri == (tmp_path / "nas").as_uri()
    assert profile.storage.training.require_nas_mount
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert profile.freeze().thaw() == profile


@pytest.mark.parametrize(
    "change",
    [
        {"provider": "posix"},
        {"root_uri": "/somewhere"},
        {"provider": "posix", "root_uri": "/somewhere", "scope": "cluster_shared"},
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://example/training",
            "require_nas_mount": False,
        },
    ],
)
def test_incomplete_or_inapplicable_target_rejected(tmp_path, change):
    raw = deployment_document(tmp_path)
    raw["storage"]["training"] = change
    with pytest.raises(ConfigurationError):
        DeploymentProfile.from_dict(raw)


@pytest.mark.parametrize("role", ["cache", "scratch"])
@pytest.mark.parametrize("position", ["same", "below", "above"])
def test_training_target_rejects_worker_cleanup_roots(tmp_path, role, position):
    workspace = tmp_path / "workspace"
    reserved = workspace / "workers" / role
    target = {"same": reserved, "below": reserved / "training", "above": reserved.parent}[position]
    raw = deployment_document(workspace)
    raw["storage"]["training"] = dict(
        provider="posix", root_uri=str(target), scope="cluster_shared", require_nas_mount=False
    )
    with pytest.raises(ConfigurationError, match="Training root must not overlap"):
        DeploymentProfile.from_dict(raw)
    assert not workspace.exists()


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("position", ["same", "below", "above"])
def test_training_target_rejects_bound_input_overlap(tmp_path, remote, position):
    from recipe.common.storage.config import bind_storage_profile_dataset_inputs

    parent = "oss://test/inputs" if remote else (tmp_path / "inputs").as_uri()
    source = parent + "/dataset"
    target = {"same": source, "below": source + "/training", "above": parent}[position]
    raw = deployment_document(tmp_path / "workspace")
    store = (
        {"provider": "aliyun_oss", "options": {"endpoint": "https://oss.example.invalid"}}
        if remote
        else {"provider": "posix", "scope": "cluster_shared"}
    )
    raw["storage"]["sources"] = [{**store, "root_uri": parent}]
    raw["storage"]["training"] = {**store, "root_uri": target}
    if not remote:
        raw["storage"]["training"]["require_nas_mount"] = False
    profile = DeploymentProfile.from_dict(raw)
    with pytest.raises(StorageConfigurationError, match="Training root must not overlap"):
        bind_storage_profile_dataset_inputs(profile.storage, [source])
    assert not (tmp_path / "workspace").exists()


def test_training_target_allows_sibling_names_and_default_layout(tmp_path):
    from recipe.common.storage.config import bind_storage_profile_dataset_inputs

    source = (tmp_path / "dataset").as_uri()
    raw = deployment_document(tmp_path / "workspace", source=source)
    profile = DeploymentProfile.from_dict(raw)
    assert bind_storage_profile_dataset_inputs(profile.storage, [source]).training is not None
    raw["storage"]["training"] = dict(
        provider="posix",
        root_uri=str(tmp_path / "dataset-training"),
        scope="cluster_shared",
        require_nas_mount=False,
    )
    profile = DeploymentProfile.from_dict(raw)
    assert bind_storage_profile_dataset_inputs(profile.storage, [source]).training is not None


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("position", ["same", "below", "above"])
def test_training_target_checks_actual_reader_input_with_existing_route(tmp_path, remote, position):
    from recipe.common.storage.config import StorageProfile, bind_storage_profile_dataset_inputs

    parent = "oss://test/inputs" if remote else (tmp_path / "inputs").as_uri()
    source = parent + "/dataset"
    target = {"same": source, "below": source + "/training", "above": parent}[position]
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "training": {
                    "provider": "aliyun_oss" if remote else "posix",
                    "root_uri": target,
                    "scope": "service_shared" if remote else "cluster_shared",
                }
            },
            "training": {"store": "training"},
            "datasets": [{"source_root_uri": parent + "-different/source"}],
        }
    )
    with pytest.raises(StorageConfigurationError, match="Training root must not overlap reader"):
        bind_storage_profile_dataset_inputs(profile, [source])


def test_missing_mount_fails_before_any_output_creation(tmp_path, monkeypatch):
    from recipe.common.storage import nas_mount

    raw = deployment_document(tmp_path)
    raw["storage"]["training"] = dict(
        provider="posix",
        root_uri=str(tmp_path / "nas/new"),
        scope="cluster_shared",
        require_nas_mount=True,
    )
    profile = DeploymentProfile.from_dict(raw)

    def fail(*args, **kwargs):
        raise ValueError("not NFS")

    monkeypatch.setattr(nas_mount, "require_nas_mount", fail)
    with pytest.raises(ValueError, match="not NFS"):
        StorageFactory(create_default_storage_registry()).build(profile.storage)
    assert not (tmp_path / "nas").exists()
    assert not (tmp_path / "publication").exists()


def test_mount_resolution_does_not_accept_hidden_nfs_ancestor():
    mounts = (
        "1 0 0:1 / / rw - overlay overlay rw\n"
        "2 1 0:2 / /mnt/nas rw - nfs4 server:/export rw\n"
        "3 2 0:3 / /mnt/nas/local rw - tmpfs tmpfs rw\n"
    )
    assert _mount_identity(Path("/mnt/nas/output/new"), mounts)["source"] == "server:/export"
    assert _mount_identity(Path("/mnt/nas/local/new"), mounts)["fstype"] == "tmpfs"


@pytest.mark.parametrize("version", [2, 3])
def test_producer_result_is_directly_consumable_and_retry_is_idempotent(tmp_path, version):
    old_path, receipt = make_loader_delivery(tmp_path, version=version)
    stores = StoreSet(
        {"training": PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED)}
    )
    artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch-new")
    ref = artifacts.commit_json("receipt.json", receipt)
    driver = TrainingDriver(
        stores=stores,
        route=TrainingSampleStorageProfile("training"),
        manifest_store="training",
        source_resources={},
        checkpoint_root=tmp_path / "checkpoints",
        checkpoint_map_size=1024**2,
        resources=TrainingResources(),
        environment={},
    )
    first = driver._result(receipt, ref, False, artifacts)
    assert first.consumer_delivery is not None and first.preparation_seconds >= 0
    path = Path(first.consumer_delivery["manifest_path"])
    assert path.is_relative_to(tmp_path / "store/consumer")
    driver.verify(first)
    with (
        closing(LocalTrainingSamples(old_path)) as original,
        closing(LocalTrainingSamples(path)) as new,
    ):
        assert original.sources == new.sources
        assert original.bounds == new.bounds
        for i in range(len(original)):
            assert original.read_record(i) == new.read_record(i)
    identities = {
        p.name: (p.stat().st_ino, p.read_bytes()) for p in (path.parents[2] / "objects").iterdir()
    }
    second = driver._result(receipt, ref, True, artifacts)
    assert first.consumer_delivery == second.consumer_delivery
    assert identities == {
        p.name: (p.stat().st_ino, p.read_bytes()) for p in (path.parents[2] / "objects").iterdir()
    }
    # An intact closure at another path must not bypass the frozen target on resume.
    consumer_root = path.parents[2]
    moved = tmp_path / "moved-consumer"
    consumer_root.rename(moved)
    consumer_root.symlink_to(moved, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match="cannot contain symlinks"):
            driver.verify(second)
    finally:
        consumer_root.unlink()
        moved.rename(consumer_root)
    driver.verify(second)
    stores.close()


def test_reused_nas_result_rechecks_effective_consumer_mount(tmp_path, monkeypatch):
    from recipe.common.storage import nas_mount

    _, receipt = make_loader_delivery(tmp_path)
    root = tmp_path / "store"
    mountinfo = f"1 0 0:1 / {root} rw - nfs server:/export rw\n"
    identity = _mount_identity(root, mountinfo)
    read_text = Path.read_text

    def read_mounts(path, *args, **kwargs):
        return (
            mountinfo if str(path) == "/proc/self/mountinfo" else read_text(path, *args, **kwargs)
        )

    monkeypatch.setattr(nas_mount.platform, "system", lambda: "Linux")
    monkeypatch.setattr(Path, "read_text", read_mounts)
    stores = StoreSet(
        {"training": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)},
        training_mount=identity,
    )
    artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch-verify")
    driver = TrainingDriver(
        stores=stores,
        route=TrainingSampleStorageProfile("training", require_nas_mount=True),
        manifest_store="training",
        source_resources={},
        checkpoint_root=tmp_path / "checkpoints",
        checkpoint_map_size=1024**2,
        resources=TrainingResources(),
        environment={},
    )
    try:
        ref = artifacts.commit_json("receipt.json", receipt)
        result = driver._result(receipt, ref, False, artifacts)
        driver.verify(result)
        original_mountinfo = mountinfo
        mountinfo = mountinfo.replace("server:/export", "different-server:/export")

        def unexpected_read(*args, **kwargs):
            pytest.fail("read receipt before checking the frozen NAS identity")

        with monkeypatch.context() as boundary:
            boundary.setattr(TrainingArtifacts, "read_json", unexpected_read)
            with pytest.raises(StorageConfigurationError, match="mount identity changed"):
                driver.verify(result)
        mountinfo = original_mountinfo
        # The root identity stays unchanged, but another mount hides the consumer.
        assert result.consumer_delivery is not None
        hidden = Path(result.consumer_delivery["manifest_path"]).parent
        mountinfo += f"2 1 0:2 / {hidden} rw - nfs other-server:/export rw\n"
        assert driver.target_identity()["nas_mount"] == identity
        with pytest.raises(StorageConfigurationError, match="mount identity changed"):
            driver.verify(result)
    finally:
        stores.close()


@pytest.mark.parametrize("version", [2, 3])
def test_duplicate_receipt_source_fails_before_consumer_publication(tmp_path, version):
    _, receipt = make_loader_delivery(tmp_path, version=version)
    receipt["sources"].append(receipt["sources"][0])
    receipt.pop("receipt_digest")
    receipt["receipt_digest"] = digest(receipt)
    stores = StoreSet(
        {"training": PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED)}
    )
    output = tmp_path / "invalid-consumer"
    try:
        artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch-invalid")
        with pytest.raises(ValueError, match="source bindings differ"):
            prepare_delivery(receipt, artifacts, output)
        assert not output.exists()
    finally:
        stores.close()


@pytest.mark.parametrize(
    "change",
    [
        {"weight": "1E-500"},
        {"episode_count": 1},
        {"episode_count": False},
        {"selection_digest": digest("nonempty")},
        {"govern_digest": ""},
        {"stats": {}},
        {"source_id": "available"},
    ],
)
def test_skipped_sources_require_zero_weight_empty_selection_and_unique_binding(change):
    empty = {
        "source_id": "missing",
        "weight": "0",
        "episode_count": 0,
        "selection_digest": hashlib.sha256(b"").hexdigest(),
        "govern_digest": digest("missing"),
    }
    receipt = {
        "config": {"bindings": {"available": {}, "missing": {}}},
        "sources": [{"source_id": "available", "weight": "1"}],
        "empty_sources": [empty],
    }
    validate_delivery_sources(receipt)
    with pytest.raises(ValueError, match="empty training source|source bindings differ"):
        validate_delivery_sources({**receipt, "empty_sources": [{**empty, **change}]})


def test_skipped_sources_must_match_committed_mix():
    empty = {
        "source_id": "a",
        "weight": "-0",
        "episode_count": 0,
        "selection_digest": hashlib.sha256(b"").hexdigest(),
        "govern_digest": digest("a"),
    }
    active = {"source_id": "b", "weight": "1", "episode_count": 1}
    receipt = {
        "config": {"bindings": {"a": {}, "b": {}}},
        "sources": [active],
        "empty_sources": [empty],
    }
    validate_delivery_sources(receipt, mix_sources=[empty, active])
    for changed in ({"govern_digest": digest("other")}, {"weight": "1"}, {"episode_count": 1}):
        with pytest.raises(ValueError, match="differ from committed Mix"):
            validate_delivery_sources(receipt, mix_sources=[{**empty, **changed}, active])
    for entries in ([], [empty, empty]):
        with pytest.raises(ValueError, match="source bindings differ"):
            validate_delivery_sources({**receipt, "empty_sources": entries})


@pytest.mark.parametrize("copy_fallback", [False, True])
def test_prepare_reuses_verified_posix_files_or_checked_copy(tmp_path, monkeypatch, copy_fallback):
    _, receipt = make_loader_delivery(tmp_path)
    stores = StoreSet(
        {"training": PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED)}
    )
    artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch-check")
    original_link = os.link
    if copy_fallback:

        def link(source, target, *args, **kwargs):
            if str(source).startswith(str(tmp_path / "store")):
                raise OSError(errno.EXDEV, "different device")
            return original_link(source, target, *args, **kwargs)

        monkeypatch.setattr(os, "link", link)
    manifest = prepare_delivery(receipt, artifacts, tmp_path / "prepared")
    source = receipt["sources"][0]["stats"]
    src = Path(unquote(urlsplit(source["location"]["uri"]).path))
    dest = manifest.parents[2] / "objects" / source["sha256"]
    assert src.read_bytes() == dest.read_bytes()
    assert (src.stat().st_ino == dest.stat().st_ino) is not copy_fallback
    stores.close()


def test_prepare_interruption_keeps_committed_files_but_never_publishes_manifest(
    tmp_path, monkeypatch
):
    from recipe.training import prepare_evo

    _, receipt = make_loader_delivery(tmp_path)
    stores = StoreSet(
        {"training": PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED)}
    )
    artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch-check")
    original_link = prepare_evo.os.link
    target = tmp_path / "prepared"

    def stop(source, dest, *args, **kwargs):
        if Path(dest).name == "delivery.json":
            raise RuntimeError("publication interrupted")
        return original_link(source, dest, *args, **kwargs)

    monkeypatch.setattr(prepare_evo.os, "link", stop)
    with pytest.raises(RuntimeError, match="publication interrupted"):
        prepare_delivery(receipt, artifacts, target)
    assert not list(target.glob("deliveries/*/delivery.json"))
    before = {p.name: p.stat().st_ino for p in (target / "objects").iterdir()}
    monkeypatch.setattr(prepare_evo.os, "link", original_link)
    manifest = prepare_delivery(receipt, artifacts, target)
    assert json.loads(manifest.read_text())["sources"]
    assert before == {p.name: p.stat().st_ino for p in (target / "objects").iterdir()}
    stores.close()


def test_worker_rejects_wrong_nas_before_mkdir(tmp_path, monkeypatch):
    from recipe.common.storage import nas_mount
    from recipe.deployment.worker import WorkerOperatorResources

    root = tmp_path / "worker-nas/new"
    raw = deployment_document(tmp_path / "uncreated")
    raw["storage"]["training"] = dict(
        provider="posix", root_uri=str(root), scope="cluster_shared", require_nas_mount=True
    )
    profile = DeploymentProfile.from_dict(raw)
    expected = dict(
        mountpoint=str(root.parent), filesystem_root="/", fstype="nfs", source="expected:/"
    )
    monkeypatch.setattr(nas_mount, "require_nas_mount", lambda _: {**expected, "source": "wrong:/"})
    worker = WorkerOperatorResources(
        deployment=profile.freeze(),
        storage_registry=create_default_storage_registry(),
        training_target={"provider": "posix", "root_uri": root.as_uri(), "nas_mount": expected},
    )
    with pytest.raises(ValueError, match="differs from Driver"):
        worker.source_stores()
    assert not root.exists()
    assert not (tmp_path / "uncreated/publication").exists()


def test_same_mountpoint_stacking_fails_closed():
    mounts = (
        "1 0 0:1 / / rw - overlay overlay rw\n"
        "2 1 0:2 / /mnt/nas rw - nfs server:/ rw\n"
        "3 2 0:3 / /mnt/nas rw - tmpfs tmpfs rw\n"
    )
    with pytest.raises(ValueError, match="ambiguous stacked"):
        _mount_identity(Path("/mnt/nas/new"), mounts)


@pytest.mark.parametrize("part", ["objects", "deliveries"])
def test_prepare_rejects_nested_symlinks_without_external_writes(tmp_path, part):
    _, receipt = make_loader_delivery(tmp_path)
    stores = StoreSet(
        {"training": PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED)}
    )
    artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch-nested")
    target, outside = tmp_path / "prepared", tmp_path / "outside"
    target.mkdir()
    outside.mkdir()
    (target / part).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        prepare_delivery(receipt, artifacts, target)
    assert not list(outside.iterdir())
    stores.close()


@pytest.mark.parametrize("version", [2, 3])
def test_posix_object_delivery_semantics_match(tmp_path, version):
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage.object import ObjectArtifactStore

    posix_path, _ = make_loader_delivery(tmp_path / "posix", version=version)
    object_path, _ = make_loader_delivery(
        tmp_path / "object",
        version=version,
        output_store=ObjectArtifactStore("oss://test/training", transport=FakeOssTransport()),
    )
    with (
        closing(LocalTrainingSamples(posix_path)) as posix,
        closing(LocalTrainingSamples(object_path)) as obj,
    ):
        assert posix.bounds == obj.bounds
        assert posix.embodiment_map == obj.embodiment_map
        assert [posix[i] for i in range(len(posix))] == [obj[i] for i in range(len(obj))]
        for left, right in zip(posix.sources, obj.sources, strict=True):
            for key in ("source_id", "weight", "stats_value"):
                assert left[key] == right[key]
            for key in ("index", "episodes"):
                assert left[key]["sha256"] == right[key]["sha256"]
            assert (
                left["manifest_value"]["selection_digest"]
                == right["manifest_value"]["selection_digest"]
            )
