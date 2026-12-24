from __future__ import annotations

import sys
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.govern.pipeline.ray_range_replay import (
    RayReplayRangeExecutor,
    ReplayPublicationTarget,
    ReplayWorkerStorage,
    _publish_dataset_on_worker,
)


@pytest.mark.parametrize("publication", [False, True])
def test_worker_rebuilds_registered_store_with_node_local_credentials(monkeypatch, publication):
    from ray import cloudpickle
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage import (
        OssArtifactStore,
        OutputKind,
        StorageProviderRegistry,
        StorageScope,
        StoreProfile,
        create_default_storage_registry,
    )

    received = []

    def build(profile, credentials, budget):
        received.append(dict(credentials))
        return OssArtifactStore(profile.root_uri, transport=FakeOssTransport())

    registry = StorageProviderRegistry()
    registry.register(replace(create_default_storage_registry().require("aliyun_oss"), build=build))
    profile = StoreProfile.from_dict(
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://worker-replay/outputs",
            "scope": "service_shared",
            "credential_profile": "replay",
            "options": {"endpoint": "https://oss.invalid", "multipart_checkpoint_root": "/tmp"},
        }
    )
    storage = ReplayWorkerStorage(profile, registry=registry.freeze())
    assert storage.credentials is None
    cloudpickle.dumps(storage)  # The frozen registration must survive Ray transport.
    monkeypatch.setenv("ROBOFLYWHEEL_CREDENTIAL_REPLAY_ACCESS_KEY_ID", "node-id")
    monkeypatch.setenv("ROBOFLYWHEEL_CREDENTIAL_REPLAY_ACCESS_KEY_SECRET", "node-secret")
    if publication:
        monkeypatch.setattr(
            "recipe.govern.pipeline.ray_range_replay.publish_replay_dataset", lambda *a, **k: "ok"
        )
        binding = SimpleNamespace(
            kind=OutputKind.GOVERNANCE,
            store_name="output",
            scope=StorageScope.SERVICE_SHARED,
            required_capabilities=frozenset(),
        )
        target = ReplayPublicationTarget(profile, binding, "output", profile.root_uri, None)
        assert _publish_dataset_on_worker(
            None,
            storage,
            target,
            target,
            ("parquet",),
            100,
            1000,
            SimpleNamespace(build=lambda: SimpleNamespace(close=lambda: None)),
        )
    else:
        storage.build().close()
    assert received == [{"access_key_id": "node-id", "access_key_secret": "node-secret"}]


@pytest.mark.parametrize("operation", ["normal_worker", "publication"])
def test_oss_workers_upload_with_local_paths_and_configured_transfer(
    tmp_path, monkeypatch, operation
):
    from ray import cloudpickle
    from tests.deployment_fixtures import deployment_document

    from recipe.common.storage import (
        OutputKind,
        StorageScope,
        TransferStorageProfile,
        create_default_storage_registry,
    )
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport
    from recipe.deployment import DeploymentProfile
    from recipe.deployment.worker import build_worker_stores

    oss2 = pytest.importorskip("oss2")
    raw = deployment_document(tmp_path)
    driver_root = tmp_path / "driver-only"
    raw["paths"]["local_root"] = str(driver_root)
    raw["paths"].update(shared_root=str(tmp_path / "shared"), workspace="shared")
    raw["storage"]["publication"] = {
        "provider": "aliyun_oss",
        "root_uri": "oss://replay-regression/publication",
        "credential_profile": "replay",
        "options": {"endpoint": "https://offline.invalid"},
    }
    deployment = DeploymentProfile.from_dict(raw)
    transfer = TransferStorageProfile(
        max_concurrent_requests=1,
        max_concurrent_upload_requests=1,
        max_transfer_workers=1,
        max_pending_transfers=1,
        multipart_download_threshold_bytes=128,
        download_part_size_bytes=64,
        max_download_parts_per_object=1,
        multipart_upload_threshold_bytes=1,
        multipart_upload_threads=1,
    )
    configured = replace(deployment.storage, transfer=transfer)
    deployment = replace(deployment, storage=configured)
    original = configured.to_dict()
    # A Driver-only mount cannot be used as a directory on this Worker.
    driver_root.write_text("unavailable Driver directory")
    source = tmp_path / "upload.bin"
    source.write_bytes(b"multipart payload")
    calls, transports = [], []

    def upload(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(etag="offline-etag")

    sdk = SimpleNamespace(
        ResumableStore=oss2.ResumableStore,
        exceptions=oss2.exceptions,
        resumable_upload=upload,
    )

    def from_credentials(**kwargs):
        transport = AliyunOss2Transport(
            SimpleNamespace(bucket_name=kwargs["bucket"]),
            sdk_module=sdk,
            multipart_threshold_bytes=kwargs["multipart_threshold_bytes"],
            multipart_checkpoint_root=kwargs["multipart_checkpoint_root"],
            transfer_budget=kwargs["transfer_budget"],
        )
        transports.append(transport)
        return transport

    monkeypatch.setattr(AliyunOss2Transport, "from_credentials", from_credentials)
    monkeypatch.setenv("ROBOFLYWHEEL_CREDENTIAL_REPLAY_ACCESS_KEY_ID", "node-id")
    monkeypatch.setenv("ROBOFLYWHEEL_CREDENTIAL_REPLAY_ACCESS_KEY_SECRET", "node-secret")
    registry = create_default_storage_registry()
    store_profile = configured.stores["publication"]
    storage = cloudpickle.loads(
        cloudpickle.dumps(
            ReplayWorkerStorage(
                store_profile,
                registry=registry.freeze(),
                transfer=configured.transfer,
                worker_scratch_root=configured.worker_scratch_root,
            )
        )
    )

    def check_uploads():
        for transport in transports:
            assert transport.transfer_budget.profile == transfer
            path = transport._multipart_checkpoint_root
            assert path.is_relative_to(tmp_path / "workers")
            assert (
                transport.upload_file(
                    bucket="replay-regression",
                    key="probe",
                    local_path=source,
                    metadata={},
                    forbid_overwrite=True,
                )
                == "offline-etag"
            )
            assert path.is_dir()

    if operation == "publication":

        def publish(*args, **kwargs):
            check_uploads()
            return "governance", "annotation"

        monkeypatch.setattr(
            "recipe.govern.pipeline.ray_range_replay.publish_replay_dataset", publish
        )
        targets = []
        for kind, name in (
            (OutputKind.GOVERNANCE, "governance"),
            (OutputKind.ANNOTATION, "annotations"),
        ):
            binding = SimpleNamespace(
                kind=kind,
                store_name=name,
                scope=StorageScope.SERVICE_SHARED,
                required_capabilities=frozenset(),
            )
            targets.append(
                ReplayPublicationTarget(store_profile, binding, name, store_profile.root_uri, None)
            )
        assert _publish_dataset_on_worker(
            None,
            storage,
            *targets,
            ("parquet",),
            100,
            1000,
            SimpleNamespace(build=lambda: SimpleNamespace(close=lambda: None)),
        ) == (
            "governance",
            "annotation",
        )
        assert len(transports) == 2
    else:
        stores = build_worker_stores(deployment.freeze(), storage_registry=registry)
        try:
            check_uploads()
        finally:
            stores.close()
    assert calls
    assert all(call["num_threads"] == 1 and call["multipart_threshold"] == 1 for call in calls)
    assert configured.to_dict() == original


def _engine():
    engine = object.__new__(RayReplayRangeExecutor)
    engine.budget_bytes, engine.reserved_bytes, engine.peak_reserved_bytes = 64, 16, 16
    engine.worker_limit = 2
    engine._closed = False
    engine._pending, engine._copying, engine._assemblies = deque(), {}, {}
    engine._active, engine._operations = {"unrelated-range": None}, {}
    return engine


@pytest.mark.parametrize("failure", [False, True])
def test_operation_releases_only_its_lease_on_success_or_worker_error(monkeypatch, failure):
    engine = _engine()

    def get(_):
        assert engine.reserved_bytes == 48
        if failure:
            raise ValueError("Worker failed")
        return "published"

    monkeypatch.setitem(
        sys.modules, "ray", SimpleNamespace(get=get, wait=lambda refs, **kwargs: (refs, []))
    )
    operation = SimpleNamespace(remote=lambda: "publication-job")
    if failure:
        with pytest.raises(ValueError, match="Worker failed"):
            engine._run_operation(operation, (), budget_bytes=32)
    else:
        assert engine._run_operation(operation, (), budget_bytes=32) == "published"
    assert engine.reserved_bytes == 16 and engine.peak_reserved_bytes == 48
    assert engine.pending_count == 1 and engine._operations == {}


def test_interrupted_operation_keeps_running_ref_for_owner_cancellation(monkeypatch):
    engine = _engine()

    def interrupted(_):
        raise KeyboardInterrupt

    monkeypatch.setitem(
        sys.modules, "ray", SimpleNamespace(get=interrupted, wait=lambda refs, **kwargs: ([], refs))
    )
    with pytest.raises(KeyboardInterrupt):
        engine._run_operation(SimpleNamespace(remote=lambda: "running-job"), (), budget_bytes=32)
    assert engine._operations == {"running-job": 32}
    assert engine.reserved_bytes == 48 and engine.pending_count == 2


@pytest.mark.parametrize("amount", [-1, 0, True, 1.5, 65])
def test_invalid_or_oversized_lease_never_dispatches(monkeypatch, amount):
    engine = _engine()
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace())
    assert not engine.can_submit(amount)
    with pytest.raises(DataInvariantError, match="reservation"):
        engine._run_operation(SimpleNamespace(), (), budget_bytes=amount)
    assert engine.reserved_bytes == 16


def test_memory_cleanup_requires_all_readers_to_stop():
    engine = _engine()
    with pytest.raises(RuntimeError, match="stopped, drained"):
        engine.cleanup_artifacts()


def test_replay_workers_prefer_driver_and_allow_busy_node_spill(tmp_path, monkeypatch):
    import ray
    from ray.actor import ActorClass
    from ray.remote_function import RemoteFunction
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    node_id = "ab" * 28
    owner_options = {}
    task_options = []

    def create_owner(self, **options):
        owner_options.update(options)
        return "memory-owner"

    def submit_task(self, **options):
        task_options.append(options)

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: node_id)
    )
    monkeypatch.setattr(ActorClass, "_remote", create_owner)
    monkeypatch.setattr(RemoteFunction, "_remote", submit_task)
    engine = RayReplayRangeExecutor(
        checkpoint_path=tmp_path,
        storage=SimpleNamespace(),
        budget_bytes=1024,
        memory_budget_bytes=1024,
        output_prefix="replay",
    )
    # Real Ray decorators validate options; intercept dispatch before starting a cluster.
    for operation in (engine._prepare, engine._assemble, engine._publish, engine._catalog):
        operation.remote()
        selected = task_options[-1]
        strategy = selected["scheduling_strategy"]
        assert isinstance(strategy, NodeAffinitySchedulingStrategy)
        assert strategy.node_id == node_id and strategy.soft
        assert strategy._spill_on_unavailable and not strategy._fail_on_unavailable
        assert selected["num_cpus"] == 1 and selected["max_retries"] == 0
    assert owner_options["num_cpus"] == 0
    assert not owner_options["scheduling_strategy"].soft
    engine._stage.remote()
    assert task_options[-1]["num_cpus"] == 0
    assert not task_options[-1]["scheduling_strategy"].soft
