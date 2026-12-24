"""Full-content recovery over real Ray Workers, including corruption and failure."""

import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest
from tests.unit.training.test_worker_verification import Harness

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import (
    ObjectArtifactStore,
    StorageProviderRegistry,
    StorageScope,
    create_default_storage_registry,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.config import (
    StorageProfile,
    StoreProfile,
    TrainingSampleStorageProfile,
    TransferStorageProfile,
)
from recipe.common.storage.nas_mount import training_target_identity
from recipe.common.storage.verification import ContentVerificationScope
from recipe.deployment.configuration import DeploymentProfile
from recipe.deployment.worker import WorkerOperatorResources
from recipe.executor.content_verification import DistributedContentVerifier
from recipe.training.sample_library import (
    finalize_library,
    implementation_identity,
    validate_library,
)


def _resources_for(transport, root_uri):
    defaults = create_default_storage_registry()
    registry = StorageProviderRegistry()
    registry.register(
        replace(
            defaults.require("aliyun_oss"),
            validate_profile=lambda p: None,
            validate_credential_strategy=lambda p, c: None,
            build=lambda profile, credentials, budget: ObjectArtifactStore(
                profile.root_uri, transport=transport
            ),
        )
    )
    registry.freeze()
    storage = StorageProfile(
        stores={
            "output": StoreProfile(
                provider="aliyun_oss",
                root_uri=root_uri,
                auth_strategy="anonymous",
                scope=StorageScope.SERVICE_SHARED,
            )
        },
        training=TrainingSampleStorageProfile(store="output"),
        transfer=TransferStorageProfile(max_transfer_workers=4),
    )
    resources = WorkerOperatorResources(DeploymentProfile(storage=storage).freeze(), registry)
    stores = resources.source_stores()
    return resources, stores, training_target_identity(stores, "output", nas=False)


@pytest.mark.ray
def test_real_multinode_full_library_recovery(tmp_path, monkeypatch):
    import ray
    from ray.cluster_utils import Cluster

    (tmp_path / "fixture").mkdir()
    h = Harness(tmp_path / "fixture", monkeypatch)
    cleanup = ExitStack()
    cleanup.callback(h.close)
    try:
        h.run()
        jobs = tmp_path / "jobs.jsonl"
        jobs.write_bytes(b"".join(canonical_bytes(x) + b"\n" for x in h.jobs))
        payload = finalize_library(
            jobs,
            h.checkpoint,
            h.identity,
            h.artifacts,
            h.spec,
            "source",
            "library",
            2,
            7,
            implementation_identity(),
        )
        receipt = {"schema_version": "1", **payload}
        receipt["receipt_digest"] = digest(receipt)
        original = {
            k: (v.payload, dict(v.metadata), v.etag) for k, v in h.transport.objects.items()
        }
        resources, stores, target = _resources_for(h.transport, h.output.root_uri)
        cleanup.callback(stores.close)
        with tempfile.TemporaryDirectory(prefix="rfc-ind-", dir="/tmp") as temp:
            monkeypatch.setenv("RAY_TMPDIR", temp)
            Path(temp, "ray").mkdir()
            cluster = Cluster()
            try:
                cluster.add_node(
                    num_cpus=1,
                    include_dashboard=False,
                    temp_dir=temp,
                    object_store_memory=80 * 1024**2,
                )
                cluster.add_node(num_cpus=1, object_store_memory=80 * 1024**2)
                cluster.add_node(num_cpus=1, object_store_memory=80 * 1024**2)
                cluster.wait_for_nodes()
                with ContentVerificationScope() as scope:
                    backend = DistributedContentVerifier(
                        resources, "output", target, {"RAY_ADDRESS": cluster.address}
                    )
                    try:
                        artifacts = TrainingArtifacts(
                            stores,
                            "output",
                            tmp_path / "recovery",
                            verification=scope,
                            content_verifier=backend,
                        )
                        validate_library(receipt, artifacts)
                        assert len(backend._actors) == 2
                        worker_nodes = set(ray.get([a.ready.remote() for a in backend._actors]))
                        assert len(worker_nodes) == 2
                        assert str(ray.get_runtime_context().get_node_id()) not in worker_nodes
                        assert backend._next == len(h.refs())
                        first = backend._next
                        validate_library(receipt, artifacts)
                        assert backend._next == first
                    finally:
                        backend.close()
                assert not ray.is_initialized()
                assert all(node.any_processes_alive() for node in cluster.list_all_nodes())
                assert original == {
                    k: (v.payload, dict(v.metadata), v.etag) for k, v in h.transport.objects.items()
                }
                # A new invocation must read the shard again, even when forged metadata
                # and version appear unchanged. No corruption bypass can seed evidence.
                shard = next(key for key in h.transport.objects if key[1].endswith(".bin"))
                stored = h.transport.objects[shard]
                stored.payload = bytes([stored.payload[0] ^ 1]) + stored.payload[1:]
                corrupted = {
                    k: (v.payload, dict(v.metadata), v.etag) for k, v in h.transport.objects.items()
                }
                corrupted_resources, corrupted_stores, corrupted_target = _resources_for(
                    h.transport, h.output.root_uri
                )
                cleanup.callback(corrupted_stores.close)
                with ContentVerificationScope() as scope:
                    backend = DistributedContentVerifier(
                        corrupted_resources,
                        "output",
                        corrupted_target,
                        {"RAY_ADDRESS": cluster.address},
                    )
                    try:
                        artifacts = TrainingArtifacts(
                            corrupted_stores,
                            "output",
                            tmp_path / "corruption",
                            verification=scope,
                            content_verifier=backend,
                        )
                        with pytest.raises(ValueError, match="identity invalid"):
                            validate_library(receipt, artifacts)
                        assert backend._next > 0
                        assert not scope._active
                    finally:
                        backend.close()
                assert not ray.is_initialized()
                assert corrupted == {
                    k: (v.payload, dict(v.metadata), v.etag) for k, v in h.transport.objects.items()
                }
                stored.payload = original[shard][0]
                # A failed worker is a failed restore, never partial success; cleanup
                # must release every owned actor and disconnect without stopping nodes.
                with ContentVerificationScope() as scope:
                    backend = DistributedContentVerifier(
                        resources, "output", target, {"RAY_ADDRESS": cluster.address}
                    )
                    backend._start()
                    ray.kill(backend._actors[0], no_restart=True)
                    artifacts = TrainingArtifacts(
                        stores,
                        "output",
                        tmp_path / "partial-failure",
                        verification=scope,
                        content_verifier=backend,
                    )
                    with pytest.raises(ray.exceptions.RayError):
                        validate_library(receipt, artifacts)
                    assert not scope._active
                    with pytest.raises(RuntimeError, match="cleanup"):
                        backend.close()
                assert not ray.is_initialized()
                assert all(node.any_processes_alive() for node in cluster.list_all_nodes())
                assert original == {
                    k: (v.payload, dict(v.metadata), v.etag) for k, v in h.transport.objects.items()
                }
            finally:
                ray.shutdown()
                cluster.shutdown()
    finally:
        cleanup.close()
