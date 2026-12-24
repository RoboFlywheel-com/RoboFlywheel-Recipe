from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from tests.unit.common.storage.test_content_verification_scope import committed

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import VerificationLevel
from recipe.common.storage.verification import ContentVerificationScope
from recipe.deployment.configuration import DeploymentProfile
from recipe.deployment.resume import record_compatible_deployment_resume
from recipe.executor.content_verification import (
    DistributedContentVerifier,
    _ContentWorker,
    _proof,
    _VerifiedContent,
)


def test_recovery_configuration_roundtrip_and_default_omission(tmp_path):
    from tests.deployment_fixtures import deployment_document

    raw = deployment_document(tmp_path)
    original = DeploymentProfile.from_dict(raw)
    assert original.training_recovery == "local"
    assert "training_recovery" not in original.to_dict()["execution"]
    assert "training_recovery" not in original.to_effective_dict()["execution"]
    raw.setdefault("execution", {})["training_recovery"] = "distributed"
    active = DeploymentProfile.from_dict(raw)
    assert active.freeze().thaw().training_recovery == "distributed"
    assert DeploymentProfile.from_dict(active.to_dict()) == active
    assert active.to_effective_dict()["execution"]["training_recovery"] == "distributed"


@pytest.mark.parametrize("mode", [None, True, 1, {}, "ray", "auto"])
def test_invalid_recovery_mode_rejected(tmp_path, mode):
    from tests.deployment_fixtures import deployment_document

    raw = deployment_document(tmp_path)
    raw.setdefault("execution", {})["training_recovery"] = mode
    with pytest.raises(ConfigurationError, match="training_recovery"):
        DeploymentProfile.from_dict(raw)


def test_recovery_mode_resume_preserves_frozen_deployment(tmp_path):
    import yaml
    from tests.deployment_fixtures import deployment_document

    raw = DeploymentProfile.from_dict(deployment_document(tmp_path)).to_dict()
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(raw))
    original = target.read_bytes()
    requested = DeploymentProfile.from_dict(raw).to_dict()
    requested["execution"]["training_recovery"] = "distributed"
    record_compatible_deployment_resume(target, requested)
    assert target.read_bytes() == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == requested
    record_compatible_deployment_resume(target, raw)
    assert target.read_bytes() == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == raw


@pytest.mark.parametrize("fault", [None, "content", "after_read", "wrong_level", "exception"])
def test_delegated_content_keeps_full_bytes_and_read_after_version_barrier(tmp_path, fault):
    store, transport, ref = committed(tmp_path)
    delegated = []

    def verify(selected, artifact):
        delegated.append(artifact)
        assert selected is store
        if fault == "exception":
            raise OSError("read failed")
        if fault == "content":
            transport.objects[("tests", "samples/data.bin")].payload = b"bad"
        result = store.verify(artifact, level=VerificationLevel.CONTENT)
        if fault == "after_read":
            transport.corrupt("tests", "samples/data.bin", b"replaced", preserve_metadata=True)
        if fault == "wrong_level":
            return replace(result, level=VerificationLevel.IDENTITY)
        return result

    with ContentVerificationScope() as scope:
        if fault in ("exception", "wrong_level"):
            with pytest.raises((OSError, ValueError)):
                scope.verify(store, ref, content_verifier=verify)
        else:
            assert scope.verify(store, ref, content_verifier=verify).valid == (fault is None)
        if fault is None:
            assert scope.verify(store, ref, content_verifier=verify).valid
            assert len(delegated) == 1
            assert len(transport.opened_objects) == 1
        else:
            assert scope._connection.execute("SELECT COUNT(*) FROM verified").fetchone()[0] == 0
        assert not scope._active
    if fault is None:
        with ContentVerificationScope() as other:
            assert other.verify(store, ref, content_verifier=verify).valid
        assert len(delegated) == 2


def test_unqualified_store_never_delegates(tmp_path):
    store, transport, ref = committed(tmp_path, content_version=False)

    def forbidden(*args):
        pytest.fail("unqualified contents must be read locally")

    with ContentVerificationScope() as scope:
        for _ in range(2):
            assert scope.verify(store, ref, content_verifier=forbidden).valid
    assert len(transport.opened_objects) == 2


@pytest.mark.parametrize("fault", [None, "nonce", "reference", "level", "missing"])
def test_worker_result_bound_to_exact_ref_and_invocation(tmp_path, monkeypatch, fault):
    import ray

    store, transport, ref = committed(tmp_path)
    pool = DistributedContentVerifier(None, "output", {}, {})
    worker = object.__new__(_ContentWorker)
    worker.store, worker.nonce = store, pool._nonce

    def remote(raw):
        response = worker.verify(raw)
        if fault == "nonce":
            return replace(response, proof=_proof("old-nonce", ref, response.result))
        if fault == "reference":
            return replace(
                response, proof=_proof(pool._nonce, replace(ref, version="other"), response.result)
            )
        if fault == "level":
            result = replace(response.result, level=VerificationLevel.IDENTITY)
            return _VerifiedContent(result, _proof(pool._nonce, ref, result))
        if fault == "missing":
            return None
        return response

    pool._actors = [SimpleNamespace(verify=SimpleNamespace(remote=remote))]
    monkeypatch.setattr(ray, "get", lambda value: value)
    if fault is None:
        assert pool(store, ref).valid
        assert len(transport.opened_objects) == 1
    else:
        with pytest.raises(ValueError, match="invocation evidence"):
            pool(store, ref)
    assert pool._active == 0
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool(store, ref)


def test_existing_ray_session_not_owned_or_closed(monkeypatch):
    import ray

    pool = DistributedContentVerifier(None, "output", {}, {"RAY_ADDRESS": "existing:6379"})
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "shutdown", lambda: pytest.fail("borrowed Ray session shut down"))
    with pytest.raises(ConfigurationError, match="initialized"):
        pool._start()
    assert pool._client is None
    pool.close()


@pytest.mark.parametrize("address", ["", " ", "local", " local "])
def test_missing_cluster_address_never_starts_local_ray(monkeypatch, address):
    from recipe.executor.cluster.client import ClusterClient

    monkeypatch.setattr(ClusterClient, "start", lambda self: pytest.fail("unexpected local Ray"))
    pool = DistributedContentVerifier(None, "output", {}, {"RAY_ADDRESS": address})
    with pytest.raises(ConfigurationError, match="RAY_ADDRESS"):
        pool._start()
    pool.close()


def test_close_attempts_every_owned_actor_after_failure(monkeypatch):
    import ray

    killed, disconnected = [], []
    pool = DistributedContentVerifier(None, "output", {}, {})
    pool._client = SimpleNamespace(close=lambda: disconnected.append(True))
    pool._actors = [
        SimpleNamespace(close=SimpleNamespace(remote=lambda: "bad")),
        SimpleNamespace(close=SimpleNamespace(remote=lambda: "ok")),
    ]

    def get(value, **kwargs):
        if value == "bad":
            raise RuntimeError("dead actor")
        return value

    monkeypatch.setattr(ray, "get", get)
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor))
    with pytest.raises(RuntimeError, match="cleanup"):
        pool.close()
    assert killed == pool._actors and disconnected == [True]
