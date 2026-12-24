"""Invocation-local full-content verification on an explicitly connected Ray cluster."""

from __future__ import annotations

import hashlib
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.layout import package_root
from recipe.common.storage import ArtifactRef, ArtifactStore, VerificationLevel, VerificationResult
from recipe.common.storage.nas_mount import training_target_identity
from recipe.deployment.worker import WorkerOperatorResources


def _code_digest() -> str:
    root = package_root()
    paths = (
        "executor/content_verification.py",
        "common/storage/object.py",
        "common/storage/_io.py",
        "common/storage/providers/aliyun_oss.py",
        "common/storage/providers/_oss_crc64.py",
    )
    return digest({p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths})


@dataclass(frozen=True)
class _VerifiedContent:
    result: VerificationResult
    proof: str


def _proof(nonce: str, ref: ArtifactRef, result: VerificationResult) -> str:
    observed = result.observed
    return digest(
        {
            "nonce": nonce,
            "ref": ref.to_dict(),
            "result": {
                "valid": result.valid,
                "level": result.level.value,
                "status": result.status.value,
                "message": result.message,
                "observed": None
                if observed is None
                else {
                    "location": observed.location.to_dict(),
                    "size_bytes": observed.size_bytes,
                    "version": observed.version,
                    "sha256": observed.sha256,
                    "metadata": dict(observed.metadata),
                },
            },
        }
    )


class _ContentWorker:
    def __init__(
        self,
        resources: WorkerOperatorResources,
        store_name: str,
        target: Mapping[str, object],
        nonce: str,
        implementation: str,
    ) -> None:
        if _code_digest() != implementation:
            raise ValueError("content verification Worker implementation differs from Driver")
        self.resources = replace(resources, _stores=None, training_target=target)
        self.stores = self.resources.source_stores()
        self.store = self.stores.require(store_name)
        if training_target_identity(self.stores, store_name, nas=False) != target:
            raise ValueError("content verification Worker target differs from Driver")
        self.nonce = nonce

    def ready(self) -> str:
        import ray

        return str(ray.get_runtime_context().get_node_id())

    def verify(self, raw: Mapping[str, object]) -> _VerifiedContent:
        ref = ArtifactRef.from_dict(raw)
        result = self.store.verify(ref, level=VerificationLevel.CONTENT)
        return _VerifiedContent(result, _proof(self.nonce, ref, result))

    def close(self) -> None:
        self.stores.close()


class DistributedContentVerifier:
    """One bounded Actor per existing Worker; payload bytes never return to Driver.

    The caller retains the normal post-read version barrier and invocation-local
    evidence. This adapter changes only where CONTENT reads execute.
    """

    def __init__(
        self,
        resources: WorkerOperatorResources,
        store_name: str,
        target: Mapping[str, object],
        environment: Mapping[str, str],
    ) -> None:
        self.resources, self.store_name, self.target = resources, store_name, dict(target)
        self.environment = dict(environment)
        self._nonce = uuid.uuid4().hex
        self._condition = threading.Condition()
        self._actors: list[Any] = []
        self._client: Any = None
        self._next = self._active = 0
        self._closed = False
        self._error: BaseException | None = None

    def _start(self) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        from recipe.executor.cluster.client import ClusterClient

        if self.environment.get("RAY_ADDRESS", "").strip() in ("", "local"):
            raise ConfigurationError(
                "distributed training recovery requires an existing RAY_ADDRESS"
            )
        if ray.is_initialized():
            raise ConfigurationError(
                "distributed recovery cannot take over an initialized Ray session"
            )
        client = ClusterClient(environment=self.environment)
        client.start()
        self._client = client
        driver_node = ray.get_runtime_context().get_node_id()
        nodes = sorted(
            str(node["NodeID"])
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("CPU", 0) >= 1
        )
        workers = [node for node in nodes if node != driver_node]
        if not workers:
            raise ConfigurationError("distributed training recovery requires an existing Worker")
        profile = self.resources.deployment.thaw().storage
        if profile is None:
            raise ConfigurationError("distributed content verification requires storage resources")
        concurrency = profile.transfer.max_transfer_workers
        actor_class = ray.remote(
            num_cpus=1, max_concurrency=concurrency, max_restarts=0, max_task_retries=0
        )(_ContentWorker)
        implementation = _code_digest()
        for node in workers[:concurrency]:
            self._actors.append(
                actor_class.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node, soft=False)
                ).remote(
                    replace(self.resources, _stores=None),
                    self.store_name,
                    self.target,
                    self._nonce,
                    implementation,
                )
            )
        ready = ray.get([a.ready.remote() for a in self._actors], timeout=60)
        if ready != workers[:concurrency]:
            raise ValueError("content verification Worker node placement differs")

    def __call__(self, store: ArtifactStore, ref: ArtifactRef) -> VerificationResult:
        if not ref.location.uri.endswith(".bin"):
            return store.verify(ref, level=VerificationLevel.CONTENT)
        import ray

        with self._condition:
            if self._closed:
                raise RuntimeError("distributed content verifier is closed")
            if self._error is not None:
                raise RuntimeError("distributed content verifier failed") from self._error
            try:
                if not self._actors:
                    self._start()
            except BaseException as error:
                self._error = error
                raise
            actor = self._actors[self._next % len(self._actors)]
            self._next += 1
            self._active += 1
        try:
            checked = ray.get(actor.verify.remote(ref.to_dict()))
            if (
                not isinstance(checked, _VerifiedContent)
                or checked.result.level is not VerificationLevel.CONTENT
                or checked.proof != _proof(self._nonce, ref, checked.result)
            ):
                raise ValueError("content verification Worker returned invalid invocation evidence")
            return checked.result
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            while self._active:
                self._condition.wait()
        if self._client is None:
            return
        import ray

        failures: list[Exception] = []
        try:
            for actor in self._actors:
                # A failed Actor cannot be closed normally; always terminate our Actors.
                try:
                    ray.get(actor.close.remote(), timeout=30)
                except Exception as error:
                    failures.append(error)
                finally:
                    try:
                        ray.kill(actor, no_restart=True)
                    except Exception as error:
                        failures.append(error)
            if failures:
                raise RuntimeError("content verification Worker cleanup failed") from failures[0]
        finally:
            self._client.close()
