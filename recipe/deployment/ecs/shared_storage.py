"""Cross-node qualification for deployment-owned shared POSIX paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from recipe.common.storage import (
    NasProbeRecord,
    PosixArtifactStore,
    StorageScope,
    create_nas_probe,
    observe_nas_probe,
    remove_nas_probe,
)
from recipe.deployment.ecs.errors import EcsClusterVerificationError
from recipe.deployment.ecs.verification import EcsClusterExpectation, EcsClusterSnapshot


@dataclass(frozen=True, slots=True)
class EcsSharedPathVerification:
    """Evidence that all declared Ray nodes share one exact POSIX path."""

    path: str
    writer_ip: str
    observer_ips: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "writer_ip": self.writer_ip,
            "observer_ips": list(self.observer_ips),
        }


def qualify_ecs_shared_paths(
    expectation: EcsClusterExpectation,
    snapshot: EcsClusterSnapshot,
) -> tuple[EcsSharedPathVerification, ...]:
    """Run writer/CAS on Head and exact-path observers on every Worker."""

    if not expectation.shared_paths:
        return ()
    try:
        import ray
    except ImportError as error:  # pragma: no cover - optional dependency boundary
        raise EcsClusterVerificationError(
            ("Ray is required for shared-path qualification",)
        ) from error

    nodes = {node.ip: node for node in snapshot.nodes}
    head_ip = expectation.nodes[0].ip
    worker_ips = tuple(node.ip for node in expectation.nodes if node.role == "worker")
    if head_ip not in nodes or any(ip not in nodes for ip in worker_ips):
        raise EcsClusterVerificationError(
            ("shared-path qualification requires the already verified exact node set",)
        )
    started_here = not ray.is_initialized()
    if started_here:
        ray.init(address="auto")
    create_remote = ray.remote(num_cpus=0)(_create_probe)
    observe_remote = ray.remote(num_cpus=0)(_observe_probe)
    remove_remote = ray.remote(num_cpus=0)(_remove_probe)
    evidence: list[EcsSharedPathVerification] = []
    try:
        for path in expectation.shared_paths:
            created = create_remote.options(resources={f"node:{head_ip}": 0.001}).remote(path)
            probe_raw = ray.get(created)
            observers = [
                observe_remote.options(resources={f"node:{ip}": 0.001}).remote(path, probe_raw)
                for ip in worker_ips
            ]
            try:
                ray.get(observers)
            finally:
                ray.get(
                    remove_remote.options(resources={f"node:{head_ip}": 0.001}).remote(
                        path, probe_raw
                    )
                )
            evidence.append(
                EcsSharedPathVerification(
                    path=path,
                    writer_ip=head_ip,
                    observer_ips=worker_ips,
                )
            )
    except Exception as error:
        raise EcsClusterVerificationError(
            (f"shared POSIX qualification failed: {type(error).__name__}: {error}",)
        ) from error
    finally:
        if started_here:
            ray.shutdown()
    return tuple(evidence)


def _create_probe(path: str) -> dict[str, object]:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    store = PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)
    return create_nas_probe(store).to_dict()


def _observe_probe(path: str, probe_raw: dict[str, object]) -> None:
    store = PosixArtifactStore(path, scope=StorageScope.CLUSTER_SHARED)
    observe_nas_probe(store, NasProbeRecord.from_dict(probe_raw))


def _remove_probe(path: str, probe_raw: dict[str, object]) -> None:
    store = PosixArtifactStore(path, scope=StorageScope.CLUSTER_SHARED)
    remove_nas_probe(store, NasProbeRecord.from_dict(probe_raw))
