from __future__ import annotations

import sys
from pathlib import Path

from tests.ecs_deployment_fakes import generic_ecs_dict

from recipe.deployment.ecs import EcsDeploymentConfig
from recipe.deployment.ecs.shared_storage import (
    _create_probe,
    _observe_probe,
    _remove_probe,
    qualify_ecs_shared_paths,
)
from recipe.deployment.ecs.verification import (
    EcsClusterSnapshot,
    EcsRayNodeSnapshot,
    EcsRayRuntimeProbe,
    build_ecs_cluster_expectation,
)


def test_shared_path_probe_reuses_provider_neutral_nas_primitives(tmp_path: Path) -> None:
    shared = tmp_path / "runs"

    probe = _create_probe(str(shared))
    _observe_probe(str(shared), probe)
    _remove_probe(str(shared), probe)

    assert shared.is_dir()
    assert list(shared.rglob("visibility.bin")) == []


def test_qualify_shared_paths_pins_head_writer_and_all_worker_observers(
    tmp_path: Path,
    monkeypatch,
) -> None:
    raw = generic_ecs_dict(worker_count=2)
    raw["mounts"] = {
        "nas_root": str(tmp_path / "shared"),
        "head_checkpoint_root": str(tmp_path / "head-checkpoints"),
        "worker_data_root": str(tmp_path / "worker-data"),
        "credentials_host_path": str(tmp_path / "credentials.toml"),
        "credentials_container_path": "/run/secrets/example/credentials.toml",
    }
    config = EcsDeploymentConfig.from_dict(raw)
    expectation = build_ecs_cluster_expectation(config)
    snapshot = EcsClusterSnapshot(
        tuple(
            EcsRayNodeSnapshot(
                node_id=f"node-{index}",
                ip=node.ip,
                resources=(),
                runtime=EcsRayRuntimeProbe(
                    node_id=f"node-{index}",
                    ip=node.ip,
                    python_version=expectation.python_version,
                    ray_version=expectation.ray_version,
                    recipe_version=expectation.recipe_version,
                    image_reference=expectation.image_reference,
                    shm_total_bytes=node.shm_bytes,
                    gpu_models=(),
                ),
            )
            for index, node in enumerate(expectation.nodes)
        )
    )
    placements: list[dict[str, float]] = []

    class RemoteFunction:
        def __init__(self, function) -> None:
            self.function = function

        def options(self, *, resources: dict[str, float]):
            placements.append(resources)
            return self

        def remote(self, *args):
            return self.function(*args)

    class FakeRay:
        initialized = False
        shutdown_called = False

        @classmethod
        def is_initialized(cls) -> bool:
            return cls.initialized

        @classmethod
        def init(cls, *, address: str) -> None:
            assert address == "auto"
            cls.initialized = True

        @staticmethod
        def remote(*, num_cpus: int):
            assert num_cpus == 0
            return RemoteFunction

        @staticmethod
        def get(value):
            return value

        @classmethod
        def shutdown(cls) -> None:
            cls.shutdown_called = True
            cls.initialized = False

    monkeypatch.setitem(sys.modules, "ray", FakeRay)

    evidence = qualify_ecs_shared_paths(expectation, snapshot)

    assert [item.path for item in evidence] == list(expectation.shared_paths)
    assert all(item.writer_ip == config.nodes.head_ip for item in evidence)
    assert all(item.observer_ips == config.nodes.worker_ips for item in evidence)
    expected_per_path = [
        {f"node:{config.nodes.head_ip}": 0.001},
        *({f"node:{ip}": 0.001} for ip in config.nodes.worker_ips),
        {f"node:{config.nodes.head_ip}": 0.001},
    ]
    assert placements == expected_per_path * len(expectation.shared_paths)
    assert FakeRay.shutdown_called is True
    for shared_path in expectation.shared_paths:
        assert list(Path(shared_path).rglob("visibility.bin")) == []
