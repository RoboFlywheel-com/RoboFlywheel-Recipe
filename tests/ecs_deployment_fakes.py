"""Reusable secret-free ECS deployment fixtures."""

from __future__ import annotations

_DIGEST = "a" * 64
VALID_IMAGE_REFERENCE = f"registry.example.invalid/ray/recipe@sha256:{_DIGEST}"


def generic_ecs_dict(*, worker_count: int = 1) -> dict[str, object]:
    """Return one mutable generic static ECS deployment mapping."""

    return {
        "schema_version": "1",
        "cluster_name_prefix": "example",
        "ssh": {
            "user": "clusterops",
            "private_key_path": "/home/clusterops/.ssh/id_ed25519",
        },
        "nodes": {
            "head_ip": "10.20.0.10",
            "worker_ips": [f"10.20.0.{index}" for index in range(11, 11 + worker_count)],
        },
        "image": {
            "reference": VALID_IMAGE_REFERENCE,
        },
        "software": {
            "architecture": "x86_64",
            "python_version": "3.12",
            "ray_version": "2.58.0",
            "recipe_version": "0.1.0.dev0",
        },
        "mounts": {
            "nas_root": "/mnt/shared",
            "head_checkpoint_root": "/data/head/checkpoints",
            "head_catalog_root": "/data/head/catalogs",
            "worker_data_root": "/data/worker",
            "credentials_host_path": "/etc/example/credentials.toml",
            "credentials_container_path": "/run/secrets/example/credentials.toml",
        },
        "ray": {
            "head_cpus": 2,
            "head_gpus": 0,
            "worker_cpus": 4,
            "worker_gpus": 0,
            "head_object_store_bytes": 2 * 1024**3,
            "worker_object_store_bytes": 3 * 1024**3,
            "head_shm_bytes": 3 * 1024**3,
            "worker_shm_bytes": 4 * 1024**3,
        },
    }


def valid_ecs_dict() -> dict[str, object]:
    """Return a two-worker synthetic GPU deployment."""

    raw = generic_ecs_dict(worker_count=2)
    ray = raw["ray"]
    assert isinstance(ray, dict)
    ray.update(worker_gpus=1, head_resources={"checkpoint_head": 1})
    return raw
