"""Pure Ray Cluster Launcher configuration generation for static ECS nodes."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, cast

import yaml  # type: ignore[import-untyped]

from recipe.deployment.ecs.config import EcsDeploymentConfig
from recipe.deployment.ecs.errors import EcsDeploymentError
from recipe.deployment.ecs.mounts import build_bind_mounts, common_bind_mounts

_TOKEN = re.compile(r"^[0-9a-f]{12}$")
_CLUSTER_PREFIX = re.compile(r"^[a-z][a-z0-9-]{0,31}$")


@dataclass(frozen=True, slots=True)
class ClusterIdentity:
    """Unique identity shared by one job's Ray cluster and Docker containers."""

    token: str
    cluster_name: str
    container_name: str


@dataclass(frozen=True, slots=True)
class GeneratedClusterLauncherConfig:
    """One auditable Cluster Launcher document and its unique identity."""

    identity: ClusterIdentity
    document: dict[str, Any]

    def to_yaml(self) -> str:
        """Render deterministic YAML for this already-selected identity."""

        return cast(
            str,
            yaml.safe_dump(
                self.document,
                sort_keys=False,
                default_flow_style=False,
                width=120,
            ),
        )


def create_cluster_identity(prefix: str, *, token: str | None = None) -> ClusterIdentity:
    """Create a unique identity, with injectable token support for deterministic tests."""

    if not isinstance(prefix, str) or not _CLUSTER_PREFIX.fullmatch(prefix):
        raise EcsDeploymentError("cluster identity prefix must match [a-z][a-z0-9-]{0,31}")
    selected = uuid.uuid4().hex[:12] if token is None else token
    if not isinstance(selected, str) or not _TOKEN.fullmatch(selected):
        raise EcsDeploymentError("cluster identity token must contain 12 lowercase hex characters")
    cluster_name = f"{prefix}-{selected}"
    return ClusterIdentity(
        token=selected,
        cluster_name=cluster_name,
        container_name=f"{cluster_name}-ray",
    )


def generate_cluster_launcher_config(
    config: EcsDeploymentConfig,
    *,
    token: str | None = None,
) -> GeneratedClusterLauncherConfig:
    """Generate Ray 2.58 local-provider YAML without touching SSH, Docker, or Ray."""

    if not isinstance(config, EcsDeploymentConfig):
        raise TypeError("config must be an EcsDeploymentConfig")
    identity = create_cluster_identity(config.cluster_name_prefix, token=token)
    ray = config.ray
    mounts = config.mounts
    common_mounts = common_bind_mounts(config)
    head_mounts = build_bind_mounts(config, "head")
    worker_mounts = build_bind_mounts(config, "worker")

    # Ray 2.58 appends ``--net=host`` when it builds ``docker run``.
    # A network option here would make Docker reject the command as duplicated.
    common_run_options = [
        "--ulimit=nofile=65536:65536",
        f"--env=ROBOFLYWHEEL_IMAGE_REFERENCE={config.image.reference}",
        f"--env=EC_RUN_DIR={config.shared_paths.run_root}",
        f"--env=ROBOFLYWHEEL_CREDENTIALS_FILE={mounts.credentials_container_path}",
        *("--mount=" + bind.specification for bind in common_mounts),
    ]
    if mounts.model_api_key_host_path is not None:
        assert mounts.model_api_key_container_path is not None
        common_run_options.extend(
            (f"--env=DASHSCOPE_API_KEY_FILE={mounts.model_api_key_container_path}",)
        )
    if mounts.model_cache_root is not None:
        common_run_options.extend(
            (
                f"--env=TORCH_HOME={mounts.model_cache_root}/torch",
                f"--env=HF_HOME={mounts.model_cache_root}/hf",
                "--env=MPLCONFIGDIR=/tmp/matplotlib",
            )
        )
    if config.profile_policy and config.profile_policy.container_timezone:
        common_run_options.insert(1, f"--env=TZ={config.profile_policy.container_timezone}")
    head_run_options = [
        f"--shm-size={ray.head_shm_bytes}",
        f"--env=RAY_ADDRESS={config.nodes.head_ip}:{ray.gcs_port}",
        (
            "--env=ROBOFLYWHEEL_REQUIRED_WRITABLE_PATHS="
            + ":".join(
                p
                for p in (mounts.nas_root, mounts.head_checkpoint_root, mounts.head_catalog_root)
                if p is not None
            )
        ),
        *("--mount=" + bind.specification for bind in head_mounts if bind not in common_mounts),
    ]
    if ray.head_gpus:
        head_run_options.insert(0, "--gpus=all")
    worker_run_options = [
        f"--shm-size={ray.worker_shm_bytes}",
        (
            "--env=ROBOFLYWHEEL_REQUIRED_WRITABLE_PATHS="
            + ":".join(p for p in (mounts.nas_root, mounts.worker_data_root) if p is not None)
        ),
        *("--mount=" + bind.specification for bind in worker_mounts if bind not in common_mounts),
    ]
    if ray.worker_gpus:
        worker_run_options.insert(0, "--gpus=all")

    shared_ray_flags = (
        f"--min-worker-port={ray.min_worker_port} "
        f"--max-worker-port={ray.max_worker_port} "
        "--disable-usage-stats"
    )
    head_resources_flag = _head_resources_flag(ray.head_resources)
    head_command = (
        "ulimit -c unlimited; ray start --head "
        f"--node-ip-address={config.nodes.head_ip} --port={ray.gcs_port} "
        f"--dashboard-host={config.nodes.head_ip} --dashboard-port={ray.dashboard_port} "
        f"--num-cpus={ray.head_cpus} --num-gpus={ray.head_gpus} "
        f"--object-store-memory={ray.head_object_store_bytes} "
        f"{head_resources_flag}"
        f"{shared_ray_flags} --autoscaling-config=~/ray_bootstrap_config.yaml"
    )
    worker_command = (
        f"ray start --address=$RAY_HEAD_IP:{ray.gcs_port} "
        f"--num-cpus={ray.worker_cpus} --num-gpus={ray.worker_gpus} "
        f"--object-store-memory={ray.worker_object_store_bytes} "
        f"--object-spilling-directory={mounts.worker_data_root}/ray-spill "
        f"{shared_ray_flags}"
    )
    worker_count = len(config.nodes.worker_ips)

    document: dict[str, Any] = {
        "cluster_name": identity.cluster_name,
        "max_workers": worker_count,
        "min_workers": worker_count,
        "provider": {
            "type": "local",
            "head_ip": config.nodes.head_ip,
            "worker_ips": list(config.nodes.worker_ips),
            "use_internal_ips": True,
        },
        "auth": {
            "ssh_user": config.ssh.user,
            "ssh_private_key": config.ssh.private_key_path,
        },
        "docker": {
            "image": config.image.reference,
            "container_name": identity.container_name,
            "pull_before_run": config.image.pull_before_run,
            "disable_automatic_runtime_detection": True,
            "disable_shm_size_detection": True,
            "run_options": common_run_options,
            "head_run_options": head_run_options,
            "worker_run_options": worker_run_options,
        },
        "initialization_commands": [],
        "setup_commands": [],
        "head_setup_commands": [],
        "worker_setup_commands": [],
        "head_start_ray_commands": ["ray stop --force", head_command],
        "worker_start_ray_commands": ["ray stop --force", worker_command],
        "file_mounts": {},
        "cluster_synced_files": [],
        "file_mounts_sync_continuously": False,
        "rsync_exclude": [],
        "rsync_filter": [],
    }
    return GeneratedClusterLauncherConfig(identity=identity, document=document)


def _head_resources_flag(resources: tuple[tuple[str, int | float], ...]) -> str:
    if not resources:
        return ""
    encoded = json.dumps(dict(resources), sort_keys=True, separators=(",", ":"))
    return f"--resources='{encoded}' "
