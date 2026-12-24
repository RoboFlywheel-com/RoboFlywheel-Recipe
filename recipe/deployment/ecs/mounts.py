"""One role-aware bind plan for configuration, launcher and preflight."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal

from recipe.deployment.ecs.errors import EcsDeploymentError

if TYPE_CHECKING:
    from recipe.deployment.ecs.config import EcsDeploymentConfig


@dataclass(frozen=True)
class EcsBindMount:
    source: str
    target: str
    readonly: bool = False

    @property
    def specification(self) -> str:
        value = f"type=bind,source={self.source},target={self.target}"
        return value + (",readonly" if self.readonly else "")


def normalize_bind_mounts(mounts: tuple[EcsBindMount, ...]) -> tuple[EcsBindMount, ...]:
    by_target: dict[str, EcsBindMount] = {}
    for mount in mounts:
        if mount.target in by_target and by_target[mount.target] != mount:
            raise EcsDeploymentError(f"conflicting ECS bind target: {mount.target}")
        by_target[mount.target] = mount
    return tuple(by_target.values())


def common_bind_mounts(config: EcsDeploymentConfig) -> tuple[EcsBindMount, ...]:
    mounts = config.mounts
    result = []
    if mounts.nas_root is not None:
        result.append(EcsBindMount(mounts.nas_root, mounts.nas_root))
    result.append(
        EcsBindMount(mounts.credentials_host_path, mounts.credentials_container_path, True)
    )
    if mounts.model_api_key_host_path is not None:
        assert mounts.model_api_key_container_path is not None
        result.append(
            EcsBindMount(mounts.model_api_key_host_path, mounts.model_api_key_container_path, True)
        )
    if mounts.nas_root is None and mounts.model_cache_root is not None:
        result.append(EcsBindMount(mounts.model_cache_root, mounts.model_cache_root))
    return normalize_bind_mounts(tuple(result))


def build_bind_mounts(
    config: EcsDeploymentConfig, role: Literal["head", "worker"]
) -> tuple[EcsBindMount, ...]:
    mounts = config.mounts
    roots: tuple[str, ...]
    if role == "head":
        roots = (mounts.head_checkpoint_root, mounts.head_catalog_root)
        if mounts.nas_root is None:
            roots += config.shared_paths.all_paths
    elif role == "worker":
        roots = (mounts.worker_data_root,)
    else:
        raise EcsDeploymentError(f"unknown ECS mount role: {role}")
    result = normalize_bind_mounts(
        (*common_bind_mounts(config), *(EcsBindMount(p, p) for p in roots))
    )
    secrets = (mounts.credentials_host_path, mounts.model_api_key_host_path)
    for bind in result:
        if not bind.readonly:
            for secret in secrets:
                if secret is not None and PurePosixPath(secret).is_relative_to(
                    PurePosixPath(bind.source)
                ):
                    raise EcsDeploymentError(
                        f"{role} writable mount source {bind.source} "
                        f"contains credential source {secret}"
                    )
    return result
