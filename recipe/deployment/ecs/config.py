"""Strict deployment-only configuration for static ECS Ray clusters."""

from __future__ import annotations

import ipaddress
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath

import yaml  # type: ignore[import-untyped]

from recipe.deployment.ecs.errors import EcsDeploymentError
from recipe.deployment.ecs.profiles import EcsDeploymentProfile

_SCHEMA_VERSION = "1"
_MIB_SCHEMA_VERSION = "2"
_MIB_RAY_FIELDS = {
    "head_object_store_mib": "head_object_store_bytes",
    "worker_object_store_mib": "worker_object_store_bytes",
    "head_shm_mib": "head_shm_bytes",
    "worker_shm_mib": "worker_shm_bytes",
}
_CLUSTER_PREFIX = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_SSH_USER = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
_RESOURCE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_PYTHON_VERSION = re.compile(r"^[0-9]+\.[0-9]+$")
_PACKAGE_VERSION = re.compile(r"^[0-9](?:[0-9A-Za-z.+-]*[0-9A-Za-z])?$")
_SUPPORTED_ARCHITECTURES = frozenset({"aarch64", "x86_64"})
_REGISTRY_IMAGE_REFERENCE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9.-]*(?::[0-9]+)?/"
    r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+@sha256:[0-9a-f]{64}$"
)
_LOCAL_IMAGE_ID = re.compile(r"^sha256:[0-9a-f]{64}$")
_RFC1918_NETWORKS = tuple(
    ipaddress.ip_network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "access_key",
        "access_key_id",
        "access_key_secret",
        "ak",
        "docker_password",
        "password",
        "registry_password",
        "secret",
        "secret_access_key",
        "security_token",
        "session_token",
        "sk",
        "token",
    }
)
_RESERVED_RAY_RESOURCES = frozenset({"CPU", "GPU", "memory", "object_store_memory"})
RayResourceValue = int | float


@dataclass(frozen=True, slots=True)
class EcsSshConfig:
    """Non-root SSH identity used by Ray Cluster Launcher."""

    user: str
    private_key_path: str

    def __post_init__(self) -> None:
        if not isinstance(self.user, str) or not _SSH_USER.fullmatch(self.user):
            raise EcsDeploymentError("ecs.ssh.user must be a valid lowercase POSIX-style user name")
        if self.user == "root":
            raise EcsDeploymentError("ecs.ssh.user must be a dedicated non-root user")
        object.__setattr__(
            self,
            "private_key_path",
            _absolute_path(self.private_key_path, field="ecs.ssh.private_key_path"),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsSshConfig:
        _reject_unknown(raw, {"user", "private_key_path"}, field="ecs.ssh")
        return cls(
            user=_required_string(raw, "user", field="ecs.ssh.user"),
            private_key_path=_required_string(
                raw,
                "private_key_path",
                field="ecs.ssh.private_key_path",
            ),
        )


@dataclass(frozen=True, slots=True)
class EcsNodeConfig:
    """Frozen private addresses for one Head and one or more homogeneous Workers."""

    head_ip: str
    worker_ips: tuple[str, ...]

    def __post_init__(self) -> None:
        head_ip = _private_ipv4(self.head_ip, field="ecs.nodes.head_ip")
        if (
            not isinstance(self.worker_ips, tuple)
            or not self.worker_ips
            or not all(isinstance(item, str) for item in self.worker_ips)
        ):
            raise EcsDeploymentError("ecs.nodes.worker_ips must contain at least one address")
        worker_ips = tuple(
            _private_ipv4(item, field=f"ecs.nodes.worker_ips[{index}]")
            for index, item in enumerate(self.worker_ips)
        )
        addresses = (head_ip, *worker_ips)
        if len(set(addresses)) != len(addresses):
            raise EcsDeploymentError("ecs node addresses must be unique")
        object.__setattr__(self, "head_ip", head_ip)
        object.__setattr__(self, "worker_ips", worker_ips)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsNodeConfig:
        _reject_unknown(raw, {"head_ip", "worker_ips"}, field="ecs.nodes")
        workers = _string_sequence(raw.get("worker_ips"), field="ecs.nodes.worker_ips")
        if not workers:
            raise EcsDeploymentError("ecs.nodes.worker_ips must contain at least one address")
        return cls(
            head_ip=_required_string(raw, "head_ip", field="ecs.nodes.head_ip"),
            worker_ips=workers,
        )


@dataclass(frozen=True, slots=True)
class EcsImageConfig:
    """Immutable image identity already available to, or pullable by, every node."""

    reference: str
    pull_before_run: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.reference, str) or not (
            _REGISTRY_IMAGE_REFERENCE.fullmatch(self.reference)
            or _LOCAL_IMAGE_ID.fullmatch(self.reference)
        ):
            raise EcsDeploymentError(
                "ecs.image.reference must be either a credential-free "
                "registry/namespace/repository reference pinned by a lowercase @sha256 "
                "digest or a lowercase local sha256 image ID"
            )
        if not isinstance(self.pull_before_run, bool):
            raise EcsDeploymentError("ecs.image.pull_before_run must be a boolean")
        if _LOCAL_IMAGE_ID.fullmatch(self.reference) and self.pull_before_run:
            raise EcsDeploymentError(
                "ecs.image.pull_before_run must be false for a preloaded local image ID"
            )

    @property
    def is_local_image_id(self) -> bool:
        """Return whether the identity names a preloaded Docker image by local ID."""

        return _LOCAL_IMAGE_ID.fullmatch(self.reference) is not None

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsImageConfig:
        _reject_unknown(raw, {"reference", "pull_before_run"}, field="ecs.image")
        pull_before_run = raw.get("pull_before_run", True)
        if not isinstance(pull_before_run, bool):
            raise EcsDeploymentError("ecs.image.pull_before_run must be a boolean")
        return cls(
            reference=_required_string(raw, "reference", field="ecs.image.reference"),
            pull_before_run=pull_before_run,
        )


@dataclass(frozen=True, slots=True)
class EcsSoftwareConfig:
    """Expected host architecture and immutable container software identity."""

    architecture: str
    python_version: str
    ray_version: str
    recipe_version: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.architecture, str)
            or self.architecture not in _SUPPORTED_ARCHITECTURES
        ):
            supported = ", ".join(sorted(_SUPPORTED_ARCHITECTURES))
            raise EcsDeploymentError(f"ecs.software.architecture must be one of: {supported}")
        if not isinstance(self.python_version, str) or not _PYTHON_VERSION.fullmatch(
            self.python_version
        ):
            raise EcsDeploymentError(
                "ecs.software.python_version must be an explicit major.minor version"
            )
        for field_name in ("ray_version", "recipe_version"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not _PACKAGE_VERSION.fullmatch(value):
                raise EcsDeploymentError(
                    f"ecs.software.{field_name} must be an explicit package version"
                )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsSoftwareConfig:
        allowed = {"architecture", "python_version", "ray_version", "recipe_version"}
        _reject_unknown(raw, allowed, field="ecs.software")
        return cls(
            architecture=_required_string(raw, "architecture", field="ecs.software.architecture"),
            python_version=_required_string(
                raw, "python_version", field="ecs.software.python_version"
            ),
            ray_version=_required_string(raw, "ray_version", field="ecs.software.ray_version"),
            recipe_version=_required_string(
                raw, "recipe_version", field="ecs.software.recipe_version"
            ),
        )


@dataclass(frozen=True, slots=True)
class EcsMountConfig:
    """Host paths mounted into the Head and homogeneous Worker containers."""

    nas_root: str | None
    head_checkpoint_root: str
    head_catalog_root: str
    worker_data_root: str
    credentials_host_path: str = "/etc/roboflywheel/credentials.toml"
    credentials_container_path: str = "/run/secrets/roboflywheel/credentials.toml"
    model_api_key_host_path: str | None = None
    model_api_key_container_path: str | None = None
    model_cache_root: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "head_checkpoint_root",
            "head_catalog_root",
            "worker_data_root",
            "credentials_host_path",
            "credentials_container_path",
        ):
            object.__setattr__(
                self,
                name,
                _absolute_path(getattr(self, name), field=f"ecs.mounts.{name}"),
            )
        if (self.model_api_key_host_path is None) != (self.model_api_key_container_path is None):
            raise EcsDeploymentError("ecs.mounts model API key paths must be supplied together")
        if self.model_api_key_host_path is not None:
            for name in ("model_api_key_host_path", "model_api_key_container_path"):
                object.__setattr__(
                    self,
                    name,
                    _absolute_path(getattr(self, name), field=f"ecs.mounts.{name}"),
                )
        if self.model_cache_root is not None:
            object.__setattr__(
                self,
                "model_cache_root",
                _absolute_path(self.model_cache_root, field="ecs.mounts.model_cache_root"),
            )
        nas_root = (
            None
            if self.nas_root is None
            else PurePosixPath(_absolute_path(self.nas_root, field="ecs.mounts.nas_root"))
        )
        if nas_root is not None:
            object.__setattr__(self, "nas_root", str(nas_root))
        checkpoint_root = PurePosixPath(self.head_checkpoint_root)
        catalog_root = PurePosixPath(self.head_catalog_root)
        worker_root = PurePosixPath(self.worker_data_root)
        credentials_host = PurePosixPath(self.credentials_host_path)
        credentials_container = PurePosixPath(self.credentials_container_path)
        if nas_root == PurePosixPath("/"):
            raise EcsDeploymentError("ecs.mounts.nas_root must not be the filesystem root")
        if checkpoint_root == PurePosixPath("/") or (
            nas_root is not None and _paths_overlap(checkpoint_root, nas_root)
        ):
            raise EcsDeploymentError(
                "ecs.mounts.head_checkpoint_root must be on Head-local storage and must not "
                "overlap nas_root"
            )
        if catalog_root == PurePosixPath("/") or (
            nas_root is not None and _paths_overlap(catalog_root, nas_root)
        ):
            raise EcsDeploymentError(
                "ecs.mounts.head_catalog_root must be on Head-local storage and must not "
                "overlap nas_root"
            )
        if _paths_overlap(catalog_root, checkpoint_root):
            raise EcsDeploymentError(
                "ecs.mounts.head_catalog_root must not overlap head_checkpoint_root"
            )
        # Head-only roots and the Worker-only root live on different hosts and are never
        # bind-mounted into the same container, so their identical path prefixes are safe.
        if worker_root == PurePosixPath("/") or (
            nas_root is not None and _paths_overlap(worker_root, nas_root)
        ):
            raise EcsDeploymentError(
                "ecs.mounts.worker_data_root must be Worker-local storage and must not "
                "overlap nas_root"
            )
        if nas_root is not None and credentials_host.is_relative_to(nas_root):
            raise EcsDeploymentError(
                "ecs.mounts.credentials_host_path must not place credentials on NAS"
            )
        mounted_data_roots = tuple(
            p for p in (nas_root, checkpoint_root, catalog_root, worker_root) if p is not None
        )
        if any(credentials_container.is_relative_to(root) for root in mounted_data_roots):
            raise EcsDeploymentError(
                "ecs.mounts.credentials_container_path must be outside data mount roots"
            )
        if self.model_cache_root is not None:
            cache_root = PurePosixPath(self.model_cache_root)
            if cache_root == PurePosixPath("/") or credentials_container.is_relative_to(cache_root):
                raise EcsDeploymentError("ecs.mounts.model_cache_root must not expose secrets or /")
            if nas_root is not None and (
                cache_root == nas_root or not cache_root.is_relative_to(nas_root)
            ):
                raise EcsDeploymentError(
                    "ecs.mounts.model_cache_root must be a subdirectory under ecs.mounts.nas_root"
                )
        if self.model_api_key_host_path is not None:
            assert self.model_api_key_container_path is not None
            model_host = PurePosixPath(self.model_api_key_host_path)
            model_container = PurePosixPath(self.model_api_key_container_path)
            if (nas_root is not None and model_host.is_relative_to(nas_root)) or any(
                model_container.is_relative_to(root) for root in mounted_data_roots
            ):
                raise EcsDeploymentError("ecs.mounts model API key must be outside data roots")
            if model_host == credentials_host or model_container == credentials_container:
                raise EcsDeploymentError(
                    "ecs.mounts model API key path must differ from OSS credentials"
                )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsMountConfig:
        allowed = {
            "nas_root",
            "head_checkpoint_root",
            "head_catalog_root",
            "worker_data_root",
            "credentials_host_path",
            "credentials_container_path",
            "model_api_key_host_path",
            "model_api_key_container_path",
            "model_cache_root",
        }
        _reject_unknown(raw, allowed, field="ecs.mounts")
        checkpoint_root = _required_string(
            raw,
            "head_checkpoint_root",
            field="ecs.mounts.head_checkpoint_root",
        )
        default_catalog_root = str(PurePosixPath(checkpoint_root).parent / "catalogs")
        return cls(
            nas_root=None
            if raw.get("nas_root") is None
            else _required_string(raw, "nas_root", field="ecs.mounts.nas_root"),
            head_checkpoint_root=checkpoint_root,
            head_catalog_root=_optional_string(
                raw,
                "head_catalog_root",
                default=default_catalog_root,
                field="ecs.mounts.head_catalog_root",
            ),
            worker_data_root=_required_string(
                raw,
                "worker_data_root",
                field="ecs.mounts.worker_data_root",
            ),
            credentials_host_path=_optional_string(
                raw,
                "credentials_host_path",
                default="/etc/roboflywheel/credentials.toml",
                field="ecs.mounts.credentials_host_path",
            ),
            credentials_container_path=_optional_string(
                raw,
                "credentials_container_path",
                default="/run/secrets/roboflywheel/credentials.toml",
                field="ecs.mounts.credentials_container_path",
            ),
            model_api_key_host_path=(
                _required_string(
                    raw,
                    "model_api_key_host_path",
                    field="ecs.mounts.model_api_key_host_path",
                )
                if "model_api_key_host_path" in raw
                else None
            ),
            model_api_key_container_path=(
                _required_string(
                    raw,
                    "model_api_key_container_path",
                    field="ecs.mounts.model_api_key_container_path",
                )
                if "model_api_key_container_path" in raw
                else None
            ),
            model_cache_root=(
                _required_string(raw, "model_cache_root", field="ecs.mounts.model_cache_root")
                if "model_cache_root" in raw
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class EcsSharedPathConfig:
    """Cluster-shared paths qualified across Head and every Worker."""

    run_root: str
    diagnostics_root: str

    def __post_init__(self) -> None:
        paths = {
            "run_root": _absolute_path(self.run_root, field="ecs.shared_paths.run_root"),
            "diagnostics_root": _absolute_path(
                self.diagnostics_root,
                field="ecs.shared_paths.diagnostics_root",
            ),
        }
        if len(set(paths.values())) != len(paths):
            raise EcsDeploymentError("ecs.shared_paths entries must be distinct")
        if "/" in paths.values():
            raise EcsDeploymentError("ecs.shared_paths must not mount the filesystem root")
        for name, value in paths.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, object],
        *,
        nas_root: str | None,
        local_root: str | None = None,
    ) -> EcsSharedPathConfig:
        allowed = {"run_root", "diagnostics_root"}
        _reject_unknown(raw, allowed, field="ecs.shared_paths")
        base = nas_root if nas_root is not None else local_root
        if base is None:
            raise EcsDeploymentError("local ECS paths require an explicit local root")
        defaults = {
            "run_root": f"{base}/workspace",
            "diagnostics_root": f"{base}/diagnostics",
        }
        result = cls(
            run_root=_optional_string(
                raw,
                "run_root",
                default=defaults["run_root"],
                field="ecs.shared_paths.run_root",
            ),
            diagnostics_root=_optional_string(
                raw,
                "diagnostics_root",
                default=defaults["diagnostics_root"],
                field="ecs.shared_paths.diagnostics_root",
            ),
        )
        root = None if nas_root is None else PurePosixPath(nas_root)
        for name in allowed:
            if root is not None and not PurePosixPath(getattr(result, name)).is_relative_to(root):
                raise EcsDeploymentError(f"ecs.shared_paths.{name} must be below mounts.nas_root")
        return result

    @property
    def all_paths(self) -> tuple[str, ...]:
        return (self.run_root, self.diagnostics_root)


@dataclass(frozen=True, slots=True)
class EcsRayConfig:
    """Resources shared by the Head and one homogeneous Worker node type."""

    head_cpus: int = 4
    head_gpus: int = 0
    worker_cpus: int = 1
    worker_gpus: int = 0
    head_object_store_bytes: int = 2 * 1024**3
    worker_object_store_bytes: int = 2 * 1024**3
    head_shm_bytes: int = 3 * 1024**3
    worker_shm_bytes: int = 3 * 1024**3
    gcs_port: int = 6379
    dashboard_port: int = 8265
    min_worker_port: int = 10002
    max_worker_port: int = 19999
    head_resources: tuple[tuple[str, RayResourceValue], ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "head_cpus",
            "worker_cpus",
            "head_object_store_bytes",
            "worker_object_store_bytes",
            "head_shm_bytes",
            "worker_shm_bytes",
            "gcs_port",
            "dashboard_port",
            "min_worker_port",
            "max_worker_port",
        ):
            _positive_integer(getattr(self, field_name), field=f"ecs.ray.{field_name}")
        for field_name in ("head_gpus", "worker_gpus"):
            _non_negative_integer(getattr(self, field_name), field=f"ecs.ray.{field_name}")
        if self.head_shm_bytes <= self.head_object_store_bytes:
            raise EcsDeploymentError(
                "ecs.ray.head_shm_bytes must be greater than head_object_store_bytes"
            )
        if self.worker_shm_bytes <= self.worker_object_store_bytes:
            raise EcsDeploymentError(
                "ecs.ray.worker_shm_bytes must be greater than worker_object_store_bytes"
            )
        ports = (self.gcs_port, self.dashboard_port, self.min_worker_port, self.max_worker_port)
        if any(port > 65535 for port in ports):
            raise EcsDeploymentError("ecs.ray ports must be at most 65535")
        if len(set(ports)) != len(ports):
            raise EcsDeploymentError("ecs.ray fixed ports must be unique")
        if self.min_worker_port >= self.max_worker_port:
            raise EcsDeploymentError("ecs.ray.min_worker_port must be less than max_worker_port")
        fixed_ports = (self.gcs_port, self.dashboard_port)
        if any(self.min_worker_port <= port <= self.max_worker_port for port in fixed_ports):
            raise EcsDeploymentError(
                "ecs.ray worker port range must not contain the GCS or dashboard port"
            )
        object.__setattr__(
            self,
            "head_resources",
            _validate_resource_entries(self.head_resources, field="ecs.ray.head_resources"),
        )

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, object], *, schema_version: str = _SCHEMA_VERSION
    ) -> EcsRayConfig:
        integer_fields = {
            "head_cpus",
            "head_gpus",
            "worker_cpus",
            "worker_gpus",
            "head_object_store_bytes",
            "worker_object_store_bytes",
            "head_shm_bytes",
            "worker_shm_bytes",
            "gcs_port",
            "dashboard_port",
            "min_worker_port",
            "max_worker_port",
        }
        allowed = integer_fields | {"head_resources"}
        _reject_unknown(raw, allowed, field="ecs.ray")
        defaults = cls()
        values: dict[str, object] = {}
        for name in integer_fields:
            raw_value = raw.get(name, getattr(defaults, name))
            if not isinstance(raw_value, int) or isinstance(raw_value, bool):
                raise EcsDeploymentError(f"ecs.ray.{name} must be an integer")
            values[name] = raw_value
        values["head_resources"] = _resource_mapping_entries(
            raw.get("head_resources", {}), field="ecs.ray.head_resources"
        )
        if schema_version == _MIB_SCHEMA_VERSION:
            # Schema 2 authors write _mib fields; __post_init__ only knows the
            # internal bytes names, so report this comparison in author terms.
            for role in ("head", "worker"):
                shm = values[f"{role}_shm_bytes"]
                object_store = values[f"{role}_object_store_bytes"]
                if isinstance(shm, int) and isinstance(object_store, int) and shm <= object_store:
                    raise EcsDeploymentError(
                        f"ecs.ray.{role}_shm_mib must be greater than {role}_object_store_mib"
                    )
        return cls(**values)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class EcsDeploymentConfig:
    """Normalized generic static ECS deployment with an optional project profile."""

    schema_version: str
    cluster_name_prefix: str
    ssh: EcsSshConfig
    nodes: EcsNodeConfig
    image: EcsImageConfig
    software: EcsSoftwareConfig
    mounts: EcsMountConfig
    shared_paths: EcsSharedPathConfig
    ray: EcsRayConfig
    profile: str | None = None
    profile_policy: EcsDeploymentProfile | None = None

    def __post_init__(self) -> None:
        if self.schema_version not in {_SCHEMA_VERSION, _MIB_SCHEMA_VERSION}:
            raise EcsDeploymentError(
                f"unsupported ecs.schema_version {self.schema_version!r}; expected '1' or '2'"
            )
        if not isinstance(self.cluster_name_prefix, str) or not _CLUSTER_PREFIX.fullmatch(
            self.cluster_name_prefix
        ):
            raise EcsDeploymentError("ecs.cluster_name_prefix must match [a-z][a-z0-9-]{0,31}")
        for name, expected in (
            ("ssh", EcsSshConfig),
            ("nodes", EcsNodeConfig),
            ("image", EcsImageConfig),
            ("software", EcsSoftwareConfig),
            ("mounts", EcsMountConfig),
            ("shared_paths", EcsSharedPathConfig),
            ("ray", EcsRayConfig),
        ):
            if not isinstance(getattr(self, name), expected):
                raise EcsDeploymentError(f"ecs.{name} must be a {expected.__name__}")
        if self.profile is not None and (
            not isinstance(self.profile, str) or not self.profile.strip()
        ):
            raise EcsDeploymentError("ecs.profile must be a non-empty string when provided")
        from recipe.deployment.ecs.mounts import build_bind_mounts

        build_bind_mounts(self, "head")
        build_bind_mounts(self, "worker")
        if self.profile_policy is not None:
            if self.profile_policy.name != self.profile:
                raise EcsDeploymentError("ecs.profile does not match supplied policy")
            self.profile_policy.validate(self)
        elif self.profile is not None:
            raise EcsDeploymentError(f"unsupported ecs.profile {self.profile!r}")

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, object], *, profile_policy: EcsDeploymentProfile | None = None
    ) -> EcsDeploymentConfig:
        name = raw.get("profile")
        if name is None:
            profile_policy = None
        elif profile_policy is None or name != profile_policy.name:
            raise EcsDeploymentError(f"unsupported ecs.profile {name!r}")
        else:
            raw = profile_policy.complete(raw)
        if raw.get("schema_version") == _MIB_SCHEMA_VERSION:
            raw = _decode_ray_mib(raw)
        _reject_embedded_secrets(raw, field="ecs")
        _reject_unknown(
            raw,
            {
                "schema_version",
                "profile",
                "cluster_name_prefix",
                "ssh",
                "nodes",
                "image",
                "software",
                "mounts",
                "shared_paths",
                "ray",
            },
            field="ecs",
        )
        profile = raw.get("profile")
        if profile is not None and (not isinstance(profile, str) or not profile.strip()):
            raise EcsDeploymentError("ecs.profile must be a non-empty string when provided")
        schema_version = _required_string(raw, "schema_version", field="ecs.schema_version")
        mounts = EcsMountConfig.from_dict(_mapping(raw.get("mounts"), field="ecs.mounts"))
        return cls(
            schema_version=schema_version,
            cluster_name_prefix=_required_string(
                raw,
                "cluster_name_prefix",
                field="ecs.cluster_name_prefix",
            ),
            ssh=EcsSshConfig.from_dict(_mapping(raw.get("ssh"), field="ecs.ssh")),
            nodes=EcsNodeConfig.from_dict(_mapping(raw.get("nodes"), field="ecs.nodes")),
            image=EcsImageConfig.from_dict(_mapping(raw.get("image"), field="ecs.image")),
            software=EcsSoftwareConfig.from_dict(
                _mapping(raw.get("software"), field="ecs.software")
            ),
            mounts=mounts,
            shared_paths=EcsSharedPathConfig.from_dict(
                _mapping(raw.get("shared_paths", {}), field="ecs.shared_paths"),
                nas_root=mounts.nas_root,
                local_root=str(PurePosixPath(mounts.head_checkpoint_root).parent),
            ),
            ray=EcsRayConfig.from_dict(
                _mapping(raw.get("ray", {}), field="ecs.ray"), schema_version=schema_version
            ),
            profile_policy=profile_policy,
            profile=profile.strip() if isinstance(profile, str) else None,
        )


def _decode_ray_mib(raw: Mapping[str, object]) -> dict[str, object]:
    document: dict[str, object] = deepcopy(dict(raw))
    ray = document.get("ray")
    if not isinstance(ray, dict):
        return document
    for public_name, internal_name in _MIB_RAY_FIELDS.items():
        if internal_name in ray:
            raise EcsDeploymentError(
                f"ecs.ray.{internal_name} was removed in ECS schema 2; use ecs.ray.{public_name}"
            )
        if public_name not in ray:
            continue
        value = ray.pop(public_name)
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise EcsDeploymentError(f"ecs.ray.{public_name} must be a finite MiB number")
        try:
            byte_value = Decimal(str(value)) * 1024 * 1024
        except InvalidOperation as error:
            raise EcsDeploymentError(f"ecs.ray.{public_name} must be finite") from error
        if not byte_value.is_finite() or byte_value != byte_value.to_integral_value():
            raise EcsDeploymentError(f"ecs.ray.{public_name} must convert exactly to bytes")
        ray[internal_name] = int(byte_value)
    return document


def load_ecs_deployment_config(
    path: str | Path, *, profile_policy: EcsDeploymentProfile | None = None
) -> EcsDeploymentConfig:
    """Load only the ``ecs`` section from a deployment YAML document."""

    config_path = Path(path)
    try:
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise EcsDeploymentError(
            f"cannot load ECS deployment from {config_path}: {error}"
        ) from error
    root = _mapping(document, field="deployment")
    ecs_raw = root.get("ecs", root)
    return EcsDeploymentConfig.from_dict(
        _mapping(ecs_raw, field="ecs"), profile_policy=profile_policy
    )


def _mapping(value: object, *, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise EcsDeploymentError(f"{field} must be a mapping with string keys")
    return value


def _reject_unknown(value: Mapping[str, object], allowed: set[str], *, field: str) -> None:
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise EcsDeploymentError(f"{field} contains unknown fields: {', '.join(unknown)}")


def _reject_embedded_secrets(value: object, *, field: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            if not isinstance(raw_key, str):
                raise EcsDeploymentError(f"{field} must contain only string keys")
            normalized = raw_key.lower().replace("-", "_")
            if normalized in _FORBIDDEN_SECRET_KEYS:
                raise EcsDeploymentError(
                    f"credential material {field}.{raw_key} must not be embedded in ECS deployment"
                )
            _reject_embedded_secrets(child, field=f"{field}.{raw_key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            _reject_embedded_secrets(child, field=f"{field}[{index}]")


def _required_string(value: Mapping[str, object], key: str, *, field: str) -> str:
    raw = value.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise EcsDeploymentError(f"{field} must be a non-empty string")
    return raw.strip()


def _optional_string(
    value: Mapping[str, object],
    key: str,
    *,
    default: str,
    field: str,
) -> str:
    raw = value.get(key, default)
    if not isinstance(raw, str) or not raw.strip():
        raise EcsDeploymentError(f"{field} must be a non-empty string")
    return raw.strip()


def _string_sequence(value: object, *, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise EcsDeploymentError(f"{field} must be a list of non-empty strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise EcsDeploymentError(f"{field} must contain only non-empty strings")
        result.append(item.strip())
    return tuple(result)


def _resource_mapping_entries(
    value: object, *, field: str
) -> tuple[tuple[str, RayResourceValue], ...]:
    mapping = _mapping(value, field=field)
    return tuple((key, item) for key, item in mapping.items())  # type: ignore[misc]


def _validate_resource_entries(
    value: object, *, field: str
) -> tuple[tuple[str, RayResourceValue], ...]:
    if not isinstance(value, tuple):
        raise EcsDeploymentError(f"{field} must be a mapping of resource names to positive numbers")
    normalized: list[tuple[str, RayResourceValue]] = []
    seen: set[str] = set()
    for entry in value:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise EcsDeploymentError(
                f"{field} must be a mapping of resource names to positive numbers"
            )
        name, amount = entry
        if not isinstance(name, str) or not _RESOURCE_NAME.fullmatch(name):
            raise EcsDeploymentError(f"{field} contains an invalid resource name")
        if name in _RESERVED_RAY_RESOURCES or name.startswith("node:"):
            raise EcsDeploymentError(f"{field}.{name} is reserved by Ray")
        if name in seen:
            raise EcsDeploymentError(f"{field} contains duplicate resource {name!r}")
        if (
            not isinstance(amount, (int, float))
            or isinstance(amount, bool)
            or not math.isfinite(amount)
            or amount <= 0
        ):
            raise EcsDeploymentError(f"{field}.{name} must be a positive number")
        seen.add(name)
        normalized.append((name, amount))
    return tuple(sorted(normalized))


def _private_ipv4(value: str, *, field: str) -> str:
    if not isinstance(value, str):
        raise EcsDeploymentError(f"{field} must be an IPv4 address")
    try:
        address = ipaddress.ip_address(value.strip())
    except ValueError as error:
        raise EcsDeploymentError(f"{field} must be an IPv4 address") from error
    if not isinstance(address, ipaddress.IPv4Address) or not any(
        address in network for network in _RFC1918_NETWORKS
    ):
        raise EcsDeploymentError(f"{field} must be an RFC1918 private IPv4 address")
    return str(address)


def _paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _absolute_path(value: str, *, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise EcsDeploymentError(f"{field} must be a non-empty absolute POSIX path")
    if any(character.isspace() for character in value) or "," in value or "\x00" in value:
        raise EcsDeploymentError(f"{field} contains characters unsafe for a Docker bind mount")
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise EcsDeploymentError(f"{field} must be an absolute POSIX path without '..'")
    normalized = str(path)
    if normalized != value:
        raise EcsDeploymentError(f"{field} must be normalized as {normalized!r}")
    return normalized


def _positive_integer(value: object, *, field: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise EcsDeploymentError(f"{field} must be a positive integer")


def _non_negative_integer(value: object, *, field: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise EcsDeploymentError(f"{field} must be a non-negative integer")
