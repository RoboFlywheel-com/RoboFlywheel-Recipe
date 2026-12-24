"""Exact Ray member and runtime verification for static ECS deployments."""

from __future__ import annotations

import base64
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from recipe.deployment.ecs.shared_storage import EcsSharedPathVerification

from recipe.deployment.ecs.config import EcsDeploymentConfig
from recipe.deployment.ecs.errors import EcsClusterVerificationError
from recipe.deployment.ecs.lifecycle import EcsClusterVerificationContext

_EXPECTATION_SCHEMA_VERSION = "1"
_PROFILE_EXPECTATION_SCHEMA_VERSION = "2"
_SNAPSHOT_SCHEMA_VERSION = "1"
_BUILTIN_RESOURCE_NAMES = {"CPU", "GPU", "memory", "object_store_memory"}
_VERIFICATION_POLL_INTERVAL_SECONDS = 2.0


@dataclass(frozen=True, slots=True)
class EcsExpectedRayNode:
    """Deployment-derived resources and runtime identity for one Ray node."""

    role: str
    ip: str
    cpus: int
    gpus: int
    object_store_bytes: int
    shm_bytes: int
    custom_resources: tuple[tuple[str, int | float], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "ip": self.ip,
            "cpus": self.cpus,
            "gpus": self.gpus,
            "object_store_bytes": self.object_store_bytes,
            "shm_bytes": self.shm_bytes,
            "custom_resources": dict(self.custom_resources),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsExpectedRayNode:
        resources = _number_mapping(raw.get("custom_resources"), "custom_resources")
        return cls(
            role=_string(raw, "role"),
            ip=_string(raw, "ip"),
            cpus=_integer(raw, "cpus"),
            gpus=_integer(raw, "gpus"),
            object_store_bytes=_integer(raw, "object_store_bytes"),
            shm_bytes=_integer(raw, "shm_bytes"),
            custom_resources=tuple(sorted(resources.items())),
        )


@dataclass(frozen=True, slots=True)
class EcsClusterExpectation:
    """Secret-free expectation transported into the Head container."""

    nodes: tuple[EcsExpectedRayNode, ...]
    python_version: str
    ray_version: str
    recipe_version: str
    image_reference: str
    shared_paths: tuple[str, ...] = ()
    profile: str | None = None
    schema_version: str = _EXPECTATION_SCHEMA_VERSION
    worker_gpu_model: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "nodes": [node.to_dict() for node in self.nodes],
            "python_version": self.python_version,
            "ray_version": self.ray_version,
            "recipe_version": self.recipe_version,
            "image_reference": self.image_reference,
            "shared_paths": list(self.shared_paths),
            "profile": self.profile,
            **({"worker_gpu_model": self.worker_gpu_model} if self.profile is not None else {}),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsClusterExpectation:
        schema_version = _string(raw, "schema_version")
        if schema_version != _EXPECTATION_SCHEMA_VERSION and (
            schema_version != _PROFILE_EXPECTATION_SCHEMA_VERSION or raw.get("profile") is None
        ):
            raise ValueError(
                f"unsupported ECS cluster expectation schema_version {schema_version!r}"
            )
        nodes_raw = raw.get("nodes")
        if not isinstance(nodes_raw, list) or not nodes_raw:
            raise ValueError("ECS cluster expectation nodes must be a non-empty list")
        nodes: list[EcsExpectedRayNode] = []
        for item in nodes_raw:
            if not isinstance(item, Mapping):
                raise ValueError("ECS cluster expectation node must be an object")
            nodes.append(EcsExpectedRayNode.from_dict(item))
        shared_paths_raw = raw.get("shared_paths", [])
        if not isinstance(shared_paths_raw, list) or any(
            not isinstance(item, str) or not item for item in shared_paths_raw
        ):
            raise ValueError("ECS cluster expectation shared_paths must be a list of strings")
        model = raw.get("worker_gpu_model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("invalid worker_gpu_model")
        profile = raw.get("profile")
        if profile is not None and "worker_gpu_model" not in raw:
            raise ValueError("missing worker_gpu_model for profile")
        if profile is not None and not isinstance(profile, str):
            raise ValueError("ECS cluster expectation profile must be a string or null")
        return cls(
            nodes=tuple(nodes),
            python_version=_string(raw, "python_version"),
            ray_version=_string(raw, "ray_version"),
            recipe_version=_string(raw, "recipe_version"),
            image_reference=_string(raw, "image_reference"),
            shared_paths=tuple(cast(list[str], shared_paths_raw)),
            profile=profile,
            worker_gpu_model=model,
            schema_version=schema_version,
        )


@dataclass(frozen=True, slots=True)
class EcsRayRuntimeProbe:
    """Runtime facts collected by a task pinned to one exact Ray node."""

    node_id: str
    ip: str
    python_version: str
    ray_version: str
    recipe_version: str
    image_reference: str
    shm_total_bytes: int
    gpu_models: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "ip": self.ip,
            "python_version": self.python_version,
            "ray_version": self.ray_version,
            "recipe_version": self.recipe_version,
            "image_reference": self.image_reference,
            "shm_total_bytes": self.shm_total_bytes,
            "gpu_models": list(self.gpu_models),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsRayRuntimeProbe:
        models_raw = raw.get("gpu_models")
        if not isinstance(models_raw, list) or any(
            not isinstance(item, str) for item in models_raw
        ):
            raise ValueError("ECS runtime probe gpu_models must be a list of strings")
        return cls(
            node_id=_string(raw, "node_id"),
            ip=_string(raw, "ip"),
            python_version=_string(raw, "python_version"),
            ray_version=_string(raw, "ray_version"),
            recipe_version=_string(raw, "recipe_version"),
            image_reference=_string(raw, "image_reference"),
            shm_total_bytes=_integer(raw, "shm_total_bytes"),
            gpu_models=tuple(cast(list[str], models_raw)),
        )


@dataclass(frozen=True, slots=True)
class EcsRayNodeSnapshot:
    """Ray state and node-local probe for one alive member."""

    node_id: str
    ip: str
    resources: tuple[tuple[str, float], ...]
    runtime: EcsRayRuntimeProbe

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "ip": self.ip,
            "resources": dict(self.resources),
            "runtime": self.runtime.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsRayNodeSnapshot:
        runtime_raw = raw.get("runtime")
        if not isinstance(runtime_raw, Mapping):
            raise ValueError("ECS Ray node runtime must be an object")
        return cls(
            node_id=_string(raw, "node_id"),
            ip=_string(raw, "ip"),
            resources=tuple(sorted(_float_mapping(raw.get("resources"), "resources").items())),
            runtime=EcsRayRuntimeProbe.from_dict(runtime_raw),
        )


@dataclass(frozen=True, slots=True)
class EcsClusterSnapshot:
    """Stable JSON snapshot used for exact deployment verification."""

    nodes: tuple[EcsRayNodeSnapshot, ...]
    schema_version: str = _SNAPSHOT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "nodes": [node.to_dict() for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> EcsClusterSnapshot:
        schema_version = _string(raw, "schema_version")
        if schema_version != _SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"unsupported ECS cluster snapshot schema_version {schema_version!r}")
        nodes_raw = raw.get("nodes")
        if not isinstance(nodes_raw, list):
            raise ValueError("ECS cluster snapshot nodes must be a list")
        nodes: list[EcsRayNodeSnapshot] = []
        for item in nodes_raw:
            if not isinstance(item, Mapping):
                raise ValueError("ECS cluster snapshot node must be an object")
            nodes.append(EcsRayNodeSnapshot.from_dict(item))
        return cls(nodes=tuple(nodes), schema_version=schema_version)


@dataclass(frozen=True, slots=True)
class EcsClusterVerificationReport:
    """Successful exact comparison, suitable for JSON evidence."""

    expected_node_count: int
    observed_node_count: int
    node_ips: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": True,
            "expected_node_count": self.expected_node_count,
            "observed_node_count": self.observed_node_count,
            "node_ips": list(self.node_ips),
        }


def build_ecs_cluster_expectation(config: EcsDeploymentConfig) -> EcsClusterExpectation:
    """Derive exact, secret-free Ray expectations from deployment configuration."""

    head = EcsExpectedRayNode(
        role="head",
        ip=config.nodes.head_ip,
        cpus=config.ray.head_cpus,
        gpus=config.ray.head_gpus,
        object_store_bytes=config.ray.head_object_store_bytes,
        shm_bytes=config.ray.head_shm_bytes,
        custom_resources=config.ray.head_resources,
    )
    workers = tuple(
        EcsExpectedRayNode(
            role="worker",
            ip=ip,
            cpus=config.ray.worker_cpus,
            gpus=config.ray.worker_gpus,
            object_store_bytes=config.ray.worker_object_store_bytes,
            shm_bytes=config.ray.worker_shm_bytes,
        )
        for ip in config.nodes.worker_ips
    )
    return EcsClusterExpectation(
        nodes=(head, *workers),
        python_version=config.software.python_version,
        ray_version=config.software.ray_version,
        recipe_version=config.software.recipe_version,
        image_reference=config.image.reference,
        shared_paths=config.shared_paths.all_paths if config.mounts.nas_root is not None else (),
        profile=config.profile,
        schema_version=(
            config.profile_policy.expectation_schema_version
            if config.profile_policy
            else _EXPECTATION_SCHEMA_VERSION
        ),
        worker_gpu_model=config.profile_policy.worker_gpu_model if config.profile_policy else None,
    )


def encode_ecs_cluster_expectation(expectation: EcsClusterExpectation) -> str:
    payload = json.dumps(expectation.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(payload).decode("ascii")


def decode_ecs_cluster_expectation(value: str) -> EcsClusterExpectation:
    if not isinstance(value, str) or not value:
        raise ValueError("encoded ECS cluster expectation must be a non-empty string")
    try:
        decoded = base64.b64decode(value, altchars=b"-_", validate=True)
        raw = json.loads(decoded)
    except (ValueError, json.JSONDecodeError) as error:
        raise ValueError("encoded ECS cluster expectation is invalid") from error
    if not isinstance(raw, Mapping):
        raise ValueError("encoded ECS cluster expectation must contain an object")
    return EcsClusterExpectation.from_dict(raw)


def run_ecs_cluster_verifier(
    context: EcsClusterVerificationContext,
) -> subprocess.CompletedProcess[str]:
    """Wait for static workers, then return the cluster verification result."""

    expectation = build_ecs_cluster_expectation(context.deployment)
    command = (
        "recipe-verify",
        "ecs-cluster",
        "--expectation-base64",
        encode_ecs_cluster_expectation(expectation),
    )
    deadline = time.monotonic() + context.timeout_seconds
    completed = context.run_in_head(command)
    while completed.returncode != 0 and _reports_missing_alive_nodes(completed):
        remaining = deadline - time.monotonic()
        if remaining <= _VERIFICATION_POLL_INTERVAL_SECONDS:
            return completed
        time.sleep(_VERIFICATION_POLL_INTERVAL_SECONDS)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return completed
        completed = replace(context, timeout_seconds=remaining).run_in_head(command)
    return completed


def _reports_missing_alive_nodes(completed: subprocess.CompletedProcess[str]) -> bool:
    output = "\n".join(
        item for item in (completed.stdout, completed.stderr) if isinstance(item, str)
    )
    return "missing alive Ray node IPs:" in output


def verify_ecs_cluster_snapshot(
    expectation: EcsClusterExpectation,
    snapshot: EcsClusterSnapshot,
) -> EcsClusterVerificationReport:
    """Compare exact members, configured resources, and runtime identity."""

    failures: list[str] = []
    expected_by_ip = {node.ip: node for node in expectation.nodes}
    observed_by_ip: dict[str, EcsRayNodeSnapshot] = {}
    for node in snapshot.nodes:
        if node.ip in observed_by_ip:
            failures.append(f"duplicate alive Ray node IP {node.ip}")
        observed_by_ip[node.ip] = node

    expected_ips = set(expected_by_ip)
    observed_ips = set(observed_by_ip)
    missing = sorted(expected_ips - observed_ips)
    unexpected = sorted(observed_ips - expected_ips)
    if missing:
        failures.append(f"missing alive Ray node IPs: {', '.join(missing)}")
    if unexpected:
        failures.append(f"unexpected alive Ray node IPs: {', '.join(unexpected)}")

    seen_node_ids: set[str] = set()
    for ip in sorted(expected_ips & observed_ips):
        expected = expected_by_ip[ip]
        observed = observed_by_ip[ip]
        if observed.node_id in seen_node_ids:
            failures.append(f"duplicate alive Ray node ID {observed.node_id}")
        seen_node_ids.add(observed.node_id)
        if observed.runtime.node_id != observed.node_id:
            failures.append(f"{ip}: Ray state node ID differs from pinned runtime probe")
        if observed.runtime.ip != ip:
            failures.append(f"{ip}: pinned runtime probe reported IP {observed.runtime.ip}")
        resources = dict(observed.resources)
        _compare_resource(failures, ip, resources, "CPU", expected.cpus)
        _compare_resource(failures, ip, resources, "GPU", expected.gpus)
        _compare_resource(
            failures,
            ip,
            resources,
            "object_store_memory",
            expected.object_store_bytes,
        )
        for name, amount in expected.custom_resources:
            _compare_resource(failures, ip, resources, name, amount)
        if expected.role == "worker" and not _same_number(resources.get("checkpoint_head", 0), 0):
            failures.append(f"{ip}: checkpoint_head resource must exist only on Head")
        runtime = observed.runtime
        if runtime.python_version != expectation.python_version:
            failures.append(
                f"{ip}: Python {runtime.python_version!r} != {expectation.python_version!r}"
            )
        if runtime.ray_version != expectation.ray_version:
            failures.append(f"{ip}: Ray {runtime.ray_version!r} != {expectation.ray_version!r}")
        if runtime.recipe_version != expectation.recipe_version:
            failures.append(
                f"{ip}: roboflywheel-recipe {runtime.recipe_version!r} "
                f"!= {expectation.recipe_version!r}"
            )
        if runtime.image_reference != expectation.image_reference:
            failures.append(
                f"{ip}: image reference {runtime.image_reference!r} "
                f"!= immutable deployment image {expectation.image_reference!r}"
            )
        if runtime.shm_total_bytes < expected.shm_bytes:
            failures.append(
                f"{ip}: /dev/shm has {runtime.shm_total_bytes} bytes, "
                f"requires at least {expected.shm_bytes}"
            )
        if expected.gpus > 0 and len(runtime.gpu_models) < expected.gpus:
            failures.append(
                f"{ip}: container exposes {len(runtime.gpu_models)} GPU model(s), "
                f"requires at least {expected.gpus}"
            )
        model = expectation.worker_gpu_model
        if model is not None and expected.role == "worker":
            pattern = rf"(?:^|\s){re.escape(model)}(?:\s|$)"
            if len(runtime.gpu_models) != expected.gpus or any(
                not re.search(pattern, name) for name in runtime.gpu_models
            ):
                failures.append(f"{ip}: requires exactly {expected.gpus} GPU(s) matching {model}")

    if failures:
        raise EcsClusterVerificationError(tuple(failures))
    return EcsClusterVerificationReport(
        expected_node_count=len(expectation.nodes),
        observed_node_count=len(snapshot.nodes),
        node_ips=tuple(sorted(observed_ips)),
    )


def collect_ecs_cluster_snapshot() -> EcsClusterSnapshot:
    """Collect Ray state plus one task pinned to each alive node."""

    try:
        import ray
    except ImportError as error:  # pragma: no cover - optional dependency boundary
        raise EcsClusterVerificationError(("Ray is not installed in the cluster image",)) from error

    started_here = not ray.is_initialized()
    if started_here:
        ray.init(address="auto")
    try:
        nodes_fn = cast(Callable[[], list[dict[str, Any]]], ray.nodes)
        alive = [node for node in nodes_fn() if node.get("Alive") is True]
        snapshots: list[EcsRayNodeSnapshot] = []
        remote_probe = ray.remote(num_cpus=0)(_collect_runtime_probe)
        for node in sorted(alive, key=lambda item: str(item.get("NodeManagerAddress", ""))):
            ip = str(node.get("NodeManagerAddress", ""))
            node_id = str(node.get("NodeID", ""))
            if not ip or not node_id:
                raise EcsClusterVerificationError(("alive Ray node lacks IP or node ID",))
            resources_raw = node.get("Resources", {})
            if not isinstance(resources_raw, Mapping):
                raise EcsClusterVerificationError((f"{ip}: Ray Resources is not a mapping",))
            resources = {
                str(name): float(amount)
                for name, amount in resources_raw.items()
                if isinstance(name, str) and isinstance(amount, (int, float))
            }
            pinned = remote_probe.options(resources={f"node:{ip}": 0.001}).remote()
            runtime_raw = ray.get(pinned)
            if not isinstance(runtime_raw, Mapping):
                raise EcsClusterVerificationError((f"{ip}: runtime probe returned invalid data",))
            snapshots.append(
                EcsRayNodeSnapshot(
                    node_id=node_id,
                    ip=ip,
                    resources=tuple(sorted(resources.items())),
                    runtime=EcsRayRuntimeProbe.from_dict(runtime_raw),
                )
            )
        return EcsClusterSnapshot(nodes=tuple(snapshots))
    finally:
        if started_here:
            ray.shutdown()


def verify_live_ecs_cluster(
    expectation: EcsClusterExpectation,
) -> tuple[
    EcsClusterVerificationReport,
    EcsClusterSnapshot,
    tuple[EcsSharedPathVerification, ...],
]:
    snapshot = collect_ecs_cluster_snapshot()
    report = verify_ecs_cluster_snapshot(expectation, snapshot)
    from recipe.deployment.ecs.shared_storage import qualify_ecs_shared_paths

    shared_paths = qualify_ecs_shared_paths(expectation, snapshot)
    return report, snapshot, shared_paths


def _collect_runtime_probe() -> dict[str, object]:
    import ray

    try:
        recipe_version = importlib.metadata.version("roboflywheel-recipe")
    except importlib.metadata.PackageNotFoundError:
        from recipe import __version__

        recipe_version = __version__
    usage = shutil.disk_usage("/dev/shm")
    context = ray.get_runtime_context()
    node_id = str(context.get_node_id())
    try:
        from ray.util import get_node_ip_address

        get_node_ip = cast(Callable[[], str], get_node_ip_address)
        ip = str(get_node_ip())
    except (ImportError, AttributeError):  # pragma: no cover - Ray compatibility fallback
        ip = str(context.get_node_id())
    return {
        "node_id": node_id,
        "ip": ip,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "ray_version": str(ray.__version__),
        "recipe_version": recipe_version,
        "image_reference": os.environ.get("ROBOFLYWHEEL_IMAGE_REFERENCE", ""),
        "shm_total_bytes": usage.total,
        "gpu_models": list(_gpu_models()),
    }


def _gpu_models() -> tuple[str, ...]:
    try:
        completed = subprocess.run(
            ("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ()
    if completed.returncode != 0:
        return ()
    return tuple(line.strip() for line in completed.stdout.splitlines() if line.strip())


def _compare_resource(
    failures: list[str],
    ip: str,
    resources: Mapping[str, float],
    name: str,
    expected: int | float,
) -> None:
    actual = resources.get(name, 0.0)
    if not _same_number(actual, expected):
        failures.append(f"{ip}: Ray resource {name}={actual:g}, expected {expected:g}")


def _same_number(left: int | float, right: int | float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-6)


def _string(raw: Mapping[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _integer(raw: Mapping[str, object], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _number_mapping(value: object, field: str) -> dict[str, int | float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    result: dict[str, int | float] = {}
    for key, amount in value.items():
        if (
            not isinstance(key, str)
            or not isinstance(amount, (int, float))
            or isinstance(amount, bool)
        ):
            raise ValueError(f"{field} must map strings to numbers")
        result[key] = amount
    return result


def _float_mapping(value: object, field: str) -> dict[str, float]:
    return {key: float(amount) for key, amount in _number_mapping(value, field).items()}
