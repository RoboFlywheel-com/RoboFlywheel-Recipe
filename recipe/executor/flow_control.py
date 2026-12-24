"""Deployment-owned Ray Data physical flow policy resolution."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import cast

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.stage import StageResources

_AUTO = "auto"


class ActorPoolMode(str, Enum):
    BOUNDED_AUTO = "bounded_auto"
    FIXED = "fixed"


class RayDiagnosticsMode(str, Enum):
    PUBLIC = "public"
    SCHEDULER_BEST_EFFORT = "scheduler_best_effort"
    SCHEDULER_REQUIRED = "scheduler_required"


@dataclass(frozen=True, slots=True)
class ActorPoolProfile:
    """Deployment baseline for one Ray Data ActorPool."""

    mode: ActorPoolMode = ActorPoolMode.BOUNDED_AUTO
    min_workers: int = 1
    initial_workers: int = 1
    max_workers: int | None = None

    def __post_init__(self) -> None:
        _positive_int(self.min_workers, "actor_pool.min_workers")
        _positive_int(self.initial_workers, "actor_pool.initial_workers")
        if self.max_workers is not None:
            _positive_int(self.max_workers, "actor_pool.max_workers")
        if self.mode is ActorPoolMode.FIXED:
            if self.max_workers is None:
                raise ConfigurationError("fixed actor_pool requires an integer max_workers")
            if self.min_workers != self.max_workers or self.initial_workers != self.max_workers:
                raise ConfigurationError(
                    "fixed actor_pool requires min_workers == initial_workers == max_workers"
                )
        elif self.max_workers is not None and not (
            self.min_workers <= self.initial_workers <= self.max_workers
        ):
            raise ConfigurationError(
                "actor_pool requires min_workers <= initial_workers <= max_workers"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "min_workers": self.min_workers,
            "initial_workers": self.initial_workers,
            "max_workers": "auto" if self.max_workers is None else self.max_workers,
        }

    @classmethod
    def fixed(cls, size: int) -> ActorPoolProfile:
        _positive_int(size, "actor_pool.size")
        return cls(
            mode=ActorPoolMode.FIXED,
            min_workers=size,
            initial_workers=size,
            max_workers=size,
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object], *, prefix: str) -> ActorPoolProfile:
        _reject_unknown(
            raw,
            {"mode", "min_workers", "initial_workers", "max_workers"},
            prefix,
        )
        try:
            mode = ActorPoolMode(raw.get("mode", ActorPoolMode.BOUNDED_AUTO.value))
        except ValueError as error:
            raise ConfigurationError(f"{prefix}.mode must be bounded_auto or fixed") from error
        max_workers = _auto_or_positive_int(raw.get("max_workers", _AUTO), f"{prefix}.max_workers")
        if mode is ActorPoolMode.FIXED:
            if max_workers is None:
                raise ConfigurationError(f"{prefix}.max_workers must be an integer in fixed mode")
            min_workers = _optional_positive_int(raw, "min_workers", max_workers, prefix)
            initial_workers = _optional_positive_int(raw, "initial_workers", max_workers, prefix)
        else:
            min_workers = _optional_positive_int(raw, "min_workers", 1, prefix)
            initial_workers = _optional_positive_int(raw, "initial_workers", 1, prefix)
        return cls(mode, min_workers, initial_workers, max_workers)


@dataclass(frozen=True, slots=True)
class StageFlowOverride:
    task_pool_max_workers: int | None = None
    actor_pool: ActorPoolProfile | None = None
    task_max_calls: int | None = None
    cpus: float | None = None
    gpus: float | None = None
    gpu_memory_gb: float | None = None
    task_batch_size: int | None = None

    def __post_init__(self) -> None:
        if self.task_batch_size is not None:
            _positive_int(self.task_batch_size, "stage_overrides.task_batch_size")
        if self.cpus is not None:
            value = self.cpus
            try:
                finite = isinstance(value, (int, float)) and math.isfinite(value)
            except OverflowError:
                finite = False
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not finite
                or value <= 0
            ):
                raise ConfigurationError("stage_overrides.cpus must be a positive finite number")
            object.__setattr__(self, "cpus", float(value))
        if self.gpus is not None:
            value = self.gpus
            try:
                finite = isinstance(value, (int, float)) and math.isfinite(value)
            except OverflowError:
                finite = False
            if isinstance(value, bool) or not finite or value < 0:
                raise ConfigurationError(
                    "stage_overrides.gpus must be a non-negative finite number"
                )
            object.__setattr__(self, "gpus", float(value))
        if self.gpu_memory_gb is not None:
            value = self.gpu_memory_gb
            try:
                finite = isinstance(value, (int, float)) and math.isfinite(value)
            except OverflowError:
                finite = False
            if isinstance(value, bool) or not finite or value <= 0:
                raise ConfigurationError(
                    "stage_overrides.gpu_memory_gb must be a positive finite number"
                )
            object.__setattr__(self, "gpu_memory_gb", float(value))
        if self.gpus is not None and self.gpu_memory_gb is not None:
            raise ConfigurationError(
                "stage_overrides.gpus and gpu_memory_gb are mutually exclusive"
            )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self.task_pool_max_workers is not None:
            result["task_pool_max_workers"] = self.task_pool_max_workers
        if self.actor_pool is not None:
            result["actor_pool_max_workers"] = (
                "auto" if self.actor_pool.max_workers is None else self.actor_pool.max_workers
            )
        if self.task_max_calls is not None:
            result["task_max_calls"] = self.task_max_calls
        if self.task_batch_size is not None:
            result["task_batch_size"] = self.task_batch_size
        if self.cpus is not None:
            result["cpus"] = self.cpus
        if self.gpus is not None:
            result["gpus"] = self.gpus
        if self.gpu_memory_gb is not None:
            result["gpu_memory_gb"] = self.gpu_memory_gb
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object], *, prefix: str) -> StageFlowOverride:
        _reject_unknown(
            raw,
            {
                "task_pool_max_workers",
                "actor_pool_max_workers",
                "task_max_calls",
                "task_batch_size",
                "cpus",
                "gpus",
                "gpu_memory_gb",
            },
            prefix,
        )
        actor = raw.get("actor_pool_max_workers")
        return cls(
            task_pool_max_workers=_nullable_auto_or_positive_int(
                raw.get("task_pool_max_workers"), prefix + ".task_pool_max_workers"
            ),
            actor_pool=None
            if actor is None
            else ActorPoolProfile(
                max_workers=_nullable_auto_or_positive_int(
                    actor, prefix + ".actor_pool_max_workers"
                )
            ),
            task_max_calls=_nullable_positive_int(
                raw.get("task_max_calls"), prefix + ".task_max_calls"
            ),
            task_batch_size=_nullable_positive_int(
                raw.get("task_batch_size"), prefix + ".task_batch_size"
            ),
            cpus=cast(float | None, raw.get("cpus")),
            gpus=cast(float | None, raw.get("gpus")),
            gpu_memory_gb=cast(float | None, raw.get("gpu_memory_gb")),
        )


@dataclass(frozen=True, slots=True)
class RayDataExecutionProfile:
    """Immutable deployment policy; no Ray-specific fields enter Recipe YAML."""

    task_pool_max_workers: int | None = None
    actor_pool: ActorPoolProfile = field(default_factory=ActorPoolProfile)
    normal_max_tasks_in_flight_per_actor: int = 1
    recovering_max_tasks_in_flight_per_actor: int = 1
    backpressure_mode: str = "ray_managed"
    diagnostics_mode: RayDiagnosticsMode = RayDiagnosticsMode.PUBLIC
    stage_overrides: Mapping[str, StageFlowOverride] = field(default_factory=dict)
    validated_module_addresses: frozenset[str] = field(default_factory=frozenset, repr=False)
    stage_address_bindings: Mapping[str, str] = field(default_factory=dict, repr=False)
    stage_selector_bindings: Mapping[str, str] = field(default_factory=dict, repr=False)
    cooperative_tail: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.cooperative_tail, bool):
            raise ConfigurationError("execution.cooperative_tail must be a boolean")
        if self.task_pool_max_workers is not None:
            _positive_int(self.task_pool_max_workers, "execution.ray_data.task_pool.max_workers")
        _positive_int(
            self.normal_max_tasks_in_flight_per_actor,
            "execution.ray_data.max_tasks_in_flight_per_actor.normal",
        )
        _positive_int(
            self.recovering_max_tasks_in_flight_per_actor,
            "execution.ray_data.max_tasks_in_flight_per_actor.recovering",
        )
        if self.backpressure_mode != "ray_managed":
            raise ConfigurationError("execution.ray_data.backpressure.mode must be ray_managed")
        normalized: dict[str, StageFlowOverride] = {}
        for name, override in self.stage_overrides.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError(
                    "execution.ray_data.stage_overrides keys must be non-empty"
                )
            if not isinstance(override, StageFlowOverride):
                raise TypeError("stage_overrides values must be StageFlowOverride instances")
            normalized[name] = override
        object.__setattr__(self, "stage_overrides", MappingProxyType(normalized))
        for field_name in ("stage_address_bindings", "stage_selector_bindings"):
            bindings = dict(getattr(self, field_name))
            if any(
                not isinstance(k, str) or not k or not isinstance(v, str) or not v
                for k, v in bindings.items()
            ):
                raise ConfigurationError(f"{field_name} must map non-empty strings")
            object.__setattr__(self, field_name, MappingProxyType(bindings))

    def configuration_stage_name(self, stage: object) -> str:
        name = str(getattr(stage, "name", ""))
        return self.stage_address_bindings.get(name, name)

    def effective_resources(self, stage: object) -> StageResources:
        resources = getattr(stage, "resources", None)
        if not isinstance(resources, StageResources):
            raise TypeError("execution Stage must declare StageResources")
        override = self.stage_overrides.get(self.configuration_stage_name(stage))
        if override is None:
            return resources
        gpus, gpu_memory_gb = resources.gpus, resources.gpu_memory_gb
        if override.gpus is not None:
            gpus, gpu_memory_gb = override.gpus, None
        elif override.gpu_memory_gb is not None:
            gpus, gpu_memory_gb = 0.0, override.gpu_memory_gb
        return replace(
            resources,
            cpus=resources.cpus if override.cpus is None else override.cpus,
            gpus=gpus,
            gpu_memory_gb=gpu_memory_gb,
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RayDataExecutionProfile:
        _reject_unknown(raw, {"stage_overrides", "cooperative_tail"}, "execution")
        overrides = _mapping(raw.get("stage_overrides", {}), "execution.stage_overrides")
        parsed = {}
        for name, value in overrides.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError("Stage selectors must be non-empty strings")
            parsed[name] = StageFlowOverride.from_dict(_mapping(value, name), prefix=name)
        cooperative_tail = raw.get("cooperative_tail", True)
        if not isinstance(cooperative_tail, bool):
            raise ConfigurationError("execution.cooperative_tail must be a boolean")
        return cls(stage_overrides=parsed, cooperative_tail=cooperative_tail)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"stage_overrides": self._authored_overrides()}
        if not self.cooperative_tail:
            result["cooperative_tail"] = False
        return result

    def _authored_overrides(self) -> dict[str, object]:
        selectors = {
            address: selector for selector, address in self.stage_selector_bindings.items()
        }
        return {
            selectors.get(name, name): override.to_dict()
            for name, override in sorted(self.stage_overrides.items())
        }

    def validate_stage_overrides(self, stages: Sequence[object]) -> None:
        by_name = {self.configuration_stage_name(stage): stage for stage in stages}
        # Multi-phase runs execute dataset-level and Episode-level Stages in
        # separate execute() calls; an override anchored outside this call is
        # validated by the call that owns its Stage. Validate (including
        # unknown-key rejection) only once at least one override anchors here.
        if not set(self.stage_overrides) & set(by_name):
            return
        # Full Recipe addresses are validated against the complete Stage inventory
        # before execution. One Ray call may own only a subset of those Stages.
        unknown = sorted(
            name
            for name in set(self.stage_overrides) - set(by_name)
            if name not in self.validated_module_addresses
        )
        if unknown:
            raise ConfigurationError(
                "execution.ray_data.stage_overrides references unknown Stages: "
                + ", ".join(unknown)
            )
        for name, override in self.stage_overrides.items():
            if name not in by_name:
                continue
            actor_stage = _requires_actor_lifetime(
                by_name[name], self.effective_resources(by_name[name])
            )
            if actor_stage and override.task_pool_max_workers is not None:
                raise ConfigurationError(f"actor Stage {name!r} cannot set task_pool_max_workers")
            if actor_stage and override.task_max_calls is not None:
                raise ConfigurationError(f"actor Stage {name!r} cannot set task_max_calls")
            if actor_stage and override.task_batch_size is not None:
                raise ConfigurationError(f"actor Stage {name!r} cannot set task_batch_size")
            if not actor_stage and override.actor_pool is not None:
                raise ConfigurationError(f"task Stage {name!r} cannot set actor_pool")


@dataclass(frozen=True, slots=True)
class EffectiveStageFlow:
    stage_name: str
    actor_stage: bool
    parallelism_cap: int
    baseline_parallelism_cap: int
    batch_size: int
    flow_generation: int
    recovering: bool
    actor_mode: ActorPoolMode | None = None
    actor_min_workers: int | None = None
    actor_initial_workers: int | None = None
    actor_max_workers: int | None = None
    max_tasks_in_flight_per_actor: int | None = None
    task_max_calls: int | None = None
    resource_cap: int = 1
    execution_condition_digest: str = ""
    ray_version: str = "unknown"
    resource_requests: tuple[tuple[str, float], ...] = ()
    op_resource_reservation_ratio: float | None = None
    downstream_capacity_backpressure_ratio: float | None = None
    object_store_budget_gate: bool | None = None
    object_store_capacity_bytes: int | None = None
    spill_directory: str | None = None
    execution_stage_names: tuple[str, ...] = ()


def load_ray_data_execution_profile(path: str | Path) -> RayDataExecutionProfile:
    """Load the current author Deployment and select its compiled execution policy."""
    from recipe.deployment.configuration import load_deployment_profile

    return load_deployment_profile(path).ray_data


def resolve_effective_stage_flow(
    stage: object,
    *,
    profile: RayDataExecutionProfile,
    actor_stage: bool,
    cluster_resources: Mapping[str, float],
    resource_requests: Mapping[str, object],
    flow_generation: int = 0,
    flow_parallelism_cap: int | None = None,
    flow_batch_size: int | None = None,
    recovering: bool = False,
    ray_version: str = "unknown",
    op_resource_reservation_ratio: float | None = None,
    downstream_capacity_backpressure_ratio: float | None = None,
    object_store_budget_gate: bool | None = None,
    object_store_capacity_bytes: int | None = None,
    spill_directory: str | None = None,
    configuration_stage_name: str | None = None,
    execution_stage_names: tuple[str, ...] = (),
) -> EffectiveStageFlow:
    """Resolve a finite Stage flow from deployment, resources, and OOM generation."""

    stage_name = str(getattr(stage, "name", ""))
    if not stage_name:
        raise ConfigurationError("physical flow requires a named Stage")
    default_batch_size = _positive_int(
        getattr(stage, "batch_size", None), f"Stage {stage_name!r} batch_size"
    )
    resource_cap = _resource_parallelism_cap(
        stage_name=stage_name,
        cluster_resources=cluster_resources,
        resource_requests=resource_requests,
    )
    override_name = configuration_stage_name or stage_name
    override = profile.stage_overrides.get(override_name, StageFlowOverride())
    if actor_stage:
        if (
            override.task_pool_max_workers is not None
            or override.task_max_calls is not None
            or override.task_batch_size is not None
        ):
            raise ConfigurationError(f"actor Stage {stage_name!r} has TaskPool-only overrides")
        actor = override.actor_pool or profile.actor_pool
        configured_cap = actor.max_workers
        baseline_cap = min(resource_cap, configured_cap or resource_cap)
    else:
        if override.actor_pool is not None:
            raise ConfigurationError(f"task Stage {stage_name!r} has an ActorPool override")
        configured_cap = override.task_pool_max_workers or profile.task_pool_max_workers
        baseline_cap = min(resource_cap, configured_cap or resource_cap)
    effective_cap = min(baseline_cap, flow_parallelism_cap or baseline_cap)
    if effective_cap <= 0:
        raise ConfigurationError(f"Stage {stage_name!r} resolved a non-positive parallelism cap")
    batch_size = override.task_batch_size or default_batch_size
    effective_batch = min(batch_size, flow_batch_size or batch_size)

    actor_mode: ActorPoolMode | None = None
    actor_min: int | None = None
    actor_initial: int | None = None
    actor_max: int | None = None
    in_flight: int | None = None
    task_max_calls: int | None = None
    if actor_stage:
        actor = override.actor_pool or profile.actor_pool
        actor_mode = actor.mode
        actor_max = effective_cap
        if actor.mode is ActorPoolMode.FIXED:
            actor_min = actor_initial = effective_cap
        else:
            actor_min = min(actor.min_workers, effective_cap)
            actor_initial = min(max(actor.initial_workers, actor_min), effective_cap)
        in_flight = (
            profile.recovering_max_tasks_in_flight_per_actor
            if recovering
            else profile.normal_max_tasks_in_flight_per_actor
        )
    else:
        task_max_calls = override.task_max_calls
        if recovering and effective_cap == 1 and effective_batch == 1:
            # The deterministic floor requires confirmation on a fresh Worker.
            # Ray Task workers are otherwise reusable across rebuilt Datasets.
            task_max_calls = 1

    digest_payload: dict[str, object] = {
        "actor_initial_workers": actor_initial,
        "actor_max_workers": actor_max,
        "actor_min_workers": actor_min,
        "actor_mode": None if actor_mode is None else actor_mode.value,
        "actor_stage": actor_stage,
        "backpressure_mode": profile.backpressure_mode,
        "baseline_parallelism_cap": baseline_cap,
        "batch_size": effective_batch,
        "downstream_capacity_backpressure_ratio": downstream_capacity_backpressure_ratio,
        "flow_generation": flow_generation,
        "max_tasks_in_flight_per_actor": in_flight,
        "object_store_budget_gate": object_store_budget_gate,
        "object_store_capacity_bytes": object_store_capacity_bytes,
        "op_resource_reservation_ratio": op_resource_reservation_ratio,
        "parallelism_cap": effective_cap,
        "ray_version": ray_version,
        "recovering": recovering,
        "resource_cap": resource_cap,
        "resource_requests": _normalized_resource_requests(resource_requests),
        "spill_directory": spill_directory,
        "configuration_stage_name": override_name,
        "stage_name": stage_name,
        "task_max_calls": task_max_calls,
    }
    if execution_stage_names:
        digest_payload["execution_stage_names"] = execution_stage_names
    digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return EffectiveStageFlow(
        stage_name=stage_name,
        actor_stage=actor_stage,
        parallelism_cap=effective_cap,
        baseline_parallelism_cap=baseline_cap,
        batch_size=effective_batch,
        flow_generation=flow_generation,
        recovering=recovering,
        actor_mode=actor_mode,
        actor_min_workers=actor_min,
        actor_initial_workers=actor_initial,
        actor_max_workers=actor_max,
        max_tasks_in_flight_per_actor=in_flight,
        task_max_calls=task_max_calls,
        resource_cap=resource_cap,
        execution_condition_digest=digest,
        ray_version=ray_version,
        resource_requests=tuple(_flatten_resource_requests(resource_requests)),
        op_resource_reservation_ratio=op_resource_reservation_ratio,
        downstream_capacity_backpressure_ratio=downstream_capacity_backpressure_ratio,
        object_store_budget_gate=object_store_budget_gate,
        object_store_capacity_bytes=object_store_capacity_bytes,
        spill_directory=spill_directory,
        execution_stage_names=execution_stage_names,
    )


def _requires_actor_lifetime(
    stage: object, effective_resources: StageResources | None = None
) -> bool:
    signature = getattr(stage, "worker_setup_signature", ())
    overrides_worker_setup = any(signature)
    resources = effective_resources or getattr(stage, "resources", None)
    if resources is None:
        return overrides_worker_setup
    gpus = getattr(resources, "gpus", 0)
    gpu_memory_gb = getattr(resources, "gpu_memory_gb", None)
    cpus = getattr(resources, "cpus", 0)
    requests_gpu = gpus > 0 or gpu_memory_gb is not None
    return overrides_worker_setup or (requests_gpu and cpus > 0)


def _resource_parallelism_cap(
    *,
    stage_name: str,
    cluster_resources: Mapping[str, float],
    resource_requests: Mapping[str, object],
) -> int:
    caps: list[int] = []
    for request_key, cluster_key in (("num_cpus", "CPU"), ("num_gpus", "GPU")):
        raw_requested = resource_requests.get(request_key, 0)
        if not isinstance(raw_requested, (int, float)) or isinstance(raw_requested, bool):
            raise ConfigurationError(
                f"Stage {stage_name!r} Ray option {request_key!r} must be numeric"
            )
        requested = float(raw_requested)
        if requested <= 0:
            continue
        total = float(cluster_resources.get(cluster_key, 0))
        cap = math.floor(total / requested)
        if cap <= 0:
            raise ConfigurationError(
                f"Stage {stage_name!r} requests {requested} {cluster_key}, "
                f"but eligible cluster capacity is {total}"
            )
        caps.append(cap)
    custom = resource_requests.get("resources", {})
    if not isinstance(custom, Mapping):
        raise ConfigurationError(f"Stage {stage_name!r} custom Ray resources must be a mapping")
    for resource_name, raw_requested in sorted(custom.items(), key=lambda item: str(item[0])):
        if not isinstance(resource_name, str) or not resource_name:
            raise ConfigurationError(f"Stage {stage_name!r} has an invalid custom resource name")
        if not isinstance(raw_requested, (int, float)) or isinstance(raw_requested, bool):
            raise ConfigurationError(
                f"Stage {stage_name!r} custom resource {resource_name!r} must be numeric"
            )
        requested = float(raw_requested)
        if requested <= 0:
            continue
        total = float(cluster_resources.get(resource_name, 0))
        cap = math.floor(total / requested)
        if cap <= 0:
            raise ConfigurationError(
                f"Stage {stage_name!r} requests {requested} {resource_name}, "
                f"but eligible cluster capacity is {total}"
            )
        caps.append(cap)
    if not caps:
        raise ConfigurationError(
            f"Stage {stage_name!r} has no positive CPU/GPU request; "
            "finite auto cap cannot be resolved"
        )
    return min(caps)


def _normalized_resource_requests(
    resource_requests: Mapping[str, object],
) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for name, value in sorted(resource_requests.items()):
        if name == "resources" and isinstance(value, Mapping):
            normalized[name] = {
                str(resource_name): float(amount)
                for resource_name, amount in sorted(value.items(), key=lambda item: str(item[0]))
            }
        else:
            normalized[name] = value
    return normalized


def _flatten_resource_requests(
    resource_requests: Mapping[str, object],
) -> tuple[tuple[str, float], ...]:
    flattened: list[tuple[str, float]] = []
    for name, value in sorted(resource_requests.items()):
        if name == "resources":
            if isinstance(value, Mapping):
                flattened.extend(
                    (f"resource:{resource_name}", float(amount))
                    for resource_name, amount in sorted(
                        value.items(), key=lambda item: str(item[0])
                    )
                )
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened.append((str(name), float(value)))
    return tuple(flattened)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a mapping")
    return value


def _reject_unknown(raw: Mapping[str, object], allowed: set[str], prefix: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ConfigurationError(f"{prefix} has unknown fields: " + ", ".join(unknown))


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(raw: Mapping[str, object], name: str, default: int, prefix: str) -> int:
    return _positive_int(raw.get(name, default), f"{prefix}.{name}")


def _auto_or_positive_int(value: object, name: str) -> int | None:
    if value == _AUTO:
        return None
    return _positive_int(value, name)


def _nullable_auto_or_positive_int(value: object, name: str) -> int | None:
    if value is None or value == _AUTO:
        return None
    return _positive_int(value, name)


def _nullable_positive_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)
