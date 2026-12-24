"""Validated and serializable Deployment composition for runtime, storage, and execution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import yaml  # type: ignore[import-untyped]

from recipe.common.checkpoint._paths import checkpoint_run_key, normalize_local_checkpoint_path
from recipe.common.checkpoint.limits import DEFAULT_LMDB_MAP_SIZE
from recipe.common.core.contracts import canonical_text
from recipe.common.core.errors import ConfigurationError, normalize_failed_episode_ratio
from recipe.common.core.stage_runtime import ModelAssetsPolicy
from recipe.common.core.tasks import EpisodeTaskPackingConfig
from recipe.common.media.dedup_verification import DedupVerificationConfig
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.metrics.config import MetricsConfig
from recipe.common.sorting import TrainingResources
from recipe.common.storage.config import StorageProfile
from recipe.configuration_source import (
    DEFAULT_CONFIGURATION_TIMEOUT,
    configuration_location,
    read_configuration_text,
)
from recipe.deployment.checkpoint import CheckpointConfig
from recipe.deployment.multipass import (
    MULTIPASS_STORAGE_ENVIRONMENT,
    MultiPassStorageConfig,
    validate_multipass_schedule,
)
from recipe.deployment.plan_store import (
    PLAN_STORE_CONTRACT_DIGEST,
    PLAN_STORE_SCHEMA_VERSION,
    PlanStoreConfig,
    PlanStoreScope,
)
from recipe.deployment.profiles import (
    DeploymentPaths,
    OpenSearchProfile,
    checked,
    compile_runtime,
    compile_storage,
    integer,
    mapping,
    mib,
)
from recipe.deployment.stage_extensions import StageExtensionsConfig
from recipe.deployment.track4world import Track4WorldRuntime
from recipe.executor.flow_control import RayDataExecutionProfile
from recipe.executor.memory import DEFAULT_MAX_SERIALIZED_TASK_MIB, ExecutionMemoryProfile
from recipe.executor.memory_pressure import default_result_processing_budget_bytes

if TYPE_CHECKING:
    from recipe.govern.runtime import RuntimePlan

_RUNTIME_FIELDS = {
    "stage_extensions",
    "model_assets",
    "multipass_state",
    "multipass_schedule",
    "run_root",
    "driver_work_root",
    "planning_scratch_root",
    "checkpoint",
    "evidence",
    "metrics",
    "plan_store",
    "status_refresh_seconds",
    "result_processing_memory_budget_bytes",
}
_PLAN_STORE_FIELDS = {
    "scope",
    "path",
    "plan_memory_budget_bytes",
    "schema_version",
    "contract_digest",
}
_CHECKPOINT_FIELDS = {
    "path",
    "lmdb_map_size_bytes",
    "result_protocol",
}
_EVIDENCE_FIELDS = {
    "enabled",
    "sample_interval_seconds",
    "post_event_window_seconds",
    "ring_slots",
    "slot_bytes",
    "max_incidents",
    "max_episode_samples",
}
_EXECUTION_FIELDS = {"memory", "ray_data", "task_packing"}
_FROZEN_DEPLOYMENT_SCHEMA_VERSION = "4"
_MIB = 1024 * 1024


def deployment_contract_versions(*, budget_enabled: bool) -> dict[str, int]:
    return {
        "author_schema": 3,
        "frozen_view": 4,
        "path_layout": 1,
        "runtime_policy": 2 if budget_enabled else 1,
    }


def effective_contract_versions(versions: object, settings: object) -> object:
    """Early budget snapshots stored the ratio explicitly under runtime policy 1."""
    if (
        versions == deployment_contract_versions(budget_enabled=False)
        and isinstance(settings, Mapping)
        and settings.get("max_failed_episode_ratio") is not None
    ):
        return deployment_contract_versions(budget_enabled=True)
    return versions


@dataclass(frozen=True, slots=True)
class RuntimeDeploymentProfile:
    """Deployment-owned workspace, checkpoint, and observability policy."""

    run_root: Path
    checkpoint: CheckpointConfig
    evidence: EvidenceConfig
    plan_store: PlanStoreConfig
    model_assets: ModelAssetsPolicy | None = None
    stage_extensions: StageExtensionsConfig | None = None
    status_refresh_seconds: float = 15.0
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    multipass_state: MultiPassStorageConfig = field(default_factory=MultiPassStorageConfig)
    driver_work_root: Path | None = None
    planning_scratch_root: Path | None = None
    result_processing_memory_budget_bytes: int = field(
        default_factory=default_result_processing_budget_bytes
    )
    multipass_schedule: str = "dataset"

    def __post_init__(self) -> None:
        validate_multipass_schedule(self.multipass_schedule)
        if not isinstance(self.multipass_state, MultiPassStorageConfig):
            raise ConfigurationError("runtime.multipass_state must be a MultiPassStorageConfig")
        if (
            type(self.result_processing_memory_budget_bytes) is not int
            or self.result_processing_memory_budget_bytes <= 0
        ):
            raise ConfigurationError(
                "runtime.result_processing_memory_budget_bytes must be a positive integer"
            )
        try:
            root = normalize_local_checkpoint_path(self.run_root).expanduser().resolve(strict=False)
        except ValueError as error:
            raise ConfigurationError("runtime.run_root must be a local or POSIX path") from error
        if not math.isfinite(self.status_refresh_seconds) or self.status_refresh_seconds < 0:
            raise ConfigurationError(
                "runtime.status_refresh_seconds must be finite and non-negative"
            )
        object.__setattr__(self, "run_root", root)
        for name, fallback in (
            ("driver_work_root", root),
            ("planning_scratch_root", self.plan_store.path),
        ):
            raw_path = getattr(self, name) or fallback
            try:
                path = normalize_local_checkpoint_path(raw_path).expanduser().resolve(strict=False)
            except ValueError as error:
                raise ConfigurationError(f"runtime.{name} must be a local or POSIX path") from error
            object.__setattr__(self, name, path)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RuntimeDeploymentProfile:
        _reject_unknown(raw, _RUNTIME_FIELDS, "runtime")
        run_root = raw.get("run_root")
        if not isinstance(run_root, str) or not run_root.strip():
            raise ConfigurationError("runtime.run_root is required and must be a non-empty path")
        checkpoint_raw = raw.get("checkpoint", {})
        evidence_raw = raw.get("evidence", {})
        metrics_raw = raw.get("metrics", {})
        plan_store_raw = raw.get("plan_store")
        if not isinstance(checkpoint_raw, Mapping):
            raise ConfigurationError("runtime.checkpoint must be a mapping")
        if not isinstance(evidence_raw, Mapping):
            raise ConfigurationError("runtime.evidence must be a mapping")
        if not isinstance(metrics_raw, Mapping):
            raise ConfigurationError("runtime.metrics must be a mapping")
        if not isinstance(plan_store_raw, Mapping):
            raise ConfigurationError("runtime.plan_store is required and must be a mapping")
        refresh = raw.get("status_refresh_seconds", 15.0)
        if not isinstance(refresh, (int, float)) or isinstance(refresh, bool):
            raise ConfigurationError("runtime.status_refresh_seconds must be a number")
        root = Path(run_root)
        for name in ("driver_work_root", "planning_scratch_root"):
            value = raw.get(name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigurationError(f"runtime.{name} must be a non-empty path")
        budget = (
            raw["result_processing_memory_budget_bytes"]
            if "result_processing_memory_budget_bytes" in raw
            else default_result_processing_budget_bytes()
        )
        if type(budget) is not int or budget <= 0:
            raise ConfigurationError(
                "runtime.result_processing_memory_budget_bytes must be a positive integer"
            )
        return cls(
            stage_extensions=None
            if "stage_extensions" not in raw
            else StageExtensionsConfig.from_dict(
                mapping(raw["stage_extensions"], "runtime.stage_extensions"), effective=True
            ),
            multipass_state=MultiPassStorageConfig.from_dict(
                mapping(raw.get("multipass_state", {}), "runtime.multipass_state")
            ),
            multipass_schedule=validate_multipass_schedule(
                raw.get("multipass_schedule", "dataset")
            ),
            model_assets=None
            if "model_assets" not in raw
            else ModelAssetsPolicy.from_dict(mapping(raw["model_assets"], "runtime.model_assets")),
            result_processing_memory_budget_bytes=budget,
            run_root=root,
            driver_work_root=(
                None if raw.get("driver_work_root") is None else Path(str(raw["driver_work_root"]))
            ),
            planning_scratch_root=(
                None
                if raw.get("planning_scratch_root") is None
                else Path(str(raw["planning_scratch_root"]))
            ),
            checkpoint=_checkpoint_from_dict(checkpoint_raw),
            evidence=_evidence_from_dict(evidence_raw),
            plan_store=_plan_store_from_dict(plan_store_raw),
            status_refresh_seconds=float(refresh),
            metrics=_metrics_from_dict(metrics_raw),
        )

    @classmethod
    def from_runtime_plan(cls, plan: RuntimePlan) -> RuntimeDeploymentProfile:
        return cls(
            multipass_state=plan.multipass_state,
            multipass_schedule=plan.multipass_schedule,
            result_processing_memory_budget_bytes=plan.result_processing_memory_budget_bytes,
            run_root=plan.run_root,
            driver_work_root=plan.driver_work_root,
            planning_scratch_root=plan.planning_scratch_root,
            checkpoint=plan.checkpoint,
            evidence=plan.evidence,
            plan_store=plan.plan_store,
            status_refresh_seconds=plan.status_refresh_seconds,
            metrics=plan.metrics,
        )

    def to_runtime_plan(self, *, configured_run_id: str | None = None) -> RuntimePlan:
        """Compile this validated Deployment section into the immutable runtime plan."""

        from recipe.govern.runtime.context import EffectiveValueSource, RuntimePlan

        runtime_source = "runtime.compiler"
        checkpoint_source = "checkpoint.compiler"
        evidence_source = "evidence.compiler"
        metrics_source = "metrics.compiler"
        values = {
            "result_processing_memory_budget_bytes": EffectiveValueSource(
                runtime_source, "deployment"
            ),
            "run_root": EffectiveValueSource(runtime_source, "deployment"),
            "driver_work_root": EffectiveValueSource(runtime_source, "deployment"),
            "planning_scratch_root": EffectiveValueSource(runtime_source, "deployment"),
            "run_root_configured": EffectiveValueSource(runtime_source, "derived"),
            "configured_run_id": EffectiveValueSource(
                runtime_source,
                "environment" if configured_run_id is not None else "default",
            ),
            "run_id": EffectiveValueSource(
                runtime_source,
                "environment" if configured_run_id is not None else "caller_or_generated",
            ),
            "status_refresh_seconds": EffectiveValueSource(runtime_source, "deployment"),
            "plan_store.scope": EffectiveValueSource(runtime_source, "deployment"),
            "plan_store.path": EffectiveValueSource(runtime_source, "deployment"),
            "plan_store.plan_memory_budget_bytes": EffectiveValueSource(
                runtime_source, "deployment"
            ),
            "plan_store.schema_version": EffectiveValueSource(runtime_source, "contract"),
            "plan_store.contract_digest": EffectiveValueSource(runtime_source, "contract"),
            "checkpoint.path": EffectiveValueSource(checkpoint_source, "deployment"),
            "checkpoint.lmdb_map_size_bytes": EffectiveValueSource(checkpoint_source, "deployment"),
        }
        values.update(
            {
                f"multipass_state.{name}": EffectiveValueSource(runtime_source, "deployment")
                for name in MULTIPASS_STORAGE_ENVIRONMENT
            }
        )
        values.update(
            {
                f"evidence.{name}": EffectiveValueSource(evidence_source, "deployment")
                for name in _EVIDENCE_FIELDS
            }
        )
        values.update(
            {
                f"metrics.{name}": EffectiveValueSource(metrics_source, "deployment")
                for name in (
                    "enabled",
                    "prometheus.bind_host",
                    "prometheus.port",
                    "prometheus.terminal_ttl_seconds",
                    "prometheus.max_terminal_runs",
                )
            }
        )
        return RuntimePlan(
            multipass_state=self.multipass_state,
            multipass_schedule=self.multipass_schedule,
            result_processing_memory_budget_bytes=self.result_processing_memory_budget_bytes,
            run_root=self.run_root,
            driver_work_root=self.driver_work_root,
            planning_scratch_root=self.planning_scratch_root,
            checkpoint=self.checkpoint,
            evidence=self.evidence,
            status_refresh_seconds=self.status_refresh_seconds,
            plan_store=self.plan_store,
            metrics=self.metrics,
            configured_run_id=configured_run_id,
            run_root_configured=True,
            value_sources=values,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            **(
                {"multipass_schedule": self.multipass_schedule}
                if self.multipass_schedule != "dataset"
                else {}
            ),
            **(
                {"stage_extensions": self.stage_extensions.to_dict(effective=True)}
                if self.stage_extensions is not None and self.stage_extensions.bundles
                else {}
            ),
            **(
                {"multipass_state": self.multipass_state.to_dict()}
                if self.multipass_state != MultiPassStorageConfig()
                else {}
            ),
            **(
                {"model_assets": self.model_assets.to_dict()}
                if self.model_assets is not None
                else {}
            ),
            "result_processing_memory_budget_bytes": self.result_processing_memory_budget_bytes,
            "run_root": str(self.run_root),
            "driver_work_root": str(self.driver_work_root),
            "planning_scratch_root": str(self.planning_scratch_root),
            "plan_store": self.plan_store.to_dict(),
            "checkpoint": {
                "path": None if self.checkpoint.path is None else str(self.checkpoint.path),
                "lmdb_map_size_bytes": self.checkpoint.lmdb_map_size_bytes,
                "result_protocol": self.checkpoint.result_protocol,
            },
            "evidence": {
                "enabled": self.evidence.enabled,
                "sample_interval_seconds": self.evidence.sample_interval_seconds,
                "post_event_window_seconds": self.evidence.post_event_window_seconds,
                "ring_slots": self.evidence.ring_slots,
                "slot_bytes": self.evidence.slot_bytes,
                "max_incidents": self.evidence.max_incidents,
                "max_episode_samples": self.evidence.max_episode_samples,
            },
            "metrics": self.metrics.to_dict(),
            "status_refresh_seconds": self.status_refresh_seconds,
        }


@dataclass(frozen=True, slots=True)
class DeploymentProfile:
    """One fully validated deployment document."""

    storage: StorageProfile | None = None
    memory: ExecutionMemoryProfile = field(default_factory=ExecutionMemoryProfile)
    ray_data: RayDataExecutionProfile = field(default_factory=RayDataExecutionProfile)
    runtime: RuntimeDeploymentProfile | None = None
    task_packing: EpisodeTaskPackingConfig | None = None
    schema_version: str | None = None
    value_sources: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    training: TrainingResources = field(default_factory=TrainingResources)
    paths: DeploymentPaths | None = None
    training_recovery: str = "local"
    track4world: Track4WorldRuntime | None = None
    opensearch: OpenSearchProfile | None = None
    max_failed_episode_ratio: float | None = None
    dedup_verification: DedupVerificationConfig | None = None

    def __post_init__(self) -> None:
        if self.dedup_verification is not None and not isinstance(
            self.dedup_verification, DedupVerificationConfig
        ):
            raise ConfigurationError("dedup_verification must be a DedupVerificationConfig")
        try:
            ratio = normalize_failed_episode_ratio(self.max_failed_episode_ratio)
        except ValueError as error:
            raise ConfigurationError(f"execution.{error}") from error
        object.__setattr__(self, "max_failed_episode_ratio", ratio)
        if self.training_recovery not in ("local", "distributed"):
            raise ConfigurationError("execution.training_recovery must be local or distributed")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DeploymentProfile:
        checked(
            raw,
            {
                "schema_version",
                "paths",
                "runtime",
                "execution",
                "storage",
                "training",
                "track4world",
                "opensearch",
                "dedup_verification",
            },
            "deployment",
        )
        if raw.get("schema_version") != "3":
            raise ConfigurationError(
                "deployment.schema_version must be string '3'; old configurations are unsupported"
            )
        paths = DeploymentPaths.from_dict(mapping(raw.get("paths"), "paths"))
        runtime_raw = mapping(raw.get("runtime", {}), "runtime")
        execution = mapping(raw.get("execution", {}), "execution")
        checked(
            execution,
            {
                "max_episodes_per_task",
                "max_serialized_task_mib",
                "stage_overrides",
                "training_recovery",
                "cooperative_tail",
                "max_failed_episode_ratio",
            },
            "execution",
        )
        try:
            runtime = RuntimeDeploymentProfile(**compile_runtime(runtime_raw, paths))  # type: ignore[arg-type]
            packing = EpisodeTaskPackingConfig(
                max_episodes_per_task=integer(
                    execution.get("max_episodes_per_task", 100), "execution.max_episodes_per_task"
                )
            )
            memory = ExecutionMemoryProfile(
                ray_spill_directory=paths.worker_root / "ray-spill",
                max_serialized_task_bytes=mib(
                    execution.get("max_serialized_task_mib", DEFAULT_MAX_SERIALIZED_TASK_MIB),
                    "execution.max_serialized_task_mib",
                ),
            )
            flow = RayDataExecutionProfile.from_dict(
                {
                    "stage_overrides": execution.get("stage_overrides", {}),
                    "cooperative_tail": execution.get("cooperative_tail", True),
                }
            )
            storage = compile_storage(mapping(raw.get("storage"), "storage"), paths)
        except (TypeError, ValueError) as error:
            raise ConfigurationError(f"invalid schema 3 Deployment: {error}") from error
        return cls(
            runtime=runtime,
            storage=storage,
            memory=memory,
            ray_data=flow,
            task_packing=packing,
            max_failed_episode_ratio=execution.get("max_failed_episode_ratio"),  # type: ignore[arg-type]
            schema_version="3",
            paths=paths,
            training=TrainingResources.from_dict(raw.get("training", {})),
            track4world=None
            if raw.get("track4world") is None
            else Track4WorldRuntime.from_dict(raw["track4world"]),
            training_recovery=execution.get("training_recovery", "local"),  # type: ignore[arg-type]
            dedup_verification=None
            if raw.get("dedup_verification") is None
            else DedupVerificationConfig.from_dict(raw["dedup_verification"]),  # type: ignore[arg-type]
            opensearch=None
            if raw.get("opensearch") is None
            else OpenSearchProfile.from_dict(mapping(raw["opensearch"], "opensearch")),
        )

    @classmethod
    def from_effective_dict(cls, raw: Mapping[str, object]) -> DeploymentProfile:
        checked(
            raw,
            {
                "schema_version",
                "contract_versions",
                "paths",
                "runtime",
                "execution",
                "storage",
                "training",
                "track4world",
                "opensearch",
                "dedup_verification",
            },
            "effective deployment",
        )
        if raw.get("schema_version") != "4":
            raise ConfigurationError(
                "old frozen Deployment/Run is unsupported; start a new Execution"
            )
        execution = mapping(raw.get("execution"), "effective execution")
        versions = effective_contract_versions(raw.get("contract_versions"), execution)
        if versions != deployment_contract_versions(
            budget_enabled=execution.get("max_failed_episode_ratio") is not None
        ):
            raise ConfigurationError(
                "old or incompatible frozen Deployment is unsupported; start a new Execution"
            )
        runtime = raw.get("runtime")
        storage = raw.get("storage")
        packing = execution.get("task_packing")
        return cls(
            runtime=None
            if runtime is None
            else RuntimeDeploymentProfile.from_dict(mapping(runtime, "effective runtime")),
            storage=None
            if storage is None
            else StorageProfile.from_dict(mapping(storage, "effective storage")),
            memory=ExecutionMemoryProfile.from_dict(
                mapping(execution.get("memory", {}), "effective memory")
            ),
            ray_data=RayDataExecutionProfile.from_dict(
                mapping(execution.get("ray_data", {}), "effective flow")
            ),
            task_packing=None
            if packing is None
            else EpisodeTaskPackingConfig(**dict(mapping(packing, "effective packing"))),  # type: ignore[arg-type]
            schema_version="3",
            dedup_verification=None
            if raw.get("dedup_verification") is None
            else DedupVerificationConfig.from_dict(raw["dedup_verification"]),  # type: ignore[arg-type]
            opensearch=None
            if raw.get("opensearch") is None
            else OpenSearchProfile.from_dict(mapping(raw["opensearch"], "opensearch")),
            training=TrainingResources.from_dict(raw.get("training", {})),
            track4world=None
            if raw.get("track4world") is None
            else Track4WorldRuntime.from_dict(raw["track4world"]),
            max_failed_episode_ratio=execution.get("max_failed_episode_ratio"),  # type: ignore[arg-type]
            training_recovery=execution.get("training_recovery", "local"),  # type: ignore[arg-type]
            paths=None
            if raw.get("paths") is None
            else DeploymentPaths.from_dict(mapping(raw["paths"], "paths")),
        )

    def to_effective_dict(self) -> dict[str, object]:
        return {
            **({"opensearch": self.opensearch.to_dict()} if self.opensearch is not None else {}),
            **(
                {"dedup_verification": self.dedup_verification.to_dict()}
                if self.dedup_verification is not None
                else {}
            ),
            "schema_version": "4",
            "training": self.training.to_dict(),
            **({"track4world": self.track4world.to_dict()} if self.track4world else {}),
            "contract_versions": deployment_contract_versions(
                budget_enabled=self.max_failed_episode_ratio is not None
            ),
            "paths": None if self.paths is None else self.paths.to_dict(),
            "runtime": None if self.runtime is None else self.runtime.to_dict(),
            "storage": None if self.storage is None else self.storage.to_dict(),
            "execution": {
                **(
                    {"max_failed_episode_ratio": self.max_failed_episode_ratio}
                    if self.max_failed_episode_ratio is not None
                    else {}
                ),
                **(
                    {"training_recovery": self.training_recovery}
                    if self.training_recovery != "local"
                    else {}
                ),
                "memory": self.memory.to_dict(),
                "ray_data": self.ray_data.to_dict(),
                "task_packing": None
                if self.task_packing is None
                else {
                    "max_episodes_per_task": self.task_packing.max_episodes_per_task,
                    "max_frames_per_task": self.task_packing.max_frames_per_task,
                },
            },
        }

    def to_dict(self) -> dict[str, object]:
        """Export schema-three author fields without leaking internal role bindings."""
        if self.paths is None or self.runtime is None or self.storage is None:
            raise ConfigurationError(
                "author export requires a schema 3 deployment with explicit paths"
            )
        runtime = self.runtime
        store = self.storage.stores["publication"]

        def author_store(profile: object) -> dict[str, object]:
            from recipe.common.storage.config import StoreProfile

            assert isinstance(profile, StoreProfile)
            value = profile.to_dict()
            value.pop("qualification", None)
            if profile.provider != "posix":
                value.pop("scope", None)
            if profile.provider == "modelscope" or profile.provider == "posix":
                value.pop("auth_strategy", None)
            options = dict(profile.options)
            for name in (
                "create",
                "multipart_checkpoint_root",
                "write_prefixes",
                "write_prefix_mode",
            ):
                options.pop(name, None)
            value["options"] = options
            return value

        publication = author_store(store)
        publication.update(
            mode=self.storage.publication.mode.value if self.storage.publication else "unified",
            formats=["parquet"],
            qualification=None if store.qualification is None else store.qualification.to_dict(),
        )
        metrics = runtime.metrics.prometheus
        return {
            "schema_version": "3",
            **({"opensearch": self.opensearch.to_dict()} if self.opensearch is not None else {}),
            **(
                {"dedup_verification": self.dedup_verification.to_dict()}
                if self.dedup_verification is not None
                else {}
            ),
            "training": self.training.to_dict(),
            **({"track4world": self.track4world.to_dict()} if self.track4world else {}),
            "paths": self.paths.to_dict(),
            "runtime": {
                **(
                    {"multipass_schedule": runtime.multipass_schedule}
                    if runtime.multipass_schedule != "dataset"
                    else {}
                ),
                **(
                    {"stage_extensions": runtime.stage_extensions.to_dict()}
                    if runtime.stage_extensions is not None and runtime.stage_extensions.files
                    else {}
                ),
                **(
                    {"multipass_state": runtime.multipass_state.to_dict()}
                    if runtime.multipass_state != MultiPassStorageConfig()
                    else {}
                ),
                **(
                    {"model_assets": runtime.model_assets.to_dict()}
                    if runtime.model_assets is not None
                    else {}
                ),
                "result_processing_memory_budget_mib": _bytes_to_mib(
                    runtime.result_processing_memory_budget_bytes
                ),
                "plan_memory_budget_mib": _bytes_to_mib(
                    runtime.plan_store.plan_memory_budget_bytes
                ),
                "checkpoint_lmdb_map_size_mib": _bytes_to_mib(
                    runtime.checkpoint.lmdb_map_size_bytes
                ),
                "evidence": {
                    "enabled": runtime.evidence.enabled,
                    "sample_interval_seconds": runtime.evidence.sample_interval_seconds,
                },
                "metrics": {
                    "enabled": runtime.metrics.enabled,
                    "bind_host": metrics.bind_host,
                    "port": metrics.port,
                    "terminal_ttl_seconds": metrics.terminal_ttl_seconds,
                },
                "status_refresh_seconds": runtime.status_refresh_seconds,
            },
            "execution": {
                **(
                    {"max_failed_episode_ratio": self.max_failed_episode_ratio}
                    if self.max_failed_episode_ratio is not None
                    else {}
                ),
                **(
                    {"training_recovery": self.training_recovery}
                    if self.training_recovery != "local"
                    else {}
                ),
                "max_episodes_per_task": 100
                if self.task_packing is None
                else self.task_packing.max_episodes_per_task,
                "max_serialized_task_mib": _bytes_to_mib(self.memory.max_serialized_task_bytes),
                "stage_overrides": self.ray_data._authored_overrides(),
                **({} if self.ray_data.cooperative_tail else {"cooperative_tail": False}),
            },
            "storage": {
                **(
                    {"discovery_exclude_paths": list(self.storage.discovery_exclude_paths)}
                    if self.storage.discovery_exclude_paths
                    else {}
                ),
                "sources": [
                    author_store(source) for _, source in sorted(self.storage.sources.items())
                ],
                "publication": publication,
                "transfer": {
                    "max_concurrent_requests": self.storage.transfer.max_concurrent_requests,
                    "max_concurrent_upload_requests": (
                        self.storage.transfer.max_concurrent_upload_requests
                    ),
                },
                "cache": {
                    "mode": self.storage.cache.mode.value,
                    "delete_concurrency": self.storage.cache.delete_concurrency,
                }
                if self.storage.cache
                else {},
                "training": {
                    **author_store(self.storage.stores[self.storage.training.store]),
                    "shard_size_mib": self.storage.training.shard_size_mib,
                    **(
                        {"require_nas_mount": self.storage.training.require_nas_mount}
                        if self.storage.stores[self.storage.training.store].provider == "posix"
                        else {}
                    ),
                }
                if self.storage.training
                else {},
                "catalog_max_size_mib": _bytes_to_mib(self.storage.catalog.max_bytes)
                if self.storage.catalog
                else 10240,
            },
        }

    def freeze(self) -> FrozenDeploymentView:
        """Freeze this validated profile for Worker distribution."""

        return FrozenDeploymentView.from_profile(self)


@dataclass(frozen=True, slots=True)
class FrozenDeploymentView:
    """Canonical secret-free Deployment payload safe to serialize to Workers."""

    schema_version: str
    deployment_json: str
    sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != _FROZEN_DEPLOYMENT_SCHEMA_VERSION:
            raise ConfigurationError(
                "frozen Deployment schema is not version 4; old Run snapshots are "
                "historical evidence only and require an explicit new Deployment"
            )
        try:
            raw = json.loads(self.deployment_json)
        except json.JSONDecodeError as error:
            raise ConfigurationError("frozen Deployment payload is not valid JSON") from error
        if not isinstance(raw, Mapping):
            raise ConfigurationError("frozen Deployment payload must be a mapping")
        canonical = canonical_text(raw)
        if canonical != self.deployment_json:
            raise ConfigurationError("frozen Deployment payload must use canonical JSON")
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if self.sha256 != digest:
            raise ConfigurationError("frozen Deployment digest does not match its payload")
        DeploymentProfile.from_effective_dict(raw)

    @classmethod
    def from_profile(cls, profile: DeploymentProfile) -> FrozenDeploymentView:
        if not isinstance(profile, DeploymentProfile):
            raise TypeError("profile must be a DeploymentProfile")
        payload = canonical_text(profile.to_effective_dict())
        return cls(
            schema_version=_FROZEN_DEPLOYMENT_SCHEMA_VERSION,
            deployment_json=payload,
            sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FrozenDeploymentView:
        _reject_unknown(raw, {"schema_version", "deployment_json", "sha256"}, "frozen deployment")
        schema_version = raw.get("schema_version")
        deployment_json = raw.get("deployment_json")
        sha256 = raw.get("sha256")
        if not all(
            isinstance(value, str) and value for value in (schema_version, deployment_json, sha256)
        ):
            raise ConfigurationError("frozen Deployment fields must be non-empty strings")
        assert isinstance(schema_version, str)
        assert isinstance(deployment_json, str)
        assert isinstance(sha256, str)
        return cls(schema_version, deployment_json, sha256)

    def thaw(self) -> DeploymentProfile:
        """Rebuild the validated Deployment without consulting a Driver-local file."""

        raw = json.loads(self.deployment_json)
        assert isinstance(raw, Mapping)
        return DeploymentProfile.from_effective_dict(raw)

    def to_dict(self) -> dict[str, str]:
        return {
            "schema_version": self.schema_version,
            "deployment_json": self.deployment_json,
            "sha256": self.sha256,
        }


def load_deployment_profile(
    path: str | Path, *, configuration_timeout: float = DEFAULT_CONFIGURATION_TIMEOUT
) -> DeploymentProfile:
    """Load local/URL policy; local relative paths use the YAML directory or URL caller cwd."""

    try:
        content, base = read_configuration_text(path, timeout=configuration_timeout)
        raw = yaml.load(content, Loader=_UniqueKeysLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(
            f"cannot load deployment from {configuration_location(path)}: {error}"
        ) from error
    if not isinstance(raw, Mapping):
        raise ConfigurationError("deployment configuration must be a mapping")
    authored = _resolve_local_paths(raw, base=base)
    parsed = DeploymentProfile.from_dict(authored)
    authored_paths = set(_leaf_paths(authored))
    return replace(
        parsed,
        value_sources={
            name: "author" if name in authored_paths else "default"
            for name in _leaf_paths(parsed.to_dict())
        },
    )


def load_effective_deployment(path: str | Path) -> DeploymentProfile:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"cannot read frozen Deployment: {path}") from error
    return DeploymentProfile.from_effective_dict(mapping(raw, "frozen deployment"))


def write_deployment_profile(path: str | Path, profile: DeploymentProfile) -> Path:
    """Persist the first effective Deployment and compatible recovery attempts."""

    from recipe.deployment.resume import record_compatible_deployment_resume

    target = Path(path)
    payload = yaml.safe_dump(profile.to_effective_dict(), sort_keys=False, allow_unicode=True)
    if target.exists():
        record_compatible_deployment_resume(target, profile.to_effective_dict())
        _write_profile_sources(target, profile)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            record_compatible_deployment_resume(target, profile.to_effective_dict())
    finally:
        temporary.unlink(missing_ok=True)
    _write_profile_sources(target, profile)
    return target


def _leaf_paths(value: object, prefix: str = "") -> tuple[str, ...]:
    if isinstance(value, Mapping):
        return tuple(
            path
            for key, child in value.items()
            for path in _leaf_paths(child, f"{prefix}.{key}" if prefix else str(key))
        )
    if isinstance(value, list):
        return tuple(
            path
            for index, child in enumerate(value)
            for path in _leaf_paths(child, f"{prefix}.{index}")
        )
    return (prefix,)


def _write_profile_sources(target: Path, profile: DeploymentProfile) -> None:
    payload = canonical_text(
        {"author_schema": 3, "fields": dict(sorted(profile.value_sources.items()))}
    )
    current = target.parent / "deployment-current.yaml"
    if current.exists():
        source_path = current.with_name(f"{current.name}.sources.json")
        temporary = source_path.with_name(
            f".{source_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, source_path)
        finally:
            temporary.unlink(missing_ok=True)
        return
    source_path = target.with_name(f"{target.name}.sources.json")
    if source_path.exists():
        if source_path.read_text(encoding="utf-8") != payload:
            raise ConfigurationError(f"immutable Deployment sources differ: {source_path}")
        return
    temporary = source_path.with_name(f".{source_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, source_path)
        except FileExistsError as error:
            if source_path.read_text(encoding="utf-8") != payload:
                raise ConfigurationError(
                    f"immutable Deployment sources differ: {source_path}"
                ) from error
    finally:
        temporary.unlink(missing_ok=True)


def default_oom_flow_path(workspace_root: str | Path, *, run_id: str) -> Path:
    """Return the per-Run OOM ledger inside the canonical Run directory."""

    try:
        root = normalize_local_checkpoint_path(workspace_root).expanduser().resolve(strict=False)
        run_key = checkpoint_run_key(run_id)
    except ValueError as error:
        raise ConfigurationError(str(error)) from error
    return root / "runs" / run_key / "oom-flow.json"


def _bytes_to_mib(value: int) -> int | float:
    if value % _MIB == 0:
        return value // _MIB
    return value / _MIB


def _checkpoint_from_dict(raw: Mapping[str, object]) -> CheckpointConfig:
    _reject_unknown(raw, _CHECKPOINT_FIELDS, "runtime.checkpoint")
    path_raw = raw.get("path")
    map_size = raw.get("lmdb_map_size_bytes", DEFAULT_LMDB_MAP_SIZE)
    result_protocol = raw.get("result_protocol", "result-shard/v1")
    if not isinstance(result_protocol, str):
        raise ConfigurationError("runtime.checkpoint.result_protocol must be a string")
    if path_raw is not None and (not isinstance(path_raw, str) or not path_raw.strip()):
        raise ConfigurationError("runtime.checkpoint.path must be a non-empty path or null")
    if not isinstance(map_size, int) or isinstance(map_size, bool) or map_size <= 0:
        raise ConfigurationError("runtime.checkpoint.lmdb_map_size_bytes must be positive")
    try:
        return CheckpointConfig(
            path=None if path_raw is None else Path(path_raw),
            lmdb_map_size_bytes=map_size,
            result_protocol=result_protocol,
        )
    except ValueError as error:
        raise ConfigurationError(str(error)) from error


def _plan_store_from_dict(raw: Mapping[str, object]) -> PlanStoreConfig:
    _reject_unknown(raw, _PLAN_STORE_FIELDS, "runtime.plan_store")
    scope_raw = raw.get("scope")
    path_raw = raw.get("path")
    memory_budget_raw = raw.get("plan_memory_budget_bytes")
    if not isinstance(scope_raw, str) or not scope_raw.strip():
        raise ConfigurationError(
            "runtime.plan_store.scope is required and must be node_local or cluster_shared"
        )
    if not isinstance(path_raw, str) or not path_raw.strip():
        raise ConfigurationError("runtime.plan_store.path is required and must be a non-empty path")
    if (
        not isinstance(memory_budget_raw, int)
        or isinstance(memory_budget_raw, bool)
        or memory_budget_raw < 0
    ):
        raise ConfigurationError(
            "runtime.plan_store.plan_memory_budget_bytes is required and must be a "
            "non-negative integer"
        )
    schema_version = raw.get("schema_version", PLAN_STORE_SCHEMA_VERSION)
    contract_digest = raw.get("contract_digest", PLAN_STORE_CONTRACT_DIGEST)
    if schema_version != PLAN_STORE_SCHEMA_VERSION:
        raise ConfigurationError("runtime.plan_store.schema_version is unsupported")
    if contract_digest != PLAN_STORE_CONTRACT_DIGEST:
        raise ConfigurationError("runtime.plan_store.contract_digest does not match this runtime")
    try:
        scope = PlanStoreScope(scope_raw)
    except ValueError as error:
        raise ConfigurationError(
            "runtime.plan_store.scope must be node_local or cluster_shared"
        ) from error
    try:
        return PlanStoreConfig(
            scope=scope,
            path=Path(path_raw),
            plan_memory_budget_bytes=memory_budget_raw,
        )
    except ValueError as error:
        raise ConfigurationError(str(error)) from error


def _evidence_from_dict(raw: Mapping[str, object]) -> EvidenceConfig:
    _reject_unknown(raw, _EVIDENCE_FIELDS, "runtime.evidence")
    defaults = EvidenceConfig()
    try:
        return EvidenceConfig(
            enabled=raw.get("enabled", defaults.enabled),  # type: ignore[arg-type]
            sample_interval_seconds=raw.get(
                "sample_interval_seconds", defaults.sample_interval_seconds
            ),  # type: ignore[arg-type]
            post_event_window_seconds=raw.get(
                "post_event_window_seconds", defaults.post_event_window_seconds
            ),  # type: ignore[arg-type]
            ring_slots=raw.get("ring_slots", defaults.ring_slots),  # type: ignore[arg-type]
            slot_bytes=raw.get("slot_bytes", defaults.slot_bytes),  # type: ignore[arg-type]
            max_incidents=raw.get("max_incidents", defaults.max_incidents),  # type: ignore[arg-type]
            max_episode_samples=raw.get("max_episode_samples", defaults.max_episode_samples),  # type: ignore[arg-type]
        )
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"invalid runtime.evidence: {error}") from error


def _metrics_from_dict(raw: Mapping[str, object]) -> MetricsConfig:
    try:
        return MetricsConfig.from_dict(raw)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"invalid runtime.metrics: {error}") from error


def _resolve_local_paths(raw: Mapping[str, object], *, base: Path) -> Mapping[str, object]:
    document = deepcopy(dict(raw))
    paths = document.get("paths")
    if isinstance(paths, dict):
        for name in ("local_root", "worker_root", "shared_root"):
            _resolve_path_field(paths, name, base)
    runtime = document.get("runtime")
    extensions = runtime.get("stage_extensions") if isinstance(runtime, dict) else None
    if isinstance(extensions, dict) and isinstance(extensions.get("files"), list):
        for entry in extensions["files"]:
            if isinstance(entry, dict):
                _resolve_path_field(entry, "path", base)
    multipass_state = runtime.get("multipass_state") if isinstance(runtime, dict) else None
    if isinstance(multipass_state, dict):
        for name in ("local_root", "nas_root"):
            value = multipass_state.get(name)
            if isinstance(value, str) and "://" not in value and "\0" not in value:
                _resolve_path_field(multipass_state, name, base)
    assets = runtime.get("model_assets") if isinstance(runtime, dict) else None
    if isinstance(assets, dict):
        _resolve_path_field(assets, "cache_root", base)
        seeds = assets.get("seed_roots")
        if isinstance(seeds, list):
            for index, seed in enumerate(seeds):
                if (
                    isinstance(seed, str)
                    and seed.strip()
                    and "://" not in seed
                    and "\0" not in seed
                ):
                    path = Path(seed).expanduser()
                    seeds[index] = str(path if path.is_absolute() else base / path)
        executable = assets.get("prepare_python")
        if isinstance(executable, str) and executable:
            path = Path(executable).expanduser()
            assets["prepare_python"] = str(path if path.is_absolute() else base / path)
        if isinstance(assets.get("bindings"), list):
            for binding in assets["bindings"]:
                if isinstance(binding, dict):
                    _resolve_path_field(binding, "root", base)
    storage = document.get("storage")
    if isinstance(storage, dict):
        entries = (
            list(storage.get("sources", [])) if isinstance(storage.get("sources", []), list) else []
        )
        entries.append(storage.get("publication"))
        entries.append(storage.get("training"))
        for entry in entries:
            if isinstance(entry, dict) and entry.get("provider") == "posix":
                _resolve_uri_field(entry, "root_uri", base)
    return document


def _resolve_path_field(raw: dict[object, object], field: str, base: Path) -> None:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        return
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    raw[field] = str(path.resolve(strict=False))


def _resolve_uri_field(raw: dict[object, object], field: str, base: Path) -> None:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip() or urlsplit(value).scheme:
        return
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    raw[field] = path.resolve(strict=False).as_uri()


def _reject_unknown(raw: Mapping[str, object], allowed: set[str], section: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ConfigurationError(f"{section} has unknown fields: " + ", ".join(unknown))


class _UniqueKeysLoader(yaml.SafeLoader):  # type: ignore[misc]
    def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, object]:
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ConfigurationError(f"Deployment has a duplicate or non-string key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result
