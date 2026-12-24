"""Single compilation boundary for deployment inputs consumed by core runtimes."""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from recipe.common.checkpoint._paths import normalize_local_checkpoint_path
from recipe.common.core.errors import ConfigurationError, normalize_failed_episode_ratio
from recipe.common.core.run_layout import RunLayout
from recipe.common.observability.evidence.config import (
    EC_EVIDENCE_ENABLED,
    EC_EVIDENCE_EPISODE_SAMPLES,
    EC_EVIDENCE_MAX_INCIDENTS,
    EC_EVIDENCE_POST_WINDOW_SECONDS,
    EC_EVIDENCE_RING_SLOTS,
    EC_EVIDENCE_SAMPLE_SECONDS,
    EC_EVIDENCE_SLOT_BYTES,
    EvidenceConfig,
)
from recipe.common.observability.metrics.config import MetricsConfig
from recipe.deployment.checkpoint import CheckpointConfig, compile_checkpoint_config
from recipe.deployment.configuration import (
    deployment_contract_versions,
    effective_contract_versions,
)
from recipe.deployment.multipass import (
    MULTIPASS_STORAGE_ENVIRONMENT,
    MultiPassStorageConfig,
    validate_multipass_schedule,
)
from recipe.deployment.plan_store import PlanStoreConfig, PlanStoreScope
from recipe.executor.memory_pressure import default_result_processing_budget_bytes

if TYPE_CHECKING:
    from recipe.common.storage.outputs import ResolvedOutputPlan, StoragePlan


_RUNTIME_SOURCE_OWNER = "runtime.compiler"
_CHECKPOINT_SOURCE_OWNER = "checkpoint.compiler"
_EVIDENCE_SOURCE_OWNER = "evidence.compiler"
_METRICS_SOURCE_OWNER = "metrics.compiler"


@dataclass(frozen=True, slots=True)
class EffectiveValueSource:
    """Typed provenance for one value in the immutable effective plan."""

    owner: str
    source: str
    overridden: bool = False

    def __post_init__(self) -> None:
        if not self.owner.strip():
            raise ValueError("owner must be non-empty")
        if not self.source.strip():
            raise ValueError("source must be non-empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "owner": self.owner,
            "source": self.source,
            "overridden": self.overridden,
        }


@dataclass(frozen=True, slots=True)
class RuntimeOverrides:
    """Explicit invocation-scoped overrides accepted by the runtime compiler."""

    run_root: str | Path | None = None
    checkpoint_path: str | Path | None = None


@dataclass(frozen=True, slots=True)
class RuntimePlan:
    """Immutable effective runtime parameters before one Run identity is bound."""

    run_root: Path
    checkpoint: CheckpointConfig
    evidence: EvidenceConfig
    status_refresh_seconds: float
    plan_store: PlanStoreConfig
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    multipass_state: MultiPassStorageConfig = field(default_factory=MultiPassStorageConfig)
    driver_work_root: Path | None = None
    planning_scratch_root: Path | None = None
    result_processing_memory_budget_bytes: int = field(
        default_factory=default_result_processing_budget_bytes
    )
    configured_run_id: str | None = None
    run_root_configured: bool = False
    value_sources: Mapping[str, EffectiveValueSource] = field(default_factory=dict)
    multipass_schedule: str = "dataset"
    max_failed_episode_ratio: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_failed_episode_ratio",
            normalize_failed_episode_ratio(self.max_failed_episode_ratio),
        )
        validate_multipass_schedule(self.multipass_schedule)
        if not isinstance(self.multipass_state, MultiPassStorageConfig):
            raise ConfigurationError("multipass_state must be a MultiPassStorageConfig")
        if (
            type(self.result_processing_memory_budget_bytes) is not int
            or self.result_processing_memory_budget_bytes <= 0
        ):
            raise ValueError("result_processing_memory_budget_bytes must be a positive integer")
        if not math.isfinite(self.status_refresh_seconds) or self.status_refresh_seconds < 0:
            raise ValueError("status_refresh_seconds must be finite and non-negative")
        root = self.run_root.expanduser().resolve()
        object.__setattr__(self, "run_root", root)
        object.__setattr__(
            self,
            "driver_work_root",
            (self.driver_work_root or root).expanduser().resolve(strict=False),
        )
        object.__setattr__(
            self,
            "planning_scratch_root",
            (self.planning_scratch_root or self.plan_store.path).expanduser().resolve(strict=False),
        )
        object.__setattr__(self, "value_sources", MappingProxyType(dict(self.value_sources)))

    def bind(
        self,
        run_id: str | None,
        *,
        generate: bool,
    ) -> RuntimeContext:
        effective_run_id, run_id_source = _resolve_run_id(
            run_id,
            configured=self.configured_run_id,
            generate=generate,
        )
        layout = RunLayout(self.run_root, effective_run_id)
        layout.validate_legacy_layout()
        return RuntimeContext(
            plan=self,
            run_id=effective_run_id,
            layout=layout,
            run_id_source=run_id_source,
        )

    @property
    def effective_driver_work_root(self) -> Path:
        return self.driver_work_root or self.run_root

    @property
    def effective_planning_scratch_root(self) -> Path:
        return self.planning_scratch_root or self.plan_store.path

    def to_dict(self) -> dict[str, object]:
        """Return a credential-free effective plan suitable for evidence/debug output."""

        checkpoint = {
            "path": None if self.checkpoint.path is None else str(self.checkpoint.path),
            "result_protocol": self.checkpoint.result_protocol,
            "lmdb_map_size_bytes": self.checkpoint.lmdb_map_size_bytes,
        }
        return {
            **(
                {"max_failed_episode_ratio": self.max_failed_episode_ratio}
                if self.max_failed_episode_ratio is not None
                else {}
            ),
            "result_processing_memory_budget_bytes": self.result_processing_memory_budget_bytes,
            "run_root": str(self.run_root),
            "driver_work_root": str(self.driver_work_root),
            "planning_scratch_root": str(self.planning_scratch_root),
            "run_root_configured": self.run_root_configured,
            "configured_run_id": self.configured_run_id,
            "plan_store": self.plan_store.to_dict(),
            "checkpoint": checkpoint,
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
            "multipass_state": self.multipass_state.to_dict(),
            **(
                {"multipass_schedule": self.multipass_schedule}
                if self.multipass_schedule != "dataset"
                else {}
            ),
            "status_refresh_seconds": self.status_refresh_seconds,
            "value_sources": {
                name: provenance.to_dict()
                for name, provenance in sorted(self.value_sources.items())
            },
        }


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Run-bound effective context consumed by core execution code."""

    plan: RuntimePlan
    run_id: str
    layout: RunLayout
    run_id_source: EffectiveValueSource

    @property
    def checkpoint(self) -> CheckpointConfig:
        return self.plan.checkpoint

    @property
    def evidence(self) -> EvidenceConfig:
        return self.plan.evidence

    @property
    def metrics(self) -> MetricsConfig:
        return self.plan.metrics

    @property
    def status_refresh_seconds(self) -> float:
        return self.plan.status_refresh_seconds

    @property
    def value_sources(self) -> Mapping[str, EffectiveValueSource]:
        values = dict(self.plan.value_sources)
        values["run_id"] = self.run_id_source
        return MappingProxyType(values)

    def persist_effective_plan(
        self,
        *,
        storage_plan: StoragePlan | None = None,
        output_plan: ResolvedOutputPlan | None = None,
    ) -> Path:
        """Atomically persist the immutable secret-free effective plan."""

        target = self.layout.effective_plan_file
        target.parent.mkdir(parents=True, exist_ok=True)
        effective_storage_plan = storage_plan
        payload = {
            "schema_version": "2",
            "contract_versions": deployment_contract_versions(
                budget_enabled=self.plan.max_failed_episode_ratio is not None
            ),
            "run_id": self.run_id,
            "relative_run_key": self.layout.relative_run_key.as_posix(),
            "plan": self.plan.to_dict(),
            "storage_plan": (
                None if effective_storage_plan is None else effective_storage_plan.to_dict()
            ),
            "resolved_output_plan": None if output_plan is None else output_plan.to_dict(),
            "effective_value_sources": {
                name: provenance.to_dict()
                for name, provenance in sorted(self.value_sources.items())
            },
        }
        if target.exists():
            existing = _load_effective_plan(target)
            if existing == payload:
                return target
            previous_plan = existing.get("plan")
            existing["contract_versions"] = effective_contract_versions(
                existing.get("contract_versions"), previous_plan
            )
            if (
                existing.get("schema_version") != "2"
                or not isinstance(previous_plan, dict)
                or existing["contract_versions"]
                != deployment_contract_versions(
                    budget_enabled=previous_plan.get("max_failed_episode_ratio") is not None
                )
            ):
                raise ConfigurationError("old Run contract is unsupported; start a new Execution")
            if _recovery_plan_identity(existing) == _recovery_plan_identity(payload):
                return target
            differences = _describe_effective_plan_differences(existing, payload)
            raise ConfigurationError(
                f"effective plan at {target} is immutable and differs from this invocation: "
                f"{differences}"
            )
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(
                    payload,
                    stream,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


class RuntimeContextCompiler:
    """Interpret raw process/deployment bindings exactly once."""

    def __init__(
        self,
        environment: Mapping[str, str],
        *,
        overrides: RuntimeOverrides | None = None,
        default_root: str | Path | None = None,
    ) -> None:
        self._environment = dict(environment)
        self._overrides = overrides or RuntimeOverrides()
        self._default_root = Path.cwd() if default_root is None else Path(default_root)

    @classmethod
    def from_process_environment(
        cls,
        *,
        overrides: RuntimeOverrides | None = None,
        default_root: str | Path | None = None,
    ) -> RuntimeContextCompiler:
        return cls(os.environ, overrides=overrides, default_root=default_root)

    def compile(self) -> RuntimePlan:
        raw_environment_root = self._environment.get("EC_RUN_DIR")
        raw_root = self._overrides.run_root
        run_root_source = "override"
        if raw_root is None:
            raw_root = raw_environment_root
            run_root_source = "environment"
        if raw_root is None:
            raw_root = self._default_root
            run_root_source = "default"
        if isinstance(raw_root, str) and not raw_root.strip():
            raise ConfigurationError("EC_RUN_DIR must not be empty")
        try:
            run_root = normalize_local_checkpoint_path(raw_root).expanduser().resolve()
        except ValueError as error:
            raise ConfigurationError("run control root must be a local or POSIX path") from error

        checkpoint = compile_checkpoint_config(
            self._environment,
            path_override=self._overrides.checkpoint_path,
        )
        status_refresh_seconds = _parse_non_negative_float(
            self._environment.get("EC_STATUS_REFRESH_SECONDS", "15.0"),
            "EC_STATUS_REFRESH_SECONDS",
        )
        configured_run_id = self._environment.get("EC_JOB_ID")
        if configured_run_id is not None and not configured_run_id.strip():
            raise ConfigurationError("EC_JOB_ID must not be empty")
        return RuntimePlan(
            run_root=run_root,
            checkpoint=checkpoint,
            evidence=EvidenceConfig.from_environment(self._environment),
            status_refresh_seconds=status_refresh_seconds,
            plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, run_root / "plans", 1),
            metrics=MetricsConfig(),
            multipass_state=MultiPassStorageConfig.from_environment(self._environment),
            configured_run_id=configured_run_id,
            run_root_configured=(
                raw_environment_root is not None or self._overrides.run_root is not None
            ),
            value_sources=self._compile_value_sources(
                run_root_source=run_root_source,
                configured_run_id=configured_run_id,
            ),
        )

    def _compile_value_sources(
        self,
        *,
        run_root_source: str,
        configured_run_id: str | None,
    ) -> Mapping[str, EffectiveValueSource]:
        checkpoint_path_source = (
            "override"
            if self._overrides.checkpoint_path is not None
            else "environment"
            if "EC_CHECKPOINT_DIR" in self._environment
            else "default"
        )
        values = {
            "run_root": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source=run_root_source,
                overridden=(
                    self._overrides.run_root is not None and "EC_RUN_DIR" in self._environment
                ),
            ),
            "run_root_configured": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="derived",
            ),
            "configured_run_id": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="environment" if configured_run_id is not None else "default",
            ),
            "run_id": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="environment" if configured_run_id is not None else "caller_or_generated",
            ),
            "status_refresh_seconds": _environment_or_default_source(
                self._environment,
                "EC_STATUS_REFRESH_SECONDS",
                owner=_RUNTIME_SOURCE_OWNER,
            ),
            "plan_store.scope": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="derived",
            ),
            "plan_store.path": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="derived",
            ),
            "driver_work_root": EffectiveValueSource(_RUNTIME_SOURCE_OWNER, "derived"),
            "planning_scratch_root": EffectiveValueSource(_RUNTIME_SOURCE_OWNER, "derived"),
            "plan_store.plan_memory_budget_bytes": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="default",
            ),
            "plan_store.schema_version": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="contract",
            ),
            "plan_store.contract_digest": EffectiveValueSource(
                owner=_RUNTIME_SOURCE_OWNER,
                source="contract",
            ),
            "checkpoint.path": EffectiveValueSource(
                owner=_CHECKPOINT_SOURCE_OWNER,
                source=checkpoint_path_source,
                overridden=(
                    self._overrides.checkpoint_path is not None
                    and "EC_CHECKPOINT_DIR" in self._environment
                ),
            ),
            "checkpoint.lmdb_map_size_bytes": _environment_or_default_source(
                self._environment,
                "EC_CHECKPOINT_LMDB_MAP_SIZE_BYTES",
                owner=_CHECKPOINT_SOURCE_OWNER,
            ),
        }
        evidence_inputs = {
            "evidence.enabled": EC_EVIDENCE_ENABLED,
            "evidence.sample_interval_seconds": EC_EVIDENCE_SAMPLE_SECONDS,
            "evidence.post_event_window_seconds": EC_EVIDENCE_POST_WINDOW_SECONDS,
            "evidence.ring_slots": EC_EVIDENCE_RING_SLOTS,
            "evidence.slot_bytes": EC_EVIDENCE_SLOT_BYTES,
            "evidence.max_incidents": EC_EVIDENCE_MAX_INCIDENTS,
            "evidence.max_episode_samples": EC_EVIDENCE_EPISODE_SAMPLES,
        }
        values.update(
            {
                field_name: _environment_or_default_source(
                    self._environment,
                    input_name,
                    owner=_EVIDENCE_SOURCE_OWNER,
                )
                for field_name, input_name in evidence_inputs.items()
            }
        )
        values.update(
            {
                f"multipass_state.{name}": _environment_or_default_source(
                    self._environment,
                    environment_name,
                    owner=_RUNTIME_SOURCE_OWNER,
                )
                for name, environment_name in MULTIPASS_STORAGE_ENVIRONMENT.items()
            }
        )
        values.update(
            {
                field_name: EffectiveValueSource(
                    owner=_METRICS_SOURCE_OWNER,
                    source="default",
                )
                for field_name in (
                    "metrics.enabled",
                    "metrics.prometheus.bind_host",
                    "metrics.prometheus.port",
                    "metrics.prometheus.terminal_ttl_seconds",
                    "metrics.prometheus.max_terminal_runs",
                )
            }
        )
        return values


def compile_runtime_plan(
    environment: Mapping[str, str] | None = None,
    *,
    overrides: RuntimeOverrides | None = None,
    default_root: str | Path | None = None,
) -> RuntimePlan:
    """Compatibility adapter for Python callers and entrypoints."""

    compiler = (
        RuntimeContextCompiler.from_process_environment(
            overrides=overrides,
            default_root=default_root,
        )
        if environment is None
        else RuntimeContextCompiler(
            environment,
            overrides=overrides,
            default_root=default_root,
        )
    )
    return compiler.compile()


def _resolve_run_id(
    run_id: str | None,
    *,
    configured: str | None,
    generate: bool,
) -> tuple[str, EffectiveValueSource]:
    if run_id is not None:
        if not run_id.strip():
            raise ConfigurationError("run_id must not be empty")
        return run_id, EffectiveValueSource(
            owner=_RUNTIME_SOURCE_OWNER,
            source="caller",
            overridden=configured is not None,
        )
    if configured is not None:
        return configured, EffectiveValueSource(
            owner=_RUNTIME_SOURCE_OWNER,
            source="environment",
        )
    if not generate:
        raise ConfigurationError("GovernanceSidecarWriter requires an explicit run_id or EC_JOB_ID")
    return uuid.uuid4().hex, EffectiveValueSource(
        owner=_RUNTIME_SOURCE_OWNER,
        source="generated",
    )


def _environment_or_default_source(
    environment: Mapping[str, str],
    input_name: str,
    *,
    owner: str,
) -> EffectiveValueSource:
    configured = input_name in environment
    return EffectiveValueSource(
        owner=owner,
        source="environment" if configured else "default",
    )


def _load_effective_plan(target: Path) -> dict[str, object]:
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"invalid existing effective plan at {target}") from error
    if not isinstance(payload, dict):
        raise ConfigurationError(f"invalid existing effective plan at {target}")
    return payload


def _recovery_plan_identity(payload: Mapping[str, object]) -> dict[str, object]:
    """Compare committed identities while ignoring compatible attempt settings.

    The run_id value itself is compared directly; how it was supplied
    (generated, caller, or environment) must not block a legitimate resume.
    """

    normalized = _without_evidence_only_implementation_versions(payload)
    plan = normalized.get("plan")
    if isinstance(plan, dict):
        defaults = MultiPassStorageConfig().to_dict()
        if plan.get("multipass_state", defaults) == defaults:
            plan.pop("multipass_state", None)
            for provenance in (
                plan.get("value_sources"),
                normalized.get("effective_value_sources"),
            ):
                if isinstance(provenance, dict):
                    for name in MULTIPASS_STORAGE_ENVIRONMENT:
                        provenance.pop(f"multipass_state.{name}", None)
        for key in (
            "evidence",
            "metrics",
            "status_refresh_seconds",
            "result_processing_memory_budget_bytes",
            "multipass_schedule",
        ):
            plan.pop(key, None)
        checkpoint = plan.get("checkpoint")
        if isinstance(checkpoint, dict):
            checkpoint.pop("lmdb_map_size_bytes", None)
        plan_store = plan.get("plan_store")
        if isinstance(plan_store, dict):
            plan_store.pop("plan_memory_budget_bytes", None)
        _remove_mutable_value_sources(plan.get("value_sources"))
    storage_plan = normalized.get("storage_plan")
    if isinstance(storage_plan, dict):
        storage_plan.pop("profile_fingerprint", None)
        profile = storage_plan.get("profile")
        if isinstance(profile, dict):
            profile.pop("transfer", None)
            cache = profile.get("cache")
            if isinstance(cache, dict):
                cache.pop("mode", None)
                cache.pop("delete_concurrency", None)
            catalog = profile.get("catalog")
            if isinstance(catalog, dict):
                catalog.pop("max_bytes", None)
    output_plan = normalized.get("resolved_output_plan")
    if isinstance(output_plan, dict):
        datasets = output_plan.get("datasets")
        if isinstance(datasets, list):
            for dataset in datasets:
                if isinstance(dataset, dict):
                    cache = dataset.get("cache")
                    if isinstance(cache, dict):
                        binding = cache.get("binding")
                        if isinstance(binding, dict):
                            binding.pop("lifecycle", None)
    sources = normalized.get("effective_value_sources")
    if isinstance(sources, dict):
        sources.pop("run_id", None)
    _remove_mutable_value_sources(sources)
    return normalized


def _remove_mutable_value_sources(sources: object) -> None:
    if not isinstance(sources, dict):
        return
    prefixes = (
        "multipass_schedule",
        "evidence.",
        "metrics.",
        "status_refresh_seconds",
        "result_processing_memory_budget_bytes",
        "checkpoint.lmdb_map_size_bytes",
        "plan_store.plan_memory_budget_bytes",
    )
    for key in tuple(sources):
        if isinstance(key, str) and key.startswith(prefixes):
            sources.pop(key, None)


def _without_evidence_only_implementation_versions(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Compare recovery identity while ignoring package and renewed receipt evidence."""

    normalized = cast(
        dict[str, object],
        json.loads(json.dumps(payload, sort_keys=True, default=str)),
    )
    storage_plan = normalized.get("storage_plan")
    if isinstance(storage_plan, dict):
        profile = storage_plan.get("profile")
        if isinstance(profile, dict):
            profile_stores = profile.get("stores")
            if isinstance(profile_stores, dict):
                for configured in profile_stores.values():
                    if isinstance(configured, dict):
                        configured.pop("qualification", None)
        stores = storage_plan.get("stores")
        if isinstance(stores, dict):
            for descriptor in stores.values():
                if isinstance(descriptor, dict):
                    descriptor.pop("implementation_version", None)
    return normalized


def _describe_effective_plan_differences(
    existing: Mapping[str, object],
    requested: Mapping[str, object],
    *,
    limit: int = 8,
) -> str:
    differences: list[str] = []

    def visit(path: str, left: object, right: object) -> None:
        if len(differences) >= limit or left == right:
            return
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            for key in sorted(set(left) | set(right), key=str):
                child = f"{path}.{key}" if path else str(key)
                if key not in left:
                    differences.append(f"{child} added={_short_json(right[key])}")
                elif key not in right:
                    differences.append(f"{child} removed (existing={_short_json(left[key])})")
                else:
                    visit(child, left[key], right[key])
                if len(differences) >= limit:
                    return
            return
        differences.append(f"{path}: existing={_short_json(left)}, requested={_short_json(right)}")

    visit("", existing, requested)
    suffix = "; ..." if len(differences) >= limit else ""
    return "; ".join(differences) + suffix


def _short_json(value: object, *, limit: int = 160) -> str:
    rendered = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return rendered if len(rendered) <= limit else rendered[: limit - 3] + "..."


def _parse_non_negative_float(value: str, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be finite and non-negative") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise ConfigurationError(f"{name} must be finite and non-negative")
    return parsed
