"""Compact, versioned identities and terminal summaries for Run evidence."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import cast

RUN_EVIDENCE_MANIFEST_SCHEMA_VERSION = "run-evidence-manifest/v1"
RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION = "run-evidence-summary/v2"
RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION = "run-evidence-summary/v1"
STORAGE_QUALIFICATION_EVIDENCE_SCHEMA_VERSION = "storage-qualification/v1"
MAX_IDENTITY_TEXT_CHARS = 2048
MAX_DIGEST_EXCLUSIONS = 64
MAX_EXECUTION_CONDITION_DIGESTS = 256
MAX_PLAN_STAGES = 512
MAX_MISSING_IDENTITY_ITEMS = 64
MAX_SUMMARY_STAGES = MAX_PLAN_STAGES + 1
MAX_RESOURCE_HIGH_WATERMARKS = 64
_SHA256_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")


@dataclass(frozen=True, slots=True)
class RuntimeCodeIdentity:
    package_version: str
    git_commit: str | None
    git_dirty: bool | None
    runtime_code_digest: str
    digest_algorithm: str
    digest_exclusions: tuple[str, ...] = ()
    image_digest: str | None = None
    dependency_digest: str | None = None

    def __post_init__(self) -> None:
        _text(self.package_version, "package_version")
        _optional_text(self.git_commit, "git_commit")
        if self.git_dirty is not None and not isinstance(self.git_dirty, bool):
            raise TypeError("git_dirty must be a boolean or null")
        _sha256(self.runtime_code_digest, "runtime_code_digest")
        _text(self.digest_algorithm, "digest_algorithm")
        _bounded_strings(self.digest_exclusions, "digest_exclusions", MAX_DIGEST_EXCLUSIONS)
        _optional_digest(self.image_digest, "image_digest")
        _optional_digest(self.dependency_digest, "dependency_digest")

    def to_dict(self) -> dict[str, object]:
        return {
            "package_version": self.package_version,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "runtime_code_digest": self.runtime_code_digest,
            "digest_algorithm": self.digest_algorithm,
            "digest_exclusions": list(self.digest_exclusions),
            "image_digest": self.image_digest,
            "dependency_digest": self.dependency_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RuntimeCodeIdentity:
        _exact(raw, set(_RUNTIME_CODE_FIELDS), "runtime code identity")
        return cls(
            package_version=_required_string(raw, "package_version"),
            git_commit=_optional_string(raw.get("git_commit"), "git_commit"),
            git_dirty=_optional_bool(raw.get("git_dirty"), "git_dirty"),
            runtime_code_digest=_required_string(raw, "runtime_code_digest"),
            digest_algorithm=_required_string(raw, "digest_algorithm"),
            digest_exclusions=_string_tuple(raw.get("digest_exclusions"), "digest_exclusions"),
            image_digest=_optional_string(raw.get("image_digest"), "image_digest"),
            dependency_digest=_optional_string(raw.get("dependency_digest"), "dependency_digest"),
        )


_RUNTIME_CODE_FIELDS = (
    "package_version",
    "git_commit",
    "git_dirty",
    "runtime_code_digest",
    "digest_algorithm",
    "digest_exclusions",
    "image_digest",
    "dependency_digest",
)


@dataclass(frozen=True, slots=True)
class StageIdentity:
    index: int
    name: str
    role: str
    component_kind: str
    component_name: str
    component_implementation: str
    configuration_digest: str
    cpus: float
    gpus: float
    max_task_memory_gb: float | None
    batch_size: int
    resumable: bool
    deterministic: bool
    idempotent: bool
    allows_retry: bool
    allows_task_skip: bool

    def __post_init__(self) -> None:
        _non_negative_int(self.index, "index")
        for name, value in (
            ("name", self.name),
            ("role", self.role),
            ("component_kind", self.component_kind),
            ("component_name", self.component_name),
            ("component_implementation", self.component_implementation),
        ):
            _text(value, name)
        _sha256(self.configuration_digest, "configuration_digest")
        _non_negative_number(self.cpus, "cpus")
        _non_negative_number(self.gpus, "gpus")
        if self.max_task_memory_gb is not None:
            _positive_number(self.max_task_memory_gb, "max_task_memory_gb")
        _positive_int(self.batch_size, "batch_size")
        boolean_fields: tuple[tuple[str, bool], ...] = (
            ("resumable", self.resumable),
            ("deterministic", self.deterministic),
            ("idempotent", self.idempotent),
            ("allows_retry", self.allows_retry),
            ("allows_task_skip", self.allows_task_skip),
        )
        for boolean_name, boolean_value in boolean_fields:
            if not isinstance(boolean_value, bool):
                raise TypeError(f"{boolean_name} must be a boolean")

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _STAGE_IDENTITY_FIELDS}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> StageIdentity:
        _exact(raw, set(_STAGE_IDENTITY_FIELDS), "stage identity")
        return cls(
            index=_required_int(raw, "index"),
            name=_required_string(raw, "name"),
            role=_required_string(raw, "role"),
            component_kind=_required_string(raw, "component_kind"),
            component_name=_required_string(raw, "component_name"),
            component_implementation=_required_string(raw, "component_implementation"),
            configuration_digest=_required_string(raw, "configuration_digest"),
            cpus=_required_number(raw, "cpus"),
            gpus=_required_number(raw, "gpus"),
            max_task_memory_gb=_optional_number(
                raw.get("max_task_memory_gb"), "max_task_memory_gb"
            ),
            batch_size=_required_int(raw, "batch_size"),
            resumable=_required_bool(raw, "resumable"),
            deterministic=_required_bool(raw, "deterministic"),
            idempotent=_required_bool(raw, "idempotent"),
            allows_retry=_required_bool(raw, "allows_retry"),
            allows_task_skip=_required_bool(raw, "allows_task_skip"),
        )


_STAGE_IDENTITY_FIELDS = (
    "index",
    "name",
    "role",
    "component_kind",
    "component_name",
    "component_implementation",
    "configuration_digest",
    "cpus",
    "gpus",
    "max_task_memory_gb",
    "batch_size",
    "resumable",
    "deterministic",
    "idempotent",
    "allows_retry",
    "allows_task_skip",
)


@dataclass(frozen=True, slots=True)
class PlanIdentity:
    recipe_fingerprint: str
    execution_plan_digest: str
    physical_plan_digest: str
    stages: tuple[StageIdentity, ...]
    execution_condition_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _sha256(self.recipe_fingerprint, "recipe_fingerprint")
        _sha256(self.execution_plan_digest, "execution_plan_digest")
        _sha256(self.physical_plan_digest, "physical_plan_digest")
        if not self.stages or len(self.stages) > MAX_PLAN_STAGES:
            raise ValueError(f"stages must contain 1..{MAX_PLAN_STAGES} entries")
        if any(not isinstance(stage, StageIdentity) for stage in self.stages):
            raise TypeError("stages must contain StageIdentity values")
        indexes = [stage.index for stage in self.stages]
        if indexes != list(range(len(indexes))):
            raise ValueError("stage indexes must be contiguous")
        _bounded_strings(
            self.execution_condition_digests,
            "execution_condition_digests",
            MAX_EXECUTION_CONDITION_DIGESTS,
        )
        for digest in self.execution_condition_digests:
            _sha256(digest, "execution_condition_digest")

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_fingerprint": self.recipe_fingerprint,
            "execution_plan_digest": self.execution_plan_digest,
            "physical_plan_digest": self.physical_plan_digest,
            "stages": [stage.to_dict() for stage in self.stages],
            "execution_condition_digests": list(self.execution_condition_digests),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> PlanIdentity:
        _exact(
            raw,
            {
                "recipe_fingerprint",
                "execution_plan_digest",
                "physical_plan_digest",
                "stages",
                "execution_condition_digests",
            },
            "plan identity",
        )
        stages_raw = _mapping_list(raw.get("stages"), "stages")
        return cls(
            recipe_fingerprint=_required_string(raw, "recipe_fingerprint"),
            execution_plan_digest=_required_string(raw, "execution_plan_digest"),
            physical_plan_digest=_required_string(raw, "physical_plan_digest"),
            stages=tuple(StageIdentity.from_dict(item) for item in stages_raw),
            execution_condition_digests=_string_tuple(
                raw.get("execution_condition_digests"), "execution_condition_digests"
            ),
        )


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    dataset_id: str
    dataset_uri: str
    format_name: str
    source_enumeration_digest: str
    episode_count: int | None
    source_ref_schema: str
    artifact_checksum: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("dataset_id", self.dataset_id),
            ("dataset_uri", self.dataset_uri),
            ("format_name", self.format_name),
            ("source_ref_schema", self.source_ref_schema),
        ):
            _text(value, name)
        _sha256(self.source_enumeration_digest, "source_enumeration_digest")
        if self.episode_count is not None:
            _non_negative_int(self.episode_count, "episode_count")
        _optional_digest(self.artifact_checksum, "artifact_checksum")

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _DATASET_IDENTITY_FIELDS}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DatasetIdentity:
        _exact(raw, set(_DATASET_IDENTITY_FIELDS), "dataset identity")
        return cls(
            dataset_id=_required_string(raw, "dataset_id"),
            dataset_uri=_required_string(raw, "dataset_uri"),
            format_name=_required_string(raw, "format_name"),
            source_enumeration_digest=_required_string(raw, "source_enumeration_digest"),
            episode_count=_optional_int(raw.get("episode_count"), "episode_count"),
            source_ref_schema=_required_string(raw, "source_ref_schema"),
            artifact_checksum=_optional_string(raw.get("artifact_checksum"), "artifact_checksum"),
        )


_DATASET_IDENTITY_FIELDS = (
    "dataset_id",
    "dataset_uri",
    "format_name",
    "source_enumeration_digest",
    "episode_count",
    "source_ref_schema",
    "artifact_checksum",
)


@dataclass(frozen=True, slots=True)
class DeploymentIdentity:
    backend: str
    deployment_profile_digest: str
    python_version: str
    ray_version: str | None
    platform: str
    architecture: str
    cpu_count: float | None
    gpu_count: float | None
    memory_limit_bytes: int | None
    object_store_memory_bytes: int | None

    def __post_init__(self) -> None:
        for name, value in (
            ("backend", self.backend),
            ("python_version", self.python_version),
            ("platform", self.platform),
            ("architecture", self.architecture),
        ):
            _text(value, name)
        _sha256(self.deployment_profile_digest, "deployment_profile_digest")
        _optional_text(self.ray_version, "ray_version")
        optional_counts: tuple[tuple[str, float | None], ...] = (
            ("cpu_count", self.cpu_count),
            ("gpu_count", self.gpu_count),
        )
        for count_name, count_value in optional_counts:
            if count_value is not None:
                _non_negative_number(count_value, count_name)
        optional_byte_counts: tuple[tuple[str, int | None], ...] = (
            ("memory_limit_bytes", self.memory_limit_bytes),
            ("object_store_memory_bytes", self.object_store_memory_bytes),
        )
        for byte_count_name, byte_count_value in optional_byte_counts:
            if byte_count_value is not None:
                _non_negative_int(byte_count_value, byte_count_name)

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _DEPLOYMENT_FIELDS}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DeploymentIdentity:
        _exact(raw, set(_DEPLOYMENT_FIELDS), "deployment identity")
        return cls(
            backend=_required_string(raw, "backend"),
            deployment_profile_digest=_required_string(raw, "deployment_profile_digest"),
            python_version=_required_string(raw, "python_version"),
            ray_version=_optional_string(raw.get("ray_version"), "ray_version"),
            platform=_required_string(raw, "platform"),
            architecture=_required_string(raw, "architecture"),
            cpu_count=_optional_number(raw.get("cpu_count"), "cpu_count"),
            gpu_count=_optional_number(raw.get("gpu_count"), "gpu_count"),
            memory_limit_bytes=_optional_int(raw.get("memory_limit_bytes"), "memory_limit_bytes"),
            object_store_memory_bytes=_optional_int(
                raw.get("object_store_memory_bytes"), "object_store_memory_bytes"
            ),
        )


_DEPLOYMENT_FIELDS = (
    "backend",
    "deployment_profile_digest",
    "python_version",
    "ray_version",
    "platform",
    "architecture",
    "cpu_count",
    "gpu_count",
    "memory_limit_bytes",
    "object_store_memory_bytes",
)


@dataclass(frozen=True, slots=True)
class RunEvidenceManifest:
    run_id: str
    started_at: str
    code: RuntimeCodeIdentity
    plan: PlanIdentity
    datasets: tuple[DatasetIdentity, ...]
    deployment: DeploymentIdentity
    missing: tuple[str, ...] = ()
    schema_version: str = RUN_EVIDENCE_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RUN_EVIDENCE_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported run evidence manifest schema: {self.schema_version!r}")
        _text(self.run_id, "run_id")
        _timestamp(self.started_at, "started_at")
        if not isinstance(self.code, RuntimeCodeIdentity):
            raise TypeError("code must be a RuntimeCodeIdentity")
        if not isinstance(self.plan, PlanIdentity):
            raise TypeError("plan must be a PlanIdentity")
        if not self.datasets:
            raise ValueError("datasets must contain at least one entry")
        if any(not isinstance(dataset, DatasetIdentity) for dataset in self.datasets):
            raise TypeError("datasets must contain DatasetIdentity values")
        ids = [dataset.dataset_id for dataset in self.datasets]
        if len(ids) != len(set(ids)):
            raise ValueError("dataset IDs must be unique")
        if not isinstance(self.deployment, DeploymentIdentity):
            raise TypeError("deployment must be a DeploymentIdentity")
        _bounded_strings(self.missing, "missing", MAX_MISSING_IDENTITY_ITEMS)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "code": self.code.to_dict(),
            "plan": self.plan.to_dict(),
            "datasets": [dataset.to_dict() for dataset in self.datasets],
            "deployment": self.deployment.to_dict(),
            "missing": list(self.missing),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunEvidenceManifest:
        _exact(
            raw,
            {
                "schema_version",
                "run_id",
                "started_at",
                "code",
                "plan",
                "datasets",
                "deployment",
                "missing",
            },
            "run evidence manifest",
        )
        schema = _required_string(raw, "schema_version")
        if schema != RUN_EVIDENCE_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported run evidence manifest schema: {schema!r}")
        return cls(
            schema_version=schema,
            run_id=_required_string(raw, "run_id"),
            started_at=_required_string(raw, "started_at"),
            code=RuntimeCodeIdentity.from_dict(_mapping(raw.get("code"), "code")),
            plan=PlanIdentity.from_dict(_mapping(raw.get("plan"), "plan")),
            datasets=tuple(
                DatasetIdentity.from_dict(item)
                for item in _mapping_list(raw.get("datasets"), "datasets")
            ),
            deployment=DeploymentIdentity.from_dict(_mapping(raw.get("deployment"), "deployment")),
            missing=_string_tuple(raw.get("missing"), "missing"),
        )


@dataclass(frozen=True, slots=True)
class StageRunSummary:
    stage_name: str
    input_count: int | None
    output_count: int | None
    processed_count: int | None
    failed_count: int | None
    skipped_count: int | None
    retry_count: int | None
    wall_time_seconds: float | None
    throughput_per_second: float | None
    effective_parallelism_high_watermark: int | None
    in_flight_high_watermark: int | None
    physical_group_names: tuple[str, ...] = ()
    flow_generations: tuple[int, ...] = ()
    batch_count: int | None = None
    attempt_count: int | None = None
    service_duration_count: int | None = None
    service_duration_seconds: float | None = None
    batch_duration_count: int | None = None
    batch_duration_seconds: float | None = None
    retry_backoff_seconds: float | None = None
    active_started_at: str | None = None
    active_finished_at: str | None = None
    metrics_complete: bool | None = None
    missing_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.stage_name, "stage_name")
        for name in (
            "input_count",
            "output_count",
            "processed_count",
            "failed_count",
            "skipped_count",
            "retry_count",
        ):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        if self.wall_time_seconds is not None:
            _non_negative_number(self.wall_time_seconds, "wall_time_seconds")
        if self.throughput_per_second is not None:
            _non_negative_number(self.throughput_per_second, "throughput_per_second")
        for name in ("effective_parallelism_high_watermark", "in_flight_high_watermark"):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        _bounded_strings(self.physical_group_names, "physical_group_names", 64)
        if tuple(sorted(self.flow_generations)) != self.flow_generations:
            raise ValueError("flow_generations must be sorted")
        for value in self.flow_generations:
            _non_negative_int(value, "flow_generations")
        for name in (
            "batch_count",
            "attempt_count",
            "service_duration_count",
            "batch_duration_count",
        ):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        for name in (
            "service_duration_seconds",
            "batch_duration_seconds",
            "retry_backoff_seconds",
        ):
            value = getattr(self, name)
            if value is not None:
                _non_negative_number(value, name)
        for name in ("active_started_at", "active_finished_at"):
            value = getattr(self, name)
            if value is not None:
                _timestamp(value, name)
        if self.metrics_complete is not None and not isinstance(self.metrics_complete, bool):
            raise TypeError("metrics_complete must be a boolean or null")
        _bounded_strings(self.missing_reasons, "missing_reasons", 64)

    def to_dict(
        self,
        *,
        schema_version: str = RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION,
    ) -> dict[str, object]:
        fields = (
            _STAGE_SUMMARY_V1_FIELDS
            if schema_version == RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION
            else _STAGE_SUMMARY_FIELDS
        )
        return {
            name: (list(value) if isinstance(value := getattr(self, name), tuple) else value)
            for name in fields
        }

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, object],
        *,
        schema_version: str = RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION,
    ) -> StageRunSummary:
        fields = (
            _STAGE_SUMMARY_V1_FIELDS
            if schema_version == RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION
            else _STAGE_SUMMARY_FIELDS
        )
        _exact(raw, set(fields), "stage run summary")
        return cls(
            stage_name=_required_string(raw, "stage_name"),
            input_count=_optional_int(raw.get("input_count"), "input_count"),
            output_count=_optional_int(raw.get("output_count"), "output_count"),
            processed_count=_optional_int(raw.get("processed_count"), "processed_count"),
            failed_count=_optional_int(raw.get("failed_count"), "failed_count"),
            skipped_count=_optional_int(raw.get("skipped_count"), "skipped_count"),
            retry_count=_optional_int(raw.get("retry_count"), "retry_count"),
            wall_time_seconds=_optional_number(raw.get("wall_time_seconds"), "wall_time_seconds"),
            throughput_per_second=_optional_number(
                raw.get("throughput_per_second"), "throughput_per_second"
            ),
            effective_parallelism_high_watermark=_optional_int(
                raw.get("effective_parallelism_high_watermark"),
                "effective_parallelism_high_watermark",
            ),
            in_flight_high_watermark=_optional_int(
                raw.get("in_flight_high_watermark"), "in_flight_high_watermark"
            ),
            physical_group_names=(
                ()
                if schema_version == RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION
                else _string_tuple(raw.get("physical_group_names"), "physical_group_names")
            ),
            flow_generations=(
                ()
                if schema_version == RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION
                else _int_tuple(raw.get("flow_generations"), "flow_generations")
            ),
            batch_count=_optional_int(raw.get("batch_count"), "batch_count"),
            attempt_count=_optional_int(raw.get("attempt_count"), "attempt_count"),
            service_duration_count=_optional_int(
                raw.get("service_duration_count"), "service_duration_count"
            ),
            service_duration_seconds=_optional_number(
                raw.get("service_duration_seconds"), "service_duration_seconds"
            ),
            batch_duration_count=_optional_int(
                raw.get("batch_duration_count"), "batch_duration_count"
            ),
            batch_duration_seconds=_optional_number(
                raw.get("batch_duration_seconds"), "batch_duration_seconds"
            ),
            retry_backoff_seconds=_optional_number(
                raw.get("retry_backoff_seconds"), "retry_backoff_seconds"
            ),
            active_started_at=_optional_string(raw.get("active_started_at"), "active_started_at"),
            active_finished_at=_optional_string(
                raw.get("active_finished_at"), "active_finished_at"
            ),
            metrics_complete=_optional_bool(raw.get("metrics_complete"), "metrics_complete"),
            missing_reasons=(
                ()
                if schema_version == RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION
                else _string_tuple(raw.get("missing_reasons"), "missing_reasons")
            ),
        )


_STAGE_SUMMARY_V1_FIELDS = (
    "stage_name",
    "input_count",
    "output_count",
    "processed_count",
    "failed_count",
    "skipped_count",
    "retry_count",
    "wall_time_seconds",
    "throughput_per_second",
    "effective_parallelism_high_watermark",
    "in_flight_high_watermark",
)

_STAGE_SUMMARY_FIELDS = (
    *_STAGE_SUMMARY_V1_FIELDS,
    "physical_group_names",
    "flow_generations",
    "batch_count",
    "attempt_count",
    "service_duration_count",
    "service_duration_seconds",
    "batch_duration_count",
    "batch_duration_seconds",
    "retry_backoff_seconds",
    "active_started_at",
    "active_finished_at",
    "metrics_complete",
    "missing_reasons",
)


@dataclass(frozen=True, slots=True)
class ResourceHighWatermark:
    metric: str
    value: float
    unit: str

    def __post_init__(self) -> None:
        _text(self.metric, "metric")
        _non_negative_number(self.value, "value")
        _text(self.unit, "unit")

    def to_dict(self) -> dict[str, object]:
        return {"metric": self.metric, "value": self.value, "unit": self.unit}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ResourceHighWatermark:
        _exact(raw, {"metric", "value", "unit"}, "resource high watermark")
        return cls(
            metric=_required_string(raw, "metric"),
            value=_required_number(raw, "value"),
            unit=_required_string(raw, "unit"),
        )


@dataclass(frozen=True, slots=True)
class RunEvidenceSummary:
    run_id: str
    outcome: str
    finished_at: str
    wall_time_seconds: float
    stages: tuple[StageRunSummary, ...]
    resource_high_watermarks: tuple[ResourceHighWatermark, ...] = ()
    incident_count: int = 0
    failure_signatures: tuple[str, ...] = ()
    dropped_records: int = 0
    truncated_fields: int = 0
    schema_version: str = RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version not in {
            RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION,
            RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION,
        }:
            raise ValueError(f"unsupported run evidence summary schema: {self.schema_version!r}")
        _text(self.run_id, "run_id")
        _text(self.outcome, "outcome")
        _timestamp(self.finished_at, "finished_at")
        _non_negative_number(self.wall_time_seconds, "wall_time_seconds")
        if len(self.stages) > MAX_SUMMARY_STAGES:
            raise ValueError(f"stages exceeds limit {MAX_SUMMARY_STAGES}")
        if any(not isinstance(stage, StageRunSummary) for stage in self.stages):
            raise TypeError("stages must contain StageRunSummary values")
        if len(self.resource_high_watermarks) > MAX_RESOURCE_HIGH_WATERMARKS:
            raise ValueError(
                f"resource_high_watermarks exceeds limit {MAX_RESOURCE_HIGH_WATERMARKS}"
            )
        if any(
            not isinstance(item, ResourceHighWatermark) for item in self.resource_high_watermarks
        ):
            raise TypeError("resource_high_watermarks must contain ResourceHighWatermark values")
        _non_negative_int(self.incident_count, "incident_count")
        _bounded_strings(
            self.failure_signatures,
            "failure_signatures",
            MAX_MISSING_IDENTITY_ITEMS,
        )
        _non_negative_int(self.dropped_records, "dropped_records")
        _non_negative_int(self.truncated_fields, "truncated_fields")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "outcome": self.outcome,
            "finished_at": self.finished_at,
            "wall_time_seconds": self.wall_time_seconds,
            "stages": [stage.to_dict(schema_version=self.schema_version) for stage in self.stages],
            "resource_high_watermarks": [item.to_dict() for item in self.resource_high_watermarks],
            "incident_count": self.incident_count,
            "failure_signatures": list(self.failure_signatures),
            "dropped_records": self.dropped_records,
            "truncated_fields": self.truncated_fields,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunEvidenceSummary:
        _exact(
            raw,
            {
                "schema_version",
                "run_id",
                "outcome",
                "finished_at",
                "wall_time_seconds",
                "stages",
                "resource_high_watermarks",
                "incident_count",
                "failure_signatures",
                "dropped_records",
                "truncated_fields",
            },
            "run evidence summary",
        )
        schema = _required_string(raw, "schema_version")
        if schema not in {
            RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION,
            RUN_EVIDENCE_SUMMARY_LEGACY_SCHEMA_VERSION,
        }:
            raise ValueError(f"unsupported run evidence summary schema: {schema!r}")
        return cls(
            schema_version=schema,
            run_id=_required_string(raw, "run_id"),
            outcome=_required_string(raw, "outcome"),
            finished_at=_required_string(raw, "finished_at"),
            wall_time_seconds=_required_number(raw, "wall_time_seconds"),
            stages=tuple(
                StageRunSummary.from_dict(item, schema_version=schema)
                for item in _mapping_list(raw.get("stages"), "stages")
            ),
            resource_high_watermarks=tuple(
                ResourceHighWatermark.from_dict(item)
                for item in _mapping_list(
                    raw.get("resource_high_watermarks"), "resource_high_watermarks"
                )
            ),
            incident_count=_required_int(raw, "incident_count"),
            failure_signatures=_string_tuple(raw.get("failure_signatures"), "failure_signatures"),
            dropped_records=_required_int(raw, "dropped_records"),
            truncated_fields=_required_int(raw, "truncated_fields"),
        )


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > MAX_IDENTITY_TEXT_CHARS:
        raise ValueError(f"{name} exceeds limit {MAX_IDENTITY_TEXT_CHARS}")


def _optional_text(value: object, name: str) -> None:
    if value is not None:
        _text(value, name)


def _sha256(value: object, name: str) -> None:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase sha256 digest")


def _optional_digest(value: object, name: str) -> None:
    if value is not None:
        _sha256(value, name)


def _timestamp(value: str, name: str) -> None:
    _text(value, name)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")


def _non_negative_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _positive_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _non_negative_number(value: object, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")


def _positive_number(value: object, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    _non_negative_number(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _bounded_strings(values: tuple[str, ...], name: str, maximum: int) -> None:
    if len(values) > maximum:
        raise ValueError(f"{name} exceeds limit {maximum}")
    for value in values:
        _text(value, name)
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not contain duplicates")


def _exact(raw: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(raw) - allowed)
    missing = sorted(allowed - set(raw))
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(missing)}")


def _required_string(raw: Mapping[str, object], name: str) -> str:
    value = raw[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _optional_string(value: object, name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value


def _required_int(raw: Mapping[str, object], name: str) -> int:
    value = raw[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _optional_int(value: object, name: str) -> int | None:
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        raise TypeError(f"{name} must be an integer or null")
    return value


def _required_bool(raw: Mapping[str, object], name: str) -> bool:
    value = raw[name]
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def _optional_bool(value: object, name: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean or null")
    return value


def _required_number(raw: Mapping[str, object], name: str) -> float:
    value = raw[name]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    return float(value)


def _optional_number(value: object, name: str) -> float | None:
    if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
        raise TypeError(f"{name} must be a number or null")
    return None if value is None else float(value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{name} must be a list of strings")
    return tuple(cast(list[str], value))


def _int_tuple(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise TypeError(f"{name} must be a list of integers")
    return tuple(cast(list[int], value))


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} keys must be strings")
    return cast(Mapping[str, object], value)


def _mapping_list(value: object, name: str) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return tuple(_mapping(item, name) for item in value)
