"""Backend-independent execution-plan compilation and stable snapshots."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from recipe import __version__
from recipe.common.core.contracts import canonical_text
from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.dataset_outputs import DatasetMaterializationPolicy, DatasetOutputDescriptor
from recipe.common.core.errors import ContractError, FailurePolicy
from recipe.common.core.fusion import PhysicalPlan, build_physical_plan
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.registry import ComponentKind
from recipe.common.core.stage import CompositeStage, Stage

if TYPE_CHECKING:
    from recipe.govern.spec import (
        BoundGovernComponents,
        ComponentSpec,
        ConvergeProviderSpec,
        ConvergeSpec,
        GovernSpec,
    )


@dataclass(frozen=True, slots=True)
class StageSpec:
    """Serializable execution metadata for one concrete Stage."""

    index: int
    name: str
    role: str
    component_name: str
    component_kind: str
    component_implementation: str
    stage_implementation: str
    component_parameters: dict[str, Any]
    cpus: float
    gpus: float
    gpu_memory_gb: float | None
    max_task_memory_gb: float | None
    custom_resources: tuple[tuple[str, float], ...]
    batch_size: int
    is_resumable: bool
    deterministic: bool
    idempotent: bool
    has_side_effects: bool
    allows_retry: bool
    allows_task_skip: bool
    fusion_barrier: bool
    dataset_outputs: tuple[DatasetOutputDescriptor, ...] = ()
    runtime_contract: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **(
                {"runtime_contract": self.runtime_contract}
                if self.runtime_contract is not None
                else {}
            ),
            "allows_retry": self.allows_retry,
            "allows_task_skip": self.allows_task_skip,
            "batch_size": self.batch_size,
            "component_implementation": self.component_implementation,
            "component_kind": self.component_kind,
            "component_name": self.component_name,
            "component_parameters": _copy_json_value(self.component_parameters),
            "custom_resources": dict(self.custom_resources),
            "deterministic": self.deterministic,
            "gpus": self.gpus,
            "fusion_barrier": self.fusion_barrier,
            "gpu_memory_gb": self.gpu_memory_gb,
            "has_side_effects": self.has_side_effects,
            "idempotent": self.idempotent,
            "index": self.index,
            "is_resumable": self.is_resumable,
            "max_task_memory_gb": self.max_task_memory_gb,
            "name": self.name,
            "role": self.role,
            "cpus": self.cpus,
            "stage_implementation": self.stage_implementation,
            "dataset_outputs": [item.to_dict() for item in self.dataset_outputs],
        }


@dataclass(frozen=True, slots=True)
class PipelineSegment:
    """One distributed pass in a compiled multi-pass execution plan."""

    index: int
    name: str
    pass_index: int
    stage_indexes: tuple[int, ...]
    source: Literal["reader", "ref_source"]
    sink: Literal["provider_sink", "writer"]

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("segment index must be non-negative")
        if self.pass_index <= 0:
            raise ValueError("pass index must be positive")
        if not self.name.strip():
            raise ValueError("segment name must not be empty")
        if not self.stage_indexes:
            raise ValueError("pipeline segment must contain at least one Stage")
        if any(index < 0 for index in self.stage_indexes):
            raise ValueError("segment stage indexes must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": "pipeline",
            "name": self.name,
            "pass_index": self.pass_index,
            "sink": self.sink,
            "source": self.source,
            "stage_indexes": list(self.stage_indexes),
        }


@dataclass(frozen=True, slots=True)
class ConvergeSegment:
    """One logical convergence boundary between distributed passes."""

    index: int
    name: str
    component_name: str
    component_implementation: str
    component_parameters: dict[str, Any]
    provider: ConvergeProviderSpec
    governance_outputs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("segment index must be non-negative")
        if not self.name.strip():
            raise ValueError("segment name must not be empty")
        if not self.component_name.strip():
            raise ValueError("converge component name must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_implementation": self.component_implementation,
            "component_name": self.component_name,
            "component_parameters": _copy_json_value(self.component_parameters),
            "index": self.index,
            "kind": "converge",
            "name": self.name,
            "provider": self.provider.to_dict(),
            **(
                {"governance_outputs": _copy_json_value(self.governance_outputs)}
                if self.governance_outputs
                else {}
            ),
        }


ExecutionSegment: TypeAlias = PipelineSegment | ConvergeSegment


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Frozen, backend-neutral result of Recipe compilation."""

    name: str
    schema_version: str
    stages: tuple[StageSpec, ...]
    failure_policy: FailurePolicy
    materialization_policy: DatasetMaterializationPolicy
    recipe_snapshot: dict[str, Any]
    decomposition: dict[str, tuple[str, ...]]
    segments: tuple[ExecutionSegment, ...]
    physical_plan: PhysicalPlan
    pipeline: Pipeline = field(repr=False, compare=False)
    framework_version: str = __version__
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("execution plan name must not be empty")
        if not self.stages:
            raise ContractError("execution plan must contain at least one StageSpec")
        stage_names = [stage.name for stage in self.stages]
        if len(stage_names) != len(set(stage_names)):
            raise ContractError("execution plan Stage names must be unique")
        if not self.segments:
            raise ContractError("execution plan must contain at least one segment")
        segment_indexes = [segment.index for segment in self.segments]
        if segment_indexes != list(range(len(self.segments))):
            raise ContractError("execution plan segment indexes must be contiguous")
        declared: dict[str, str] = {}
        for stage in self.stages:
            for descriptor in stage.dataset_outputs:
                owner = declared.setdefault(descriptor.key, stage.name)
                if owner != stage.name:
                    raise ContractError(
                        f"Dataset output key {descriptor.key!r} is declared by both "
                        f"Stages {owner!r} and {stage.name!r}"
                    )
        object.__setattr__(
            self,
            "fingerprint",
            canonical_digest(
                _execution_fingerprint_payload(self.to_dict(include_fingerprint=False))
            ),
        )

    def to_dict(self, *, include_fingerprint: bool = True) -> dict[str, Any]:
        """Return a canonical JSON-compatible snapshot."""

        result: dict[str, Any] = {
            "decomposition": {
                name: list(children) for name, children in sorted(self.decomposition.items())
            },
            "failure_policy": self.failure_policy.to_dict(),
            "materialization": self.materialization_policy.to_dict(),
            "framework_version": self.framework_version,
            "name": self.name,
            "recipe": _copy_json_value(self.recipe_snapshot),
            "schema_version": self.schema_version,
            "segments": [segment.to_dict() for segment in self.segments],
            "stages": [stage.to_dict() for stage in self.stages],
            "terminal_writer_stage_names": list(self.terminal_writer_stage_names),
        }
        if include_fingerprint:
            result["fingerprint"] = self.fingerprint
        result["physical_plan"] = self.physical_plan.to_dict()
        return result

    def to_json(self) -> str:
        return canonical_text(self.to_dict())

    @property
    def is_multi_pass(self) -> bool:
        return any(isinstance(segment, ConvergeSegment) for segment in self.segments)

    @property
    def dataset_output_descriptors(self) -> tuple[tuple[StageSpec, DatasetOutputDescriptor], ...]:
        """Return frozen Stage ownership for every standard Dataset output."""

        return tuple(
            (stage, descriptor) for stage in self.stages for descriptor in stage.dataset_outputs
        )

    @property
    def terminal_writer_stage_names(self) -> tuple[str, ...]:
        """Return the compiled Writer stages that form the durable output barrier."""

        terminal_indexes = {
            stage_index
            for segment in self.segments
            if isinstance(segment, PipelineSegment) and segment.sink == "writer"
            for stage_index in segment.stage_indexes
        }
        return tuple(
            stage.name
            for stage in self.stages
            if stage.index in terminal_indexes and stage.component_kind == "writer"
        )

    def describe(self) -> str:
        """Render a compact plan suitable for CLI preflight output."""

        lines = [
            f"ExecutionPlan {self.name} ({self.fingerprint[:12]})",
            f"failure_policy={json.dumps(self.failure_policy.to_dict(), sort_keys=True)}",
            "segments="
            f"{len(self.segments)} passes="
            f"{sum(isinstance(segment, PipelineSegment) for segment in self.segments)} "
            f"converges={sum(isinstance(segment, ConvergeSegment) for segment in self.segments)}",
        ]
        stages_by_index = {stage.index: stage for stage in self.stages}
        for segment in self.segments:
            if isinstance(segment, ConvergeSegment):
                lines.append(
                    f"<{segment.name}> converge "
                    f"component=converge_op:{segment.component_name} "
                    f"parameters={json.dumps(segment.component_parameters, sort_keys=True)} "
                    f"provider={json.dumps(segment.provider.to_dict(), sort_keys=True)}"
                )
                continue
            lines.append(f"<{segment.name}> pipeline source={segment.source} sink={segment.sink}")
            for stage_index in segment.stage_indexes:
                stage = stages_by_index[stage_index]
                memory = (
                    "unset"
                    if stage.max_task_memory_gb is None
                    else f"{stage.max_task_memory_gb:g} GiB/task"
                )
                gpu = (
                    f"{stage.gpus:g}"
                    if stage.gpu_memory_gb is None
                    else f"memory:{stage.gpu_memory_gb:g} GiB"
                )
                lines.append(
                    f"[{stage.index}] {stage.name} role={stage.role} "
                    f"component={stage.component_kind}:{stage.component_name} "
                    f"resources=cpu:{stage.cpus:g},gpu:{gpu},memory:{memory} "
                    f"batch={stage.batch_size} retry={stage.idempotent and stage.allows_retry}"
                )
        lines.append(
            "physical_plan="
            f"auto_fusion:{self.physical_plan.auto_fusion_enabled} "
            f"groups:{len(self.physical_plan.groups)} "
            f"fingerprint:{self.physical_plan.fingerprint[:12]}"
        )
        for group in self.physical_plan.groups:
            lines.append(
                f"<group:{group.index}> segment={group.segment_index} "
                f"stages={','.join(str(index) for index in group.stage_indexes)} "
                f"name={group.name}"
            )
        for decision in self.physical_plan.decisions:
            lines.append(
                f"<boundary:{decision.left_stage_index}->{decision.right_stage_index}> "
                f"fused={decision.fused} reason={decision.reason}"
            )
        return "\n".join(lines)


def _execution_fingerprint_payload(plan: dict[str, Any]) -> dict[str, Any]:
    """Remove post-governance Catalog settings from the Episode execution identity."""

    recipe = plan.get("recipe")
    if isinstance(recipe, dict):
        writer = recipe.get("writer")
        if isinstance(writer, dict) and writer.get("type") == "governance_sidecar":
            writer.pop("catalog", None)
        pipeline = recipe.get("pipeline")
        if isinstance(pipeline, list):
            for entry in pipeline:
                if not isinstance(entry, dict):
                    continue
                outputs = entry.get("outputs")
                if not isinstance(outputs, dict):
                    continue
                for declarations in outputs.values():
                    if not isinstance(declarations, list):
                        continue
                    for declaration in declarations:
                        if isinstance(declaration, dict):
                            declaration.pop("catalog_visible", None)
    stages = plan.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if (
                isinstance(stage, dict)
                and stage.get("component_kind") == "writer"
                and stage.get("component_name") == "governance_sidecar"
            ):
                parameters = stage.get("component_parameters")
                if isinstance(parameters, dict):
                    parameters.pop("catalog", None)
    return plan


def compile_execution_plan(
    *,
    recipe: GovernSpec,
    components: BoundGovernComponents,
    pipeline: Pipeline,
    enable_auto_fusion: bool = True,
    max_failed_episode_ratio: float | None = None,
) -> ExecutionPlan:
    """Compile bound component instances into one stable execution plan."""

    execution_stages = iter(pipeline.stages)
    stage_specs: list[StageSpec] = []
    reader_stage_indexes = _consume_component_stages(
        execution_stages=execution_stages,
        stage_specs=stage_specs,
        pipeline=pipeline,
        component=components.reader,
        component_spec=recipe.reader,
        component_kind="reader",
    )
    pipeline_stage_indexes: list[tuple[int, ...]] = []
    for entry in components.pipeline_components:
        if entry.kind is ComponentKind.CONVERGE_OP:
            pipeline_stage_indexes.append(())
            continue
        component_spec = cast("ComponentSpec", entry.spec)
        pipeline_stage_indexes.append(
            _consume_component_stages(
                execution_stages=execution_stages,
                stage_specs=stage_specs,
                pipeline=pipeline,
                component=entry.component,
                component_spec=component_spec,
                component_kind="operator",
                dataset_outputs=entry.dataset_outputs,
            )
        )
    dataset_sink_indexes: tuple[int, ...] = ()
    if any(entry.dataset_outputs for entry in components.pipeline_components):
        from recipe.govern.spec import ComponentSpec
        from recipe.govern.stages.datasets.publication import EpisodeDatasetSink

        try:
            dataset_sink = next(execution_stages)
        except StopIteration as error:
            raise ContractError("pipeline lacks its framework Episode Dataset Sink") from error
        if not isinstance(dataset_sink, EpisodeDatasetSink):
            raise ContractError("pipeline Episode Dataset Sink position conflicts")
        index = len(stage_specs)
        stage_specs.append(
            _stage_spec(
                index=index,
                stage=dataset_sink,
                component=dataset_sink,
                component_spec=ComponentSpec(type="dataset_sink", parameters={}),
                component_kind="framework",
            )
        )
        dataset_sink_indexes = (index,)
    writer_stage_indexes = _consume_component_stages(
        execution_stages=execution_stages,
        stage_specs=stage_specs,
        pipeline=pipeline,
        component=components.writer,
        component_spec=recipe.writer,
        component_kind="writer",
    )

    try:
        next(execution_stages)
    except StopIteration:
        pass
    else:
        raise ContractError("pipeline contains Stages not owned by a bound Recipe component")

    segments = _compile_segments(
        components=components,
        reader_stage_indexes=reader_stage_indexes,
        pipeline_stage_indexes=tuple(pipeline_stage_indexes),
        dataset_sink_indexes=dataset_sink_indexes,
        writer_stage_indexes=writer_stage_indexes,
    )
    pipeline_segments = tuple(
        (segment.index, segment.stage_indexes)
        for segment in segments
        if isinstance(segment, PipelineSegment)
    )
    return ExecutionPlan(
        name=recipe.name,
        schema_version="1",
        stages=tuple(stage_specs),
        failure_policy=replace(
            recipe.failure_policy, max_failed_episode_ratio=max_failed_episode_ratio
        ),
        materialization_policy=recipe.materialization,
        recipe_snapshot=recipe.to_dict(),
        decomposition=dict(pipeline.decomposition),
        segments=segments,
        physical_plan=build_physical_plan(
            pipeline.stages, pipeline_segments, enabled=enable_auto_fusion
        ),
        pipeline=pipeline,
    )


def _consume_component_stages(
    *,
    execution_stages: Iterator[Stage[Any, Any]],
    stage_specs: list[StageSpec],
    pipeline: Pipeline,
    component: object,
    component_spec: ComponentSpec,
    component_kind: str,
    dataset_outputs: tuple[DatasetOutputDescriptor, ...] = (),
) -> tuple[int, ...]:
    if not isinstance(component, Stage):
        raise ContractError("bound Recipe components must implement Stage")
    count = (
        len(pipeline.decomposition.get(component.name, ()))
        if isinstance(component, CompositeStage)
        else 1
    )
    if count <= 0:
        raise ContractError(f"component {component.name!r} has no execution Stages")
    indexes: list[int] = []
    for position in range(count):
        try:
            stage = next(execution_stages)
        except StopIteration as error:
            raise ContractError("pipeline decomposition does not match bound components") from error
        index = len(stage_specs)
        indexes.append(index)
        stage_specs.append(
            _stage_spec(
                index=index,
                stage=stage,
                component=component,
                component_spec=component_spec,
                component_kind=component_kind,
                dataset_outputs=dataset_outputs if position == 0 else (),
            )
        )
    return tuple(indexes)


def _compile_segments(
    *,
    components: BoundGovernComponents,
    reader_stage_indexes: tuple[int, ...],
    pipeline_stage_indexes: tuple[tuple[int, ...], ...],
    dataset_sink_indexes: tuple[int, ...],
    writer_stage_indexes: tuple[int, ...],
) -> tuple[ExecutionSegment, ...]:
    segments: list[ExecutionSegment] = []
    pass_index = 1
    current_stage_indexes = list(reader_stage_indexes)

    for entry, stage_indexes in zip(
        components.pipeline_components,
        pipeline_stage_indexes,
        strict=True,
    ):
        if entry.kind is ComponentKind.OPERATOR:
            current_stage_indexes.extend(stage_indexes)
            continue
        segments.append(
            PipelineSegment(
                index=len(segments),
                name=f"pass{pass_index}",
                pass_index=pass_index,
                stage_indexes=tuple(current_stage_indexes),
                source="reader" if pass_index == 1 else "ref_source",
                sink="provider_sink",
            )
        )
        converge_spec = cast("ConvergeSpec", entry.spec)
        segments.append(
            ConvergeSegment(
                index=len(segments),
                name=f"cv{pass_index}",
                component_name=converge_spec.op,
                component_implementation=_implementation_name(entry.component),
                component_parameters=_copy_json_value(converge_spec.parameters),
                provider=converge_spec.provider,
                governance_outputs=(
                    converge_spec.outputs.to_dict() if not converge_spec.outputs.is_empty else {}
                ),
            )
        )
        pass_index += 1
        current_stage_indexes = []

    current_stage_indexes.extend(dataset_sink_indexes)
    current_stage_indexes.extend(writer_stage_indexes)
    segments.append(
        PipelineSegment(
            index=len(segments),
            name=f"pass{pass_index}",
            pass_index=pass_index,
            stage_indexes=tuple(current_stage_indexes),
            source="reader" if pass_index == 1 else "ref_source",
            sink="writer",
        )
    )
    return tuple(segments)


def _stage_spec(
    *,
    index: int,
    stage: Stage[Any, Any],
    component: object,
    component_spec: ComponentSpec,
    component_kind: str,
    dataset_outputs: tuple[DatasetOutputDescriptor, ...] = (),
) -> StageSpec:
    properties = getattr(stage, "properties", None)
    return StageSpec(
        index=index,
        name=stage.name,
        role=stage.role.value,
        component_name=component_spec.type,
        component_kind=component_kind,
        component_implementation=_implementation_name(component),
        stage_implementation=_implementation_name(stage),
        component_parameters=_copy_json_value(component_spec.parameters),
        cpus=stage.resources.cpus,
        gpus=stage.resources.gpus,
        gpu_memory_gb=stage.resources.gpu_memory_gb,
        max_task_memory_gb=stage.resources.max_task_memory_gb,
        custom_resources=stage.resources.custom_resources,
        batch_size=stage.batch_size,
        is_resumable=stage.is_resumable,
        deterministic=_boolean_property(properties, "deterministic"),
        idempotent=_boolean_property(properties, "idempotent"),
        has_side_effects=_boolean_property(properties, "has_side_effects", default=True),
        allows_retry=_boolean_property(properties, "allows_retry"),
        allows_task_skip=_boolean_property(properties, "allows_task_skip"),
        runtime_contract=stage.runtime_contract,
        fusion_barrier=stage.fusion_barrier,
        dataset_outputs=dataset_outputs,
    )


def _implementation_name(value: object) -> str:
    implementation = type(value)
    name = f"{implementation.__module__}.{implementation.__qualname__}"
    revision = getattr(value, "implementation_revision", None)
    if revision is None:
        return name
    if not isinstance(revision, str) or not revision.strip():
        raise ContractError("component implementation_revision must be a non-empty string")
    return f"{name}@{revision}"


def _boolean_property(value: object, name: str, *, default: bool = False) -> bool:
    candidate = getattr(value, name, default)
    if not isinstance(candidate, bool):
        raise ContractError(f"Stage execution property {name!r} must be a boolean")
    return candidate


def _copy_json_value(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise ContractError("execution plan configuration must be JSON serializable") from error
