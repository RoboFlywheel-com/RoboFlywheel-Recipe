"""Minimal M0 Recipe schema and registry binding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeAlias, cast
from urllib.parse import urlsplit

import yaml  # type: ignore[import-untyped]

from recipe.common.core.conditional import StageCondition, StageExecutionRule
from recipe.common.core.dataset_outputs import DatasetMaterializationPolicy, DatasetOutputDescriptor
from recipe.common.core.errors import (
    ConfigurationError,
    FailurePolicy,
)
from recipe.common.core.operator import Operator
from recipe.common.core.overrides import apply_overrides
from recipe.common.core.registry import ComponentKind, ComponentRegistration, ComponentRegistry
from recipe.common.core.stage import Stage
from recipe.common.core.tasks import DEFAULT_MAX_EPISODES_PER_TASK, EpisodeTaskPackingConfig
from recipe.common.media.downsample import VideoDownsampleConfig
from recipe.common.storage.models import StorageBackend, canonicalize_uri
from recipe.govern.governance.descriptor import (
    CatalogQueryProfile,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceSchemaDescriptor,
    is_valid_governance_column_name,
)
from recipe.govern.governance.errors import GovernanceSchemaError
from recipe.govern.pipeline import ExecutionPlan, Pipeline, compile_execution_plan
from recipe.govern.pipeline.multipass.candidate_graph import (
    CandidateGraphReference,
    parse_candidate_graph_reference,
)
from recipe.govern.pipeline.multipass.inline_sink import InlineEvidenceProjection

if TYPE_CHECKING:
    from recipe.common.storage import StoreSet
    from recipe.executor.cluster import ClusterClient
    from recipe.executor.ray_data import RayDataExecutor
    from recipe.govern.pipeline.multipass.converge_execution import ConvergeWorkerExecutor
    from recipe.govern.pipeline.multipass.runtime import MultiPassRuntimeResult
    from recipe.govern.pipeline.runtime import RuntimeResult
    from recipe.govern.runtime import RuntimeBootstrap, RuntimeContext, RuntimePlan

_ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "name",
        "reader",
        "pipeline",
        "aggregate",
        "writer",
        "failure_policy",
        "materialization",
        "video_downsample",
    }
)
__all__ = [
    "BoundPipelineComponent",
    "BoundGovernComponents",
    "ComponentSpec",
    "ConvergeProviderSpec",
    "ConvergeSpec",
    "DatasetMaterializationPolicy",
    "PipelineEntrySpec",
    "PipelineOutputDeclaration",
    "PipelineOutputs",
    "GovernSpec",
]

_FORBIDDEN_ENVIRONMENT_KEYS = frozenset(
    {
        "backend",
        "cluster_address",
        "node_list",
        "ray_address",
        "shared_mount_path",
    }
)


@dataclass(frozen=True, slots=True)
class PipelineOutputDeclaration:
    """One declared Stage output before its producer Stage is resolved."""

    key: str
    physical_name: str
    catalog_visible: bool = False
    required: bool = False
    physical_type: GovernanceOutputType | None = None
    governance_visible: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_string(self.key, "pipeline output key")
        _require_non_empty_string(self.physical_name, "pipeline output physical_name")
        if not is_valid_governance_column_name(self.physical_name):
            raise ConfigurationError(
                "pipeline output physical_name must match "
                f"'^[A-Za-z_][A-Za-z0-9_]*$', got {self.physical_name!r}"
            )
        if not isinstance(self.catalog_visible, bool) or not isinstance(self.required, bool):
            raise TypeError("pipeline output catalog_visible and required must be booleans")
        if not isinstance(self.governance_visible, bool):
            raise TypeError("pipeline output governance_visible must be a boolean")
        if self.catalog_visible and not self.governance_visible:
            raise ConfigurationError("Catalog outputs must also be Governance-visible")
        if self.physical_type is not None and not isinstance(
            self.physical_type, GovernanceOutputType
        ):
            raise TypeError("pipeline output physical_type must be a GovernanceOutputType or null")

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "catalog_visible": self.catalog_visible,
            "key": self.key,
            "name": self.physical_name,
            "required": self.required,
        }
        if self.physical_type is not None:
            result["type"] = self.physical_type.value
        if not self.governance_visible:
            result["governance_visible"] = False
        return result


@dataclass(frozen=True, slots=True)
class PipelineOutputs:
    """Typed Governance outputs declared by one pipeline Stage."""

    scores: tuple[PipelineOutputDeclaration, ...] = ()
    tags: tuple[PipelineOutputDeclaration, ...] = ()
    attributes: tuple[PipelineOutputDeclaration, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "scores", _canonical_output_declarations(self.scores, "scores"))
        object.__setattr__(self, "tags", _canonical_output_declarations(self.tags, "tags"))
        object.__setattr__(
            self,
            "attributes",
            _canonical_output_declarations(self.attributes, "attributes"),
        )
        for item in self.scores:
            if item.physical_type not in (None, GovernanceOutputType.FLOAT64):
                raise ConfigurationError("score outputs must use type float64")
        for item in self.tags:
            if item.physical_type not in (None, GovernanceOutputType.BOOL):
                raise ConfigurationError("tag outputs must use type bool")
        if any(item.physical_type is None for item in self.attributes):
            raise ConfigurationError("attribute outputs must declare an explicit type")
        names = [item.physical_name for item in (*self.scores, *self.tags, *self.attributes)]
        if len(names) != len(set(names)):
            raise ConfigurationError("pipeline output physical names must be unique within a Stage")

    @property
    def is_empty(self) -> bool:
        return not self.scores and not self.tags and not self.attributes

    @property
    def score_keys(self) -> tuple[str, ...]:
        return tuple(item.key for item in self.scores)

    @property
    def tag_keys(self) -> tuple[str, ...]:
        return tuple(item.key for item in self.tags)

    @property
    def attribute_keys(self) -> tuple[str, ...]:
        return tuple(item.key for item in self.attributes)

    def to_dict(self) -> dict[str, list[dict[str, object]]]:
        return {
            "scores": [item.to_dict() for item in self.scores],
            "tags": [item.to_dict() for item in self.tags],
            "attributes": [item.to_dict() for item in self.attributes],
        }


@dataclass(frozen=True, slots=True)
class ComponentSpec:
    """A registered component reference plus constructor parameters."""

    type: str
    parameters: dict[str, Any]
    outputs: PipelineOutputs = field(default_factory=PipelineOutputs)
    runtime_contract: dict[str, Any] | None = None
    requires: tuple[str, ...] = ()
    when: StageCondition | None = None
    on_false: str = "skip_remaining"
    on_missing: str = "run"

    def __post_init__(self) -> None:
        _require_non_empty_string(self.type, "component type")
        resources = self.parameters.get("resources")
        if {"cpus", "gpus"} & self.parameters.keys() or (
            isinstance(resources, Mapping) and {"cpus", "gpus"} & resources.keys()
        ):
            raise ConfigurationError(
                "Recipe components cannot configure cpus/gpus or resources.cpus/resources.gpus; "
                "use Deployment execution.stage_overrides.<Stage address>.cpus or .gpus"
            )
        if self.runtime_contract is not None and (
            not isinstance(self.runtime_contract, dict)
            or self.runtime_contract.get("contract_version") != 1
        ):
            raise ConfigurationError("unsupported component runtime_contract")
        if not isinstance(self.outputs, PipelineOutputs):
            raise TypeError("component outputs must be PipelineOutputs")
        if not isinstance(self.requires, tuple) or any(
            not isinstance(v, str) or not v.strip() or v != v.strip() for v in self.requires
        ):
            raise ConfigurationError("requires must be a list of Stage addresses")
        if self.when is not None and not isinstance(self.when, StageCondition):
            raise ConfigurationError("when must be a StageCondition")
        if (
            not isinstance(self.on_false, str)
            or self.on_false not in {"skip_stage", "skip_remaining"}
            or self.on_missing != "run"
        ):
            raise ConfigurationError(
                "on_false must be skip_stage/skip_remaining; on_missing must be run"
            )
        if self.when is None and self.on_false != "skip_remaining":
            raise ConfigurationError("on_false requires when")

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **_copy_value(self.parameters)}


@dataclass(frozen=True, slots=True)
class ConvergeSpec:
    """One convergence boundary and its scalar outputs declared in ``pipeline``."""

    op: str
    provider: ConvergeProviderSpec
    parameters: dict[str, Any]
    outputs: PipelineOutputs = field(default_factory=PipelineOutputs)

    def __post_init__(self) -> None:
        _require_non_empty_string(self.op, "converge.op")
        if not isinstance(self.outputs, PipelineOutputs):
            raise TypeError("converge outputs must be PipelineOutputs")
        if self.outputs.tags:
            raise ConfigurationError("Converge supports score and attribute outputs")
        reserved = sorted({"op", "provider"}.intersection(self.parameters))
        if reserved:
            raise ConfigurationError(
                "converge parameters must not redefine reserved fields: " + ", ".join(reserved)
            )

    def to_dict(self) -> dict[str, Any]:
        result = {
            "converge": {
                "op": self.op,
                "provider": self.provider.to_dict(),
                **_copy_value(self.parameters),
            }
        }
        if not self.outputs.is_empty:
            result["outputs"] = self.outputs.to_dict()
        return result


ConvergeProviderSpec: TypeAlias = InlineEvidenceProjection | CandidateGraphReference
PipelineEntrySpec: TypeAlias = ComponentSpec | ConvergeSpec


@dataclass(frozen=True, slots=True)
class BoundPipelineComponent:
    """One ordered pipeline declaration bound to its registered component."""

    spec: PipelineEntrySpec
    kind: ComponentKind
    component: object
    dataset_outputs: tuple[DatasetOutputDescriptor, ...] = ()


@dataclass(frozen=True, slots=True)
class BoundGovernComponents:
    """Components instantiated from a validated Recipe before plan compilation."""

    recipe: GovernSpec
    reader: object
    pipeline_components: tuple[BoundPipelineComponent, ...]
    writer: object
    dataset_stages: tuple[object, ...] = ()
    aggregate_stages: tuple[object, ...] = ()
    module_address: str | None = None

    @property
    def operators(self) -> tuple[object, ...]:
        """Return bound ordinary operators in declaration order."""

        return tuple(
            entry.component
            for entry in self.pipeline_components
            if entry.kind is ComponentKind.OPERATOR
        )

    @property
    def has_converge(self) -> bool:
        return any(entry.kind is ComponentKind.CONVERGE_OP for entry in self.pipeline_components)

    def compile_pipeline(self, *, name: str) -> Pipeline:
        """Compile these exact component instances into a validated Pipeline."""

        if self.has_converge:
            raise ConfigurationError(
                "a Recipe containing converge compiles to multiple segments; "
                "use Recipe.compile_plan() instead of compiling one Pipeline"
            )
        return self.compile_stage_inventory(name=name)

    def compile_stage_inventory(self, *, name: str) -> Pipeline:
        """Build the flattened Stage inventory used by plan compilation.

        For a multi-pass Recipe this Pipeline is metadata only: executing it
        would incorrectly skip Driver-side convergence. Runtime execution must
        therefore consume ``ExecutionPlan.segments`` instead.
        """

        from recipe.govern.stages.datasets.publication import EpisodeDatasetSink

        has_dataset_outputs = any(entry.dataset_outputs for entry in self.pipeline_components)
        sink = (
            (
                EpisodeDatasetSink(
                    name=f"{self.module_address}/dataset_sink"
                    if self.module_address
                    else "dataset_sink"
                ),
            )
            if has_dataset_outputs
            else ()
        )
        ordered = (self.reader, *self.operators, *sink, self.writer)
        invalid = [component for component in ordered if not isinstance(component, Stage)]
        if invalid:
            names = ", ".join(type(component).__name__ for component in invalid)
            raise ConfigurationError(
                "registered reader, operators, and writer must implement Stage; "
                f"invalid components: {names}"
            )
        return Pipeline.from_stages(
            cast(tuple[Stage[Any, Any], ...], ordered),
            name=name,
        )


@dataclass(frozen=True, slots=True)
class GovernSpec:
    """Backend-independent M0 Recipe representation.

    This schema intentionally stops before execution-plan compilation. It
    validates the stable declaration shape, then binds registered component
    names to constructor calls while the cluster is still absent.
    """

    name: str
    reader: ComponentSpec
    pipeline: tuple[PipelineEntrySpec, ...]
    writer: ComponentSpec
    aggregate: tuple[ComponentSpec, ...] = ()
    failure_policy: FailurePolicy = FailurePolicy()
    materialization: DatasetMaterializationPolicy = DatasetMaterializationPolicy()
    video_downsample: VideoDownsampleConfig = VideoDownsampleConfig()
    module_address: str | None = field(default=None, repr=False)
    governance_publication_digest: str | None = field(default=None, repr=False, compare=False)
    _configuration_base: Path | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_non_empty_string(self.name, "govern.name")
        if self.failure_policy.max_failed_episode_ratio is not None:
            raise ConfigurationError(
                "Recipe failure_policy.max_failed_episode_ratio is not supported; "
                "configure Deployment execution.max_failed_episode_ratio instead"
            )
        if not self.reader.outputs.is_empty or not self.writer.outputs.is_empty:
            raise ConfigurationError(
                "outputs declarations are allowed only on pipeline, aggregate, "
                "and reader.dataset_pipeline entries"
            )
        if any(not isinstance(stage, ComponentSpec) for stage in self.aggregate):
            raise ConfigurationError("aggregate must contain only ComponentSpec entries")
        if any(
            s.when is not None or s.requires for s in (self.reader, self.writer, *self.aggregate)
        ):
            raise ConfigurationError("conditional execution is allowed only in pipeline")
        if self.has_conditional_execution:
            self._condition_bindings(validate_outputs=False)
        _validate_catalog_configuration(self.writer, self.pipeline)
        _validate_embedding_dedup(self.writer, self.pipeline, self.aggregate)
        for index, (previous, current) in enumerate(
            zip(self.pipeline, self.pipeline[1:], strict=False),
            start=1,
        ):
            if isinstance(previous, ConvergeSpec) and isinstance(current, ConvergeSpec):
                raise ConfigurationError(
                    f"pipeline[{index}] converge must not immediately follow "
                    f"pipeline[{index - 1}] converge"
                )

    @property
    def has_conditional_execution(self) -> bool:
        return any(
            isinstance(s, ComponentSpec) and (s.when is not None or s.requires)
            for s in self.pipeline
        )

    def _condition_bindings(
        self, *, validate_outputs: bool = True
    ) -> tuple[tuple[tuple[int, ...], StageCondition | None], ...]:
        addresses = {
            f"pipeline.{i}.{s.type}": i
            for i, s in enumerate(self.pipeline)
            if isinstance(s, ComponentSpec)
        }

        def resolve(selector: str, index: int) -> int:
            if "/" in selector:
                scope, selector = selector.split("/", 1)
                if self.module_address is not None and scope != self.module_address:
                    raise ConfigurationError(
                        "conditional dependencies must stay within the current Govern"
                    )
                if not scope.startswith("govern."):
                    raise ConfigurationError("invalid conditional Stage scope")
            candidates = (
                [addresses[selector]]
                if selector in addresses
                else [
                    i
                    for address, i in addresses.items()
                    if selector == f"pipeline.{address.split('.', 2)[2]}"
                ]
            )
            if len(candidates) != 1:
                raise ConfigurationError(
                    f"unknown or ambiguous conditional Stage address: {selector}"
                )
            if candidates[0] >= index:
                raise ConfigurationError(
                    f"conditional dependency must reference a preceding Stage: {selector}"
                )
            return candidates[0]

        result: list[tuple[tuple[int, ...], StageCondition | None]] = []
        for index, entry in enumerate(self.pipeline):
            if not isinstance(entry, ComponentSpec):
                result.append(((), None))
                continue
            dependencies = {resolve(s, index) for s in entry.requires}
            condition = entry.when
            if condition is not None:
                upstream = resolve(condition.stage, index)
                dependencies.add(upstream)
                producer = self.pipeline[upstream]
                assert isinstance(producer, ComponentSpec)
                outputs = (
                    producer.outputs.scores
                    if condition.kind == "score"
                    else producer.outputs.attributes
                )
                declarations = [d for d in outputs if d.key == condition.key]
                if validate_outputs and (
                    len(declarations) != 1
                    or (
                        condition.kind == "attribute"
                        and declarations[0].physical_type
                        not in {GovernanceOutputType.INT64, GovernanceOutputType.FLOAT64}
                    )
                ):
                    raise ConfigurationError(
                        f"condition input {condition.stage}/{condition.key} "
                        "must be a declared numeric output"
                    )
            result.append((tuple(sorted(dependencies)), condition))
        return tuple(result)

    def _validate_conditional_outputs(self, registry: ComponentRegistry) -> None:
        if not self.has_conditional_execution:
            return
        bindings = self._condition_bindings()
        for trigger, entry in enumerate(self.pipeline):
            if not isinstance(entry, ComponentSpec) or entry.when is None:
                continue
            affected: dict[int, tuple[int, ...]] = {trigger: (trigger,)}
            if entry.on_false == "skip_remaining":
                affected.update(
                    (i, (trigger, i))
                    for i in range(trigger + 1, len(self.pipeline))
                    if isinstance(self.pipeline[i], ComponentSpec)
                )
            for index, (dependencies, _) in enumerate(bindings):
                if index not in affected:
                    for dep in dependencies:
                        if dep in affected:
                            affected[index] = (*affected[dep], index)
                            break
            for index, path in affected.items():
                producer = self.pipeline[index]
                assert isinstance(producer, ComponentSpec)
                for output in registry.resolve_dataset_outputs(producer.type, producer.parameters):
                    if output.required:
                        route = " -> ".join(
                            f"pipeline.{i}.{cast(ComponentSpec, self.pipeline[i]).type}"
                            for i in path
                        )
                        raise ConfigurationError(
                            "conditional Dataset output conflict: "
                            f"trigger=pipeline.{trigger}.{entry.type} action={entry.on_false} "
                            f"producer=pipeline.{index}.{producer.type} "
                            f"output_key={output.key} path={route}"
                        )

    @property
    def pipeline_outputs(self) -> PipelineOutputs:
        """Return all declared outputs while preserving their typed declarations."""

        entries = (
            *_reader_dataset_stage_specs(self.reader.parameters),
            *self.pipeline,
            *self.aggregate,
        )
        return PipelineOutputs(
            scores=tuple(output for entry in entries for output in entry.outputs.scores),
            tags=tuple(output for entry in entries for output in entry.outputs.tags),
            attributes=tuple(output for entry in entries for output in entry.outputs.attributes),
        )

    def resolve_governance_schema(
        self, components: BoundGovernComponents
    ) -> tuple[GovernanceSchemaDescriptor, CatalogQueryProfile]:
        """Resolve Stage provenance and the independent Catalog visibility profile."""

        if len(components.pipeline_components) != len(self.pipeline):
            raise ConfigurationError("bound pipeline differs from Recipe declarations")
        descriptors: list[GovernanceOutputDescriptor] = []
        visible: list[str] = []
        dataset_specs = _reader_dataset_stage_specs(self.reader.parameters)
        if len(dataset_specs) != len(components.dataset_stages):
            raise ConfigurationError("bound dataset pipeline differs from Recipe declarations")
        if len(self.aggregate) != len(components.aggregate_stages):
            raise ConfigurationError("bound aggregate pipeline differs from Recipe declarations")
        stages: list[tuple[ComponentSpec | ConvergeSpec, object, str]] = [
            (entry, component, cast(Stage[Any, Any], component).name)
            for entry, component in zip(dataset_specs, components.dataset_stages, strict=True)
        ]
        converge_index = 0
        for entry, bound in zip(self.pipeline, components.pipeline_components, strict=True):
            if isinstance(entry, ConvergeSpec):
                converge_index += 1
                if not entry.outputs.is_empty:
                    stages.append((entry, bound.component, f"cv{converge_index}"))
            else:
                stages.append((entry, bound.component, cast(Stage[Any, Any], bound.component).name))
        stages.extend(
            (entry, component, cast(Stage[Any, Any], component).name)
            for entry, component in zip(self.aggregate, components.aggregate_stages, strict=True)
        )
        for stage_index, (entry, stage, stage_name) in enumerate(stages):
            if isinstance(entry, ComponentSpec) and not isinstance(stage, Stage):
                raise ConfigurationError(
                    f"pipeline[{stage_index}] component does not implement Stage"
                )
            for source, output_type, declarations in (
                (GovernanceOutputSource.SCORE, GovernanceOutputType.FLOAT64, entry.outputs.scores),
                (GovernanceOutputSource.TAG, GovernanceOutputType.BOOL, entry.outputs.tags),
                (GovernanceOutputSource.ATTRIBUTE, None, entry.outputs.attributes),
            ):
                for declaration in declarations:
                    if not declaration.governance_visible:
                        continue
                    physical_type = declaration.physical_type or output_type
                    if physical_type is None:
                        raise ConfigurationError(
                            f"output {declaration.key!r} must declare a physical type"
                        )
                    descriptors.append(
                        GovernanceOutputDescriptor(
                            stage_index=stage_index,
                            stage_name=stage_name,
                            source=source,
                            key=declaration.key,
                            physical_name=declaration.physical_name,
                            physical_type=physical_type,
                            nullable=True,
                            required=declaration.required,
                        )
                    )
                    if declaration.catalog_visible:
                        visible.append(declaration.physical_name)
        try:
            schema = GovernanceSchemaDescriptor(tuple(descriptors))
            return schema, CatalogQueryProfile(schema, tuple(visible))
        except GovernanceSchemaError as error:
            raise ConfigurationError(str(error)) from error

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GovernSpec:
        """Parse and validate a Recipe mapping without importing components."""

        document = _require_mapping(raw, "recipe document")
        _reject_unknown_keys(document, _ALLOWED_TOP_LEVEL_KEYS, "Govern document")
        _reject_environment_fields(document)
        name = _require_non_empty_string(document.get("name"), "govern.name")

        reader = _parse_reader(document.get("reader"))
        pipeline = _parse_pipeline(document.get("pipeline"))
        aggregate = _parse_aggregate(document.get("aggregate", []))
        writer = _parse_typed_component(document.get("writer"), section="writer")
        failure_policy = _parse_failure_policy(document.get("failure_policy"))
        materialization = _parse_materialization_policy(document.get("materialization"))
        video_downsample = VideoDownsampleConfig.from_dict(document.get("video_downsample"))
        return cls(
            name=name,
            reader=reader,
            pipeline=pipeline,
            writer=writer,
            aggregate=aggregate,
            failure_policy=failure_policy,
            materialization=materialization,
            video_downsample=video_downsample,
        )

    @classmethod
    def from_specs(
        cls,
        *,
        name: str,
        reader: ComponentSpec,
        pipeline: Sequence[PipelineEntrySpec],
        writer: ComponentSpec,
        aggregate: Sequence[ComponentSpec] = (),
        failure_policy: FailurePolicy | None = None,
        materialization: DatasetMaterializationPolicy | None = None,
        video_downsample: VideoDownsampleConfig | None = None,
    ) -> GovernSpec:
        """Build a current-schema Recipe from typed component declarations."""

        if not isinstance(reader, ComponentSpec):
            raise TypeError("reader must be a ComponentSpec")
        if not isinstance(writer, ComponentSpec):
            raise TypeError("writer must be a ComponentSpec")
        entries = tuple(pipeline)
        if any(not isinstance(entry, (ComponentSpec, ConvergeSpec)) for entry in entries):
            raise TypeError("pipeline must contain only ComponentSpec or ConvergeSpec entries")
        aggregate_entries = tuple(aggregate)
        if any(not isinstance(entry, ComponentSpec) for entry in aggregate_entries):
            raise TypeError("aggregate must contain only ComponentSpec entries")
        if failure_policy is not None and not isinstance(failure_policy, FailurePolicy):
            raise TypeError("failure_policy must be a FailurePolicy or null")
        if materialization is not None and not isinstance(
            materialization, DatasetMaterializationPolicy
        ):
            raise TypeError("materialization must be a DatasetMaterializationPolicy or null")

        document: dict[str, Any] = {
            "name": name,
            "reader": reader.to_dict(),
            "pipeline": [_pipeline_entry_to_dict(entry) for entry in entries],
            "writer": writer.to_dict(),
        }
        if aggregate_entries:
            document["aggregate"] = [_named_component_to_dict(entry) for entry in aggregate_entries]
        if failure_policy is not None:
            document["failure_policy"] = failure_policy.to_dict()
        if materialization is not None:
            document["materialization"] = materialization.to_dict()
        if video_downsample is not None:
            document["video_downsample"] = video_downsample.to_dict()
        return cls.from_dict(document)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GovernSpec:
        """Load a UTF-8 YAML Recipe from a file."""
        return cls._from_yaml(path, ())

    @classmethod
    def _from_yaml(cls, path: str | Path, overrides: Sequence[str]) -> GovernSpec:
        recipe_path = Path(path).expanduser().resolve(strict=False)
        try:
            raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ConfigurationError(f"failed to read Recipe YAML: {recipe_path}") from error
        except yaml.YAMLError as error:
            raise ConfigurationError(f"invalid Recipe YAML: {error}") from error
        document = _require_mapping(raw, "recipe document")
        if overrides:
            document = apply_overrides(document, overrides)
        base = recipe_path.parent
        return replace(
            cls.from_dict(_resolve_recipe_local_paths(document, base=base)),
            _configuration_base=base,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical M0 declaration shape."""

        document = {
            "name": self.name,
            "reader": self.reader.to_dict(),
            "pipeline": [_pipeline_entry_to_dict(spec) for spec in self.pipeline],
            "writer": self.writer.to_dict(),
            "failure_policy": self.failure_policy.to_dict(),
            "materialization": self.materialization.to_dict(),
        }
        if self.aggregate:
            document["aggregate"] = [_named_component_to_dict(spec) for spec in self.aggregate]
        if self.video_downsample != VideoDownsampleConfig():
            document["video_downsample"] = self.video_downsample.to_dict()
        return document

    def to_yaml(self, path: str | Path) -> None:
        """Persist the canonical business declaration."""

        recipe_path = Path(path)
        try:
            recipe_path.write_text(
                yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        except OSError as error:
            raise ConfigurationError(f"failed to write Recipe YAML: {recipe_path}") from error

    def with_component_defaults(
        self,
        registry: ComponentRegistry,
        *,
        base: Path | None = None,
        frozen: GovernSpec | None = None,
    ) -> GovernSpec:
        """Prepare submitted stages and preserve matching read-only frozen declarations."""
        base = self._configuration_base if base is None else base
        registrations = {entry.name: entry for entry in registry.registrations()}

        def resolve(entry: PipelineEntrySpec) -> PipelineEntrySpec:
            registration = registrations.get(
                entry.type if isinstance(entry, ComponentSpec) else entry.op
            )
            if registration is None:
                return entry
            parameters = entry.parameters
            if isinstance(entry, ComponentSpec):
                parameters = registry.prepare_configuration(
                    entry.type, kind=registration.kind, parameters=parameters, base=base
                )
            outputs = entry.outputs
            if outputs.is_empty:
                defaults = _default_governance_outputs(registration, parameters)
                if defaults is not None:
                    outputs = defaults
            if isinstance(entry, ConvergeSpec):
                return replace(entry, outputs=outputs)
            resolve_outputs = getattr(registration.component, "resolve_governance_outputs", None)
            if resolve_outputs is not None:
                try:
                    outputs = resolve_outputs(registration.bind_parameters(parameters), outputs)
                except (TypeError, ValueError) as error:
                    raise ConfigurationError(
                        f"invalid governance outputs for {entry.type!r}: {error}"
                    ) from error
                if not isinstance(outputs, PipelineOutputs):
                    raise ConfigurationError(
                        "resolve_governance_outputs must return PipelineOutputs"
                    )
            identity = None
            if registration.runtime is not None:
                assert isinstance(registration.component, type)
                identity = registration.runtime.identity(registration.component)
            if entry.runtime_contract is not None and entry.runtime_contract != identity:
                raise ConfigurationError(
                    f"component {entry.type!r} runtime identity changed; use a new Execution"
                )
            return replace(entry, parameters=parameters, outputs=outputs, runtime_contract=identity)

        def resolve_entries(
            entries: tuple[PipelineEntrySpec, ...], previous: tuple[PipelineEntrySpec, ...]
        ) -> tuple[PipelineEntrySpec, ...]:
            return tuple(
                entry if index < len(previous) and entry == previous[index] else resolve(entry)
                for index, entry in enumerate(entries)
            )

        pipeline = resolve_entries(self.pipeline, frozen.pipeline if frozen else ())
        aggregate = cast(
            tuple[ComponentSpec, ...],
            resolve_entries(self.aggregate, frozen.aggregate if frozen else ()),
        )
        return (
            self
            if pipeline == self.pipeline and aggregate == self.aggregate
            else replace(self, pipeline=pipeline, aggregate=aggregate)
        )

    def validate_multipass_schedule(self, registry: ComponentRegistry, schedule: str) -> None:
        """Check pure component scheduling declarations before preparing or binding them.

        A registered component may implement the static hook
        ``required_multipass_schedule(parameters) -> str | None``. Parameters include
        constructor defaults and injected bindings; the hook must not perform I/O.
        """
        from recipe.deployment.multipass import validate_multipass_schedule

        validate_multipass_schedule(schedule)
        prefix = f"{self.module_address}/" if self.module_address else ""
        entries = [
            (
                "reader",
                self.reader.type,
                ComponentKind.READER,
                _reader_constructor_parameters(self.reader.parameters),
            ),
            ("writer", self.writer.type, ComponentKind.WRITER, self.writer.parameters),
        ]
        entries.extend(
            (
                f"reader.dataset_pipeline.{index}.{entry.type}",
                entry.type,
                ComponentKind.STAGE,
                entry.parameters,
            )
            for index, entry in enumerate(_reader_dataset_stage_specs(self.reader.parameters))
        )
        entries.extend(
            (f"reader.validators.{index}.{name}", name, ComponentKind.VALIDATOR, {})
            for index, name in enumerate(self.reader.parameters.get("validators", ()))
        )
        entries.extend(
            (f"pipeline.{index}.{entry.op}", entry.op, ComponentKind.CONVERGE_OP, entry.parameters)
            if isinstance(entry, ConvergeSpec)
            else (
                f"pipeline.{index}.{entry.type}",
                entry.type,
                ComponentKind.OPERATOR,
                entry.parameters,
            )
            for index, entry in enumerate(self.pipeline)
        )
        entries.extend(
            (
                f"aggregate.{index}.{entry.type}",
                entry.type,
                ComponentKind.AGGREGATE,
                entry.parameters,
            )
            for index, entry in enumerate(self.aggregate)
        )
        for address, name, kind, parameters in entries:
            registration = registry.resolve(name, kind=kind)
            required = getattr(registration.component, "required_multipass_schedule", None)
            if required is None:
                continue
            try:
                value = required(registration.bind_parameters(parameters))
                if value is None:
                    continue
                validate_multipass_schedule(value)
            except (TypeError, ValueError, ConfigurationError) as error:
                raise ConfigurationError(
                    f"{prefix}{address}: invalid required_multipass_schedule declaration: {error}"
                ) from error
            if value != schedule:
                raise ConfigurationError(
                    f"{prefix}{address} requires runtime.multipass_schedule={value!r}; "
                    f"configured {schedule!r}"
                )

    def validate_registry(
        self, registry: ComponentRegistry, *, require_runtime_bindings: bool = True
    ) -> None:
        """Validate every constructor and output declaration without constructing it."""
        effective = self.with_component_defaults(registry)
        effective._validate_registry(registry, require_runtime_bindings=require_runtime_bindings)

    def _validate_registry(
        self, registry: ComponentRegistry, *, require_runtime_bindings: bool = True
    ) -> list[tuple[str, type]]:
        """Validate wiring and collect the Reader contracts for indexed pipeline addresses."""
        indexed_readers: list[tuple[str, type]] = []
        validate_parameters = partial(
            registry.validate_parameters, require_runtime_bindings=require_runtime_bindings
        )
        declared_entries = (
            *_reader_dataset_stage_specs(self.reader.parameters),
            *self.pipeline,
            *self.aggregate,
        )
        physical_names = [
            item.physical_name
            for entry in declared_entries
            for kind in ("scores", "tags", "attributes")
            for item in getattr(entry.outputs, kind)
        ]
        if any(
            isinstance(entry, ConvergeSpec) and not entry.outputs.is_empty
            for entry in self.pipeline
        ) and len(physical_names) != len(set(physical_names)):
            raise ConfigurationError("Governance output physical names must be globally unique")

        def validate_stage(entry: ComponentSpec, kind: ComponentKind) -> ComponentRegistration:
            registration = validate_parameters(entry.type, kind=kind, parameters=entry.parameters)
            validator = getattr(registration.component, "validate_governance_outputs", None)
            if validator is not None:
                try:
                    validator(
                        parameters=registration.bind_parameters(entry.parameters),
                        outputs=entry.outputs,
                    )
                except (TypeError, ValueError) as error:
                    raise ConfigurationError(
                        f"invalid governance outputs for {entry.type!r}: {error}"
                    ) from error
            return registration

        self._validate_conditional_outputs(registry)
        reader_parameters = _reader_constructor_parameters(self.reader.parameters)
        reader_factory = validate_parameters(
            self.reader.type, kind=ComponentKind.READER, parameters=reader_parameters
        ).component
        for dataset_stage in _reader_dataset_stage_specs(self.reader.parameters):
            validate_stage(dataset_stage, ComponentKind.STAGE)
        dataset_stages = _reader_dataset_stage_specs(self.reader.parameters)
        for validator_name in self.reader.parameters.get("validators", ()):
            validate_parameters(validator_name, kind=ComponentKind.VALIDATOR)
        for index, entry in enumerate(self.pipeline):
            if isinstance(entry, ConvergeSpec):
                registration = validate_parameters(
                    entry.op, kind=ComponentKind.CONVERGE_OP, parameters=entry.parameters
                )
                defaults = _default_governance_outputs(registration, entry.parameters)
                if not entry.outputs.is_empty:
                    if defaults is None:
                        raise ConfigurationError(
                            f"Converge {entry.op!r} does not declare governance outputs"
                        )
                    for kind in ("scores", "attributes"):
                        available = {item.key: item for item in getattr(defaults, kind)}
                        for declaration in getattr(entry.outputs, kind):
                            declared = available.get(declaration.key)
                            fallback = GovernanceOutputType.FLOAT64 if kind == "scores" else None
                            if declared is None or (declared.physical_type or fallback) != (
                                declaration.physical_type or fallback
                            ):
                                raise ConfigurationError(
                                    f"unsupported Converge {kind} output: {declaration.key!r}"
                                )
                validator = getattr(registration.component, "validate_governance_outputs", None)
                if validator is not None:
                    try:
                        validator(
                            parameters=registration.bind_parameters(entry.parameters),
                            outputs=entry.outputs,
                        )
                    except (TypeError, ValueError) as error:
                        raise ConfigurationError(
                            f"invalid governance outputs for {entry.op!r}: {error}"
                        ) from error
            else:
                registration = validate_stage(entry, ComponentKind.OPERATOR)
                resolve = getattr(registration.component, "indexed_pipeline_reader", None)
                if resolve is not None:
                    reader_type = resolve(
                        parameters=registration.bind_parameters(entry.parameters),
                        recipe=self,
                        index=index,
                    )
                    if reader_type is not None:
                        if not isinstance(reader_type, type):
                            raise ConfigurationError(
                                "indexed_pipeline_reader must return a Reader type or None"
                            )
                        indexed_readers.append((entry.type, reader_type))
                registry.resolve_dataset_outputs(entry.type, entry.parameters)
                registry.resolve_field_semantics(entry.type, entry.parameters)
                if (
                    entry.type == "video_undistortion"
                    and entry.parameters.get("intrinsics_path") is None
                ):
                    stream = entry.parameters.get("stream")
                    matches = [
                        stage
                        for stage in dataset_stages
                        if stage.type == "fisheye_calibration"
                        and stage.parameters.get("stream") == stream
                    ]
                    if not isinstance(stream, str) or not stream.strip() or len(matches) != 1:
                        raise ConfigurationError(
                            f"{entry.type} without intrinsics_path requires an explicit stream "
                            "and exactly one matching fisheye_calibration Dataset Stage"
                        )
        for stage in self.aggregate:
            validate_stage(stage, ComponentKind.AGGREGATE)
        registrations = {item.name: item for item in registry.registrations()}
        for index, entry in enumerate(self.pipeline):
            name = entry.op if isinstance(entry, ConvergeSpec) else entry.type
            registration = registrations[name]
            validator = getattr(registration.component, "validate_pipeline_configuration", None)
            if validator is not None:
                if not callable(validator):
                    raise ConfigurationError("validate_pipeline_configuration must be callable")
                try:
                    validator(
                        parameters=registration.bind_parameters(entry.parameters),
                        recipe=self,
                        index=index,
                        registry=registry,
                    )
                except (TypeError, ValueError) as error:
                    raise ConfigurationError(
                        f"invalid pipeline configuration for {name!r}: {error}"
                    ) from error
        writer_registration = validate_parameters(
            self.writer.type, kind=ComponentKind.WRITER, parameters=self.writer.parameters
        )
        if any(
            not declaration.governance_visible
            for entry in declared_entries
            for source in ("scores", "tags", "attributes")
            for declaration in getattr(entry.outputs, source)
        ) and not callable(getattr(writer_registration.component, "bind_internal_outputs", None)):
            raise ConfigurationError("Writer does not support internal governance outputs")
        if isinstance(reader_factory, type):
            _validate_indexed_pipeline_reader(reader_factory, indexed_readers)
        return indexed_readers

    def bind(self, registry: ComponentRegistry) -> BoundGovernComponents:
        """Instantiate all components after complete name validation."""

        effective = self.with_component_defaults(registry)
        if effective is not self:
            return effective.bind(registry)
        indexed_readers = self._validate_registry(registry)
        reader_parameters = _reader_constructor_parameters(self.reader.parameters)
        dataset_stage_specs = _reader_dataset_stage_specs(self.reader.parameters)
        dataset_stages = tuple(
            registry.create(spec.type, kind=ComponentKind.STAGE, parameters=spec.parameters)
            for spec in dataset_stage_specs
        )
        if dataset_stages:
            reader_parameters["dataset_stages"] = dataset_stages
        validator_names = self.reader.parameters.get("validators", ())
        validators = tuple(
            registry.create(name, kind=ComponentKind.VALIDATOR) for name in validator_names
        )
        if validators:
            reader_parameters["validators"] = validators

        reader = registry.create(
            self.reader.type,
            kind=ComponentKind.READER,
            parameters=reader_parameters,
        )
        _validate_indexed_pipeline_reader(type(reader), indexed_readers)
        pipeline_components = tuple(
            _bind_pipeline_entry(entry, registry=registry) for entry in self.pipeline
        )
        aggregate_stages = tuple(
            registry.create(stage.type, kind=ComponentKind.AGGREGATE, parameters=stage.parameters)
            for stage in self.aggregate
        )
        writer = registry.create(
            self.writer.type,
            kind=ComponentKind.WRITER,
            parameters=self.writer.parameters,
        )
        if self.module_address is not None:
            for index, (dataset_spec, component) in enumerate(
                zip(dataset_stage_specs, dataset_stages, strict=True)
            ):
                if isinstance(component, Stage):
                    component.name = (
                        f"{self.module_address}/reader.dataset_pipeline.{index}.{dataset_spec.type}"
                    )
            for index, (aggregate_spec, component) in enumerate(
                zip(self.aggregate, aggregate_stages, strict=True)
            ):
                if isinstance(component, Stage):
                    component.name = (
                        f"{self.module_address}/aggregate.{index}.{aggregate_spec.type}"
                    )
        if self.module_address is not None or self.has_conditional_execution or indexed_readers:
            prefix = f"{self.module_address}/" if self.module_address is not None else ""
            for index, bound in enumerate(pipeline_components):
                if isinstance(bound.spec, ComponentSpec) and isinstance(bound.component, Stage):
                    bound.component.name = f"{prefix}pipeline.{index}.{bound.spec.type}"
        if self.has_conditional_execution:
            bindings = self._condition_bindings()
            for index, bound in enumerate(pipeline_components):
                if isinstance(bound.spec, ConvergeSpec):
                    continue
                component = bound.component
                if not isinstance(component, Operator):
                    raise ConfigurationError(
                        "conditional pipeline components must implement Operator"
                    )
                dependencies, condition = bindings[index]
                if condition is not None:
                    upstream = next(
                        i
                        for i in dependencies
                        if (
                            condition.stage.split("/")[-1]
                            in {
                                f"pipeline.{i}.{cast(ComponentSpec, self.pipeline[i]).type}",
                                f"pipeline.{cast(ComponentSpec, self.pipeline[i]).type}",
                            }
                        )
                    )
                    condition = replace(
                        condition,
                        stage=cast(Stage[Any, Any], pipeline_components[upstream].component).name,
                    )
                entry = bound.spec
                assert isinstance(entry, ComponentSpec)
                component.execution_rule = StageExecutionRule(
                    tuple(
                        cast(Stage[Any, Any], pipeline_components[i].component).name
                        for i in dependencies
                    ),
                    condition,
                    entry.on_false,
                )
        converge_ordinal = 0
        for bound in pipeline_components:
            if isinstance(bound.spec, ConvergeSpec):
                converge_ordinal += 1
            output_binder = getattr(bound.component, "bind_governance_stage_name", None)
            if output_binder is not None:
                if not callable(output_binder):
                    raise ConfigurationError("bind_governance_stage_name must be callable")
                output_stage_name = (
                    f"cv{converge_ordinal}"
                    if isinstance(bound.spec, ConvergeSpec)
                    else cast(Stage[Any, Any], bound.component).name
                )
                output_binder(output_stage_name)
        for index, bound in enumerate(pipeline_components):
            bind_pipeline_component_inputs(bound.component, pipeline_components[:index])
        if any(
            not output.governance_visible
            for entry in (*dataset_stage_specs, *self.pipeline, *self.aggregate)
            for kind in ("scores", "tags", "attributes")
            for output in getattr(entry.outputs, kind)
        ):
            bind_internal = getattr(writer, "bind_internal_outputs", None)
            internal_outputs: set[tuple[GovernanceOutputSource, str, str]] = set()
            output_stages: list[tuple[ComponentSpec | ConvergeSpec, str]] = [
                (entry, cast(Stage[Any, Any], stage).name)
                for entry, stage in zip(dataset_stage_specs, dataset_stages, strict=True)
            ]
            converge_index = 0
            for bound in pipeline_components:
                if isinstance(bound.spec, ConvergeSpec):
                    converge_index += 1
                    stage_name = f"cv{converge_index}"
                else:
                    stage_name = cast(Stage[Any, Any], bound.component).name
                output_stages.append((bound.spec, stage_name))
            output_stages.extend(
                (entry, cast(Stage[Any, Any], stage).name)
                for entry, stage in zip(self.aggregate, aggregate_stages, strict=True)
            )
            for output_entry, stage_name in output_stages:
                for source, declarations in (
                    (GovernanceOutputSource.SCORE, output_entry.outputs.scores),
                    (GovernanceOutputSource.TAG, output_entry.outputs.tags),
                    (GovernanceOutputSource.ATTRIBUTE, output_entry.outputs.attributes),
                ):
                    internal_outputs.update(
                        (source, stage_name, item.key)
                        for item in declarations
                        if not item.governance_visible
                    )
            if internal_outputs:
                if not callable(bind_internal):
                    raise ConfigurationError("Writer does not support internal pipeline outputs")
                bind_internal(frozenset(internal_outputs))
        return BoundGovernComponents(
            recipe=self,
            reader=reader,
            pipeline_components=pipeline_components,
            writer=writer,
            dataset_stages=dataset_stages,
            aggregate_stages=aggregate_stages,
            module_address=self.module_address,
        )

    def with_execution_settings(
        self,
        *,
        task_packing: EpisodeTaskPackingConfig | None = None,
        governance_format: str | None = None,
    ) -> GovernSpec:
        """Compile Deployment-owned settings into the effective, fingerprinted Recipe."""

        reader_parameters = dict(self.reader.parameters)
        if task_packing is not None:
            for name, value in (
                ("max_episodes_per_task", task_packing.max_episodes_per_task),
                ("max_frames_per_task", task_packing.max_frames_per_task),
            ):
                if name in reader_parameters and reader_parameters[name] != value:
                    raise ConfigurationError(
                        f"reader.{name} conflicts with execution.task_packing.{name}"
                    )
                reader_parameters[name] = value
        reader_parameters.setdefault("max_episodes_per_task", DEFAULT_MAX_EPISODES_PER_TASK)
        reader_parameters.setdefault("max_frames_per_task", None)

        writer_parameters = dict(self.writer.parameters)
        if self.writer.type == "governance_sidecar":
            if governance_format is not None:
                configured = writer_parameters.get("format")
                if configured is not None and configured != governance_format:
                    raise ConfigurationError(
                        "writer.format conflicts with storage.publication.governance_format"
                    )
                writer_parameters["format"] = governance_format
            writer_parameters.setdefault("format", "parquet")
        return replace(
            self,
            reader=replace(self.reader, parameters=reader_parameters),
            writer=replace(self.writer, parameters=writer_parameters),
        )

    def compile_pipeline(self, registry: ComponentRegistry) -> Pipeline:
        """Bind the Recipe and compile its components into one Stage chain."""

        return self.bind(registry).compile_pipeline(name=self.name)

    def compile_plan(self, registry: ComponentRegistry) -> ExecutionPlan:
        """Bind and validate the Recipe without starting an execution backend."""

        effective = self.with_component_defaults(registry).with_execution_settings()
        components = effective.bind(registry)
        pipeline = components.compile_stage_inventory(name=effective.name)
        return compile_execution_plan(recipe=effective, components=components, pipeline=pipeline)

    @property
    def reader_paths(self) -> tuple[str, ...]:
        """Return the validated Dataset input strings owned by the Reader spec."""

        paths = self.reader.parameters["paths"]
        return tuple(cast(list[str], paths))

    @property
    def reader_revisions(self) -> Mapping[str, str]:
        return cast(Mapping[str, str], self.reader.parameters.get("revisions", {}))

    def run(
        self,
        *,
        registry: ComponentRegistry | None = None,
        cluster_client: ClusterClient | None = None,
        executor: RayDataExecutor | None = None,
        stores: StoreSet | None = None,
        runtime_plan: RuntimePlan | None = None,
        runtime_context: RuntimeContext | None = None,
        runtime_bootstrap: RuntimeBootstrap | None = None,
        components: BoundGovernComponents | None = None,
        governance_scratch_root: str | Path | None = None,
        result_consumer: str | None = None,
        converge_worker_executor: ConvergeWorkerExecutor | None = None,
        run_id: str | None = None,
    ) -> RuntimeResult | MultiPassRuntimeResult:
        """Execute this Recipe through the same formal Runtime used by ``recipe-run``."""

        from recipe.govern.pipeline.runtime import Runtime

        runtime = Runtime(
            registry=registry,
            cluster_client=cluster_client,
            executor=executor,
            stores=stores,
            runtime_plan=runtime_plan,
            runtime_context=runtime_context,
            runtime_bootstrap=runtime_bootstrap,
            components=components,
            governance_scratch_root=governance_scratch_root,
            result_consumer=result_consumer,
            converge_worker_executor=converge_worker_executor,
        )
        try:
            return runtime.run(self, run_id=run_id)
        finally:
            runtime.close()


def _resolve_recipe_local_paths(
    raw: Mapping[str, Any],
    *,
    base: Path,
) -> Mapping[str, Any]:
    """Resolve framework-owned local Recipe paths against the YAML directory."""

    document = _copy_value(raw)
    reader = document.get("reader")
    if isinstance(reader, dict):
        paths = reader.get("paths")
        if isinstance(paths, list):
            reader["paths"] = [
                _resolve_recipe_local_path(value, base=base) if isinstance(value, str) else value
                for value in paths
            ]

    pipeline = document.get("pipeline")
    if isinstance(pipeline, list):
        for entry in pipeline:
            if not isinstance(entry, dict):
                continue
            converge = entry.get("converge")
            if not isinstance(converge, dict):
                continue
            provider = converge.get("provider")
            if not isinstance(provider, dict) or provider.get("type") != "candidate_graph":
                continue
            manifest_path = provider.get("manifest_path")
            if isinstance(manifest_path, str):
                provider["manifest_path"] = _resolve_recipe_local_path(
                    manifest_path,
                    base=base,
                )
    return cast(Mapping[str, Any], document)


def _resolve_recipe_local_path(value: str, *, base: Path) -> str:
    if not value.strip() or urlsplit(value).scheme:
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return str(path.resolve(strict=False))


def _parse_failure_policy(raw: Any) -> FailurePolicy:
    if raw is None:
        return FailurePolicy()
    mapping = _require_mapping(raw, "failure_policy")
    if "max_failed_episode_ratio" in mapping:
        raise ConfigurationError(
            "Recipe failure_policy.max_failed_episode_ratio is not supported; "
            "configure Deployment execution.max_failed_episode_ratio instead"
        )
    return FailurePolicy.from_dict(dict(mapping))


def _parse_materialization_policy(raw: Any) -> DatasetMaterializationPolicy:
    if raw is None:
        return DatasetMaterializationPolicy()
    mapping = _require_mapping(raw, "materialization")
    try:
        return DatasetMaterializationPolicy.from_dict(mapping)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(str(error)) from error


def _parse_reader(raw: Any) -> ComponentSpec:
    from recipe.govern.stages.readers import normalize_reader_source_paths

    section = _require_mapping(raw, "reader")
    component_type = _require_non_empty_string(section.get("type"), "reader.type")
    parameters = {key: _copy_value(value) for key, value in section.items() if key != "type"}

    paths = parameters.get("paths")
    if not isinstance(paths, list) or not paths:
        raise ConfigurationError("reader.paths must be a non-empty list")
    if any(not isinstance(path, str) or not path.strip() for path in paths):
        raise ConfigurationError("reader.paths must contain only non-empty strings")
    normalized_paths = []
    for path in paths:
        scheme = urlsplit(path).scheme
        if scheme and scheme != "file":
            try:
                path = canonicalize_uri(path, backend=StorageBackend.OBJECT)
            except ValueError as error:
                raise ConfigurationError(f"invalid reader.paths URI {path!r}: {error}") from error
        normalized_paths.append(path)
    revisions = parameters.get("revisions", {})
    if not isinstance(revisions, dict):
        raise ConfigurationError("reader.revisions must map source roots to revision selectors")
    for root, revision in revisions.items():
        if not isinstance(root, str) or not isinstance(revision, str) or not revision.strip():
            raise ConfigurationError("reader.revisions must map non-empty roots to selectors")
        try:
            if canonicalize_uri(root, backend=StorageBackend.OBJECT) != root:
                raise ValueError("root is not canonical")
        except ValueError as error:
            raise ConfigurationError(f"invalid reader.revisions root {root!r}: {error}") from error
    if "revisions" in parameters:
        parameters["revisions"] = dict(revisions)
    parameters["paths"] = normalize_reader_source_paths(
        component_type, normalized_paths, has_revisions="revisions" in parameters
    )

    semantic_map = parameters.get("semantic_map", {})
    if not isinstance(semantic_map, dict) or any(
        not isinstance(source, str)
        or not source.strip()
        or not isinstance(target, str)
        or not target.strip()
        for source, target in semantic_map.items()
    ):
        raise ConfigurationError("reader.semantic_map must map non-empty strings to strings")
    if len(set(semantic_map.values())) != len(semantic_map):
        raise ConfigurationError("reader.semantic_map target names must be unique")
    parameters["semantic_map"] = dict(semantic_map)

    validators = parameters.get("validators", [])
    if not isinstance(validators, list) or any(
        not isinstance(name, str) or not name.strip() for name in validators
    ):
        raise ConfigurationError("reader.validators must be a list of registered names")
    parameters["validators"] = list(validators)

    for field_name in ("max_episodes_per_task", "max_frames_per_task"):
        value = parameters.get(field_name)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            raise ConfigurationError(f"reader.{field_name} must be a positive integer")

    return ComponentSpec(type=component_type, parameters=parameters)


def _parse_dataset_pipeline(raw: Any) -> tuple[ComponentSpec, ...]:
    return _parse_named_component_list(raw, section="reader.dataset_pipeline", forbid_api_key=True)


def _parse_aggregate(raw: Any) -> tuple[ComponentSpec, ...]:
    return _parse_named_component_list(
        raw,
        section="aggregate",
        forbid_names=frozenset({"converge"}),
    )


def _parse_named_component_list(
    raw: Any,
    *,
    section: str,
    forbid_api_key: bool = False,
    forbid_names: frozenset[str] = frozenset(),
) -> tuple[ComponentSpec, ...]:
    if not isinstance(raw, list):
        raise ConfigurationError(f"{section} must be an ordered list")
    stages: list[ComponentSpec] = []
    for index, item in enumerate(raw):
        item_section = f"{section}[{index}]"
        mapping = _require_mapping(item, item_section)
        component_names = [key for key in mapping if key != "outputs"]
        if len(component_names) != 1:
            raise ConfigurationError(
                f"{item_section} must contain exactly one component name plus optional outputs"
            )
        component_name = _require_non_empty_string(
            component_names[0], f"{item_section} component name"
        )
        if component_name in forbid_names:
            raise ConfigurationError(f"{item_section} must not contain {component_name}")
        raw_parameters = mapping[component_name]
        parameters = (
            {}
            if raw_parameters is None
            else dict(_require_mapping(raw_parameters, f"{item_section}.{component_name}"))
        )
        if forbid_api_key and "api_key" in parameters:
            raise ConfigurationError(
                f"{item_section}.{component_name}.api_key is forbidden; "
                "configure the selected api_key_env on Ray workers"
            )
        stages.append(
            ComponentSpec(
                type=component_name,
                parameters=_copy_value(parameters),
                outputs=_parse_pipeline_outputs(
                    mapping.get("outputs"),
                    section=f"{item_section}.outputs",
                    declared="outputs" in mapping,
                ),
            )
        )
    return tuple(stages)


def _reader_constructor_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    effective = dict(parameters)
    for key in ("dataset_pipeline", "revisions", "validators"):
        effective.pop(key, None)
    effective.setdefault("max_episodes_per_task", DEFAULT_MAX_EPISODES_PER_TASK)
    effective.setdefault("max_frames_per_task", None)
    return effective


def _reader_dataset_stage_specs(parameters: Mapping[str, Any]) -> tuple[ComponentSpec, ...]:
    return _parse_dataset_pipeline(parameters.get("dataset_pipeline", []))


def _parse_pipeline(raw: Any) -> tuple[PipelineEntrySpec, ...]:
    if not isinstance(raw, list):
        raise ConfigurationError("pipeline must be an ordered list")

    components: list[PipelineEntrySpec] = []
    for index, item in enumerate(raw):
        mapping = _require_mapping(item, f"pipeline[{index}]")
        conditional_keys = {"when", "requires", "on_false", "on_missing"}
        component_names = [
            key for key in mapping if key not in {"outputs", "runtime_contract", *conditional_keys}
        ]
        if len(component_names) != 1:
            raise ConfigurationError(
                f"pipeline[{index}] must contain exactly one registered component name "
                "plus optional outputs"
            )
        component_type = component_names[0]
        raw_parameters = mapping[component_type]
        name = _require_non_empty_string(component_type, f"pipeline[{index}] component name")
        if "when" not in mapping and {"on_false", "on_missing"}.intersection(mapping):
            raise ConfigurationError("on_false/on_missing require when")
        if name == "converge" and conditional_keys.intersection(mapping):
            raise ConfigurationError("converge cannot declare conditional execution")
        requires = mapping.get("requires", [])
        if not isinstance(requires, list) or any(not isinstance(v, str) for v in requires):
            raise ConfigurationError("requires must be a list of Stage addresses")
        outputs = _parse_pipeline_outputs(
            mapping.get("outputs"),
            section=f"pipeline[{index}].outputs",
            declared="outputs" in mapping,
        )
        if name == "converge":
            if "runtime_contract" in mapping:
                raise ConfigurationError(
                    f"pipeline[{index}] converge must not declare a Stage runtime_contract"
                )
            converge = _require_mapping(raw_parameters, f"pipeline[{index}].converge")
            op = _require_non_empty_string(converge.get("op"), f"pipeline[{index}].converge.op")
            provider = _parse_converge_provider(
                converge.get("provider"),
                section=f"pipeline[{index}].converge.provider",
            )
            converge_parameters = {
                key: _copy_value(value)
                for key, value in converge.items()
                if key not in {"op", "provider"}
            }
            components.append(
                ConvergeSpec(
                    op=op, provider=provider, parameters=converge_parameters, outputs=outputs
                )
            )
            continue
        if raw_parameters is None:
            parameters: dict[str, Any] = {}
        else:
            parameters = dict(_require_mapping(raw_parameters, f"pipeline[{index}].{name}"))
        components.append(
            ComponentSpec(
                type=name,
                parameters=_copy_value(parameters),
                outputs=outputs,
                runtime_contract=_copy_value(mapping.get("runtime_contract")),
                requires=tuple(dict.fromkeys(requires)),
                when=StageCondition.from_dict(mapping["when"]) if "when" in mapping else None,
                on_false=mapping.get("on_false", "skip_remaining"),
                on_missing=mapping.get("on_missing", "run"),
            )
        )
    return tuple(components)


def _parse_pipeline_outputs(raw: Any, *, section: str, declared: bool) -> PipelineOutputs:
    if not declared:
        return PipelineOutputs()
    mapping = _require_mapping(raw, section)
    _reject_unknown_keys(mapping, frozenset({"scores", "tags", "attributes"}), section)
    scores = _parse_output_declarations(
        mapping.get("scores", []), f"{section}.scores", source=GovernanceOutputSource.SCORE
    )
    tags = _parse_output_declarations(
        mapping.get("tags", []), f"{section}.tags", source=GovernanceOutputSource.TAG
    )
    attributes = _parse_output_declarations(
        mapping.get("attributes", []),
        f"{section}.attributes",
        source=GovernanceOutputSource.ATTRIBUTE,
    )
    if not scores and not tags and not attributes:
        raise ConfigurationError(f"{section} must declare at least one score, tag, or attribute")
    return PipelineOutputs(scores=scores, tags=tags, attributes=attributes)


def _parse_output_declarations(
    raw: Any,
    section: str,
    *,
    source: GovernanceOutputSource,
) -> tuple[PipelineOutputDeclaration, ...]:
    if not isinstance(raw, list):
        raise ConfigurationError(f"{section} must be a list")
    values: list[PipelineOutputDeclaration] = []
    for index, value in enumerate(raw):
        item_section = f"{section}[{index}]"
        if isinstance(value, str):
            if source is GovernanceOutputSource.ATTRIBUTE:
                raise ConfigurationError(f"{item_section} must declare an explicit type")
            key = _require_non_empty_string(value, item_section)
            values.append(PipelineOutputDeclaration(key=key, physical_name=key))
            continue
        mapping = _require_mapping(value, item_section)
        _reject_unknown_keys(
            mapping,
            frozenset({"catalog_visible", "governance_visible", "key", "name", "required", "type"}),
            item_section,
        )
        key = _require_non_empty_string(mapping.get("key"), f"{item_section}.key")
        name = _require_non_empty_string(mapping.get("name", key), f"{item_section}.name")
        catalog_visible = mapping.get("catalog_visible", False)
        governance_visible = mapping.get("governance_visible", True)
        required = mapping.get("required", False)
        if not isinstance(catalog_visible, bool):
            raise ConfigurationError(f"{item_section}.catalog_visible must be a boolean")
        if not isinstance(governance_visible, bool):
            raise ConfigurationError(f"{item_section}.governance_visible must be a boolean")
        if not isinstance(required, bool):
            raise ConfigurationError(f"{item_section}.required must be a boolean")
        raw_type = mapping.get("type")
        expected_type = {
            GovernanceOutputSource.SCORE: GovernanceOutputType.FLOAT64,
            GovernanceOutputSource.TAG: GovernanceOutputType.BOOL,
        }.get(source)
        if raw_type is None:
            if source is GovernanceOutputSource.ATTRIBUTE:
                raise ConfigurationError(f"{item_section}.type is required")
            physical_type = None
        else:
            try:
                physical_type = GovernanceOutputType(
                    _require_non_empty_string(raw_type, f"{item_section}.type")
                )
            except ValueError as error:
                raise ConfigurationError(
                    f"{item_section}.type must be string, int64, float64, or bool"
                ) from error
            if expected_type is not None and physical_type is not expected_type:
                raise ConfigurationError(f"{item_section}.type must be {expected_type.value}")
        values.append(
            PipelineOutputDeclaration(
                key=key,
                physical_name=name,
                catalog_visible=catalog_visible,
                required=required,
                physical_type=physical_type,
                governance_visible=governance_visible,
            )
        )
    return tuple(values)


def _parse_converge_provider(raw: Any, *, section: str) -> ConvergeProviderSpec:
    provider = _require_mapping(raw, section)
    provider_type = _require_non_empty_string(provider.get("type"), f"{section}.type")
    if provider_type == "candidate_graph":
        return parse_candidate_graph_reference(provider, section=section)
    if provider_type != "inline_evidence":
        raise ConfigurationError(
            f"{section}.type {provider_type!r} is not implemented; "
            "expected 'inline_evidence' or 'candidate_graph'"
        )
    _reject_unknown_keys(provider, frozenset({"type", "fields", "state_metadata_keys"}), section)
    fields = _require_mapping(provider.get("fields"), f"{section}.fields")
    try:
        return InlineEvidenceProjection(
            fields=cast(Mapping[str, str], fields),
            state_metadata_keys=provider.get("state_metadata_keys", ()),
        )
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"invalid {section}: {error}") from error


def _validate_indexed_pipeline_reader(reader: type, requirements: list[tuple[str, type]]) -> None:
    for stage, reader_type in requirements:
        if not issubclass(reader, reader_type):
            raise ConfigurationError(
                f"component {stage!r} requires Reader {reader_type.__name__} "
                "for indexed pipeline addresses"
            )


def bind_pipeline_component_inputs(
    component: object, preceding: Iterable[BoundPipelineComponent]
) -> None:
    """Bind a component's optional input capability using unambiguous upstream names."""
    binder = getattr(component, "bind_pipeline_inputs", None)
    if binder is None:
        return
    if not callable(binder):
        raise ConfigurationError("bind_pipeline_inputs must be callable")
    candidates: dict[str, list[object]] = {}
    for index, bound in enumerate(preceding):
        registered = bound.spec.op if isinstance(bound.spec, ConvergeSpec) else bound.spec.type
        labels = {registered, f"pipeline.{index}.{registered}"}
        actual = getattr(bound.component, "name", None)
        if isinstance(actual, str) and actual:
            labels.add(actual)
        for label in labels:
            candidates.setdefault(label, []).append(bound.component)
    inputs = {name: values[0] for name, values in candidates.items() if len(values) == 1}
    try:
        binder(MappingProxyType(inputs))
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"invalid pipeline input binding: {error}") from error


def _bind_pipeline_entry(
    entry: PipelineEntrySpec,
    *,
    registry: ComponentRegistry,
) -> BoundPipelineComponent:
    if isinstance(entry, ConvergeSpec):
        name, kind = entry.op, ComponentKind.CONVERGE_OP
    else:
        name, kind = entry.type, ComponentKind.OPERATOR
    component = registry.create(name, kind=kind, parameters=entry.parameters)
    if (
        getattr(type(component), "GOVERNANCE_OUTPUTS", None) is not None
        or getattr(type(component), "default_governance_outputs", None) is not None
    ):
        cast(Any, component)._selected_governance_outputs = frozenset(
            (source, item.key)
            for source in ("scores", "tags", "attributes")
            for item in getattr(entry.outputs, source)
        )
    dataset_outputs = (
        registry.resolve_dataset_outputs(name, entry.parameters)
        if kind is ComponentKind.OPERATOR
        else ()
    )
    if dataset_outputs:
        cast(Any, component)._registered_dataset_outputs = dataset_outputs
    return BoundPipelineComponent(
        spec=entry,
        kind=kind,
        component=component,
        dataset_outputs=dataset_outputs,
    )


def _pipeline_entry_to_dict(entry: PipelineEntrySpec) -> dict[str, Any]:
    if isinstance(entry, ConvergeSpec):
        return entry.to_dict()
    result = {entry.type: _copy_value(entry.parameters)}
    if entry.runtime_contract is not None:
        result["runtime_contract"] = _copy_value(entry.runtime_contract)
    if not entry.outputs.is_empty:
        result["outputs"] = entry.outputs.to_dict()
    if entry.requires:
        result["requires"] = list(entry.requires)
    if entry.when is not None:
        result.update(
            when=entry.when.to_dict(), on_false=entry.on_false, on_missing=entry.on_missing
        )
    return result


def _named_component_to_dict(spec: ComponentSpec) -> dict[str, Any]:
    result = {spec.type: _copy_value(spec.parameters)}
    if not spec.outputs.is_empty:
        result["outputs"] = spec.outputs.to_dict()
    return result


def _validate_catalog_configuration(
    writer: ComponentSpec, pipeline: tuple[PipelineEntrySpec, ...]
) -> None:
    del pipeline
    legacy = sorted({"catalog_path", "catalog_columns"}.intersection(writer.parameters))
    if legacy:
        raise ConfigurationError(
            "writer catalog_path/catalog_columns were removed; declare catalog_visible on "
            "pipeline outputs and use writer.catalog.enabled"
        )
    raw = writer.parameters.get("catalog")
    if raw is None:
        return
    if writer.type != "governance_sidecar":
        raise ConfigurationError("writer.catalog is supported only by governance_sidecar")
    if not isinstance(raw, Mapping):
        raise ConfigurationError("writer.catalog must be a mapping")
    unknown = sorted(set(raw) - {"enabled"})
    if unknown:
        raise ConfigurationError(
            "writer.catalog has unknown fields: " + ", ".join(str(item) for item in unknown)
        )
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ConfigurationError("writer.catalog.enabled must be a boolean")
    writer_format = writer.parameters.get("format", "parquet")
    if enabled and writer_format != "parquet":
        raise ConfigurationError("writer.catalog.enabled: true requires writer.format: parquet")


def _validate_embedding_dedup(
    writer: ComponentSpec,
    pipeline: tuple[PipelineEntrySpec, ...],
    aggregate: tuple[ComponentSpec, ...],
) -> None:
    indexes = [index for index, stage in enumerate(aggregate) if stage.type == "embedding_dedup"]
    if not indexes:
        return
    if indexes != [len(aggregate) - 1]:
        raise ConfigurationError("aggregate embedding_dedup must appear exactly once and last")
    embeddings = [
        entry
        for entry in pipeline
        if isinstance(entry, ComponentSpec) and entry.type == "video_embedding"
    ]
    if len(embeddings) != 1 or embeddings[0].parameters.get("output_mode") != "faiss":
        raise ConfigurationError(
            "embedding_dedup requires exactly one video_embedding with output_mode 'faiss'"
        )
    if writer.type != "governance_sidecar":
        raise ConfigurationError("embedding_dedup requires writer.type governance_sidecar")


def _default_governance_outputs(
    registration: ComponentRegistration, parameters: Mapping[str, Any]
) -> PipelineOutputs | None:
    resolver = getattr(registration.component, "default_governance_outputs", None)
    if resolver is None:
        defaults = getattr(registration.component, "GOVERNANCE_OUTPUTS", None)
    else:
        try:
            defaults = resolver(registration.bind_parameters(parameters))
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"invalid default governance outputs for {registration.name!r}: {error}"
            ) from error
    if defaults is not None and not isinstance(defaults, PipelineOutputs):
        raise ConfigurationError("GOVERNANCE_OUTPUTS must be PipelineOutputs")
    return defaults


def _canonical_output_declarations(
    values: object, field_name: str
) -> tuple[PipelineOutputDeclaration, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"pipeline output {field_name} must be declarations")
    if not isinstance(values, Iterable):
        raise TypeError(f"pipeline output {field_name} must be iterable")
    result = tuple(values)
    if any(not isinstance(value, PipelineOutputDeclaration) for value in result):
        raise TypeError(
            f"pipeline output {field_name} must contain PipelineOutputDeclaration values"
        )
    identities = [(item.key, item.physical_name) for item in result]
    if len(identities) != len(set(identities)):
        raise ConfigurationError(f"pipeline output {field_name} contains duplicates")
    return tuple(sorted(result, key=lambda item: (item.physical_name, item.key)))


def _parse_typed_component(raw: Any, *, section: str) -> ComponentSpec:
    mapping = _require_mapping(raw, section)
    component_type = _require_non_empty_string(mapping.get("type"), f"{section}.type")
    parameters = {key: _copy_value(value) for key, value in mapping.items() if key != "type"}
    if section == "writer" and parameters.get("mode") == "append":
        raise ConfigurationError("writer mode 'append' is not implemented")
    return ComponentSpec(type=component_type, parameters=parameters)


def _reject_environment_fields(value: Any, *, path: str = "") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if isinstance(key, str):
                key_path = f"{path}.{key}" if path else key
                if key in _FORBIDDEN_ENVIRONMENT_KEYS:
                    raise ConfigurationError(
                        f"Recipe field {key_path!r} is execution-environment configuration "
                        "and is not allowed"
                    )
                _reject_environment_fields(child, path=key_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_environment_fields(child, path=f"{path}[{index}]")


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], section: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigurationError(f"{section} contains unknown fields: {', '.join(unknown)}")


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ConfigurationError(f"{field_name} must be a mapping with string keys")
    return value


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{field_name} must be a non-empty string")
    return value


def _copy_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _copy_value(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_copy_value(child) for child in value]
    if isinstance(value, tuple):
        return [_copy_value(child) for child in value]
    return value
