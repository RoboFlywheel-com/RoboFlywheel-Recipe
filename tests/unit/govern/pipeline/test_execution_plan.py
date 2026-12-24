from pathlib import Path
from typing import Any

import pytest

from recipe.common.core import (
    ComponentKind,
    ComponentRegistry,
    DatasetOutputDescriptor,
    DatasetOutputKind,
    DatasetWriteMode,
)
from recipe.common.core.stage import PipelineStart, Stage, StageResources, StageRole
from recipe.govern.pipeline import (
    ConvergeSegment,
    ExecutionPlan,
    PipelineSegment,
    compile_execution_plan,
)
from recipe.govern.pipeline.multipass import InlineEvidenceProjection
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators import Operator, OperatorProperties


class PlanReader(Stage[PipelineStart, dict[str, Any]]):
    def __init__(
        self,
        *,
        paths: list[str],
        semantic_map: dict[str, str],
        max_episodes_per_task: int,
        max_frames_per_task: int | None,
    ) -> None:
        super().__init__(name="read", role=StageRole.SOURCE)

    def process(self, task: PipelineStart) -> dict[str, Any]:
        return {}


class PlanOperator(Operator):
    def __init__(
        self,
        *,
        threshold: float,
        gpu_memory_gb: float | None = None,
        custom_resource_units: float | None = None,
    ) -> None:
        super().__init__(
            name="quality",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
            resources=StageResources(
                cpus=2,
                gpus=0.5 if gpu_memory_gb is None else 0,
                gpu_memory_gb=gpu_memory_gb,
                max_task_memory_gb=3,
                custom_resources=(
                    {} if custom_resource_units is None else {"node:video": custom_resource_units}
                ),
            ),
            batch_size=4,
        )

    def process_episode(self, episode: Any) -> None:
        raise AssertionError("plan compilation must not execute stages")


class SignatureOperator(Operator):
    def __init__(self, *, num_hashes: int) -> None:
        super().__init__(
            name="signature",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.num_hashes = num_hashes

    def process_episode(self, episode: Any) -> None:
        raise AssertionError("plan compilation must not execute stages")


class Signature2Operator(SignatureOperator):
    def __init__(self, *, num_hashes: int) -> None:
        super().__init__(num_hashes=num_hashes)
        self.name = "signature_2"


class ThresholdConverge:
    def __init__(self, *, threshold: float) -> None:
        self.threshold = threshold


class PlanWriter(Stage[dict[str, Any], dict[str, Any]]):
    def __init__(self, *, output_path: str) -> None:
        super().__init__(name="write", role=StageRole.SINK)

    def process(self, task: dict[str, Any]) -> dict[str, Any]:
        return task


def make_registry() -> ComponentRegistry:
    registry = ComponentRegistry()
    registry.register(name="reader", kind=ComponentKind.READER, factory=PlanReader)
    registry.register(name="quality", kind=ComponentKind.OPERATOR, factory=PlanOperator)
    registry.register(name="signature", kind=ComponentKind.OPERATOR, factory=SignatureOperator)
    registry.register(name="signature2", kind=ComponentKind.OPERATOR, factory=Signature2Operator)
    registry.register(
        name="trajectory_dedup",
        kind=ComponentKind.CONVERGE_OP,
        factory=ThresholdConverge,
    )
    registry.register(name="writer", kind=ComponentKind.WRITER, factory=PlanWriter)
    return registry


def make_recipe(
    *,
    threshold: float = 0.5,
    gpu_memory_gb: float | None = None,
    custom_resource_units: float | None = None,
) -> GovernSpec:
    operator_parameters: dict[str, float] = {"threshold": threshold}
    if gpu_memory_gb is not None:
        operator_parameters["gpu_memory_gb"] = gpu_memory_gb
    if custom_resource_units is not None:
        operator_parameters["custom_resource_units"] = custom_resource_units
    return GovernSpec.from_dict(
        {
            "name": "quality",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [{"quality": operator_parameters}],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )


def make_multi_pass_recipe(
    *,
    converge_threshold: float = 0.9,
    evidence_key: str = "trajectory_signature",
) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "deduplicate",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {"signature": {"num_hashes": 128}},
                {
                    "converge": {
                        "op": "trajectory_dedup",
                        "provider": {
                            "type": "inline_evidence",
                            "fields": {"signature": evidence_key},
                        },
                        "threshold": converge_threshold,
                    }
                },
                {"quality": {"threshold": 0.5}},
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )


def test_recipe_compiles_backend_independent_plan_snapshot() -> None:
    plan = make_recipe().compile_plan(make_registry())

    assert isinstance(plan, ExecutionPlan)
    assert [stage.name for stage in plan.stages] == ["read", "quality", "write"]
    quality = plan.stages[1]
    assert quality.component_name == "quality"
    assert quality.component_kind == "operator"
    assert quality.cpus == 2
    assert quality.gpus == 0.5
    assert quality.max_task_memory_gb == 3
    assert quality.batch_size == 4
    assert quality.deterministic is True
    assert quality.idempotent is True
    assert quality.allows_retry is True
    assert quality.allows_task_skip is False
    assert plan.to_dict()["recipe"]["reader"]["max_episodes_per_task"] == 100
    assert plan.terminal_writer_stage_names == ("write",)
    assert plan.to_dict()["terminal_writer_stage_names"] == ["write"]
    assert "resources=cpu:2,gpu:0.5,memory:3 GiB/task batch=4 retry=True" in plan.describe()


def test_execution_plan_preserves_gpu_memory_requirement_without_hardware_probe() -> None:
    plan = make_recipe(gpu_memory_gb=20).compile_plan(make_registry())

    quality = plan.stages[1]
    assert quality.gpus == 0
    assert quality.gpu_memory_gb == 20
    assert quality.to_dict()["gpu_memory_gb"] == 20
    assert "gpu:memory:20 GiB" in plan.describe()


def test_execution_plan_preserves_custom_resources_and_fingerprint() -> None:
    baseline = make_recipe().compile_plan(make_registry())
    first = make_recipe(custom_resource_units=0.5).compile_plan(make_registry())
    second = make_recipe(custom_resource_units=0.5).compile_plan(make_registry())

    quality = first.stages[1]
    assert quality.custom_resources == (("node:video", 0.5),)
    assert quality.to_dict()["custom_resources"] == {"node:video": 0.5}
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != baseline.fingerprint


def test_execution_plan_fingerprint_is_stable_and_configuration_sensitive() -> None:
    first = make_recipe().compile_plan(make_registry())
    second = make_recipe().compile_plan(make_registry())
    changed = make_recipe(threshold=0.7).compile_plan(make_registry())

    assert first.to_json() == second.to_json()
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != changed.fingerprint


def test_materialization_policy_is_frozen_in_execution_plan_fingerprint() -> None:
    baseline = make_recipe().compile_plan(make_registry())
    raw = make_recipe().to_dict()
    raw["materialization"] = {"source_passthrough": "all"}

    passthrough = GovernSpec.from_dict(raw).compile_plan(make_registry())

    assert baseline.materialization_policy.source_passthrough.value == "none"
    assert passthrough.to_dict()["materialization"] == {"source_passthrough": "all"}
    assert passthrough.fingerprint != baseline.fingerprint


def test_dataset_output_descriptor_and_implementation_are_frozen_in_plan_fingerprint() -> None:
    baseline_registry = make_registry()
    declared_registry = make_registry()
    descriptor = DatasetOutputDescriptor(
        key="derived.score",
        schema={"dtype": "float32", "shape": [1], "names": None},
        kind=DatasetOutputKind.NON_MEDIA,
        write_mode=DatasetWriteMode.ADD,
    )
    declared_registry._registrations.pop("quality")
    declared_registry.register(
        name="quality",
        kind=ComponentKind.OPERATOR,
        factory=PlanOperator,
        dataset_outputs=(descriptor,),
    )

    baseline = make_recipe().compile_plan(baseline_registry)
    declared = make_recipe().compile_plan(declared_registry)

    assert declared.stages[1].dataset_outputs == (descriptor,)
    assert declared.to_dict()["stages"][1]["dataset_outputs"] == [descriptor.to_dict()]
    assert declared.fingerprint != baseline.fingerprint


def test_multi_pass_plan_compiles_converge_boundaries_without_executing_them() -> None:
    plan = make_multi_pass_recipe().compile_plan(make_registry())

    assert plan.is_multi_pass is True
    assert [stage.name for stage in plan.stages] == ["read", "signature", "quality", "write"]
    assert len(plan.segments) == 3

    first_pass, converge, second_pass = plan.segments
    assert isinstance(first_pass, PipelineSegment)
    assert first_pass.name == "pass1"
    assert first_pass.source == "reader"
    assert first_pass.sink == "provider_sink"
    assert [plan.stages[index].name for index in first_pass.stage_indexes] == [
        "read",
        "signature",
    ]

    assert isinstance(converge, ConvergeSegment)
    assert converge.name == "cv1"
    assert converge.component_name == "trajectory_dedup"
    assert converge.component_parameters == {"threshold": 0.9}
    assert isinstance(converge.provider, InlineEvidenceProjection)
    assert converge.provider.fields == {"signature": "trajectory_signature"}

    assert isinstance(second_pass, PipelineSegment)
    assert second_pass.name == "pass2"
    assert second_pass.source == "ref_source"
    assert second_pass.sink == "writer"
    assert [plan.stages[index].name for index in second_pass.stage_indexes] == [
        "quality",
        "write",
    ]
    assert plan.terminal_writer_stage_names == ("write",)

    description = plan.describe()
    assert "segments=3 passes=2 converges=1" in description
    assert "<pass1> pipeline source=reader sink=provider_sink" in description
    assert "<cv1> converge component=converge_op:trajectory_dedup" in description
    assert "<pass2> pipeline source=ref_source sink=writer" in description
    assert [segment["kind"] for segment in plan.to_dict()["segments"]] == [
        "pipeline",
        "converge",
        "pipeline",
    ]


def test_converge_names_match_the_preceding_pass_number() -> None:
    recipe = GovernSpec.from_dict(
        {
            "name": "two-converges",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {"signature": {"num_hashes": 128}},
                {
                    "converge": {
                        "op": "trajectory_dedup",
                        "provider": {
                            "type": "inline_evidence",
                            "fields": {"signature": "trajectory_signature"},
                        },
                        "threshold": 0.9,
                    }
                },
                {"quality": {"threshold": 0.5}},
                {
                    "converge": {
                        "op": "trajectory_dedup",
                        "provider": {
                            "type": "inline_evidence",
                            "fields": {"signature": "trajectory_signature"},
                        },
                        "threshold": 0.8,
                    }
                },
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )

    plan = recipe.compile_plan(make_registry())

    assert [segment.name for segment in plan.segments] == [
        "pass1",
        "cv1",
        "pass2",
        "cv2",
        "pass3",
    ]


def test_pipeline_segment_rejects_an_empty_stage_range() -> None:
    with pytest.raises(ValueError, match="at least one Stage"):
        PipelineSegment(
            index=0,
            name="pass1",
            pass_index=1,
            stage_indexes=(),
            source="reader",
            sink="provider_sink",
        )


def test_multi_pass_plan_fingerprint_tracks_converge_configuration() -> None:
    first = make_multi_pass_recipe(converge_threshold=0.9).compile_plan(make_registry())
    changed = make_multi_pass_recipe(converge_threshold=0.8).compile_plan(make_registry())
    changed_provider = make_multi_pass_recipe(evidence_key="changed_signature").compile_plan(
        make_registry()
    )

    assert first.fingerprint != changed.fingerprint
    assert first.fingerprint != changed_provider.fingerprint


def make_candidate_graph_recipe(*, manifest_digest: str) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "external-deduplicate",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {
                    "converge": {
                        "op": "trajectory_dedup",
                        "provider": {
                            "type": "candidate_graph",
                            "manifest_path": "/tmp/candidate-manifest.json",
                            "manifest_digest": manifest_digest,
                            "payload_schema_name": "recipe.candidate_pairs",
                            "payload_schema_version": "1",
                        },
                        "threshold": 0.9,
                    }
                },
                {"quality": {"threshold": 0.5}},
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )


def test_execution_plan_preserves_candidate_graph_reference_and_tracks_digest() -> None:
    first = make_candidate_graph_recipe(manifest_digest="a" * 64).compile_plan(make_registry())
    changed = make_candidate_graph_recipe(manifest_digest="b" * 64).compile_plan(make_registry())

    pass1, converge, pass2 = first.segments
    assert isinstance(pass1, PipelineSegment)
    assert isinstance(converge, ConvergeSegment)
    assert isinstance(pass2, PipelineSegment)
    assert [first.stages[index].name for index in pass1.stage_indexes] == ["read"]
    assert converge.provider.to_dict() == {
        "type": "candidate_graph",
        "manifest_path": str(Path("/tmp/candidate-manifest.json").resolve()),
        "manifest_digest": "a" * 64,
        "payload_schema_name": "recipe.candidate_pairs",
        "payload_schema_version": "1",
    }
    assert first.fingerprint != changed.fingerprint


def test_compatible_adjacent_operators_are_fused_without_changing_logical_stages() -> None:
    recipe = GovernSpec.from_dict(
        {
            "name": "fusion",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {"signature": {"num_hashes": 16}},
                {"signature2": {"num_hashes": 32}},
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )

    plan = recipe.compile_plan(make_registry())

    assert [stage.name for stage in plan.stages] == ["read", "signature", "signature_2", "write"]
    assert [group.stage_indexes for group in plan.physical_plan.groups] == [(0,), (1, 2), (3,)]
    assert plan.physical_plan.decisions[1].fused is True
    assert plan.physical_plan.decisions[1].reason == "compatible"


def test_auto_fusion_can_be_disabled_at_plan_compilation() -> None:
    recipe = GovernSpec.from_dict(
        {
            "name": "fusion-off",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {"signature": {"num_hashes": 16}},
                {"signature2": {"num_hashes": 32}},
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )
    components = recipe.bind(make_registry())
    pipeline = components.compile_stage_inventory(name=recipe.name)

    plan = compile_execution_plan(
        recipe=recipe,
        components=components,
        pipeline=pipeline,
        enable_auto_fusion=False,
    )

    assert all(len(group.stage_indexes) == 1 for group in plan.physical_plan.groups)
    assert plan.physical_plan.decisions[1].reason == "auto_fusion_disabled"


@pytest.mark.ray
def test_executor_consumes_compiled_groups_and_safely_slices_resume_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("ray")
    from recipe.executor.ray_data import ExecutionResult, RayDataExecutor

    recipe = GovernSpec.from_dict(
        {
            "name": "fusion-execution",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {"signature": {"num_hashes": 16}},
                {"signature2": {"num_hashes": 32}},
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )
    plan = recipe.compile_plan(make_registry())
    executor = RayDataExecutor(enable_auto_fusion=False)
    captured: list[dict[str, object]] = []

    def capture(**kwargs: object) -> ExecutionResult:
        captured.append(kwargs)
        return ExecutionResult((), (), ())

    monkeypatch.setattr(executor, "_execute_stages", capture)

    executor.execute(plan)
    executor.execute(plan, start_stage_index=2)

    full_groups = captured[0]["groups"]
    resumed_groups = captured[1]["groups"]
    assert isinstance(full_groups, tuple)
    assert isinstance(resumed_groups, tuple)
    assert [group.stage_indexes for group in full_groups] == [(0,), (1, 2), (3,)]
    assert [group.stage_indexes for group in resumed_groups] == [(2,), (3,)]
    assert captured[1]["stages"] == plan.pipeline.stages[2:]


def test_execution_plan_description_includes_physical_groups_and_boundary_reasons() -> None:
    recipe = GovernSpec.from_dict(
        {
            "name": "fusion-description",
            "reader": {"type": "reader", "paths": ["/input"]},
            "pipeline": [
                {"signature": {"num_hashes": 16}},
                {"signature2": {"num_hashes": 32}},
            ],
            "writer": {"type": "writer", "output_path": "/output"},
        }
    )

    description = recipe.compile_plan(make_registry()).describe()

    assert "physical_plan=auto_fusion:True groups:3" in description
    assert "name=fusion[signature+signature_2]" in description
    assert "<boundary:1->2> fused=True reason=compatible" in description


def test_component_semantic_revision_changes_converge_and_plan_identity(monkeypatch):
    recipe = make_multi_pass_recipe()
    original = recipe.compile_plan(make_registry())
    monkeypatch.setattr(ThresholdConverge, "implementation_revision", "2", raising=False)
    revised = recipe.compile_plan(make_registry())
    assert original.fingerprint != revised.fingerprint
    assert (
        revised.segments[1].component_implementation
        == original.segments[1].component_implementation + "@2"
    )
    assert revised.segments[0].to_dict() == original.segments[0].to_dict()
    assert revised.segments[2].to_dict() == original.segments[2].to_dict()


@pytest.mark.parametrize("revision", ["", " ", 2, False])
def test_invalid_component_semantic_revision_is_rejected_at_plan_time(monkeypatch, revision):
    from recipe.common.core.errors import ContractError

    monkeypatch.setattr(ThresholdConverge, "implementation_revision", revision, raising=False)
    with pytest.raises(ContractError, match="implementation_revision"):
        make_multi_pass_recipe().compile_plan(make_registry())


@pytest.mark.parametrize("status", ["running", "incomplete", "finalized"])
@pytest.mark.parametrize("parameters", [{}, {"dimension": 1024}])
@pytest.mark.parametrize("previous_revision", [None, "2"])
def test_temporal_embedding_revision_rejects_legacy_checkpoint(
    monkeypatch, status, parameters, previous_revision
):
    from functools import partial

    from recipe.common.core import ConfigurationError
    from recipe.govern.checkpoint.run import RunCheckpointRecord, validate_run_plan
    from recipe.govern.stages.operators.video_embedding import VideoEmbeddingOperator

    registry = make_registry()
    registry.register(
        name="video_embedding",
        kind=ComponentKind.OPERATOR,
        factory=partial(
            VideoEmbeddingOperator,
            media_accessor_factory=None,
            faiss_index_coordinator=None,
            opensearch_client_factory=None,
            reusable_faiss_factory=None,
        ),
    )
    document = make_recipe().to_dict()
    document["pipeline"] = [
        {
            "video_embedding": {
                "model_id": "qwen3-vl-embedding",
                "base_url": "https://embedding.invalid",
                **parameters,
            }
        }
    ]
    recipe = GovernSpec.from_dict(document)
    current = recipe.compile_plan(registry)
    with monkeypatch.context() as legacy:
        legacy.setattr(VideoEmbeddingOperator, "implementation_revision", previous_revision)
        previous = recipe.compile_plan(registry)
    assert current.fingerprint != previous.fingerprint
    implementation = current.stages[1].component_implementation
    assert implementation.endswith("@3")
    assert previous.stages[1].component_implementation == (
        implementation.removesuffix("@3")
        + ("" if previous_revision is None else f"@{previous_revision}")
    )
    old_record = RunCheckpointRecord(
        run_id="embedding-recovery",
        plan_fingerprint=previous.fingerprint,
        source_fingerprint="0" * 64,
        status=status,
        output_summary={} if status == "finalized" else None,
    )
    with pytest.raises(ConfigurationError, match="plan_fingerprint"):
        validate_run_plan(
            old_record, run_id="embedding-recovery", plan_fingerprint=current.fingerprint
        )
    new_record = RunCheckpointRecord(
        run_id="embedding-recovery",
        plan_fingerprint=current.fingerprint,
        source_fingerprint="0" * 64,
        status=status,
        output_summary={} if status == "finalized" else None,
    )
    validate_run_plan(
        new_record,
        run_id="embedding-recovery",
        plan_fingerprint=recipe.compile_plan(registry).fingerprint,
    )


@pytest.mark.parametrize("ratio", [0, 0.05, 1])
def test_deployment_failure_budget_changes_only_effective_plan_identity(ratio):
    from dataclasses import replace

    from recipe.common.core.errors import ConfigurationError, FailurePolicy
    from recipe.govern.checkpoint import RunCheckpointRecord, validate_run_plan

    recipe = replace(make_recipe(), failure_policy=FailurePolicy(max_attempts=7))
    components = recipe.bind(make_registry())
    pipeline = components.compile_stage_inventory(name=recipe.name)
    baseline = compile_execution_plan(recipe=recipe, components=components, pipeline=pipeline)
    current = compile_execution_plan(
        recipe=recipe,
        components=components,
        pipeline=pipeline,
        max_failed_episode_ratio=ratio,
    )
    explicit_none = compile_execution_plan(
        recipe=recipe, components=components, pipeline=pipeline, max_failed_episode_ratio=None
    )

    assert current.failure_policy.max_failed_episode_ratio == ratio
    assert current.failure_policy.max_attempts == 7
    assert recipe.failure_policy.max_failed_episode_ratio is None
    assert current.recipe_snapshot == baseline.recipe_snapshot == recipe.to_dict()
    assert current.fingerprint != baseline.fingerprint
    assert explicit_none.to_dict() == baseline.to_dict()
    assert "max_failed_episode_ratio" not in explicit_none.to_dict()["failure_policy"]
    record = RunCheckpointRecord(
        run_id="budget-recovery",
        plan_fingerprint=current.fingerprint,
        source_fingerprint="0" * 64,
        status="incomplete",
    )
    validate_run_plan(record, run_id="budget-recovery", plan_fingerprint=current.fingerprint)
    with pytest.raises(ConfigurationError, match="plan_fingerprint"):
        validate_run_plan(record, run_id="budget-recovery", plan_fingerprint=baseline.fingerprint)


@pytest.mark.parametrize("ratio,equivalent", [(0, 0.0), (0, -0.0), (1, 1.0)])
def test_equivalent_budget_restores_existing_checkpoint(ratio, equivalent):
    from recipe.govern.checkpoint import RunCheckpointRecord, validate_run_plan

    recipe = make_recipe()
    components = recipe.bind(make_registry())
    pipeline = components.compile_stage_inventory(name=recipe.name)
    original, restored = (
        compile_execution_plan(
            recipe=recipe, components=components, pipeline=pipeline, max_failed_episode_ratio=p
        )
        for p in (ratio, equivalent)
    )
    record = RunCheckpointRecord(
        run_id="budget-recovery",
        plan_fingerprint=original.fingerprint,
        source_fingerprint="0" * 64,
        status="incomplete",
    )
    validate_run_plan(record, run_id=record.run_id, plan_fingerprint=restored.fingerprint)
