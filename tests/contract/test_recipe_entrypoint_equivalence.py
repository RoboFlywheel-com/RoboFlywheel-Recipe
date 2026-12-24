from pathlib import Path

from recipe.common.core import ComponentKind, ComponentRegistry, Episode
from recipe.common.core.stage import PipelineStart, Stage, StageRole
from recipe.govern.pipeline import ConvergeSegment
from recipe.govern.pipeline.multipass import InlineEvidenceProjection
from recipe.govern.spec import (
    ComponentSpec,
    ConvergeSpec,
    GovernSpec,
    PipelineOutputDeclaration,
    PipelineOutputs,
)
from recipe.govern.stages.operators import Operator, OperatorProperties
from recipe.govern.stages.writers import GovernanceSidecarWriter


class _Reader(Stage[PipelineStart, object]):
    def __init__(
        self,
        *,
        paths: list[str],
        semantic_map: dict[str, str],
        max_episodes_per_task: int,
        max_frames_per_task: int | None,
    ) -> None:
        super().__init__(name="read", role=StageRole.SOURCE)

    def process(self, task: PipelineStart) -> object:
        return task


class _FirstOperator(Operator):
    def __init__(self, *, weight: int) -> None:
        super().__init__(name="first", properties=_operator_properties())

    def process_episode(self, episode: Episode) -> None:
        raise AssertionError("plan compilation must not execute operators")


class _SecondOperator(Operator):
    def __init__(self, *, weight: int) -> None:
        super().__init__(name="second", properties=_operator_properties())

    def process_episode(self, episode: Episode) -> None:
        raise AssertionError("plan compilation must not execute operators")


class _Converge:
    def __init__(self, *, threshold: float) -> None:
        self.threshold = threshold


class _Writer(Stage[object, object]):
    def __init__(self, *, output_path: str) -> None:
        super().__init__(name="write", role=StageRole.SINK)

    def process(self, task: object) -> object:
        return task


def _operator_properties() -> OperatorProperties:
    return OperatorProperties(
        deterministic=True,
        idempotent=True,
        has_side_effects=False,
        allows_retry=True,
    )


def _registry() -> ComponentRegistry:
    registry = ComponentRegistry()
    registry.register(name="reader", kind=ComponentKind.READER, factory=_Reader)
    registry.register(name="first", kind=ComponentKind.OPERATOR, factory=_FirstOperator)
    registry.register(name="second", kind=ComponentKind.OPERATOR, factory=_SecondOperator)
    registry.register(name="converge", kind=ComponentKind.CONVERGE_OP, factory=_Converge)
    registry.register(name="writer", kind=ComponentKind.WRITER, factory=_Writer)
    registry.register(
        name="governance_sidecar",
        kind=ComponentKind.WRITER,
        factory=GovernanceSidecarWriter,
        dependencies={"faiss_index_coordinator": None},
    )
    return registry


def _load_yaml(tmp_path: Path, content: str) -> GovernSpec:
    path = tmp_path / "recipe.yaml"
    path.write_text(content, encoding="utf-8")
    return GovernSpec.from_yaml(path)


def _assert_recipe_and_plan_equivalent(yaml_recipe: GovernSpec, python_recipe: GovernSpec) -> None:
    assert yaml_recipe == python_recipe
    assert yaml_recipe.to_dict() == python_recipe.to_dict()

    yaml_plan = yaml_recipe.compile_plan(_registry())
    python_plan = python_recipe.compile_plan(_registry())

    assert yaml_plan.to_dict(include_fingerprint=False) == python_plan.to_dict(
        include_fingerprint=False
    )
    assert yaml_plan.physical_plan.to_dict() == python_plan.physical_plan.to_dict()
    assert yaml_plan.fingerprint == python_plan.fingerprint
    assert yaml_plan.to_json() == python_plan.to_json()


def test_single_pass_python_specs_and_yaml_compile_identical_fused_plan(tmp_path: Path) -> None:
    yaml_recipe = _load_yaml(
        tmp_path,
        """
name: equivalent_single_pass
reader:
  type: reader
  paths: [/input]
pipeline:
  - first:
      weight: 1
  - second:
      weight: 2
writer:
  type: writer
  output_path: /output
""".strip(),
    )
    python_recipe = GovernSpec.from_specs(
        name="equivalent_single_pass",
        reader=ComponentSpec(type="reader", parameters={"paths": ["/input"]}),
        pipeline=(
            ComponentSpec(type="first", parameters={"weight": 1}),
            ComponentSpec(type="second", parameters={"weight": 2}),
        ),
        writer=ComponentSpec(type="writer", parameters={"output_path": "/output"}),
    )

    _assert_recipe_and_plan_equivalent(yaml_recipe, python_recipe)

    plan = yaml_recipe.compile_plan(_registry())
    assert [group.stage_indexes for group in plan.physical_plan.groups] == [
        (0,),
        (1, 2),
        (3,),
    ]


def test_multi_pass_python_specs_and_yaml_compile_identical_segment_plan(tmp_path: Path) -> None:
    yaml_recipe = _load_yaml(
        tmp_path,
        """
name: equivalent_multi_pass
reader:
  type: reader
  paths: [/input]
pipeline:
  - first:
      weight: 1
  - converge:
      op: converge
      provider:
        type: inline_evidence
        fields:
          score: quality_score
      threshold: 0.9
  - second:
      weight: 2
writer:
  type: writer
  output_path: /output
""".strip(),
    )
    python_recipe = GovernSpec.from_specs(
        name="equivalent_multi_pass",
        reader=ComponentSpec(type="reader", parameters={"paths": ["/input"]}),
        pipeline=(
            ComponentSpec(type="first", parameters={"weight": 1}),
            ConvergeSpec(
                op="converge",
                provider=InlineEvidenceProjection(fields={"score": "quality_score"}),
                parameters={"threshold": 0.9},
            ),
            ComponentSpec(type="second", parameters={"weight": 2}),
        ),
        writer=ComponentSpec(type="writer", parameters={"output_path": "/output"}),
    )

    _assert_recipe_and_plan_equivalent(yaml_recipe, python_recipe)

    plan = yaml_recipe.compile_plan(_registry())
    assert plan.is_multi_pass is True
    assert len(plan.segments) == 3
    assert isinstance(plan.segments[1], ConvergeSegment)


def test_catalog_outputs_python_specs_and_yaml_compile_identical_plan(tmp_path: Path) -> None:
    yaml_recipe = _load_yaml(
        tmp_path,
        """
name: equivalent_catalog_contract
reader:
  type: reader
  paths: [/input]
pipeline:
  - first:
      weight: 1
    outputs:
      scores:
        - key: quality
          name: quality_score
          catalog_visible: true
      tags:
        - key: reviewed
          catalog_visible: true
writer:
  type: governance_sidecar
  format: parquet
  catalog:
    enabled: true
""".strip(),
    )
    python_recipe = GovernSpec.from_specs(
        name="equivalent_catalog_contract",
        reader=ComponentSpec(type="reader", parameters={"paths": ["/input"]}),
        pipeline=(
            ComponentSpec(
                type="first",
                parameters={"weight": 1},
                outputs=PipelineOutputs(
                    scores=(
                        PipelineOutputDeclaration("quality", "quality_score", catalog_visible=True),
                    ),
                    tags=(PipelineOutputDeclaration("reviewed", "reviewed", catalog_visible=True),),
                ),
            ),
        ),
        writer=ComponentSpec(
            type="governance_sidecar",
            parameters={
                "format": "parquet",
                "catalog": {"enabled": True},
            },
        ),
    )

    _assert_recipe_and_plan_equivalent(yaml_recipe, python_recipe)
    assert yaml_recipe.pipeline_outputs == PipelineOutputs(
        scores=(PipelineOutputDeclaration("quality", "quality_score", catalog_visible=True),),
        tags=(PipelineOutputDeclaration("reviewed", "reviewed", catalog_visible=True),),
    )
