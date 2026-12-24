from functools import partial
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from recipe.common.core import (
    ComponentKind,
    ComponentRegistry,
    ConfigurationError,
    FailureAction,
)
from recipe.common.core.stage import PipelineStart, Stage, StageRole
from recipe.common.core.tasks import EpisodeTaskPackingConfig
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.pipeline import Pipeline
from recipe.govern.pipeline.multipass import InlineEvidenceProjection
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import (
    ComponentSpec,
    ConvergeSpec,
    GovernSpec,
    PipelineOutputDeclaration,
    PipelineOutputs,
)

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class ReaderStage(Stage[PipelineStart, dict[str, Any]]):
    def __init__(
        self,
        *,
        paths: list[str],
        semantic_map: dict[str, str],
        max_episodes_per_task: int,
        max_frames_per_task: int | None,
    ) -> None:
        super().__init__(name="reader", role=StageRole.SOURCE)
        self.paths = paths
        self.semantic_map = semantic_map
        self.max_episodes_per_task = max_episodes_per_task
        self.max_frames_per_task = max_frames_per_task

    def process(self, task: PipelineStart) -> dict[str, Any]:
        return {"paths": self.paths}


class OperatorStage(Stage[dict[str, Any], dict[str, Any]]):
    def __init__(self, *, threshold: float) -> None:
        super().__init__(name="operator", role=StageRole.PROCESSOR)
        self.threshold = threshold

    def process(self, task: dict[str, Any]) -> dict[str, Any]:
        task["threshold"] = self.threshold
        return task


class WriterStage(Stage[dict[str, Any], dict[str, Any]]):
    def __init__(self, *, output_path: str) -> None:
        super().__init__(name="writer", role=StageRole.SINK)
        self.output_path = output_path

    def process(self, task: dict[str, Any]) -> dict[str, Any]:
        task["output_path"] = self.output_path
        return task


class ThresholdConverge:
    def __init__(self, *, threshold: float) -> None:
        self.threshold = threshold


def recipe_mapping() -> dict[str, Any]:
    return {
        "name": "quality",
        "reader": {
            "type": "lerobot",
            "paths": ["/datasets/input"],
            "semantic_map": {"observation.state": "state"},
        },
        "pipeline": [{"quality_gate": {"threshold": 0.5}}],
        "writer": {"type": "lerobot_writer", "output_path": "/datasets/output"},
    }


def registry() -> ComponentRegistry:
    result = ComponentRegistry()
    result.register(name="lerobot", kind=ComponentKind.READER, factory=ReaderStage)
    result.register(name="quality_gate", kind=ComponentKind.OPERATOR, factory=OperatorStage)
    result.register(name="lerobot_writer", kind=ComponentKind.WRITER, factory=WriterStage)
    return result


def multi_pass_recipe_mapping() -> dict[str, Any]:
    raw = recipe_mapping()
    raw["pipeline"] = [
        {"quality_gate": {"threshold": 0.5}},
        {
            "converge": {
                "op": "trajectory_dedup",
                "provider": {"type": "inline_evidence", "fields": {"score": "quality_score"}},
                "threshold": 0.9,
            }
        },
    ]
    return raw


def multi_pass_registry() -> ComponentRegistry:
    result = registry()
    result.register(
        name="trajectory_dedup",
        kind=ComponentKind.CONVERGE_OP,
        factory=ThresholdConverge,
    )
    return result


def test_recipe_yaml_round_trip_and_pipeline_compilation(tmp_path: Path) -> None:
    recipe = GovernSpec.from_dict(recipe_mapping())
    path = tmp_path / "recipe.yaml"

    recipe.to_yaml(path)
    loaded = GovernSpec.from_yaml(path)
    pipeline = loaded.compile_pipeline(registry())

    assert loaded == recipe
    assert "max_episodes_per_task" not in loaded.reader.parameters
    assert "max_frames_per_task" not in loaded.reader.parameters
    assert loaded.with_execution_settings().reader.parameters["max_episodes_per_task"] == 100
    assert loaded.failure_policy.max_attempts == 3
    assert loaded.to_dict()["materialization"] == {"source_passthrough": "none"}
    assert loaded.to_dict()["failure_policy"]["exhausted_action"] == "terminate"
    assert isinstance(pipeline, Pipeline)
    assert [stage.role for stage in pipeline.stages] == [
        StageRole.SOURCE,
        StageRole.PROCESSOR,
        StageRole.SINK,
    ]
    assert pipeline.process([PipelineStart()]) == (
        {
            "paths": ["/datasets/input"],
            "threshold": 0.5,
            "output_path": "/datasets/output",
        },
    )


@pytest.mark.parametrize("legacy_column", [False, True])
def test_episode_format_report_does_not_use_governance_columns(legacy_column: bool) -> None:
    output_key = "episode_format_report_json"
    stage: dict[str, Any] = {"episode_format_validation": {"emit_format_report": True}}
    if legacy_column:
        stage["outputs"] = {"attributes": [{"key": output_key, "type": "string"}]}
    recipe = GovernSpec.from_dict(
        {
            "name": "qc-details",
            "reader": {"type": "lerobot", "paths": ["/dataset"]},
            "pipeline": [stage],
            "writer": {"type": "governance_sidecar"},
        }
    )
    registry = create_builtin_registry()
    if legacy_column:
        with pytest.raises(ConfigurationError, match=output_key):
            recipe.validate_registry(registry)
    else:
        recipe.validate_registry(registry)


@pytest.mark.parametrize("enabled", [None, False, True])
@pytest.mark.parametrize("explicit_scores", [False, True])
def test_video_quality_resolves_stream_scores_column(
    enabled: bool | None, explicit_scores: bool
) -> None:
    stage: dict[str, Any] = {"video_quality": {}}
    if enabled is not None:
        stage["video_quality"]["emit_stream_scores"] = enabled
    if explicit_scores:
        stage["outputs"] = {"scores": ["video_blur_score"]}
    recipe = GovernSpec.from_dict(
        {
            "name": "video-qc-scores",
            "reader": {"type": "lerobot", "paths": ["/dataset"]},
            "pipeline": [stage],
            "writer": {"type": "governance_sidecar"},
        }
    )

    effective = recipe.with_component_defaults(create_builtin_registry())
    outputs = effective.pipeline[0].outputs
    assert outputs.score_keys == (("video_blur_score",) if explicit_scores else ())
    if enabled is False:
        assert outputs.attribute_keys == ()
    else:
        assert outputs.attribute_keys == ("video_quality_stream_scores_json",)
        assert outputs.attributes[0].physical_type is GovernanceOutputType.STRING
        assert outputs.attributes[0].required is False
        assert outputs.attributes[0].catalog_visible is False


@pytest.mark.parametrize("stage_name", ["video_quality", "customer_video_quality"])
@pytest.mark.parametrize(
    "case",
    [
        "enabled",
        "disabled",
        "missing_outputs",
        "disabled_with_outputs",
        "count_only",
        "json_only",
        "wrong_count_type",
        "wrong_json_type",
        "required",
        "wrong_kind",
    ],
)
def test_video_quality_frame_change_outputs_are_checked_before_execution(
    case: str, stage_name: str
) -> None:
    from recipe.govern.stages.operators.video_quality import VideoQualityOperator

    components = create_builtin_registry()
    if stage_name != "video_quality":
        components.register(
            name=stage_name,
            kind=ComponentKind.OPERATOR,
            factory=VideoQualityOperator,
            dependencies={"media_accessor_factory": None},
        )
    attributes: list[dict[str, Any]] = [
        {"key": "video_frame_change_candidate_count", "type": "int64"},
        {"key": "video_frame_change_candidates_json", "type": "string"},
    ]
    scores = []
    enabled = case not in {"disabled", "disabled_with_outputs"}
    if case in {"disabled", "missing_outputs"}:
        attributes = []
    elif case == "count_only":
        attributes = attributes[:1]
    elif case == "json_only":
        attributes = attributes[1:]
    elif case == "wrong_count_type":
        attributes[0]["type"] = "float64"
    elif case == "wrong_json_type":
        attributes[1]["type"] = "int64"
    elif case == "required":
        attributes[0]["required"] = True
    elif case == "wrong_kind":
        scores = ["video_frame_change_candidate_count"]
        attributes = attributes[1:]
    stage: dict[str, Any] = {
        stage_name: {"emit_frame_change_candidates": enabled},
    }
    if attributes or scores:
        stage["outputs"] = {"attributes": attributes, "scores": scores}
    recipe = GovernSpec.from_dict(
        {
            "name": "frame-change",
            "reader": {"type": "lerobot", "paths": ["/dataset"]},
            "pipeline": [stage],
            "writer": {"type": "governance_sidecar"},
        }
    )
    if case in {"enabled", "disabled"}:
        recipe.validate_registry(components)
    else:
        with pytest.raises(ConfigurationError, match="frame_change_candidates"):
            recipe.validate_registry(components)


@pytest.mark.parametrize(
    "kind", [ComponentKind.OPERATOR, ComponentKind.STAGE, ComponentKind.AGGREGATE]
)
@pytest.mark.parametrize(
    "bound, explicit, declared, valid",
    [
        ({}, {}, True, True),
        ({"emit_detail": False, "threshold": 0.7}, {}, False, True),
        ({"emit_detail": False}, {"emit_detail": True, "threshold": 0.8}, True, True),
        ({}, {}, False, False),
    ],
)
def test_stage_output_validator_uses_effective_parameters_without_constructing(
    kind: ComponentKind,
    bound: dict[str, Any],
    explicit: dict[str, Any],
    declared: bool,
    valid: bool,
) -> None:
    calls: list[tuple[dict[str, Any], PipelineOutputs]] = []

    class SelfContainedStage:
        def __init__(self, *, threshold: float = 0.5, emit_detail: bool = True) -> None:
            raise AssertionError("static validation constructed the Stage")

        @staticmethod
        def validate_governance_outputs(
            *, parameters: dict[str, Any], outputs: PipelineOutputs
        ) -> None:
            calls.append((parameters, outputs))
            if parameters["emit_detail"] != any(
                output.key == "probe_detail" for output in outputs.attributes
            ):
                raise ValueError("probe_detail must match emit_detail")

    components = create_builtin_registry()
    components.register(
        name="self_contained", kind=kind, factory=partial(SelfContainedStage, **bound)
    )
    entry: dict[str, Any] = {"self_contained": explicit}
    if declared:
        entry["outputs"] = {"attributes": [{"key": "probe_detail", "type": "string"}]}
    raw: dict[str, Any] = {
        "name": "output-validation",
        "reader": {"type": "lerobot", "paths": ["/dataset"]},
        "pipeline": [{"example_tag": {"tag": "unchanged"}}],
        "writer": {"type": "governance_sidecar"},
    }
    if kind is ComponentKind.STAGE:
        raw["reader"]["dataset_pipeline"] = [entry]
    elif kind is ComponentKind.AGGREGATE:
        raw["aggregate"] = [entry]
    else:
        raw["pipeline"] = [entry]
    recipe = GovernSpec.from_dict(raw)
    if valid:
        recipe.validate_registry(components)
    else:
        with pytest.raises(ConfigurationError, match="self_contained.*probe_detail") as error:
            recipe.validate_registry(components)
        assert isinstance(error.value.__cause__, ValueError)
    assert len(calls) == 1
    assert calls[0][0] == {"threshold": 0.5, "emit_detail": True, **bound, **explicit}
    assert bool(calls[0][1].attributes) == declared


def test_stage_output_validator_preserves_unrelated_failures() -> None:
    class BrokenStage:
        @staticmethod
        def validate_governance_outputs(**kwargs: Any) -> None:
            raise RuntimeError("broken output validator")

    components = create_builtin_registry()
    components.register(name="broken_output", kind=ComponentKind.OPERATOR, factory=BrokenStage)
    recipe = GovernSpec.from_dict(
        {
            "name": "broken-output",
            "reader": {"type": "lerobot", "paths": ["/dataset"]},
            "pipeline": [{"broken_output": {}}],
            "writer": {"type": "governance_sidecar"},
        }
    )
    with pytest.raises(RuntimeError, match="broken output validator"):
        recipe.validate_registry(components)


@pytest.mark.parametrize("converge", [False, True])
@pytest.mark.parametrize("parameters,expected", [({}, "bound"), ({"key": "override"}, "override")])
def test_dynamic_output_defaults_use_effective_constructor_parameters(
    converge: bool, parameters: dict[str, str], expected: str
) -> None:
    class Scorer:
        def __init__(self, *, key: str) -> None:
            self.key = key

        @staticmethod
        def default_governance_outputs(parameters: dict[str, str]) -> PipelineOutputs:
            key = parameters["key"]
            return PipelineOutputs(scores=(PipelineOutputDeclaration(key=key, physical_name=key),))

    components = registry()
    components.register(
        name="scorer",
        kind=ComponentKind.CONVERGE_OP if converge else ComponentKind.OPERATOR,
        factory=partial(Scorer, key="bound"),
    )
    raw = recipe_mapping()
    if converge:
        raw["pipeline"].append(
            {
                "converge": {
                    "op": "scorer",
                    "provider": {"type": "inline_evidence", "fields": {"uid": "episode_uid"}},
                    **parameters,
                }
            }
        )
    else:
        raw["pipeline"].append({"scorer": parameters})
    spec = GovernSpec.from_dict(raw).with_component_defaults(components)
    spec.validate_registry(components)
    assert spec.pipeline[-1].outputs.score_keys == (expected,)
    scorer = spec.bind(components).pipeline_components[-1].component
    assert scorer._selected_governance_outputs == {("scores", expected)}


def test_video_quality_frame_change_threshold_changes_plan_identity() -> None:
    raw = {
        "name": "frame-change",
        "reader": {"type": "lerobot", "paths": ["/dataset"]},
        "pipeline": [{"video_quality": {"frame_change_threshold": 25.0}}],
        "writer": {"type": "governance_sidecar"},
    }
    first = GovernSpec.from_dict(raw).compile_plan(create_builtin_registry())
    raw["pipeline"][0]["video_quality"]["frame_change_threshold"] = 30.0
    second = GovernSpec.from_dict(raw).compile_plan(create_builtin_registry())
    assert first.fingerprint != second.fingerprint


def test_deployment_task_packing_changes_effective_plan_identity() -> None:
    recipe = GovernSpec.from_yaml("tests/fixtures/recipes/govern_oss.yaml")
    registry = create_builtin_registry()
    first = recipe.with_execution_settings(
        task_packing=EpisodeTaskPackingConfig(max_episodes_per_task=100),
        governance_format="parquet",
    )
    second = recipe.with_execution_settings(
        task_packing=EpisodeTaskPackingConfig(max_episodes_per_task=1000),
        governance_format="parquet",
    )

    assert "max_episodes_per_task" not in recipe.to_dict()["reader"]
    assert "format" not in recipe.to_dict()["writer"]
    assert first.compile_plan(registry).fingerprint != second.compile_plan(registry).fingerprint
    assert second.to_dict()["reader"]["max_episodes_per_task"] == 1000
    assert second.to_dict()["writer"]["format"] == "parquet"


def test_deployment_format_rejects_conflicting_legacy_recipe_value() -> None:
    raw = GovernSpec.from_yaml("tests/fixtures/recipes/govern_oss.yaml").to_dict()
    raw["writer"]["catalog"]["enabled"] = False
    raw["writer"]["format"] = "jsonl"
    recipe = GovernSpec.from_dict(raw)

    with pytest.raises(ConfigurationError, match="writer.format conflicts"):
        recipe.with_execution_settings(governance_format="parquet")


def test_recipe_materialization_source_passthrough_is_explicit_and_strict() -> None:
    raw = recipe_mapping()
    raw["materialization"] = {"source_passthrough": "all"}

    recipe = GovernSpec.from_dict(raw)

    assert recipe.materialization.source_passthrough.value == "all"
    assert recipe.to_dict()["materialization"] == {"source_passthrough": "all"}

    raw["materialization"] = {"source_passthrough": "sometimes"}
    with pytest.raises(ConfigurationError, match="'none' or 'all'"):
        GovernSpec.from_dict(raw)


@pytest.mark.parametrize(
    "artifact",
    [
        {"key": "derived", "path": "payload.bin"},
        {"file": "payload.bin", "kind": "media"},
        {"scope": "dataset", "format": "mp4", "store": "outputs"},
        {"reuse": True},
    ],
)
def test_recipe_rejects_dataset_artifact_output_declarations(artifact: dict[str, object]) -> None:
    raw = recipe_mapping()
    raw["pipeline"] = [
        {
            "quality_gate": {"threshold": 0.5},
            "outputs": {"artifacts": [artifact]},
        }
    ]

    with pytest.raises(ConfigurationError, match="unknown fields: artifacts"):
        GovernSpec.from_dict(raw)


def test_recipe_yaml_resolves_local_paths_against_recipe_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe_directory = tmp_path / "configuration"
    recipe_directory.mkdir()
    path = recipe_directory / "recipe.yaml"
    raw = recipe_mapping()
    raw["reader"]["paths"] = ["../datasets"]
    raw["pipeline"] = [
        {
            "converge": {
                "op": "trajectory_dedup",
                "provider": {
                    "type": "candidate_graph",
                    "manifest_path": "../providers/candidates.json",
                    "manifest_digest": "a" * 64,
                    "payload_schema_name": "recipe.candidate_pairs",
                    "payload_schema_version": "1",
                },
            }
        }
    ]
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    unrelated_cwd = tmp_path / "unrelated"
    unrelated_cwd.mkdir()
    monkeypatch.chdir(unrelated_cwd)

    loaded = GovernSpec.from_yaml(path)

    assert loaded.reader.parameters["paths"] == [str((tmp_path / "datasets").resolve())]
    assert isinstance(loaded.pipeline[0], ConvergeSpec)
    assert loaded.pipeline[0].provider.to_dict()["manifest_path"] == str(
        (tmp_path / "providers/candidates.json").resolve()
    )


def test_recipe_yaml_preserves_reader_object_storage_uris(tmp_path: Path) -> None:
    path = tmp_path / "recipe.yaml"
    raw = recipe_mapping()
    raw["reader"]["paths"] = ["oss://dataset-bucket/collection"]
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    loaded = GovernSpec.from_yaml(path)

    assert loaded.reader.parameters["paths"] == ["oss://dataset-bucket/collection"]


def test_recipe_reader_paths_have_stable_order_and_remove_duplicates() -> None:
    raw = recipe_mapping()
    raw["reader"]["paths"] = [
        "oss://bucket-b/input/",
        "oss://bucket-a/input",
        "oss://bucket-b/input",
    ]

    recipe = GovernSpec.from_dict(raw)

    assert recipe.reader_paths == ("oss://bucket-a/input", "oss://bucket-b/input")
    reordered = recipe_mapping()
    reordered["reader"]["paths"] = list(reversed(recipe.reader_paths))
    assert GovernSpec.from_dict(reordered).to_dict() == recipe.to_dict()


def test_repeat_benchmark_reader_keeps_path_multiplicity() -> None:
    raw = recipe_mapping()
    raw["reader"]["type"] = "lerobot_repeat_benchmark"
    raw["reader"]["paths"] = [
        "oss://bucket-b/input/",
        "oss://bucket-a/input",
        "oss://bucket-b/input",
    ]

    recipe = GovernSpec.from_dict(raw)

    assert recipe.reader_paths == (
        "oss://bucket-a/input",
        "oss://bucket-b/input",
        "oss://bucket-b/input",
    )
    assert GovernSpec.from_dict(recipe.to_dict()) == recipe


@pytest.mark.parametrize(
    ("reader_type", "expected_count"),
    [("lerobot", 1), ("lerobot_repeat_benchmark", 2), ("unknown_reader", 1)],
)
def test_unbound_reader_source_roots_after_relative_yaml_resolution(
    reader_type: str, expected_count: int, tmp_path: Path
) -> None:
    raw = recipe_mapping()
    raw["reader"].update(type=reader_type, paths=["./data", "data"])
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(raw))

    recipe = GovernSpec.from_yaml(path)

    assert recipe.reader_paths == (str(tmp_path / "data"),) * expected_count
    assert GovernSpec.from_dict(recipe.to_dict()).to_dict() == recipe.to_dict()


@pytest.mark.parametrize("revisions", [{}, {"oss://bucket/input": "v1"}])
def test_benchmark_rejects_even_empty_revisions_at_unbound_parse(revisions) -> None:
    raw = recipe_mapping()
    raw["reader"].update(type="lerobot_repeat_benchmark", revisions=revisions)
    with pytest.raises(ConfigurationError, match="benchmark Reader does not support revisions"):
        GovernSpec.from_dict(raw)

    raw["reader"]["type"] = "unknown_reader"
    assert GovernSpec.from_dict(raw).reader.parameters["revisions"] == revisions


@pytest.mark.parametrize("schema_version", ["0.0", "0.1", "0.2", "unknown"])
def test_govern_rejects_legacy_recipe_metadata(schema_version: str) -> None:
    raw = recipe_mapping()
    raw["recipe"] = {"name": "legacy", "schema_version": schema_version}
    with pytest.raises(ConfigurationError, match="unknown fields.*recipe"):
        GovernSpec.from_dict(raw)


@pytest.mark.parametrize("schema_version", [None, "", 1])
def test_govern_rejects_an_independent_document_version(schema_version: object) -> None:
    raw = recipe_mapping()
    raw["schema_version"] = schema_version
    with pytest.raises(ConfigurationError, match="unknown fields.*schema_version"):
        GovernSpec.from_dict(raw)


def test_govern_direct_construction_has_no_leaf_version() -> None:
    canonical = GovernSpec.from_dict(recipe_mapping())
    with pytest.raises(TypeError, match="schema_version"):
        GovernSpec(
            name=canonical.name,
            schema_version="0.1",
            reader=canonical.reader,
            pipeline=canonical.pipeline,
            writer=canonical.writer,
        )


def test_recipe_from_specs_uses_current_schema_and_canonical_defaults() -> None:
    recipe = GovernSpec.from_specs(
        name="quality",
        reader=ComponentSpec(
            type="lerobot",
            parameters={
                "paths": ["/datasets/input"],
                "semantic_map": {"observation.state": "state"},
            },
        ),
        pipeline=(ComponentSpec(type="quality_gate", parameters={"threshold": 0.5}),),
        writer=ComponentSpec(
            type="lerobot_writer",
            parameters={"output_path": "/datasets/output"},
        ),
    )

    assert recipe == GovernSpec.from_dict(recipe_mapping())
    assert "recipe" not in recipe.to_dict() and "schema_version" not in recipe.to_dict()
    assert "max_episodes_per_task" not in recipe.reader.parameters
    assert recipe.with_execution_settings().reader.parameters["max_episodes_per_task"] == 100
    assert recipe.with_execution_settings().reader.parameters["max_frames_per_task"] is None


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda raw: raw["reader"].update({"paths": "/dataset"}), "non-empty list"),
        (lambda raw: raw.update({"backend": "ray"}), "unknown fields"),
        (
            lambda raw: raw["pipeline"][0]["quality_gate"].update(
                {"cluster_address": "ray://cluster"}
            ),
            "execution-environment",
        ),
        (lambda raw: raw["writer"].update({"mode": "append"}), "not implemented"),
    ],
)
def test_recipe_rejects_invalid_or_environment_configuration(mutation: Any, message: str) -> None:
    raw = recipe_mapping()
    mutation(raw)

    with pytest.raises(ConfigurationError, match=message):
        GovernSpec.from_dict(raw)


def test_recipe_resolves_all_names_before_constructing_components() -> None:
    recipe = GovernSpec.from_dict(recipe_mapping())
    incomplete = ComponentRegistry()
    incomplete.register(name="lerobot", kind=ComponentKind.READER, factory=ReaderStage)

    with pytest.raises(ConfigurationError, match="unknown operator"):
        recipe.bind(incomplete)


def test_robot_alignment_requires_an_existing_contract(tmp_path: Path) -> None:
    raw = recipe_mapping()
    path = tmp_path / "alignment.json"
    raw["pipeline"] = [{"robot_alignment": {"alignment_path": str(path)}}]

    with pytest.raises(ConfigurationError, match="alignment.*input file does not exist"):
        GovernSpec.from_dict(raw).validate_registry(create_builtin_registry())


def test_bound_components_compile_pipeline_with_the_same_instances() -> None:
    recipe = GovernSpec.from_dict(recipe_mapping())
    components = recipe.bind(registry())

    pipeline = components.compile_pipeline(name=recipe.name)

    assert pipeline.stages[0] is components.reader
    assert pipeline.stages[1:-1] == components.operators
    assert pipeline.stages[-1] is components.writer


def test_recipe_parses_explicit_skip_policy() -> None:
    raw = recipe_mapping()
    raw["failure_policy"] = {
        "allow_skip": True,
        "exhausted_action": "skip",
        "max_attempts": 2,
    }

    recipe = GovernSpec.from_dict(raw)

    assert recipe.failure_policy.max_attempts == 2
    assert recipe.failure_policy.allow_skip is True
    assert recipe.failure_policy.exhausted_action is FailureAction.SKIP


def test_recipe_rejects_invalid_failure_policy_before_binding() -> None:
    raw = recipe_mapping()
    raw["failure_policy"] = {"max_attempts": 0}

    with pytest.raises(ConfigurationError, match="max_attempts"):
        GovernSpec.from_dict(raw)


def test_recipe_yaml_round_trip_preserves_converge_entry(tmp_path: Path) -> None:
    recipe = GovernSpec.from_dict(multi_pass_recipe_mapping())
    path = tmp_path / "multi-pass.yaml"

    recipe.to_yaml(path)
    loaded = GovernSpec.from_yaml(path)

    assert loaded == recipe
    assert isinstance(loaded.pipeline[1], ConvergeSpec)
    assert loaded.pipeline[1].op == "trajectory_dedup"
    assert loaded.pipeline[1].parameters == {"threshold": 0.9}
    assert isinstance(loaded.pipeline[1].provider, InlineEvidenceProjection)
    assert loaded.pipeline[1].provider.fields == {"score": "quality_score"}
    assert loaded.to_dict()["pipeline"][1] == {
        "converge": {
            "op": "trajectory_dedup",
            "provider": {
                "type": "inline_evidence",
                "fields": {"score": "quality_score"},
            },
            "threshold": 0.9,
        }
    }


def test_converge_spec_rejects_ambiguous_op_parameter() -> None:
    with pytest.raises(ConfigurationError, match="reserved fields: op"):
        ConvergeSpec(
            op="trajectory_dedup",
            provider=InlineEvidenceProjection(fields={"score": "quality_score"}),
            parameters={"op": "another_component"},
        )


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        (None, r"pipeline\[1\]\.converge\.provider must be a mapping"),
        ({"type": "feature_artifact", "fields": {"score": "quality_score"}}, "not implemented"),
        ({"type": "inline_evidence", "fields": {}}, "non-empty mapping"),
        ({"type": "inline_evidence", "fields": {1: "quality_score"}}, "string keys"),
        ({"type": "inline_evidence", "fields": {"score": 1}}, "metadata keys"),
        (
            {
                "type": "inline_evidence",
                "fields": {"score": "quality_score"},
                "hidden": True,
            },
            "unknown fields",
        ),
    ],
)
def test_recipe_rejects_invalid_converge_provider(provider: object, message: str) -> None:
    raw = multi_pass_recipe_mapping()
    converge = raw["pipeline"][1]["converge"]
    if provider is None:
        del converge["provider"]
    else:
        converge["provider"] = provider

    with pytest.raises(ConfigurationError, match=message):
        GovernSpec.from_dict(raw)


def test_recipe_requires_converge_op_registration_kind() -> None:
    recipe = GovernSpec.from_dict(multi_pass_recipe_mapping())
    wrong_kind = registry()
    wrong_kind.register(
        name="trajectory_dedup",
        kind=ComponentKind.OPERATOR,
        factory=ThresholdConverge,
    )

    with pytest.raises(ConfigurationError, match="not 'converge_op'"):
        recipe.bind(wrong_kind)


def test_multi_pass_recipe_compiles_plan_but_not_flat_pipeline() -> None:
    recipe = GovernSpec.from_dict(multi_pass_recipe_mapping())
    components = recipe.bind(multi_pass_registry())

    with pytest.raises(ConfigurationError, match="multiple segments"):
        components.compile_pipeline(name=recipe.name)

    plan = recipe.compile_plan(multi_pass_registry())

    assert plan.is_multi_pass is True


def test_recipe_rejects_adjacent_converge_entries() -> None:
    raw = recipe_mapping()
    raw["pipeline"] = [
        {
            "converge": {
                "op": "first",
                "provider": {"type": "inline_evidence", "fields": {"score": "quality_score"}},
            }
        },
        {
            "converge": {
                "op": "second",
                "provider": {"type": "inline_evidence", "fields": {"score": "quality_score"}},
            }
        },
    ]

    with pytest.raises(
        ConfigurationError,
        match=r"pipeline\[1\].*pipeline\[0\]",
    ):
        GovernSpec.from_dict(raw)


def test_recipe_yaml_round_trip_preserves_candidate_graph_reference(tmp_path: Path) -> None:
    raw = multi_pass_recipe_mapping()
    raw["pipeline"][1]["converge"]["provider"] = {
        "type": "candidate_graph",
        "manifest_path": str(tmp_path / "candidate-manifest.json"),
        "manifest_digest": "a" * 64,
        "payload_schema_name": "recipe.candidate_pairs",
        "payload_schema_version": "1",
    }
    recipe = GovernSpec.from_dict(raw)
    path = tmp_path / "candidate-recipe.yaml"

    recipe.to_yaml(path)
    loaded = GovernSpec.from_yaml(path)

    assert loaded == recipe
    assert isinstance(loaded.pipeline[1], ConvergeSpec)
    provider = loaded.pipeline[1].provider
    assert provider.to_dict() == {
        "type": "candidate_graph",
        "manifest_path": str((tmp_path / "candidate-manifest.json").resolve()),
        "manifest_digest": "a" * 64,
        "payload_schema_name": "recipe.candidate_pairs",
        "payload_schema_version": "1",
    }


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        (
            {
                "type": "candidate_graph",
                "manifest_path": "/tmp/manifest.json",
                "manifest_digest": "short",
                "payload_schema_name": "recipe.candidate_pairs",
                "payload_schema_version": "1",
            },
            "lowercase sha256",
        ),
        (
            {
                "type": "candidate_graph",
                "manifest_path": "oss://bucket/manifest.json",
                "manifest_digest": "a" * 64,
                "payload_schema_name": "recipe.candidate_pairs",
                "payload_schema_version": "1",
            },
            "only POSIX/file",
        ),
        (
            {
                "type": "candidate_graph",
                "manifest_path": "/tmp/manifest.json",
                "manifest_digest": "a" * 64,
                "payload_schema_name": "recipe.candidate_pairs",
                "payload_schema_version": "1",
                "hidden": True,
            },
            "unknown fields: hidden",
        ),
    ],
)
def test_recipe_rejects_invalid_candidate_graph_reference(
    provider: dict[str, object],
    message: str,
) -> None:
    raw = multi_pass_recipe_mapping()
    raw["pipeline"][1]["converge"]["provider"] = provider

    with pytest.raises(ConfigurationError, match=message):
        GovernSpec.from_dict(raw)


def test_recipe_parses_pipeline_outputs_and_catalog_visibility() -> None:
    raw = recipe_mapping()
    raw["pipeline"] = [
        {
            "quality_gate": {"threshold": 0.5},
            "outputs": {
                "scores": [
                    {
                        "key": "quality",
                        "name": "quality_score",
                        "catalog_visible": True,
                    }
                ],
                "tags": [
                    {
                        "key": "reviewed",
                        "catalog_visible": True,
                        "required": True,
                    }
                ],
            },
        }
    ]
    raw["writer"] = {
        "type": "governance_sidecar",
        "format": "parquet",
        "catalog": {"enabled": True},
    }

    recipe = GovernSpec.from_dict(raw)

    assert recipe.pipeline_outputs.scores == (
        PipelineOutputDeclaration("quality", "quality_score", catalog_visible=True),
    )
    assert recipe.pipeline_outputs.tags == (
        PipelineOutputDeclaration("reviewed", "reviewed", catalog_visible=True, required=True),
    )
    serialized = recipe.to_dict()["pipeline"]
    assert serialized[0]["outputs"] == {
        "scores": [
            {
                "catalog_visible": True,
                "key": "quality",
                "name": "quality_score",
                "required": False,
            }
        ],
        "tags": [
            {
                "catalog_visible": True,
                "key": "reviewed",
                "name": "reviewed",
                "required": True,
            }
        ],
        "attributes": [],
    }


def test_pipeline_output_declaration_rejects_invalid_physical_name_immediately() -> None:
    with pytest.raises(
        ConfigurationError,
        match="pipeline output physical_name must match",
    ):
        PipelineOutputDeclaration("python-recipe-demo", "python-recipe-demo")


@pytest.mark.parametrize(
    ("catalog", "message"),
    [
        ({"enabled": True, "columns": []}, "unknown fields: columns"),
        ({}, "catalog.enabled must be a boolean"),
    ],
)
def test_recipe_rejects_invalid_catalog_configuration(
    catalog: dict[str, object], message: str
) -> None:
    raw = recipe_mapping()
    raw["writer"] = {
        "type": "governance_sidecar",
        "format": "parquet",
        "catalog": catalog,
    }

    with pytest.raises(ConfigurationError, match=message):
        GovernSpec.from_dict(raw)


def test_recipe_rejects_catalog_for_jsonl_governance() -> None:
    raw = recipe_mapping()
    raw["writer"] = {
        "type": "governance_sidecar",
        "format": "jsonl",
        "catalog": {"enabled": True},
    }

    with pytest.raises(ConfigurationError, match="requires writer.format: parquet"):
        GovernSpec.from_dict(raw)


def test_pipeline_outputs_are_not_passed_to_operator_constructor() -> None:
    raw = recipe_mapping()
    raw["pipeline"] = [
        {
            "quality_gate": {"threshold": 0.5},
            "outputs": {"scores": ["quality"]},
        }
    ]

    components = GovernSpec.from_dict(raw).bind(registry())

    assert isinstance(components.operators[0], OperatorStage)
    assert components.operators[0].threshold == 0.5


def test_converge_outputs_require_a_component_declaration() -> None:
    raw = multi_pass_recipe_mapping()
    raw["pipeline"][1]["outputs"] = {"scores": ["dedup_score"]}

    loaded = GovernSpec.from_dict(raw)
    with pytest.raises(ConfigurationError, match="does not declare governance outputs"):
        loaded.bind(multi_pass_registry())


@pytest.mark.parametrize("ratio", [None, 0, 0.05, 1, True, -0.01, 1.01, "0.05"])
def test_recipe_rejects_deployment_episode_failure_budget_before_binding(ratio):
    raw = recipe_mapping()
    raw["failure_policy"] = {"max_failed_episode_ratio": ratio}
    with pytest.raises(ConfigurationError, match=r"Deployment execution.max_failed_episode_ratio"):
        GovernSpec.from_dict(raw)


def test_typed_recipe_rejects_deployment_episode_failure_budget():
    from dataclasses import replace

    from recipe.common.core.errors import FailurePolicy

    recipe = GovernSpec.from_dict(recipe_mapping())
    with pytest.raises(ConfigurationError, match=r"Deployment execution.max_failed_episode_ratio"):
        replace(recipe, failure_policy=FailurePolicy(max_failed_episode_ratio=0.05))
    with pytest.raises(ConfigurationError, match=r"Deployment execution.max_failed_episode_ratio"):
        GovernSpec.from_specs(
            name=recipe.name,
            reader=recipe.reader,
            pipeline=recipe.pipeline,
            writer=recipe.writer,
            failure_policy=FailurePolicy(max_failed_episode_ratio=0.05),
        )
