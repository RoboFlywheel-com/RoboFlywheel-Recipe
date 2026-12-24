from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pytest

from recipe.common.core import (
    ComponentKind,
    ComponentRegistry,
    ConfigurationError,
    ContractError,
    DataInvariantError,
)
from recipe.common.core.models import DatasetManifest, Episode, EpisodeRef, SourceRef
from recipe.common.core.stage import PipelineStart, Stage, StageRole
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask, EpisodeTask
from recipe.govern.governance import GovernanceEpisodeState, GovernanceOutputType
from recipe.govern.pipeline.multipass.episode_state import (
    apply_converge_outputs,
    capture_episode_baseline,
    capture_episode_state,
    restore_episode_state,
)
from recipe.govern.pipeline.multipass.models import ConvergeOutputs
from recipe.govern.spec import GovernSpec, PipelineOutputDeclaration, PipelineOutputs
from recipe.govern.stages.writers import GovernanceSidecarWriter
from recipe.govern.stages.writers.governance import _apply_dataset_episode_governance


class _Source(Stage[PipelineStart, EpisodeTask]):
    def __init__(
        self,
        *,
        paths: list[str],
        semantic_map: dict[str, str],
        max_episodes_per_task: int = 1,
        max_frames_per_task: int | None = None,
    ) -> None:
        super().__init__(name="source", role=StageRole.SOURCE)

    def process(self, task: PipelineStart) -> EpisodeTask:
        raise NotImplementedError


class _Transport(Stage[EpisodeTask, EpisodeTask]):
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        scores=(
            PipelineOutputDeclaration("private_score", "private_score", governance_visible=False),
        ),
        tags=(PipelineOutputDeclaration("private_tag", "private_tag", governance_visible=False),),
        attributes=(
            PipelineOutputDeclaration(
                "private_payload",
                "private_payload",
                physical_type=GovernanceOutputType.STRING,
                governance_visible=False,
            ),
            PipelineOutputDeclaration(
                "public_value", "public_value", physical_type=GovernanceOutputType.STRING
            ),
        ),
    )

    def __init__(self) -> None:
        super().__init__(name="transport", role=StageRole.PROCESSOR)

    def process(self, task: EpisodeTask) -> EpisodeTask:
        return task


class _Converge:
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        attributes=(
            PipelineOutputDeclaration(
                "private_control",
                "private_control",
                physical_type=GovernanceOutputType.STRING,
                governance_visible=False,
            ),
        )
    )


def _recipe() -> tuple[GovernSpec, ComponentRegistry]:
    registry = ComponentRegistry()
    registry.register(name="source", kind=ComponentKind.READER, factory=_Source)
    registry.register(name="transport", kind=ComponentKind.OPERATOR, factory=_Transport)
    registry.register(name="control", kind=ComponentKind.CONVERGE_OP, factory=_Converge)
    registry.register(
        name="governance_sidecar",
        kind=ComponentKind.WRITER,
        factory=GovernanceSidecarWriter,
        dependencies={"faiss_index_coordinator": None},
    )
    recipe = GovernSpec.from_dict(
        {
            "name": "internal-outputs",
            "reader": {"type": "source", "paths": ["/synthetic"]},
            "pipeline": [
                {"transport": {}},
                {
                    "converge": {
                        "op": "control",
                        "provider": {
                            "type": "inline_evidence",
                            "fields": {"payload": "pipeline.0.transport"},
                        },
                    }
                },
            ],
            "writer": {"type": "governance_sidecar", "format": "jsonl"},
        }
    ).with_component_defaults(registry)
    return recipe, registry


def test_visibility_defaults_preserve_existing_serialization() -> None:
    output = PipelineOutputDeclaration("score", "score")
    assert output.to_dict() == {
        "catalog_visible": False,
        "key": "score",
        "name": "score",
        "required": False,
    }
    recipe, registry = _recipe()
    restored = GovernSpec.from_dict(recipe.to_dict())
    assert restored == recipe
    assert restored.with_component_defaults(registry) == recipe
    assert not restored.pipeline[0].outputs.scores[0].governance_visible


@pytest.mark.parametrize("invalid", [None, 0, "false"])
def test_governance_visibility_requires_boolean(invalid: Any) -> None:
    with pytest.raises(TypeError, match="governance_visible"):
        PipelineOutputDeclaration("value", "value", governance_visible=invalid)
    recipe, _ = _recipe()
    raw = recipe.to_dict()
    raw["pipeline"][0]["outputs"]["scores"][0]["governance_visible"] = invalid
    with pytest.raises(ConfigurationError, match="governance_visible"):
        GovernSpec.from_dict(raw)


def test_internal_output_cannot_be_catalog_visible() -> None:
    with pytest.raises(ConfigurationError, match="Catalog outputs"):
        PipelineOutputDeclaration("value", "value", catalog_visible=True, governance_visible=False)


@pytest.mark.parametrize("state", ["active", "failed", "filtered", "skipped"])
def test_declared_internal_outputs_survive_transport_but_not_public_projection(
    tmp_path: Path, state: str
) -> None:
    recipe, registry = _recipe()
    bound = recipe.bind(registry)
    schema, profile = recipe.resolve_governance_schema(bound)
    assert [item.physical_name for item in schema.outputs] == ["public_value"]
    assert profile.visible_outputs == ()
    writer = pickle.loads(pickle.dumps(bound.writer))
    manifest = DatasetManifest(
        "lerobot_v21",
        tmp_path.as_uri(),
        (tmp_path / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, "0", 0))
    plan = DatasetTaskPlan(manifest, (EpisodeRefTask.from_refs((ref,)),))
    writer.prepare(
        (plan,),
        run_id="visibility",
        governance_plan_fingerprint="a" * 64,
        governance_schema=schema,
        catalog_query_profile=profile,
    )
    episode = Episode(ref, metadata={"frame_count": 1, "fps": 1.0})
    baseline = capture_episode_baseline(episode)
    episode.record_score("private_score", 0.5, stage_name="transport")
    episode.add_tag("private_tag", stage_name="transport")
    episode.record_attribute("private_payload", "opaque", stage_name="transport")
    episode.record_attribute("public_value", "visible", stage_name="transport")
    episode.record_passed("transport")
    outputs = ConvergeOutputs(attributes=(("private_control", "committed"),))
    apply_converge_outputs(episode, stage_name="cv1", outputs=outputs)
    episode.record_passed("cv1")
    if state == "failed":
        episode.mark_failed("next", "failure before consumer")
    elif state == "filtered":
        episode.mark_filtered("next", "filter before consumer")
    elif state == "skipped":
        episode.mark_remaining_skipped("next", "skip before consumer")
    # Durable Task state retains evidence even when no consumer executes.
    snapshot = capture_episode_state(episode, baseline)
    episode = Episode(ref, metadata={"frame_count": 1, "fps": 1.0})
    restore_episode_state(episode, snapshot)
    assert any(item.name == "private_control" for item in episode.attributes)
    result = writer.process(EpisodeTask.from_episodes((episode,)))
    row = result.rows[0]
    assert row.episode_state is GovernanceEpisodeState(state)
    assert row.output_values == (("public_value", "visible"),)
    assert len(episode.attributes) == 3
    patches = {
        "transport": {
            "episode_governance": {
                episode.episode_uid: {
                    "scores": {"private_score": 0.9},
                    "tags": ["private_tag"],
                    "attributes": {"private_payload": "updated internal evidence"},
                }
            }
        }
    }
    assert (
        _apply_dataset_episode_governance(row, patches, internal_outputs=writer._internal_outputs)
        == row
    )
    wrong_stage = {"another_stage": patches["transport"]}
    with pytest.raises(DataInvariantError, match="undeclared"):
        _apply_dataset_episode_governance(
            row, wrong_stage, internal_outputs=writer._internal_outputs
        )
    episode.record_attribute("undeclared", "must not disappear", stage_name="transport")
    with pytest.raises(ContractError, match="undeclared Governance attribute"):
        writer.process(EpisodeTask.from_episodes((episode,)))
