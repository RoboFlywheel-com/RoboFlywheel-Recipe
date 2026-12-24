from __future__ import annotations

from dataclasses import replace

import pytest
from tests.stage_fixtures.example_derivation import ExampleDerivationOperator
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe.common.core import (
    Episode,
    EpisodeActivity,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.core.errors import ContractError, EpisodeDataError
from recipe.govern.governance.annotation import (
    AnnotationSegment,
    AnnotationTrack,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeAnnotation,
    EpisodeViewRef,
)
from recipe.govern.stages.operators import DerivationOperator, DerivationTask, OperatorProperties

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class SubtaskDerivationOperator(DerivationOperator):
    def __init__(self) -> None:
        super().__init__(
            name="subtask_derivation",
            version="1",
            parameters={"model": "stub-v1", "threshold": 0.5},
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )

    def derive_episode(self, parent: Episode) -> DerivationResult:
        annotation = EpisodeAnnotation(
            episode_index=parent.source_ref.source_order,
            fps=30,
            num_frames=parent.ref.frame_count or 1,
            tracks=(
                AnnotationTrack(
                    name="subtask",
                    kind="segment",
                    segments=(
                        AnnotationSegment(
                            label={"cn": None, "en": "pick object"},
                            start=0,
                            end=(parent.ref.frame_count or 1) - 1,
                        ),
                    ),
                ),
            ),
        )
        return DerivationResult.from_annotation(parent, annotation)


class EmptyDerivationOperator(SubtaskDerivationOperator):
    def derive_episode(self, parent: Episode) -> DerivationResult:
        del parent
        return DerivationResult(children=(), empty_reason="nothing detected")


class InvalidReturnOperator(SubtaskDerivationOperator):
    def derive_episode(self, parent: Episode) -> DerivationResult:
        del parent
        return None  # type: ignore[return-value]


class WrongParentOperator(SubtaskDerivationOperator):
    def derive_episode(self, parent: Episode) -> DerivationResult:
        return DerivationResult(
            children=(
                DerivedEpisodeSpec(
                    child_key="wrong-parent",
                    order=0,
                    view_ref=EpisodeViewRef(
                        parent_episode_uid="ep_other",
                        sample_start=0,
                        sample_end=1,
                    ),
                    field_patch={},
                    metadata_patch={},
                    media_patch={},
                ),
            )
        )


class DataFailureOperator(SubtaskDerivationOperator):
    def derive_episode(self, parent: Episode) -> DerivationResult:
        del parent
        raise EpisodeDataError("malformed annotation source")


def _episode(index: int = 0, *, frame_count: int | None = 10) -> Episode:
    return Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri="file:///datasets/example",
                episode_key=str(index),
                source_order=index,
            ),
            frame_count=frame_count,
        )
    )


def test_derivation_operator_carries_annotations_beside_episode_state() -> None:
    episode = _episode()

    result = SubtaskDerivationOperator().process(EpisodeTask.from_episodes([episode]))

    assert isinstance(result, DerivationTask)
    assert result.episodes == (episode,)
    assert len(result.derivations) == 1
    derivation = result.derivations[0]
    assert derivation.parent_episode_uid == episode.episode_uid
    assert derivation.parent_episode_index == 0
    assert derivation.dataset_uri == "file:///datasets/example"
    assert derivation.annotation_row_count == 1
    assert derivation.producer.to_dict() == {
        "name": "subtask_derivation",
        "parameters_sha256": "c78009b1fb0a009a68c41eae58b1e4d8a3cbd73eb89a582a2c3e5ad0647b9ee5",
        "version": "1",
    }
    assert episode.tags == {"derived"}
    assert episode.metadata == {}
    assert episode.governance[-1].outcome is GovernanceOutcome.PASSED
    assert episode.governance[-1].message == "annotation_rows=1"


def test_sparse_derivation_preserves_natural_parent_index():
    physical = _episode(2017)
    ref = EpisodeRef.from_source(replace(physical.source_ref, source_order=0), frame_count=10)
    result = ExampleDerivationOperator().process(EpisodeTask.from_episodes([Episode(ref)]))
    (derived,) = result.derivations
    assert derived.parent_episode_uid == physical.episode_uid
    assert derived.parent_episode_index == 2017


def test_derivation_task_survives_ordinary_operator_without_fan_out() -> None:
    episode = _episode()
    derived = SubtaskDerivationOperator().process(EpisodeTask.from_episodes([episode]))

    output = ExampleTagOperator(tag="reviewed").process(derived)

    assert output is derived
    assert isinstance(output, DerivationTask)
    assert len(output.derivations) == 1
    assert output.episodes == (episode,)
    assert episode.tags == {"derived", "reviewed"}


def test_multiple_derivation_operators_append_distinct_producer_results() -> None:
    episode = _episode()
    first = SubtaskDerivationOperator().process(EpisodeTask.from_episodes([episode]))
    second_operator = EmptyDerivationOperator()
    second_operator.producer = second_operator.producer.__class__.from_parameters(
        name="empty_derivation",
        version="1",
        parameters={},
    )
    second_operator.name = "empty_derivation"

    second = second_operator.process(first)

    assert [item.producer.name for item in second.derivations] == [
        "subtask_derivation",
        "empty_derivation",
    ]
    assert second.derivations[1].annotation_row_count == 1


def test_inactive_episode_is_skipped_without_derivation_output() -> None:
    episode = _episode()
    episode.mark_filtered("pre_filter", "not eligible")

    result = SubtaskDerivationOperator().process(EpisodeTask.from_episodes([episode]))

    assert result.derivations == ()
    assert episode.governance[-1].outcome is GovernanceOutcome.SKIPPED
    assert episode.governance[-1].stage_name == "subtask_derivation"


def test_episode_data_error_marks_parent_failed() -> None:
    episode = _episode()

    result = DataFailureOperator().process(EpisodeTask.from_episodes([episode]))

    assert result.derivations == ()
    assert episode.activity is EpisodeActivity.INACTIVE
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert episode.governance[-1].message == "malformed annotation source"


def test_derivation_operator_rejects_invalid_contract_results() -> None:
    with pytest.raises(ContractError, match="must return DerivationResult"):
        InvalidReturnOperator().process(EpisodeTask.from_episodes([_episode()]))

    with pytest.raises(ContractError, match="another parent"):
        WrongParentOperator().process(EpisodeTask.from_episodes([_episode()]))


def test_derivation_operator_properties_keep_phase_one_deterministic_and_pure() -> None:
    valid = OperatorProperties(
        deterministic=True,
        idempotent=True,
        has_side_effects=False,
        allows_retry=True,
    )
    with pytest.raises(ValueError, match="deterministic"):
        DerivationOperatorForConstructorTest(
            properties=OperatorProperties(
                deterministic=False,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            )
        )
    with pytest.raises(ValueError, match="has_side_effects"):
        DerivationOperatorForConstructorTest(
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=True,
                allows_retry=True,
            )
        )

    operator = DerivationOperatorForConstructorTest(properties=valid)
    assert operator.fusion_barrier is True


def test_example_derivation_emits_one_full_frame_segment() -> None:
    episode = _episode(frame_count=10)

    result = ExampleDerivationOperator(
        label_en="Pick the block.",
        label_cn="抓取方块。",
    ).process(EpisodeTask.from_episodes([episode]))

    assert len(result.derivations) == 1
    derivation = result.derivations[0]
    assert derivation.producer.name == "example_derivation"
    assert len(derivation.result.children) == 1
    child = derivation.result.children[0]
    assert child.view_ref == EpisodeViewRef(
        parent_episode_uid=episode.episode_uid,
        sample_start=0,
        sample_end=10,
    )
    assert child.payload["metadata_patch"] == {
        "annotation": {
            "fps": 30,
            "label": {"cn": "抓取方块。", "en": "Pick the block."},
            "num_frames": 10,
            "source_range": {"end": 9, "start": 0},
            "time_ref": {"type": "frame"},
            "track": {"kind": "segment", "name": "subtask"},
        }
    }


def test_example_derivation_marks_episode_failed_without_frame_count() -> None:
    episode = _episode(frame_count=None)

    result = ExampleDerivationOperator().process(EpisodeTask.from_episodes([episode]))

    assert result.derivations == ()
    assert episode.activity is EpisodeActivity.INACTIVE
    assert episode.governance[-1].outcome is GovernanceOutcome.FAILED
    assert episode.governance[-1].message == ("example_derivation requires a positive frame_count")


class DerivationOperatorForConstructorTest(DerivationOperator):
    def __init__(self, *, properties: OperatorProperties) -> None:
        super().__init__(
            name="constructor_test",
            version="1",
            parameters={},
            properties=properties,
        )

    def derive_episode(self, parent: Episode) -> DerivationResult:
        del parent
        return DerivationResult(children=(), empty_reason="empty")
