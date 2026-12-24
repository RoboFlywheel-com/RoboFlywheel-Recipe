import pytest
from tests.contract.support.operator_contracts import (
    EpisodeTaskFactory,
    assert_operator_is_deterministic,
    assert_single_stage_outcome,
)
from tests.contract.support.operator_contracts import (
    make_episode_task as make_task,
)
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe.common.core import (
    ContractError,
    Episode,
    EpisodeDataError,
    EpisodeTask,
    FailurePolicy,
    GovernanceOutcome,
    TransientIOError,
)
from recipe.executor import StageAdapter
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages import Operator, OperatorProperties

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class FilterOperator(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="quality_gate",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )

    def process_episode(self, episode: Episode) -> None:
        episode.mark_filtered(self.name, "below threshold")


class ProbeOperator(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="probe",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.calls = 0

    def process_episode(self, episode: Episode) -> None:
        self.calls += 1
        episode.fields["visited"] = True


class FailureMarkerOperator(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="failure_marker",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=False,
            ),
        )

    def process_episode(self, episode: Episode) -> None:
        episode.mark_failed(self.name, "invalid payload")


class SelectiveDataFailureOperator(Operator):
    def __init__(self, failed_source_order: int) -> None:
        super().__init__(
            name="data_validator",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.failed_source_order = failed_source_order
        self.calls: list[int] = []

    def process_episode(self, episode: Episode) -> None:
        source_order = episode.source_ref.source_order
        self.calls.append(source_order)
        if source_order == self.failed_source_order:
            raise EpisodeDataError("invalid episode payload")
        episode.fields["validated"] = True


class InvalidDataFailureOperator(SelectiveDataFailureOperator):
    def process_episode(self, episode: Episode) -> None:
        episode.record_passed(self.name)
        raise EpisodeDataError("raised after recording a decision")


class MultipleDecisionOperator(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="multiple_decisions",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )

    def process_episode(self, episode: Episode) -> None:
        episode.record_passed(self.name, "first")
        episode.record_passed(self.name, "second")


class UnexpectedFailureOperator(SelectiveDataFailureOperator):
    def process_episode(self, episode: Episode) -> None:
        if episode.source_ref.source_order == self.failed_source_order:
            raise RuntimeError("unexpected worker error")
        episode.fields["validated"] = True


class PartialMutationRetryOperator(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="partial_mutation_retry",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.failed_once = False

    def process_episode(self, episode: Episode) -> None:
        episode.metadata["process_count"] = episode.metadata.get("process_count", 0) + 1
        if episode.source_ref.source_order == 1 and not self.failed_once:
            self.failed_once = True
            raise TransientIOError("temporary failure after earlier episode mutation")


def test_inactive_episode_is_retained_but_later_operator_is_not_called() -> None:
    task = make_task()
    original_task_id = task.task_id
    probe = ProbeOperator()

    FilterOperator().process(task)
    result = probe.process(task)

    episode = result.episodes[0]
    assert result is task
    assert result.task_id == original_task_id
    assert probe.calls == 0
    assert [record.outcome for record in episode.governance] == [
        GovernanceOutcome.FILTERED,
        GovernanceOutcome.SKIPPED,
    ]


def test_success_without_explicit_decision_is_recorded_as_passed() -> None:
    task = make_task()

    ProbeOperator().process(task)

    assert task.episodes[0].fields == {"visited": True}
    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.PASSED


def test_example_tag_operator_emits_structured_tag() -> None:
    task = make_task()

    ExampleTagOperator(tag="reviewed").process(task)

    episode = task.episodes[0]
    assert episode.tags == {"reviewed"}
    assert episode.metadata[ExampleTagOperator.METADATA_KEY] == "reviewed"


def test_example_tag_stress_recipe_declares_and_emits_100_typed_columns() -> None:
    from recipe.govern.spec import GovernSpec

    outputs = {
        "scores": [{"key": f"stress_score_{i:02d}", "catalog_visible": True} for i in range(40)],
        "tags": [
            {"key": key, "catalog_visible": True}
            for key in ["reviewed", *(f"stress_tag_{i:02d}" for i in range(40))]
        ],
        "attributes": [
            {"key": f"stress_{kind}_{i:02d}", "type": dtype, "catalog_visible": True}
            for kind, dtype in (("int", "int64"), ("string", "string"))
            for i in range(10)
        ],
    }
    recipe = GovernSpec.from_dict(
        {
            "name": "stress-contract",
            "reader": {"type": "lerobot", "paths": ["file:///test/source"]},
            "pipeline": [
                {"example_tag": {"tag": "reviewed", "stress_100_columns": True}, "outputs": outputs}
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )
    recipe.compile_plan(create_builtin_registry())
    stage = recipe.to_dict()["pipeline"][0]
    outputs = stage["outputs"]
    assert len(outputs["scores"]) == 40
    assert len(outputs["tags"]) == 41  # Includes the ordinary example tag.
    assert len(outputs["attributes"]) == 20
    assert {item["type"] for item in outputs["attributes"]} == {"int64", "string"}
    assert all(
        item["catalog_visible"]
        for kind in ("scores", "tags", "attributes")
        for item in outputs[kind]
    )

    task = make_task()
    ExampleTagOperator(tag="reviewed", stress_100_columns=True).process(task)
    episode = task.episodes[0]
    assert len(episode.scores) == 40
    assert len(episode.tag_records) == 21
    assert len(episode.attributes) == 20
    assert {score.name for score in episode.scores} == {item["key"] for item in outputs["scores"]}
    assert {attribute.name for attribute in episode.attributes} == {
        item["key"] for item in outputs["attributes"]
    }


def test_shared_contract_helpers_cover_determinism_and_exclusive_stage_outcomes(
    episode_task_factory: EpisodeTaskFactory,
) -> None:
    task = assert_operator_is_deterministic(
        lambda: ExampleTagOperator(tag="reviewed"),
        task_factory=lambda: episode_task_factory(2),
    )

    assert_single_stage_outcome(
        task,
        stage_name="example_tag",
        expected=GovernanceOutcome.PASSED,
    )


def test_failure_is_distinct_from_filtering() -> None:
    task = make_task()

    FailureMarkerOperator().process(task)

    assert task.episodes[0].governance[-1].outcome is GovernanceOutcome.FAILED


def test_episode_data_error_marks_only_that_episode_and_continues_task() -> None:
    task = make_task(4)
    operator = SelectiveDataFailureOperator(failed_source_order=2)

    result = StageAdapter(
        operator,
        failure_policy=FailurePolicy(max_attempts=1),
    ).process_batch([task])

    assert result.failures == ()
    assert result.outputs == (task,)
    assert operator.calls == [0, 1, 2, 3]
    assert [episode.governance[-1].outcome for episode in task.episodes] == [
        GovernanceOutcome.PASSED,
        GovernanceOutcome.PASSED,
        GovernanceOutcome.FAILED,
        GovernanceOutcome.PASSED,
    ]
    assert [episode.is_active for episode in task.episodes] == [True, True, False, True]

    downstream = ProbeOperator()
    downstream.process(task)

    assert downstream.calls == 3
    assert [record.outcome for record in task.episodes[2].governance] == [
        GovernanceOutcome.FAILED,
        GovernanceOutcome.SKIPPED,
    ]


def test_episode_data_error_cannot_follow_an_explicit_governance_decision() -> None:
    with pytest.raises(ContractError, match="after changing its governance state"):
        InvalidDataFailureOperator(failed_source_order=0).process(make_task())


def test_operator_must_record_exactly_one_stage_result_per_episode() -> None:
    with pytest.raises(ContractError, match="must record exactly one governance result"):
        MultipleDecisionOperator().process(make_task())


def test_unexpected_operator_error_fails_the_whole_task_attempt() -> None:
    task = make_task(4)
    operator = UnexpectedFailureOperator(failed_source_order=2)

    result = StageAdapter(
        operator,
        failure_policy=FailurePolicy(max_attempts=1),
    ).process_batch([task])

    assert result.outputs == ()
    assert len(result.failures) == 1
    assert result.failures[0].episode_uids == tuple(
        episode.episode_uid for episode in task.episodes
    )


def test_task_retry_does_not_retain_partial_episode_mutations() -> None:
    task = make_task(3)
    operator = PartialMutationRetryOperator()

    result = StageAdapter(
        operator,
        failure_policy=FailurePolicy(max_attempts=2, jitter_ratio=0),
        sleep=lambda _: None,
    ).process_batch([task])

    assert result.failures == ()
    retried_task = result.outputs[0]
    assert isinstance(retried_task, EpisodeTask)
    assert [episode.metadata["process_count"] for episode in retried_task.episodes] == [1, 1, 1]
    assert [len(episode.governance) for episode in retried_task.episodes] == [1, 1, 1]
    assert all(not episode.governance for episode in task.episodes)


def test_non_idempotent_operator_cannot_declare_automatic_retry() -> None:
    with pytest.raises(ValueError, match="only when it is idempotent"):
        OperatorProperties(
            deterministic=True,
            idempotent=False,
            has_side_effects=True,
            allows_retry=True,
        )


def test_operator_properties_reject_non_boolean_task_skip_permission() -> None:
    with pytest.raises(TypeError, match="fields must be booleans"):
        OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
            allows_task_skip=1,  # type: ignore[arg-type]
        )
