"""Reusable assertions for the stable, pre-1:N Operator contract."""

from __future__ import annotations

from collections.abc import Callable

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, GovernanceOutcome, SourceRef
from recipe.govern.stages import Operator

EpisodeTaskFactory = Callable[..., EpisodeTask]
OperatorFactory = Callable[[], Operator]


def make_episode_task(
    count: int = 1,
    *,
    dataset_uri: str = "file:///dataset",
    format_name: str = "lerobot_v21",
) -> EpisodeTask:
    """Build one deterministic, single-dataset EpisodeTask for contract tests."""

    if count <= 0:
        raise ValueError("count must be positive because EpisodeTask cannot be empty")
    return EpisodeTask.from_episodes(
        Episode(
            EpisodeRef.from_source(
                SourceRef(
                    format_name=format_name,
                    dataset_uri=dataset_uri,
                    episode_key=str(index),
                    source_order=index,
                )
            )
        )
        for index in range(count)
    )


def assert_single_stage_outcome(
    task: EpisodeTask,
    *,
    stage_name: str,
    expected: GovernanceOutcome | None = None,
) -> None:
    """Assert every Episode has exactly one decision attributed to a stage."""

    for episode in task.episodes:
        records = [record for record in episode.governance if record.stage_name == stage_name]
        if len(records) != 1:
            raise AssertionError(
                f"episode {episode.episode_uid} has {len(records)} outcomes for "
                f"stage {stage_name!r}; expected exactly one"
            )
        if expected is not None and records[0].outcome is not expected:
            raise AssertionError(
                f"episode {episode.episode_uid} outcome for stage {stage_name!r} is "
                f"{records[0].outcome.value!r}; expected {expected.value!r}"
            )


def assert_operator_is_deterministic(
    operator_factory: OperatorFactory,
    *,
    task_factory: Callable[[], EpisodeTask] = make_episode_task,
) -> EpisodeTask:
    """Replay a declared-deterministic Operator on clean inputs and compare state."""

    first_operator = operator_factory()
    second_operator = operator_factory()
    if not first_operator.properties.deterministic:
        raise AssertionError("determinism helper requires properties.deterministic=True")
    if type(first_operator) is not type(second_operator):
        raise AssertionError("operator_factory must create the same Operator type on replay")

    first_input = task_factory()
    second_input = task_factory()
    if first_input != second_input:
        raise AssertionError("task_factory must create equivalent clean inputs")

    first_output = first_operator.process(first_input)
    second_output = second_operator.process(second_input)
    if first_output != second_output:
        raise AssertionError("declared-deterministic Operator produced different EpisodeTask state")
    if first_output.task_id != first_input.task_id:
        raise AssertionError("Operator changed EpisodeTask identity")
    return first_output
