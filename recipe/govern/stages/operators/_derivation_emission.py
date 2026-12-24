"""Shared parent-scoped annotation emission for VLM operators."""

from __future__ import annotations

from collections.abc import Callable

from recipe.common.core.errors import ContractError, EpisodeDataError
from recipe.common.core.models import Episode
from recipe.common.core.operator import Operator
from recipe.common.core.tasks import EpisodeTask
from recipe.govern.governance.annotation import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
)
from recipe.govern.stages.operators.derivation import DerivationTask


def append_episode_derivation(
    operator: Operator,
    task: EpisodeTask,
    *,
    derive: Callable[[Episode], tuple[DerivedEpisodeSpec, DerivationProducer]],
) -> DerivationTask:
    """Run one single-row derivation per active Episode and carry the result.

    The callback performs the operator work, records its own governance outcome,
    and returns the annotation row plus the producer identity that describes the
    exact request parameters for that Episode. ``EpisodeDataError`` keeps the
    existing per-Episode failure semantics of ``Operator.process``.
    """

    if not isinstance(task, EpisodeTask):
        raise TypeError(f"{operator.name} expects an EpisodeTask")
    existing = task.derivations if isinstance(task, DerivationTask) else ()
    produced: list[EpisodeDerivation] = []
    for episode in task.episodes:
        if not episode.is_active:
            episode.record_skipped(operator.name, "episode is inactive")
            continue

        previous_record_count = len(episode.governance)
        try:
            spec, producer = derive(episode)
        except EpisodeDataError as error:
            new_records = episode.governance[previous_record_count:]
            if new_records or not episode.is_active:
                raise ContractError(
                    f"operator {operator.name!r} raised EpisodeDataError for episode "
                    f"{episode.episode_uid} after changing its governance state"
                ) from error
            message = str(error).strip() or "episode annotation validation failed"
            episode.mark_failed(operator.name, message)
            continue

        if spec.view_ref is not None and spec.view_ref.parent_episode_uid != episode.episode_uid:
            raise ContractError(
                f"operator {operator.name!r} produced a view for another parent Episode"
            )
        new_records = episode.governance[previous_record_count:]
        if not new_records:
            episode.record_passed(operator.name)
        elif len(new_records) != 1:
            raise ContractError(
                f"operator {operator.name!r} must record exactly one governance result "
                f"for episode {episode.episode_uid}; recorded {len(new_records)}"
            )
        elif new_records[0].stage_name != operator.name:
            raise ContractError(
                f"operator {operator.name!r} changed governance state without recording "
                "its own stage name"
            )
        produced.append(
            EpisodeDerivation(
                parent_episode_uid=episode.episode_uid,
                parent_episode_index=episode.source_ref.source_episode_index,
                dataset_uri=episode.source_ref.dataset_uri,
                producer=producer,
                result=DerivationResult(children=(spec,)),
            )
        )
    return DerivationTask(
        episodes=task.episodes,
        derivations=(*existing, *produced),
    )
