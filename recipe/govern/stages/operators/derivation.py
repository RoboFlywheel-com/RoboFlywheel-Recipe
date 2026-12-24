"""Specialized Operator contract for derived annotations."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from recipe.common.core.errors import ContractError, EpisodeDataError
from recipe.common.core.models import Episode
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.stage import StageResources
from recipe.common.core.tasks import EpisodeTask
from recipe.govern.governance.annotation import (
    DerivationProducer,
    DerivationResult,
    EpisodeDerivation,
)


@dataclass(slots=True)
class DerivationTask(EpisodeTask):
    """Episode batch plus parent-scoped annotation outputs.

    Ordinary Operators continue to consume and return this object through the
    existing ``EpisodeTask`` contract, while Writers can collect ``derivations``
    without adding annotation state to ``Episode`` itself.
    """

    derivations: tuple[EpisodeDerivation, ...] = ()

    def __post_init__(self) -> None:
        EpisodeTask.__post_init__(self)
        if any(not isinstance(item, EpisodeDerivation) for item in self.derivations):
            raise TypeError("derivations must contain EpisodeDerivation values")
        identities = [(item.parent_episode_uid, item.producer.name) for item in self.derivations]
        if len(identities) != len(set(identities)):
            raise ValueError(
                "a DerivationTask may contain at most one result per parent and producer"
            )


class DerivationOperator(Operator):
    """Produce deterministic annotations while preserving the parent task flow."""

    DERIVED_TAG = "derived"

    def __init__(
        self,
        *,
        name: str,
        version: str,
        parameters: Mapping[str, object],
        properties: OperatorProperties,
        resources: StageResources | None = None,
        batch_size: int = 1,
        is_resumable: bool = True,
    ) -> None:
        if not properties.deterministic:
            raise ValueError("DerivationOperator must declare deterministic=True")
        if properties.has_side_effects:
            raise ValueError("DerivationOperator must declare has_side_effects=False")
        super().__init__(
            name=name,
            properties=properties,
            resources=resources,
            batch_size=batch_size,
            is_resumable=is_resumable,
            fusion_barrier=True,
        )
        self.producer = DerivationProducer.from_parameters(
            name=name,
            version=version,
            parameters=parameters,
        )

    def process(self, task: EpisodeTask) -> DerivationTask:
        """Derive each active parent and carry results beside the Episode batch."""

        if not isinstance(task, EpisodeTask):
            raise TypeError("DerivationOperator expects an EpisodeTask")
        existing = task.derivations if isinstance(task, DerivationTask) else ()
        produced: list[EpisodeDerivation] = []
        for episode in self.iter_episodes(task):
            if not episode.is_active:
                episode.record_skipped(self.name, "episode is inactive")
                continue

            previous_record_count = len(episode.governance)
            try:
                result = self.derive_episode(episode)
            except EpisodeDataError as error:
                new_records = episode.governance[previous_record_count:]
                if new_records or not episode.is_active:
                    raise ContractError(
                        f"derivation operator {self.name!r} raised EpisodeDataError for episode "
                        f"{episode.episode_uid} after changing its governance state"
                    ) from error
                message = str(error).strip() or "episode derivation validation failed"
                episode.mark_failed(self.name, message)
                continue

            if not isinstance(result, DerivationResult):
                raise ContractError(
                    f"derivation operator {self.name!r} must return DerivationResult"
                )
            mismatched = [
                child.child_key
                for child in result.children
                if child.view_ref is not None
                and child.view_ref.parent_episode_uid != episode.episode_uid
            ]
            if mismatched:
                raise ContractError(
                    f"derivation operator {self.name!r} returned a view for another parent"
                )
            if len(episode.governance) != previous_record_count:
                raise ContractError(
                    f"derivation operator {self.name!r} must not mutate governance directly"
                )
            episode.add_tag(self.DERIVED_TAG, stage_name=self.name)
            episode.record_passed(
                self.name,
                f"annotation_rows={len(result.children) if result.children else 1}",
            )
            produced.append(
                EpisodeDerivation(
                    parent_episode_uid=episode.episode_uid,
                    parent_episode_index=episode.source_ref.source_episode_index,
                    dataset_uri=episode.source_ref.dataset_uri,
                    producer=self.producer,
                    result=result,
                )
            )

        return DerivationTask(
            episodes=task.episodes,
            derivations=(*existing, *produced),
            publication_results=task.publication_results,
        )

    def process_episode(self, episode: Episode) -> None:
        """Prevent bypassing the parent-scoped derivation result contract."""

        del episode
        raise ContractError("DerivationOperator must be invoked through process()")

    @abstractmethod
    def derive_episode(self, parent: Episode) -> DerivationResult:
        """Describe all annotation rows for one active parent Episode."""
