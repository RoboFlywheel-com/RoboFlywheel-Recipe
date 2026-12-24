"""Runtime-only Episode selection for bounded incident reproduction."""

from __future__ import annotations

from dataclasses import dataclass, replace

from recipe.common.core.models import EpisodeRef
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask
from recipe.common.observability.evidence.incidents.models import EpisodeEvidence
from recipe.govern.observability.reproduction.models import ReproManifest


class ReproductionSelectionError(ValueError):
    """Raised when current Reader enumeration cannot satisfy a repro manifest exactly."""


@dataclass(frozen=True, slots=True)
class EpisodeReplaySelection:
    """Validated runtime-only allowlist; never serialized into Recipe configuration."""

    original_run_id: str
    incident_id: str
    episodes: tuple[EpisodeEvidence, ...]
    max_episodes: int

    def __post_init__(self) -> None:
        if not self.original_run_id.strip():
            raise ValueError("original_run_id must not be empty")
        if not self.incident_id.strip():
            raise ValueError("incident_id must not be empty")
        if not self.episodes:
            raise ValueError("episodes must not be empty")
        if any(not isinstance(item, EpisodeEvidence) for item in self.episodes):
            raise TypeError("episodes must contain EpisodeEvidence values")
        if not isinstance(self.max_episodes, int) or isinstance(self.max_episodes, bool):
            raise TypeError("max_episodes must be an integer")
        if self.max_episodes <= 0:
            raise ValueError("max_episodes must be positive")
        if len(self.episodes) > self.max_episodes:
            raise ValueError("Episode allowlist exceeds reproduction safety limit")
        episode_uids = [item.episode_uid for item in self.episodes]
        if len(episode_uids) != len(set(episode_uids)):
            raise ValueError("Episode allowlist contains duplicate episode_uid values")

    @classmethod
    def from_manifest(cls, manifest: ReproManifest) -> EpisodeReplaySelection:
        """Create a selection only from a manifest that explicitly permits replay."""

        if not isinstance(manifest, ReproManifest):
            raise TypeError("manifest must be a ReproManifest")
        if not manifest.replayable:
            missing = ", ".join(manifest.missing) or "replay inputs"
            raise ReproductionSelectionError(
                f"reproduction manifest is not replayable; missing={missing}"
            )
        return cls(
            original_run_id=manifest.original_run_id,
            incident_id=manifest.incident_id,
            episodes=manifest.episode_allowlist,
            max_episodes=manifest.safety_limits.max_episodes,
        )

    def select_dataset_plans(
        self,
        plans: tuple[DatasetTaskPlan, ...],
    ) -> tuple[DatasetTaskPlan, ...]:
        """Return plans containing only exact allowlisted Episode/source identities.

        Current Reader enumeration is authoritative for data access. The recorded
        ``dataset_id`` and complete structured ``source_ref`` must still match;
        an Episode UID match alone is insufficient because source data may drift.
        """

        expected = {item.episode_uid: item for item in self.episodes}
        matched: set[str] = set()
        selected_plans: list[DatasetTaskPlan] = []

        for plan in plans:
            selected_tasks: list[EpisodeRefTask] = []
            selected_count = 0
            for task in plan.tasks:
                selected_refs: list[EpisodeRef] = []
                for ref in task.episode_refs:
                    evidence = expected.get(ref.episode_uid)
                    if evidence is None:
                        continue
                    if ref.episode_uid in matched:
                        raise ReproductionSelectionError(
                            "Reader enumeration contains duplicate allowlisted Episode "
                            f"{ref.episode_uid!r}"
                        )
                    _validate_episode_identity(plan, ref, evidence)
                    matched.add(ref.episode_uid)
                    selected_refs.append(ref)
                if selected_refs:
                    selected_tasks.append(EpisodeRefTask.from_refs(selected_refs))
                    selected_count += len(selected_refs)
            if selected_tasks:
                selected_plans.append(
                    DatasetTaskPlan(
                        manifest=replace(
                            plan.manifest,
                            expected_episode_count=selected_count,
                        ),
                        tasks=tuple(selected_tasks),
                    )
                )

        missing = sorted(set(expected) - matched)
        if missing:
            sample = ", ".join(missing[:5])
            suffix = " ..." if len(missing) > 5 else ""
            raise ReproductionSelectionError(
                f"Reader enumeration did not contain all allowlisted Episodes: {sample}{suffix}"
            )
        if sum(len(plan.episode_refs) for plan in selected_plans) != len(self.episodes):
            raise ReproductionSelectionError("selected Episode count does not match allowlist")
        return tuple(selected_plans)


def _validate_episode_identity(
    plan: DatasetTaskPlan,
    ref: EpisodeRef,
    evidence: EpisodeEvidence,
) -> None:
    if plan.manifest.dataset_id != evidence.dataset_id:
        raise ReproductionSelectionError(
            f"dataset identity drift for Episode {ref.episode_uid!r}: "
            f"recorded={evidence.dataset_id!r} current={plan.manifest.dataset_id!r}"
        )
    current_source_ref = tuple(sorted(ref.source_ref.lineage_dict().items()))
    if current_source_ref != evidence.source_ref:
        raise ReproductionSelectionError(f"source_ref drift for Episode {ref.episode_uid!r}")
    if evidence.frame_count is not None and ref.frame_count != evidence.frame_count:
        raise ReproductionSelectionError(
            f"frame_count drift for Episode {ref.episode_uid!r}: "
            f"recorded={evidence.frame_count} current={ref.frame_count}"
        )
