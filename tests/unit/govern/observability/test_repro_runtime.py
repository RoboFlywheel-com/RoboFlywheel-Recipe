from __future__ import annotations

from dataclasses import replace

import pytest

from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask
from recipe.common.observability.evidence.incidents.models import EpisodeEvidence
from recipe.govern.observability.reproduction.runtime import (
    EpisodeReplaySelection,
    ReproductionSelectionError,
)


def _ref(dataset_uri: str, episode_index: int, *, frame_count: int = 10) -> EpisodeRef:
    return EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v2.1",
            dataset_uri=dataset_uri,
            episode_key=str(episode_index),
            source_order=episode_index,
            data_path=f"data/chunk-000/episode_{episode_index:06d}.parquet",
        ),
        frame_count=frame_count,
    )


def _plan(dataset_uri: str, *refs: EpisodeRef) -> DatasetTaskPlan:
    manifest = DatasetManifest(
        format_name="lerobot_v2.1",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes/chunk-000/file-000.parquet",
        expected_episode_count=len(refs),
    )
    return DatasetTaskPlan(
        manifest=manifest,
        tasks=(EpisodeRefTask.from_refs(refs),),
    )


def _evidence(plan: DatasetTaskPlan, ref: EpisodeRef) -> EpisodeEvidence:
    return EpisodeEvidence(
        episode_uid=ref.episode_uid,
        dataset_id=plan.manifest.dataset_id,
        source_ref=tuple(sorted(ref.source_ref.to_dict().items())),
        frame_count=ref.frame_count,
    )


def test_replay_selection_keeps_only_exact_allowlisted_episodes() -> None:
    first = _ref("file:///datasets/a", 0)
    selected = _ref("file:///datasets/a", 1)
    other_dataset = _ref("file:///datasets/b", 0)
    first_plan = _plan("file:///datasets/a", first, selected)
    second_plan = _plan("file:///datasets/b", other_dataset)
    selection = EpisodeReplaySelection(
        original_run_id="run-original",
        incident_id="incident-1",
        episodes=(_evidence(first_plan, selected),),
        max_episodes=1,
    )

    replay_plans = selection.select_dataset_plans((first_plan, second_plan))

    assert len(replay_plans) == 1
    assert replay_plans[0].manifest.dataset_id == first_plan.manifest.dataset_id
    assert replay_plans[0].manifest.expected_episode_count == 1
    assert replay_plans[0].episode_refs == (selected,)
    assert replay_plans[0].tasks[0].task_id == EpisodeRefTask.from_refs((selected,)).task_id


def test_replay_selection_rejects_missing_allowlisted_episode() -> None:
    ref = _ref("file:///datasets/a", 0)
    plan = _plan("file:///datasets/a", ref)
    missing = replace(_evidence(plan, ref), episode_uid="ep_missing")
    selection = EpisodeReplaySelection("run-original", "incident-1", (missing,), 1)

    with pytest.raises(ReproductionSelectionError, match="did not contain"):
        selection.select_dataset_plans((plan,))


@pytest.mark.parametrize("drift", ["dataset", "source_ref", "frame_count"])
def test_replay_selection_rejects_recorded_identity_drift(drift: str) -> None:
    ref = _ref("file:///datasets/a", 0)
    plan = _plan("file:///datasets/a", ref)
    evidence = _evidence(plan, ref)
    if drift == "dataset":
        evidence = replace(evidence, dataset_id="dataset_other")
    elif drift == "source_ref":
        evidence = replace(
            evidence,
            source_ref=tuple(sorted({**ref.source_ref.to_dict(), "episode_key": "9"}.items())),
        )
    else:
        evidence = replace(evidence, frame_count=11)
    selection = EpisodeReplaySelection("run-original", "incident-1", (evidence,), 1)

    with pytest.raises(ReproductionSelectionError, match=drift):
        selection.select_dataset_plans((plan,))


def test_replay_selection_enforces_manifest_episode_limit() -> None:
    first = _ref("file:///datasets/a", 0)
    second = _ref("file:///datasets/a", 1)
    plan = _plan("file:///datasets/a", first, second)

    with pytest.raises(ValueError, match="safety limit"):
        EpisodeReplaySelection(
            "run-original",
            "incident-1",
            (_evidence(plan, first), _evidence(plan, second)),
            1,
        )
