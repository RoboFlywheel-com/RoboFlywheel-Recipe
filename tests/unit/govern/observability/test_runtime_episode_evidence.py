from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask, FailedTask, SkippedTask
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.evidence.recorder import RunEvidenceRecorder
from recipe.common.observability.evidence.run_models import RunEvidenceSummary
from recipe.govern.observability.evidence.runtime import RuntimeEvidenceSession


class _RecordingIncidentRecorder:
    def __init__(self) -> None:
        self.incidents: list[IncidentRecord] = []
        self.summaries: list[RunEvidenceSummary] = []

    def trigger_incident(self, incident: IncidentRecord) -> None:
        self.incidents.append(incident)

    def finish(self, summary: RunEvidenceSummary) -> None:
        self.summaries.append(summary)


def _dataset_plan(*, count: int = 3, missing_frame_count: bool = False) -> DatasetTaskPlan:
    dataset_uri = "file:///datasets/input"
    refs = tuple(
        EpisodeRef(
            episode_uid=f"episode-{index}",
            source_ref=SourceRef(
                format_name="lerobot",
                dataset_uri=dataset_uri,
                episode_key=str(index),
                source_order=index,
                data_path=f"data/episode_{index:06d}.parquet",
            ),
            frame_count=None if missing_frame_count else 10 + index,
        )
        for index in range(count)
    )
    return DatasetTaskPlan(
        manifest=DatasetManifest(
            format_name="lerobot",
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
            expected_episode_count=count,
        ),
        tasks=(EpisodeRefTask.from_refs(refs),),
    )


class _CountingFrozenSource:
    def __init__(self, plan: DatasetTaskPlan) -> None:
        self.manifests = (plan.manifest,)
        self._plan = plan
        self.iterations = 0
        self.visited_refs = 0

    def iter_dataset_tasks(self, manifest):  # type: ignore[no-untyped-def]
        assert manifest == self._plan.manifest
        self.iterations += 1
        self.visited_refs += len(self._plan.episode_refs)
        yield from self._plan.tasks


def _failure(*episode_uids: str) -> FailedTask:
    return FailedTask(
        task_id="task-1",
        stage_name="quality_gate",
        episode_uids=tuple(episode_uids),
        category=FailureCategory.EPISODE_DATA,
        action=FailureAction.TERMINATE,
        error_type="EpisodeDataError",
        message="invalid episode token=super-secret",
        attempts=2,
        run_id="run-1",
    )


def _session(
    tmp_path: Path,
    recorder: _RecordingIncidentRecorder | None,
    *,
    plan: DatasetTaskPlan | None = None,
    max_episode_samples: int = 16,
) -> RuntimeEvidenceSession:
    return RuntimeEvidenceSession(
        run_id="run-1",
        recorder=None if recorder is None else cast(RunEvidenceRecorder, recorder),
        source_root=tmp_path,
        deployment_profile={},
        cpu_count=None,
        object_store_memory_bytes=None,
        started_at="2026-09-09T00:00:00Z",
        started_monotonic=time.monotonic(),
        max_episode_samples=max_episode_samples,
        _dataset_plans=() if plan is None else (plan,),
        _started=recorder is not None,
    )


def test_failed_task_captures_exact_reader_episode_evidence(tmp_path: Path) -> None:
    plan = _dataset_plan()
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder, plan=plan)

    session.record_failed_task(_failure("episode-1"))

    assert len(recorder.incidents) == 1
    incident = recorder.incidents[0]
    assert incident.trigger == "task.failure"
    assert incident.stage_name == "quality_gate"
    assert incident.task_id == "task-1"
    assert incident.attempt == 2
    assert incident.action == "terminate"
    assert incident.load.batch_size == 1
    assert incident.message == "invalid episode token=<redacted>"
    assert len(incident.episode_samples) == 1
    episode = incident.episode_samples[0]
    assert episode.episode_uid == "episode-1"
    assert episode.dataset_id == plan.manifest.dataset_id
    assert dict(episode.source_ref) == plan.episode_refs[1].source_ref.to_dict()
    assert episode.frame_count == 11
    assert "episode_samples" not in incident.missing
    assert "episode_artifact_checksums" in incident.missing


def test_failed_task_episode_slice_is_bounded_and_marks_unresolved_input(tmp_path: Path) -> None:
    plan = _dataset_plan()
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder, plan=plan, max_episode_samples=2)

    session.record_failed_task(_failure("episode-0", "missing-episode", "episode-2"))

    incident = recorder.incidents[0]
    assert [item.episode_uid for item in incident.episode_samples] == ["episode-0"]
    assert "episode_samples_unresolved" in incident.missing
    assert "episode_samples_truncated" in incident.missing


def test_failed_task_marks_unknown_frame_count_without_fabricating_value(tmp_path: Path) -> None:
    plan = _dataset_plan(count=1, missing_frame_count=True)
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder, plan=plan)

    session.record_failed_task(_failure("episode-0"))

    incident = recorder.incidents[0]
    assert incident.episode_samples[0].frame_count is None
    assert "episode_frame_counts" in incident.missing


def test_failed_task_evidence_is_noop_when_evidence_is_disabled(tmp_path: Path) -> None:
    session = _session(tmp_path, None, plan=_dataset_plan())

    session.record_failed_task(_failure("episode-0"))


def test_episode_evidence_builds_lookup_once_for_repeated_failure_signatures(
    tmp_path: Path,
) -> None:
    class CountingPlans:
        def __init__(self, plan: DatasetTaskPlan) -> None:
            self.plan = plan
            self.iterations = 0

        def __iter__(self):  # type: ignore[no-untyped-def]
            self.iterations += 1
            return iter((self.plan,))

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> DatasetTaskPlan:
            if index != 0:
                raise IndexError(index)
            return self.plan

    plans = CountingPlans(_dataset_plan(count=100))
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder)
    session._dataset_plans = cast(Any, plans)

    session.record_failed_task(_failure("episode-1"))
    session.record_failed_task(_failure("episode-99"))

    assert plans.iterations == 1
    assert [incident.episode_samples[0].episode_uid for incident in recorder.incidents] == [
        "episode-1",
        "episode-99",
    ]


def test_frozen_source_resolves_only_requested_failure_evidence_without_plan_index(
    tmp_path: Path,
) -> None:
    plan = _dataset_plan(count=100)
    source = _CountingFrozenSource(plan)
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder)
    session._frozen_source = source

    session.record_failed_task(_failure("episode-42"))

    assert session._dataset_plans == ()
    assert tuple(session._episode_index) == ("episode-42",)
    assert source.iterations == 1
    assert recorder.incidents[0].episode_samples[0].episode_uid == "episode-42"


def test_frozen_source_episode_evidence_cache_avoids_rescanning_known_uid(
    tmp_path: Path,
) -> None:
    source = _CountingFrozenSource(_dataset_plan(count=3))
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder)
    session._frozen_source = source

    session.record_failed_task(_failure("episode-1"))
    session.record_failed_task(_failure("episode-1"))

    assert source.iterations == 1
    assert len(recorder.incidents) == 2


def test_finish_reports_real_stage_terminal_counts_without_fabricating_metrics(
    tmp_path: Path,
) -> None:
    recorder = _RecordingIncidentRecorder()
    session = _session(tmp_path, recorder)
    session._stage_names = ("reader", "quality_gate", "writer")
    failure = _failure("episode-0", "episode-1")
    skipped = SkippedTask(
        task_id="task-2",
        stage_name="quality_gate",
        episode_uids=("episode-2",),
        reason="quality threshold",
        run_id="run-1",
    )

    session.finish(total_episodes=4, failures=(failure,), skipped=(skipped,))

    summary = recorder.summaries[0]
    assert [stage.stage_name for stage in summary.stages] == [
        "run.total",
        "reader",
        "quality_gate",
        "writer",
    ]
    quality = summary.stages[2]
    assert quality.failed_count == 2
    assert quality.skipped_count == 1
    assert quality.input_count is None
    assert quality.output_count is None
    assert quality.processed_count is None
    assert quality.retry_count is None
    assert quality.wall_time_seconds is None
    assert quality.throughput_per_second is None
