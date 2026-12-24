# ruff: noqa: E402, I001
from __future__ import annotations

from tests.collection_fixtures import load_test_collection

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.observability.evidence.incidents.models import EpisodeEvidence
from recipe.govern.observability.reproduction.runtime import (
    EpisodeReplaySelection,
    ReproductionSelectionError,
)
from recipe.govern.pipeline import runtime as runtime_module
from recipe.govern.pipeline.runtime import Runtime, _SelectedTaskPlanSource
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet

_SOURCE_DATASET = (load_test_collection() / "lerobot_sample_dataset").resolve()


class _StopExecution(RuntimeError):
    pass


class _RecordingCluster:
    num_cpus = 1
    object_store_memory_bytes = None

    def __init__(self) -> None:
        self.enter_count = 0
        self.exit_count = 0

    def __enter__(self) -> _RecordingCluster:
        self.enter_count += 1
        return self

    def __exit__(self, *_args: object) -> None:
        self.exit_count += 1


class _RecordingExecutor:
    enable_auto_fusion = False
    actor_pool_size = 1
    ray_data_profile = SimpleNamespace(max_active_datasets=1, max_inflight_tasks=1)

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def execute(self, _plan: object, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        raise _StopExecution("captured replay execution")

    def execute_sealed_plan(self, _plan: object, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        raise _StopExecution("captured replay execution")

    def execute_dataset_task_stream(self, _plan: object, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        raise _StopExecution("captured replay execution")

    @property
    def last_dataset_window_report(self) -> None:
        return None

    @property
    def last_dataset_task_report(self) -> None:
        return None


class _FailIfStartedCluster(_RecordingCluster):
    def __enter__(self) -> _FailIfStartedCluster:
        super().__enter__()
        raise AssertionError("cluster must not start before replay validation completes")


def _recipe() -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "diagnostic-replay",
            "reader": {
                "type": "lerobot",
                "paths": [str(_SOURCE_DATASET)],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )


def _runtime(
    tmp_path: Path,
    *,
    cluster: _RecordingCluster,
    executor: _RecordingExecutor | None = None,
    checkpoint: bool = False,
) -> Runtime:
    environment = {
        "EC_RUN_DIR": str(tmp_path / "runs"),
        "EC_EVIDENCE_ENABLED": "off",
    }
    if checkpoint:
        environment["EC_CHECKPOINT_DIR"] = str(tmp_path / "checkpoints")
    return Runtime(
        cluster_client=cast(Any, cluster),
        executor=cast(Any, executor or _RecordingExecutor()),
        environment=environment,
        stores=StoreSet(
            {
                "source": PosixArtifactStore(
                    _SOURCE_DATASET.parent,
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        governance_scratch_root=tmp_path / "scratch",
    )


def _selection(runtime: Runtime, *, episode_offset: int = 0) -> EpisodeReplaySelection:
    reader = _recipe().bind(runtime.registry).reader
    assert isinstance(reader, LeRobotReader)
    plan = reader.build_task_plans()[0]
    ref = plan.episode_refs[episode_offset]
    evidence = EpisodeEvidence(
        episode_uid=ref.episode_uid,
        dataset_id=plan.manifest.dataset_id,
        source_ref=tuple(sorted(ref.source_ref.to_dict().items())),
        frame_count=ref.frame_count,
    )
    return EpisodeReplaySelection(
        original_run_id="original-run",
        incident_id="incident-1",
        episodes=(evidence,),
        max_episodes=1,
    )


def test_runtime_replay_starts_at_reader_resume_stage_with_exact_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster = _RecordingCluster()
    executor = _RecordingExecutor()
    runtime = _runtime(tmp_path, cluster=cluster, executor=executor)
    selection = _selection(runtime, episode_offset=1)
    monkeypatch.setattr(runtime, "_prepare_writer", lambda *_args, **_kwargs: None)

    with pytest.raises(_StopExecution, match="captured replay execution"):
        runtime.run(
            _recipe(),
            run_id="replay-run",
            replay_selection=selection,
        )

    assert cluster.enter_count == cluster.exit_count == 1
    assert len(executor.calls) == 1
    call = executor.calls[0]
    tasks = cast(tuple[EpisodeRefTask, ...], call["initial_tasks"])
    assert tuple(ref.episode_uid for task in tasks for ref in task.episode_refs) == (
        selection.episodes[0].episode_uid,
    )
    plan = _recipe().bind(runtime.registry).compile_stage_inventory(name="diagnostic-replay")
    expected_stage_index = next(
        index
        for index, stage in enumerate(plan.stages)
        if stage.name == LeRobotReader.RESUME_STAGE_NAME
    )
    assert call["start_stage_index"] == expected_stage_index
    assert call["run_id"] == "replay-run"
    assert runtime.runtime_context is not None
    assert runtime.storage_plan.source == "caller"
    assert runtime.output_router is not None
    effective_plan = json.loads(
        runtime.runtime_context.layout.effective_plan_file.read_text(encoding="utf-8")
    )
    assert effective_plan["storage_plan"]["source"] == "caller"


def test_runtime_normal_path_feeds_expanded_ref_tasks_from_resume_stage(
    tmp_path: Path,
) -> None:
    cluster = _RecordingCluster()
    executor = _RecordingExecutor()
    runtime = _runtime(tmp_path, cluster=cluster, executor=executor)
    with pytest.raises(_StopExecution, match="captured replay execution"):
        runtime.run(_recipe(), run_id="normal-run")

    assert cluster.enter_count == cluster.exit_count == 1
    assert len(executor.calls) == 1
    call = executor.calls[0]
    tasks = tuple(task for _dataset_id, source in call["datasets"] for task in source)
    # One EpisodeRefTask per initial task keeps Ray Data block-level fan-out: the
    # executor maps one block per initial task, so feeding whole dataset plans would
    # collapse the read stage into a single serial physical task.
    assert all(isinstance(task, EpisodeRefTask) for task in tasks)
    expected_uids = tuple(
        ref.episode_uid
        for dataset_plan in _recipe().bind(runtime.registry).reader.build_task_plans()
        for ref_task in dataset_plan.tasks
        for ref in ref_task.episode_refs
    )
    assert tuple(ref.episode_uid for task in tasks for ref in task.episode_refs) == expected_uids
    plan = _recipe().bind(runtime.registry).compile_stage_inventory(name="diagnostic-replay")
    expected_stage_index = next(
        index
        for index, stage in enumerate(plan.stages)
        if stage.name == LeRobotReader.RESUME_STAGE_NAME
    )
    assert call["start_stage_index"] == expected_stage_index
    assert call["run_id"] == "normal-run"


def test_runtime_replay_rejects_original_run_id_before_cluster_start(tmp_path: Path) -> None:
    cluster = _FailIfStartedCluster()
    runtime = _runtime(tmp_path, cluster=cluster)
    selection = _selection(runtime)

    with pytest.raises(ConfigurationError, match="requires a new run_id"):
        runtime.run(
            _recipe(),
            run_id="original-run",
            replay_selection=selection,
        )

    assert cluster.enter_count == 0


@pytest.mark.parametrize("drift", ["missing", "source_ref"])
def test_runtime_replay_rejects_source_drift_before_cluster_start(
    tmp_path: Path,
    drift: str,
) -> None:
    cluster = _FailIfStartedCluster()
    runtime = _runtime(tmp_path, cluster=cluster)
    selection = _selection(runtime)
    recorded = selection.episodes[0]
    if drift == "missing":
        recorded = replace(recorded, episode_uid="ep_missing")
    else:
        recorded = replace(
            recorded,
            source_ref=tuple(sorted({**dict(recorded.source_ref), "episode_key": "999"}.items())),
        )
    selection = replace(selection, episodes=(recorded,))

    with pytest.raises(ReproductionSelectionError):
        runtime.run(
            _recipe(),
            run_id=f"replay-{drift}",
            replay_selection=selection,
        )

    assert cluster.enter_count == 0


def test_runtime_replay_rejects_multi_pass_before_reader_or_cluster(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster = _FailIfStartedCluster()
    runtime = _runtime(tmp_path, cluster=cluster)
    selection = _selection(runtime)
    monkeypatch.setattr(
        runtime_module,
        "compile_execution_plan",
        lambda **_kwargs: SimpleNamespace(is_multi_pass=True),
    )
    monkeypatch.setattr(
        LeRobotReader,
        "build_task_plans",
        lambda _self: (_ for _ in ()).throw(AssertionError("Reader must not enumerate")),
    )

    with pytest.raises(ConfigurationError, match="only single-pass"):
        runtime.run(
            _recipe(),
            run_id="replay-multi-pass",
            replay_selection=selection,
        )

    assert cluster.enter_count == 0


def test_checkpoint_task_source_contains_only_selected_dataset_plans(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, cluster=_RecordingCluster(), checkpoint=True)
    reader = _recipe().bind(runtime.registry).reader
    assert isinstance(reader, LeRobotReader)
    selected = _selection(runtime, episode_offset=1).select_dataset_plans(reader.build_task_plans())

    source = _SelectedTaskPlanSource(selected, "f" * 64)
    tasks = tuple(source.iter_dataset_tasks(source.manifests[0]))

    assert len(tasks) == 1
    assert tuple(ref.episode_uid for ref in tasks[0].episode_refs) == (
        selected[0].episode_refs[0].episode_uid,
    )
    assert source.manifests[0].expected_episode_count == 1
