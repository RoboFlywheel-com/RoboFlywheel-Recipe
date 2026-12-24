# ruff: noqa: E402, I001
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import cast

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    create_executable_multi_pass_registry,
)

from recipe.govern.checkpoint import compute_source_fingerprint
from recipe.common.core import DataInvariantError, Episode, FailureAction, FailureCategory
from recipe.common.core.tasks import EpisodeRefTask, EpisodeTask, FailedTask, SkippedTask
from recipe.executor.cluster import ClusterClient
from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
from recipe.govern.pipeline import Pipeline
from recipe.govern.pipeline.multipass import (
    InlineEvidencePass1Runner,
    InlineEvidenceProvider,
    InlineEvidenceStore,
    Pass1TerminalError,
    compute_frozen_plan_identity,
)
from recipe.govern.pipeline.multipass.pass1 import _compute_frozen_identities
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader


def _write_dataset(root: Path, *, episode_count: int = 4) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "total_episodes": episode_count,
                "chunks_size": 1000,
                "data_path": ("data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"),
                "video_path": None,
                "fps": 30,
                "features": {},
            }
        ),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "length": 1, "tasks": ["test"]}) + "\n"
            for index in range(episode_count)
        ),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "test"}) + "\n",
        encoding="utf-8",
    )


def _recipe(dataset: Path) -> GovernSpec:
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = [str(dataset)]
    document["reader"]["max_episodes_per_task"] = 1
    return GovernSpec.from_dict(document)


def _read_without_media(self: LeRobotReader, task: EpisodeRefTask) -> EpisodeTask:
    del self
    return EpisodeTask.from_episodes(Episode(ref=ref) for ref in task.episode_refs)


class _RecordingCluster(ClusterClient):
    def __init__(self, *, fail_on_enter: bool = False) -> None:
        self.enter_count = 0
        self.exit_count = 0
        self.fail_on_enter = fail_on_enter

    def __enter__(self) -> _RecordingCluster:
        self.enter_count += 1
        if self.fail_on_enter:
            raise AssertionError("cluster must not start during completed-segment resume")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.exit_count += 1


class _DirectExecutor:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.enable_auto_fusion = True
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.ray_data_profile = SimpleNamespace(max_active_datasets=2, max_inflight_tasks=64)

    def execute_dataset_pipeline(
        self,
        pipeline: Pipeline,
        *,
        datasets: Iterable[tuple[str, Iterable[EpisodeRefTask]]],
        terminal_event_consumer: Callable[[object], None],
        dataset_completion_consumer: Callable[[str], None],
        **kwargs: object,
    ) -> ExecutionResult:
        total = 0
        for dataset_id, tasks in datasets:
            for task in tasks:
                result = self.execute_pipeline(
                    pipeline,
                    initial_tasks=(task,),
                    terminal_event_consumer=terminal_event_consumer,
                    **kwargs,
                )
                total += cast(int, result.output_count)
            dataset_completion_consumer(dataset_id)
        return ExecutionResult((), (), (), output_count=total, failure_count=0, skipped_count=0)

    def execute_pipeline(
        self,
        pipeline: Pipeline,
        *,
        initial_tasks: Iterable[object],
        terminal_event_consumer: Callable[[object], None] | None,
        **kwargs: object,
    ) -> ExecutionResult:
        del kwargs
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("injected page failure")
        outputs = pipeline.process(initial_tasks)
        assert terminal_event_consumer is not None
        for item in outputs:
            terminal_event_consumer(item)
        return ExecutionResult(
            (),
            (),
            (),
            output_count=len(outputs),
            failure_count=0,
            skipped_count=0,
        )


class _TerminalExecutor:
    def __init__(self, kind: str) -> None:
        self.enable_auto_fusion = True
        self.kind = kind
        self.ray_data_profile = SimpleNamespace(max_active_datasets=2, max_inflight_tasks=64)

    def execute_dataset_pipeline(
        self,
        pipeline: Pipeline,
        *,
        datasets: Iterable[tuple[str, Iterable[EpisodeRefTask]]],
        terminal_event_consumer: Callable[[object], None],
        dataset_completion_consumer: Callable[[str], None],
        **kwargs: object,
    ) -> ExecutionResult:
        total = 0
        for dataset_id, tasks in datasets:
            for task in tasks:
                self.execute_pipeline(
                    pipeline,
                    initial_tasks=(task,),
                    terminal_event_consumer=terminal_event_consumer,
                    **kwargs,
                )
                total += 1
            dataset_completion_consumer(dataset_id)
        return ExecutionResult((), (), (), output_count=total, failure_count=0, skipped_count=0)

    def execute_pipeline(
        self,
        pipeline: Pipeline,
        *,
        initial_tasks: Iterable[object],
        run_id: str | None,
        terminal_event_consumer: Callable[[object], None] | None,
        **kwargs: object,
    ) -> ExecutionResult:
        del pipeline, kwargs
        tasks = tuple(cast(EpisodeRefTask, task) for task in initial_tasks)
        assert terminal_event_consumer is not None
        for task in tasks:
            episode_uids = tuple(ref.episode_uid for ref in task.episode_refs)
            if self.kind == "failed":
                terminal_event_consumer(
                    FailedTask(
                        task_id=task.task_id,
                        stage_name="demo_signature",
                        episode_uids=episode_uids,
                        category=FailureCategory.EPISODE_DATA,
                        action=FailureAction.TERMINATE,
                        error_type="ValueError",
                        message="injected failure",
                        attempts=1,
                        run_id=run_id,
                    )
                )
            else:
                terminal_event_consumer(
                    SkippedTask(
                        task_id=task.task_id,
                        stage_name="demo_signature",
                        episode_uids=episode_uids,
                        reason="injected skip",
                        run_id=run_id,
                    )
                )
        return ExecutionResult(
            (),
            (),
            (),
            output_count=0,
            failure_count=len(tasks) if self.kind == "failed" else 0,
            skipped_count=len(tasks) if self.kind == "skipped" else 0,
        )


def _runner(executor: object, cluster: ClusterClient) -> InlineEvidencePass1Runner:
    return InlineEvidencePass1Runner(
        registry=create_executable_multi_pass_registry(),
        executor=cast(RayDataExecutor, executor),
        cluster_client=cluster,
    )


def test_pass1_preserves_prebound_dataset_stage_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    _write_dataset(dataset)
    recipe = _recipe(dataset)
    registry = create_executable_multi_pass_registry()
    components = recipe.bind(registry)

    def freeze(reader: LeRobotReader, **_: object):
        assert reader is components.reader
        raise RuntimeError("prebound Reader reached Dataset planning")

    monkeypatch.setattr(LeRobotReader, "freeze_task_plan", freeze)
    with pytest.raises(RuntimeError, match="prebound Reader reached Dataset planning"):
        InlineEvidencePass1Runner(
            registry=registry, components=components, cluster_client=_RecordingCluster()
        ).run(recipe, provider_path=tmp_path / "provider", run_id="prebound")


def test_streaming_frozen_identity_matches_materialized_compatibility_path(tmp_path: Path) -> None:
    first = tmp_path / "z-dataset"
    second = tmp_path / "a-dataset"
    _write_dataset(first, episode_count=2)
    _write_dataset(second, episode_count=1)
    reader = LeRobotReader([first, second], max_episodes_per_task=1)

    plans = reader.build_task_plans()
    source_fingerprint, identity = _compute_frozen_identities(reader.freeze_task_plan())

    assert source_fingerprint == compute_source_fingerprint(plans)
    assert identity == compute_frozen_plan_identity(plans)
    assert [manifest.dataset_id for manifest in reader.freeze_task_plan().manifests] == sorted(
        plan.manifest.dataset_id for plan in plans
    )


def test_pass1_runs_bounded_pages_commits_provider_and_resumes_without_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_read_bytes = Path.read_bytes

    def reject_full_manifest_read(path: Path) -> bytes:
        assert path.name != "receipts.v2.jsonl", "the Task receipt log can exceed Driver memory"
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_full_manifest_read)
    dataset = tmp_path / "dataset"
    provider_path = tmp_path / "provider"
    _write_dataset(dataset)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    recipe = _recipe(dataset)
    executor = _DirectExecutor()
    cluster = _RecordingCluster()

    result = _runner(executor, cluster).run(
        recipe,
        provider_path=provider_path,
        run_id="run-1",
    )

    assert result.resumed is False
    assert result.execution.output_count == 4
    assert executor.calls == 4
    assert cluster.enter_count == cluster.exit_count == 1
    assert result.provider_manifest.coverage.is_complete is True
    assert len(result.provider_manifest.shards) == 4
    assert (
        sum(
            1
            for shard in result.provider_manifest.shards
            for _ in InlineEvidenceProvider(InlineEvidenceStore(provider_path)).iter_evidence(shard)
        )
        == 4
    )
    assert (provider_path / "terminal-spool/completion.v2.json").is_file()
    assert (provider_path / "pass1-segment-completion.json").is_file()

    resumed_cluster = _RecordingCluster(fail_on_enter=True)
    resumed_executor = _DirectExecutor()
    resumed = _runner(resumed_executor, resumed_cluster).run(
        recipe,
        provider_path=provider_path,
        run_id="run-1",
    )

    assert resumed.resumed is True
    assert resumed.completion == result.completion
    assert result.input_data_summary is not None
    assert resumed.input_data_summary == result.input_data_summary
    assert resumed_executor.calls == 0
    assert resumed_cluster.enter_count == 0


def test_pass1_resumes_from_terminal_spool_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    provider_path = tmp_path / "provider"
    _write_dataset(dataset)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    recipe = _recipe(dataset)
    first_executor = _DirectExecutor(fail_on_call=2)

    with pytest.raises(RuntimeError, match="injected page failure"):
        _runner(first_executor, _RecordingCluster()).run(
            recipe,
            provider_path=provider_path,
            run_id="run-resume",
        )

    receipts = (provider_path / "terminal-spool/receipts.v2.jsonl").read_text(encoding="utf-8")
    assert len(receipts.splitlines()) == 1
    assert not (provider_path / "terminal-spool/completion.v2.json").exists()

    second_executor = _DirectExecutor()
    result = _runner(second_executor, _RecordingCluster()).run(
        recipe,
        provider_path=provider_path,
        run_id="run-resume",
    )

    assert result.provider_manifest.coverage.is_complete is True
    assert second_executor.calls == 3


def test_pass1_resumes_when_terminal_receipts_already_cover_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    provider_path = tmp_path / "provider"
    _write_dataset(dataset, episode_count=2)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    recipe = _recipe(dataset)
    _runner(_DirectExecutor(), _RecordingCluster()).run(
        recipe,
        provider_path=provider_path,
        run_id="run-full-receipt-resume",
    )
    (provider_path / "pass1-segment-completion.json").unlink()
    resumed_executor = _DirectExecutor()

    result = _runner(resumed_executor, _RecordingCluster()).run(
        recipe,
        provider_path=provider_path,
        run_id="run-full-receipt-resume",
    )

    assert resumed_executor.calls == 0
    assert result.provider_manifest.coverage.is_complete is True


def test_pass1_accepts_fresh_empty_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "empty-dataset"
    _write_dataset(dataset, episode_count=0)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    executor = _DirectExecutor()

    result = _runner(executor, _RecordingCluster()).run(
        _recipe(dataset),
        provider_path=tmp_path / "provider",
        run_id="run-empty-dataset",
    )

    assert executor.calls == 0
    assert result.execution.output_count == 0
    assert result.provider_manifest.coverage.is_complete is True


@pytest.mark.parametrize("kind", ["failed", "skipped"])
def test_pass1_terminal_problem_commits_diagnostic_but_not_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    dataset = tmp_path / "dataset"
    provider_path = tmp_path / "provider"
    _write_dataset(dataset, episode_count=2)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)

    with pytest.raises(Pass1TerminalError) as captured:
        _runner(_TerminalExecutor(kind), _RecordingCluster()).run(
            _recipe(dataset),
            provider_path=provider_path,
            run_id=f"run-{kind}",
        )

    diagnostic = json.loads(Path(captured.value.diagnostic_path).read_text(encoding="utf-8"))
    assert diagnostic["counts"][kind] == 2
    assert len(diagnostic["samples"][kind]) == 2
    assert (provider_path / "terminal-spool/completion.v2.json").is_file()
    assert not (provider_path / "completion.json").exists()
    assert not (provider_path / "pass1-segment-completion.json").exists()


def test_pass1_completed_resume_rejects_provider_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    provider_path = tmp_path / "provider"
    _write_dataset(dataset, episode_count=1)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    recipe = _recipe(dataset)
    _runner(_DirectExecutor(), _RecordingCluster()).run(
        recipe,
        provider_path=provider_path,
        run_id="run-corrupt",
    )
    completion_path = provider_path / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["manifest_digest"] = "0" * 64
    completion_path.write_text(json.dumps(completion), encoding="utf-8")

    with pytest.raises(DataInvariantError, match="provider completion does not match"):
        _runner(_DirectExecutor(), _RecordingCluster(fail_on_enter=True)).run(
            recipe,
            provider_path=provider_path,
            run_id="run-corrupt",
        )


def _partitioned_recipe_and_source(tmp_path: Path, *, count: int = 1):
    from recipe.govern.pipeline.task_plan_store import TaskPlanStore

    first, second = tmp_path / "first", tmp_path / "second"
    _write_dataset(first, episode_count=count)
    _write_dataset(second, episode_count=count)
    document = _recipe(first).to_dict()
    document["reader"]["paths"] = [str(first), str(second)]
    recipe = GovernSpec.from_dict(document)
    reader = LeRobotReader([first, second], max_episodes_per_task=1)
    source = (
        TaskPlanStore(tmp_path / "frozen-plan")
        .prepare(reader.freeze_task_plan(), memory_budget_bytes=1)
        .source
    )
    return recipe, source


def test_partitioned_pass1_notifies_first_dataset_before_second_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, source = _partitioned_recipe_and_source(tmp_path)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    monkeypatch.setattr(
        LeRobotReader, "freeze_task_plan", lambda self: pytest.fail("plan was refrozen")
    )
    executor = _DirectExecutor()
    notified = []
    result = _runner(executor, _RecordingCluster()).run_partitioned(
        recipe,
        provider_path=tmp_path / "provider",
        run_id="partitioned",
        frozen_plan=source,
        dataset_completion_consumer=lambda result: notified.append((result, executor.calls)),
    )
    assert len(result) == 2
    assert [calls for _, calls in notified] == [1, 2]
    assert [entry.frozen_plan_identity.total_count for entry in result] == [1, 1]
    for manifest, entry in zip(source.manifests, result, strict=True):
        assert entry.state_root == str(tmp_path / "provider" / manifest.dataset_id / "task-state")
        assert entry.provider_manifest.coverage.expected_episode_count == 1
        assert entry.provider_manifest.coverage.is_complete
    resumed = []
    _runner(_DirectExecutor(), _RecordingCluster(fail_on_enter=True)).run_partitioned(
        recipe,
        provider_path=tmp_path / "provider",
        run_id="partitioned",
        frozen_plan=source,
        dataset_completion_consumer=resumed.append,
    )
    assert len(resumed) == 2
    assert all(entry.resumed for entry in resumed)


def test_partitioned_pass1_resumes_datasets_independently_after_later_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, source = _partitioned_recipe_and_source(tmp_path)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    notified = []
    with pytest.raises(RuntimeError, match="injected page failure"):
        _runner(_DirectExecutor(fail_on_call=2), _RecordingCluster()).run_partitioned(
            recipe,
            provider_path=tmp_path / "provider",
            run_id="partitioned",
            frozen_plan=source,
            dataset_completion_consumer=notified.append,
        )
    assert len(notified) == 1
    first_digest = notified[0].completion.completion_digest
    executor = _DirectExecutor()
    resumed = []
    result = _runner(executor, _RecordingCluster()).run_partitioned(
        recipe,
        provider_path=tmp_path / "provider",
        run_id="partitioned",
        frozen_plan=source,
        dataset_completion_consumer=resumed.append,
    )
    assert executor.calls == 1
    assert result[0].resumed and not result[1].resumed
    assert result[0].completion.completion_digest == first_digest
    assert len(resumed) == 2


def test_partitioned_pass1_progress_counts_partial_durable_receipts_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, source = _partitioned_recipe_and_source(tmp_path, count=3)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    progress = []

    def execute(executor):
        return _runner(executor, _RecordingCluster()).run_partitioned(
            recipe,
            provider_path=tmp_path / "provider",
            run_id="partial-progress",
            frozen_plan=source,
            dataset_completion_consumer=lambda _: None,
            episode_progress=lambda count, restored: progress.append((count, restored)),
        )

    with pytest.raises(RuntimeError, match="injected page failure"):
        execute(_DirectExecutor(fail_on_call=2))
    assert progress == [(1, False)]
    progress.clear()
    execute(_DirectExecutor())
    assert sum(count for count, restored in progress if restored) == 1
    assert sum(count for count, restored in progress if not restored) == 5


def test_partitioned_empty_datasets_finish_without_starting_cluster(tmp_path: Path) -> None:
    recipe, source = _partitioned_recipe_and_source(tmp_path, count=0)
    notified = []
    result = _runner(_DirectExecutor(), _RecordingCluster(fail_on_enter=True)).run_partitioned(
        recipe,
        provider_path=tmp_path / "provider",
        run_id="empty",
        frozen_plan=source,
        dataset_completion_consumer=notified.append,
    )
    assert len(result) == len(notified) == 2
    assert all(entry.frozen_plan_identity.total_count == 0 for entry in result)


class _OneFailedTaskExecutor(_DirectExecutor):
    def execute_pipeline(self, pipeline, **kwargs):
        if self.calls == 1:
            self.calls += 1
            return _TerminalExecutor("failed").execute_pipeline(pipeline, **kwargs)
        return super().execute_pipeline(pipeline, **kwargs)


def test_failed_task_resume_preserves_successful_task_states(tmp_path, monkeypatch):
    import hashlib

    dataset, provider = tmp_path / "input", tmp_path / "provider"
    _write_dataset(dataset, episode_count=4)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    recipe = _recipe(dataset)
    with pytest.raises(Pass1TerminalError):
        _runner(_OneFailedTaskExecutor(), _RecordingCluster()).run(
            recipe, provider_path=provider, run_id="resume-failed"
        )
    states = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (provider / "task-state/tasks").rglob("*.json")
    }
    assert len(states) == 3
    executor = _DirectExecutor()
    result = _runner(executor, _RecordingCluster()).run(
        recipe, provider_path=provider, run_id="resume-failed"
    )
    assert executor.calls == 1
    assert result.provider_manifest.coverage.is_complete
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == sha for path, sha in states.items())
    archives = list(provider.glob("terminal-spool.incomplete-*"))
    assert len(archives) == 1
    assert (archives[0] / "completion.v2.json").exists()
    assert b'"kind":"failed"' in b"".join(p.read_bytes() for p in archives[0].rglob("*.jsonl"))
    replay = _DirectExecutor()
    _runner(replay, _RecordingCluster()).run(recipe, provider_path=provider, run_id="resume-failed")
    assert replay.calls == 0


def test_partitioned_failed_task_resume_preserves_completed_dataset(tmp_path, monkeypatch):
    recipe, source = _partitioned_recipe_and_source(tmp_path)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    completed = []
    with pytest.raises(Pass1TerminalError):
        _runner(_OneFailedTaskExecutor(), _RecordingCluster()).run_partitioned(
            recipe,
            provider_path=tmp_path / "provider",
            run_id="partitioned-failed",
            frozen_plan=source,
            dataset_completion_consumer=completed.append,
        )
    assert len(completed) == 1
    original_digest = completed[0].completion.completion_digest
    executor = _DirectExecutor()
    result = _runner(executor, _RecordingCluster()).run_partitioned(
        recipe,
        provider_path=tmp_path / "provider",
        run_id="partitioned-failed",
        frozen_plan=source,
        dataset_completion_consumer=lambda _: None,
    )
    assert executor.calls == 1
    assert result[0].resumed and not result[1].resumed
    assert result[0].completion.completion_digest == original_digest


@pytest.mark.parametrize("cut", ["before_archive", "before_promote", "after_promote"])
def test_failed_spool_rebuild_recovers_directory_switch_interruption(tmp_path, monkeypatch, cut):
    from recipe.govern.pipeline.multipass import pass1

    dataset, provider = tmp_path / "input", tmp_path / "provider"
    _write_dataset(dataset, episode_count=2)
    monkeypatch.setattr(LeRobotReader, "read_episode_task", _read_without_media)
    recipe = _recipe(dataset)
    with pytest.raises(Pass1TerminalError):
        _runner(_OneFailedTaskExecutor(), _RecordingCluster()).run(
            recipe, provider_path=provider, run_id="switch-cut"
        )
    root = provider / "terminal-spool"
    replace = pass1.os.replace
    injected = []

    def interrupted(src, dst):
        matches = Path(src) == root if cut == "before_archive" else Path(dst) == root
        if matches and not injected:
            injected.append(True)
            if cut == "after_promote":
                replace(src, dst)
            raise OSError("directory switch interrupted")
        return replace(src, dst)

    with monkeypatch.context() as scoped:
        scoped.setattr(pass1.os, "replace", interrupted)
        with pytest.raises(OSError, match="directory switch interrupted"):
            _runner(_DirectExecutor(), _RecordingCluster()).run(
                recipe, provider_path=provider, run_id="switch-cut"
            )
    executor = _DirectExecutor()
    result = _runner(executor, _RecordingCluster()).run(
        recipe, provider_path=provider, run_id="switch-cut"
    )
    assert executor.calls == 1
    assert result.provider_manifest.coverage.is_complete


def test_partitioned_failed_episode_policy_is_per_dataset_and_no_evidence_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, source = _partitioned_recipe_and_source(tmp_path)

    def failed_read(self: LeRobotReader, task: EpisodeRefTask) -> EpisodeTask:
        result = _read_without_media(self, task)
        for episode in result.episodes:
            episode.mark_failed("reader", "attributable input failure")
        return result

    monkeypatch.setattr(LeRobotReader, "read_episode_task", failed_read)
    notified = []
    result = _runner(_DirectExecutor(), _RecordingCluster()).run_partitioned(
        recipe,
        provider_path=tmp_path / "provider",
        run_id="failed",
        frozen_plan=source,
        dataset_completion_consumer=notified.append,
    )
    assert len(result) == 2
    for manifest, entry in zip(source.manifests, result, strict=True):
        provider = InlineEvidenceProvider(
            InlineEvidenceStore(tmp_path / "provider" / manifest.dataset_id)
        )
        records = [
            row for shard in provider.manifest.shards for row in provider.iter_records(shard)
        ]
        assert len(records) == 1
        assert records[0]["evidence"] == {}
        assert entry.provider_manifest.coverage.is_complete
