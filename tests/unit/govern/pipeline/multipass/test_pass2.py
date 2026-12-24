# ruff: noqa: E402, I001
from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    commit_demo_decisions,
    create_executable_multi_pass_registry,
    load_runtime_recipe,
)

from recipe.executor.cluster import ClusterClient
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.pipeline.multipass.cooperative import run_steps
from recipe.govern.pipeline.multipass.pass2 import GovernancePass2Runner
from recipe.govern.stages.writers import GovernanceFinalizationSession


class _RecordingClusterClient(ClusterClient):
    def __init__(self) -> None:
        self.entered = False
        self.exited = False

    def __enter__(self) -> _RecordingClusterClient:
        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.exited = True


def _governance_dependencies(work_dir: Path) -> tuple[StoreSet, Path]:
    return (
        StoreSet(
            {
                "workspace": PosixArtifactStore(
                    work_dir.resolve(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        work_dir / "governance-scratch",
    )


def test_pass2_result_shard_resume_after_finalization_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = create_executable_multi_pass_registry()
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    decisions_path = tmp_path / "decisions"
    run_id = "pass2-result-shards"
    commit_demo_decisions(
        recipe,
        registry=registry,
        decisions_path=decisions_path,
        run_id=run_id,
    )
    stores, scratch = _governance_dependencies(tmp_path)
    checkpoint_path = tmp_path / "checkpoints"

    def runner() -> GovernancePass2Runner:
        return GovernancePass2Runner(
            registry=registry,
            cluster_client=ClusterClient(num_cpus=2),
            checkpoint_result_protocol="result-shard/v1",
            stores=stores,
            governance_scratch_root=scratch,
        )

    original_finalize = GovernanceFinalizationSession.finish
    progress: list[tuple[int, bool]] = []

    def execute():
        return run_steps(
            runner().run_steps(
                recipe,
                decisions_path=decisions_path,
                checkpoint_path=checkpoint_path,
                run_id=run_id,
                plan_shard_size=1,
                episode_progress=lambda count, restored: progress.append((count, restored)),
            )
        )

    def fail_finalization(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected finalization interruption")

    monkeypatch.setattr(GovernanceFinalizationSession, "finish", fail_finalization)
    with pytest.raises(RuntimeError, match="injected finalization interruption"):
        execute()
    committed = sum(count for count, restored in progress if not restored)
    assert committed > 0
    assert all(not restored for _, restored in progress)
    monkeypatch.setattr(GovernanceFinalizationSession, "finish", original_finalize)

    run_directory = checkpoint_path / run_id
    assert list((run_directory / "results").glob("*.parquet"))
    assert not (run_directory / "result-spool").exists()
    run_metadata = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    assert run_metadata["result_protocol"] == "result-shard/v1"

    progress.clear()
    resumed = execute()
    assert resumed.output.total_episodes > 0
    assert resumed.restored_episodes == resumed.output.total_episodes
    assert resumed.processed_episodes == 0
    assert all(restored for _, restored in progress)
    assert sum(count for count, _ in progress) == committed == resumed.output.total_episodes
    assert not (run_directory / "results").exists()


def test_checkpoint_actor_setup_failure_closes_cluster_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = create_executable_multi_pass_registry()
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    decisions_path = tmp_path / "decisions"
    commit_demo_decisions(
        recipe,
        registry=registry,
        decisions_path=decisions_path,
        run_id="actor-setup-failure",
    )
    cluster = _RecordingClusterClient()
    stores, scratch = _governance_dependencies(tmp_path)

    def fail_actor_setup(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checkpoint actor setup failed")

    monkeypatch.setattr(
        "recipe.govern.pipeline.multipass.pass2.create_or_get_checkpoint_actor",
        fail_actor_setup,
    )

    with pytest.raises(RuntimeError, match="checkpoint actor setup failed"):
        GovernancePass2Runner(
            registry=registry,
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
        ).run(
            recipe,
            decisions_path=decisions_path,
            checkpoint_path=tmp_path / "checkpoints",
            run_id="actor-setup-failure",
            plan_shard_size=1,
        )

    assert cluster.entered is True
    assert cluster.exited is True
