"""Cross-Dataset scheduling and recovery through the public Runtime."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray")
from tests.lerobot_test_data import write_lerobot_dataset
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    DemoDedupConverge,
    DemoPass2AuditOperator,
    DemoSignatureOperator,
    create_executable_multi_pass_registry,
)

from recipe.common.core import ComponentKind
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.stage import StageResources
from recipe.common.observability.common.storage import load_status_snapshot
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterClient
from recipe.govern.pipeline.multipass.pass1 import InlineEvidencePass1Runner
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.registry import create_builtin_registry
from recipe.govern.runtime.context import compile_runtime_plan
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.ray


class ActorSignature(DemoSignatureOperator):
    def __init__(self, *, num_hashes):
        super().__init__(num_hashes=num_hashes)
        self.resources = StageResources(cpus=2)

    def setup(self):
        pass


class ActorAudit(DemoPass2AuditOperator):
    def __init__(self, *, label):
        super().__init__(label=label)
        self.resources = StageResources(cpus=2)

    def setup(self):
        pass


class LargerActorSignature(ActorSignature):
    def __init__(self, *, num_hashes):
        super().__init__(num_hashes=num_hashes)
        self.resources = StageResources(cpus=3)


@pytest.mark.parametrize("schedule", ["all_pass1", "dataset"])
def test_serial_actor_phases_fit_without_joint_residency(tmp_path: Path, schedule: str) -> None:
    paths = [tmp_path / "input" / name for name in ("first", "second")]
    for path in paths:
        write_lerobot_dataset(path, episode_count=1)
    raw = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    raw["reader"]["paths"] = [str(path) for path in paths]
    recipe = GovernSpec.from_dict(raw)
    registry = create_builtin_registry()
    registry.register(name="demo_dedup", kind=ComponentKind.CONVERGE_OP, factory=DemoDedupConverge)
    for name, factory in (("demo_signature", ActorSignature), ("demo_pass2_audit", ActorAudit)):
        registry.register(name=name, kind=ComponentKind.OPERATOR, factory=factory)
    plan = replace(
        compile_runtime_plan(
            {"EC_RUN_DIR": str(tmp_path), "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints")}
        ),
        multipass_schedule=schedule,
    )

    def runtime() -> Runtime:
        return Runtime(
            registry=registry,
            cluster_client=ClusterClient(num_cpus=4),
            stores=StoreSet(
                {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            runtime_plan=plan,
            governance_scratch_root=tmp_path / "scratch",
        )

    if schedule == "dataset":
        with pytest.raises(ConfigurationError, match="Run Actor minimum cohorts"):
            runtime().run(recipe, run_id="actor-phases")
        assert not (tmp_path / "runs/actor-phases/dataset-events.jsonl").exists()
        return
    result = runtime().run(recipe, run_id="actor-phases")
    assert result.output.total_episodes == 2
    events = [
        json.loads(line)
        for line in (tmp_path / "runs/actor-phases/dataset-events.jsonl").read_text().splitlines()
    ]
    commits = [item["time_ns"] for item in events if item["phase"] == "pass1_committed"]
    downstream = [
        item["time_ns"] for item in events if item["phase"] in {"converge_started", "pass2_started"}
    ]
    assert len(commits) == 2 and len(downstream) == 4
    assert max(commits) < min(downstream)
    restored = runtime().run(recipe, run_id="actor-phases")
    assert restored.output.total_episodes == 2
    assert sum(item.pass2.processed_episodes for item in restored.dataset_results) == 0
    status = load_status_snapshot(tmp_path / "runs/actor-phases/status.json")
    assert status.multipass_progress is not None
    assert {
        (item.restored_episodes, item.processed_episodes)
        for item in status.multipass_progress.values()
    } == {(2, 0)}
    assert status.progress.restored_episodes == 2


def test_all_pass1_interruption_blocks_downstream_and_resume_preserves_completed_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [tmp_path / "input" / name for name in ("first", "second")]
    for path in paths:
        write_lerobot_dataset(path, episode_count=2)
    raw = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    raw["reader"]["paths"] = [str(path) for path in paths]
    raw["reader"]["max_episodes_per_task"] = 1
    recipe = GovernSpec.from_dict(raw)
    plan = replace(
        compile_runtime_plan(
            {
                "EC_RUN_DIR": str(tmp_path),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
                "EC_STATUS_REFRESH_SECONDS": "0",
            }
        ),
        multipass_schedule="all_pass1",
    )
    stores = StoreSet(
        {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
    )

    def runtime() -> Runtime:
        return Runtime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=ClusterClient(num_cpus=4),
            stores=stores,
            runtime_plan=plan,
            governance_scratch_root=tmp_path / "scratch",
        )

    original = InlineEvidencePass1Runner.run_partitioned
    committed = []
    status_path = tmp_path / "runs/barrier-recovery/status.json"

    def interrupted(self, recipe, *, dataset_completion_consumer, **kwargs):
        def notify(result):
            dataset_completion_consumer(result)
            committed.append(result)
            status = load_status_snapshot(status_path)
            assert status.progress.total_episodes == 4
            assert status.progress.terminal_episodes == 0
            assert status.multipass_progress is not None
            assert status.multipass_progress["pass1"].processed_episodes >= 2
            raise RuntimeError("injected Pass 1 interruption")

        return original(self, recipe, dataset_completion_consumer=notify, **kwargs)

    monkeypatch.setattr(InlineEvidencePass1Runner, "run_partitioned", interrupted)
    with pytest.raises(RuntimeError, match="injected Pass 1 interruption"):
        runtime().run(recipe, run_id="barrier-recovery")
    assert len(committed) == 1
    events_path = tmp_path / "runs/barrier-recovery/dataset-events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert not any(item["phase"] in {"converge_started", "pass2_started"} for item in events)
    previous_digest = committed[0].completion.completion_digest
    restored = []

    def resumed(self, recipe, *, dataset_completion_consumer, **kwargs):
        def notify(result):
            restored.append(result)
            dataset_completion_consumer(result)

        return original(self, recipe, dataset_completion_consumer=notify, **kwargs)

    monkeypatch.setattr(InlineEvidencePass1Runner, "run_partitioned", resumed)
    result = runtime().run(recipe, run_id="barrier-recovery")
    assert result.output.total_episodes == 4
    assert len(restored) == 2
    assert any(p.resumed and p.completion.completion_digest == previous_digest for p in restored)
    status = load_status_snapshot(status_path)
    assert status.multipass_progress is not None
    assert status.multipass_progress["pass1"].restored_episodes >= 2
    assert status.multipass_progress["pass1"].terminal_episodes == 4
    assert status.multipass_progress["converge"].processed_episodes == 4
    assert status.multipass_progress["pass2"].processed_episodes == 4
    assert status.progress.processed_episodes == 4
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    commits = [item["time_ns"] for item in events if item["phase"] == "pass1_committed"]
    downstream = [
        item["time_ns"] for item in events if item["phase"] in {"converge_started", "pass2_started"}
    ]
    assert len(downstream) == 4
    assert min(downstream) > max(commits)


def test_stage2_only_resume_does_not_require_finished_stage1_hardware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_lerobot_dataset(tmp_path / "input", episode_count=1)
    raw = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    raw["reader"]["paths"] = [str(tmp_path / "input")]
    recipe = GovernSpec.from_dict(raw)
    registry = create_builtin_registry()
    for name, kind, factory in (
        ("demo_signature", ComponentKind.OPERATOR, LargerActorSignature),
        ("demo_pass2_audit", ComponentKind.OPERATOR, ActorAudit),
        ("demo_dedup", ComponentKind.CONVERGE_OP, DemoDedupConverge),
    ):
        registry.register(name=name, kind=kind, factory=factory)
    plan = replace(
        compile_runtime_plan(
            {"EC_RUN_DIR": str(tmp_path), "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints")}
        ),
        multipass_schedule="all_pass1",
    )

    def runtime(cpus):
        return Runtime(
            registry=registry,
            cluster_client=ClusterClient(num_cpus=cpus),
            stores=StoreSet(
                {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            runtime_plan=plan,
            governance_scratch_root=tmp_path / "scratch",
        )

    original = InlineEvidencePass1Runner.run_partitioned

    def interrupted(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise RuntimeError("injected after full Pass 1 commit")

    monkeypatch.setattr(InlineEvidencePass1Runner, "run_partitioned", interrupted)
    with pytest.raises(RuntimeError, match="after full Pass 1 commit"):
        runtime(4).run(recipe, run_id="smaller-resume")
    events_path = tmp_path / "runs/smaller-resume/dataset-events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [item["phase"] for item in events] == ["pass1_committed"]
    restored = []

    def resumed(self, *args, **kwargs):
        results = original(self, *args, **kwargs)
        restored.extend(results)
        return results

    monkeypatch.setattr(InlineEvidencePass1Runner, "run_partitioned", resumed)
    # Stage1 requires 3 CPU resident + 1 CPU drain; only Stage2 fits now.
    result = runtime(3).run(recipe, run_id="smaller-resume")
    assert result.output.total_episodes == 1
    assert len(restored) == 1 and restored[0].resumed
