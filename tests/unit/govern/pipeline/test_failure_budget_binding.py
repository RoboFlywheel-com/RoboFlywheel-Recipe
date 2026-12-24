# ruff: noqa: E402, I001
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from tests.multipass_fixtures import DEFAULT_RECIPE, create_executable_multi_pass_registry

from recipe.govern.pipeline import planning
from recipe.govern.pipeline import runtime as singlepass_runtime
from recipe.govern.pipeline.multipass import partitioned_pass1, pass1
from recipe.govern.pipeline.multipass import runtime as multipass_runtime
from recipe.govern.runtime import compile_runtime_plan
from recipe.govern.spec import GovernSpec


class PlanCaptured(Exception):
    pass


@pytest.mark.parametrize("ratio", [None, 0, 0.05])
@pytest.mark.parametrize("entry", ["single", "multi", "pass1", "partitioned"])
def test_runtime_entry_compiles_deployment_budget_before_data_or_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ratio: float | None, entry: str
) -> None:
    registry = create_executable_multi_pass_registry()
    recipe = GovernSpec.from_yaml(DEFAULT_RECIPE)
    runtime_plan = replace(
        compile_runtime_plan({"EC_RUN_DIR": str(tmp_path)}), max_failed_episode_ratio=ratio
    )
    captured = []

    def compile_and_stop(**kwargs):
        captured.append(planning.compile_execution_plan(**kwargs))
        raise PlanCaptured

    if entry == "single":
        module = singlepass_runtime
        runner = singlepass_runtime.Runtime(registry=registry, runtime_plan=runtime_plan)
    elif entry == "multi":
        module = multipass_runtime
        runner = multipass_runtime.MultiPassRuntime(registry=registry, runtime_plan=runtime_plan)
    else:
        module = pass1 if entry == "pass1" else partitioned_pass1
        runner = pass1.InlineEvidencePass1Runner(registry=registry, max_failed_episode_ratio=ratio)
    monkeypatch.setattr(module, "compile_execution_plan", compile_and_stop)
    with pytest.raises(PlanCaptured):
        if entry in {"single", "multi"}:
            runner.run(recipe, run_id="binding-budget")
        elif entry == "pass1":
            runner.run(recipe, run_id="binding-budget", provider_path=tmp_path / "provider")
        else:
            runner.run_partitioned(
                recipe,
                run_id="binding-budget",
                provider_path=tmp_path / "provider",
                frozen_plan=None,
                dataset_completion_consumer=lambda _: None,
            )
    assert len(captured) == 1
    assert captured[0].failure_policy.max_failed_episode_ratio == ratio
    assert captured[0].recipe_snapshot["failure_policy"] == recipe.failure_policy.to_dict()
    assert "max_failed_episode_ratio" not in captured[0].recipe_snapshot["failure_policy"]


def test_pass2_budget_is_part_of_segment_recovery_identity(tmp_path, monkeypatch):
    from tests.lerobot_test_data import write_lerobot_dataset
    from tests.multipass_fixtures import commit_demo_decisions

    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
    from recipe.govern.pipeline.multipass import pass2

    dataset = tmp_path / "input"
    write_lerobot_dataset(dataset)
    recipe = GovernSpec.from_yaml(DEFAULT_RECIPE)
    document = recipe.to_dict()
    document["reader"]["paths"] = [str(dataset)]
    recipe = GovernSpec.from_dict(document)
    registry = create_executable_multi_pass_registry()
    decisions_path = tmp_path / "decisions"
    commit_demo_decisions(
        recipe, registry=registry, decisions_path=decisions_path, run_id="pass2-budget"
    )
    stores = StoreSet(
        {"workspace": PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.CLUSTER_SHARED)}
    )
    captured = []
    record_type = pass2.RunCheckpointRecord

    def record_and_stop(**kwargs):
        captured.append(record_type(**kwargs))
        raise PlanCaptured

    monkeypatch.setattr(pass2, "RunCheckpointRecord", record_and_stop)
    for ratio in [None, 0, 0.05, 0.1, None]:
        with pytest.raises(PlanCaptured):
            pass2.GovernancePass2Runner(
                registry=registry,
                stores=stores,
                governance_scratch_root=tmp_path / "scratch",
                max_failed_episode_ratio=ratio,
            ).run(
                recipe,
                run_id="pass2-budget",
                decisions_path=decisions_path,
                checkpoint_path=tmp_path / "checkpoints",
            )
    fingerprints = [record.plan_fingerprint for record in captured]
    assert fingerprints[0] == fingerprints[-1]
    assert len(set(fingerprints[:-1])) == 4
    assert "max_failed_episode_ratio" not in recipe.to_dict()["failure_policy"]
