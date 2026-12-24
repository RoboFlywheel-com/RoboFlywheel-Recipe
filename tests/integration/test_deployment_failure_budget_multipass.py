# ruff: noqa: E402, I001
"""Deployment budgets must reach real Pass 2 workers and durable publication."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

pytest.importorskip("ray")
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    DemoDedupConverge,
    DemoPass2AuditOperator,
    DemoSignatureOperator,
)

from recipe.common.core import ComponentKind, Episode
from recipe.common.core.errors import EpisodeExecutionError, ExecutionContext
from recipe.deployment import DeploymentProfile
from recipe.executor.cluster import ClusterClient
from recipe.govern.governance import read_governance_parquet
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.registry import create_builtin_registry
from recipe.govern.runtime import RuntimeBootstrapCompiler
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators import Operator, OperatorProperties

pytestmark = pytest.mark.ray


class Pass2BudgetFailure(Operator):
    def __init__(self, *, failures: int) -> None:
        super().__init__(
            name="pass2_budget_failure",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.failures = failures

    def process_episode(self, episode: Episode) -> None:
        if episode.source_ref.source_order < self.failures:
            raise EpisodeExecutionError(
                "injected exhausted Pass 2 request",
                context=ExecutionContext(stage_name=self.name, episode_uid=episode.episode_uid),
            )


@pytest.mark.parametrize("ratio,failures", [(0.05, 1), (None, 1), (0.05, 2)])
def test_two_dataset_pass2_uses_deployment_budget_and_publishes_failed_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ratio: float | None, failures: int
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    datasets = [tmp_path / "input" / name for name in ("first", "second")]
    for dataset in datasets:
        write_lerobot_dataset(dataset, episode_count=20, frames_per_episode=1)
    raw = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    raw["reader"]["paths"] = [str(path) for path in datasets]
    raw["reader"]["max_episodes_per_task"] = 20
    raw["pipeline"][1]["converge"]["threshold"] = 0
    raw["pipeline"].insert(2, {"pass2_budget_failure": {"failures": failures}})
    raw["failure_policy"] = {"max_attempts": 1}
    recipe = GovernSpec.from_dict(raw)
    registry = create_builtin_registry()
    for name, kind, factory in (
        ("demo_signature", ComponentKind.OPERATOR, DemoSignatureOperator),
        ("demo_dedup", ComponentKind.CONVERGE_OP, DemoDedupConverge),
        ("demo_pass2_audit", ComponentKind.OPERATOR, DemoPass2AuditOperator),
        ("pass2_budget_failure", ComponentKind.OPERATOR, Pass2BudgetFailure),
    ):
        registry.register(name=name, kind=kind, factory=factory)
    deployment_raw = deployment_document(tmp_path, source=(tmp_path / "input").as_uri())
    deployment_raw["runtime"]["multipass_schedule"] = "all_pass1"
    deployment_raw["runtime"]["evidence"] = {"enabled": False}
    deployment_raw["execution"] = {"max_failed_episode_ratio": ratio}
    deployment = DeploymentProfile.from_dict(deployment_raw)
    run_id = "multipass-budget"

    def runtime() -> Runtime:
        bootstrap = RuntimeBootstrapCompiler(
            deployment=deployment,
            environment={},
            cluster_client=ClusterClient(num_cpus=2),
            dataset_input_uris=(path.as_uri() for path in datasets),
        ).compile(run_id, generate=False)
        assert bootstrap.context.plan.max_failed_episode_ratio == ratio
        return Runtime(
            registry=registry,
            runtime_bootstrap=bootstrap,
            governance_scratch_root=tmp_path / "scratch",
        )

    if ratio is None or failures == 2:
        with pytest.raises(
            Exception, match="injected exhausted|task_stage_failure_budget_exceeded"
        ):
            runtime().run(recipe, run_id=run_id)
        assert not list((tmp_path / "publication").rglob(f"{run_id}.parquet"))
        return

    result = runtime().run(recipe, run_id=run_id)
    assert result.output.total_episodes == 40
    summary = []
    for dataset in result.output.datasets:
        path = Path(unquote(urlsplit(dataset.artifact_ref.location.uri).path))
        _, rows = read_governance_parquet(path)
        assert len(rows) == 20
        failed = [row for row in rows if row.episode_state.value == "failed"]
        assert len(failed) == 1
        facts = {fact.stage_name: fact.outcome.value for fact in failed[0].records}
        assert facts["pass2_budget_failure"] == "failed"
        assert facts["demo_pass2_audit"] == "skipped"
        assert sum(row.episode_state.value == "active" for row in rows) == 19
        summary.append({"path": str(path), "rows": len(rows), "failed": len(failed)})
    (tmp_path / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    restored = runtime().run(recipe, run_id=run_id)
    assert restored.output.total_episodes == 40
    assert sum(item.pass2.processed_episodes for item in restored.dataset_results) == 0
