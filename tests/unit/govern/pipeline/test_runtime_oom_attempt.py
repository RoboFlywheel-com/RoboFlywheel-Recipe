from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from recipe.common.core.errors import ContractError
from recipe.executor.oom import OomFlowController
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec


@pytest.mark.parametrize("failed_first_attempt", [False, True])
def test_runtime_resets_history_once_per_public_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_first_attempt: bool
) -> None:
    recipe = GovernSpec.from_dict(
        {
            "name": "oom-attempt",
            "reader": {"type": "lerobot", "paths": [str(tmp_path / "input")]},
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )
    path = tmp_path / "oom.json"
    controller = OomFlowController(path)
    controller.resolve_stage(
        run_id="run", stage_name="quality", baseline_parallelism=1, baseline_batch_size=1
    )
    runtime = Runtime(
        executor=RayDataExecutor(oom_flow_path=path),
        environment={"EC_RUN_DIR": str(tmp_path)},
    )
    calls = 0

    def execute(self: Runtime, recipe: GovernSpec, **kwargs: object) -> Any:
        nonlocal calls
        calls += 1
        state = controller.resolve_stage(
            run_id="run", stage_name="quality", baseline_parallelism=8, baseline_batch_size=4
        )
        assert (state.parallelism_cap, state.batch_size, state.generation) == (8, 4, 0)
        controller.record_oom(
            run_id="run",
            stage_name="quality",
            flow_generation=0,
            baseline_parallelism=8,
            baseline_batch_size=4,
            episode_uids=("e",),
            worker_id="worker",
            execution_condition_digest="condition",
            idempotent=True,
        )
        # Reconstructing an Executor for an internal retry must not reset the state.
        rebuilt = RayDataExecutor(oom_flow_path=path).oom_flow_controller
        assert rebuilt is not None
        state = rebuilt.resolve_stage(
            run_id="run", stage_name="quality", baseline_parallelism=8, baseline_batch_size=4
        )
        assert (state.parallelism_cap, state.generation) == (4, 1)
        competing = Runtime(
            executor=RayDataExecutor(oom_flow_path=path),
            environment={"EC_RUN_DIR": str(tmp_path)},
        )
        with pytest.raises(ContractError, match="already active"):
            competing.run(recipe, run_id="run")
        assert controller.snapshot()["runs"]["run"]["stages"]["quality"]["generation"] == 1
        if failed_first_attempt and calls == 1:
            raise RuntimeError("interrupted")
        return None

    monkeypatch.setattr(Runtime, "_run_with_logging_context", execute)
    if failed_first_attempt:
        with pytest.raises(RuntimeError, match="interrupted"):
            runtime.run(recipe, run_id="run")
    else:
        runtime.run(recipe, run_id="run")
    runtime.run(recipe, run_id="run")
    assert calls == 2
