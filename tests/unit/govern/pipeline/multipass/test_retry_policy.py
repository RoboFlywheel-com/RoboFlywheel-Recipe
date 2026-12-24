from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from tests.lerobot_test_data import write_lerobot_dataset
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    DemoPass2AuditOperator,
    DemoSignatureOperator,
    commit_demo_decisions,
    create_executable_multi_pass_registry,
    load_runtime_recipe,
)
from tests.unit.govern.pipeline.multipass.test_pass1_runtime import (
    _DirectExecutor,
    _recipe,
    _RecordingCluster,
    _runner,
)

from recipe.common.core.errors import WorkerExecutionError
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.pipeline.multipass import pass2 as pass2_module
from recipe.govern.pipeline.multipass.pass2 import GovernancePass2Runner


@pytest.mark.parametrize("allowed,attempts", [(False, 1), (True, 3)])
def test_stage1_worker_loss_respects_operator_retry_permissions(
    tmp_path, monkeypatch, allowed, attempts
):
    root = tmp_path / "input"
    write_lerobot_dataset(root)
    original = DemoSignatureOperator.__init__

    def initialize(self, **kwargs):
        original(self, **kwargs)
        self.properties = replace(self.properties, allows_retry=allowed)

    monkeypatch.setattr(DemoSignatureOperator, "__init__", initialize)

    class Crash(_DirectExecutor):
        def execute_dataset_pipeline(self, *args, **kwargs):
            self.calls += 1
            raise WorkerExecutionError("worker disappeared")

    executor = Crash()
    with pytest.raises(WorkerExecutionError):
        _runner(executor, _RecordingCluster()).run(
            _recipe(root),
            provider_path=tmp_path / "provider",
            run_id="retry",
        )
    assert executor.calls == attempts


@pytest.mark.parametrize("allowed,attempts", [(False, 1), (True, 3)])
def test_stage2_worker_loss_respects_operator_retry_permissions(
    tmp_path: Path, monkeypatch, allowed, attempts
):
    root = tmp_path / "input"
    write_lerobot_dataset(root)
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    document = recipe.to_dict()
    document["reader"]["paths"] = [str(root)]
    from recipe.govern.spec import GovernSpec

    recipe = GovernSpec.from_dict(document)
    registry = create_executable_multi_pass_registry()
    commit_demo_decisions(
        recipe, registry=registry, decisions_path=tmp_path / "decisions", run_id="retry"
    )
    original = DemoPass2AuditOperator.__init__

    def initialize(self, **kwargs):
        original(self, **kwargs)
        self.properties = replace(self.properties, allows_retry=allowed)

    monkeypatch.setattr(DemoPass2AuditOperator, "__init__", initialize)
    monkeypatch.setattr(
        pass2_module, "create_or_get_checkpoint_actor", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(pass2_module, "shutdown_checkpoint_actor", lambda **kwargs: None)

    class Crash:
        calls = 0

        def execute_task_stream(self, *args, **kwargs):
            self.calls += 1
            raise WorkerExecutionError("worker disappeared")

    executor = Crash()
    runner = GovernancePass2Runner(
        registry=registry,
        cluster_client=_RecordingCluster(),
        executor=cast(Any, executor),
        stores=StoreSet({"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)}),
        governance_scratch_root=tmp_path / "scratch",
    )
    with pytest.raises(WorkerExecutionError):
        runner.run(
            recipe,
            decisions_path=tmp_path / "decisions",
            checkpoint_path=tmp_path / "checkpoint",
            run_id="retry",
        )
    assert executor.calls == attempts
