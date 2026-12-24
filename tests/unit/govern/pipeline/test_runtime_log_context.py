from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.version import InvalidVersion, Version

from recipe.common.observability.common.context import CorrelationContext
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.diagnostics.locator import locate_diagnostic_slice
from recipe.common.observability.diagnostics.models import CodePointerRole
from recipe.common.observability.logging.context import (
    bind_log_context,
    current_correlation_context,
)
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec


@pytest.fixture
def govern_recipe(tmp_path: Path) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "log-context",
            "reader": {"type": "lerobot", "paths": [str(tmp_path / "input")]},
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )


class _Observer:
    def __init__(self) -> None:
        self.started = False
        self.succeeded = False
        self.recorded_error: BaseException | None = None

    def start(self) -> None:
        assert current_correlation_context() == CorrelationContext(run_id="run-1")
        self.started = True

    def succeed(
        self,
        *,
        total_episodes: int | None = None,
        cleanup_pending: bool = False,
        cleanup_reason: str | None = None,
    ) -> None:
        assert total_episodes == 3
        assert cleanup_pending is False
        assert cleanup_reason is None
        assert current_correlation_context() == CorrelationContext(run_id="run-1")
        self.succeeded = True

    def record_exception(self, error: BaseException, *, incomplete: bool = False) -> None:
        del incomplete
        assert current_correlation_context() == CorrelationContext(run_id="run-1")
        self.recorded_error = error

    def record_stage_metrics(self, snapshot: object) -> None:
        del snapshot


def test_runtime_binds_run_context_and_restores_outer_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    govern_recipe: GovernSpec,
) -> None:
    observer = _Observer()
    runtime = Runtime(environment={"EC_RUN_DIR": str(tmp_path)})

    monkeypatch.setattr(Runtime, "_create_run_observer", lambda self, run_id: observer)

    def fake_run(
        self: Runtime,
        recipe: object,
        *,
        run_id: str,
        observer: object,
        evidence: object,
        replay_selection: object,
    ) -> object:
        del self, recipe, observer, evidence
        assert replay_selection is None
        assert run_id == "run-1"
        assert current_correlation_context() == CorrelationContext(run_id="run-1")
        return SimpleNamespace(
            output=SimpleNamespace(total_episodes=3),
            execution=SimpleNamespace(failures=(), skipped=()),
            cleanup=None,
        )

    monkeypatch.setattr(Runtime, "_run_observed", fake_run)
    outer = CorrelationContext(run_id="outer")

    with bind_log_context(outer):
        result = runtime.run(govern_recipe, run_id="run-1")
        assert current_correlation_context() == outer

    assert result.output.total_episodes == 3
    assert observer.started is True
    assert observer.succeeded is True
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    records = [json.loads(line) for line in paths.driver_log_file.read_text().splitlines()]
    assert [(record["event"], record.get("operation")) for record in records] == [
        ("run.started", None),
        ("runtime.finalization_step.started", "observability_close"),
        ("runtime.finalization_step.completed", "observability_close"),
        ("runtime.finalization_step.started", "resource_reports"),
        ("runtime.finalization_step.completed", "resource_reports"),
        ("runtime.finalization_step.started", "evidence_finish"),
        ("runtime.finalization_step.completed", "evidence_finish"),
        ("runtime.finalization_step.started", "terminal_status"),
        ("runtime.finalization_step.completed", "terminal_status"),
        ("run.completed", None),
        ("run.input_data.total", None),
    ]
    assert records[0]["source_file"] == "recipe/govern/pipeline/runtime.py"
    manifest = json.loads(paths.log_manifest_file.read_text())
    assert manifest["sources"][0]["path_or_backend"] == "logs/driver.jsonl"


def test_runtime_restores_context_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, govern_recipe: GovernSpec
) -> None:
    observer = _Observer()
    runtime = Runtime(environment={"EC_RUN_DIR": str(tmp_path)})
    monkeypatch.setattr(Runtime, "_create_run_observer", lambda self, run_id: observer)

    def fail(
        self: Runtime,
        recipe: object,
        *,
        run_id: str,
        observer: object,
        evidence: object,
        replay_selection: object,
    ) -> object:
        del self, recipe, run_id, observer, evidence
        assert replay_selection is None
        assert current_correlation_context() == CorrelationContext(run_id="run-1")
        return Version("invalid")

    monkeypatch.setattr(Runtime, "_run_observed", fail)

    with pytest.raises(InvalidVersion) as failure:
        runtime.run(govern_recipe, run_id="run-1")

    assert observer.recorded_error is failure.value
    assert observer.succeeded is False
    assert current_correlation_context() is None
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    pointers = locate_diagnostic_slice(run_id="run-1", paths=paths).code_pointers
    project_roles = {
        pointer.role
        for pointer in pointers
        if pointer.source_file == "recipe/govern/pipeline/runtime.py" and pointer.project_code
    }
    assert {CodePointerRole.EVENT_OWNER, CodePointerRole.FIRST_PROJECT_FRAME} <= project_roles
    symptom = next(pointer for pointer in pointers if pointer.role is CodePointerRole.SYMPTOM_FRAME)
    assert symptom.project_code is False
    assert symptom.source_file == "version.py"


def test_runtime_manifest_indexes_local_ray_worker_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    govern_recipe: GovernSpec,
) -> None:
    observer = _Observer()
    runtime = Runtime(environment={"EC_RUN_DIR": str(tmp_path)})
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)
    monkeypatch.setattr(Runtime, "_create_run_observer", lambda self, run_id: observer)

    def fake_run(
        self: Runtime,
        recipe: object,
        *,
        run_id: str,
        observer: object,
        evidence: object,
        replay_selection: object,
    ) -> object:
        del recipe, run_id, observer, evidence, replay_selection
        assert self.cluster_client.ray_temp_dir is not None
        ray_temp_dir = Path(self.cluster_client.ray_temp_dir)
        assert ray_temp_dir.is_symlink()
        assert ray_temp_dir.resolve() == (paths.logs_directory / "ray").resolve()
        assert len(str(ray_temp_dir)) < 100
        ray_logs = ray_temp_dir / "session_test" / "logs"
        ray_logs.mkdir(parents=True)
        (ray_logs / "worker-abc-job-123.out").write_text("worker warning", encoding="utf-8")
        return SimpleNamespace(
            output=SimpleNamespace(total_episodes=3),
            execution=SimpleNamespace(failures=(), skipped=()),
            cleanup=None,
        )

    monkeypatch.setattr(Runtime, "_run_observed", fake_run)

    runtime.run(govern_recipe, run_id="run-1")

    manifest = json.loads(paths.log_manifest_file.read_text(encoding="utf-8"))
    assert runtime.cluster_client.ray_temp_dir is None
    worker = next(source for source in manifest["sources"] if source["source"] == "ray.worker")
    assert worker["path_or_backend"].endswith("worker-abc-job-123.out")
    assert worker["worker_id"] == "abc"
    assert worker["process_id"] == 123
