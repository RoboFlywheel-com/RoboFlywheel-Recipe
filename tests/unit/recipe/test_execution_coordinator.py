from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability.status.input_data import InputDataSummary, InputRootDataSummary
from recipe.common.observability.status.models import (
    RunPhaseTiming,
    RunStageTiming,
    RunTimingSnapshot,
    RunTimingState,
)
from recipe.execution_coordinator import ModuleExecutionResult, RecipeExecutionCoordinator
from recipe.govern.governance.schema import GovernanceCounts
from recipe.govern.spec import GovernSpec
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


@pytest.mark.parametrize(
    "seconds",
    [10**400, float("inf"), float("nan"), -1, True],
    ids=["overflow", "infinity", "nan", "negative", "boolean"],
)
def test_module_result_rejects_invalid_persisted_durations(seconds: object) -> None:
    with pytest.raises(ConfigurationError, match="preparation duration"):
        ModuleExecutionResult.from_dict(
            {"receipt_digest": "receipt", "reused": False, "preparation_seconds": seconds}
        )


def _recipe() -> Recipe:
    return Recipe.from_dict(
        {
            "recipe": {"name": "demo", "schema_version": "1.0"},
            "govern": {
                name: {
                    "reader": {"type": "lerobot", "paths": [f"file:///data/{name}"]},
                    "pipeline": [],
                    "writer": {"type": "governance_sidecar"},
                }
                for name in ("a", "b")
            },
        }
    )


def _mix_recipe() -> Recipe:
    document = _recipe().to_dict()
    document["mixes"] = {
        "base": {
            "sources": [
                {"use": "a", "weight": 0.7},
                {"use": "b", "weight": 0.3},
            ]
        }
    }
    return Recipe.from_dict(document)


class FakeDriver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail_a = False

    def execute(
        self, module_address: str, recipe: GovernSpec, run_id: str
    ) -> ModuleExecutionResult:
        self.calls.append((module_address, run_id))
        if module_address == "govern.a" and self.fail_a:
            raise RuntimeError("injected failure")
        counts = (
            GovernanceCounts(active=2, filtered=1, failed=1)
            if module_address == "govern.a"
            else GovernanceCounts(active=3, filtered=0, failed=2)
        )
        return ModuleExecutionResult(f"receipt-{module_address}", counts=counts)

    def verify(self, result: ModuleExecutionResult, module_address: str) -> ModuleExecutionResult:
        if not result.receipt_digest.startswith("receipt-"):
            raise ConfigurationError("bad receipt")
        if result.receipt_digest != f"receipt-{module_address}":
            raise ConfigurationError("Govern Receipt module differs")
        return result


def test_input_data_summaries_remain_per_govern_and_survive_execution_reuse(
    tmp_path: Path,
) -> None:
    class MetadataDriver(FakeDriver):
        def execute(
            self, module_address: str, recipe: GovernSpec, run_id: str
        ) -> ModuleExecutionResult:
            seconds = 12.5 if module_address == "govern.a" else 30.0
            summary = InputDataSummary(
                (InputRootDataSummary(recipe.reader_paths[0], 1, 4, seconds),)
            )
            return replace(
                super().execute(module_address, recipe, run_id), input_data_summary=summary
            )

    driver = MetadataDriver()
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    first = coordinator.run(execution_id="metadata")
    second = coordinator.run(execution_id="metadata")

    assert len(driver.calls) == 2
    assert first.summary == second.summary
    assert second.summary["govern"]["govern.a"]["input_data"]["total"]["duration_seconds"] == 12.5
    assert second.summary["govern"]["govern.b"]["input_data"]["total"]["duration_seconds"] == 30.0


def test_interrupt_persists_failed_execution_and_allows_resume(tmp_path: Path) -> None:
    class InterruptingDriver(FakeDriver):
        def execute(
            self, module_address: str, recipe: GovernSpec, run_id: str
        ) -> ModuleExecutionResult:
            if module_address == "govern.a":
                raise KeyboardInterrupt
            return super().execute(module_address, recipe, run_id)

    root = tmp_path / "executions/interrupted"
    with pytest.raises(KeyboardInterrupt):
        RecipeExecutionCoordinator(
            recipe=_recipe(),
            deployment=deployment_document(tmp_path),
            run_root=tmp_path,
            driver=InterruptingDriver(),
        ).run(execution_id="interrupted")

    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "failed"
    assert status["modules"] == {"govern.a": "failed", "govern.b": "planned"}
    assert json.loads((root / "errors.jsonl").read_text().splitlines()[0]) == {
        "error_type": "KeyboardInterrupt",
        "message": "",
        "module": "govern.a",
    }

    resumed = RecipeExecutionCoordinator(
        recipe=_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=FakeDriver(),
    ).run(execution_id="interrupted")
    assert resumed.status == "executed"


class FakeMix:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def execute(
        self, address: str, spec: object, receipt_digests: dict[str, str]
    ) -> ModuleExecutionResult:
        self.calls.append(dict(receipt_digests))
        return ModuleExecutionResult("mix-receipt", False, {"uri": "manifest"}, "mix-digest")

    def verify(self, result: ModuleExecutionResult) -> None:
        assert result.artifact_ref == {"uri": "manifest"}


def test_explicit_governs_and_mix_group_execute_together(tmp_path: Path) -> None:
    mix = FakeMix()
    coordinator = RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=FakeDriver(),
        mix_driver=mix,
    )
    result = coordinator.run(execution_id="selected", modules=["govern.a", "govern.b", "mix"])
    assert result.modules == {
        "govern.a": "executed",
        "govern.b": "executed",
        "mix.base": "executed",
    }
    assert mix.calls == [{"govern.a": "receipt-govern.a", "govern.b": "receipt-govern.b"}]


def test_interrupt_in_mix_persists_failure_without_reexecuting_governs(tmp_path: Path) -> None:
    class InterruptingMix(FakeMix):
        def execute(
            self, address: str, spec: object, receipt_digests: dict[str, str]
        ) -> ModuleExecutionResult:
            raise KeyboardInterrupt

    driver = FakeDriver()
    root = tmp_path / "executions/mix-interrupted"
    with pytest.raises(KeyboardInterrupt):
        RecipeExecutionCoordinator(
            recipe=_mix_recipe(),
            deployment=deployment_document(tmp_path),
            run_root=tmp_path,
            driver=driver,
            mix_driver=InterruptingMix(),
        ).run(execution_id="mix-interrupted")

    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "failed"
    assert status["modules"] == {
        "govern.a": "executed",
        "govern.b": "executed",
        "mix.base": "failed",
    }
    assert len(driver.calls) == 2

    resumed = RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=driver,
        mix_driver=FakeMix(),
    ).run(execution_id="mix-interrupted")
    assert resumed.status == "executed"
    assert len(driver.calls) == 2


def test_failed_govern_is_isolated_and_retried_without_rerunning_success(
    tmp_path: Path,
) -> None:
    driver = FakeDriver()
    driver.fail_a = True
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    first = coordinator.run(execution_id="ex")
    assert first.status == "failed"
    assert first.modules == {"govern.a": "failed", "govern.b": "executed"}
    assert first.summary is not None
    assert first.summary["episodes"] == {
        "total": 5,
        "succeeded": 3,
        "active": 3,
        "filtered": 0,
        "failed": 2,
    }
    assert first.summary["counts_complete"] is False
    assert driver.calls == [("govern.a", "ex.a"), ("govern.b", "ex.b")]

    driver.fail_a = False
    second = coordinator.run(execution_id="ex")
    assert second.status == "executed"
    assert driver.calls[-1] == ("govern.a", "ex.a")
    assert len(driver.calls) == 3
    assert second.summary is not None
    assert second.summary["episodes"] == {
        "total": 9,
        "succeeded": 6,
        "active": 5,
        "filtered": 1,
        "failed": 3,
    }
    assert second.summary["counts_complete"] is True
    root = tmp_path / "executions/ex"
    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "executed"
    assert status["summary"]["episodes"] == second.summary["episodes"]
    assert set(status["module_elapsed_seconds"]) == {"govern.a", "govern.b"}
    assert (root / "modules/govern/b/result.json").is_file()
    assert len((root / "errors.jsonl").read_text().splitlines()) == 1


def test_changed_cache_policy_resumes_only_unfinished_govern(tmp_path: Path) -> None:
    driver = FakeDriver()
    driver.fail_a = True
    original = deployment_document(tmp_path)
    first = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=original, run_root=tmp_path, driver=driver
    ).run(execution_id="resume")
    assert first.modules == {"govern.a": "failed", "govern.b": "executed"}

    driver.fail_a = False
    changed = deployment_document(tmp_path)
    changed["storage"]["cache"]["mode"] = "run_scoped"
    second = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=changed, run_root=tmp_path, driver=driver
    ).run(execution_id="resume")

    assert second.status == "executed"
    assert driver.calls == [
        ("govern.a", "resume.a"),
        ("govern.b", "resume.b"),
        ("govern.a", "resume.a"),
    ]
    root = tmp_path / "executions/resume"
    assert yaml.safe_load((root / "deployment.yaml").read_text()) == original
    assert yaml.safe_load((root / "deployment-current.yaml").read_text()) == changed


def test_govern_stage_timings_are_persisted_and_reused(tmp_path: Path) -> None:
    started = "2026-09-29T00:00:00Z"
    finished = "2026-09-29T00:00:03Z"
    phase = RunPhaseTiming(RunTimingState.COMPLETE, started, finished, 1.0)
    timing = RunTimingSnapshot(
        attempt_id="attempt-1",
        complete=True,
        started_at=started,
        finished_at=finished,
        total_elapsed_seconds=3.0,
        startup=phase,
        pipeline=phase,
        finalization=phase,
        stages=(
            RunStageTiming(
                name="example_tag",
                physical_groups=(),
                active_started_at=started,
                active_finished_at=finished,
                active_wall_seconds=1.0,
                attempt_service_seconds=1.0,
                batch_elapsed_seconds=1.0,
                retry_backoff_seconds=0.0,
                attempt_count=1,
                batch_count=1,
                retry_count=0,
                complete=True,
            ),
        ),
    )

    class TimedDriver(FakeDriver):
        def execute(
            self, module_address: str, recipe: GovernSpec, run_id: str
        ) -> ModuleExecutionResult:
            return replace(super().execute(module_address, recipe, run_id), timing=timing)

    driver = TimedDriver()
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    first = coordinator.run(execution_id="timed")
    second = coordinator.run(execution_id="timed")

    assert len(driver.calls) == 2
    assert first.summary == second.summary
    assert second.summary is not None
    assert second.summary["timed_governs"] == 2
    assert second.summary["timing_complete"] is True
    assert second.summary["phase_elapsed_seconds"] == {
        "startup": 2.0,
        "pipeline": 2.0,
        "finalization": 2.0,
    }
    assert second.summary["govern"]["govern.a"]["timing"]["stages"][0]["name"] == ("example_tag")


def test_resume_rejects_result_with_missing_timing_field_as_configuration_error(
    tmp_path: Path,
) -> None:
    driver = FakeDriver()
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    coordinator.run(execution_id="corrupt")
    result_path = tmp_path / "executions/corrupt/modules/govern/a/result.json"
    result = json.loads(result_path.read_text())
    result["timing"] = {
        "schema_version": "run-timing/v1",
        "scope": "driver_attempt",
        "phases": {},
        "stages": [],
    }
    result_path.write_text(json.dumps(result))

    with pytest.raises(ConfigurationError, match="Execution Govern metrics are invalid") as error:
        coordinator.run(execution_id="corrupt")

    assert isinstance(error.value.__cause__, KeyError)
    assert error.value.__cause__.args == ("attempt_id",)
    assert len(driver.calls) == 2


def test_selector_keeps_other_modules_planned_and_snapshots_are_immutable(
    tmp_path: Path,
) -> None:
    driver = FakeDriver()
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    result = coordinator.run(execution_id="ex", modules=["govern.b"])
    assert result.status == "executed"
    assert result.modules == {"govern.a": "planned", "govern.b": "executed"}
    with pytest.raises(ConfigurationError, match="old frozen"):
        RecipeExecutionCoordinator(
            recipe=_recipe(),
            deployment={"schema_version": "different"},
            run_root=tmp_path,
            driver=driver,
        ).run(execution_id="ex")
    assert driver.calls == [("govern.b", "ex.b")]


def test_coordinator_generates_reversible_private_run_ids(tmp_path: Path) -> None:
    driver = FakeDriver()
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    result = coordinator.run(modules=["govern.a"])
    assert len(result.execution_id) == 32
    assert driver.calls == [("govern.a", f"{result.execution_id}.a")]


def test_explicit_mix_uses_committed_receipts_without_running_govern(tmp_path: Path) -> None:
    driver = FakeDriver()
    mix = FakeMix()
    coordinator = RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    )
    result = coordinator.run(execution_id="mix-only", modules=["mix.base"])
    assert result.status == "failed"
    assert driver.calls == []
    assert mix.calls == []
    assert result.modules["mix.base"] == "failed"


def test_explicit_mix_missing_receipt_fails_without_running_govern(tmp_path: Path) -> None:
    driver = FakeDriver()
    mix = FakeMix()
    result = RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="missing", modules=["mix.base"])
    assert result.status == "failed"
    assert driver.calls == []
    assert mix.calls == []
    assert result.modules["mix.base"] == "failed"


def test_mix_only_uses_govern_results_from_same_execution(tmp_path: Path) -> None:
    driver = FakeDriver()
    mix = FakeMix()
    coordinator = RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    )
    govern = coordinator.run(execution_id="shared", modules=["govern"])
    assert govern.status == "executed"
    result = coordinator.run(execution_id="shared", modules=["mix.base"])
    assert result.status == "executed"
    assert result.modules["mix.base"] == "executed"
    assert result.summary is not None
    assert result.summary["episodes"]["total"] == 9
    assert result.summary["counts_complete"] is True
    assert mix.calls == [{"govern.a": "receipt-govern.a", "govern.b": "receipt-govern.b"}]


def _append_recipe(tmp_path: Path, document: dict) -> Recipe:
    from recipe.execution_context import load_execution_context

    return Recipe.from_dict(
        {"recipe": {"name": "demo", "schema_version": "1.0"}, **document},
        context=load_execution_context(tmp_path / "executions/shared"),
    )


def test_append_small_mix_preserves_govern_and_historical_snapshots(tmp_path: Path) -> None:
    driver, mix = FakeDriver(), FakeMix()
    deployment = deployment_document(tmp_path)
    original = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment, run_root=tmp_path, driver=driver
    ).run(execution_id="shared")
    root = tmp_path / "executions/shared"
    paths = [
        root / "recipe.yaml",
        root / "modules/govern/a/result.json",
        root / "modules/govern/b/result.json",
    ]
    frozen = {path: path.read_bytes() for path in paths}
    for name, weights in (("first", (0.7, 0.3)), ("second", (0.2, 0.8))):
        recipe = _append_recipe(
            tmp_path,
            {
                "mixes": {
                    name: {
                        "sources": [
                            {"use": "a", "weight": weights[0]},
                            {"use": "b", "weight": weights[1]},
                        ]
                    }
                }
            },
        )
        assert recipe.select(None) == ()
        assert [n for n, _ in recipe.select_mixes(None)] == [name]
        result = RecipeExecutionCoordinator(
            recipe=recipe, deployment=deployment, run_root=tmp_path, driver=driver, mix_driver=mix
        ).run(execution_id="shared")
        assert result.status == "executed"
        assert result.modules["govern.a"] == original.modules["govern.a"]
    assert len(driver.calls) == 2
    assert len(mix.calls) == 2
    assert all(path.read_bytes() == value for path, value in frozen.items())
    assert set(result.modules) == {"govern.a", "govern.b", "mix.first", "mix.second"}
    assert json.loads((root / "modules/mix/second/bindings.json").read_text()) == {
        "govern.a": "receipt-govern.a",
        "govern.b": "receipt-govern.b",
    }


def test_unchanged_names_with_multiple_yaml_changes_report_all_conflicts(tmp_path: Path) -> None:
    driver, mix = FakeDriver(), FakeMix()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="shared")
    root = tmp_path / "executions/shared"
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    changed = _mix_recipe().to_dict()
    changed["govern"]["a"]["pipeline"] = [{"example_tag": {"tag": "changed"}}]
    changed["mixes"]["base"]["sources"][0]["weight"] = 0.4
    with pytest.raises(ConfigurationError) as error:
        RecipeExecutionCoordinator(
            recipe=Recipe.from_dict(changed),
            deployment=deployment,
            run_root=tmp_path,
            driver=driver,
            mix_driver=mix,
        ).run(execution_id="shared", modules=["mix.base"])
    message = str(error.value)
    assert "govern.a configuration changed at pipeline[0]" in message
    assert "new execution_id" in message
    assert "mix.base configuration changed at sources[0].weight" in message
    assert "rename mixes.base" in message and "new names too" in message
    assert all(path.read_bytes() == value for path, value in before.items())
    assert len(driver.calls) == 2 and len(mix.calls) == 1


def test_append_registration_crash_is_recoverable_without_losing_old_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.execution_context as context

    driver, mix = FakeDriver(), FakeMix()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment, run_root=tmp_path, driver=driver
    ).run(execution_id="shared")
    recipe = _append_recipe(tmp_path, {"mixes": {"new": {"sources": [{"use": "a"}]}}})
    write = context.write_json

    def interrupt_after_registration(path, value):
        write(path, value)
        if path.name == "execution-plan.json":
            raise KeyboardInterrupt("after registration commit")

    with monkeypatch.context() as injected:
        injected.setattr(context, "write_json", interrupt_after_registration)
        with pytest.raises(KeyboardInterrupt):
            RecipeExecutionCoordinator(
                recipe=recipe,
                deployment=deployment,
                run_root=tmp_path,
                driver=driver,
                mix_driver=mix,
            ).run(execution_id="shared")
    resumed = RecipeExecutionCoordinator(
        recipe=recipe, deployment=deployment, run_root=tmp_path, driver=driver, mix_driver=mix
    ).run(execution_id="shared")
    assert resumed.status == "executed"
    assert resumed.modules == {
        "govern.a": "executed",
        "govern.b": "executed",
        "mix.new": "executed",
    }
    assert len(driver.calls) == 2 and len(mix.calls) == 1


def test_exact_upstream_binding_drift_rejected_before_mix_reuse(tmp_path: Path) -> None:
    class PermissiveDriver(FakeDriver):
        def verify(self, result, module_address):
            return result

    driver, mix = PermissiveDriver(), FakeMix()
    coordinator = RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment_document(tmp_path),
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    )
    coordinator.run(execution_id="shared")
    root = tmp_path / "executions/shared"
    old = (root / "modules/mix/base/result.json").read_bytes()
    path = root / "modules/govern/a/result.json"
    value = json.loads(path.read_text())
    value["receipt_digest"] = "different-committed-receipt"
    path.write_text(json.dumps(value))
    with pytest.raises(ConfigurationError, match=r"mix.base upstream binding.*rename mixes.base"):
        coordinator.run(execution_id="shared", modules=["mix.base"])
    assert len(mix.calls) == 1
    assert (root / "modules/mix/base/result.json").read_bytes() == old


def test_committed_govern_result_survives_interruption_before_status_update(tmp_path: Path) -> None:
    driver = FakeDriver()
    coordinator = RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment_document(tmp_path), run_root=tmp_path, driver=driver
    )
    coordinator.run(execution_id="shared")
    path = tmp_path / "executions/shared/status.json"
    value = json.loads(path.read_text())
    value["modules"]["govern.a"] = "running"
    path.write_text(json.dumps(value))
    result = coordinator.run(execution_id="shared")
    assert result.status == "executed"
    assert result.modules["govern.a"] == "executed"
    assert len(driver.calls) == 2


def test_existing_execution_appends_independent_govern_without_rerunning_old(
    tmp_path: Path,
) -> None:
    driver = FakeDriver()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment, run_root=tmp_path, driver=driver
    ).run(execution_id="shared")
    document = _recipe().to_dict()
    document["govern"]["c"] = document["govern"]["a"]
    result = RecipeExecutionCoordinator(
        recipe=Recipe.from_dict(document),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
    ).run(execution_id="shared")
    assert result.status == "executed"
    assert len(driver.calls) == 3
    assert driver.calls[-1] == ("govern.c", "shared.c")


def test_frozen_input_change_is_reported_before_store_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.execution import run_recipe

    driver = FakeDriver()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment, run_root=tmp_path, driver=driver
    ).run(execution_id="shared")
    changed = _recipe().to_dict()
    changed["govern"]["a"]["reader"]["paths"] = ["/not/a/configured/source"]
    path, profile = tmp_path / "changed.yaml", tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(changed))
    profile.write_text(yaml.safe_dump(deployment))

    def forbidden_bootstrap(*args, **kwargs):
        pytest.fail("frozen conflict must be diagnosed before Store construction")

    monkeypatch.setattr(
        "recipe.execution_bootstrap.compile_execution_bootstrap", forbidden_bootstrap
    )
    with pytest.raises(ConfigurationError, match=r"reader.paths\[0\].*new execution_id"):
        run_recipe(path, profile, execution_id="shared")


def test_old_current_plan_can_append_and_corrupt_plan_is_rejected(tmp_path: Path) -> None:
    from recipe.execution_context import load_execution_context

    driver, mix = FakeDriver(), FakeMix()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_recipe(), deployment=deployment, run_root=tmp_path, driver=driver
    ).run(execution_id="shared")
    path = tmp_path / "executions/shared/execution-plan.json"
    plan = json.loads(path.read_text())
    plan.pop("module_configs")
    path.write_text(json.dumps(plan))
    recipe = _append_recipe(tmp_path, {"mixes": {"new": {"sources": [{"use": "a"}]}}})
    result = RecipeExecutionCoordinator(
        recipe=recipe, deployment=deployment, run_root=tmp_path, driver=driver, mix_driver=mix
    ).run(execution_id="shared")
    assert result.status == "executed"
    plan = json.loads(path.read_text())
    plan["modules"] = [None, {}]
    path.write_text(json.dumps(plan))
    with pytest.raises(ConfigurationError, match="inconsistent module definitions"):
        load_execution_context(path.parent)


class IdentifiedMix(FakeMix):
    def execute(self, address, spec, receipt_digests):
        result = super().execute(address, spec, receipt_digests)
        return replace(result, mix_digest=spec.compute_identity(address, receipt_digests))


class FakeTraining:
    def target_identity(self):
        return {"provider": "test", "root_uri": "test://training", "nas_mount": None}

    def __init__(self):
        self.calls = []
        self.interrupt = False

    def execute(self, address, spec, mix, *, verification=None):
        self.calls.append(address)
        if self.interrupt:
            raise KeyboardInterrupt("after Library commit")
        return ModuleExecutionResult(
            "training-receipt", artifact_ref={"uri": "delivery"}, training_sample_digest="samples"
        )

    def verify(self, result, *, verification=None):
        assert result.artifact_ref == {"uri": "delivery"}


def _training_document(name="image", size=16):
    return {
        "training": {
            name: {
                "use": "base",
                "format": "evo1_pickle_v1",
                "image_size": size,
                "action_horizon": 3,
                "jpeg_quality": 90,
                "bindings": {
                    source: {"state": "observation.state", "action": "action", "views": ["image"]}
                    for source in ("a", "b")
                },
            }
        }
    }


def test_training_only_validates_upstream_without_executing_it_and_preserves_result(
    tmp_path: Path, caplog
) -> None:
    driver, mix, training = FakeDriver(), IdentifiedMix(), FakeTraining()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="shared")
    recipe = _append_recipe(tmp_path, _training_document())
    coordinator = RecipeExecutionCoordinator(
        recipe=recipe,
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
        sample_driver=training,
    )
    first = coordinator.run(execution_id="shared")
    assert first.status == "executed"
    assert recipe.select(None) == recipe.select_mixes(None) == ()
    path = tmp_path / "executions/shared/modules/training/image/result.json"
    frozen = path.read_bytes()
    assert coordinator.run(execution_id="shared").status == "executed"
    assert path.read_bytes() == frozen
    assert len(driver.calls) == 2 and len(mix.calls) == 1 and len(training.calls) == 2
    changed = _append_recipe(tmp_path, _training_document(size=24))
    with pytest.raises(
        ConfigurationError, match="training.image configuration.*image_size.*rename"
    ):
        RecipeExecutionCoordinator(
            recipe=changed,
            deployment=deployment,
            run_root=tmp_path,
            driver=driver,
            mix_driver=mix,
            sample_driver=training,
        ).run(execution_id="shared")
    # A validly shaped pointer to a different Mix must fail even for a new Training name.
    mix_path = tmp_path / "executions/shared/modules/mix/base/result.json"
    value = json.loads(mix_path.read_text())
    value["mix_digest"] = "0" * 64
    mix_path.write_text(json.dumps(value))
    new = _append_recipe(tmp_path, _training_document(name="new_image"))
    failed = RecipeExecutionCoordinator(
        recipe=new,
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
        sample_driver=training,
    ).run(execution_id="shared")
    assert failed.status == "failed"
    assert "mix.base upstream binding changed" in caplog.text
    assert len(training.calls) == 2 and len(mix.calls) == 1 and len(driver.calls) == 2
    assert path.read_bytes() == frozen


def test_training_keyboard_interrupt_preserves_binding_and_resumes_without_upstream(tmp_path: Path):
    driver, mix, training = FakeDriver(), IdentifiedMix(), FakeTraining()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="shared")
    coordinator = RecipeExecutionCoordinator(
        recipe=_append_recipe(tmp_path, _training_document()),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
        sample_driver=training,
    )
    training.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        coordinator.run(execution_id="shared")
    root = tmp_path / "executions/shared"
    assert json.loads((root / "status.json").read_text())["modules"]["training.image"] == "failed"
    assert (root / "modules/training/image/bindings.json").is_file()
    training.interrupt = False
    result = coordinator.run(execution_id="shared")
    assert result.status == "executed"
    assert len(driver.calls) == 2 and len(mix.calls) == 1 and len(training.calls) == 2


@pytest.mark.parametrize("field", ["artifact_ref", "training_sample_digest", "both", "missing"])
def test_training_replay_rejects_corrupt_saved_result_before_execution(
    tmp_path: Path, field: str
) -> None:
    class StrictTraining(FakeTraining):
        def verify(self, result, *, verification=None):
            if (
                result.artifact_ref != {"uri": "delivery"}
                or result.training_sample_digest != "samples"
            ):
                raise ConfigurationError("Training result reference or content identity is invalid")

    driver, mix, training = FakeDriver(), IdentifiedMix(), StrictTraining()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="shared")
    coordinator = RecipeExecutionCoordinator(
        recipe=_append_recipe(tmp_path, _training_document()),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
        sample_driver=training,
    )
    assert coordinator.run(execution_id="shared").status == "executed"
    path = tmp_path / "executions/shared/modules/training/image/result.json"
    correct = path.read_bytes()
    record = json.loads(correct)
    if field in {"artifact_ref", "both"}:
        record["artifact_ref"] = {"uri": "does-not-exist"}
    if field in {"training_sample_digest", "both"}:
        record["training_sample_digest"] = "0" * 64
    if field == "missing":
        path.unlink()
        corrupt = None
    else:
        path.write_text(json.dumps(record))
        corrupt = path.read_bytes()
    replay = coordinator.run(execution_id="shared")
    assert replay.status == "failed"
    assert replay.modules["training.image"] == "failed"
    assert "training.image" not in replay.receipts
    assert len(training.calls) == 1 and len(mix.calls) == 1 and len(driver.calls) == 2
    if corrupt is None:
        assert not path.exists()
    else:
        assert path.read_bytes() == corrupt
    path.write_bytes(correct)
    assert coordinator.run(execution_id="shared").status == "executed"
    assert path.read_bytes() == correct


def test_training_replay_rejects_different_verified_artifact_identity(tmp_path: Path) -> None:
    class AliasVerifyingTraining(FakeTraining):
        def verify(self, result, *, verification=None):
            assert result.artifact_ref in ({"uri": "delivery"}, {"uri": "valid-alias"})
            assert result.training_sample_digest == "samples"

    driver, mix, training = FakeDriver(), IdentifiedMix(), AliasVerifyingTraining()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="shared")
    coordinator = RecipeExecutionCoordinator(
        recipe=_append_recipe(tmp_path, _training_document()),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
        sample_driver=training,
    )
    assert coordinator.run(execution_id="shared").status == "executed"
    path = tmp_path / "executions/shared/modules/training/image/result.json"
    record = json.loads(path.read_text())
    record["artifact_ref"] = {"uri": "valid-alias"}
    path.write_text(json.dumps(record))
    changed = path.read_bytes()
    replay = coordinator.run(execution_id="shared")
    assert replay.status == "failed"
    assert path.read_bytes() == changed
    assert "result receipt/content identity" in (path.parents[3] / "errors.jsonl").read_text()


def test_failed_training_cannot_resume_on_another_target(tmp_path: Path, caplog):
    class RoutedTraining(FakeTraining):
        root = "file:///first-target"

        def target_identity(self):
            return {"provider": "posix", "root_uri": self.root, "nas_mount": None}

    driver, mix, training = FakeDriver(), IdentifiedMix(), RoutedTraining()
    deployment = deployment_document(tmp_path)
    RecipeExecutionCoordinator(
        recipe=_mix_recipe(),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
    ).run(execution_id="shared")
    coordinator = RecipeExecutionCoordinator(
        recipe=_append_recipe(tmp_path, _training_document()),
        deployment=deployment,
        run_root=tmp_path,
        driver=driver,
        mix_driver=mix,
        sample_driver=training,
    )
    training.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        coordinator.run(execution_id="shared")
    training.interrupt = False
    training.root = "file:///second-target"
    result = coordinator.run(execution_id="shared")
    assert result.status == "failed"
    assert "upstream binding changed" in caplog.text
    assert len(training.calls) == 1
