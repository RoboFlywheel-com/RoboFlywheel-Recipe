from __future__ import annotations

import json
import signal
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests.unit.common.observability.test_evidence_recorder import _manifest
from tests.unit.govern.observability.test_repro_drift import _replayable_manifest
from tests.unit.govern.observability.test_repro_models import _repro

import recipe.cli.repro as repro_cli
from recipe.common.core.errors import ConfigurationError
from recipe.executor.flow_control import (
    ActorPoolProfile,
    RayDataExecutionProfile,
    StageFlowOverride,
)
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.observability.evidence.runtime import runtime_deployment_profile
from recipe.govern.observability.reproduction.drift import compare_reproduction_environment
from recipe.govern.observability.reproduction.runtime import ReproductionSelectionError


def _write_manifest(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _report():  # type: ignore[no-untyped-def]
    manifest = _replayable_manifest()
    return compare_reproduction_environment(
        manifest=manifest,
        replay_run_id="replay-run",
        current=_manifest(),
        current_load=manifest.load,
        content_replay_ready=True,
    )


def _prepared():  # type: ignore[no-untyped-def]
    manifest = _replayable_manifest()
    return repro_cli.PreparedReproduction(
        manifest=manifest,
        recipe=cast(Any, object()),
        selection=cast(Any, object()),
        run_id="replay-run",
        governance_scratch_root=None,
        dependencies=repro_cli.ReproductionRuntimeDependencies(
            cluster_client=cast(Any, object()),
            executor=cast(Any, object()),
            stores=None,
        ),
        report=_report(),
    )


def test_prepare_rejects_non_replayable_manifest_before_building_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _write_manifest(tmp_path / "repro.json", _repro().to_dict())
    monkeypatch.setattr(
        repro_cli,
        "_build_runtime_dependencies",
        lambda **_kwargs: pytest.fail("runtime dependencies must not be built"),
    )

    with pytest.raises(ReproductionSelectionError, match="not replayable"):
        repro_cli.prepare_reproduction(
            manifest_path=path,
            run_id="replay-run",
            deployment_path=None,
            governance_scratch_root=None,
            credentials_path=None,
            environment={},
        )


def test_prepare_rejects_reusing_original_run_id_before_building_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _replayable_manifest()
    path = _write_manifest(tmp_path / "repro.json", manifest.to_dict())
    monkeypatch.setattr(
        repro_cli,
        "_build_runtime_dependencies",
        lambda **_kwargs: pytest.fail("runtime dependencies must not be built"),
    )

    with pytest.raises(ConfigurationError, match="requires a new run_id"):
        repro_cli.prepare_reproduction(
            manifest_path=path,
            run_id=manifest.original_run_id,
            deployment_path=None,
            governance_scratch_root=None,
            credentials_path=None,
            environment={},
        )


def test_main_rejects_corrupt_canonical_recipe_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _replayable_manifest().to_dict()
    raw["canonical_recipe"] = {"name": "broken"}
    path = _write_manifest(tmp_path / "repro.json", raw)
    monkeypatch.setattr(
        repro_cli,
        "execute_prepared_reproduction",
        lambda *_args, **_kwargs: pytest.fail("Runtime must not start"),
    )

    assert repro_cli.main(["--manifest", str(path), "--run-id", "replay-run"]) == 1
    assert "invalid evidence object" in capsys.readouterr().err


def test_compile_rejects_multi_pass_before_reader_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    components = SimpleNamespace(
        compile_stage_inventory=lambda **_kwargs: SimpleNamespace(stages=()),
        reader=object(),
    )
    recipe = SimpleNamespace(name="multi", bind=lambda _registry: components)
    monkeypatch.setattr(
        repro_cli,
        "compile_execution_plan",
        lambda **_kwargs: SimpleNamespace(is_multi_pass=True),
    )

    with pytest.raises(ConfigurationError, match="only single-pass"):
        repro_cli._compile_and_validate_replay(
            recipe=cast(Any, recipe),
            registry=cast(Any, object()),
            executor=RayDataExecutor(),
            selection=cast(Any, object()),
            allow_gpu=False,
            max_parallelism=1,
        )


def test_compile_rejects_gpu_plan_when_manifest_disallows_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = SimpleNamespace(stages=())
    components = SimpleNamespace(
        compile_stage_inventory=lambda **_kwargs: pipeline,
        reader=object(),
    )
    recipe = SimpleNamespace(name="gpu", bind=lambda _registry: components)
    stage = SimpleNamespace(gpus=1, gpu_memory_gb=None)
    monkeypatch.setattr(
        repro_cli,
        "compile_execution_plan",
        lambda **_kwargs: SimpleNamespace(is_multi_pass=False, stages=(stage,), pipeline=pipeline),
    )

    with pytest.raises(ConfigurationError, match="do not permit GPU"):
        repro_cli._compile_and_validate_replay(
            recipe=cast(Any, recipe),
            registry=cast(Any, object()),
            executor=RayDataExecutor(),
            selection=cast(Any, object()),
            allow_gpu=False,
            max_parallelism=1,
        )


def test_bounded_profile_caps_global_and_stage_task_and_actor_pools() -> None:
    profile = RayDataExecutionProfile(
        task_pool_max_workers=12,
        actor_pool=ActorPoolProfile(min_workers=2, initial_workers=8, max_workers=12),
        stage_overrides={
            "task": StageFlowOverride(task_pool_max_workers=9, task_max_calls=3, task_batch_size=4),
            "actor": StageFlowOverride(actor_pool=ActorPoolProfile.fixed(8)),
        },
    )

    bounded = repro_cli._bounded_replay_profile(profile, max_parallelism=3)

    assert bounded.task_pool_max_workers == 3
    assert bounded.actor_pool == ActorPoolProfile(min_workers=2, initial_workers=3, max_workers=3)
    assert bounded.stage_overrides["task"] == StageFlowOverride(
        task_pool_max_workers=3,
        task_max_calls=3,
        task_batch_size=4,
    )
    assert bounded.stage_overrides["actor"].actor_pool == ActorPoolProfile.fixed(3)
    repro_cli._validate_parallelism_bound(profile=bounded, maximum=3)


@pytest.mark.parametrize("task_batch_size", [None, 4])
def test_replay_load_and_deployment_evidence_report_opt_in_batch_size(
    task_batch_size: int | None,
) -> None:
    manifest = _replayable_manifest()
    name = manifest.failure_signature.stage_name
    address = f"govern.sample/{name}"
    profile = RayDataExecutionProfile(
        stage_address_bindings={name: address},
        stage_overrides={address: StageFlowOverride(task_batch_size=task_batch_size)},
    )
    plan = SimpleNamespace(
        stages=(SimpleNamespace(index=0, name=name, batch_size=1),),
        pipeline=SimpleNamespace(stages=(SimpleNamespace(name=name, worker_setup_signature=()),)),
    )

    load = repro_cli._current_load_evidence(
        manifest=manifest, plan=cast(Any, plan), profile=profile
    )
    assert load.batch_size == (task_batch_size or 1)
    deployment = runtime_deployment_profile(
        cluster_client=object(), executor=SimpleNamespace(ray_data_profile=profile)
    )
    evidence = cast(Any, deployment["executor"])["ray_data_profile"]["stage_overrides"][address]
    if task_batch_size is None:
        assert "task_batch_size" not in evidence
    else:
        assert evidence["task_batch_size"] == task_batch_size


def test_parallelism_validation_rejects_unbounded_profile_above_limit() -> None:
    profile = RayDataExecutionProfile(
        task_pool_max_workers=4,
        actor_pool=ActorPoolProfile.fixed(2),
    )

    with pytest.raises(ConfigurationError, match="exceeds safety limit 3"):
        repro_cli._validate_parallelism_bound(profile=profile, maximum=3)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="requires POSIX interval timers")
def test_wall_time_limit_interrupts_blocking_work() -> None:
    started = time.monotonic()

    with (
        pytest.raises(repro_cli.ReproductionTimeoutError, match="max_wall_time_seconds=0.01"),
        repro_cli._wall_time_limit(0.01),
    ):
        time.sleep(1)

    assert time.monotonic() - started < 0.5


def test_main_emits_preflight_before_starting_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _prepared()
    events: list[str] = []
    monkeypatch.setattr(repro_cli, "prepare_reproduction", lambda **_kwargs: prepared)
    monkeypatch.setattr(
        repro_cli,
        "_print_preflight",
        lambda *_args, **_kwargs: events.append("preflight"),
    )
    monkeypatch.setattr(
        repro_cli,
        "execute_prepared_reproduction",
        lambda *_args, **_kwargs: (
            events.append("runtime")
            or SimpleNamespace(
                run_id="replay-run",
                plan=SimpleNamespace(fingerprint="plan-1"),
                output=SimpleNamespace(total_episodes=1),
            )
        ),
    )

    assert repro_cli.main(["--manifest", "ignored", "--run-id", "replay-run"]) == 0
    assert events == ["preflight", "runtime"]


def test_json_preflight_contains_five_dimensions_and_equivalence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    repro_cli._print_preflight(_report(), as_json=True)

    payload = json.loads(capsys.readouterr().out)
    assert [item["name"] for item in payload["dimensions"]] == [
        "code",
        "plan",
        "datasets",
        "deployment",
        "load",
    ]
    assert payload["environment_equivalent"] is True
    assert payload["load_condition_reproduced"] is True


@pytest.mark.parametrize("ratio", [None, 0, 0.05])
def test_execute_passes_exact_recipe_run_id_and_selection_to_runtime(
    monkeypatch: pytest.MonkeyPatch,
    ratio: float | None,
) -> None:
    import recipe.govern.pipeline.runtime as runtime_module

    prepared = _prepared()
    if ratio is not None:
        from recipe.govern.runtime import compile_runtime_plan

        prepared = replace(
            prepared,
            dependencies=replace(
                prepared.dependencies,
                runtime_plan=replace(compile_runtime_plan({}), max_failed_episode_ratio=ratio),
            ),
        )
    observed: dict[str, object] = {}

    class FakeRuntimeResult:
        pass

    result = FakeRuntimeResult()

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            observed["init"] = kwargs

        def run(self, recipe: object, **kwargs: object) -> FakeRuntimeResult:
            observed["recipe"] = recipe
            observed["run"] = kwargs
            return result

    monkeypatch.setattr(runtime_module, "Runtime", FakeRuntime)
    monkeypatch.setattr(runtime_module, "RuntimeResult", FakeRuntimeResult)
    monkeypatch.setattr(repro_cli, "_wall_time_limit", lambda _seconds: _null_context())

    assert repro_cli.execute_prepared_reproduction(prepared, environment={"A": "B"}) is result
    assert observed["recipe"] is prepared.recipe
    assert observed["run"] == {
        "run_id": prepared.run_id,
        "replay_selection": prepared.selection,
    }
    init = cast(dict[str, object], observed["init"])
    if ratio is None:
        assert init["environment"] == {"A": "B"}
    else:
        assert "environment" not in init
        assert init["runtime_plan"] is prepared.dependencies.runtime_plan
        assert init["runtime_plan"].max_failed_episode_ratio == ratio
    assert init["cluster_client"] is prepared.dependencies.cluster_client
    assert init["executor"] is prepared.dependencies.executor


def _null_context():  # type: ignore[no-untyped-def]
    from contextlib import nullcontext

    return nullcontext()


def test_main_returns_124_and_no_success_output_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prepared = _prepared()
    monkeypatch.setattr(repro_cli, "prepare_reproduction", lambda **_kwargs: prepared)
    monkeypatch.setattr(
        repro_cli,
        "execute_prepared_reproduction",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            repro_cli.ReproductionTimeoutError("timed out")
        ),
    )

    assert repro_cli.main(["--manifest", "ignored", "--run-id", "replay-run"]) == 124
    captured = capsys.readouterr()
    assert "ERROR recipe-repro: timed out" in captured.err
    assert "plan_fingerprint=" not in captured.out
    assert "episodes=" not in captured.out


def test_main_prints_success_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prepared = _prepared()
    monkeypatch.setattr(repro_cli, "prepare_reproduction", lambda **_kwargs: prepared)
    monkeypatch.setattr(
        repro_cli,
        "execute_prepared_reproduction",
        lambda *_args, **_kwargs: SimpleNamespace(
            run_id="replay-run",
            plan=SimpleNamespace(fingerprint="plan-1"),
            output=SimpleNamespace(total_episodes=2),
        ),
    )

    assert repro_cli.main(["--manifest", "ignored", "--run-id", "replay-run"]) == 0
    output = capsys.readouterr().out
    assert "replay_run_id=replay-run" in output
    assert "plan_fingerprint=plan-1" in output
    assert "episodes=2" in output


@pytest.mark.parametrize("ratio", [None, 0, 0.05])
def test_replay_dependencies_preserve_deployment_budget_without_increasing_parallelism(
    tmp_path, monkeypatch, ratio
):
    import recipe.deployment
    from recipe.deployment import DeploymentProfile

    deployment = DeploymentProfile(max_failed_episode_ratio=ratio)
    monkeypatch.setattr(recipe.deployment, "load_deployment_profile", lambda _: deployment)
    dependencies = repro_cli._build_runtime_dependencies(
        run_id="replay-budget",
        deployment_path="deployment.yaml",
        credentials_path=None,
        max_parallelism=1,
        environment={"EC_RUN_DIR": str(tmp_path)},
    )
    assert dependencies.runtime_plan.max_failed_episode_ratio == ratio
    assert dependencies.executor.ray_data_profile.task_pool_max_workers == 1


@pytest.mark.parametrize("ratio", [None, 0, 0.05])
def test_replay_preflight_compiles_the_same_effective_budget_as_execution(
    tmp_path, monkeypatch, ratio
):
    from recipe.govern.runtime import compile_runtime_plan

    path = _write_manifest(tmp_path / "repro.json", _replayable_manifest().to_dict())
    dependencies = replace(
        _prepared().dependencies,
        runtime_plan=replace(compile_runtime_plan({}), max_failed_episode_ratio=ratio),
    )
    monkeypatch.setattr(repro_cli, "_build_runtime_dependencies", lambda **_: dependencies)
    captured = {}

    def compile_and_stop(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("captured compile")

    monkeypatch.setattr(repro_cli, "_compile_and_validate_replay", compile_and_stop)
    with pytest.raises(RuntimeError, match="captured compile"):
        repro_cli.prepare_reproduction(
            manifest_path=path,
            run_id="replay-run",
            deployment_path="deployment.yaml",
            governance_scratch_root=None,
            credentials_path=None,
            environment={},
        )
    assert captured["max_failed_episode_ratio"] == ratio
