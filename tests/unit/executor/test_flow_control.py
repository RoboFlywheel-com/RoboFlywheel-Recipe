from __future__ import annotations

from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.executor.flow_control import (
    ActorPoolMode,
    ActorPoolProfile,
    RayDataExecutionProfile,
    StageFlowOverride,
    load_ray_data_execution_profile,
    resolve_effective_stage_flow,
)
from recipe.govern.stages import Stage, StageResources, StageRole


class _ProbeStage(Stage[object, object]):
    def __init__(
        self,
        name: str = "probe",
        *,
        batch_size: int = 8,
        resources: StageResources | None = None,
        stateful: bool = False,
    ) -> None:
        super().__init__(
            name=name,
            role=StageRole.PROCESSOR,
            batch_size=batch_size,
            resources=resources,
        )
        self._stateful = stateful

    @property
    def worker_setup_signature(self) -> tuple[bool, bool]:
        return (self._stateful, False)

    def process(self, task: object) -> object:
        return task


def _resolve(
    stage: _ProbeStage,
    *,
    profile: RayDataExecutionProfile | None = None,
    actor_stage: bool = False,
    generation: int = 0,
    parallelism: int | None = None,
    batch_size: int | None = None,
    recovering: bool = False,
):
    return resolve_effective_stage_flow(
        stage,
        profile=profile or RayDataExecutionProfile(),
        actor_stage=actor_stage,
        cluster_resources={"CPU": 16.0, "GPU": 2.0},
        resource_requests={"num_cpus": 2.0},
        flow_generation=generation,
        flow_parallelism_cap=parallelism,
        flow_batch_size=batch_size,
        recovering=recovering,
        ray_version="2.58.0",
        op_resource_reservation_ratio=0.5,
        downstream_capacity_backpressure_ratio=2.0,
        object_store_budget_gate=True,
        object_store_capacity_bytes=1024,
        spill_directory="/tmp/ray-spill",
    )


def test_loads_deployment_ray_data_defaults_and_overrides(tmp_path: Path) -> None:
    path = tmp_path / "deployment.yaml"
    from tests.deployment_fixtures import deployment_document

    document = deployment_document(tmp_path)
    document["execution"] = {
        "stage_overrides": {
            "decode": {
                "task_pool_max_workers": 3,
                "task_max_calls": 20,
                "actor_pool_max_workers": 6,
            }
        }
    }
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    profile = load_ray_data_execution_profile(path)
    assert not hasattr(profile, "max_active_datasets")
    assert not hasattr(profile, "max_inflight_tasks")
    assert profile.task_pool_max_workers is None
    assert RayDataExecutionProfile.from_dict(profile.to_dict()) == profile
    assert profile.stage_overrides["decode"].actor_pool.max_workers == 6
    assert profile.stage_overrides["decode"].task_pool_max_workers == 3


@pytest.mark.parametrize("value", (0, -1, True, "64"))
def test_deployment_rejects_invalid_max_inflight_tasks(value: object) -> None:
    with pytest.raises((ConfigurationError, ValueError)):
        RayDataExecutionProfile.from_dict({"dataset_window": {"max_inflight_tasks": value}})


@pytest.mark.parametrize("value", (0, -1, True, "64"))
def test_deployment_rejects_invalid_max_inflight_task_bytes(value: object) -> None:
    with pytest.raises((ConfigurationError, ValueError)):
        RayDataExecutionProfile.from_dict({"dataset_window": {"max_inflight_task_bytes": value}})


def test_inflight_task_byte_limit_requires_explicit_deployment_value() -> None:
    assert not hasattr(RayDataExecutionProfile(), "max_inflight_task_bytes")
    with pytest.raises(ConfigurationError, match="unknown"):
        RayDataExecutionProfile.from_dict({"dataset_window": {"max_inflight_task_bytes": 64}})


def test_task_auto_resolves_to_finite_resource_cap() -> None:
    flow = _resolve(_ProbeStage())

    assert flow.resource_cap == 8
    assert flow.baseline_parallelism_cap == 8
    assert flow.parallelism_cap == 8
    assert not flow.actor_stage


def test_task_override_caps_workers_and_sets_max_calls() -> None:
    profile = RayDataExecutionProfile(
        stage_overrides={"probe": StageFlowOverride(task_pool_max_workers=3, task_max_calls=25)}
    )

    flow = _resolve(_ProbeStage(), profile=profile)

    assert flow.baseline_parallelism_cap == 3
    assert flow.parallelism_cap == 3
    assert flow.task_max_calls == 25


def test_deployment_changes_task_batch_size_without_changing_stage() -> None:
    stage = _ProbeStage(batch_size=1)
    profile = RayDataExecutionProfile.from_dict(
        {"stage_overrides": {"probe": {"task_batch_size": 16}}}
    )

    assert profile.to_dict()["stage_overrides"] == {"probe": {"task_batch_size": 16}}
    assert _resolve(stage, profile=profile).batch_size == 16
    assert _resolve(stage, profile=profile, recovering=True, batch_size=4).batch_size == 4
    assert stage.batch_size == 1


@pytest.mark.parametrize("value", [0, -1, True, "16"])
def test_task_batch_override_rejects_invalid_value(value: object) -> None:
    with pytest.raises(ConfigurationError, match="task_batch_size"):
        RayDataExecutionProfile.from_dict(
            {"stage_overrides": {"probe": {"task_batch_size": value}}}
        )


def test_actor_rejects_task_batch_override() -> None:
    stage = _ProbeStage(stateful=True)
    profile = RayDataExecutionProfile.from_dict(
        {"stage_overrides": {"probe": {"task_batch_size": 16}}}
    )

    with pytest.raises(ConfigurationError, match="actor Stage.*task_batch_size"):
        profile.validate_stage_overrides((stage,))


def test_task_floor_recovery_forces_one_call_worker_generation() -> None:
    stage = _ProbeStage()
    baseline = _resolve(stage, parallelism=1, batch_size=1)
    recovering = _resolve(
        stage,
        generation=7,
        parallelism=1,
        batch_size=1,
        recovering=True,
    )

    assert baseline.task_max_calls is None
    assert recovering.task_max_calls == 1
    assert recovering.execution_condition_digest != baseline.execution_condition_digest


def test_actor_floor_recovery_does_not_set_task_max_calls() -> None:
    flow = _resolve(
        _ProbeStage(stateful=True),
        actor_stage=True,
        generation=7,
        parallelism=1,
        batch_size=1,
        recovering=True,
    )

    assert flow.task_max_calls is None


def test_actor_fixed_pool_is_capped_by_cluster_resources() -> None:
    profile = RayDataExecutionProfile(actor_pool=ActorPoolProfile.fixed(12))

    flow = _resolve(_ProbeStage(stateful=True), profile=profile, actor_stage=True)

    assert flow.actor_mode is ActorPoolMode.FIXED
    assert flow.parallelism_cap == 8
    assert flow.actor_min_workers == 8
    assert flow.actor_initial_workers == 8
    assert flow.actor_max_workers == 8
    assert flow.max_tasks_in_flight_per_actor == 1


def test_actor_bounded_auto_uses_recovering_in_flight_limit() -> None:
    profile = RayDataExecutionProfile(
        actor_pool=ActorPoolProfile(
            mode=ActorPoolMode.BOUNDED_AUTO,
            min_workers=2,
            initial_workers=4,
            max_workers=6,
        )
    )

    flow = _resolve(
        _ProbeStage(stateful=True),
        profile=profile,
        actor_stage=True,
        parallelism=3,
        recovering=True,
    )

    assert flow.parallelism_cap == 3
    assert flow.actor_min_workers == 2
    assert flow.actor_initial_workers == 3
    assert flow.actor_max_workers == 3
    assert flow.max_tasks_in_flight_per_actor == 1


def test_insufficient_cluster_resource_fails_fast() -> None:
    with pytest.raises(ConfigurationError, match="eligible cluster capacity"):
        resolve_effective_stage_flow(
            _ProbeStage(resources=StageResources(cpus=2.0)),
            profile=RayDataExecutionProfile(),
            actor_stage=False,
            cluster_resources={"CPU": 1.0},
            resource_requests={"num_cpus": 2.0},
        )


def test_custom_resource_participates_in_parallelism_cap() -> None:
    stage = _ProbeStage(
        resources=StageResources(cpus=2.0, custom_resources={"accelerator_type:ExampleGPU": 1.0})
    )

    flow = resolve_effective_stage_flow(
        stage,
        profile=RayDataExecutionProfile(),
        actor_stage=False,
        cluster_resources={"CPU": 16.0, "accelerator_type:ExampleGPU": 3.0},
        resource_requests={
            "num_cpus": 2.0,
            "resources": {"accelerator_type:ExampleGPU": 1.0},
        },
    )

    assert flow.resource_cap == 3
    assert flow.parallelism_cap == 3
    assert ("resource:accelerator_type:ExampleGPU", 1.0) in flow.resource_requests


def test_missing_custom_resource_fails_fast() -> None:
    stage = _ProbeStage(resources=StageResources(custom_resources={"node:video": 1.0}))

    with pytest.raises(ConfigurationError, match="eligible cluster capacity"):
        resolve_effective_stage_flow(
            stage,
            profile=RayDataExecutionProfile(),
            actor_stage=False,
            cluster_resources={"CPU": 16.0},
            resource_requests={"num_cpus": 1.0, "resources": {"node:video": 1.0}},
        )


@pytest.mark.parametrize(
    "custom_resources, message",
    [
        ({"CPU": 1.0}, "built-in"),
        ((("node:video", 1.0), ("node:video", 2.0)), "duplicated"),
        ({"node:video": 0.0}, "positive"),
    ],
)
def test_stage_resources_reject_invalid_custom_resources(
    custom_resources: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        StageResources(custom_resources=custom_resources)  # type: ignore[arg-type]


def test_unknown_stage_override_fails_validation() -> None:
    profile = RayDataExecutionProfile(
        stage_overrides={
            "probe": StageFlowOverride(task_pool_max_workers=1),
            "missing": StageFlowOverride(task_pool_max_workers=1),
        }
    )

    # Anchored by "probe", the call still rejects the unknown "missing" key.
    with pytest.raises(ConfigurationError, match="unknown Stages"):
        profile.validate_stage_overrides((_ProbeStage(),))


def test_unanchored_overrides_are_deferred_to_their_own_execute_call() -> None:
    # Multi-phase runs execute dataset-level and Episode-level Stages in separate
    # execute() calls; an override anchored outside this call is validated by the
    # call that owns its Stage, not rejected here.
    profile = RayDataExecutionProfile(
        stage_overrides={"episode_actor": StageFlowOverride(actor_pool=ActorPoolProfile.fixed(4))}
    )

    profile.validate_stage_overrides((_ProbeStage("dataset_stage"),))


def test_prevalidated_module_overrides_span_separate_execution_phases() -> None:
    pipeline = "govern.a/pipeline.0.probe"
    aggregate = "govern.a/aggregate.0.probe"
    profile = RayDataExecutionProfile(
        stage_overrides={
            pipeline: StageFlowOverride(task_pool_max_workers=2),
            aggregate: StageFlowOverride(task_pool_max_workers=3),
        },
        validated_module_addresses=frozenset({pipeline, aggregate}),
    )

    profile.validate_stage_overrides((_ProbeStage(pipeline),))
    profile.validate_stage_overrides((_ProbeStage(aggregate),))
    with pytest.raises(ConfigurationError, match="unknown Stages"):
        RayDataExecutionProfile(
            stage_overrides=profile.stage_overrides,
            validated_module_addresses=frozenset({pipeline}),
        ).validate_stage_overrides((_ProbeStage(pipeline),))


def test_type_checks_apply_only_to_anchored_stages() -> None:
    task = _ProbeStage("task")
    other = _ProbeStage("other_task")
    profile = RayDataExecutionProfile(
        stage_overrides={
            "task": StageFlowOverride(actor_pool=ActorPoolProfile.fixed(1)),
            "other_task": StageFlowOverride(task_pool_max_workers=1),
        }
    )

    with pytest.raises(ConfigurationError, match="cannot set actor_pool"):
        profile.validate_stage_overrides((task, other))


def test_actor_rejects_task_only_overrides() -> None:
    actor = _ProbeStage("actor", stateful=True)
    profile = RayDataExecutionProfile(
        stage_overrides={"actor": StageFlowOverride(task_max_calls=2)}
    )

    with pytest.raises(ConfigurationError, match="cannot set task_max_calls"):
        profile.validate_stage_overrides((actor,))


def test_task_rejects_actor_pool_override() -> None:
    task = _ProbeStage("task")
    profile = RayDataExecutionProfile(
        stage_overrides={"task": StageFlowOverride(actor_pool=ActorPoolProfile.fixed(1))}
    )

    with pytest.raises(ConfigurationError, match="cannot set actor_pool"):
        profile.validate_stage_overrides((task,))


def test_digest_changes_with_generation_flow_and_backpressure() -> None:
    stage = _ProbeStage()
    baseline = _resolve(stage)
    generation = _resolve(stage, generation=1, parallelism=4, batch_size=4, recovering=True)
    backpressure = resolve_effective_stage_flow(
        stage,
        profile=RayDataExecutionProfile(),
        actor_stage=False,
        cluster_resources={"CPU": 16.0},
        resource_requests={"num_cpus": 2.0},
        downstream_capacity_backpressure_ratio=3.0,
    )

    assert (
        len(
            {
                baseline.execution_condition_digest,
                generation.execution_condition_digest,
                backpressure.execution_condition_digest,
            }
        )
        == 3
    )
