from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.fusion import ExecutionGroup
from recipe.executor.flow_control import (
    ActorPoolProfile,
    RayDataExecutionProfile,
    StageFlowOverride,
)
from recipe.executor.oom import OomFlowController
from recipe.executor.stage_cpu import refine_cpu_groups, validate_cpu_node_admission
from recipe.executor.stage_cpu_history import record_group_history
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import ComponentSpec, GovernSpec
from recipe.govern.stage_inventory import bind_stage_profile, build_stage_inventory
from recipe.govern.stages import StageResources
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def _recipe() -> Recipe:
    return Recipe.from_dict(
        {
            "recipe": {"name": "cpu", "schema_version": "1.0"},
            "govern": {
                "one": {
                    "reader": {"type": "lerobot", "paths": ["data"]},
                    "pipeline": [{"example_tag": {"tag": "a"}}, {"example_filter": {}}],
                    "writer": {"type": "governance_sidecar"},
                }
            },
        }
    )


@pytest.mark.parametrize(
    "value",
    [0, -1, True, False, "2", "auto", float("nan"), float("inf"), -float("inf"), 10**1000],
)
def test_invalid_cpu_rejected_at_python_and_yaml_boundary(value: object) -> None:
    with pytest.raises(ConfigurationError, match="positive finite"):
        StageFlowOverride(cpus=value)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="positive finite"):
        StageFlowOverride.from_dict({"cpus": value}, prefix="stage")


@pytest.mark.parametrize("value", [0.5, 1, 4, None])
def test_cpu_round_trip_and_default_shape(value: float | None) -> None:
    override = StageFlowOverride(cpus=value)
    assert StageFlowOverride.from_dict(override.to_dict(), prefix="stage") == override
    assert override.to_dict() == ({} if value is None else {"cpus": float(value)})


@pytest.mark.parametrize("value", [True, "1", -1, float("inf"), float("nan"), 10**400])
def test_invalid_gpu_deployment_override_is_rejected(value: object) -> None:
    with pytest.raises(ConfigurationError, match="non-negative finite"):
        StageFlowOverride(gpus=value)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="non-negative finite"):
        StageFlowOverride.from_dict({"gpus": value}, prefix="stage")


@pytest.mark.parametrize("value", [None, 0, 0.25, 1])
def test_gpu_override_round_trip_and_effective_resources(value: float | None) -> None:
    override = StageFlowOverride(gpus=value)
    assert StageFlowOverride.from_dict(override.to_dict(), prefix="stage") == override
    assert override.to_dict() == ({} if value is None else {"gpus": float(value)})
    stage = ExampleTagOperator(tag="probe")
    stage.resources = StageResources(cpus=2, gpu_memory_gb=3)
    profile = RayDataExecutionProfile(stage_overrides={stage.name: override})
    effective = profile.effective_resources(stage)
    assert effective.cpus == 2
    assert effective.gpus == (0 if value is None else value)
    assert effective.gpu_memory_gb == (3 if value is None else None)
    assert stage.resources == StageResources(cpus=2, gpu_memory_gb=3)


@pytest.mark.parametrize("value", [True, "1", 0, -1, float("inf"), float("nan"), 10**400])
def test_invalid_gpu_memory_override_is_rejected(value: object) -> None:
    with pytest.raises(ConfigurationError, match="positive finite"):
        StageFlowOverride(gpu_memory_gb=value)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="positive finite"):
        StageFlowOverride.from_dict({"gpu_memory_gb": value}, prefix="stage")


@pytest.mark.parametrize("gpus", [0, 0.05, 1])
def test_gpu_count_and_memory_overrides_conflict_including_explicit_disable(gpus: float) -> None:
    with pytest.raises(ConfigurationError, match="mutually exclusive"):
        StageFlowOverride(gpus=gpus, gpu_memory_gb=1.5)
    with pytest.raises(ConfigurationError, match="mutually exclusive"):
        StageFlowOverride.from_dict({"gpus": gpus, "gpu_memory_gb": 1.5}, prefix="stage")


@pytest.mark.parametrize("original", [StageResources(gpus=1), StageResources(gpu_memory_gb=8)])
def test_gpu_memory_override_replaces_existing_gpu_request_and_resolves_capacity(original):
    from recipe.executor.ray_data import FixedGpuCapacityResolver, RayDataStageAdapter

    stage = ExampleTagOperator(tag="memory")
    stage.resources = original
    override = StageFlowOverride(cpus=2, gpu_memory_gb=8)
    assert StageFlowOverride.from_dict(override.to_dict(), prefix="stage") == override
    profile = RayDataExecutionProfile(stage_overrides={stage.name: override})
    effective = profile.effective_resources(stage)
    assert effective == StageResources(cpus=2, gpu_memory_gb=8)
    assert stage.resources == original
    for total, expected in [(24, 0.4), (96, 0.1)]:
        adapter = RayDataStageAdapter(
            stage,
            effective_resources=effective,
            gpu_allocation_resolver=FixedGpuCapacityResolver(device_total_gb=total),
        )
        assert adapter.resource_kwargs() == {"num_cpus": 2, "num_gpus": expected}
    with pytest.raises(ConfigurationError, match="exceeds single-GPU"):
        RayDataStageAdapter(
            stage,
            effective_resources=effective,
            gpu_allocation_resolver=FixedGpuCapacityResolver(device_total_gb=4),
        ).resource_kwargs()


def test_memory_selector_keeps_business_plan_and_authored_profile_unchanged():
    recipe = _recipe()
    registry = create_builtin_registry()
    before = recipe.govern[0][1].compile_plan(registry).fingerprint
    profile = RayDataExecutionProfile.from_dict(
        {
            "stage_overrides": {
                "govern.one/pipeline.example_tag": {"cpus": 2, "gpu_memory_gb": 1.5},
            }
        }
    )
    resolved = recipe.resolve_stage_profile(registry, profile)
    assert resolved.to_dict() == profile.to_dict()
    assert resolved.stage_overrides["govern.one/pipeline.0.example_tag"].gpu_memory_gb == 1.5
    assert recipe.govern[0][1].compile_plan(registry).fingerprint == before


@pytest.mark.parametrize("parameters", [{"gpus": 1}, {"resources": {"gpus": 1}}])
def test_recipe_gpu_is_rejected_with_deployment_hint(parameters: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError, match="Deployment"):
        ComponentSpec("example_tag", parameters)
    ComponentSpec("custom", {"business": {"gpus": 1}})


@pytest.mark.parametrize("parameters", [{"cpus": 4}, {"resources": {"cpus": 4}}])
def test_recipe_cpu_is_rejected_with_deployment_hint(parameters: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError, match="Deployment"):
        ComponentSpec("example_tag", parameters)
    ComponentSpec("custom", {"business": {"cpus": 4}})


def test_inventory_and_unique_selector_preserve_authored_snapshot_and_plan() -> None:
    recipe = _recipe()
    registry = create_builtin_registry()
    before = recipe.govern[0][1].compile_plan(registry).fingerprint
    inventory = build_stage_inventory(recipe.govern, registry)
    assert "govern.one/lerobot_v21.read" in inventory
    assert "govern.one/governance_writer" in inventory
    profile = RayDataExecutionProfile(
        stage_overrides={
            "govern.one/pipeline.example_tag": StageFlowOverride(cpus=4),
            "govern.one/governance_writer": StageFlowOverride(cpus=0.5),
        }
    )
    resolved = recipe.resolve_stage_profile(registry, profile)
    assert "govern.one/pipeline.0.example_tag" in resolved.stage_overrides
    assert resolved.to_dict() == profile.to_dict()
    assert recipe.govern[0][1].compile_plan(registry).fingerprint == before
    with pytest.raises(ConfigurationError, match="duplicate Stage override"):
        recipe.resolve_stage_profile(
            registry,
            replace(
                profile,
                stage_overrides={
                    "govern.one/pipeline.example_tag": StageFlowOverride(cpus=4),
                    "govern.one/pipeline.0.example_tag": StageFlowOverride(cpus=4),
                },
            ),
        )


def test_effective_resource_changes_pool_kind_without_mutating_stage() -> None:
    stage = SimpleNamespace(
        name="gpu", resources=StageResources(cpus=0, gpus=1), worker_setup_signature=(False, False)
    )
    profile = RayDataExecutionProfile(
        stage_overrides={"gpu": StageFlowOverride(cpus=2, task_pool_max_workers=1)}
    )
    assert profile.effective_resources(stage).cpus == 2
    assert stage.resources.cpus == 0
    with pytest.raises(ConfigurationError, match="cannot set task_pool"):
        profile.validate_stage_overrides((stage,))
    replace(
        profile,
        stage_overrides={"gpu": StageFlowOverride(cpus=2, actor_pool=ActorPoolProfile.fixed(1))},
    ).validate_stage_overrides((stage,))


def test_inventory_covers_reader_children_framework_and_aggregate() -> None:
    document = _recipe().to_dict()
    leaf = document["govern"]["one"]
    leaf["reader"]["dataset_pipeline"] = [{"dataset_format_validation": {}}]
    leaf["pipeline"] = [{"example_dataset_output": {}}]
    leaf["aggregate"] = [{"task_diversity": {}}]
    recipe = Recipe.from_dict(document)
    registry = create_builtin_registry()
    selectors = (
        "govern.one/reader.dataset_pipeline.dataset_format_validation",
        "govern.one/dataset_sink",
        "govern.one/aggregate.task_diversity",
    )
    resolved = recipe.resolve_stage_profile(
        registry,
        RayDataExecutionProfile(stage_overrides={s: StageFlowOverride(cpus=2) for s in selectors}),
    )
    inventory = build_stage_inventory(recipe.govern, registry)
    for address in resolved.stage_overrides:
        entry = inventory[address]
        local = replace(resolved, stage_address_bindings={entry.name: address})
        assert local.effective_resources(entry).cpus == 2
        assert entry.resources.cpus == 1


def test_known_pass2_inventory_accepts_cpu_before_data_discovery() -> None:
    from tests.multipass_fixtures import (
        DEFAULT_RECIPE,
        create_executable_multi_pass_registry,
    )

    recipe = GovernSpec.from_yaml(DEFAULT_RECIPE)
    inventory = build_stage_inventory((("one", recipe),), create_executable_multi_pass_registry())
    addresses = ("govern.one/pass2.ref_source", "govern.one/pass2.read_and_seed")
    profile = bind_stage_profile(
        inventory,
        RayDataExecutionProfile(stage_overrides={a: StageFlowOverride(cpus=2) for a in addresses}),
    )
    for address in addresses:
        assert inventory[address].resources.cpus == 1
        local = replace(profile, stage_address_bindings={inventory[address].name: address})
        assert local.effective_resources(inventory[address]).cpus == 2


def _groups() -> tuple[ExecutionGroup, ...]:
    stages = tuple(ExampleTagOperator(tag=name) for name in ("a", "b", "c"))
    for stage, name in zip(stages, ("a", "b", "c"), strict=True):
        stage.name = name
    return (ExecutionGroup(0, 0, (0, 1, 2), stages),)


def test_cpu_refines_fusion_only_and_explicit_default_is_equivalent() -> None:
    groups = _groups()
    default = RayDataExecutionProfile(stage_overrides={"a": StageFlowOverride(cpus=1)})
    assert refine_cpu_groups(groups, default) == groups
    profile = replace(
        default, stage_overrides={"a": StageFlowOverride(cpus=2), "b": StageFlowOverride(cpus=2)}
    )
    refined = refine_cpu_groups(groups, profile)
    assert [g.stage_indexes for g in refined] == [(0, 1), (2,)]
    assert [g.index for g in refined] == [0, 1]
    assert all(g.ancestor_name == groups[0].name for g in refined)
    assert groups[0].resources.cpus == 1
    assert (
        len(
            refine_cpu_groups(
                refined, replace(profile, stage_overrides={"c": StageFlowOverride(cpus=2)})
            )
        )
        == 2
    )


def test_node_admission_requires_complete_request_on_one_alive_node() -> None:
    nodes = [
        {"Alive": True, "Resources": {"CPU": 4}},
        {"Alive": True, "Resources": {"CPU": 4, "GPU": 1}},
    ]
    with pytest.raises(ConfigurationError, match="cannot fit one alive node"):
        validate_cpu_node_admission(stage_name="a", requests={"num_cpus": 8}, nodes=nodes)
    validate_cpu_node_admission(
        stage_name="a", requests={"num_cpus": 4, "num_gpus": 1}, nodes=nodes
    )
    with pytest.raises(ConfigurationError, match="cannot fit"):
        validate_cpu_node_admission(
            stage_name="a",
            requests={"num_cpus": 4, "num_gpus": 1, "resources": {"decode": 1}},
            nodes=nodes,
        )
    with pytest.raises(ConfigurationError, match="precision"):
        validate_cpu_node_admission(stage_name="a", requests={"num_cpus": 0.00001}, nodes=nodes)


def test_group_history_preserves_oom_limits_through_split_then_merge(tmp_path: Path) -> None:
    groups = _groups()
    split = refine_cpu_groups(
        groups, RayDataExecutionProfile(stage_overrides={"a": StageFlowOverride(cpus=2)})
    )
    history = tmp_path / "groups.json"
    controller = OomFlowController(tmp_path / "oom.json")
    record_group_history(history, run_id="run", groups=groups)
    parent = groups[0].name
    controller.record_oom(
        run_id="run",
        stage_name=parent,
        flow_generation=0,
        baseline_parallelism=8,
        baseline_batch_size=8,
        episode_uids=("e",),
        worker_id="w1",
        execution_condition_digest="old",
        idempotent=True,
    )
    inherited = record_group_history(history, run_id="run", groups=split)
    state = controller.resolve_stage(
        run_id="run",
        stage_name="a",
        baseline_parallelism=8,
        baseline_batch_size=8,
        inherit_stage_names=inherited["a"],
    )
    assert state.parallelism_cap == 4
    controller.record_oom(
        run_id="run",
        stage_name="a",
        flow_generation=state.generation,
        baseline_parallelism=8,
        baseline_batch_size=8,
        episode_uids=("e",),
        worker_id="w2",
        execution_condition_digest="new",
        idempotent=False,
    )
    merged_inheritance = record_group_history(history, run_id="run", groups=groups)
    merged = controller.resolve_stage(
        run_id="run",
        stage_name=parent,
        baseline_parallelism=8,
        baseline_batch_size=8,
        inherit_stage_names=merged_inheritance[parent],
    )
    assert merged.breaker_open
    assert merged.parallelism_cap == 4
    assert controller.snapshot()["schema_version"] == "2"
