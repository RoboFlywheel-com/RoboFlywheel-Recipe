from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, cast

import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import load_govern_fixture, load_test_collection
from tests.deployment_fixtures import deployment_document

import recipe
from recipe.common.core import ComponentKind
from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    PublicationMode,
    StoreSet,
)
from recipe.govern.execution import PreparedGovern, RunRequest, execute_govern, prepare_govern
from recipe.govern.runtime import RuntimeBootstrap
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.usefixtures("example_stage_registry")

RECIPE_PATH = load_govern_fixture()


@pytest.mark.parametrize("legacy_aggregate", [False, True])
def test_prepare_faiss_binds_the_backend_required_by_the_aggregate(tmp_path, legacy_aggregate):
    from tests.deployment_fixtures import deployment_document

    from recipe.deployment import DeploymentProfile
    from recipe.govern.vector.faiss_ray import FaissIndexCoordinator

    source = tmp_path / "source"
    source.mkdir()
    spec = GovernSpec.from_dict(
        {
            "name": "faiss-binding",
            "reader": {"type": "lerobot", "paths": [str(source)]},
            "pipeline": [
                {
                    "video_embedding": {
                        "model_id": "fixture",
                        "base_url": "https://example.invalid",
                        "dimension": 2,
                        "output_mode": "faiss",
                    }
                }
            ],
            "aggregate": [{"embedding_dedup": {"threshold": 0.9}}] if legacy_aggregate else [],
            "writer": {"type": "governance_sidecar"},
        }
    )
    prepared = prepare_govern(
        RunRequest(
            spec,
            DeploymentProfile.from_dict(deployment_document(tmp_path, source=source.as_uri())),
            run_id="faiss-binding",
        ),
        environment={},
    )
    try:
        operator = prepared.components.operators[0]
        coordinator = prepared.components.writer._faiss_index_coordinator
        assert operator._faiss_index_coordinator is coordinator
        if legacy_aggregate:
            assert isinstance(coordinator, FaissIndexCoordinator)
            assert operator.reusable_faiss_factory is None
            declarations = prepared.components.recipe.aggregate[0].outputs
            assert {item.key for item in declarations.attributes} >= {
                "embedding_dedup_is_duplicate",
                "embedding_duplicate_of_episode_uid",
            }
            assert {item.key for item in declarations.scores} == {"embedding_duplicate_similarity"}
            assert "embedding_duplicate" in {item.key for item in declarations.tags}
        else:
            assert coordinator is None
            assert operator.reusable_faiss_factory is not None
    finally:
        prepared.close()


def test_legacy_dedup_rejects_partial_output_selection_before_execution():
    from recipe.govern.registry import create_builtin_registry

    spec = GovernSpec.from_dict(
        {
            "name": "faiss-output-selection",
            "reader": {"type": "lerobot", "paths": ["unused"]},
            "pipeline": [
                {
                    "video_embedding": {
                        "model_id": "fixture",
                        "base_url": "https://example.invalid",
                        "dimension": 2,
                        "output_mode": "faiss",
                    }
                }
            ],
            "aggregate": [
                {
                    "embedding_dedup": {},
                    "outputs": {"tags": [{"key": "embedding_duplicate"}]},
                }
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )
    registry = create_builtin_registry()
    with pytest.raises(ConfigurationError, match="complete governance output"):
        spec.with_component_defaults(registry).validate_registry(registry)


def _deployment_for_workspace(tmp_path: Path) -> Path:
    raw = deployment_document(tmp_path / "workspace")
    raw["runtime"]["plan_memory_budget_mib"] = 1
    workspace = tmp_path / "workspace"
    source = load_test_collection().as_uri()
    raw["paths"] = {"local_root": str(workspace), "worker_root": str(workspace / "workers")}
    raw["storage"]["sources"] = [
        {"provider": "posix", "scope": "cluster_shared", "root_uri": source}
    ]
    raw["storage"]["publication"]["root_uri"] = (workspace / "publication").as_uri()
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return target


@pytest.mark.parametrize(
    ("cache_mode", "publication_mode", "field"),
    (("invalid", None, "cache_mode"), (None, "invalid", "publication_mode")),
)
def test_run_request_rejects_invalid_storage_modes_as_configuration_errors(
    cache_mode: str | None,
    publication_mode: str | None,
    field: str,
) -> None:
    with pytest.raises(ConfigurationError, match=field):
        RunRequest(
            recipe="recipe.yaml",
            deployment="deployment.yaml",
            cache_mode=cache_mode,
            publication_mode=publication_mode,
        )


def test_run_request_rejects_invalid_or_conflicting_gpu_capacity() -> None:
    with pytest.raises(ValueError, match="gpu_device_memory_gb"):
        RunRequest(recipe=RECIPE_PATH, deployment=None, gpu_device_memory_gb=0)
    with pytest.raises(ConfigurationError, match="mutually exclusive"):
        RunRequest(
            recipe=RECIPE_PATH,
            deployment=None,
            exclusive_gpu=True,
            gpu_device_memory_gb=22.48828125,
        )


def test_public_full_recipe_run_has_frozen_simple_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = cast(Any, object())
    observed: dict[str, object] = {}

    from recipe.configuration_source import DEFAULT_CONFIGURATION_TIMEOUT

    def fake_full_recipe(recipe: object, deployment: object, **options: object) -> object:
        observed.update(recipe=recipe, deployment=deployment, **options)
        return sentinel

    monkeypatch.setattr("recipe.execution.run_recipe", fake_full_recipe)
    result = recipe.run("full.yaml", "deployment.yaml", execution_id="ex", modules=["mix.base"])
    assert result is sentinel
    assert observed == {
        "recipe": "full.yaml",
        "deployment": "deployment.yaml",
        "execution_id": "ex",
        "modules": ["mix.base"],
        "stage_files": (),
        "configuration_timeout": DEFAULT_CONFIGURATION_TIMEOUT,
        "result_consumer": None,
    }
    assert tuple(inspect.signature(recipe.run).parameters) == (
        "recipe",
        "deployment",
        "execution_id",
        "modules",
        "stage_files",
        "result_consumer",
        "configuration_timeout",
    )


def test_prepare_run_uses_deployment_runtime_and_persists_effective_snapshot(
    tmp_path: Path,
) -> None:
    deployment_path = _deployment_for_workspace(tmp_path)
    prepared = prepare_govern(
        RunRequest(
            recipe=RECIPE_PATH,
            deployment=deployment_path,
            run_id="prepared-local",
        ),
        environment={
            "EC_RUN_DIR": str(tmp_path / "ignored"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "ignored-checkpoints"),
        },
    )

    workspace = (tmp_path / "workspace").resolve()
    assert prepared.run_id == "prepared-local"
    assert prepared.runtime_context.plan.run_root == workspace
    assert prepared.runtime_context.plan.checkpoint.path == workspace / "checkpoints"
    assert prepared.runtime_context.plan.plan_store is not None
    assert prepared.runtime_context.plan.plan_store.path == workspace / "plans"
    assert prepared.runtime_context.plan.plan_store.scope.value == "node_local"
    assert (workspace / "plans").is_dir()
    assert prepared.runtime_context.plan.value_sources["run_root"].source == "deployment"
    assert prepared.runtime_context.plan.value_sources["checkpoint.path"].source == "deployment"
    assert prepared.status_file == prepared.runtime_context.layout.status_file
    assert prepared.log_file == prepared.runtime_context.layout.driver_log_file
    assert (
        prepared.governance_scratch_root
        == prepared.runtime_context.layout.publish_scratch_directory
    )
    assert prepared.runtime_context.layout.publish_scratch_directory.is_dir()
    assert prepared.runtime_context.layout.verify_scratch_directory.is_dir()
    stores = prepared.runtime_bootstrap.stores
    assert isinstance(stores, StoreSet)
    assert next(iter(stores.profile.sources.values())).root_uri == load_test_collection().as_uri()
    assert stores.require("publication").root_uri == (workspace / "publication").as_uri()
    assert stores.profile is not None
    assert stores.profile.publication is not None
    assert stores.profile.publication.mode is PublicationMode.UNIFIED

    effective = yaml.safe_load(
        prepared.runtime_context.layout.deployment_file.read_text(encoding="utf-8")
    )
    assert effective["runtime"]["run_root"] == str(workspace)
    assert effective["runtime"]["checkpoint"]["path"] == str(workspace / "checkpoints")
    assert effective["runtime"]["plan_store"]["path"] == str(workspace / "plans")
    assert effective["runtime"]["plan_store"]["plan_memory_budget_bytes"] == 1024**2
    assert effective["storage"]["cache"]["local_root"] == str(workspace / "workers/cache")
    assert effective["storage"]["catalog"]["local_root"] == str(workspace / "catalogs")
    assert effective["storage"]["publication"]["store"] == "publication"
    assert effective["storage"]["transfer"]["multipart_upload_threshold_bytes"] == 100 * 1048576
    assert stores.transfer_budget is not None
    assert stores.transfer_budget.profile == stores.profile.transfer


def test_prepare_run_prefers_explicit_then_environment_then_generated_run_id(
    tmp_path: Path,
) -> None:
    deployment_path = _deployment_for_workspace(tmp_path)
    base = {"recipe": RECIPE_PATH, "deployment": deployment_path}

    explicit = prepare_govern(
        RunRequest(**base, run_id="explicit-run"),
        environment={"EC_JOB_ID": "environment-run"},
    )
    environment = prepare_govern(RunRequest(**base), environment={"EC_JOB_ID": "environment-run"})
    generated = prepare_govern(RunRequest(**base), environment={})

    assert explicit.run_id == "explicit-run"
    assert environment.run_id == "environment-run"
    assert generated.run_id
    assert generated.run_id not in {explicit.run_id, environment.run_id}


def test_prepare_run_validates_registry_before_runtime_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe_path = tmp_path / "invalid-component.yaml"
    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    recipe["reader"]["paths"] = [str(load_test_collection())]
    recipe_path.write_text(
        yaml.safe_dump(recipe).replace("example_tag", "missing_operator"), encoding="utf-8"
    )

    def fail_if_compiled(*args: object, **kwargs: object) -> object:
        raise AssertionError("runtime bootstrap must not compile for an invalid registry entry")

    monkeypatch.setattr(
        "recipe.govern.execution.RuntimeBootstrapCompiler.compile",
        fail_if_compiled,
    )

    with pytest.raises(ConfigurationError, match="missing_operator"):
        prepare_govern(
            RunRequest(recipe=recipe_path, deployment=_deployment_for_workspace(tmp_path)),
            environment={},
        )


def test_prepare_run_binds_track4world_model_paths_from_environment(tmp_path: Path) -> None:
    recipe_path = tmp_path / "track4world.yaml"
    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    recipe["reader"]["paths"] = [str(load_test_collection())]
    recipe["pipeline"] = [{"track4world_trace": {"stream": "observation.images.ego"}}]
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    request = RunRequest(recipe=recipe_path, deployment=_deployment_for_workspace(tmp_path))

    with pytest.raises(ConfigurationError, match="EC_TRACK4WORLD_REPO"):
        prepare_govern(request, environment={})

    prepared = prepare_govern(
        request,
        environment={
            "EC_TRACK4WORLD_REPO": "/preinstalled/Track4World",
            "EC_TRACK4WORLD_WEIGHTS": "/preinstalled/track4world_da3.pth",
        },
    )
    operator = prepared.registry.create(
        "track4world_trace", kind=ComponentKind.OPERATOR, parameters={}
    )
    assert str(operator.repository_root) == "/preinstalled/Track4World"
    assert str(operator.checkpoint_path) == "/preinstalled/track4world_da3.pth"
    assert operator._artifact_store_factory is not None
    assert (
        operator._artifact_store_factory().root_uri
        == (tmp_path / "workspace" / "publication" / "manifests").as_uri()
    )


def test_prepare_run_binds_dynhamer_runtime_paths_from_environment(tmp_path: Path) -> None:
    recipe_path = tmp_path / "dynhamer.yaml"
    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    recipe["reader"]["paths"] = [str(load_test_collection())]
    recipe["pipeline"] = [{"dynhamer_hand_pose": {"run_prior": False}}]
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    request = RunRequest(recipe=recipe_path, deployment=_deployment_for_workspace(tmp_path))

    with pytest.raises(ConfigurationError, match="CURATOR_DYNHAMER_ROOT"):
        prepare_govern(request, environment={})

    paths = ("/opt/venv/bin/python", "/opt/Dyn-HaMR", "/models/dynhamer")
    prepared = prepare_govern(
        request,
        environment={
            "CURATOR_DYNHAMER_PYTHON": paths[0],
            "CURATOR_DYNHAMER_ROOT": paths[1],
            "CURATOR_DYNHAMER_CHECKPOINT_ROOT": paths[2],
        },
    )
    operator = prepared.registry.create(
        "dynhamer_hand_pose", kind=ComponentKind.OPERATOR, parameters={"run_prior": False}
    )
    assert (operator.python_executable, operator.repository_root, operator.checkpoint_root) == paths


def test_execute_run_delegates_only_prepared_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = prepare_govern(
        RunRequest(
            recipe=RECIPE_PATH,
            deployment=_deployment_for_workspace(tmp_path),
            run_id="execute-run",
        ),
        environment={},
    )
    sentinel = object()
    observed: dict[str, object] = {}

    def fake_run(self: GovernSpec, **kwargs: object) -> object:
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(GovernSpec, "run", fake_run)

    assert execute_govern(prepared) is sentinel
    assert observed == {
        "registry": prepared.registry,
        "components": prepared.components,
        "run_id": "execute-run",
        "runtime_bootstrap": prepared.runtime_bootstrap,
        "governance_scratch_root": prepared.governance_scratch_root,
        "result_consumer": prepared.result_consumer,
    }
    stores = prepared.runtime_bootstrap.stores
    assert stores is not None
    assert stores.transfer_budget is not None
    with pytest.raises(RuntimeError, match="closed"), stores.transfer_budget.request():
        pass


def test_execute_run_closes_transfer_budget_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = prepare_govern(
        RunRequest(
            recipe=RECIPE_PATH,
            deployment=_deployment_for_workspace(tmp_path),
            run_id="execute-run-failure",
        ),
        environment={},
    )

    def fail(self: GovernSpec, **kwargs: object) -> object:
        del self, kwargs
        raise RuntimeError("failed run")

    monkeypatch.setattr(GovernSpec, "run", fail)

    with pytest.raises(RuntimeError, match="failed run"):
        execute_govern(prepared)

    stores = prepared.runtime_bootstrap.stores
    assert stores is not None
    assert stores.transfer_budget is not None
    with pytest.raises(RuntimeError, match="closed"), stores.transfer_budget.request():
        pass


def test_prepared_run_exposes_context_from_bootstrap(tmp_path: Path) -> None:
    prepared = prepare_govern(
        RunRequest(
            recipe=RECIPE_PATH,
            deployment=_deployment_for_workspace(tmp_path),
            run_id="context-run",
        ),
        environment={},
    )

    assert isinstance(prepared, PreparedGovern)
    assert isinstance(prepared.runtime_bootstrap, RuntimeBootstrap)
    assert prepared.runtime_context is prepared.runtime_bootstrap.context


@pytest.mark.parametrize("ratio", [None, 0, 0.1])
@pytest.mark.parametrize("binding", ["plan", "context"])
def test_effective_deployment_budget_reflects_explicit_runtime_binding(tmp_path, ratio, binding):
    from dataclasses import replace

    from tests.deployment_fixtures import deployment_document

    from recipe.deployment import DeploymentProfile
    from recipe.deployment.configuration import load_effective_deployment

    source = tmp_path / "input"
    source.mkdir()
    recipe = GovernSpec.from_dict(
        {
            "name": "effective-budget",
            "reader": {"type": "lerobot", "paths": [str(source)]},
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )
    document = deployment_document(tmp_path, source=source.as_uri())
    document["execution"] = {"max_failed_episode_ratio": 0.05}
    deployment = DeploymentProfile.from_dict(document)
    plan = replace(deployment.runtime.to_runtime_plan(), max_failed_episode_ratio=ratio)
    kwargs = (
        {"runtime_plan": plan}
        if binding == "plan"
        else {"runtime_context": plan.bind("effective-budget", generate=False)}
    )
    prepared = prepare_govern(
        RunRequest(recipe, deployment, run_id="effective-budget", **kwargs), environment={}
    )
    try:
        assert prepared.runtime_context.plan.max_failed_episode_ratio == ratio
        frozen = load_effective_deployment(prepared.runtime_context.layout.deployment_file)
        assert frozen.max_failed_episode_ratio == ratio
    finally:
        prepared.close()
