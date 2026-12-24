from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import RUNTIME_PUBLICATION_STORE, PublicationMode, StoreSet
from recipe.govern.execution import RunRequest, run_govern
from recipe.govern.runtime import RuntimeBootstrap
from recipe.govern.spec import GovernSpec

RECIPE_PATH = Path("tests/fixtures/recipes/minimal_lerobot.yaml")
pytestmark = pytest.mark.usefixtures("example_stage_registry")


@pytest.mark.ray
def test_recipe_run_delegates_to_formal_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("ray")
    from recipe.govern.pipeline.runtime import Runtime, RuntimeResult

    recipe = GovernSpec.from_yaml(RECIPE_PATH)
    sentinel = cast(RuntimeResult, object())
    observed: dict[str, object] = {}

    def fake_run(
        self: Runtime,
        received: GovernSpec | str | Path,
        *,
        run_id: str | None = None,
    ) -> RuntimeResult:
        observed["recipe"] = received
        observed["run_id"] = run_id
        return sentinel

    monkeypatch.setattr(Runtime, "run", fake_run)

    assert recipe.run(run_id="python-api") is sentinel
    assert observed == {"recipe": recipe, "run_id": "python-api"}


def test_govern_execution_builds_deployment_stores_and_passes_scratch_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = tmp_path / "datasets"
    deployment = tmp_path / "deployment.yaml"
    workspace = tmp_path / "workspace"
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        RECIPE_PATH.read_text()
        .replace("  max_episodes_per_task: 1\n", "")
        .replace("  max_frames_per_task: null\n", "")
        .replace("  format: parquet\n", "")
    )
    (tmp_path / "examples/data").mkdir(parents=True)
    import yaml
    from tests.deployment_fixtures import deployment_document

    document = deployment_document(
        workspace, source=(recipe_path.parent / "examples/data").resolve().as_uri()
    )
    document["storage"]["publication"]["root_uri"] = storage_root.as_uri()
    document["execution"] = {"stage_overrides": {"probe": {"task_pool_max_workers": 3}}}
    deployment.write_text(yaml.safe_dump(document), encoding="utf-8")
    sentinel = object()
    observed: dict[str, object] = {}

    def fake_run(self: GovernSpec, **kwargs: object) -> object:
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(GovernSpec, "run", fake_run)

    result = run_govern(
        RunRequest(
            recipe=str(recipe_path),
            run_id="deployment-run",
            deployment=str(deployment),
            governance_scratch_root=str(
                workspace / "runs" / "deployment-run" / "scratch" / "governance"
            ),
        )
    )

    assert result is sentinel
    bootstrap = observed["runtime_bootstrap"]
    assert isinstance(bootstrap, RuntimeBootstrap)
    stores = bootstrap.stores
    assert isinstance(stores, StoreSet)
    assert stores.require("publication").root_uri == storage_root.resolve().as_uri()
    assert stores.profile is not None
    assert [route.source_root_uri for route in stores.profile.datasets] == [
        (recipe_path.parent / "examples/data").resolve().as_uri()
    ]
    executor = bootstrap.executor
    assert executor is not None
    assert executor.memory_profile.max_serialized_task_bytes == 256 * 1048576
    assert executor.ray_data_profile.stage_overrides["probe"].task_pool_max_workers == 3
    assert executor.oom_flow_controller is not None
    assert executor.oom_flow_controller.path == (
        workspace.resolve() / "runs/deployment-run/oom-flow.json"
    )
    cluster_client = bootstrap.cluster_client
    assert cluster_client is not None
    assert cluster_client.object_store_memory_bytes is None
    assert cluster_client.object_spilling_directory == (workspace / "workers/ray-spill").resolve()
    assert observed["run_id"] == "deployment-run"
    assert observed["governance_scratch_root"] == (
        workspace / "runs" / "deployment-run" / "scratch" / "governance"
    )
    assert "stores" not in observed
    assert "executor" not in observed
    assert "cluster_client" not in observed
    assert "runtime_plan" not in observed


def test_govern_execution_applies_cache_and_publication_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = (tmp_path / "datasets").resolve()
    workspace = (tmp_path / "workspace").resolve()
    deployment = tmp_path / "deployment.yaml"
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        RECIPE_PATH.read_text()
        .replace("  max_episodes_per_task: 1\n", "")
        .replace("  max_frames_per_task: null\n", "")
        .replace("  format: parquet\n", "")
    )
    (tmp_path / "examples/data").mkdir(parents=True)
    import yaml
    from tests.deployment_fixtures import deployment_document

    document = deployment_document(
        workspace, source=(recipe_path.parent / "examples/data").resolve().as_uri()
    )
    document["storage"]["publication"]["root_uri"] = storage_root.as_uri()
    deployment.write_text(yaml.safe_dump(document), encoding="utf-8")
    observed: dict[str, object] = {}

    def fake_run(self: GovernSpec, **kwargs: object) -> object:
        observed.update(kwargs)
        return object()

    monkeypatch.setattr(GovernSpec, "run", fake_run)
    monkeypatch.setenv("EC_RUN_DIR", str(workspace))

    run_govern(
        RunRequest(
            recipe=str(recipe_path),
            run_id="mode-run",
            deployment=str(deployment),
            publication_mode="unified",
            publication_root=(tmp_path / "publication").resolve().as_uri(),
        )
    )

    bootstrap = observed["runtime_bootstrap"]
    assert isinstance(bootstrap, RuntimeBootstrap)
    stores = bootstrap.stores
    assert isinstance(stores, StoreSet)
    assert stores.profile is not None
    assert stores.profile.cache is not None
    assert stores.profile.publication is not None
    assert stores.profile.publication.mode is PublicationMode.UNIFIED
    assert stores.profile.publication.store == RUNTIME_PUBLICATION_STORE
    expected_root = (tmp_path / "publication").resolve()
    assert stores.require(RUNTIME_PUBLICATION_STORE).root_uri == expected_root.as_uri()


def test_govern_execution_rejects_cache_reset_without_deployment() -> None:
    with pytest.raises(ConfigurationError, match="ADR 0047 retired"):
        run_govern(
            RunRequest(recipe=str(RECIPE_PATH), reset_stale_cache_occupancy=True, deployment=None)
        )


def test_govern_execution_rejects_cache_reset_without_storage_cache(tmp_path: Path) -> None:
    deployment_without_storage = tmp_path / "deployment-without-storage.yaml"
    deployment_without_storage.write_text("execution: {}\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="ADR 0047 retired"):
        run_govern(
            RunRequest(
                recipe=str(RECIPE_PATH),
                deployment=str(deployment_without_storage),
                reset_stale_cache_occupancy=True,
            )
        )

    storage_root = (tmp_path / "datasets").resolve()
    deployment_without_cache = tmp_path / "deployment-without-cache.yaml"
    deployment_without_cache.write_text(
        "storage:\n"
        "  stores:\n"
        "    datasets:\n"
        "      provider: posix\n"
        f"      root_uri: {storage_root.as_uri()}\n"
        "      scope: cluster_shared\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="ADR 0047 retired"):
        run_govern(
            RunRequest(
                recipe=str(RECIPE_PATH),
                deployment=str(deployment_without_cache),
                reset_stale_cache_occupancy=True,
            )
        )


def test_govern_execution_rejects_unknown_deployment_section(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text("execution: {}\nunexpected: {}\n", encoding="utf-8")
    called = False

    def fake_run(self: GovernSpec, **kwargs: object) -> object:
        nonlocal called
        called = True
        return object()

    monkeypatch.setattr(GovernSpec, "run", fake_run)

    with pytest.raises(ConfigurationError, match="deployment has unknown fields: unexpected"):
        run_govern(RunRequest(recipe=str(RECIPE_PATH), deployment=deployment))

    assert called is False
