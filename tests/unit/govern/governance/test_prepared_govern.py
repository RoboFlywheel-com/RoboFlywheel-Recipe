from collections import Counter
from dataclasses import replace

import pytest
from tests.collection_fixtures import load_test_collection
from tests.unit.govern.test_execution import RECIPE_PATH, _deployment_for_workspace

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentRegistry
from recipe.common.storage import StorageFactory, StoreSet
from recipe.execution_bootstrap import compile_execution_bootstrap
from recipe.govern.driver import GovernRuntimeAdapter
from recipe.govern.execution import RunRequest, execute_govern, prepare_govern
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.loader import load_recipe
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def derived_recipe():
    raw = load_recipe("tests/fixtures/recipes/derived_outputs.yaml").to_dict()
    for name, dataset in (("pusht", "lerobot_pusht"), ("sample", "lerobot_sample_dataset")):
        raw["govern"][name]["reader"]["paths"] = [str(load_test_collection() / dataset)]
    return Recipe.from_dict(raw)


def track_stores(monkeypatch):
    built, closed = [], Counter()
    build, close = StorageFactory.build, StoreSet.close

    def record_build(self, profile):
        result = build(self, profile)
        built.append(result)
        return result

    def record_close(self, **kwargs):
        closed[id(self)] += 1
        return close(self, **kwargs)

    monkeypatch.setattr(StorageFactory, "build", record_build)
    monkeypatch.setattr(StoreSet, "close", record_close)
    return built, closed


def test_prepare_and_runtime_use_exact_same_components_once(tmp_path, monkeypatch):
    built, closed = track_stores(monkeypatch)
    constructed = []
    create = ComponentRegistry.create

    def record(self, name, **kwargs):
        constructed.append(name)
        return create(self, name, **kwargs)

    monkeypatch.setattr(ComponentRegistry, "create", record)
    prepared = prepare_govern(
        RunRequest(RECIPE_PATH, _deployment_for_workspace(tmp_path), run_id="once"), environment={}
    )
    initial = tuple(constructed)
    assert initial

    def forbid_bind(*args, **kwargs):
        pytest.fail("Runtime rebound already prepared components")

    monkeypatch.setattr(GovernSpec, "bind", forbid_bind)

    def stop(self, reader, **kwargs):
        assert reader is prepared.components.reader
        raise RuntimeError("stop before backend")

    monkeypatch.setattr(Runtime, "_prepare_task_plan", stop)
    with pytest.raises(RuntimeError, match="stop before backend"):
        execute_govern(prepared)
    prepared.close()
    assert tuple(constructed) == initial
    assert len(built) == 1 and closed == {id(built[0]): 1}


@pytest.mark.parametrize("failure", ["components", "directories", "snapshot", "bootstrap"])
def test_preparation_failure_closes_owned_stores_once(tmp_path, monkeypatch, failure):
    built, closed = track_stores(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("injected preparation failure")

    targets = {
        "components": "recipe.govern.spec.GovernSpec.bind",
        "directories": "recipe.govern.execution._prepare_local_deployment_directories",
        "snapshot": "recipe.govern.execution.write_deployment_profile",
        "bootstrap": "recipe.govern.runtime.bootstrap.ensure_driver_paths",
    }
    monkeypatch.setattr(targets[failure], fail)
    with pytest.raises(RuntimeError, match="injected preparation failure"):
        prepare_govern(
            RunRequest(RECIPE_PATH, _deployment_for_workspace(tmp_path), run_id="failure"),
            environment={},
        )
    assert len(built) == 1 and closed == {id(built[0]): 1}


def test_governs_borrow_isolated_stores_and_execution_closes_each_once(tmp_path, monkeypatch):
    built, closed = track_stores(monkeypatch)
    recipe = derived_recipe()
    bootstrap = compile_execution_bootstrap(
        recipe, _deployment_for_workspace(tmp_path), environment={}, execution_id="borrowed"
    )
    adapter = GovernRuntimeAdapter(recipe, bootstrap, {})
    first, second = [
        adapter.prepare(f"govern.{name}", leaf, f"borrowed.{name}") for name, leaf in recipe.govern
    ]
    assert first.runtime_bootstrap.stores is not second.runtime_bootstrap.stores
    assert first.runtime_bootstrap.stores is bootstrap.stores[recipe.govern[0][0]]
    assert first.runtime_bootstrap.output_router is bootstrap.output_routers[recipe.govern[0][0]]
    for item in (first, second):
        assert not item.owns_stores
        item.close()
        item.close()
    assert len(built) == 2 and not closed
    bootstrap.close()
    bootstrap.close()
    assert closed == {id(store): 1 for store in built}


def test_prepared_components_cannot_execute_another_recipe(tmp_path):
    prepared = prepare_govern(
        RunRequest(RECIPE_PATH, _deployment_for_workspace(tmp_path), run_id="different"),
        environment={},
    )
    try:
        runtime = Runtime(
            components=prepared.components, runtime_bootstrap=prepared.runtime_bootstrap
        )
        with pytest.raises(ConfigurationError, match="prepared components belong to a different"):
            runtime.run(replace(prepared.recipe, name="another"), run_id=prepared.run_id)
    finally:
        runtime.close()
        prepared.close()


def test_execution_preserves_primary_failure_when_owned_store_close_fails(tmp_path, monkeypatch):
    prepared = prepare_govern(
        RunRequest(RECIPE_PATH, _deployment_for_workspace(tmp_path), run_id="cleanup-failure"),
        environment={},
    )
    stores = prepared.runtime_bootstrap.stores
    assert stores is not None
    close = StoreSet.close
    calls = []

    def fail_execution(*args, **kwargs):
        raise ValueError("primary execution failure")

    def fail_close(self, **kwargs):
        calls.append(self)
        raise RuntimeError("cleanup failure")

    monkeypatch.setattr(GovernSpec, "run", fail_execution)
    monkeypatch.setattr(StoreSet, "close", fail_close)
    try:
        with pytest.raises(ValueError, match="primary execution failure"):
            execute_govern(prepared)
        prepared.close()
        assert calls == [stores]
    finally:
        close(stores)


def test_execution_closes_all_borrowed_stores_when_one_close_fails(tmp_path, monkeypatch):
    built, closed = track_stores(monkeypatch)
    recipe = derived_recipe()
    bootstrap = compile_execution_bootstrap(
        recipe, _deployment_for_workspace(tmp_path), environment={}, execution_id="close-all"
    )
    close = StoreSet.close

    def fail_one_close(self, **kwargs):
        close(self, **kwargs)
        if self is built[-1]:
            raise RuntimeError("one StoreSet close failed")

    monkeypatch.setattr(StoreSet, "close", fail_one_close)
    with pytest.raises(RuntimeError, match="one StoreSet close failed"):
        bootstrap.close()
    bootstrap.close()
    assert len(built) == 2 and closed == {id(stores): 1 for stores in built}
