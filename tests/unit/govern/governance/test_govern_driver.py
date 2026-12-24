from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    PosixArtifactStore,
    ReceiptStorageProfile,
    StorageProfile,
    StorageProviderRegistry,
    StorageScope,
    StoreProfile,
    StoreSet,
)
from recipe.deployment import DeploymentProfile
from recipe.execution_bootstrap import ExecutionBootstrap
from recipe.govern.driver import GovernExecutionDriver, GovernRuntimeAdapter
from recipe.govern.governance.schema import GovernanceCounts
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages.writers import GovernanceCollectionWriteResult
from recipe.schema import Recipe
from recipe.stage_extensions import ExtensionSet


def _recipe() -> Recipe:
    return Recipe.from_dict(
        {
            "recipe": {"name": "demo", "schema_version": "1.0"},
            "govern": {
                "a": {
                    "reader": {"type": "lerobot", "paths": ["file:///data/a"]},
                    "pipeline": [],
                    "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
                }
            },
        }
    )


def test_govern_runtime_adapter_passes_full_leaf_and_private_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _recipe()
    leaf = recipe.govern[0][1]
    deployment = DeploymentProfile()
    registry = StorageProviderRegistry()

    class FakeBootstrap:
        storage_registry = registry
        stores = {"a": object()}
        output_routers = {"a": object()}
        extensions = ExtensionSet()

        def deployment_for_govern(self, name: str, full_recipe: Recipe) -> DeploymentProfile:
            assert name == "a" and full_recipe is recipe
            return deployment

    calls: list[object] = []

    def fake_run_request(request: object, **kwargs: object) -> object:
        calls.append((request, kwargs))
        return object()

    monkeypatch.setattr("recipe.govern.driver.prepare_govern", fake_run_request)
    adapter = GovernRuntimeAdapter(
        recipe, cast(ExecutionBootstrap, FakeBootstrap()), {}, exclusive_gpu=True
    )
    with pytest.raises(ConfigurationError, match="does not match"):
        adapter.prepare("govern.a", leaf.with_execution_settings(), "ex.a")
    assert adapter.prepare("govern.a", leaf, "ex.a") is not None
    request, kwargs = cast(tuple[object, dict[str, object]], calls[0])
    assert request.recipe is leaf  # type: ignore[attr-defined]
    assert request.run_id == "ex.a"  # type: ignore[attr-defined]
    assert request.exclusive_gpu is True  # type: ignore[attr-defined]
    assert kwargs["environment"] == {}
    assert kwargs["stores"] is adapter.bootstrap.stores["a"]
    assert kwargs["output_router"] is adapter.bootstrap.output_routers["a"]


def test_new_execution_recomputes_govern_and_commits_own_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _recipe()
    root = tmp_path / "receipts"
    root.mkdir()
    profile = StorageProfile(
        stores={
            "receipts": StoreProfile(
                provider="posix", root_uri=root.as_uri(), scope=StorageScope.CLUSTER_SHARED
            )
        },
        receipts=ReceiptStorageProfile("receipts"),
    )
    receipt_stores = StoreSet(
        {"receipts": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)},
        profile=profile,
    )

    class FakeBootstrap:
        storage_registry = StorageProviderRegistry()
        stores = {"a": receipt_stores}
        run_root = tmp_path

        def deployment_for_govern(self, name: str, full_recipe: Recipe) -> DeploymentProfile:
            return DeploymentProfile()

    calls: list[str] = []

    def fake_run(self: GovernRuntimeAdapter, prepared) -> object:
        calls.append(prepared.run_id)
        return SimpleNamespace(
            output=GovernanceCollectionWriteResult(()),
            execution=SimpleNamespace(outputs=()),
            annotations=(),
            incomplete_annotation_datasets=(),
        )

    monkeypatch.setattr(
        GovernRuntimeAdapter,
        "prepare",
        lambda self, module, leaf, run_id: SimpleNamespace(
            run_id=run_id,
            registry=create_builtin_registry(),
            close=lambda: None,
            components=SimpleNamespace(reader=object()),
            runtime_context=SimpleNamespace(layout=SimpleNamespace(directory=tmp_path)),
        ),
    )
    index = tmp_path / "inputs.jsonl"
    index.write_text("")
    monkeypatch.setattr(
        "recipe.govern.govern_artifacts.prepare_inputs",
        lambda *args, **kwargs: {"datasets": [], "index": index},
    )
    monkeypatch.setattr(GovernRuntimeAdapter, "run", fake_run)
    driver = GovernExecutionDriver(
        GovernRuntimeAdapter(recipe, cast(ExecutionBootstrap, FakeBootstrap()), {})
    )
    first = driver.execute("govern.a", recipe.govern[0][1], "ex.a")
    verifier = GovernExecutionDriver(replace(driver.adapter, execution_id="ex"))
    other_root = tmp_path / "other"
    other_root.mkdir()
    other_store = StoreSet(
        {"receipts": PosixArtifactStore(other_root, scope=StorageScope.CLUSTER_SHARED)},
        profile=profile,
    )
    monkeypatch.setattr(FakeBootstrap, "stores", {"other": other_store, "a": receipt_stores})
    verifier.verify(first, "govern.a")
    wrong_execution = GovernExecutionDriver(replace(driver.adapter, execution_id="other"))
    with pytest.raises(ConfigurationError, match="belongs to a different Execution"):
        wrong_execution.verify(first, "govern.a")
    verified = driver.verify(first, "govern.a")
    assert verified.counts is not None and verified.counts.total == 0
    assert verified.timing is None
    with pytest.raises(ConfigurationError, match="Episode counts differ"):
        driver.verify(replace(first, counts=GovernanceCounts(1, 0, 0)), "govern.a")
    with pytest.raises(ConfigurationError, match="not selected"):
        driver.verify(first, "govern.b")
    second = driver.execute("govern.a", recipe.govern[0][1], "new.a")
    driver.verify(second, "govern.a")
    assert not first.reused and not second.reused
    assert first.receipt_digest != second.receipt_digest
    assert calls == ["ex.a", "new.a"]
    assert not (root / "govern" / "compute").exists()
    assert not (root / "govern" / "requests").exists()


@pytest.mark.parametrize("training_requirement", ["none", "mix", "statistics"])
@pytest.mark.parametrize("publication", ["complete", "partial", "unpublished"])
def test_isolated_episode_failure_preserves_counts_and_training_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_requirement: str,
    publication: str,
) -> None:
    document = _recipe().to_dict()
    if training_requirement == "mix":
        document["mixes"] = {"base": {"sources": [{"use": "a"}]}}
    elif training_requirement == "statistics":
        document["govern"]["a"]["statistics"] = {
            "fields": {"action": {"components": [{"name": "x", "unit": "test_only"}]}}
        }
    recipe = Recipe.from_dict(document)
    counts = GovernanceCounts(active=1, filtered=0, failed=1)
    dataset = SimpleNamespace(
        source_dataset_uri="file:///data/a/accepted",
        counts=counts,
        published=publication != "unpublished",
        to_dict=lambda: {"counts": counts.to_dict(), "row_count": counts.total},
    )
    output = SimpleNamespace(
        datasets=(dataset,),
        dataset_reports=(),
        dataset_publications=(SimpleNamespace(dataset_status="partial"),)
        if publication == "partial"
        else (),
        catalogs=(),
        total_episodes=counts.total,
    )
    prepared = SimpleNamespace(
        run_id="ex.a",
        registry=create_builtin_registry(),
        close=lambda: None,
        components=SimpleNamespace(reader=object()),
        runtime_context=SimpleNamespace(layout=SimpleNamespace(directory=tmp_path)),
    )
    stores = SimpleNamespace(
        profile=SimpleNamespace(receipts=SimpleNamespace(store="receipts")),
        require=lambda name: object(),
    )
    bootstrap = SimpleNamespace(
        stores={"a": stores},
        deployment_for_govern=lambda *args: DeploymentProfile(),
    )
    monkeypatch.setattr(GovernRuntimeAdapter, "prepare", lambda *args: prepared)
    monkeypatch.setattr(
        GovernRuntimeAdapter,
        "run",
        lambda *args: SimpleNamespace(
            output=output,
            execution=SimpleNamespace(outputs=()),
            annotations=(),
            incomplete_annotation_datasets=(),
        ),
    )
    indexed_sources = []

    def prepare_inputs(*args, included_dataset_uris, **kwargs):
        indexed_sources.append(set(included_dataset_uris))
        return {}

    monkeypatch.setattr("recipe.govern.govern_artifacts.prepare_inputs", prepare_inputs)
    monkeypatch.setattr("recipe.govern.driver._output_artifacts", lambda *args: ())
    committed = []

    def commit(self, receipt):
        committed.append(receipt)
        return "committed-govern-receipt", None

    published = []
    training = {"complete": True, "episode_count": counts.total, "artifacts": []}

    def publish_training(inputs, result, *args, registry):
        assert registry is prepared.registry
        published.append(result)
        return training

    monkeypatch.setattr("recipe.govern.driver.GovernReceiptStore.commit", commit)
    monkeypatch.setattr("recipe.govern.govern_artifacts.publish_training_outputs", publish_training)
    driver = GovernExecutionDriver(
        GovernRuntimeAdapter(recipe, cast(ExecutionBootstrap, bootstrap), {})
    )
    if publication != "complete":
        with pytest.raises(ConfigurationError, match="publication is incomplete"):
            driver.execute("govern.a", recipe.govern[0][1], "ex.a")
        assert indexed_sources == committed == published == []
    else:
        result = driver.execute("govern.a", recipe.govern[0][1], "ex.a")
        assert result.receipt_digest == "committed-govern-receipt"
        assert committed[0]["coverage"] == counts.total
        assert committed[0]["datasets"][0]["counts"] == counts.to_dict()
        assert committed[0]["training"] == training
        assert indexed_sources == [{dataset.source_dataset_uri}]
        assert published == [output]
