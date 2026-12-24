from __future__ import annotations

import hashlib
import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from tests.unit.training.test_samples import make_full_recipe

from recipe import run
from recipe.training.sample_consume import main as consume

pytestmark = pytest.mark.ray


@pytest.mark.parametrize("workspace", ["local", "shared"])
@pytest.mark.parametrize("reference", [None, "same_frame_state", "window_start_state"])
def test_samples_real_ray_consumption_and_no_ray_reuse(tmp_path, monkeypatch, reference, workspace):
    recipe, deployment, raw = make_full_recipe(tmp_path)
    deployment_raw = yaml.safe_load(deployment.read_text())
    deployment_raw["paths"].update(workspace=workspace, shared_root=str(tmp_path / "shared"))
    deployment.write_text(yaml.safe_dump(deployment_raw))
    horizon = 50 if reference else 5
    raw["training"]["train"]["action_horizon"] = horizon
    if reference:
        for binding in raw["training"]["train"]["bindings"].values():
            binding["action_delta"] = {
                "reference": reference,
                "action_indices": [0],
                "state_indices": [0],
            }
    raw["mixes"]["weighted"] = deepcopy(raw["mixes"]["full"])
    for s, w in zip(raw["mixes"]["weighted"]["sources"], (0.2, 0.8), strict=True):
        s["weight"] = w
    raw["training"]["weight_variant"] = {
        **deepcopy(raw["training"]["train"]),
        "use": "weighted",
    }
    recipe.write_text(yaml.safe_dump(raw))
    result = run(recipe, deployment, execution_id="sample-e2e")
    workspace_root = tmp_path / ("shared" if workspace == "shared" else "runs")
    errors = workspace_root / "executions/sample-e2e/errors.jsonl"
    assert result.status == "executed", errors.read_text() if errors.exists() else result
    checkpoints = list((tmp_path / "runs/checkpoints").glob("sample-" + "[0-9a-f]" * 64))
    assert len(checkpoints) == 2
    assert all((path / "checkpoint.mdb").is_file() for path in checkpoints)
    assert not (tmp_path / "shared/checkpoints").exists()
    assert not (workspace_root / "sample-checkpoints").exists()
    receipt = result.training["training.train"]["receipt_ref"]["location"]["uri"]
    report_path = tmp_path / "sample-report.json"
    assert (
        consume(
            [
                "--receipt",
                receipt,
                "--deployment",
                str(deployment),
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    report = json.loads(report_path.read_text())
    assert report["sample_count"] == 16
    assert report["verified"] and report["frame_count"] == 12
    assert sorted(
        result.modules[name] for name in ("training.train", "training.weight_variant")
    ) == [
        "executed",
        "reused",
    ]
    assert set(result.manifests) == {"mix.full", "mix.weighted"}
    deliveries = {
        name: json.loads(
            Path(ref["receipt_ref"]["location"]["uri"].removeprefix("file://")).read_text()
        )
        for name, ref in result.training.items()
    }
    assert len({d["mix_receipt_digest"] for d in deliveries.values()}) == 2
    assert [s["library"] for s in deliveries["training.train"]["sources"]] == [
        s["library"] for s in deliveries["training.weight_variant"]["sources"]
    ]
    assert [s["stats"] for s in deliveries["training.train"]["sources"]] == [
        s["stats"] for s in deliveries["training.weight_variant"]["sources"]
    ]
    from recipe.training import driver as training

    def forbidden(*args, **kwargs):
        pytest.fail("cache reuse started Ray/encoding")

    monkeypatch.setattr(training, "execute_sample_tasks", forbidden)
    resumed = run(recipe, deployment, execution_id="sample-e2e", modules=["training"])
    assert resumed.status == "executed"
    assert resumed.modules["training.train"] == "reused"
    assert resumed.training == result.training

    from recipe.common.storage import StorageFactory, create_default_storage_registry
    from recipe.common.storage.artifacts import TrainingArtifacts
    from recipe.deployment import load_deployment_profile
    from recipe.training.local_samples import LocalTrainingSamples
    from recipe.training.prepare_evo import prepare_delivery

    profile = load_deployment_profile(deployment)
    stores = StorageFactory(create_default_storage_registry()).build(profile.storage)
    try:
        artifacts = TrainingArtifacts(stores, "training", tmp_path / "prepare")
        local_path = prepare_delivery(
            deliveries["training.train"], artifacts, tmp_path / "evo-cache"
        )
        local = LocalTrainingSamples(local_path)
        item = local[0]
        assert set(item) == {
            "state",
            "action",
            "image_bytes",
            "prompt",
            "dataset_key",
            "view_order",
        }
        assert item["state"] == [0.0] and len(item["action"]) == horizon
        assert local.stats_by_dataset["arms"]["action"]["count"] == [
            12 if reference == "window_start_state" else 6
        ]
        expected = (
            [[0.0]] * horizon
            if reference == "same_frame_state"
            else [[float(min(i, 2))] for i in range(horizon)]
        )
        assert item["action"] == expected
        assert local_path == prepare_delivery(
            deliveries["training.train"], artifacts, tmp_path / "evo-cache"
        )
        from recipe.training.driver import validate_training_samples
        from recipe.training.sample_republish import republish_delivery

        if reference != "window_start_state":
            from tests.training_fixtures import v2_sample_library

            from recipe.common.core.contracts import digest
            from recipe.training.sample_consume import SampleLibraryReader

            old = deepcopy(deliveries["training.train"])
            old["sample_contract"] = 2
            old["identity"] = digest({"v2_fixture": old["identity"]})
            for source in old["sources"]:
                prefix = "v2/" + source["source_id"]
                v2 = v2_sample_library(artifacts, artifacts.read_json(source["library"]), prefix)
                source["library"] = artifacts.commit_json(prefix + "/receipt.json", v2)
                source["stats"] = v2["stats"]
                with SampleLibraryReader(source, artifacts) as reader:
                    assert reader.read_record(0)["action"] == expected
                    assert reader.stats["_meta"]["schema_version"] == 2
            old.pop("receipt_digest")
            old["receipt_digest"] = digest(old)
            validate_training_samples(old, artifacts)
            legacy_path = prepare_delivery(old, artifacts, tmp_path / "v2-cache")
            legacy_local = LocalTrainingSamples(legacy_path)
            try:
                assert legacy_local[0]["action"] == expected
            finally:
                legacy_local.close()
            mismatch = deepcopy(old)
            mismatch["sample_contract"] = 3
            mismatch.pop("receipt_digest")
            mismatch["receipt_digest"] = digest(mismatch)
            with pytest.raises(ValueError, match="contract differs"):
                validate_training_samples(mismatch, artifacts)

        mix_artifacts = TrainingArtifacts(stores, "manifests", tmp_path / "mix-read")
        mix_identity = (
            result.manifests["mix.full"]["location"]["uri"].split("/by-digest/")[1].split("/")[0]
        )
        mix_key = f"roboflywheel/manifests/by-digest/{mix_identity}/receipt.json"
        mix_ref = mix_artifacts.commit_json(mix_key, mix_artifacts.load_key(mix_key))
        revised = republish_delivery(
            artifacts,
            result.training["training.train"]["receipt_ref"],
            mix_ref,
        )
        validate_training_samples(artifacts.read_json(revised), artifacts)
        assert (
            republish_delivery(
                artifacts,
                result.training["training.train"]["receipt_ref"],
                mix_ref,
            )
            == revised
        )
        local.close()
        bad = local.root / local.sources[0]["file_refs"][0]["path"]
        bad.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="checksum"):
            LocalTrainingSamples(local_path)[0]
    finally:
        stores.close()


def test_zero_weight_source_with_and_without_selected_episodes(tmp_path):
    from recipe.common.storage import StorageFactory, create_default_storage_registry
    from recipe.common.storage.artifacts import TrainingArtifacts
    from recipe.deployment import load_deployment_profile
    from recipe.training.local_samples import LocalTrainingSamples
    from recipe.training.sample_republish import republish_delivery

    recipe, deployment, raw = make_full_recipe(tmp_path)
    raw["mixes"]["full"]["sources"][0]["weight"] = 0
    skipped = deepcopy(raw["mixes"]["full"])
    skipped["sources"][0]["frac"] = 0
    raw["mixes"]["skipped"] = skipped
    raw["training"]["skip"] = {**raw["training"]["train"], "use": "skipped"}
    recipe.write_text(yaml.safe_dump(raw))
    result = run(recipe, deployment, execution_id="empty-selection")
    assert result.status == "executed"
    profile = load_deployment_profile(deployment)
    stores = StorageFactory(create_default_storage_registry()).build(profile.storage)
    try:
        artifacts = TrainingArtifacts(stores, "training", tmp_path / "verify")
        full = artifacts.read_json(result.training["training.train"]["receipt_ref"])
        assert [s["source_id"] for s in full["sources"]] == ["arms", "mobile"]
        assert full["sources"][0]["weight"] == "0" and "empty_sources" not in full
        output = result.training["training.skip"]
        receipt = artifacts.read_json(output["receipt_ref"])
        assert receipt["sources"] == [full["sources"][1]]
        manifest = result.manifests["mix.skipped"]["location"]["uri"]
        mix_key = f"roboflywheel/manifests/by-digest/{Path(manifest).parent.name}/receipt.json"
        mix_artifacts = TrainingArtifacts(stores, "manifests", tmp_path / "mix")
        mix = mix_artifacts.load_key(mix_key)
        assert receipt["empty_sources"] == [
            {
                "source_id": "arms",
                "weight": "0",
                "episode_count": 0,
                "selection_digest": hashlib.sha256(b"").hexdigest(),
                "govern_digest": mix["sources"][0]["govern_digest"],
            }
        ]
        with closing(LocalTrainingSamples(output["consumer_delivery"]["manifest_path"])) as reader:
            assert reader.embodiment_map == {"arms": 0, "mobile": 1}
            assert set(reader.stats_by_dataset) == {"mobile"}
            assert len(reader) == 8 and all(reader[i]["dataset_key"] == "mobile" for i in range(8))
        revised = republish_delivery(
            artifacts, output["receipt_ref"], mix_artifacts.commit_json(mix_key, mix)
        )
        assert artifacts.read_json(revised)["empty_sources"] == receipt["empty_sources"]
    finally:
        stores.close()


def test_sample_only_requires_same_execution_mix(tmp_path):
    recipe, deployment, _ = make_full_recipe(tmp_path)
    result = run(recipe, deployment, execution_id="missing-mix", modules=["training"])
    assert result.status == "failed"
    error = (tmp_path / "runs/executions/missing-mix/errors.jsonl").read_text()
    assert "requires a Mix Receipt in this Execution" in error
    assert result.modules["govern.arms"] == "planned"


def test_completed_episodes_resume_without_ray_after_publication_interruption(
    tmp_path, monkeypatch
):
    from recipe.training import driver, sample_runtime

    recipe, deployment, _ = make_full_recipe(tmp_path)
    original = driver.finalize_library
    seen = []

    def stop_before_last_publication(*args, **kwargs):
        seen.append(args[5])
        if args[5] == "mobile":
            raise RuntimeError("Driver stopped before library publication")
        return original(*args, **kwargs)

    monkeypatch.setattr(driver, "finalize_library", stop_before_last_publication)
    failed = run(recipe, deployment, execution_id="p0-interrupted")
    assert failed.status == "failed" and seen == ["arms", "mobile"]
    monkeypatch.setattr(driver, "finalize_library", original)

    def no_ray(*args, **kwargs):
        pytest.fail("completed Episode recovery started Ray")

    monkeypatch.setattr(sample_runtime, "execute_sample_pipeline", no_ray)
    resumed = run(recipe, deployment, execution_id="p0-interrupted", modules=["training"])
    assert resumed.status == "executed"
    assert resumed.modules["training.train"] == "executed"
    receipt = resumed.training["training.train"]
    monkeypatch.setattr(driver.TrainingDriver, "_library", no_ray)
    reused = run(recipe, deployment, execution_id="p0-interrupted", modules=["training"])
    assert reused.status == "executed"
    assert reused.modules["training.train"] == "reused"
    assert reused.training["training.train"] == receipt
