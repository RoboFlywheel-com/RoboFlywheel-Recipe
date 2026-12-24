"""Two source Govern→Mix compilation and exact Manifest reuse."""

from __future__ import annotations

import json
from functools import wraps
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import (
    load_deployment_fixture,
    load_full_recipe_fixture,
    load_test_collection,
    make_video_quality_stage,
)

from recipe import run
from recipe.deployment import load_deployment_profile
from recipe.govern.driver import GovernRuntimeAdapter
from recipe.govern.registry import create_builtin_registry
from recipe.mix.mix import resolve_mix_source_uri

pytest.importorskip("ray")
pytestmark = pytest.mark.ray


@pytest.mark.usefixtures("example_stage_registry")
def test_full_recipe_mix_and_same_execution_mix_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    raw["paths"]["local_root"] = str(tmp_path / "workspace")
    raw["paths"]["worker_root"] = str(Path(str(tmp_path / "cache")).parent)
    stores = {
        "publication": raw["storage"]["publication"],
        "datasets": raw["storage"]["sources"][0],
    }
    dataset_root = load_test_collection().as_uri()
    stores["datasets"]["root_uri"] = dataset_root
    for name in ("publication",):
        stores[name]["root_uri"] = (tmp_path / name).as_uri()
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(raw), encoding="utf-8")
    recipe = Path(str(load_full_recipe_fixture()))

    first = run(recipe, deployment, execution_id="full")
    assert first.status == "executed"
    assert set(first.receipts) == {"govern.pusht", "govern.sample", "mix.pretrain_base"}
    manifest = next((tmp_path / "publication" / "manifests").glob("**/manifest.parquet"))
    receipt = json.loads(manifest.with_name("receipt.json").read_text(encoding="utf-8"))
    assert receipt["row_count"] == 208
    assert [source["weight"] for source in receipt["sources"]] == ["0.7", "0.3"]
    import pyarrow.parquet as parquet

    table = parquet.read_table(manifest)
    assert table.num_rows == 208
    assert table.column("source_ordinal").value_counts().to_pylist() == [
        {"values": 0, "counts": 206},
        {"values": 1, "counts": 2},
    ]
    for row in (
        table.select(
            [
                "source_ordinal",
                "dataset_ordinal",
                "episode_uid",
                "episode_key",
                "source_order",
                "data_path",
            ]
        )
        .slice(0, 1)
        .to_pylist()
    ):
        assert resolve_mix_source_uri(receipt, row).startswith("file://")

    def forbid_govern(*args: object, **kwargs: object) -> object:
        raise AssertionError("explicit Mix started Govern Runtime")

    monkeypatch.setattr(GovernRuntimeAdapter, "run", forbid_govern)
    for registration in create_builtin_registry().registrations():
        cls = registration.component

        @wraps(cls.__init__)
        def forbid_component(*args: object, **kwargs: object) -> None:
            raise AssertionError("Mix-only constructed a Govern component")

        monkeypatch.setattr(cls, "__init__", forbid_component)
    second = run(recipe, deployment, execution_id="full", modules=["mix.pretrain_base"])
    assert second.status == "executed"
    assert second.modules["mix.pretrain_base"] in {"executed", "reused"}
    assert second.receipts["mix.pretrain_base"] == first.receipts["mix.pretrain_base"]
    assert second.modules["govern.pusht"] == "executed"
    assert second.modules["govern.sample"] == "executed"

    completed = run(recipe, deployment, execution_id="full")
    assert completed.status == "executed"
    assert completed.receipts == first.receipts

    changed = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    changed["mixes"]["pretrain_base"]["sources"][0]["weight"] = 0.6
    changed["mixes"]["pretrain_base"]["sources"][1]["weight"] = 0.4
    changed_recipe = tmp_path / "changed-recipe.yaml"
    for govern in changed["govern"].values():
        govern["reader"]["paths"] = [
            str((load_test_collection() / Path(value).name).resolve())
            for value in govern["reader"]["paths"]
        ]
    changed_recipe.write_text(yaml.safe_dump(changed), encoding="utf-8")
    third = run(
        changed_recipe,
        deployment,
        execution_id="changed-weight",
        modules=["mix.pretrain_base"],
    )
    assert third.status == "failed"
    assert third.modules["mix.pretrain_base"] == "failed"


@pytest.mark.usefixtures("example_stage_registry")
def test_govern_first_then_append_small_mix_without_reexecuting_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.deployment_fixtures import deployment_document

    from recipe.loader import load_recipe

    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        yaml.safe_dump(
            deployment_document(tmp_path / "workspace", source=(load_test_collection()).as_uri())
        )
    )
    full = load_recipe(str(load_full_recipe_fixture())).to_dict()
    full.pop("mixes")
    producer = tmp_path / "govern.yaml"
    producer.write_text(yaml.safe_dump(full))
    first = run(producer, deployment, execution_id="append")
    assert first.status == "executed"
    root = tmp_path / "workspace/executions/append"
    preserved = {
        p: p.read_bytes() for p in [root / "recipe.yaml", *root.glob("modules/*/*/result.json")]
    }
    for digest in first.receipts.values():
        receipt_path = next((tmp_path / "workspace/publication/receipts").rglob(f"{digest}.json"))
        receipt = json.loads(receipt_path.read_text())
        assert receipt["training"]["complete"]
        assert receipt["training"]["statistics"] == []
        assert len(receipt["catalogs"]) == 1
        preserved[receipt_path] = receipt_path.read_bytes()

    def forbid_govern(*args, **kwargs):
        raise AssertionError("new Mix must not prepare or execute Govern")

    monkeypatch.setattr(GovernRuntimeAdapter, "prepare", forbid_govern)
    monkeypatch.setattr(GovernRuntimeAdapter, "run", forbid_govern)
    consumer = tmp_path / "mix.yaml"
    for name, weights in (("first", (0.7, 0.3)), ("second", (0.2, 0.8))):
        consumer.write_text(
            yaml.safe_dump(
                {
                    "recipe": full["recipe"],
                    "mixes": {
                        name: {
                            "sources": [
                                {"use": "pusht", "weight": weights[0]},
                                {"use": "sample", "weight": weights[1]},
                            ]
                        }
                    },
                }
            )
        )
        result = run(consumer, deployment, execution_id="append")
        assert result.status == "executed"
        assert set(result.receipts) == {f"mix.{name}"}
        assert set(result.modules) >= {"govern.pusht", "govern.sample", f"mix.{name}"}
    assert all(path.read_bytes() == value for path, value in preserved.items())


def test_new_training_name_reuses_identical_delivery_without_encoding_or_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.training.test_samples import make_full_recipe

    from recipe.mix.mix import MixCompiler
    from recipe.training.driver import TrainingDriver

    _, deployment, raw = make_full_recipe(tmp_path)
    deployment_raw = yaml.safe_load(deployment.read_text())
    deployment_raw["paths"]["local_root"] = str(tmp_path / "workspace")
    deployment.write_text(yaml.safe_dump(deployment_raw))
    producer = tmp_path / "govern.yaml"
    producer.write_text(yaml.safe_dump({"recipe": raw["recipe"], "govern": raw["govern"]}))
    assert run(producer, deployment, execution_id="alias").status == "executed"
    training = {**raw["training"]["train"], "use": "ratio20_80"}
    consumer = {
        "recipe": raw["recipe"],
        "mixes": {"ratio20_80": raw["mixes"]["full"]},
        "training": {"image64": training},
    }
    consumer["training"]["image64"]["image_size"] = 8
    consumer["training"]["image64"]["action_horizon"] = 3
    path = tmp_path / "consumer.yaml"
    path.write_text(yaml.safe_dump(consumer))
    first = run(path, deployment, execution_id="alias")
    assert first.status == "executed"
    original = tmp_path / "workspace/executions/alias/modules/training/image64/result.json"
    frozen = original.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("identical Delivery must reuse without upstream or Library execution")

    monkeypatch.setattr(GovernRuntimeAdapter, "prepare", forbidden)
    monkeypatch.setattr(MixCompiler, "execute", forbidden)
    monkeypatch.setattr(TrainingDriver, "_library", forbidden)
    consumer.pop("mixes")
    consumer["training"] = {"same_content": consumer["training"]["image64"]}
    path.write_text(yaml.safe_dump(consumer))
    second = run(path, deployment, execution_id="alias")
    assert second.status == "executed"
    assert second.receipts["training.same_content"] == first.receipts["training.image64"]
    assert second.modules["training.image64"] == first.modules["training.image64"]
    assert second.modules["training.same_content"] == "reused"
    assert original.read_bytes() == frozen

    # A successful formal Delivery cannot conceal corruption in the saved module pointer.
    saved_path = tmp_path / "workspace/executions/alias/modules/training/same_content/result.json"
    saved = saved_path.read_bytes()
    for field in ("artifact_ref", "training_sample_digest", "both"):
        damaged = json.loads(saved)
        if field in {"artifact_ref", "both"}:
            damaged["artifact_ref"]["location"]["uri"] += ".missing"
        if field in {"training_sample_digest", "both"}:
            damaged["training_sample_digest"] = "0" * 64
        saved_path.write_text(json.dumps(damaged))
        corrupt = saved_path.read_bytes()
        with monkeypatch.context() as rejected:
            rejected.setattr(TrainingDriver, "execute", forbidden)
            failed = run(path, deployment, execution_id="alias")
        assert failed.status == "failed"
        assert failed.modules["training.same_content"] == "failed"
        assert "training.same_content" not in failed.receipts
        assert saved_path.read_bytes() == corrupt
        saved_path.write_bytes(saved)
        assert run(path, deployment, execution_id="alias").status == "executed"
        assert saved_path.read_bytes() == saved


def test_pure_govern_preserves_episode_failures_and_commits_governance_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from urllib.parse import unquote, urlsplit

    import pyarrow.parquet as pq
    from tests.deployment_fixtures import deployment_document

    data = load_test_collection()
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        yaml.safe_dump(deployment_document(tmp_path / "workspace", source=data.as_uri()))
    )
    document = {
        "recipe": {"name": "isolated_episode", "schema_version": "1.0"},
        "govern": {
            "both": {
                "reader": {
                    "type": "lerobot",
                    "paths": [str(data / "lerobot_pusht"), str(data / "lerobot_sample_dataset")],
                },
                "pipeline": [
                    {
                        "video_quality": {
                            "streams": ["observation.image"],
                            "sample_frame_interval": 100000,
                        },
                        "outputs": {
                            "scores": [
                                "video_blur_score",
                                "video_exposure_score",
                                "video_low_contrast_score",
                                "video_frozen_frame_score",
                                "video_duplicate_frame_score",
                                "video_dropped_frame_score",
                                "video_corrupted_frame_score",
                                "video_multiview_sync_offset_seconds",
                            ],
                            "tags": [
                                "video_quality_evaluated",
                                "video_quality_passed",
                                "video_quality_failed",
                                "video_blur_detected",
                                "video_exposure_detected",
                                "video_low_contrast_detected",
                                "video_frozen_frame_detected",
                                "video_duplicate_frame_detected",
                                "video_dropped_frame_detected",
                                "video_corrupted_frame_detected",
                            ],
                            "attributes": [{"key": "video_quality_stream_count", "type": "int64"}],
                        },
                    }
                ],
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        },
    }
    config = tmp_path / "govern.yaml"
    config.write_text(yaml.safe_dump(document))
    result = run(config, deployment, execution_id="isolated")
    assert result.status == "executed"
    assert result.modules == {"govern.both": "executed"}
    digest = result.receipts["govern.both"]
    receipt_path = tmp_path / f"workspace/publication/receipts/govern/{digest}.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["coverage"] == 208
    assert receipt["training"]["complete"]
    assert receipt["training"]["episode_count"] == 208
    assert sum(item["counts"]["active"] for item in receipt["datasets"]) == 206
    assert sum(item["counts"]["failed"] for item in receipt["datasets"]) == 2
    states = []
    for dataset in receipt["datasets"]:
        uri = dataset["artifact_ref"]["location"]["uri"]
        states.extend(pq.read_table(Path(unquote(urlsplit(uri).path)))["episode_state"].to_pylist())
    assert states.count("active") == 206 and states.count("failed") == 2
    runtime = tmp_path / "workspace/runs/isolated.both/status.json"
    assert json.loads(runtime.read_text())["outcome"] in {
        "succeeded",
        "succeeded_with_cleanup_pending",
    }
    frozen = receipt_path.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("isolated Episode failures must not cause Govern to run again")

    monkeypatch.setattr(GovernRuntimeAdapter, "prepare", forbidden)
    monkeypatch.setattr(GovernRuntimeAdapter, "run", forbidden)
    assert run(config, deployment, execution_id="isolated").status == "executed"
    assert receipt_path.read_bytes() == frozen
    config.write_text(
        yaml.safe_dump(
            {"recipe": document["recipe"], "mixes": {"future": {"sources": [{"use": "both"}]}}}
        )
    )
    downstream = run(config, deployment, execution_id="isolated")
    assert downstream.status == "executed"
    assert downstream.modules["govern.both"] == "executed"
    assert downstream.modules["mix.future"] == "executed"
    manifest = next((tmp_path / "workspace/publication/manifests").glob("**/manifest.parquet"))
    assert pq.read_table(manifest).num_rows == 206
    assert receipt_path.read_bytes() == frozen


@pytest.mark.parametrize(
    "healthy,statistics,midstream",
    [(True, False, False), (True, True, False), (False, False, False), (True, False, True)],
)
def test_failed_episodes_are_excluded_from_mix_and_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: bool,
    statistics: bool,
    midstream: bool,
) -> None:
    from urllib.parse import unquote, urlsplit

    import pyarrow.parquet as pq
    from tests.lerobot_test_data import corrupt_middle_video_packet
    from tests.unit.training.test_samples import VIEW, make_full_recipe

    from recipe.training.sample_consume import main as consume

    config, deployment, document = make_full_recipe(tmp_path)
    quality = make_video_quality_stage(sample_frame_interval=1, streams=[VIEW])
    for ordinal, (name, govern) in enumerate(document["govern"].items()):
        govern["pipeline"] = [quality]
        govern.pop("materialization")
        if statistics:
            govern["statistics"] = {
                "fields": {"action": {"components": [{"name": "x", "unit": "test_only"}]}}
            }
        media = tmp_path / f"inputs/{name}/videos/chunk-000/{VIEW}"
        bad = media / "episode_000001.mp4"
        if midstream:
            corrupt_middle_video_packet(bad)
        elif ordinal == 0:
            bad.unlink()
        else:
            bad.write_bytes(b"corrupt video")
        if not healthy:
            (media / "episode_000000.mp4").unlink()
    for binding in document["training"]["train"]["bindings"].values():
        binding.update(state="observation.state", action="action")
    config.write_text(yaml.safe_dump(document))
    workspace = tmp_path / "runs"
    if healthy and not statistics:
        from unittest.mock import patch

        from recipe.executor.cluster import ClusterClient
        from recipe.govern.governance.receipt_store import GovernReceiptStore

        commit = GovernReceiptStore.commit

        def interrupted_commit(self, receipt):
            if receipt["module"] == "govern.arms":
                raise RuntimeError("injected interruption before Govern Receipt commit")
            return commit(self, receipt)

        with monkeypatch.context() as interrupted:
            interrupted.setattr(GovernReceiptStore, "commit", interrupted_commit)
            pending = run(config, deployment, execution_id="isolated")
        assert pending.status == "failed" and pending.modules["govern.arms"] == "failed"
        status = json.loads((workspace / "runs/isolated.arms/status.json").read_text())
        assert status["outcome"] in {"succeeded", "succeeded_with_cleanup_pending"}
        native_run = GovernRuntimeAdapter.run
        recovered = []

        def forbid_cluster(*args, **kwargs):
            raise AssertionError("finalized Govern must not start Ray or rerun operators")

        def reuse_finalized(self, prepared):
            recovered.append(prepared.run_id)
            with patch.object(ClusterClient, "start", forbid_cluster):
                return native_run(self, prepared)

        with monkeypatch.context() as resume:
            resume.setattr(GovernRuntimeAdapter, "run", reuse_finalized)
            result = run(config, deployment, execution_id="isolated")
        assert recovered == ["isolated.arms"]
    else:
        result = run(config, deployment, execution_id="isolated")
    errors = workspace / "executions/isolated/errors.jsonl"
    assert result.modules["govern.arms"] == result.modules["govern.mobile"] == "executed", (
        errors.read_text() if errors.exists() else result
    )
    active_uids, failed_uids = set(), set()
    preserved = {}
    for path in (workspace / "publication/receipts/govern").glob("*.json"):
        receipt = json.loads(path.read_text())
        assert receipt["coverage"] == receipt["training"]["episode_count"] == 2
        assert receipt["training"]["complete"]
        counts = receipt["datasets"][0]["counts"]
        assert counts == {"active": int(healthy), "filtered": 0, "failed": 2 - int(healthy)}
        assert bool(receipt["training"]["statistics"]) == statistics
        for dataset in receipt["datasets"]:
            path_from_ref = Path(unquote(urlsplit(dataset["artifact_ref"]["location"]["uri"]).path))
            for row in pq.read_table(path_from_ref).to_pylist():
                (active_uids if row["episode_state"] == "active" else failed_uids).add(
                    row["episode_uid"]
                )
                if midstream and row["episode_state"] == "failed":
                    assert "decode_error_packet_count=1" in row["error_message"]
                    assert row["video_quality_failed"] and not row["video_quality_passed"]
        descriptor_ref = receipt["training"]["data_descriptor"]
        descriptor = json.loads(
            Path(unquote(urlsplit(descriptor_ref["location"]["uri"]).path)).read_text()
        )
        indexed = [
            row
            for ref in descriptor["index"]
            for row in pq.read_table(
                Path(unquote(urlsplit(ref["location"]["uri"]).path))
            ).to_pylist()
        ]
        assert len(indexed) == 2
        preserved[path] = path.read_bytes()
    manifest = next((workspace / "publication/manifests").glob("**/manifest.parquet"))
    selected = pq.read_table(manifest)["episode_uid"].to_pylist()
    assert set(selected) == active_uids and not failed_uids.intersection(selected)
    assert len(active_uids) == 2 * int(healthy) and len(failed_uids) == 4 - len(active_uids)
    if not healthy:
        assert result.status == "failed"
        assert result.modules["mix.full"] == "executed"
        assert result.modules["training.train"] == "failed"
        assert "Manifest is not trainable" in errors.read_text()
        return
    assert result.status == "executed", errors.read_text() if errors.exists() else result
    consumption = tmp_path / "consumption.json"
    assert (
        consume(
            [
                "--receipt",
                result.training["training.train"]["receipt_ref"]["location"]["uri"],
                "--deployment",
                str(deployment),
                "--report",
                str(consumption),
            ]
        )
        == 0
    )
    readback = json.loads(consumption.read_text())
    assert readback["verified"] and readback["sample_count"] == 8 and readback["frame_count"] == 6

    def forbidden(*args, **kwargs):
        raise AssertionError("replay must reuse the committed Govern and Training results")

    from recipe.training.driver import TrainingDriver

    monkeypatch.setattr(GovernRuntimeAdapter, "prepare", forbidden)
    monkeypatch.setattr(GovernRuntimeAdapter, "run", forbidden)
    monkeypatch.setattr(TrainingDriver, "_library", forbidden)
    resumed = run(config, deployment, execution_id="isolated")
    assert resumed.status == "executed" and resumed.receipts == result.receipts
    assert all(path.read_bytes() == payload for path, payload in preserved.items())
