from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from tests.unit.training.test_trace import fake_runtime, make_trace_delivery

from recipe.common.core.contracts import digest
from recipe.common.sorting import TrainingResources
from recipe.training.driver import TrainingDriver, validate_training_samples
from recipe.training.local_samples import LocalTrainingSamples
from recipe.training.prepare_evo import prepare_delivery
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.trace_normstats import (
    build_trace_statistics,
    combine_normstats,
    compute_trace_statistics,
    normstats_implementation,
)


def trace_row(uid, index, value, valid=True):
    rng = np.random.default_rng(index)
    return {
        "episode_uid": uid,
        "data_frame_index": index,
        "uvz": rng.normal(value, 0.1, (256, 50, 3)).astype(np.float32),
        "anchor_uvz": np.full((256, 3), 0.5, np.float32),
        "valid": np.full((256, 50), int(valid), np.uint8),
        "anchor_valid": np.ones(256, np.uint8),
    }


def test_exact_capped_population_and_episode_weighting(tmp_path):
    rows = [trace_row("long", i, 1) for i in range(16)]
    rows += [trace_row("short", 0, 4), trace_row("empty", 0, 9, False)]
    rows[0]["uvz"][0, 0] = np.nan
    rows[1]["anchor_valid"][0] = 0
    populations = []
    for episode in (rows[:16], rows[16:17]):
        values = []
        for r in episode:
            mask = r["valid"].astype(bool) & r["anchor_valid"][:, None].astype(bool)
            mask &= np.isfinite(r["uvz"]).all(-1)
            values.append((r["uvz"] - r["anchor_uvz"][:, None, :])[mask])
        a = np.concatenate(values)
        if len(a) > 200_000:
            a = a[np.random.default_rng(0).choice(len(a), 200_000, replace=False)]
        populations.append(a.astype(np.float64))
    all_values = np.concatenate(populations)
    result = compute_trace_statistics(iter(rows), scratch=tmp_path, resources=TrainingResources())
    assert result["counts"] == {
        "frames": 18,
        "episodes": 3,
        "empty_episodes": 1,
        "valid_displacements": 217549,
        "sampled": 212800,
    }
    for key, expected in {
        "mean": all_values.mean(0),
        "std": all_values.std(0),
        "min": all_values.min(0),
        "max": all_values.max(0),
        "q01": np.quantile(all_values, 0.01, axis=0),
        "q99": np.quantile(all_values, 0.99, axis=0),
    }.items():
        np.testing.assert_allclose(result["trace"][key], expected, rtol=2e-13, atol=1e-14)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("budget", [128, 1 << 20])
def test_binary_quantiles_match_exact_interpolation_across_merge_levels(tmp_path, budget):
    rows = [trace_row("short", 0, 2), trace_row("long", 0, 7)]
    for row in rows:
        row["valid"].fill(0)
        row["valid"].ravel()[:131] = 1
    expected = np.concatenate(
        [(r["uvz"] - r["anchor_uvz"][:, None, :])[r["valid"].astype(bool)] for r in rows]
    ).astype(np.float64)
    result = compute_trace_statistics(
        iter(rows),
        scratch=tmp_path,
        resources=TrainingResources(sort_budget_bytes=budget, merge_fan_in=2),
    )
    np.testing.assert_array_equal(
        [result["trace"]["q01"], result["trace"]["q99"]],
        np.quantile(expected, [0.01, 0.99], axis=0),
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "rows,match",
    [
        ([], "no valid"),
        ([trace_row("a", 0, 1, False)], "no valid"),
        ([trace_row("a", 1, 1)], "consecutive"),
    ],
)
def test_invalid_population_cleans_local_scratch(tmp_path, rows, match):
    with pytest.raises(ValueError, match=match):
        compute_trace_statistics(iter(rows), scratch=tmp_path, resources=TrainingResources())
    assert not list(tmp_path.iterdir())


def add_statistics(receipt, artifacts):
    value = deepcopy(receipt)
    value["trace_normstats"] = normstats_implementation()
    for source in value["sources"]:
        stats = build_trace_statistics(artifacts.read_json(source["trace"]), artifacts)
        source["trace_stats"] = stats
        source["normstats"] = artifacts.commit_json(
            f"combined/{source['source_id']}.json",
            combine_normstats(artifacts.read_json(source["stats"]), artifacts.read_json(stats)),
        )
    value.pop("receipt_digest")
    value["identity"] = digest(
        {"fixture": value["identity"], "normstats": value["trace_normstats"]}
    )
    value["receipt_digest"] = digest(value)
    return value


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_publication_recovery_prepare_and_stats_paths(tmp_path, monkeypatch, backend):
    import recipe.training.trace_normstats as stats_module

    legacy, original, artifacts = make_trace_delivery(tmp_path, backend=backend)
    before = deepcopy(original)
    old = LocalTrainingSamples(legacy)
    try:
        with pytest.raises(ValueError, match="legacy"):
            _ = old.normstats_paths_by_dataset
    finally:
        old.close()
    delivery = add_statistics(original, artifacts)
    validate_training_samples(delivery, artifacts)

    def forbidden(*args, **kwargs):
        pytest.fail("completed statistics were recomputed")

    monkeypatch.setattr(stats_module, "compute_trace_statistics", forbidden)
    for source in delivery["sources"]:
        assert (
            build_trace_statistics(artifacts.read_json(source["trace"]), artifacts)
            == source["trace_stats"]
        )
    local_path = prepare_delivery(delivery, artifacts, tmp_path / "prepared")
    samples = LocalTrainingSamples(local_path)
    try:
        assert len(samples.normstats_paths_by_dataset) == 2
        for key, path in samples.normstats_paths_by_dataset.items():
            assert path.is_absolute() and path.is_file()
            combined = json.loads(path.read_text())
            assert samples.normstats_by_dataset[key] == combined
            assert combined["trace"] and len(combined["trace"]["q01"]) == 3
            assert {
                k: v for k, v in combined.items() if k not in ("trace", "_trace_meta")
            } == samples.stats_by_dataset[key]
        assert len(samples[0]) == 6
        assert original == before
    finally:
        samples.close()
    assert prepare_delivery(delivery, artifacts, tmp_path / "prepared") == local_path
    damaged = deepcopy(delivery)
    del damaged["sources"][0]["normstats"]
    damaged.pop("receipt_digest")
    damaged["receipt_digest"] = digest(damaged)
    with pytest.raises(ValueError, match="normstats.*incomplete"):
        prepare_delivery(damaged, artifacts, tmp_path / "missing")
    assert not (tmp_path / "missing").exists()
    meta = json.loads(local_path.read_text())
    (local_path.parents[2] / meta["sources"][0]["normstats"]["path"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        LocalTrainingSamples(local_path)


def test_driver_automatically_builds_statistics_and_resumes(tmp_path, monkeypatch):
    import recipe.training.driver as driver_module
    import recipe.training.trace_normstats as stats_module
    import recipe.training.trace_runtime as runtime

    _, original, artifacts = make_trace_delivery(tmp_path)
    sources = {s["source_id"]: s for s in original["sources"]}
    empty = {
        "source_id": "absent",
        "episode_count": 0,
        "weight": "0",
        "selection_digest": hashlib.sha256(b"").hexdigest(),
        "govern_digest": digest("absent"),
    }
    original["config"]["bindings"]["absent"] = {
        **next(iter(original["config"]["bindings"].values())),
        "dataset_key": "absent",
    }
    mix = {
        "trainable": True,
        "sources": [empty, *({**s, "episode_count": 1} for s in original["sources"])],
        "kind": "fixture",
    }
    mix_doc = artifacts.commit_receipt("roboflywheel/manifests/by-digest/test/receipt.json", mix)
    mix_result = SimpleNamespace(mix_digest="test", receipt_digest=mix_doc["receipt_digest"])
    resource = SimpleNamespace(
        deployment=SimpleNamespace(thaw=lambda: SimpleNamespace(track4world=fake_runtime()))
    )
    driver = TrainingDriver(
        stores=artifacts.stores,
        route=SimpleNamespace(store="output", require_nas_mount=False, shard_size_mib=1),
        manifest_store="output",
        source_resources={key: resource for key in sources},
        checkpoint_root=tmp_path / "unused",
        checkpoint_map_size=2**25,
        resources=TrainingResources(),
        environment={},
    )
    from recipe.training.sample_library import FrozenJobs

    plans = {name: FrozenJobs(tmp_path / (name + ".jsonl"), "test", 1, 3) for name in sources}
    plans["absent"] = FrozenJobs(tmp_path / "absent.jsonl", empty["selection_digest"], 0, 0)
    monkeypatch.setattr(driver_module, "freeze_mix_jobs", lambda *_: plans)
    monkeypatch.setattr(driver_module, "validate_mix", lambda *_: None)

    def library(source, _spec, plan, *_args, **_kwargs):
        assert plan is plans[source["source_id"]]
        return sources[source["source_id"]]["library"], True

    def trace(_driver, source, *_args, frozen_jobs, **_kwargs):
        assert frozen_jobs is plans[source["source_id"]]
        return sources[source["source_id"]]["trace"], True

    monkeypatch.setattr(driver, "_library", library)
    monkeypatch.setattr(runtime, "build_trace_library", trace)
    spec = TrainingSampleSpec.from_dict(original["config"])
    compute = stats_module.compute_trace_statistics
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("statistics interrupted")
        return compute(*args, **kwargs)

    monkeypatch.setattr(stats_module, "compute_trace_statistics", interrupted)
    with pytest.raises(RuntimeError, match="statistics interrupted"):
        driver.execute("training.fixture", spec, mix_result)
    assert not list(
        (tmp_path / "store/roboflywheel/training_samples/deliveries").glob("*/receipt.json")
    )
    result = driver.execute("training.fixture", spec, mix_result)
    assert len(calls) == 3  # First source stats survived the interrupted second source.
    receipt = artifacts.read_json(result.artifact_ref)
    assert all("normstats" in s for s in receipt["sources"])
    assert receipt["empty_sources"] == [empty]
    assert [s["source_id"] for s in receipt["sources"]] == list(sources)
    assert receipt["trace_normstats"] == normstats_implementation()
    assert result.consumer_delivery
    consumer = LocalTrainingSamples(result.consumer_delivery["manifest_path"])
    try:
        assert set(consumer.normstats_paths_by_dataset) == set(sources)
    finally:
        consumer.close()
    resumed = driver.execute("training.fixture", spec, mix_result)
    assert resumed.reused and resumed.artifact_ref == result.artifact_ref and len(calls) == 3


def test_no_trace_keeps_existing_statistics(tmp_path):
    from tests.training_loader_fixtures import make_loader_delivery

    path, _ = make_loader_delivery(tmp_path)
    samples = LocalTrainingSamples(path)
    try:
        assert samples.normstats_by_dataset == samples.stats_by_dataset
    finally:
        samples.close()
