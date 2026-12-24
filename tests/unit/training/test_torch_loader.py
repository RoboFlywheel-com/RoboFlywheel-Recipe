from __future__ import annotations

import hashlib
import json
import multiprocessing
import pickle
import random
import sys
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from tests.training_loader_fixtures import make_loader_delivery
from torch.utils.data import DataLoader, DistributedSampler, WeightedRandomSampler

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.training.local_samples import LocalTrainingSamples
from recipe.training.torch_loader import TrainingDataset, build_dataloader, collate_records


@pytest.fixture(scope="module", params=[2, 3])
def delivery(tmp_path_factory, request):
    return make_loader_delivery(tmp_path_factory.mktemp(f"raw-v{request.param}"), request.param)[0]


def rng_state():
    return pickle.dumps((random.getstate(), np.random.get_state(), torch.get_rng_state().tolist()))


def tensor_collate(records):
    # Caller-defined representation deliberately differs from any model profile.
    return {
        "states": [torch.tensor(r["state"], dtype=torch.float64) for r in records],
        "media": [r["image_bytes"] for r in records],
        "views": [r["view_order"] for r in records],
    }


def value_digest(value):
    def plain(x):
        if isinstance(x, torch.Tensor):
            return {"dtype": str(x.dtype), "shape": list(x.shape), "values": x.tolist()}
        if isinstance(x, bytes):
            return {"bytes": x.hex()}
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        return x

    return hashlib.sha256(json.dumps(plain(value), sort_keys=True).encode()).hexdigest()


def test_raw_contract_metadata_and_pickle(delivery):
    dataset = TrainingDataset(delivery)
    reference = LocalTrainingSamples(delivery)
    before = rng_state()
    try:
        assert [s["source_id"] for s in dataset.sources] == ["z_first", "a_second"]
        assert dataset.bounds == (0, 4, 10)
        assert dataset.sources == reference.sources
        assert dataset.embodiment_map == reference.embodiment_map
        assert [dataset[i] for i in range(len(dataset))] == [reference[i] for i in range(10)]
        assert len(dataset[0]["state"]) == 1 and len(dataset[4]["state"]) == 2
        assert dataset[4]["view_order"] == ["observation.images.front", "side"]
        assert before == rng_state()
        dataset.sources[0]["stats_value"]["action"]["mean"][0] = -999
        dataset.embodiment_map.clear()
        assert dataset.sources == reference.sources
        copied = pickle.loads(pickle.dumps(dataset))
        assert copied._reader is None
        assert copied[4] == reference[4]
        copied.close()
        assert dataset[0] == reference[0]
        opened = dataset._reader
        dataset.close()
        assert opened._indexes == {}
        assert dataset[0] == reference[0]
        for index in (-1, 10):
            with pytest.raises(IndexError):
                dataset[index]
        with pytest.raises(TypeError):
            dataset[0.5]
    finally:
        dataset.close()
        reference.close()


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("collate", [collate_records, tensor_collate])
def test_native_reference_output_and_rng(delivery, workers, collate):
    if sys.platform == "darwin" and workers and collate is tensor_collate:
        pytest.skip(
            "native PyTorch multi-Tensor spawn teardown stalls on this macOS runtime; "
            "see training-dataloader.md acceptance limits"
        )
    indices = [9, 0, 4, 1, 4, 8, 3] * 3
    actual_dataset = TrainingDataset(delivery)
    # Read-only materialized oracle; worker test does not call the new Dataset for expected values.
    reference = LocalTrainingSamples(delivery)
    try:
        expected_dataset = [reference[i] for i in range(len(reference))]
    finally:
        reference.close()
    g1, g2 = torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)
    kwargs = dict(
        sampler=indices,
        batch_size=4,
        num_workers=workers,
        collate_fn=collate,
        multiprocessing_context="spawn" if workers else None,
        prefetch_factor=2 if workers else None,
    )
    expected = list(DataLoader(expected_dataset, generator=g1, **kwargs))
    actual = list(build_dataloader(actual_dataset, generator=g2, **kwargs))
    assert value_digest(actual) == value_digest(expected)
    assert torch.equal(g1.get_state(), g2.get_state())
    actual_dataset.close()


def test_caller_sampling_and_epoch(delivery):
    dataset = TrainingDataset(delivery)
    reference = LocalTrainingSamples(delivery)
    try:
        materialized = [reference[i] for i in range(len(reference))]
        # Explicit caller policy: zero first source, nonuniform second source; not SDK policy.
        weights = [0.0] * 4 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        g1, g2 = torch.Generator().manual_seed(19), torch.Generator().manual_seed(19)
        s1 = WeightedRandomSampler(weights, 41, replacement=True, generator=g1)
        s2 = WeightedRandomSampler(weights, 41, replacement=True, generator=g2)
        for _ in range(2):
            actual = list(build_dataloader(dataset, sampler=s1, generator=g1, batch_size=7))
            expected = list(
                DataLoader(
                    materialized, sampler=s2, generator=g2, batch_size=7, collate_fn=collate_records
                )
            )
            assert value_digest(actual) == value_digest(expected)
            assert all(r["dataset_key"] == "a_second" for b in actual for r in b)
            assert torch.equal(g1.get_state(), g2.get_state())
        for rank in (0, 1):
            caller = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=7)
            oracle = DistributedSampler(materialized, num_replicas=2, rank=rank, seed=7)
            for epoch in (0, 1):
                caller.set_epoch(epoch)
                oracle.set_epoch(epoch)
                actual = list(build_dataloader(dataset, sampler=caller, batch_size=3))
                assert [r for b in actual for r in b] == [materialized[i] for i in oracle]
    finally:
        dataset.close()
        reference.close()


@pytest.mark.parametrize("context", multiprocessing.get_all_start_methods())
def test_process_reader_isolation_and_persistent_lifecycle(delivery, context):
    if sys.platform == "darwin" and context == "forkserver":
        pytest.skip(
            "native forkserver interpreter teardown not qualified on macOS; "
            "see training-dataloader.md acceptance limits"
        )
    dataset = TrainingDataset(delivery)
    expected = dataset[0]  # Parent has an active mmap before fork/spawn.
    loader = build_dataloader(
        dataset,
        sampler=[0, 4, 1],
        batch_size=2,
        num_workers=2,
        multiprocessing_context=context,
        persistent_workers=True,
    )
    for _ in range(2):
        batches = list(loader)
        assert batches[0][0] == expected and len(batches[-1]) == 1
    iterator = iter(loader)
    assert next(iterator)[0] == expected  # Early exit, then release caller's loader ownership.
    del iterator, loader
    assert dataset[0] == expected
    dataset.close()


def test_validation_and_delivery_replacement(delivery, tmp_path):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(delivery.parents[2], root)
    path = root / delivery.relative_to(delivery.parents[2])
    dataset = TrainingDataset(path)
    opened = TrainingDataset(path)
    original_paths = opened.normstats_paths_by_dataset
    original_stats = opened.normstats_by_dataset
    original_record = opened[0]
    changed = json.loads(path.read_bytes())
    receipt = json.loads((root / changed["receipt"]["path"]).read_bytes())
    receipt["name"] = "training.replacement"
    receipt.pop("receipt_digest")
    receipt["receipt_digest"] = digest(receipt)
    data = canonical_bytes(receipt)
    sha = hashlib.sha256(data).hexdigest()
    (root / "objects" / sha).write_bytes(data)
    changed["receipt"] = {"path": "objects/" + sha, "sha256": sha, "size_bytes": len(data)}
    changed.pop("digest")
    changed["digest"] = digest(changed)
    path.write_text(json.dumps(changed))
    # Still a valid delivery, but a previously constructed Dataset pins its identity.
    assert opened[0] == original_record
    assert opened.normstats_by_dataset == original_stats
    assert opened.normstats_paths_by_dataset == original_paths
    opened.close()
    for attribute in ("normstats_paths_by_dataset", "normstats_by_dataset"):
        with pytest.raises(ValueError, match="delivery changed"):
            getattr(dataset, attribute)
    replacement = TrainingDataset(path)
    replacement.close()
    with pytest.raises(ValueError, match="delivery changed"):
        dataset[0]
    for kwargs in (
        {"prefetch_factor": 2},
        {"persistent_workers": True},
        {"multiprocessing_context": "spawn"},
    ):
        with pytest.raises(ValueError, match="require num_workers"):
            build_dataloader(dataset, sampler=[0], batch_size=2, **kwargs)
    with pytest.raises(ValueError, match="sampler must be explicit"):
        build_dataloader(dataset, sampler=None, batch_size=2)
    with pytest.raises(ValueError, match="collate_fn must be explicit"):
        build_dataloader(dataset, sampler=[0], batch_size=2, collate_fn=None)
    corrupted = deepcopy(changed)
    corrupted["digest"] = "bad"
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="manifest"):
        TrainingDataset(path)


@pytest.mark.parametrize("mutation", ["reverse", "duplicate"])
def test_local_delivery_rejects_changed_source_sequence(delivery, tmp_path, mutation):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(delivery.parents[2], root)
    path = root / delivery.relative_to(delivery.parents[2])
    value = json.loads(path.read_bytes())
    if mutation == "reverse":
        value["sources"].reverse()
    else:
        value["sources"][1] = deepcopy(value["sources"][0])
    value.pop("digest")
    value["digest"] = digest(value)
    path.write_text(json.dumps(value))
    # A self-consistent outer hash must not change global-index/source identity.
    for reader in (LocalTrainingSamples, TrainingDataset):
        with pytest.raises(ValueError, match="source order differs"):
            reader(path)


@pytest.mark.parametrize("failure", ["index", "coverage", "second_source"])
def test_failed_reader_construction_closes_mmaps(delivery, monkeypatch, failure):
    from recipe.training import local_samples

    opened = []
    original_load = local_samples.np.load
    original_manifest = local_samples.validate_sample_manifest
    manifest_calls = 0

    def track_load(*args, **kwargs):
        array = original_load(*args, **kwargs)
        opened.append(array._mmap)
        if failure == "index" and len(opened) == 1:
            array.dtype = np.uint8
        return array

    def check_manifest(value):
        nonlocal manifest_calls
        manifest_calls += 1
        if failure == "second_source" and manifest_calls == 2:
            raise ValueError("second source invalid")
        return original_manifest(value)

    def fail_coverage(*args):
        raise ValueError("coverage invalid")

    monkeypatch.setattr(local_samples.np, "load", track_load)
    monkeypatch.setattr(local_samples, "validate_sample_manifest", check_manifest)
    if failure == "coverage":
        monkeypatch.setattr(local_samples, "validate_statistics_coverage", fail_coverage)
    with pytest.raises(ValueError) as error:
        TrainingDataset(delivery)
    # Keep both arrays and traceback alive: GC must not be the cleanup protocol.
    assert error.value is not None
    closed = [mapping.closed for mapping in opened]
    assert closed and all(closed), closed


@pytest.mark.parametrize("mode", ["early", "error"])
@pytest.mark.parametrize("persistent", [False, True])
def test_raw_worker_release_and_process_exit(delivery, mode, persistent):
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.training_loader_lifecycle",
            str(delivery),
            mode,
            str(persistent).lower(),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "lifecycle passed" in result.stdout
