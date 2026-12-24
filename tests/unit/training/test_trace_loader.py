from __future__ import annotations

import pickle

import numpy as np
import pytest

pytest.importorskip("torch")

from tests.training_loader_fixtures import make_loader_delivery
from tests.unit.training.test_trace import make_trace_delivery
from tests.unit.training.test_trace_normstats import add_statistics

from recipe.training.local_samples import LocalTrainingSamples
from recipe.training.prepare_evo import prepare_delivery
from recipe.training.torch_loader import TrainingDataset, build_dataloader


@pytest.mark.parametrize("workers", [0, 2])
def test_opt_in_trace_loader_order_spawn_and_close(tmp_path, workers):
    path, _, _ = make_trace_delivery(tmp_path)
    plain = TrainingDataset(path)
    dataset = TrainingDataset(path, include_trace=True)
    assert "trace" not in plain[0]
    cloned = pickle.loads(pickle.dumps(dataset))
    assert cloned.include_trace and cloned._reader is None
    indices = [8, 0, 3, 4, 9, 1, 0]
    loader = build_dataloader(
        cloned,
        sampler=indices,
        batch_size=3,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    )
    records = [record for batch in loader for record in batch]
    assert len(records) == len(indices)
    for index, record in zip(indices, records, strict=True):
        trace = record.pop("trace")
        assert record == plain[index]
        expected = dataset[index]["trace"]
        assert trace["terminal"] == expected["terminal"]
        np.testing.assert_array_equal(trace["uvz"], expected["uvz"])
        np.testing.assert_array_equal(trace["valid"], expected["valid"])
    for reader in (plain, dataset, cloned):
        reader.close()


def test_missing_labels_are_explicit(tmp_path):
    path, _ = make_loader_delivery(tmp_path)
    with pytest.raises(ValueError, match="trace is missing"):
        TrainingDataset(path, include_trace=True)


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_loader_exposes_normstats_from_prepared_trace_delivery(tmp_path, backend):
    _, original, artifacts = make_trace_delivery(tmp_path, backend=backend)
    delivery = add_statistics(original, artifacts)
    path = prepare_delivery(delivery, artifacts, tmp_path / "prepared")
    samples = LocalTrainingSamples(path)
    dataset = TrainingDataset(path, include_trace=True)
    try:
        assert dataset.normstats_paths_by_dataset == samples.normstats_paths_by_dataset
        assert dataset.normstats_by_dataset == samples.normstats_by_dataset
        assert "trace" in dataset[0]
    finally:
        samples.close()
        dataset.close()


@pytest.mark.parametrize("budget", [0, 16 * 1024**2])
def test_interleaved_reads_reuse_only_budgeted_footers(tmp_path, monkeypatch, budget):
    import pyarrow.parquet as pq

    from recipe.training import trace_reader

    path, _, _ = make_trace_delivery(tmp_path, shard_bytes=1)
    samples = LocalTrainingSamples(path)
    parquet_file = pq.ParquetFile
    metadata_reused = []

    def open_parquet(*args, **kwargs):
        metadata_reused.append(kwargs.get("metadata") is not None)
        return parquet_file(*args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", open_parquet)
    monkeypatch.setattr(trace_reader, "_FOOTER_BUDGET", budget)
    try:
        for i in (0, 1, 2, 0):
            assert samples.read_trace(i)["data_frame_index"] == i
            reader = samples._trace_reader
            assert len(reader.files) <= 2 and reader.footer_bytes <= budget
        assert reader.stops[0] == (1, 2, 3)
        assert metadata_reused == [False, False, False, bool(budget)]
    finally:
        samples.close()
    assert not reader.files and not reader.footers and not reader.stops
