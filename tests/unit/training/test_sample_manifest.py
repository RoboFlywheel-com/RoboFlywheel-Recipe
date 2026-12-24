from copy import deepcopy

import pytest

from recipe.training.sample_manifest import source_fingerprint, validate_sample_manifest


def test_fingerprint_uses_selected_files_but_frozen_source_info_totals():
    def job(dataset, episodes, frames):
        return {
            "row": {"dataset_id": dataset},
            "dataset": {"info": {"total_episodes": episodes, "total_frames": frames}},
        }

    jobs = [job("a", 100, 1000), job("a", 100, 1000), job("b", 10, 30)]
    assert source_fingerprint(iter(jobs)) == {
        "parquet_files": 3,
        "subsets": 2,
        "meta_total_episodes": 110,
        "meta_total_frames": 1030,
    }
    with pytest.raises(ValueError, match="changed"):
        source_fingerprint([job("a", 100, 1000), job("a", 101, 1000)])


@pytest.mark.parametrize(
    "field,value",
    [
        ("library_schema", 2),
        ("library_schema", True),
        ("curator_library_schema", 1),
        ("created_at", None),
        ("created_at", "2026-10-10T12:30:00"),
        ("created_at", "unknown"),
        ("library_digest", ""),
        ("fingerprint", "old-hash"),
        ("fingerprint", {"parquet_files": 100}),
    ],
)
def test_manifest_rejects_invalid_contract(field, value):
    manifest = {
        "library_schema": 1,
        "curator_library_schema": 2,
        "created_at": "2026-10-12T00:00:00+00:00",
        "library_digest": "encoding-id",
        "episode_count": 100,
        "frame_count": 27985,
        "fingerprint": {
            "parquet_files": 100,
            "subsets": 1,
            "meta_total_episodes": 100,
            "meta_total_frames": 27985,
        },
    }
    validate_sample_manifest(manifest)
    invalid = deepcopy(manifest)
    invalid[field] = value
    with pytest.raises(ValueError):
        validate_sample_manifest(invalid)
    for name in manifest["fingerprint"]:
        invalid = deepcopy(manifest)
        invalid["fingerprint"][name] = True
        with pytest.raises(ValueError):
            validate_sample_manifest(invalid)


def test_file_verification_uses_bounded_budget_and_propagates_failure(tmp_path, monkeypatch):
    import json
    from threading import Barrier, Lock

    import pyarrow as pa

    from recipe.common.storage import StorageScope, StoreSet
    from recipe.common.storage.artifacts import TrainingArtifacts
    from recipe.common.storage.config import TransferStorageProfile
    from recipe.common.storage.providers.posix import PosixArtifactStore
    from recipe.common.storage.transfer import TransferBudget
    from recipe.training.sample_library import _verified_file_rows

    store = PosixArtifactStore(tmp_path / "out", create=True, scope=StorageScope.CLUSTER_SHARED)
    budget = TransferBudget(TransferStorageProfile(max_transfer_workers=2))
    stores = StoreSet({"out": store}, transfer_budget=budget)
    artifacts = TrainingArtifacts(stores, "out", tmp_path / "scratch")
    refs = [artifacts.commit_json(f"file-{i}.bin", {"i": i}) for i in range(4)]
    catalog = artifacts.write_rows(
        "catalog",
        ({"name": str(i), "ref_json": json.dumps(r)} for i, r in enumerate(refs)),
        pa.schema([("name", pa.string()), ("ref_json", pa.string())]),
    )
    original = artifacts.verify
    barrier = Barrier(2)
    lock = Lock()
    active = peak = 0

    def parallel_verify(ref):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if ref["location"]["uri"].endswith(".bin"):
                barrier.wait(timeout=5)
            return original(ref)
        finally:
            with lock:
                active -= 1

    try:
        monkeypatch.setattr(artifacts, "verify", parallel_verify)
        result = list(_verified_file_rows({"file_catalog": catalog}, artifacts))
        assert [r["name"] for r, _ in result] == ["0", "1", "2", "3"]
        assert budget.snapshot().peak_pending_transfers <= 4
        assert peak == 2
        assert active == 0

        def failed_verify(ref):
            if ref["location"]["uri"].endswith("file-1.bin"):
                raise ValueError("injected content mismatch")
            return original(ref)

        monkeypatch.setattr(artifacts, "verify", failed_verify)
        with pytest.raises(ValueError, match="content mismatch"):
            list(_verified_file_rows({"file_catalog": catalog}, artifacts))
    finally:
        stores.close()
