from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.govern.checkpoint.result_spool_v2 import (
    DEFAULT_RESULT_BUFFER_MAX_BYTES,
    DEFAULT_RESULT_RECORD_MAX_BYTES,
    DEFAULT_RESULT_SHARD_MAX_BYTES,
    ResultSpoolV2,
)


def _open(root: Path) -> ResultSpoolV2:
    return ResultSpoolV2(
        root,
        run_id="run-v2",
        source_fingerprint="source-v2",
        max_shard_bytes=1024,
        max_record_bytes=512,
        max_buffered_bytes=2048,
        max_wait_seconds=60,
    )


def test_production_default_budgets_open_and_read_only_needs_none(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    with ResultSpoolV2(
        root,
        run_id="run-v2",
        source_fingerprint="source-v2",
        max_shard_bytes=DEFAULT_RESULT_SHARD_MAX_BYTES,
        max_record_bytes=DEFAULT_RESULT_RECORD_MAX_BYTES,
        max_buffered_bytes=DEFAULT_RESULT_BUFFER_MAX_BYTES,
    ) as spool:
        assert spool.max_wait_seconds == 5
    with ResultSpoolV2.open_read_only(
        root, run_id="run-v2", source_fingerprint="source-v2"
    ) as readonly:
        assert readonly.receipt_count == 0
        with pytest.raises(DataInvariantError, match="cannot append to a read-only"):
            readonly.append(dataset_id="dataset", record={}, credentials={"uid": "digest"})
        with pytest.raises(DataInvariantError, match="cannot flush a read-only"):
            readonly.flush("dataset")
        with pytest.raises(DataInvariantError, match="cannot flush a read-only"):
            readonly.flush_due()
        with pytest.raises(DataInvariantError, match="cannot flush a read-only"):
            readonly.flush_all()
        with pytest.raises(DataInvariantError, match="cannot commit a read-only"):
            readonly.commit()


def test_default_spool_accepts_a_result_larger_than_16_mib(tmp_path: Path) -> None:
    with ResultSpoolV2(
        tmp_path / "spool",
        run_id="run-large",
        source_fingerprint="source-large",
        max_shard_bytes=DEFAULT_RESULT_SHARD_MAX_BYTES,
        max_record_bytes=DEFAULT_RESULT_RECORD_MAX_BYTES,
        max_buffered_bytes=DEFAULT_RESULT_BUFFER_MAX_BYTES,
        max_wait_seconds=60,
    ) as spool:
        assert spool.append(
            dataset_id="dataset",
            record={"payload": "x" * (16 * 1024 * 1024)},
            credentials={"uid-large": "c1"},
        )
        (receipt,) = spool.flush_all()
        assert receipt.byte_count > 16 * 1024 * 1024
        assert receipt.episode_count == 1


def test_late_result_receipt_is_durable_before_early_result(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    with _open(root) as spool:
        assert spool.append(
            dataset_id="dataset", record={"task": "late"}, credentials={"uid-late": "c2"}
        )
        receipt = spool.flush("dataset")
        assert receipt.episode_count == 1
        lookup = spool.lookup("uid-late")
        assert lookup is not None and lookup[0] == "c2"

    with _open(root) as resumed:
        assert [record[1] for record in resumed.iter_records()] == [{"task": "late"}]
        assert not resumed.append(
            dataset_id="dataset", record={"task": "late"}, credentials={"uid-late": "c2"}
        )
        assert resumed.append(
            dataset_id="dataset", record={"task": "early"}, credentials={"uid-early": "c1"}
        )
        resumed.commit()

    with _open(root) as committed:
        assert committed.is_committed
        assert [record[1]["task"] for record in committed.iter_records()] == ["late", "early"]


def test_receipt_tail_is_truncated_but_middle_corruption_fails(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    with _open(root) as spool:
        spool.append(dataset_id="dataset", record={"task": 1}, credentials={"uid-1": "c1"})
        spool.flush("dataset")
    receipts = root / "receipts.v2.jsonl"
    receipts.write_bytes(receipts.read_bytes() + b'{"index":')

    with _open(root) as resumed:
        assert len(resumed.receipts) == 1
    assert receipts.read_bytes().endswith(b"\n")

    receipts.write_bytes(b"not-json\n" + receipts.read_bytes())
    with pytest.raises(DataInvariantError, match="invalid result spool v2 JSON"):
        _open(root)


def test_conflicting_uid_and_corrupt_shard_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    with _open(root) as spool:
        spool.append(dataset_id="dataset", record={"task": 1}, credentials={"uid-1": "c1"})
        receipt = spool.flush("dataset")
        with pytest.raises(DataInvariantError, match="conflicting Episode UID"):
            spool.append(dataset_id="dataset", record={"task": 2}, credentials={"uid-1": "c2"})
    path = root / receipt.path
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(DataInvariantError, match="shard checksum"):
        _open(root)


def test_deferred_resume_indexes_during_first_verified_replay(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    with _open(root) as spool:
        spool.append(dataset_id="dataset", record={"task": 1}, credentials={"uid-1": "c1"})
        spool.flush_all()

    with ResultSpoolV2(
        root,
        run_id="run-v2",
        source_fingerprint="source-v2",
        max_shard_bytes=1024,
        max_record_bytes=512,
        max_buffered_bytes=2048,
        max_wait_seconds=60,
        defer_validation=True,
    ) as resumed:
        assert resumed.receipt_count == 1
        assert [raw for _, raw, _ in resumed.iter_records()] == [{"task": 1}]
        entry = resumed.lookup("uid-1")
        assert entry is not None and entry[0] == "c1" and entry[2] == 0

    shard = next((root / "shards").glob("*.jsonl"))
    shard.write_bytes(shard.read_bytes() + b"corrupt")
    with (
        ResultSpoolV2(
            root,
            run_id="run-v2",
            source_fingerprint="source-v2",
            max_shard_bytes=1024,
            max_record_bytes=512,
            max_buffered_bytes=2048,
            max_wait_seconds=60,
            defer_validation=True,
        ) as resumed,
        pytest.raises(DataInvariantError, match="shard checksum"),
    ):
        next(resumed.iter_records())


def test_batch_lookup_and_receipt_credentials_use_the_verified_index(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    with _open(root) as spool:
        spool.append(
            dataset_id="dataset",
            record={"task": 1},
            credentials={"uid-1": "c1", "uid-2": "c2"},
        )
        receipt = spool.flush("dataset")
        first = spool.lookup("uid-1")
        second = spool.lookup("uid-2")
        assert first is not None and second is not None
        assert spool.lookup_many(("uid-2", "missing", "uid-1")) == (
            second,
            None,
            first,
        )
        path = root / receipt.path
        path.write_bytes(path.read_bytes() + b"corrupt-after-verification")
        assert spool.receipt_credentials(receipt) == {"uid-1": "c1", "uid-2": "c2"}


def test_old_page_spool_is_rejected_before_v2_header(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    root.mkdir()
    (root / "manifest.json").write_text("{}")

    with pytest.raises(DataInvariantError, match="old page result spool"):
        _open(root)
    assert not (root / "header.v2.json").exists()
