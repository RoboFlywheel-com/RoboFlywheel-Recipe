from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import lmdb
import pytest

from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore, _deserialize_record
from recipe.govern.checkpoint import (
    CheckpointBatchLimitError,
    CheckpointCommitConflictError,
    CheckpointMapFullError,
    CheckpointRestorePayloadConflictError,
    CommittedArtifact,
    CompletionCommit,
    CompletionIdentity,
    CompletionLookup,
    CompletionRecord,
    encode_completion_record,
)


def _identity(seed: bytes = b"one") -> CompletionIdentity:
    return CompletionIdentity(
        hashlib.sha256(b"plan" + seed).digest(), hashlib.sha256(b"source" + seed).digest()
    )


def _record(
    episode_uid: str, *, size: int = 1, identity: CompletionIdentity | None = None
) -> CompletionRecord:
    return CompletionRecord(
        episode_uid=episode_uid,
        dataset_id="dataset_0123456789abcdef0123456789abcdef",
        artifacts=(CommittedArtifact("data/episode.parquet", size),),
        governance_row_digest=hashlib.sha256(f"governance:{size}".encode()).digest(),
        identity=identity or _identity(),
    )


def _commit(episode_uid: str, *, size: int = 1, marker: str = "one") -> CompletionCommit:
    record = _record(episode_uid, size=size)
    return CompletionCommit(
        episode_uid=record.episode_uid,
        dataset_id=record.dataset_id,
        artifacts=record.artifacts,
        governance_row_digest=record.governance_row_digest,
        restore_payload={"episode_uid": episode_uid, "marker": marker},
    )


def test_one_stable_database_per_run_survives_reopen(tmp_path: Path) -> None:
    with LmdbCompletionStore(tmp_path, run_id="run-1") as first:
        first.put_records([_record("episode-a")])
        path = first.path

    with LmdbCompletionStore(tmp_path, run_id="run-1") as reopened:
        assert reopened.path == path
        assert reopened.load_records() == (_record("episode-a"),)

    assert path == checkpoint_run_directory(tmp_path, run_id="run-1") / "checkpoint.mdb"


def test_different_runs_use_isolated_databases(tmp_path: Path) -> None:
    with LmdbCompletionStore(tmp_path, run_id="run-1") as first:
        first.put_records([_record("episode-a")])
    with LmdbCompletionStore(tmp_path, run_id="run-2") as second:
        assert second.load_records() == ()
        assert second.path != first.path


def test_record_replay_is_idempotent_but_conflict_is_not_overwritten(tmp_path: Path) -> None:
    first = _record("episode-a", size=1)
    conflicting = _record("episode-a", size=2)
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_records([first, first])
        with pytest.raises(CheckpointCommitConflictError, match="episode-a"):
            store.put_records([conflicting])
        assert store.load_records() == (first,)


def test_commit_and_restore_payload_are_atomic_and_gc_is_idempotent(tmp_path: Path) -> None:
    identity = _identity()
    commit = _commit("episode-a")
    expected = CompletionLookup(commit.bind(identity), commit.restore_payload)
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_commits([commit], identity=identity)
        assert store.lookup_many(["episode-a", "missing"], expected_identity=identity) == (
            expected,
            None,
        )
        assert store.restore_payload_count() == 1

        store.delete_restore_payloads(["episode-a", "episode-a", "missing"])
        assert store.lookup_many(["episode-a"]) == (CompletionLookup(expected.record, None),)
        assert store.restore_payload_count() == 0

        store.put_commits([commit], identity=identity)
        assert store.restore_payload_count() == 0


@pytest.mark.parametrize(
    "invalid",
    [b"bytes", {1: "non-string-key"}, (1, 2), float("nan")],
)
def test_owned_commit_store_revalidates_payload_before_commit(
    tmp_path: Path, invalid: object
) -> None:
    identity = _identity()
    valid = _commit("episode-a")
    invalid_commit = _commit("episode-b")
    invalid_commit.restore_payload["invalid"] = invalid

    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        with pytest.raises(ValueError, match="JSON-compatible"):
            store.put_owned_commits([valid, invalid_commit], identity=identity)
        assert store.load_records() == ()


def test_same_record_with_different_live_restore_payload_conflicts(tmp_path: Path) -> None:
    identity = _identity()
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_commits([_commit("episode-a", marker="one")], identity=identity)
        with pytest.raises(CheckpointRestorePayloadConflictError, match="episode-a"):
            store.put_commits([_commit("episode-a", marker="two")], identity=identity)


def test_commit_rejects_orphan_restore_payload(tmp_path: Path) -> None:
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        environment = store._require_open()
        with environment.begin(write=True) as transaction:
            transaction.put(b"episode-a", b"orphan", db=store._restore_database)

        with pytest.raises(ValueError, match="orphan checkpoint restore payload.*episode-a"):
            store.put_commits([_commit("episode-a")], identity=_identity())


def test_delete_records_removes_authoritative_and_transient_state(tmp_path: Path) -> None:
    identity = _identity()
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_commits([_commit("episode-a"), _commit("episode-b")], identity=identity)
        store.delete_records(uid for uid in ("episode-a", "episode-a", "missing"))
        assert store.load_records() == (_record("episode-b", identity=identity),)
        assert store.restore_payload_count() == 1


@pytest.mark.parametrize("method_name", ["delete_records", "delete_restore_payloads"])
def test_delete_map_full_reports_structured_capacity_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
) -> None:
    class _ReadTransaction:
        def __enter__(self) -> _ReadTransaction:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def stat(self, database: object) -> dict[str, int]:
            return {"entries": 2, "psize": 4_096}

    class _MapFullEnvironment:
        def begin(self, *, write: bool = False) -> _ReadTransaction:
            if write:
                raise lmdb.MapFullError("injected delete capacity failure")
            return _ReadTransaction()

        def info(self) -> dict[str, int]:
            return {"map_size": 1 << 20, "last_pgno": 255}

    environment = _MapFullEnvironment()
    monkeypatch.setattr(
        LmdbCompletionStore,
        "_require_open",
        lambda self: environment,
    )

    with LmdbCompletionStore(tmp_path, run_id="run-delete-map-full") as store:
        operation = getattr(store, method_name)
        with pytest.raises(CheckpointMapFullError) as captured:
            operation(["episode-a"])

    error = captured.value
    assert error.run_id == "run-delete-map-full"
    assert error.map_size == 1 << 20
    assert error.entries == 4
    assert error.batch_records == 1
    assert error.batch_bytes == len(b"episode-a")
    assert error.suggested_minimum_map_size >= 2 << 20


def test_batch_commit_map_full_is_atomic_and_reports_capacity(tmp_path: Path) -> None:
    identity = _identity()
    commits = []
    for index in range(100):
        commit = _commit(f"episode-{index}")
        commits.append(
            CompletionCommit(
                episode_uid=commit.episode_uid,
                dataset_id=commit.dataset_id,
                artifacts=commit.artifacts,
                governance_row_digest=commit.governance_row_digest,
                restore_payload={"blob": "x" * 8_192},
            )
        )

    with LmdbCompletionStore(tmp_path, run_id="run-map-full", map_size=128 * 1_024) as store:
        with pytest.raises(CheckpointMapFullError) as captured:
            store.put_commits(
                commits,
                identity=identity,
                max_records=len(commits),
                max_bytes=2_000_000,
            )

        error = captured.value
        assert error.run_id == "run-map-full"
        assert error.path == store.path
        assert error.map_size == store.map_size
        assert error.entries == 0
        assert error.batch_records == len(commits)
        assert error.batch_bytes > 800_000
        assert error.suggested_minimum_map_size >= error.map_size * 2
        assert store.load_records() == ()
        assert store.restore_payload_count() == 0

    restored_error = pickle.loads(pickle.dumps(error))
    assert isinstance(restored_error, CheckpointMapFullError)
    assert restored_error.run_id == error.run_id
    assert restored_error.suggested_minimum_map_size == error.suggested_minimum_map_size

    with LmdbCompletionStore(
        tmp_path,
        run_id="run-map-full",
        map_size=max(2 << 20, error.suggested_minimum_map_size),
    ) as resized:
        resized.put_commits(
            commits,
            identity=identity,
            max_records=len(commits),
            max_bytes=2_000_000,
        )
        assert len(resized.load_records()) == len(commits)


def test_lookup_many_preserves_order_and_enforces_identity(tmp_path: Path) -> None:
    identity = _identity()
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_commits([_commit("episode-a"), _commit("episode-b")], identity=identity)
        expected_a = CompletionLookup(
            _record("episode-a", identity=identity), _commit("episode-a").restore_payload
        )
        expected_b = CompletionLookup(
            _record("episode-b", identity=identity), _commit("episode-b").restore_payload
        )
        assert store.lookup_many(["episode-b", "missing", "episode-a", "episode-b"]) == (
            expected_b,
            None,
            expected_a,
            expected_b,
        )
        with pytest.raises(ValueError, match="current run"):
            store.lookup_many(["episode-a"], expected_identity=_identity(b"other"))


def test_lookup_many_enforces_record_response_and_key_limits(tmp_path: Path) -> None:
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_records([_record("episode-a"), _record("episode-b")])
        with pytest.raises(CheckpointBatchLimitError, match="max_records"):
            store.lookup_many(["episode-a", "episode-b"], max_records=1)
        with pytest.raises(ValueError, match="LMDB key limit"):
            store.lookup_many(["é" * 256])
        with pytest.raises(CheckpointBatchLimitError, match="max_response_bytes"):
            store.lookup_many(["episode-a"], max_response_bytes=4)


def test_lookup_stops_after_bounded_request(tmp_path: Path) -> None:
    consumed = 0

    def episode_uids():
        nonlocal consumed
        for index in range(1_000):
            consumed += 1
            yield f"episode-{index}"

    with (
        LmdbCompletionStore(tmp_path, run_id="run-1") as store,
        pytest.raises(CheckpointBatchLimitError, match="max_records"),
    ):
        store.lookup_many(episode_uids(), max_records=2)
    assert consumed == 3


def test_keyset_scan_is_sorted_and_bounded(tmp_path: Path) -> None:
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_records([_record("episode-c"), _record("episode-a"), _record("episode-b")])
        first = store.scan_completion_page(max_records=2)
        second = store.scan_completion_page(after_key=first.next_after_key, max_records=2)

    assert tuple(record.episode_uid for record in first.records) == ("episode-a", "episode-b")
    assert first.next_after_key == "episode-b"
    assert tuple(record.episode_uid for record in second.records) == ("episode-c",)
    assert second.next_after_key is None


def test_keyset_scan_enforces_byte_limit_and_resumes_after_last_returned_key(
    tmp_path: Path,
) -> None:
    first_record = _record("episode-a")
    first_record_bytes = len(first_record.episode_uid.encode("utf-8")) + len(
        encode_completion_record(first_record)
    )
    with LmdbCompletionStore(tmp_path, run_id="run-1") as store:
        store.put_records([first_record, _record("episode-b")])

        first = store.scan_completion_page(max_records=10, max_bytes=first_record_bytes)
        second = store.scan_completion_page(
            after_key=first.next_after_key, max_records=10, max_bytes=first_record_bytes
        )
        exhausted = store.scan_completion_page(
            after_key="episode-b", max_records=10, max_bytes=first_record_bytes
        )
        with pytest.raises(CheckpointBatchLimitError, match="max_bytes"):
            store.scan_completion_page(max_records=10, max_bytes=first_record_bytes - 1)

    assert tuple(record.episode_uid for record in first.records) == ("episode-a",)
    assert first.next_after_key == "episode-a"
    assert first.payload_bytes == first_record_bytes
    assert tuple(record.episode_uid for record in second.records) == ("episode-b",)
    assert second.next_after_key is None
    assert exhausted.records == ()
    assert exhausted.next_after_key is None
    assert exhausted.payload_bytes == 0


def test_deserialize_record_rejects_key_mismatch() -> None:
    payload = encode_completion_record(_record("episode-a"))
    with pytest.raises(ValueError, match="commit_digest"):
        _deserialize_record(b"episode-b", payload)


@pytest.mark.parametrize("episode_uid", ["a" * 512, "界" * 171])
def test_store_rejects_episode_uid_larger_than_lmdb_key_limit(
    tmp_path: Path, episode_uid: str
) -> None:
    with (
        LmdbCompletionStore(tmp_path, run_id="run-1") as store,
        pytest.raises(ValueError, match="511"),
    ):
        store.put_records([_record(episode_uid)])


def test_closed_store_rejects_access(tmp_path: Path) -> None:
    store = LmdbCompletionStore(tmp_path, run_id="run-1")
    store.close()
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.load_records()


def test_before_commit_checks_each_encoded_transaction_and_recovers_partial_write(tmp_path):
    from dataclasses import replace

    commits = [
        replace(_commit(uid), restore_payload={"values": [0.0] * 1000})
        for uid in ("first", "second")
    ]
    calls = []

    def ownership():
        calls.append(len(calls))
        if len(calls) == 2:
            raise RuntimeError("claim lost")

    with LmdbCompletionStore(tmp_path, run_id="fenced") as store:
        # JSON fits together, while MessagePack float64 values split the transactions.
        with pytest.raises(RuntimeError, match="claim lost"):
            store.put_commits(
                commits, identity=_identity(), max_bytes=10000, before_commit=ownership
            )
        found = store.lookup_many(("first", "second"), expected_identity=_identity())
        assert found[0].restore_payload == commits[0].restore_payload
        assert found[1] is None
    assert len(calls) == 2
    with LmdbCompletionStore(tmp_path, run_id="fenced") as reopened:
        reopened.put_commits(commits[1:], identity=_identity())
        found = reopened.lookup_many(("first", "second"), expected_identity=_identity())
        assert [item.restore_payload for item in found] == [c.restore_payload for c in commits]


def test_before_commit_empty_input_and_record_count_boundaries(tmp_path):
    calls = []
    with LmdbCompletionStore(tmp_path, run_id="fenced") as store:
        store.put_commits((), identity=_identity(), before_commit=lambda: calls.append(True))
        assert not calls
        store.put_commits(
            [_commit(str(i)) for i in range(5)],
            identity=_identity(),
            max_records=2,
            before_commit=lambda: calls.append(True),
        )
        assert len(calls) == 3
