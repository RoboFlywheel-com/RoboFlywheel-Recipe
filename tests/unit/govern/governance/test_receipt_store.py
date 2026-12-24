from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    ArtifactIdentity,
    OssArtifactStore,
    PosixArtifactStore,
    ReceiptStorageProfile,
    StorageProfile,
    StorageRole,
    StorageScope,
    StoreProfile,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
)
from recipe.govern.governance.receipt_store import GovernReceiptStore


def _repository(root: Path) -> GovernReceiptStore:
    root.mkdir()
    profile = StorageProfile(
        stores={
            "receipts": StoreProfile(
                provider="posix", root_uri=root.as_uri(), scope=StorageScope.CLUSTER_SHARED
            )
        },
        receipts=ReceiptStorageProfile("receipts"),
    )
    return GovernReceiptStore(
        StoreSet(
            {"receipts": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)},
            profile=profile,
        )
    )


def _document() -> dict[str, object]:
    return {
        "schema_version": "govern-receipt/v2",
        "module": "govern.a",
        "run_id": "ex.a",
        "coverage": 0,
        "datasets": [],
        "catalogs": [],
        "dataset_publications": [],
        "annotations": [],
        "artifacts": [],
    }


def test_final_receipt_is_content_addressed_and_verified(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "receipts")
    document = _document()
    digest, ref = repository.commit(document)
    assert ref.location.uri.endswith(f"govern/{digest}.json")
    assert repository.load(digest) == document
    repository.verify(document)
    assert repository.commit(dict(reversed(tuple(document.items()))))[0] == digest
    assert not (tmp_path / "receipts/govern/requests").exists()
    path = tmp_path / "receipts/govern" / f"{digest}.json"
    path.write_text('{"tampered":true}', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="bytes differ"):
        repository.load(digest)


def test_final_receipt_rejects_invalid_run_and_incomplete_refs(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "receipts")
    old_schema = _document()
    old_schema["schema_version"] = "govern-receipt/v1"
    with pytest.raises(ConfigurationError, match="schema_version"):
        repository.commit(old_schema)
    invalid = _document()
    invalid["run_id"] = "other"
    with pytest.raises(ConfigurationError, match="run_id"):
        repository.commit(invalid)
    invalid = _document()
    invalid["coverage"] = 1
    with pytest.raises(ConfigurationError, match="coverage differs"):
        repository.verify(invalid)


def test_final_receipt_rejects_changed_output_bytes(tmp_path: Path) -> None:
    root = tmp_path / "receipts"
    repository = _repository(root)
    store = PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)
    source = tmp_path / "source.bin"
    source.write_bytes(b"original")
    target = store.resolve("artifacts/source.bin", role=StorageRole.ARTIFACT)
    ref = store.commit_file(
        source,
        target,
        ArtifactIdentity(len(b"original"), hashlib.sha256(b"original").hexdigest()),
    )
    document = _document()
    document["datasets"] = [
        {"row_count": 0, "artifact_ref": ref.to_dict(), "part_artifact_refs": []}
    ]
    document["artifacts"] = [ref.to_dict()]
    repository.verify(document)
    (root / "artifacts/source.bin").write_bytes(b"modified")
    with pytest.raises(ConfigurationError, match="content verification"):
        repository.verify(document)


def test_final_receipt_fake_oss_matches_posix(tmp_path: Path) -> None:
    document = _document()
    expected_digest, _ = _repository(tmp_path / "local").commit(document)
    root_uri = "oss://receipt-bucket/govern"
    profile = StorageProfile(
        stores={
            "receipts": StoreProfile(
                provider="aliyun_oss",
                root_uri=root_uri,
                scope=StorageScope.SERVICE_SHARED,
                options={"write_prefixes": ["govern"]},
            )
        },
        receipts=ReceiptStorageProfile("receipts"),
    )
    repository = GovernReceiptStore(
        StoreSet(
            {
                "receipts": OssArtifactStore(
                    root_uri, transport=FakeOssTransport(), write_prefixes=("govern",)
                )
            },
            profile=profile,
        )
    )
    digest, _ = repository.commit(document)
    assert digest == expected_digest
    assert repository.load(digest) == document
    repository.verify(document)


def test_final_receipt_supports_many_dataset_refs(tmp_path: Path) -> None:
    root = tmp_path / "receipts"
    repository = _repository(root)
    store = PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)
    source = tmp_path / "source.bin"
    source.write_bytes(b"output")
    ref = store.commit_file(
        source,
        store.resolve("artifacts/source.bin", role=StorageRole.ARTIFACT),
        ArtifactIdentity(len(b"output"), hashlib.sha256(b"output").hexdigest()),
    )
    document = _document()
    document["datasets"] = [
        {
            "dataset_id": f"dataset-{index:05d}",
            "row_count": 0,
            "artifact_ref": ref.to_dict(),
            "part_artifact_refs": [],
        }
        for index in range(4000)
    ]
    document["artifacts"] = [ref.to_dict()]
    assert len(json.dumps(document, separators=(",", ":")).encode()) > 1024 * 1024

    digest, _ = repository.commit(document)
    assert repository.load(digest) == document
    repository.verify(document)


def _parallel_receipt(tmp_path: Path, count: int) -> tuple[GovernReceiptStore, dict[str, object]]:
    repository = _repository(tmp_path / "receipts")
    budget = TransferBudget(TransferStorageProfile(max_transfer_workers=2, max_pending_transfers=2))
    repository._stores = replace(repository._stores, transfer_budget=budget)
    source = tmp_path / "source.bin"
    source.write_bytes(b"original")
    refs = [
        repository._store.commit_file(
            source,
            repository._store.resolve(f"artifacts/{index}.bin", role=StorageRole.ARTIFACT),
            ArtifactIdentity(8, hashlib.sha256(b"original").hexdigest()),
        ).to_dict()
        for index in range(count)
    ]
    document = _document()
    document["datasets"] = [
        {"row_count": 0, "artifact_ref": ref, "part_artifact_refs": []} for ref in refs
    ]
    document["artifacts"] = refs
    return repository, document


@pytest.mark.parametrize("read_payload", [False, True])
def test_receipt_checks_all_artifacts_with_bounded_parallelism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_payload: bool
) -> None:
    repository, document = _parallel_receipt(tmp_path, 6)
    stat = repository._store.stat
    barrier, lock = Barrier(2), Lock()
    active = peak = 0
    visited: list[str] = []

    def observed_stat(location):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            visited.append(location.uri)
        try:
            barrier.wait(timeout=10)
            return stat(location)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(repository._store, "stat", observed_stat)
    try:
        repository.verify(document, read_payload=read_payload)
        assert peak == 2
        assert len(visited) == len(set(visited)) == 6
    finally:
        repository._stores.close()


def test_receipt_failure_drains_started_checks_in_receipt_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, document = _parallel_receipt(tmp_path, 3)
    verify = repository._store.verify
    second_started, first_failed, release = Event(), Event(), Event()
    visited: list[str] = []
    (tmp_path / "receipts/artifacts/0.bin").write_bytes(b"modified")
    (tmp_path / "receipts/artifacts/1.bin").write_bytes(b"modified")

    def observed_verify(ref, *, level):
        visited.append(ref.location.uri)
        if ref.location.uri.endswith("0.bin"):
            assert second_started.wait(10)
            result = verify(ref, level=level)
            assert not result.valid
            first_failed.set()
            return result
        second_started.set()
        assert release.wait(10)
        return verify(ref, level=level)

    monkeypatch.setattr(repository._store, "verify", observed_verify)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(repository.verify, document)
            try:
                assert first_failed.wait(10)
                assert not future.done()
            finally:
                release.set()
            with pytest.raises(ConfigurationError, match="content verification: .*0.bin"):
                future.result(timeout=10)
        assert len(visited) == 2
    finally:
        release.set()
        repository._stores.close()


def test_receipt_refills_available_worker_while_another_check_is_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, document = _parallel_receipt(tmp_path, 4)
    verify = repository._verify_artifact
    second_started, third_started = Event(), Event()
    visited: list[str] = []

    def observed_verify(ref, *, read_payload):
        uri = ref["location"]["uri"]
        visited.append(uri)
        if uri.endswith("0.bin"):
            assert second_started.wait(10)
        elif uri.endswith("1.bin"):
            second_started.set()
            assert third_started.wait(10), "a free worker waited for the entire batch"
        elif uri.endswith("2.bin"):
            third_started.set()
        return verify(ref, read_payload=read_payload)

    monkeypatch.setattr(repository, "_verify_artifact", observed_verify)
    try:
        repository.verify(document, read_payload=False)
        assert len(visited) == len(set(visited)) == 4
    finally:
        third_started.set()
        repository._stores.close()


@pytest.mark.parametrize("read_payload", [False, True])
def test_receipt_refills_behind_slow_first_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_payload: bool
) -> None:
    repository, document = _parallel_receipt(tmp_path, 6)
    verify = repository._verify_artifact
    last_started = Event()
    visited: list[str] = []

    def observed(ref, *, read_payload):
        uri = ref["location"]["uri"]
        visited.append(uri)
        if uri.endswith("0.bin"):
            assert last_started.wait(10), "head-of-line check blocked the free worker"
        elif uri.endswith("5.bin"):
            last_started.set()
        return verify(ref, read_payload=read_payload)

    monkeypatch.setattr(repository, "_verify_artifact", observed)
    try:
        repository.verify(document, read_payload=read_payload)
        assert len(visited) == len(set(visited)) == 6
        assert repository._stores.transfer_budget.snapshot().peak_pending_transfers <= 2
    finally:
        last_started.set()
        repository._stores.close()


def test_receipt_later_failure_stops_refill_but_preserves_first_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, document = _parallel_receipt(tmp_path, 5)
    later_failed, release_first = Event(), Event()
    visited: list[str] = []

    def observed(ref, *, read_payload):
        uri = ref["location"]["uri"]
        visited.append(uri)
        if uri.endswith("0.bin"):
            assert release_first.wait(10)
            raise ConfigurationError("first reference failed late")
        later_failed.set()
        raise ConfigurationError("later reference failed early")

    monkeypatch.setattr(repository, "_verify_artifact", observed)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(repository.verify, document, read_payload=False)
            try:
                assert later_failed.wait(10)
                assert not future.done()
            finally:
                release_first.set()
            with pytest.raises(ConfigurationError, match="first reference failed late"):
                future.result(timeout=10)
        assert len(visited) == 2
        assert repository._stores.transfer_budget.snapshot().pending_transfers == 0
    finally:
        release_first.set()
        repository._stores.close()


@pytest.mark.parametrize("read_payload", [False, True])
def test_receipt_rechecks_objects_on_each_consumer_boundary(
    tmp_path: Path, read_payload: bool
) -> None:
    repository, document = _parallel_receipt(tmp_path, 4)
    try:
        repository.verify(document, read_payload=read_payload)
        (tmp_path / "receipts/artifacts/2.bin").write_bytes(b"changed after publication")
        with pytest.raises(ConfigurationError, match="ArtifactRef.*2.bin"):
            repository.verify(document, read_payload=read_payload)
    finally:
        repository._stores.close()
