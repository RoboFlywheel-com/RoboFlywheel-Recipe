from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from threading import Event, Timer
from typing import Any, BinaryIO

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import (
    ArtifactConflictError,
    ArtifactIdentity,
    ArtifactRef,
    ArtifactState,
    ByteRange,
    ObjectStat,
    OssArtifactStore,
    PosixArtifactStore,
    StorageLocation,
    StoragePreconditionFailedError,
    StorageRole,
    StorageScope,
    TransferBudget,
    TransferStorageProfile,
    download_frozen_artifact,
)


class _BudgetedReader(io.BytesIO):
    def __init__(self, payload: bytes, budget: TransferBudget) -> None:
        super().__init__(payload)
        self._permit = budget.request()
        self._permit.__enter__()

    def close(self) -> None:
        if not self.closed:
            self._permit.__exit__(None, None, None)
        super().close()


class _RangeTransport(FakeOssTransport):
    def open_object(
        self,
        *,
        bucket: str,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        reader = super().open_object(
            bucket=bucket,
            key=key,
            byte_range=byte_range,
            expected_version=expected_version,
        )
        payload = reader.read()
        reader.close()
        assert self.transfer_budget is not None
        return _BudgetedReader(self.transform(payload, byte_range), self.transfer_budget)

    def transform(self, payload: bytes, byte_range: ByteRange | None) -> bytes:
        return payload


class _ShortRangeTransport(_RangeTransport):
    def transform(self, payload: bytes, byte_range: ByteRange | None) -> bytes:
        return payload[:-1] if byte_range is not None else payload


class _OverRangeTransport(_RangeTransport):
    def transform(self, payload: bytes, byte_range: ByteRange | None) -> bytes:
        return payload + b"x" if byte_range is not None else payload


class _IgnoredRangeTransport(_RangeTransport):
    def open_object(
        self,
        *,
        bucket: str,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        return super().open_object(
            bucket=bucket,
            key=key,
            byte_range=None,
            expected_version=expected_version,
        )


class _FailingSecondSubmitBudget(TransferBudget):
    def __init__(self, profile: TransferStorageProfile) -> None:
        super().__init__(profile)
        self.first_finished = Event()
        self._allow_first_finish = Event()
        self._submit_count = 0

    def submit_task(
        self,
        operation: Callable[..., Any],
        /,
        *args: object,
        **kwargs: object,
    ) -> Future[Any]:
        self._submit_count += 1
        if self._submit_count == 2:
            timer = Timer(0.1, self._allow_first_finish.set)
            timer.start()
            raise RuntimeError("injected submit failure")

        def delayed_operation() -> Any:
            if not self._allow_first_finish.wait(timeout=2):
                raise TimeoutError("first transfer was not released")
            try:
                return operation(*args, **kwargs)
            finally:
                self.first_finished.set()

        return super().submit_task(delayed_operation)


class _ReplacingPosixStore(PosixArtifactStore):
    def __init__(self, root: Path, target: Path) -> None:
        super().__init__(root, scope=StorageScope.NODE_LOCAL)
        self._target = target
        self.replace_after_stat = False

    def stat(self, location: StorageLocation) -> ObjectStat:
        observed = super().stat(location)
        if self.replace_after_stat:
            replacement = self._target.with_name(f".{self._target.name}.replacement")
            replacement.write_bytes(b"abcdefghij")
            os.replace(replacement, self._target)
            self.replace_after_stat = False
        return observed


def _budget() -> TransferBudget:
    return TransferBudget(
        TransferStorageProfile(
            max_concurrent_requests=3,
            max_concurrent_upload_requests=1,
            max_transfer_workers=3,
            max_pending_transfers=3,
            multipart_download_threshold_bytes=4,
            download_part_size_bytes=3,
            max_download_parts_per_object=3,
            multipart_upload_threads=1,
        )
    )


def _published_ref(
    tmp_path: Path,
    *,
    transport: FakeOssTransport,
    payload: bytes = b"0123456789",
) -> tuple[OssArtifactStore, ArtifactRef]:
    store = OssArtifactStore("oss://download-bucket/root", transport=transport)
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    identity = ArtifactIdentity(
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    ref = store.commit_file(
        source,
        store.resolve("source.bin", role=StorageRole.ARTIFACT),
        identity,
    )
    return store, ref


def test_range_download_uses_frozen_version_and_reassembles_exact_bytes(tmp_path: Path) -> None:
    budget = _budget()
    transport = _RangeTransport(transfer_budget=budget)
    store, source_ref = _published_ref(tmp_path, transport=transport)
    target = tmp_path / "download.bin"

    download_frozen_artifact(source_ref, source_store=store, target_path=target)
    budget.close()

    assert target.read_bytes() == b"0123456789"
    assert target.stat().st_size == source_ref.size_bytes
    assert transport.opened_ranges == [ByteRange(0, 4), ByteRange(4, 8), ByteRange(8, 10)]
    snapshot = budget.snapshot()
    assert snapshot.submitted_transfers == 3
    assert snapshot.completed_transfers == 3
    assert snapshot.failed_transfers == 0
    assert snapshot.peak_active_requests <= 3


def test_submit_failure_waits_for_started_parts_before_cleaning_temp_files(
    tmp_path: Path,
) -> None:
    budget = _FailingSecondSubmitBudget(_budget().profile)
    transport = _RangeTransport(transfer_budget=budget)
    store, source_ref = _published_ref(tmp_path, transport=transport)
    target = tmp_path / "download.bin"

    with pytest.raises(RuntimeError, match="injected submit failure"):
        download_frozen_artifact(source_ref, source_store=store, target_path=target)

    assert budget.first_finished.is_set()
    budget.close()
    assert not target.exists()
    assert list(tmp_path.glob(".download.bin.parts-*")) == []


@pytest.mark.parametrize(
    "transport_type",
    [_ShortRangeTransport, _OverRangeTransport, _IgnoredRangeTransport],
)
def test_invalid_range_response_fails_without_promoting_target(
    tmp_path: Path,
    transport_type: type[_RangeTransport],
) -> None:
    budget = _budget()
    transport = transport_type(transfer_budget=budget)
    store, source_ref = _published_ref(tmp_path, transport=transport)
    target = tmp_path / "download.bin"

    with pytest.raises(ArtifactConflictError):
        download_frozen_artifact(source_ref, source_store=store, target_path=target)
    budget.close()

    assert not target.exists()
    assert list(tmp_path.glob(".download.bin.parts-*")) == []


def test_changed_version_is_rejected_before_download(tmp_path: Path) -> None:
    transport = FakeOssTransport()
    store, source_ref = _published_ref(tmp_path, transport=transport)
    replacement = tmp_path / "replacement.bin"
    replacement.write_bytes(b"abcdefghij")
    store.replace_file(
        replacement,
        source_ref.location,
        ArtifactIdentity(
            size_bytes=10,
            sha256=hashlib.sha256(b"abcdefghij").hexdigest(),
        ),
    )
    target = tmp_path / "download.bin"

    with pytest.raises(StoragePreconditionFailedError):
        download_frozen_artifact(source_ref, source_store=store, target_path=target)

    assert not target.exists()
    assert transport.opened_ranges == []


def test_posix_replacement_between_stat_and_open_is_rejected(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    source_path = source_root / "frozen.bin"
    source_path.write_bytes(b"0123456789")
    store = _ReplacingPosixStore(source_root, source_path)
    location = store.resolve("frozen.bin", role=StorageRole.ARTIFACT)
    observed = store.stat(location)
    source_ref = ArtifactRef(
        location=location,
        kind="dataset_metadata",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        sha256=hashlib.sha256(b"0123456789").hexdigest(),
        version=observed.version,
    )
    store.replace_after_stat = True
    target = tmp_path / "download.bin"
    target.write_bytes(b"stale-temporary")

    with pytest.raises(StoragePreconditionFailedError):
        download_frozen_artifact(source_ref, source_store=store, target_path=target)

    assert not target.exists()


@pytest.mark.parametrize(
    "key", ["datasets/file%3A%2F%2F%2Fdata/episode.parquet", "literal%2Fkey#?.bin"]
)
def test_object_resolve_preserves_literal_key_bytes(tmp_path: Path, key: str) -> None:
    from recipe.common.storage._io import compute_file_identity
    from recipe.common.storage.dataset import join_uri

    fake = FakeOssTransport()
    from recipe.common.storage.object import ObjectArtifactStore

    store = ObjectArtifactStore("oss://bucket/root", transport=fake)
    location = store.resolve(key, role=StorageRole.ARTIFACT)
    assert location.uri == join_uri(store.root_uri, key)
    payload = tmp_path / "source"
    payload.write_bytes(b"literal-key")
    ref = store.commit_file(payload, location, compute_file_identity(payload), kind="test")
    assert fake.objects[("bucket", f"root/{key}")].payload == b"literal-key"
    with store.open_reader(ref.location) as stream:
        assert stream.read() == b"literal-key"
