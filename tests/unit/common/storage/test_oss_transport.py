from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import sleep
from types import SimpleNamespace

import pytest

from recipe.common.storage import (
    AliyunOss2Transport,
    ByteRange,
    InvalidStorageLocationError,
    OssArtifactStore,
    RetryableStorageError,
    StorageDeletionProhibitedError,
    StorageError,
    StorageNotFoundError,
    StoragePreconditionFailedError,
    StorageRole,
    StorageWriteProhibitedError,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
    UnsupportedStorageCapabilityError,
    VerificationLevel,
    VerificationStatus,
)
from recipe.common.storage._io import compute_file_identity


class _SdkError(Exception):
    def __init__(self, *, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(code)


class _FakeResult(io.BytesIO):
    def __init__(
        self,
        payload: bytes = b"",
        *,
        headers: dict[str, str] | None = None,
        status: int = 200,
    ) -> None:
        super().__init__(payload)
        self.content_length = len(payload)
        self.headers = headers or {}
        self.etag: str | None = self.headers.get("ETag", "etag")
        self.status = status


class _FakeBucket:
    bucket_name = "adapter-bucket"

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.last_headers: dict[str, str] = {}
        self.last_get_headers: dict[str, str] = {}
        self.multipart_payloads: dict[tuple[str, str], bytes] = {}
        self.aborted_uploads: list[tuple[str, str]] = []

    def head_object(self, key: str) -> _FakeResult:
        try:
            payload, headers = self.objects[key]
        except KeyError as error:
            raise _SdkError(status=404, code="NoSuchKey") from error
        return _FakeResult(payload, headers={**headers, "ETag": f"etag-{key}"})

    def get_object(
        self,
        key: str,
        *,
        byte_range: tuple[int, int] | None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResult:
        payload, _ = self.objects[key]
        etag = f"etag-{key}"
        self.last_get_headers = dict(headers or {})
        if self.last_get_headers.get("If-Match") not in (None, etag):
            raise _SdkError(status=412, code="PreconditionFailed")
        if byte_range is not None:
            start, end = byte_range
            ranged_payload = payload[start : end + 1]
            return _FakeResult(
                ranged_payload,
                headers={"Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": etag},
                status=206,
            )
        return _FakeResult(payload, headers={"ETag": etag})

    def list_objects(
        self,
        *,
        prefix: str,
        delimiter: str,
        marker: str,
        max_keys: int,
    ) -> SimpleNamespace:
        del marker, max_keys
        prefixes = {
            f"{prefix}{remainder.split(delimiter, maxsplit=1)[0]}{delimiter}"
            for key in self.objects
            if key.startswith(prefix) and delimiter in (remainder := key[len(prefix) :])
        }
        return SimpleNamespace(
            prefix_list=sorted(prefixes),
            is_truncated=False,
            next_marker="",
        )

    def put_object_from_file(
        self,
        key: str,
        local_path: str,
        *,
        headers: dict[str, str],
    ) -> _FakeResult:
        if headers.get("x-oss-forbid-overwrite") == "true" and key in self.objects:
            raise _SdkError(status=409, code="FileAlreadyExists")
        self.last_headers = dict(headers)
        self.objects[key] = (Path(local_path).read_bytes(), dict(headers))
        return _FakeResult(headers={"ETag": f"etag-{key}"})

    def put_object(
        self,
        key: str,
        payload: bytes,
        *,
        headers: dict[str, str],
    ) -> _FakeResult:
        self.last_headers = dict(headers)
        self.objects[key] = (payload, dict(headers))
        return _FakeResult(headers={"ETag": f"etag-{key}"})

    def copy_object(
        self,
        source_bucket: str,
        source_key: str,
        target_key: str,
        *,
        headers: dict[str, str],
    ) -> _FakeResult:
        assert source_bucket == self.bucket_name
        payload, _ = self.objects[source_key]
        self.objects[target_key] = (payload, dict(headers))
        return _FakeResult(headers={"ETag": f"etag-{target_key}"})

    def delete_object(self, key: str) -> None:
        self.objects.pop(key, None)

    def init_multipart_upload(self, key: str) -> SimpleNamespace:
        upload_id = f"upload-{len(self.multipart_payloads)}"
        self.multipart_payloads[(key, upload_id)] = b""
        return SimpleNamespace(upload_id=upload_id)

    def upload_part(
        self,
        key: str,
        upload_id: str,
        part_number: int,
        data: io.BytesIO,
    ) -> SimpleNamespace:
        assert part_number == 1
        self.multipart_payloads[(key, upload_id)] = data.read()
        return SimpleNamespace(etag=f"part-{part_number}")

    def complete_multipart_upload(
        self,
        key: str,
        upload_id: str,
        parts: list[object],
        *,
        headers: dict[str, str],
    ) -> SimpleNamespace:
        assert len(parts) == 1
        assert headers == {"x-oss-forbid-overwrite": "true"}
        if key in self.objects:
            raise _SdkError(status=409, code="FileAlreadyExists")
        payload = self.multipart_payloads.pop((key, upload_id))
        self.objects[key] = (payload, {})
        return SimpleNamespace(etag=f"etag-{key}")

    def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        self.multipart_payloads.pop((key, upload_id), None)
        self.aborted_uploads.append((key, upload_id))


def test_aliyun_adapter_prohibits_object_deletion() -> None:
    bucket = _FakeBucket()
    bucket.objects["original.bin"] = (b"original", {})
    transport = AliyunOss2Transport(bucket, sdk_module=SimpleNamespace())
    with pytest.raises(StorageDeletionProhibitedError, match="deletion is prohibited"):
        transport.delete_object(bucket="adapter-bucket", key="original.bin")
    assert bucket.objects["original.bin"][0] == b"original"


@pytest.mark.parametrize("prefixes", [("datasets", "collections"), ()])
def test_replay_has_no_exception_to_object_store_write_or_delete_policy(tmp_path, prefixes):
    bucket = _FakeBucket()
    store = OssArtifactStore(
        "oss://adapter-bucket/outputs",
        transport=AliyunOss2Transport(bucket, sdk_module=SimpleNamespace()),
        write_prefixes=prefixes,
    )
    source = tmp_path / "range.parquet"
    source.write_bytes(b"temporary range")
    location = store.resolve(
        f".checkpoint-replay/run/{'a' * 32}/ranges/part.parquet", role=StorageRole.GOVERNANCE
    )
    with pytest.raises(StorageWriteProhibitedError):
        store.commit_file(source, location, compute_file_identity(source), kind="replay_range")
    with pytest.raises(StorageDeletionProhibitedError):
        store.remove(location, reason="replay has no external temporary objects")
    assert not bucket.objects


def test_store_set_closes_transport_owned_fallback_budget() -> None:
    transport = AliyunOss2Transport(_FakeBucket(), sdk_module=SimpleNamespace())
    store = OssArtifactStore("oss://adapter-bucket/root", transport=transport)

    stores = StoreSet({"artifact": store})
    stores.close()
    stores.close()

    with (
        pytest.raises(RuntimeError, match="transfer budget is closed"),
        transport.transfer_budget.request(),
    ):
        pass


def test_transport_does_not_close_injected_shared_budget() -> None:
    budget = TransferBudget(TransferStorageProfile())
    transport = AliyunOss2Transport(
        _FakeBucket(),
        sdk_module=SimpleNamespace(),
        transfer_budget=budget,
    )

    transport.close()

    with budget.request():
        pass
    budget.close()


def test_aliyun_adapter_lists_only_immediate_common_prefixes() -> None:
    bucket = _FakeBucket()
    bucket.objects = {
        "root/group-b/dataset/file.bin": (b"b", {}),
        "root/group-a/file.bin": (b"a", {}),
        "root/root-file.bin": (b"root", {}),
        "outside/file.bin": (b"outside", {}),
    }
    transport = AliyunOss2Transport(bucket, sdk_module=SimpleNamespace())

    assert transport.list_common_prefixes(
        bucket="adapter-bucket",
        key_prefix="root/",
        delimiter="/",
    ) == ("root/group-a/", "root/group-b/")


def test_aliyun_adapter_keeps_sdk_headers_and_types_behind_transport(tmp_path: Path) -> None:
    bucket = _FakeBucket()
    sdk = SimpleNamespace(resumable_upload=lambda *args, **kwargs: None)
    transport = AliyunOss2Transport(bucket, sdk_module=sdk, conditional_replace=True)
    source = tmp_path / "source.bin"
    source.write_bytes(b"abcdef")

    etag = transport.upload_file(
        bucket="adapter-bucket",
        key="source.bin",
        local_path=source,
        metadata={"sha256": "a" * 64},
        forbid_overwrite=True,
    )
    head = transport.head_object(bucket="adapter-bucket", key="source.bin")
    with transport.open_object(
        bucket="adapter-bucket",
        key="source.bin",
        byte_range=ByteRange(1, 4),
    ) as stream:
        payload = stream.read()

    assert etag == "etag-source.bin"
    assert head.size_bytes == 6
    assert head.metadata["sha256"] == "a" * 64
    assert bucket.last_headers["x-oss-forbid-overwrite"] == "true"
    assert payload == b"bcd"

    snapshot = transport.transfer_budget.snapshot()
    assert snapshot.downloaded_bytes == 3
    assert snapshot.uploaded_bytes == 6


def test_aliyun_adapter_retries_reads_inside_shared_budget_and_records_statuses() -> None:
    class _ThrottledBucket(_FakeBucket):
        def __init__(self) -> None:
            super().__init__()
            self.head_attempts = 0

        def head_object(self, key: str) -> _FakeResult:
            self.head_attempts += 1
            if self.head_attempts < 3:
                raise _SdkError(status=429, code="SlowDown")
            return super().head_object(key)

    bucket = _ThrottledBucket()
    bucket.objects["metadata.json"] = (b"{}", {})
    budget = TransferBudget(TransferStorageProfile())
    transport = AliyunOss2Transport(
        bucket,
        sdk_module=SimpleNamespace(),
        transfer_budget=budget,
    )

    assert transport.head_object(bucket="adapter-bucket", key="metadata.json").size_bytes == 2
    snapshot = budget.snapshot()
    assert snapshot.request_attempts == 3
    assert snapshot.retry_attempts == 2
    assert snapshot.throttled_responses == 2


def test_aliyun_adapter_retries_upload_attempts_inside_shared_upload_budget() -> None:
    class _ThrottledBucket(_FakeBucket):
        def __init__(self) -> None:
            super().__init__()
            self.put_attempts = 0

        def put_object(
            self,
            key: str,
            payload: bytes,
            *,
            headers: dict[str, str],
        ) -> _FakeResult:
            self.put_attempts += 1
            if self.put_attempts < 3:
                raise _SdkError(status=429, code="SlowDown")
            return super().put_object(key, payload, headers=headers)

    bucket = _ThrottledBucket()
    budget = TransferBudget(TransferStorageProfile())
    transport = AliyunOss2Transport(
        bucket,
        sdk_module=SimpleNamespace(),
        transfer_budget=budget,
    )

    assert (
        transport.put_bytes(
            bucket="adapter-bucket",
            key="result.bin",
            payload=b"result",
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
        == "etag-result.bin"
    )
    snapshot = budget.snapshot()
    assert bucket.put_attempts == 3
    assert snapshot.request_attempts == 3
    assert snapshot.upload_request_attempts == 3
    assert snapshot.retry_attempts == 2
    assert snapshot.throttled_responses == 2
    assert snapshot.uploaded_bytes == 6


def test_aliyun_adapter_confirms_ambiguous_upload_before_retrying(
    tmp_path: Path,
) -> None:
    class _AmbiguousSuccessBucket(_FakeBucket):
        def __init__(self) -> None:
            super().__init__()
            self.put_attempts = 0

        def put_object_from_file(
            self,
            key: str,
            local_path: str,
            *,
            headers: dict[str, str],
        ) -> _FakeResult:
            self.put_attempts += 1
            result = super().put_object_from_file(key, local_path, headers=headers)
            if self.put_attempts == 1:
                raise TimeoutError("response lost after OSS accepted the object")
            return result

    bucket = _AmbiguousSuccessBucket()
    budget = TransferBudget(TransferStorageProfile())
    transport = AliyunOss2Transport(
        bucket,
        sdk_module=SimpleNamespace(),
        transfer_budget=budget,
    )
    source = tmp_path / "source.bin"
    source.write_bytes(b"uploaded-once")
    identity = compute_file_identity(source)

    etag = transport.upload_file(
        bucket="adapter-bucket",
        key="source.bin",
        local_path=source,
        metadata={"sha256": identity.sha256},
        forbid_overwrite=False,
    )

    assert etag == "etag-source.bin"
    assert bucket.put_attempts == 1
    assert budget.snapshot().retry_attempts == 0


def test_aliyun_adapter_uses_if_match_and_rejects_stale_version() -> None:
    bucket = _FakeBucket()
    bucket.objects["frozen.bin"] = (b"payload", {})
    transport = AliyunOss2Transport(bucket, sdk_module=SimpleNamespace())

    with transport.open_object(
        bucket="adapter-bucket",
        key="frozen.bin",
        byte_range=None,
        expected_version="etag-frozen.bin",
    ) as stream:
        assert stream.read() == b"payload"
    assert bucket.last_get_headers == {"If-Match": "etag-frozen.bin"}

    with pytest.raises(StoragePreconditionFailedError):
        transport.open_object(
            bucket="adapter-bucket",
            key="frozen.bin",
            byte_range=None,
            expected_version="stale-etag",
        )


@pytest.mark.parametrize(
    ("status", "content_range"),
    [(200, None), (206, "bytes 0-2/7"), (206, "bytes 1-3/3")],
)
def test_aliyun_adapter_rejects_ignored_or_incorrect_ranges(
    status: int,
    content_range: str | None,
) -> None:
    class InvalidRangeBucket(_FakeBucket):
        def get_object(
            self,
            key: str,
            *,
            byte_range: tuple[int, int] | None,
            headers: dict[str, str] | None = None,
        ) -> _FakeResult:
            del byte_range, headers
            response_headers = {"ETag": f"etag-{key}"}
            if content_range is not None:
                response_headers["Content-Range"] = content_range
            return _FakeResult(b"pay", headers=response_headers, status=status)

    bucket = InvalidRangeBucket()
    bucket.objects["range.bin"] = (b"payload", {})
    transport = AliyunOss2Transport(bucket, sdk_module=SimpleNamespace())

    with pytest.raises(StorageError):
        transport.open_object(
            bucket="adapter-bucket",
            key="range.bin",
            byte_range=ByteRange(1, 4),
            expected_version="etag-range.bin",
        )


def test_aliyun_adapter_normalizes_not_found_and_precondition_errors(tmp_path: Path) -> None:
    bucket = _FakeBucket()
    sdk = SimpleNamespace(resumable_upload=lambda *args, **kwargs: None)
    transport = AliyunOss2Transport(bucket, sdk_module=sdk)

    with pytest.raises(StorageNotFoundError):
        transport.head_object(bucket="adapter-bucket", key="missing")

    source = tmp_path / "source.bin"
    source.write_bytes(b"first")
    transport.upload_file(
        bucket="adapter-bucket",
        key="same.bin",
        local_path=source,
        metadata={},
        forbid_overwrite=True,
    )
    with pytest.raises(StoragePreconditionFailedError):
        transport.upload_file(
            bucket="adapter-bucket",
            key="same.bin",
            local_path=source,
            metadata={},
            forbid_overwrite=True,
        )


def test_aliyun_adapter_multipart_probe_completes_and_aborts() -> None:
    bucket = _FakeBucket()
    sdk = SimpleNamespace(
        models=SimpleNamespace(
            PartInfo=lambda part_number, etag, size: SimpleNamespace(
                part_number=part_number, etag=etag, size=size
            )
        ),
        resumable_upload=lambda *args, **kwargs: None,
    )
    transport = AliyunOss2Transport(bucket, sdk_module=sdk)

    transport.probe_multipart(
        bucket="adapter-bucket",
        key="multipart.bin",
        payload=b"multipart-payload",
    )

    assert bucket.objects["multipart.bin"][0] == b"multipart-payload"
    assert bucket.aborted_uploads == [("multipart.bin.abort", "upload-0")]


@pytest.mark.parametrize("status", [-1, -2, -3])
def test_aliyun_adapter_normalizes_sdk_client_statuses_as_retryable(status: int) -> None:
    class _FailingBucket(_FakeBucket):
        def head_object(self, key: str) -> _FakeResult:
            raise _SdkError(status=status, code="ClientError")

    transport = AliyunOss2Transport(
        _FailingBucket(),
        sdk_module=SimpleNamespace(resumable_upload=lambda *args, **kwargs: None),
    )

    with pytest.raises(RetryableStorageError):
        transport.head_object(bucket="adapter-bucket", key="network-failure")


def test_aliyun_adapter_normalizes_sdk_client_error_type_without_status() -> None:
    class _ClientError(Exception):
        pass

    class _FailingBucket(_FakeBucket):
        def head_object(self, key: str) -> _FakeResult:
            raise _ClientError("TLS handshake failed")

    sdk = SimpleNamespace(
        exceptions=SimpleNamespace(ClientError=_ClientError),
        resumable_upload=lambda *args, **kwargs: None,
    )
    transport = AliyunOss2Transport(_FailingBucket(), sdk_module=sdk)

    with pytest.raises(RetryableStorageError):
        transport.head_object(bucket="adapter-bucket", key="network-failure")


def test_aliyun_adapter_rejects_head_without_etag() -> None:
    class _MissingEtagBucket(_FakeBucket):
        def head_object(self, key: str) -> _FakeResult:
            result = _FakeResult(b"payload", headers={})
            result.etag = None
            return result

    transport = AliyunOss2Transport(
        _MissingEtagBucket(),
        sdk_module=SimpleNamespace(resumable_upload=lambda *args, **kwargs: None),
    )

    with pytest.raises(StorageError, match="returned no ETag"):
        transport.head_object(bucket="adapter-bucket", key="missing-etag")


def test_aliyun_adapter_requires_explicit_worker_checkpoint_root_for_resumable_upload(
    tmp_path: Path,
) -> None:
    source = tmp_path / "large.bin"
    source.write_bytes(b"large-enough")
    transport = AliyunOss2Transport(
        _FakeBucket(),
        sdk_module=SimpleNamespace(resumable_upload=lambda *args, **kwargs: None),
        multipart_threshold_bytes=1,
    )

    with pytest.raises(UnsupportedStorageCapabilityError, match="checkpoint_root"):
        transport.upload_file(
            bucket="adapter-bucket",
            key="large.bin",
            local_path=source,
            metadata={},
            forbid_overwrite=True,
        )


def test_aliyun_adapter_passes_explicit_checkpoint_store_and_thread_count(
    tmp_path: Path,
) -> None:
    source = tmp_path / "large.bin"
    source.write_bytes(b"large-enough")
    checkpoint_root = tmp_path / "worker-scratch" / "oss-checkpoints"
    calls: dict[str, object] = {}

    class _ResumableStore:
        def __init__(self, *, root: str) -> None:
            self.root = root
            calls["checkpoint_root"] = root

    def resumable_upload(*args: object, **kwargs: object) -> SimpleNamespace:
        calls["args"] = args
        calls["kwargs"] = kwargs
        return SimpleNamespace(etag="multipart-etag")

    sdk = SimpleNamespace(
        ResumableStore=_ResumableStore,
        resumable_upload=resumable_upload,
    )
    transport = AliyunOss2Transport(
        _FakeBucket(),
        sdk_module=sdk,
        multipart_threshold_bytes=1,
        multipart_checkpoint_root=checkpoint_root,
        transfer_budget=TransferBudget(
            TransferStorageProfile(
                max_concurrent_requests=6,
                max_concurrent_upload_requests=3,
                multipart_upload_threads=3,
            )
        ),
    )

    etag = transport.upload_file(
        bucket="adapter-bucket",
        key="large.bin",
        local_path=source,
        metadata={"sha256": "a" * 64},
        forbid_overwrite=True,
    )

    kwargs = calls["kwargs"]
    assert isinstance(kwargs, dict)
    assert etag == "multipart-etag"
    assert calls["checkpoint_root"] == str(checkpoint_root.resolve())
    assert isinstance(kwargs["store"], _ResumableStore)
    assert kwargs["num_threads"] == 3
    assert kwargs["headers"] == {
        "x-oss-forbid-overwrite": "true",
        "x-oss-meta-sha256": "a" * 64,
    }


@pytest.mark.parametrize("consumed", [2, 7])
def test_aliyun_multipart_retry_replays_sdk_sized_body(tmp_path: Path, consumed: int) -> None:
    oss2 = pytest.importorskip("oss2")
    source = tmp_path / "source.bin"
    source.write_bytes(b"prefix-payload-suffix")
    attempts: list[bytes] = []

    class _RetryBucket(_FakeBucket):
        def upload_part(self, key, upload_id, part_number, data, **kwargs):
            if not attempts:
                attempts.append(data.read(consumed))
                raise _SdkError(status=503, code="ServiceUnavailable")
            attempts.append(data.read())
            return SimpleNamespace(etag="part-etag")

    def resumable_upload(bucket, key, filename, **kwargs):
        with open(filename, "rb") as stream:
            stream.seek(7)
            return bucket.upload_part(key, "upload", 1, oss2.SizedFileAdapter(stream, 7))

    budget = TransferBudget(TransferStorageProfile())
    transport = AliyunOss2Transport(
        _RetryBucket(),
        sdk_module=SimpleNamespace(
            SizedFileAdapter=oss2.SizedFileAdapter,
            ResumableStore=lambda **kwargs: object(),
            resumable_upload=resumable_upload,
        ),
        multipart_threshold_bytes=1,
        multipart_checkpoint_root=tmp_path / "checkpoints",
        transfer_budget=budget,
    )
    assert (
        transport.upload_file(
            bucket="adapter-bucket",
            key="part.bin",
            local_path=source,
            metadata={},
            forbid_overwrite=True,
        )
        == "part-etag"
    )
    assert attempts == [b"payload"[:consumed], b"payload"]
    assert budget.snapshot().retry_attempts == 1
    budget.close()


def test_aliyun_multipart_sdk_threads_cannot_exceed_shared_upload_cap(
    tmp_path: Path,
) -> None:
    source = tmp_path / "large.bin"
    source.write_bytes(b"large-enough")
    observed = {"active": 0, "peak": 0}
    lock = Lock()

    class _DelayedBucket(_FakeBucket):
        def put_object(
            self,
            key: str,
            payload: bytes,
            *,
            headers: dict[str, str],
        ) -> _FakeResult:
            with lock:
                observed["active"] += 1
                observed["peak"] = max(observed["peak"], observed["active"])
            try:
                sleep(0.03)
                return super().put_object(key, payload, headers=headers)
            finally:
                with lock:
                    observed["active"] -= 1

    class _ResumableStore:
        def __init__(self, *, root: str) -> None:
            self.root = root

    def resumable_upload(bucket: object, key: str, *_: object, **kwargs: object):
        assert kwargs["num_threads"] == 2
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(
                    bucket.put_object,  # type: ignore[attr-defined]
                    f"{key}.part-{index}",
                    b"part",
                    headers={},
                )
                for index in range(4)
            ]
            for future in futures:
                future.result(timeout=2)
        return SimpleNamespace(etag="multipart-etag")

    budget = TransferBudget(
        TransferStorageProfile(
            max_concurrent_requests=2,
            max_concurrent_upload_requests=2,
            max_download_parts_per_object=2,
            multipart_upload_threads=2,
        )
    )
    transport = AliyunOss2Transport(
        _DelayedBucket(),
        sdk_module=SimpleNamespace(
            ResumableStore=_ResumableStore,
            resumable_upload=resumable_upload,
        ),
        multipart_threshold_bytes=1,
        multipart_checkpoint_root=tmp_path / "checkpoints",
        transfer_budget=budget,
    )

    transport.upload_file(
        bucket="adapter-bucket",
        key="large.bin",
        local_path=source,
        metadata={},
        forbid_overwrite=True,
    )

    snapshot = budget.snapshot()
    assert observed["peak"] == 2
    assert snapshot.peak_active_requests == 2
    assert snapshot.peak_active_upload_requests == 2
    assert snapshot.request_attempts == 4


def test_oss_store_fences_writes_to_governance_namespace(tmp_path: Path) -> None:
    from tests.storage_fakes import FakeOssTransport

    fake = FakeOssTransport()
    store = OssArtifactStore(
        "oss://adapter-bucket/root",
        transport=fake,
        write_prefixes=("meta/roboflywheel/governance",),
    )
    source = tmp_path / "source.bin"
    source.write_bytes(b"governance-version")
    source_identity = compute_file_identity(source)

    with pytest.raises(StorageWriteProhibitedError, match="outside configured write prefixes"):
        store.commit_file(
            source,
            store.resolve("data/chunk-000/episode_000000.parquet", role=StorageRole.ARTIFACT),
            source_identity,
        )
    with pytest.raises(StorageWriteProhibitedError, match="outside configured write prefixes"):
        store.write_control_record(
            store.resolve("meta/info.json", role=StorageRole.RUN_METADATA),
            b"{}",
        )
    assert fake.objects == {}

    version = store.resolve(
        "meta/roboflywheel/governance/run-test.parquet",
        role=StorageRole.ARTIFACT,
    )
    committed = store.commit_file(source, version, source_identity)
    with pytest.raises(StorageWriteProhibitedError, match="outside configured write prefixes"):
        store.copy_committed(
            committed,
            store.resolve("videos/copied.mp4", role=StorageRole.ARTIFACT),
            source_identity,
        )
    with pytest.raises(StorageWriteProhibitedError, match="outside configured write prefixes"):
        store.probe_multipart(
            store.resolve("meta/probe.bin", role=StorageRole.ARTIFACT),
            b"probe",
        )
    current = store.resolve(
        "meta/roboflywheel/governance/probe-control.json",
        role=StorageRole.RUN_METADATA,
    )
    first_version = store.write_control_record(current, b'{"generation":1}')
    second_version = store.write_control_record(
        current,
        b'{"generation":2}',
        expected_version=first_version,
    )

    assert committed.location == version
    assert second_version != first_version
    record = store.read_control_record(current)
    assert record.payload == b'{"generation":2}'
    assert record.version == second_version
    with store.open_reader(current) as stream:
        assert stream.read() == b'{"generation":1}'
    assert (
        len([key for bucket, key in fake.objects if bucket == "adapter-bucket" and ".cas/" in key])
        == 1
    )


@pytest.mark.parametrize(
    "write_prefix",
    (
        "tenant/datasets",
        "tenant/collections/catalogs",
        "tenant/meta/roboflywheel/governance",
    ),
)
def test_oss_fence_rejects_reserved_roots_nested_in_configured_prefix(
    write_prefix: str,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    with pytest.raises(ValueError, match="outside Dataset reserved roots"):
        OssArtifactStore(
            "oss://adapter-bucket/root",
            transport=FakeOssTransport(),
            write_prefixes=(write_prefix,),
        )


def test_oss_dataset_relative_fence_rejects_unified_roots() -> None:
    from tests.storage_fakes import FakeOssTransport

    with pytest.raises(ValueError, match="outside Dataset reserved roots"):
        OssArtifactStore(
            "oss://adapter-bucket/root",
            transport=FakeOssTransport(),
            write_prefix_mode="dataset_relative",
            write_prefixes=("datasets",),
        )


def test_oss_dataset_relative_fence_allows_reserved_writes_below_nested_datasets(
    tmp_path: Path,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    fake = FakeOssTransport()
    store = OssArtifactStore(
        "oss://adapter-bucket/input-root",
        transport=fake,
        write_prefix_mode="dataset_relative",
        write_prefixes=(
            "meta/roboflywheel/governance",
            "roboflywheel/catalogs",
        ),
    )
    source = tmp_path / "source.bin"
    source.write_bytes(b"dataset-derived")
    identity = compute_file_identity(source)

    governance = store.resolve(
        "group/deep/dataset-a/meta/roboflywheel/governance/run-001.jsonl",
        role=StorageRole.GOVERNANCE,
    )
    catalog = store.resolve(
        "group-b/dataset-b/roboflywheel/catalogs/run-001/catalog.parquet",
        role=StorageRole.RELEASE_CATALOG,
    )

    store.commit_file(source, governance, identity)
    store.commit_file(source, catalog, identity)

    assert store.write_prefix_mode == "dataset_relative"
    assert {key for bucket, key in fake.objects if bucket == "adapter-bucket"} == {
        "input-root/group/deep/dataset-a/meta/roboflywheel/governance/run-001.jsonl",
        "input-root/group-b/dataset-b/roboflywheel/catalogs/run-001/catalog.parquet",
    }


@pytest.mark.parametrize(
    "relative_key",
    (
        "group/deep/dataset-a/data/chunk-000/episode_000000.parquet",
        "group/deep/dataset-a/videos/chunk-000/camera/episode_000000.mp4",
        "group/deep/dataset-a/meta/info.json",
    ),
)
def test_oss_dataset_relative_fence_rejects_source_dataset_writes(
    tmp_path: Path,
    relative_key: str,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    source = tmp_path / "source.bin"
    source.write_bytes(b"must-not-write")
    store = OssArtifactStore(
        "oss://adapter-bucket/input-root",
        transport=FakeOssTransport(),
        write_prefix_mode="dataset_relative",
        write_prefixes=(
            "meta/roboflywheel/governance",
            "roboflywheel/catalogs",
        ),
    )

    with pytest.raises(StorageWriteProhibitedError, match="outside configured write prefixes"):
        store.commit_file(
            source,
            store.resolve(relative_key, role=StorageRole.ARTIFACT),
            compute_file_identity(source),
        )


def test_oss_dataset_relative_fence_still_prohibits_nested_checkpoints(
    tmp_path: Path,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    source = tmp_path / "source.bin"
    source.write_bytes(b"checkpoint")
    store = OssArtifactStore(
        "oss://adapter-bucket/input-root",
        transport=FakeOssTransport(),
        write_prefix_mode="dataset_relative",
        write_prefixes=("roboflywheel",),
    )

    with pytest.raises(StorageWriteProhibitedError, match="checkpoints"):
        store.commit_file(
            source,
            store.resolve(
                "group/deep/dataset-a/roboflywheel/checkpoints/run-001/state.bin",
                role=StorageRole.CHECKPOINT,
            ),
            compute_file_identity(source),
        )


def test_oss_store_relative_fence_does_not_match_nested_dataset_namespaces(
    tmp_path: Path,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    source = tmp_path / "source.bin"
    source.write_bytes(b"nested")
    store = OssArtifactStore(
        "oss://adapter-bucket/input-root",
        transport=FakeOssTransport(),
        write_prefixes=("meta/roboflywheel/governance",),
    )

    assert store.write_prefix_mode == "store_relative"
    with pytest.raises(StorageWriteProhibitedError, match="outside configured write prefixes"):
        store.commit_file(
            source,
            store.resolve(
                "group/dataset-a/meta/roboflywheel/governance/run-001.jsonl",
                role=StorageRole.GOVERNANCE,
            ),
            compute_file_identity(source),
        )


def test_oss_dataset_fence_handles_multilevel_roots_and_same_run_replace(
    tmp_path: Path,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    fake = FakeOssTransport()
    store = OssArtifactStore(
        "oss://adapter-bucket/org/project/datasets/robot/set-v3",
        transport=fake,
        write_prefixes=(
            "meta/roboflywheel/governance",
            "roboflywheel/catalogs",
        ),
    )
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    target = store.resolve(
        "meta/roboflywheel/governance/run-001.jsonl",
        role=StorageRole.GOVERNANCE,
    )

    store.commit_file(first, target, compute_file_identity(first))
    replaced = store.replace_file(second, target, compute_file_identity(second))

    assert replaced.location.uri == (
        "oss://adapter-bucket/org/project/datasets/robot/set-v3/"
        "meta/roboflywheel/governance/run-001.jsonl"
    )
    assert (
        fake.open_object(
            bucket="adapter-bucket",
            key=("org/project/datasets/robot/set-v3/meta/roboflywheel/governance/run-001.jsonl"),
            byte_range=None,
        ).read()
        == b"second"
    )
    assert fake.delete_attempts == 0


def test_oss_replace_skips_reupload_when_target_identity_is_unchanged(
    tmp_path: Path,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    fake = FakeOssTransport()
    store = OssArtifactStore("oss://adapter-bucket/root", transport=fake)
    source = tmp_path / "source.bin"
    source.write_bytes(b"same-content")
    identity = compute_file_identity(source)
    target = store.resolve("objects/source.bin", role=StorageRole.ARTIFACT)

    first = store.replace_file(source, target, identity)
    repeated = store.replace_file(source, target, identity)

    assert repeated == first
    assert fake.uploaded_files == [("adapter-bucket", "root/objects/source.bin")]
    assert fake.opened_objects == []


@pytest.mark.parametrize(
    "uri",
    (
        "oss://adapter-bucket/org/project/datasets/robot/set-v3/%2E%2E/escape",
        "oss://other-bucket/org/project/datasets/robot/set-v3/roboflywheel/catalogs/x",
        "oss://adapter-bucket/org/project/datasets/robot/set-v30/roboflywheel/catalogs/x",
    ),
)
def test_oss_dataset_fence_rejects_traversal_bucket_switch_and_similar_prefix(
    uri: str,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    store = OssArtifactStore(
        "oss://adapter-bucket/org/project/datasets/robot/set-v3",
        transport=FakeOssTransport(),
        write_prefixes=("roboflywheel/catalogs",),
    )

    with pytest.raises(InvalidStorageLocationError):
        store.parse_location(uri, role=StorageRole.RELEASE_CATALOG)


def test_oss_dataset_fence_blocks_checkpoint_and_read_only_writes(tmp_path: Path) -> None:
    from tests.storage_fakes import FakeOssTransport

    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"payload")
    identity = compute_file_identity(payload)
    writable = OssArtifactStore(
        "oss://adapter-bucket/dataset",
        transport=FakeOssTransport(),
        write_prefixes=("roboflywheel",),
    )
    read_only = OssArtifactStore(
        "oss://adapter-bucket/dataset",
        transport=FakeOssTransport(),
        write_prefixes=(),
    )

    with pytest.raises(StorageWriteProhibitedError, match="checkpoints"):
        writable.commit_file(
            payload,
            writable.resolve(
                "roboflywheel/checkpoints/run-001/state.bin",
                role=StorageRole.CHECKPOINT,
            ),
            identity,
        )
    with pytest.raises(StorageWriteProhibitedError, match="<none>"):
        read_only.commit_file(
            payload,
            read_only.resolve(
                "roboflywheel/catalogs/run-001/catalog.parquet",
                role=StorageRole.RELEASE_CATALOG,
            ),
            identity,
        )


def test_oss_copy_target_uses_the_same_dataset_fence(tmp_path: Path) -> None:
    from tests.storage_fakes import FakeOssTransport

    fake = FakeOssTransport()
    store = OssArtifactStore(
        "oss://adapter-bucket/dataset",
        transport=fake,
        write_prefixes=("roboflywheel/catalogs",),
    )
    payload = tmp_path / "catalog.parquet"
    payload.write_bytes(b"catalog")
    identity = compute_file_identity(payload)
    source = store.commit_file(
        payload,
        store.resolve(
            "roboflywheel/catalogs/run-001/source.parquet",
            role=StorageRole.RELEASE_CATALOG,
        ),
        identity,
    )

    with pytest.raises(StorageWriteProhibitedError):
        store.copy_committed(
            source,
            store.resolve(
                "meta/roboflywheel/governance/run-001.parquet",
                role=StorageRole.GOVERNANCE,
            ),
            identity,
        )
    assert fake.delete_attempts == 0


def test_oss_verification_rejects_overwrite_even_when_identity_metadata_is_preserved(
    tmp_path: Path,
) -> None:
    from tests.storage_fakes import FakeOssTransport

    fake = FakeOssTransport()
    store = OssArtifactStore("oss://adapter-bucket/root", transport=fake)
    source = tmp_path / "source.bin"
    source.write_bytes(b"original")
    target = store.resolve("objects/source.bin", role=StorageRole.ARTIFACT)
    ref = store.commit_file(source, target, compute_file_identity(source))
    fake.corrupt(
        "adapter-bucket",
        "root/objects/source.bin",
        b"modified",
        preserve_metadata=True,
    )

    identity_result = store.verify(ref, level=VerificationLevel.IDENTITY)
    content_result = store.verify(ref, level=VerificationLevel.CONTENT)

    assert identity_result.valid is False
    assert identity_result.status is VerificationStatus.CONFLICT
    assert content_result.valid is False
    assert content_result.status is VerificationStatus.CONFLICT


def test_aliyun_adapter_redacts_credentials_from_sdk_errors() -> None:
    leaked_access_key = "LTAI-should-never-appear"

    class _CredentialError(Exception):
        status = 403
        code = "InvalidAccessKeyId"
        request_id = "request-123"
        details = {
            "Code": "InvalidAccessKeyId",
            "RequestId": "request-123",
            "OSSAccessKeyId": leaked_access_key,
        }

        def __str__(self) -> str:
            return f"details include {leaked_access_key}"

    class _FailingBucket(_FakeBucket):
        def head_object(self, key: str) -> _FakeResult:
            raise _CredentialError

    transport = AliyunOss2Transport(
        _FailingBucket(),
        sdk_module=SimpleNamespace(resumable_upload=lambda *args, **kwargs: None),
    )

    with pytest.raises(StorageError) as captured:
        transport.head_object(bucket="adapter-bucket", key="probe.bin")

    message = str(captured.value)
    assert "InvalidAccessKeyId" in message
    assert "request-123" in message
    assert leaked_access_key not in message


def test_streaming_get_holds_request_permit_until_reader_close() -> None:
    bucket = _FakeBucket()
    bucket.objects["stream.bin"] = (b"payload", {})
    budget = TransferBudget(
        TransferStorageProfile(
            max_concurrent_requests=1,
            max_concurrent_upload_requests=1,
            max_download_parts_per_object=1,
            multipart_upload_threads=1,
        )
    )
    transport = AliyunOss2Transport(bucket, sdk_module=SimpleNamespace(), transfer_budget=budget)

    reader = transport.open_object(bucket="adapter-bucket", key="stream.bin", byte_range=None)
    assert budget.snapshot().active_requests == 1
    assert reader.read() == b"payload"
    assert budget.snapshot().active_requests == 1
    reader.close()
    assert budget.snapshot().active_requests == 0


def test_shared_budget_caps_requests_across_oss_transports() -> None:
    lock = Lock()
    observed = {"active": 0, "active_upload": 0, "peak": 0, "peak_upload": 0}

    class _DelayedBucket(_FakeBucket):
        def _enter(self, *, upload: bool) -> None:
            with lock:
                observed["active"] += 1
                observed["active_upload"] += int(upload)
                observed["peak"] = max(observed["peak"], observed["active"])
                observed["peak_upload"] = max(observed["peak_upload"], observed["active_upload"])

        def _exit(self, *, upload: bool) -> None:
            with lock:
                observed["active"] -= 1
                observed["active_upload"] -= int(upload)

        def head_object(self, key: str) -> _FakeResult:
            self._enter(upload=False)
            try:
                sleep(0.03)
                return super().head_object(key)
            finally:
                self._exit(upload=False)

        def put_object(self, key: str, payload: bytes, *, headers: dict[str, str]) -> _FakeResult:
            self._enter(upload=True)
            try:
                sleep(0.03)
                return super().put_object(key, payload, headers=headers)
            finally:
                self._exit(upload=True)

    budget = TransferBudget(
        TransferStorageProfile(
            max_concurrent_requests=2,
            max_concurrent_upload_requests=1,
            max_transfer_workers=4,
            max_pending_transfers=8,
            max_download_parts_per_object=2,
            multipart_upload_threads=1,
        )
    )
    buckets = [_DelayedBucket(), _DelayedBucket()]
    transports = [
        AliyunOss2Transport(bucket, sdk_module=SimpleNamespace(), transfer_budget=budget)
        for bucket in buckets
    ]
    for bucket in buckets:
        for index in range(4):
            bucket.objects[f"object-{index}"] = (b"payload", {})

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = []
        for index in range(8):
            transport = transports[index % 2]
            futures.append(
                executor.submit(
                    transport.head_object,
                    bucket="adapter-bucket",
                    key=f"object-{index % 4}",
                )
            )
            futures.append(
                executor.submit(
                    transport.put_bytes,
                    bucket="adapter-bucket",
                    key=f"upload-{index}",
                    payload=b"payload",
                    metadata={},
                    forbid_overwrite=True,
                    expected_etag=None,
                )
            )
        for future in futures:
            future.result(timeout=3)

    snapshot = budget.snapshot()
    assert snapshot.peak_active_requests == 2
    assert snapshot.peak_active_upload_requests == 1
    assert observed["peak"] == 2
    assert observed["peak_upload"] == 1


@pytest.mark.parametrize("request_limit,token", [(None, None), (8, "temporary-token"), (32, None)])
def test_credentials_client_pool_matches_existing_request_budget(
    request_limit: int | None, token: str | None
) -> None:
    sdk = pytest.importorskip("oss2")
    # Construction only: real SDK authentication, TLS settings and HTTP adapters,
    # with dummy credentials and no requests to the provider.
    default_pool_size = sdk.defaults.connection_pool_size
    budget = (
        None
        if request_limit is None
        else TransferBudget(TransferStorageProfile(max_concurrent_requests=request_limit))
    )
    transport = AliyunOss2Transport.from_credentials(
        endpoint="https://oss.invalid",
        bucket="test-bucket",
        access_key_id="test-id",
        access_key_secret="test-secret",
        security_token=token,
        transfer_budget=budget,
    )
    session = transport._bucket.session.session
    try:
        for scheme in ("http://", "https://"):
            adapter = session.get_adapter(scheme)
            assert adapter.poolmanager.connection_pool_kw["maxsize"] == (request_limit or 16)
            assert adapter.max_retries.total == 0
        assert session.verify is True
        assert sdk.defaults.connection_pool_size == default_pool_size
        transport.close()
        if budget is not None:
            with budget.request():
                pass
        else:
            with (
                pytest.raises(RuntimeError, match="transfer budget is closed"),
                transport.transfer_budget.request(),
            ):
                pass
    finally:
        session.close()
        transport.close()
        if budget is not None:
            budget.close()
