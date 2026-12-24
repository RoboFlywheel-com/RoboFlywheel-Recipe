"""Append journals preserve full-history validation and exact-position CAS."""

import base64
import hashlib
import io
import json
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from tests.unit.common.storage.test_atomic_control_read import ControlBucket
from tests.unit.common.storage.test_oss_transport import _SdkError

from recipe.common.storage import AliyunOss2Transport, OssArtifactStore, StorageError, StorageRole
from recipe.common.storage.artifacts import exclusive_claim
from recipe.common.storage.errors import ControlRecordConflictError, StorageWriteProhibitedError
from recipe.common.storage.providers._oss_control_journal import (
    MAGIC,
    encode_append,
    read_journal,
)


class AppendBucket(ControlBucket):
    """Fake SDK uses CRC32 as a checksum sentinel; real OSS qualification checks CRC64."""

    enable_crc = True

    def __init__(self):
        super().__init__()
        self.appendable = set()
        self.lock = threading.Lock()
        self.appends = []
        self.drop_response = False
        self.bad_crc = False

    def append_object(self, key, position, payload, *, init_crc, headers):
        assert headers["Content-MD5"] == base64.b64encode(hashlib.md5(payload).digest()).decode()
        with self.lock:
            before = self.objects.get(key, (b"", {}))[0]
            if key in self.objects and key not in self.appendable:
                raise _SdkError(status=409, code="ObjectNotAppendable")
            if len(before) != position:
                raise _SdkError(status=409, code="PositionNotEqualToLength")
            assert init_crc == zlib.crc32(before)
            body = before + payload
            self.objects[key] = (body, {})
            self.appendable.add(key)
            self.appends.append((position, len(payload)))
            if self.drop_response:
                self.drop_response = False
                raise TimeoutError("response lost after commit")
            return SimpleNamespace(next_position=len(body), crc=zlib.crc32(body))

    def get_object(self, key, *, byte_range, headers=None):
        response = super().get_object(key, byte_range=byte_range, headers=headers)
        if key in self.appendable:
            response.headers["x-oss-object-type"] = "Appendable"
            response.client_crc = zlib.crc32(self.objects[key][0])
            response.server_crc = response.client_crc + int(self.bad_crc)
        return response


def make_store(bucket=None, **kwargs):
    bucket = bucket or AppendBucket()
    sdk = SimpleNamespace(
        utils=SimpleNamespace(
            content_md5=lambda b: base64.b64encode(hashlib.md5(b).digest()).decode()
        )
    )
    transport = AliyunOss2Transport(bucket, sdk_module=sdk, control_journal=True)
    return (
        OssArtifactStore("oss://adapter-bucket/root", transport=transport, **kwargs),
        transport,
        bucket,
    )


def history(count):
    state = None
    parts = []
    for i in range(count):
        payload = json.dumps({"owner": "same", "generation": i}).encode()
        part, version = encode_append(payload, state)
        parts.append(part)
        # Build expected metadata without repeatedly re-reading the growing history.
        from recipe.common.storage.models import ControlRecord
        from recipe.common.storage.providers._oss_control_journal import JournalState

        state = JournalState(
            ControlRecord(payload, version), sum(map(len, parts)), i + 1, part[-32:], 0
        )
    return b"".join(parts), state


def test_long_history_streaming_and_exact_latest_record():
    body, expected = history(10001)

    class BoundedStream(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 1024 * 1024
            return super().read(min(size, 31))

    result = read_journal(BoundedStream(body), len(body))
    assert result == expected


@pytest.mark.parametrize(
    "fault",
    [
        "magic",
        "first_payload",
        "last_payload",
        "sequence",
        "predecessor",
        "digest",
        "truncate",
        "extra",
        "length",
    ],
)
def test_any_history_corruption_fails(fault):
    body, _ = history(3)
    damaged = bytearray(body)
    offsets = {
        "magic": 0,
        "first_payload": len(MAGIC) + 48,
        "last_payload": len(body) - 33,
        "sequence": len(MAGIC) + 8,
        "predecessor": len(MAGIC) + 16,
        "digest": len(body) - 1,
        "length": len(MAGIC),
    }
    if fault in offsets:
        damaged[offsets[fault]] ^= 1
    elif fault == "truncate":
        damaged.pop()
    else:
        damaged.extend(b"extra")
    with pytest.raises(StorageError):
        read_journal(io.BytesIO(damaged), len(damaged))


def test_new_journal_reads_one_object_and_legacy_never_migrates():
    store, transport, bucket = make_store()
    target = store.resolve("journal", role=StorageRole.RUN_METADATA)
    old = store.resolve("old", role=StorageRole.RUN_METADATA)
    try:
        version = store.create_control_journal(target, b"first")
        for i in range(8):
            version = store.write_control_record(target, str(i).encode(), expected_version=version)
        for _ in range(2):
            bucket.gets.clear()
            assert store.read_control_record(target).payload == b"7"
            assert bucket.gets == ["root/journal"]
        with pytest.raises(ControlRecordConflictError):
            store.write_control_record(target, b"stale", expected_version="stale")
        with pytest.raises(ControlRecordConflictError):
            store.create_control_journal(target, b"duplicate")
        version = store.write_control_record(old, b"legacy")
        version = store.write_control_record(old, b"legacy-next", expected_version=version)
        assert store.read_control_record(old).version == version
        assert "root/old" not in bucket.appendable
        assert any(key.startswith("root/old.cas/") for key in bucket.objects)
        with pytest.raises(ControlRecordConflictError):
            store.create_control_journal(old, b"no migration")
    finally:
        transport.close()


def test_parallel_create_and_replace_have_one_winner():
    store, transport, bucket = make_store()
    target = store.resolve("claim", role=StorageRole.RUN_METADATA)
    try:

        def compete(version):
            barrier = threading.Barrier(8)

            def writer(i):
                barrier.wait()
                try:
                    if version is None:
                        return store.create_control_journal(target, str(i).encode())
                    return store.write_control_record(
                        target, str(i).encode(), expected_version=version
                    )
                except ControlRecordConflictError:
                    return None

            with ThreadPoolExecutor(8) as pool:
                versions = list(pool.map(writer, range(8)))
            assert sum(v is not None for v in versions) == 1
            return next(v for v in versions if v is not None)

        version = compete(None)
        version = compete(version)
        assert store.read_control_record(target).version == version
        assert len(bucket.appends) == 2
    finally:
        transport.close()


def test_ambiguous_append_never_retries_at_new_position():
    store, transport, bucket = make_store()
    target = store.resolve("claim", role=StorageRole.RUN_METADATA)
    try:
        version = store.create_control_journal(target, b"first")
        bucket.drop_response = True
        with pytest.raises(ControlRecordConflictError):
            store.write_control_record(
                target, b"accepted but response lost", expected_version=version
            )
        assert len(bucket.appends) == 2
        assert store.read_control_record(target).payload == b"accepted but response lost"
    finally:
        transport.close()


def test_crc_mismatch_closes_response_and_releases_budget():
    store, transport, bucket = make_store()
    target = store.resolve("claim", role=StorageRole.RUN_METADATA)
    try:
        store.create_control_journal(target, b"valid")
        bucket.bad_crc = True
        with pytest.raises(StorageError, match="CRC64"):
            store.read_control_record(target)
        assert bucket.responses[-1].closed
        assert transport.transfer_budget.snapshot().active_requests == 0
    finally:
        transport.close()


def test_opt_in_claim_recovery_and_owner_fencing():
    store, transport, bucket = make_store()
    target = store.resolve("claim", role=StorageRole.RUN_METADATA)
    try:
        with exclusive_claim(store, "claim", "id", append_journal=True) as owned:
            owned()
            with (
                pytest.raises(ValueError, match="already active"),
                exclusive_claim(store, "claim", "id", append_journal=True),
            ):
                pytest.fail("second owner entered")
        with exclusive_claim(store, "claim", "id", append_journal=True) as owned:
            owned()
        assert bucket.appendable == {"root/claim"}
        with (
            pytest.raises(RuntimeError, match="ownership was lost"),
            exclusive_claim(store, "claim", "id", append_journal=True) as owned,
        ):
            previous = store.read_control_record(target)
            value = json.loads(previous.payload)
            value["owner"] = "competitor"
            store.write_control_record(
                target, json.dumps(value).encode(), expected_version=previous.version
            )
            owned()
    finally:
        transport.close()


def test_append_creation_obeys_write_fence():
    store, transport, bucket = make_store(write_prefixes=())
    try:
        with pytest.raises(StorageWriteProhibitedError):
            store.create_control_journal(
                store.resolve("claim", role=StorageRole.RUN_METADATA), b"x"
            )
        assert not bucket.objects
    finally:
        transport.close()


def test_buffer_coalesces_reads_without_closing_the_sdk_response():
    body, expected = history(1200)

    class Response(io.BytesIO):
        reads = 0

        def read(self, size=-1):
            assert 0 <= size <= 1024 * 1024
            self.reads += 1
            return super().read(size)

    stream = Response(body)
    assert read_journal(stream, len(body)) == expected
    assert stream.reads <= (len(body) + 65535) // 65536 + 1
    assert not stream.closed
    assert stream.tell() == len(body)


@pytest.mark.parametrize("extra", [b"x", b"x" * 65536])
def test_buffer_must_not_hide_trailing_bytes_after_declared_length(extra):
    body, _ = history(4)
    stream = io.BytesIO(body + extra)
    with pytest.raises(StorageError, match="exceeds"):
        read_journal(stream, len(body))
    assert not stream.closed


def test_buffer_large_payload_crosses_multiple_transport_reads():
    payload = bytes(range(256)) * 8193
    body, version = encode_append(payload, None)

    class PartialResponse(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 1024 * 1024
            return super().read(min(size, 12001))

    result = read_journal(PartialResponse(body), len(body))
    assert result.record.payload == payload
    assert result.record.version == version
    with pytest.raises(StorageError, match="truncated"):
        read_journal(PartialResponse(body[:-17]), len(body))
