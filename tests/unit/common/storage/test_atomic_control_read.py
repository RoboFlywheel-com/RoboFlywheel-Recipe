"""Atomic response identity preserves complete, uncached OSS control-chain checks."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from tests.unit.common.storage.test_oss_transport import _FakeBucket, _FakeResult, _SdkError

from recipe.common.storage import AliyunOss2Transport, OssArtifactStore, StorageError, StorageRole
from recipe.common.storage.artifacts import exclusive_claim
from recipe.common.storage.object import AtomicControlObjectReader


class ControlBucket(_FakeBucket):
    def __init__(self):
        super().__init__()
        self.gets = []
        self.heads = []
        self.responses = []

    def head_object(self, key):
        self.heads.append(key)
        try:
            payload, _ = self.objects[key]
        except KeyError as error:
            raise _SdkError(status=404, code="NoSuchKey") from error
        return _FakeResult(payload, headers={"ETag": hashlib.md5(payload).hexdigest()})

    def get_object(self, key, *, byte_range, headers=None):
        self.gets.append(key)
        assert byte_range is None and headers is None
        try:
            payload, _ = self.objects[key]
        except KeyError as error:
            raise _SdkError(status=404, code="NoSuchKey") from error
        response = _FakeResult(payload, headers={"ETag": hashlib.md5(payload).hexdigest()})
        self.responses.append(response)
        return response

    def put_object(self, key, payload, *, headers):
        result = super().put_object(key, payload, headers=headers)
        result.etag = hashlib.md5(self.objects[key][0]).hexdigest()
        return result


def store_for(bucket):
    transport = AliyunOss2Transport(bucket, sdk_module=SimpleNamespace())
    return OssArtifactStore("oss://adapter-bucket/root", transport=transport), transport


def test_control_read_returns_payload_and_version_from_one_response():
    bucket = ControlBucket()
    bucket.objects["root/claim"] = (b'"old"', {})
    store, transport = store_for(bucket)
    original = bucket.get_object

    def replace_after_response(*args, **kwargs):
        result = original(*args, **kwargs)
        if args[0] == "root/claim":
            bucket.objects["root/claim"] = (b'"new"', {})
        return result

    bucket.get_object = replace_after_response
    try:
        assert isinstance(transport, AtomicControlObjectReader)
        record = transport.read_control_object(bucket="adapter-bucket", key="root/claim")
        assert record.payload == b'"old"'
        assert record.version == hashlib.md5(record.payload).hexdigest()
        assert bucket.gets == ["root/claim"] and not bucket.heads
        assert bucket.responses[0].closed
        assert transport.transfer_budget.snapshot().active_requests == 0
    finally:
        transport.close()


@pytest.mark.parametrize(
    "fault",
    ["etag", "null_etag", "blank_etag", "length", "negative", "partial", "truncated", "read_error"],
)
def test_bad_metadata_or_body_fails_and_releases_response(fault):
    bucket = ControlBucket()
    bucket.objects["claim"] = (b"body", {})
    _, transport = store_for(bucket)
    original = bucket.get_object

    def faulty(*args, **kwargs):
        result = original(*args, **kwargs)
        if fault == "etag":
            result.etag = None
            result.headers = {}
        elif fault == "null_etag":
            result.etag = None
            result.headers = {"ETag": None}
        elif fault == "blank_etag":
            result.etag = '"   "'
        elif fault == "length":
            result.content_length = None
        elif fault == "negative":
            result.content_length = -1
        elif fault == "partial":
            result.status = 206
        elif fault == "truncated":
            result.content_length += 1
        else:

            def fail_read(*args):
                raise OSError("broken response")

            result.read = fail_read
        return result

    bucket.get_object = faulty
    try:
        with pytest.raises(OSError if fault == "read_error" else StorageError):
            transport.read_control_object(bucket="adapter-bucket", key="claim")
        assert bucket.responses[0].closed
        assert transport.transfer_budget.snapshot().active_requests == 0
    finally:
        transport.close()


def test_every_read_traverses_all_control_links_and_rechecks_old_content():
    bucket = ControlBucket()
    store, transport = store_for(bucket)
    target = store.resolve("claim", role=StorageRole.RUN_METADATA)
    try:
        version = store.write_control_record(target, b'{"owner":"one"}')
        for i in range(1, 5):
            version = store.write_control_record(
                target, json.dumps({"owner": str(i)}).encode(), expected_version=version
            )
        for _ in range(2):
            bucket.gets.clear()
            bucket.heads.clear()
            record = store.read_control_record(target)
            assert record.version == version and json.loads(record.payload)["owner"] == "4"
            assert len(bucket.gets) == 6  # five complete links and exact missing successor
            assert bucket.gets[0] == "root/claim" and not bucket.heads
        bucket.objects["root/claim"] = (b"damaged ancestor", {})
        assert store.read_control_record(target).payload == b"damaged ancestor"
        assert all(response.closed for response in bucket.responses)
    finally:
        transport.close()


def test_claim_lost_owner_is_still_detected_before_commit():
    bucket = ControlBucket()
    store, transport = store_for(bucket)
    target = store.resolve("claim", role=StorageRole.RUN_METADATA)
    try:
        with (
            pytest.raises(RuntimeError, match="ownership was lost"),
            exclusive_claim(store, "claim", "identity") as owned,
        ):
            owned()
            current = store.read_control_record(target)
            value = json.loads(current.payload)
            value["owner"] = "other"
            store.write_control_record(
                target, json.dumps(value).encode(), expected_version=current.version
            )
            with pytest.raises(RuntimeError, match="ownership was lost"):
                owned()
    finally:
        transport.close()
