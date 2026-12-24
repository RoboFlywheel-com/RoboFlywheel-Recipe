from __future__ import annotations

import hashlib

import msgpack
import pytest

from recipe.common.checkpoint.records import (
    decode_commit_wire,
    decode_restore_payload,
    encode_commit_wire,
    encode_owned_restore_payload,
    encode_restore_payload,
    encoded_commit_wire_bytes,
)
from recipe.govern.checkpoint import (
    COMPLETION_RECORD_MAX_BYTES,
    CommittedArtifact,
    CompletionCommit,
    CompletionIdentity,
    CompletionLookup,
    CompletionRecord,
    decode_completion_record,
    encode_completion_record,
)


def _identity() -> CompletionIdentity:
    return CompletionIdentity(hashlib.sha256(b"plan").digest(), hashlib.sha256(b"source").digest())


def _record() -> CompletionRecord:
    return CompletionRecord(
        episode_uid="episode-a",
        dataset_id="dataset_0123456789abcdef0123456789abcdef",
        artifacts=(CommittedArtifact("data/chunk-000/episode_000001.parquet", 123_456),),
        governance_row_digest=hashlib.sha256(b"governance").digest(),
        identity=_identity(),
    )


def _commit() -> CompletionCommit:
    record = _record()
    return CompletionCommit(
        episode_uid=record.episode_uid,
        dataset_id=record.dataset_id,
        artifacts=record.artifacts,
        governance_row_digest=record.governance_row_digest,
        restore_payload={"writer_episode": {"episode_uid": record.episode_uid}},
    )


def test_completion_record_messagepack_round_trip_and_binary_digests() -> None:
    record = _record()
    payload = encode_completion_record(record)
    decoded_storage = msgpack.unpackb(payload, raw=False)

    assert decode_completion_record(record.episode_uid, payload) == record
    assert set(decoded_storage) == {"v", "d", "a", "g", "i", "c"}
    assert isinstance(decoded_storage["d"], bytes)
    assert isinstance(decoded_storage["g"], bytes)
    assert isinstance(decoded_storage["i"], bytes)
    assert len(decoded_storage["i"]) == 64
    assert isinstance(decoded_storage["c"], bytes)
    assert "episode-a" not in payload.decode("latin-1")
    assert len(payload) <= COMPLETION_RECORD_MAX_BYTES


def test_completion_record_real_three_artifact_shape_stays_within_capacity_gate() -> None:
    record = CompletionRecord(
        episode_uid="episode-a",
        dataset_id="dataset_6ff7e60dce35dc9276ea2216668ed50f",
        artifacts=(
            CommittedArtifact("data/chunk-000/episode_000000.parquet", 123_456),
            CommittedArtifact(
                "videos/chunk-000/observation.images.cam_high/episode_000000.mp4",
                12_345_678,
            ),
            CommittedArtifact(
                "videos/chunk-000/observation.images.cam_wrist/episode_000000.mp4",
                12_345_678,
            ),
        ),
        governance_row_digest=hashlib.sha256(b"governance").digest(),
        identity=_identity(),
    )

    payload = encode_completion_record(record)

    assert len(payload) <= COMPLETION_RECORD_MAX_BYTES
    assert decode_completion_record(record.episode_uid, payload) == record


def test_completion_record_unicode_artifact_prefix_round_trip() -> None:
    record = CompletionRecord(
        episode_uid="episode-a",
        dataset_id="dataset_6ff7e60dce35dc9276ea2216668ed50f",
        artifacts=(
            CommittedArtifact("视频/分片-000/相机/episode_000001.mp4", 12_345),
            CommittedArtifact("视频/分片-000/腕部/episode_000001.mp4", 67_890),
        ),
        governance_row_digest=hashlib.sha256(b"governance").digest(),
        identity=_identity(),
    )

    payload = encode_completion_record(record)

    assert decode_completion_record(record.episode_uid, payload) == record


def test_completion_record_commit_digest_binds_lmdb_key_and_contents() -> None:
    record = _record()
    raw = msgpack.unpackb(encode_completion_record(record), raw=False)
    raw["c"] = b"x" * 32

    with pytest.raises(ValueError, match="commit_digest"):
        decode_completion_record(record.episode_uid, msgpack.packb(raw, use_bin_type=True))
    with pytest.raises(ValueError, match="commit_digest"):
        decode_completion_record("episode-b", encode_completion_record(record))


def test_oversized_completion_value_fails_capacity_gate() -> None:
    record = CompletionRecord(
        episode_uid="episode-a",
        dataset_id="dataset-a",
        artifacts=(CommittedArtifact(f"data/{'x' * 300}.parquet", 1),),
        governance_row_digest=b"g" * 32,
        identity=_identity(),
    )

    with pytest.raises(ValueError, match="capacity gate"):
        encode_completion_record(record)


def test_decode_oversized_completion_value_fails_capacity_gate_before_unpacking() -> None:
    with pytest.raises(ValueError, match="capacity gate"):
        decode_completion_record("episode-a", b"x" * (COMPLETION_RECORD_MAX_BYTES + 1))


def test_completion_commit_binds_identity_and_copies_restore_payload() -> None:
    commit = _commit()
    raw = commit.to_dict()
    restored = CompletionCommit.from_dict(raw)
    lookup = CompletionLookup(restored.bind(_identity()), restored.restore_payload)

    assert restored == commit
    assert lookup.record == _record()
    assert lookup.restore_payload == commit.restore_payload
    cast_payload = raw["restore_payload"]
    assert isinstance(cast_payload, dict)
    cast_payload["writer_episode"] = {}
    assert commit.restore_payload["writer_episode"] == {"episode_uid": "episode-a"}


def test_completion_wire_matches_public_mapping_without_aliasing() -> None:
    commit = _commit()
    original = commit.to_dict()
    wire = encode_commit_wire(commit)
    restored = decode_commit_wire(wire)

    assert msgpack.unpackb(wire, raw=False) == original
    assert len(wire) == encoded_commit_wire_bytes(commit)
    assert restored == commit
    assert restored.restore_payload is not commit.restore_payload
    restored.restore_payload["writer_episode"] = {}
    assert commit.restore_payload["writer_episode"] == {"episode_uid": "episode-a"}


def test_completion_wire_rejects_invalid_nested_json() -> None:
    raw = _commit().to_dict()
    raw["restore_payload"] = {"invalid": b"not-json"}
    wire = msgpack.packb(raw, use_bin_type=True, strict_types=True)

    with pytest.raises(ValueError, match="JSON-compatible"):
        decode_commit_wire(wire)


def test_restore_payload_is_bound_to_commit_digest() -> None:
    record = _record()
    payload = encode_restore_payload(record, _commit().restore_payload)

    assert decode_restore_payload(record, payload) == _commit().restore_payload

    other = CompletionRecord(
        episode_uid=record.episode_uid,
        dataset_id=record.dataset_id,
        artifacts=(CommittedArtifact("data/other.parquet", 1),),
        governance_row_digest=record.governance_row_digest,
        identity=record.identity,
    )
    with pytest.raises(ValueError, match="commit_digest"):
        decode_restore_payload(other, payload)


def test_owned_restore_encoding_is_byte_identical_after_validation() -> None:
    commit = CompletionCommit(
        episode_uid="episode-a",
        dataset_id="dataset-a",
        artifacts=(),
        governance_row_digest=b"g" * 32,
        restore_payload={"unicode": "中文", "nested": [{"number": 1.25}]},
    )
    record = commit.bind(_identity())

    assert encode_owned_restore_payload(record, commit.restore_payload) == encode_restore_payload(
        record, commit.restore_payload
    )


@pytest.mark.parametrize(
    "relative_path",
    ["data//episode.parquet", "data/./episode.parquet", "data/episode.parquet/", "data\\x"],
)
def test_committed_artifact_requires_normalized_posix_path(relative_path: str) -> None:
    with pytest.raises(ValueError, match="normalized relative POSIX"):
        CommittedArtifact(relative_path, 1)
