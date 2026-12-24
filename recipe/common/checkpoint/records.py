"""Schema-v2 completion credentials and transient recovery payloads."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, cast

import msgpack

COMPLETION_RECORD_SCHEMA_VERSION = "2"
COMPLETION_RECORD_MAX_BYTES = 320
RESTORE_PAYLOAD_SCHEMA_VERSION = "1"
_SHA256_BYTES = 32
_RECORD_STORAGE_FIELDS = {"v", "d", "a", "g", "i", "c"}
_RESTORE_STORAGE_FIELDS = {"v", "c", "p"}
_COMPACT_DATASET_ID = re.compile(r"^dataset_([0-9a-f]{32})$")


@dataclass(frozen=True, slots=True, order=True)
class CommittedArtifact:
    """One independently verifiable artifact belonging to an Episode commit."""

    relative_path: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.relative_path, str) or not self.relative_path.strip():
            raise ValueError("relative_path must be a non-empty string")
        path = PurePosixPath(self.relative_path)
        if (
            path.is_absolute()
            or "\\" in self.relative_path
            or path.as_posix() != self.relative_path
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ValueError("relative_path must be a normalized relative POSIX path")
        if (
            not isinstance(self.size_bytes, int)
            or isinstance(self.size_bytes, bool)
            or self.size_bytes < 0
        ):
            raise ValueError("size_bytes must be a non-negative integer")

    def to_dict(self) -> dict[str, object]:
        return {"relative_path": self.relative_path, "size_bytes": self.size_bytes}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CommittedArtifact:
        if set(raw) != {"relative_path", "size_bytes"}:
            raise ValueError("invalid committed artifact fields")
        return cls(
            relative_path=cast(str, raw["relative_path"]),
            size_bytes=cast(int, raw["size_bytes"]),
        )


@dataclass(frozen=True, slots=True)
class CompletionIdentity:
    """Exact execution-plan and frozen-source identity for one completion."""

    plan_fingerprint: bytes
    source_fingerprint: bytes

    def __post_init__(self) -> None:
        _require_sha256(self.plan_fingerprint, "plan_fingerprint")
        _require_sha256(self.source_fingerprint, "source_fingerprint")

    @classmethod
    def from_hex(cls, *, plan_fingerprint: str, source_fingerprint: str) -> CompletionIdentity:
        return cls(
            plan_fingerprint=_decode_sha256_hex(plan_fingerprint, "plan_fingerprint"),
            source_fingerprint=_decode_sha256_hex(source_fingerprint, "source_fingerprint"),
        )

    def to_dict(self) -> dict[str, bytes]:
        return {
            "plan_fingerprint": self.plan_fingerprint,
            "source_fingerprint": self.source_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class CompletionRecord:
    """The only durable completion schema stored in LMDB."""

    episode_uid: str
    dataset_id: str
    artifacts: tuple[CommittedArtifact, ...]
    governance_row_digest: bytes
    identity: CompletionIdentity
    commit_digest: bytes = b""
    schema_version: str = COMPLETION_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, value in (
            ("episode_uid", self.episode_uid),
            ("dataset_id", self.dataset_id),
            ("schema_version", self.schema_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.schema_version != COMPLETION_RECORD_SCHEMA_VERSION:
            raise ValueError(f"unsupported completion schema_version {self.schema_version!r}")
        if not isinstance(self.identity, CompletionIdentity):
            raise TypeError("identity must be CompletionIdentity")
        artifacts = tuple(self.artifacts)
        if any(not isinstance(item, CommittedArtifact) for item in artifacts):
            raise TypeError("artifacts must contain CommittedArtifact values")
        if tuple(sorted(artifacts)) != artifacts or len(
            {item.relative_path for item in artifacts}
        ) != len(artifacts):
            raise ValueError("artifacts must be sorted by relative_path with no duplicates")
        object.__setattr__(self, "artifacts", artifacts)
        _require_sha256(self.governance_row_digest, "governance_row_digest")
        expected = self.compute_commit_digest()
        if self.commit_digest and self.commit_digest != expected:
            raise ValueError("commit_digest does not match completion contents")
        object.__setattr__(self, "commit_digest", expected)

    def compute_commit_digest(self) -> bytes:
        episode_key = self.episode_uid.encode("utf-8")
        canonical_value = _pack_record(self, include_commit_digest=False)
        return hashlib.sha256(
            len(episode_key).to_bytes(4, byteorder="big") + episode_key + canonical_value
        ).digest()

    def to_dict(self) -> dict[str, object]:
        return {
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "commit_digest": self.commit_digest,
            "dataset_id": self.dataset_id,
            "episode_uid": self.episode_uid,
            "governance_row_digest": self.governance_row_digest,
            "identity": self.identity.to_dict(),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CompletionRecord:
        expected = {
            "artifacts",
            "commit_digest",
            "dataset_id",
            "episode_uid",
            "governance_row_digest",
            "identity",
            "schema_version",
        }
        if set(raw) != expected:
            raise ValueError("invalid completion record fields")
        artifacts_raw = raw["artifacts"]
        identity_raw = raw["identity"]
        if not isinstance(artifacts_raw, Sequence) or isinstance(artifacts_raw, (str, bytes)):
            raise ValueError("artifacts must be a sequence")
        if not isinstance(identity_raw, Mapping) or set(identity_raw) != {
            "plan_fingerprint",
            "source_fingerprint",
        }:
            raise ValueError("invalid completion identity fields")
        artifacts = []
        for item in artifacts_raw:
            if not isinstance(item, Mapping):
                raise ValueError("artifacts must contain mappings")
            artifacts.append(CommittedArtifact.from_dict(item))
        return cls(
            episode_uid=cast(str, raw["episode_uid"]),
            dataset_id=cast(str, raw["dataset_id"]),
            artifacts=tuple(artifacts),
            governance_row_digest=cast(bytes, raw["governance_row_digest"]),
            identity=CompletionIdentity(
                plan_fingerprint=cast(bytes, identity_raw["plan_fingerprint"]),
                source_fingerprint=cast(bytes, identity_raw["source_fingerprint"]),
            ),
            commit_digest=cast(bytes, raw["commit_digest"]),
            schema_version=cast(str, raw["schema_version"]),
        )


@dataclass(frozen=True, slots=True)
class CompletionCommit:
    """Worker-produced completion data before the actor binds exact-run identity."""

    episode_uid: str
    dataset_id: str
    artifacts: tuple[CommittedArtifact, ...]
    governance_row_digest: bytes
    restore_payload: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.episode_uid, str) or not self.episode_uid.strip():
            raise ValueError("episode_uid must be a non-empty string")
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string")
        artifacts = tuple(self.artifacts)
        if any(not isinstance(item, CommittedArtifact) for item in artifacts):
            raise TypeError("artifacts must contain CommittedArtifact values")
        if tuple(sorted(artifacts)) != artifacts or len(
            {item.relative_path for item in artifacts}
        ) != len(artifacts):
            raise ValueError("artifacts must be sorted by relative_path with no duplicates")
        object.__setattr__(self, "artifacts", artifacts)
        _require_sha256(self.governance_row_digest, "governance_row_digest")
        object.__setattr__(self, "restore_payload", _copy_json_mapping(self.restore_payload))

    def bind(self, identity: CompletionIdentity) -> CompletionRecord:
        return CompletionRecord(
            episode_uid=self.episode_uid,
            dataset_id=self.dataset_id,
            artifacts=self.artifacts,
            governance_row_digest=self.governance_row_digest,
            identity=identity,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "dataset_id": self.dataset_id,
            "episode_uid": self.episode_uid,
            "governance_row_digest": self.governance_row_digest,
            "restore_payload": deepcopy(self.restore_payload),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CompletionCommit:
        if set(raw) != {
            "artifacts",
            "dataset_id",
            "episode_uid",
            "governance_row_digest",
            "restore_payload",
        }:
            raise ValueError("invalid completion commit fields")
        artifacts_raw = raw["artifacts"]
        restore_payload = raw["restore_payload"]
        if not isinstance(artifacts_raw, Sequence) or isinstance(artifacts_raw, (str, bytes)):
            raise ValueError("artifacts must be a sequence")
        if not isinstance(restore_payload, Mapping):
            raise ValueError("restore_payload must be a mapping")
        artifacts = []
        for item in artifacts_raw:
            if not isinstance(item, Mapping):
                raise ValueError("artifacts must contain mappings")
            artifacts.append(CommittedArtifact.from_dict(item))
        return cls(
            episode_uid=cast(str, raw["episode_uid"]),
            dataset_id=cast(str, raw["dataset_id"]),
            artifacts=tuple(artifacts),
            governance_row_digest=cast(bytes, raw["governance_row_digest"]),
            restore_payload=dict(restore_payload),
        )


@dataclass(frozen=True, slots=True)
class CompletionLookup:
    """Authoritative completion plus optional transient finalization input."""

    record: CompletionRecord
    restore_payload: dict[str, Any] | None

    def __post_init__(self) -> None:
        if not isinstance(self.record, CompletionRecord):
            raise TypeError("record must be CompletionRecord")
        if self.restore_payload is not None:
            object.__setattr__(self, "restore_payload", _copy_json_mapping(self.restore_payload))

    def to_dict(self) -> dict[str, object]:
        return {
            "record": self.record.to_dict(),
            "restore_payload": (
                None if self.restore_payload is None else deepcopy(self.restore_payload)
            ),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CompletionLookup:
        if set(raw) != {"record", "restore_payload"}:
            raise ValueError("invalid completion lookup fields")
        record_raw = raw["record"]
        payload = raw["restore_payload"]
        if not isinstance(record_raw, Mapping):
            raise ValueError("completion lookup record must be a mapping")
        if payload is not None and not isinstance(payload, Mapping):
            raise ValueError("completion lookup restore_payload must be a mapping or null")
        return cls(
            CompletionRecord.from_dict(record_raw),
            None if payload is None else dict(payload),
        )


def encode_completion_record(record: CompletionRecord) -> bytes:
    if not isinstance(record, CompletionRecord):
        raise TypeError("record must be CompletionRecord")
    payload = _pack_record(record, include_commit_digest=True)
    if len(payload) > COMPLETION_RECORD_MAX_BYTES:
        raise ValueError(
            "completion payload exceeds the per-Episode capacity gate: "
            f"actual_bytes={len(payload)}, limit_bytes={COMPLETION_RECORD_MAX_BYTES}"
        )
    return payload


def decode_completion_record(episode_uid: str, payload: bytes) -> CompletionRecord:
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if len(payload) > COMPLETION_RECORD_MAX_BYTES:
        raise ValueError("completion payload exceeds the per-Episode capacity gate")
    try:
        raw = msgpack.unpackb(payload, raw=False, strict_map_key=True)
    except (msgpack.ExtraData, msgpack.FormatError, msgpack.StackError, ValueError) as error:
        raise ValueError(f"invalid completion MessagePack: {error}") from error
    if not isinstance(raw, Mapping) or set(raw) != _RECORD_STORAGE_FIELDS:
        raise ValueError("invalid completion storage fields")
    if raw["v"] != COMPLETION_RECORD_SCHEMA_VERSION:
        raise ValueError(f"unsupported completion schema_version {raw['v']!r}")
    identity_raw = raw["i"]
    if not isinstance(identity_raw, bytes) or len(identity_raw) != _SHA256_BYTES * 2:
        raise ValueError("invalid completion identity")
    try:
        return CompletionRecord(
            episode_uid=episode_uid,
            dataset_id=_decode_dataset_id(raw["d"]),
            artifacts=_decode_artifacts(raw["a"]),
            governance_row_digest=cast(bytes, raw["g"]),
            identity=CompletionIdentity(
                identity_raw[:_SHA256_BYTES],
                identity_raw[_SHA256_BYTES:],
            ),
            commit_digest=cast(bytes, raw["c"]),
            schema_version=cast(str, raw["v"]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid completion record: {error}") from error


def encode_restore_payload(record: CompletionRecord, payload: Mapping[str, Any]) -> bytes:
    return _pack_restore_payload(record, _copy_json_mapping(payload))


def encode_owned_restore_payload(record: CompletionRecord, payload: Mapping[str, Any]) -> bytes:
    """Validate an actor-owned JSON tree without making another full copy."""

    try:
        _require_normalized_json(payload)
    except (RecursionError, TypeError, ValueError) as error:
        raise ValueError("restore_payload must contain JSON-compatible values") from error
    return _pack_restore_payload(record, payload)


def _pack_restore_payload(record: CompletionRecord, payload: Mapping[str, Any]) -> bytes:
    return cast(
        bytes,
        msgpack.packb(
            {"v": RESTORE_PAYLOAD_SCHEMA_VERSION, "c": record.commit_digest, "p": payload},
            use_bin_type=True,
            strict_types=True,
        ),
    )


def decode_restore_payload(record: CompletionRecord, payload: bytes) -> dict[str, Any]:
    try:
        raw = msgpack.unpackb(payload, raw=False, strict_map_key=True)
    except (msgpack.ExtraData, msgpack.FormatError, msgpack.StackError, ValueError) as error:
        raise ValueError(f"invalid completion restore payload: {error}") from error
    if not isinstance(raw, Mapping) or set(raw) != _RESTORE_STORAGE_FIELDS:
        raise ValueError("invalid completion restore payload fields")
    if raw["v"] != RESTORE_PAYLOAD_SCHEMA_VERSION:
        raise ValueError(f"unsupported restore payload schema_version {raw['v']!r}")
    if raw["c"] != record.commit_digest:
        raise ValueError("restore payload does not match completion commit_digest")
    body = raw["p"]
    if not isinstance(body, Mapping):
        raise ValueError("restore payload body must be a mapping")
    return _copy_json_mapping(body)


def canonical_json_digest(value: Mapping[str, object]) -> bytes:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).digest()


def encoded_commit_wire_bytes(commit: CompletionCommit) -> int:
    return len(encode_commit_wire(commit))


def encode_commit_wire(commit: CompletionCommit) -> bytes:
    """Serialize an owned commit once for the worker-to-actor transfer."""

    if not isinstance(commit, CompletionCommit):
        raise TypeError("commit must be CompletionCommit")
    return cast(
        bytes,
        msgpack.packb(
            {
                "artifacts": [artifact.to_dict() for artifact in commit.artifacts],
                "dataset_id": commit.dataset_id,
                "episode_uid": commit.episode_uid,
                "governance_row_digest": commit.governance_row_digest,
                "restore_payload": commit.restore_payload,
            },
            use_bin_type=True,
            strict_types=True,
        ),
    )


def decode_commit_wire(payload: bytes) -> CompletionCommit:
    """Validate and take ownership of an actor-local decoded commit."""

    if not isinstance(payload, bytes):
        raise TypeError("completion wire payload must be bytes")
    try:
        raw = msgpack.unpackb(payload, raw=False, strict_map_key=False)
    except (msgpack.ExtraData, msgpack.FormatError, msgpack.StackError, ValueError) as error:
        raise ValueError(f"invalid completion commit MessagePack: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError("completion commit wire payload must be a mapping")
    return CompletionCommit.from_dict(raw)


def _pack_record(record: CompletionRecord, *, include_commit_digest: bool) -> bytes:
    return cast(
        bytes,
        msgpack.packb(
            {
                "v": record.schema_version,
                "d": _encode_dataset_id(record.dataset_id),
                "a": _encode_artifacts(record.artifacts),
                "g": record.governance_row_digest,
                "i": record.identity.plan_fingerprint + record.identity.source_fingerprint,
                "c": record.commit_digest if include_commit_digest else b"",
            },
            use_bin_type=True,
            strict_types=True,
        ),
    )


def _encode_dataset_id(dataset_id: str) -> str | bytes:
    match = _COMPACT_DATASET_ID.fullmatch(dataset_id)
    return dataset_id if match is None else bytes.fromhex(match.group(1))


def _decode_dataset_id(raw: object) -> str:
    if isinstance(raw, str) and raw.strip():
        return raw
    if isinstance(raw, bytes) and len(raw) == 16:
        return f"dataset_{raw.hex()}"
    raise ValueError("invalid completion dataset_id")


def _encode_artifacts(
    artifacts: tuple[CommittedArtifact, ...],
) -> list[list[str | int]]:
    encoded: list[list[str | int]] = []
    previous_path = ""
    for artifact in artifacts:
        prefix_length = _common_prefix_length(previous_path, artifact.relative_path)
        encoded.append(
            [
                prefix_length,
                artifact.relative_path[prefix_length:],
                artifact.size_bytes,
            ]
        )
        previous_path = artifact.relative_path
    return encoded


def _decode_artifacts(raw: object) -> tuple[CommittedArtifact, ...]:
    if not isinstance(raw, list):
        raise ValueError("invalid completion artifacts")
    artifacts: list[CommittedArtifact] = []
    previous_path = ""
    for item in raw:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("invalid completion artifacts")
        prefix_length, suffix, size_bytes = item
        if (
            not isinstance(prefix_length, int)
            or isinstance(prefix_length, bool)
            or prefix_length < 0
            or prefix_length > len(previous_path)
            or not isinstance(suffix, str)
        ):
            raise ValueError("invalid completion artifact path encoding")
        relative_path = previous_path[:prefix_length] + suffix
        artifacts.append(CommittedArtifact(relative_path, cast(int, size_bytes)))
        previous_path = relative_path
    return tuple(artifacts)


def _common_prefix_length(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _copy_json_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("restore_payload must be a mapping")
    try:
        copied = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("restore_payload must contain JSON-compatible values") from error
    return cast(dict[str, Any], copied)


def _require_normalized_json(value: object) -> None:
    if value is None or type(value) in {str, int, bool}:
        return
    if type(value) is float:
        if math.isfinite(value):
            return
        raise ValueError("non-finite JSON number")
    if type(value) is list:
        for item in value:
            _require_normalized_json(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("JSON object key must be a string")
            _require_normalized_json(item)
        return
    raise TypeError("value is not a normalized JSON type")


def _decode_sha256_hex(value: str, name: str) -> bytes:
    if not isinstance(value, str) or len(value) != _SHA256_BYTES * 2:
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest") from error
    _require_sha256(decoded, name)
    return decoded


def _require_sha256(value: bytes, name: str) -> None:
    if not isinstance(value, bytes) or len(value) != _SHA256_BYTES:
        raise ValueError(f"{name} must be a 32-byte SHA-256 digest")
