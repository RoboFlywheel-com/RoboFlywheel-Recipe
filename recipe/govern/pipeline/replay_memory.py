"""Attempt-owned, bounded file-byte transport for checkpoint replay."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import uuid4

from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ByteRange
from recipe.common.storage.errors import (
    StorageNotFoundError,
    StoragePreconditionFailedError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.object import ObjectArtifactStore, ObjectInfo, ObjectStoreCapabilities
from recipe.govern.governance.range_replay import ReplayRangeCapacityError

_CHUNK_BYTES = 2 * 1024**2


class ReplayByteOwner:
    """Own bytes independently of producer Workers; the checkpoint stays durable."""

    def __init__(self, budget_bytes: int) -> None:
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("replay byte budget must be positive")
        self.budget_bytes = budget_bytes
        self.objects: dict[str, tuple[bytearray, ObjectInfo]] = {}
        self.uploads: dict[str, tuple[str, bytearray, dict[str, str], int]] = {}
        self.reserved_bytes = self.peak_bytes = self.transferred_bytes = 0
        self.released_objects = 0

    @staticmethod
    def _charge(size: int) -> int:
        # Include an RPC/object-store copy and bounded per-object bookkeeping.
        return 2 * size + 4096

    def begin(self, key: str, size: int, metadata: dict[str, str]) -> str:
        if type(size) is not int or size < 0:
            raise ValueError("replay object size must be non-negative")
        amount = self._charge(size)
        if self.reserved_bytes + amount > self.budget_bytes:
            raise ReplayRangeCapacityError("replay file bytes exceed the shared memory lease")
        token = uuid4().hex
        self.uploads[token] = key, bytearray(size), metadata, 0
        self.reserved_bytes += amount
        self.peak_bytes = max(self.peak_bytes, self.reserved_bytes)
        return token

    def append(self, token: str, offset: int, block: bytes) -> None:
        key, data, metadata, written = self.uploads[token]
        if offset != written or not 0 < len(block) <= min(_CHUNK_BYTES, len(data) - offset):
            raise DataInvariantError(
                "replay byte upload is out of order or exceeds its reservation"
            )
        data[offset : offset + len(block)] = block
        self.uploads[token] = key, data, metadata, written + len(block)

    def finish(self, token: str) -> str:
        key, data, metadata, written = self.uploads[token]
        if written != len(data):
            raise DataInvariantError("replay byte upload is incomplete")
        digest = hashlib.sha256(data).hexdigest()
        if metadata.get("sha256") != digest:
            raise DataInvariantError("replay byte upload differs from its declared SHA256")
        if key in self.objects:
            if self.objects[key][1].etag != digest:
                raise StoragePreconditionFailedError("replay key already holds different bytes")
            self.abort(token)
            return digest
        self.objects[key] = data, ObjectInfo(len(data), digest, metadata)
        del self.uploads[token]
        return digest

    def abort(self, token: str) -> None:
        value = self.uploads.pop(token, None)
        if value is not None:
            self.reserved_bytes -= self._charge(len(value[1]))

    def head(self, key: str) -> ObjectInfo:
        if key not in self.objects:
            raise StorageNotFoundError(f"replay memory object is unavailable: {key}")
        return self.objects[key][1]

    def read(self, key: str, offset: int, length: int, version: str) -> bytes:
        info = self.head(key)
        if info.etag != version:
            raise StoragePreconditionFailedError("replay memory object version differs")
        if not 0 <= offset <= info.size_bytes or not 0 < length <= _CHUNK_BYTES:
            raise ValueError("invalid replay byte range")
        block = bytes(self.objects[key][0][offset : offset + length])
        self.transferred_bytes += len(block)
        return block

    def remove(self, keys: tuple[str, ...]) -> None:
        for key in keys:
            value = self.objects.pop(key, None)
            if value is not None:
                self.reserved_bytes -= self._charge(len(value[0]))
                self.released_objects += 1

    def snapshot(self) -> dict[str, int]:
        return {
            "reserved_bytes": self.reserved_bytes,
            "peak_bytes": self.peak_bytes,
            "objects": len(self.objects),
            "uploads": len(self.uploads),
            "transferred_bytes": self.transferred_bytes,
            "budget_bytes": self.budget_bytes,
            "released_objects": self.released_objects,
        }

    def clear(self) -> int:
        count = len(self.objects) + len(self.uploads)
        self.objects.clear()
        self.uploads.clear()
        self.reserved_bytes = 0
        self.released_objects += count
        return count


class _ReplayReader(io.RawIOBase):
    def __init__(self, owner: Any, key: str, version: str, start: int, end: int) -> None:
        self.owner, self.key, self.version = owner, key, version
        self.offset, self.end = start, end

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        import ray

        amount = min(len(buffer), self.end - self.offset, _CHUNK_BYTES)
        if amount <= 0:
            return 0
        block = ray.get(self.owner.read.remote(self.key, self.offset, amount, self.version))
        if not isinstance(block, bytes) or len(block) != amount:
            raise DataInvariantError("replay memory read differs from the reserved range")
        buffer[:amount] = block
        self.offset += amount
        return amount


@dataclass(frozen=True, slots=True)
class ReplayMemory:
    """Serializable access to one attempt's Actor; never registered as a provider."""

    owner: Any
    root_uri: str

    def build(self) -> ObjectArtifactStore:
        return ObjectArtifactStore(self.root_uri, transport=_ReplayTransport(self.owner))


class _ReplayTransport:
    capabilities = ObjectStoreCapabilities(False, True, False, False)

    def __init__(self, owner: Any) -> None:
        self.owner = owner

    def head_object(self, *, bucket: str, key: str) -> ObjectInfo:
        import ray

        return cast(ObjectInfo, ray.get(self.owner.head.remote(key)))

    def open_object(
        self,
        *,
        bucket: str,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        info = self.head_object(bucket=bucket, key=key)
        if expected_version is not None and info.etag != expected_version:
            raise StoragePreconditionFailedError("replay memory object version differs")
        start, end = (
            (0, info.size_bytes) if byte_range is None else (byte_range.start, byte_range.end)
        )
        return cast(
            BinaryIO, io.BufferedReader(_ReplayReader(self.owner, key, info.etag, start, end))
        )

    def upload_file(
        self,
        *,
        bucket: str,
        key: str,
        local_path: Path,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str:
        import ray

        token = ray.get(self.owner.begin.remote(key, local_path.stat().st_size, dict(metadata)))
        try:
            offset = 0
            with local_path.open("rb") as stream:
                while block := stream.read(_CHUNK_BYTES):
                    ray.get(self.owner.append.remote(token, offset, block))
                    offset += len(block)
            return cast(str, ray.get(self.owner.finish.remote(token)))
        finally:
            ray.get(self.owner.abort.remote(token))

    def delete_object(self, *, bucket: str, key: str) -> None:
        import ray

        ray.get(self.owner.remove.remote((key,)))

    def list_common_prefixes(
        self, *, bucket: str, key_prefix: str, delimiter: str
    ) -> tuple[str, ...]:
        raise UnsupportedStorageCapabilityError("replay memory has no discovery namespace")

    def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
        expected_etag: str | None,
    ) -> str:
        raise UnsupportedStorageCapabilityError("replay memory has no control records")

    def copy_object(
        self,
        *,
        source_bucket: str,
        source_key: str,
        target_bucket: str,
        target_key: str,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str:
        raise UnsupportedStorageCapabilityError("replay memory has no provider-side copy")

    def probe_multipart(self, *, bucket: str, key: str, payload: bytes) -> None:
        raise UnsupportedStorageCapabilityError("replay memory has no multipart provider")
