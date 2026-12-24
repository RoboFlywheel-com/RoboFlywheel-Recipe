"""In-memory storage provider fakes used by unit and contract tests."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from recipe.common.storage import (
    ByteRange,
    ObjectInfo,
    ObjectStoreCapabilities,
    StorageNotFoundError,
    StoragePreconditionFailedError,
    TransferBudget,
)


@dataclass
class _FakeObject:
    payload: bytes
    metadata: dict[str, str]
    etag: str


class FakeOssTransport:
    """Exact-key in-memory implementation of the narrow OSS transport protocol."""

    def __init__(
        self,
        *,
        multipart_upload: bool = True,
        conditional_create: bool = True,
        conditional_replace: bool = True,
        server_side_copy: bool = True,
        content_version: bool = True,
        transfer_budget: TransferBudget | None = None,
    ) -> None:
        self._capabilities = ObjectStoreCapabilities(
            multipart_upload=multipart_upload,
            conditional_create=conditional_create,
            conditional_replace=conditional_replace,
            server_side_copy=server_side_copy,
            content_version=content_version,
        )
        self.objects: dict[tuple[str, str], _FakeObject] = {}
        self.transfer_budget = transfer_budget
        self.delete_attempts = 0
        self.listed_prefixes: list[tuple[str, str, str]] = []
        self.opened_ranges: list[ByteRange | None] = []
        self.opened_objects: list[tuple[str, str, ByteRange | None]] = []
        self.uploaded_files: list[tuple[str, str]] = []
        self.put_objects: list[tuple[str, str]] = []
        self.copied_objects: list[tuple[str, str, str, str]] = []
        self._generation = 0

    @property
    def capabilities(self) -> ObjectStoreCapabilities:
        return self._capabilities

    def head_object(self, *, bucket: str, key: str) -> ObjectInfo:
        value = self._get(bucket, key)
        return ObjectInfo(
            size_bytes=len(value.payload),
            etag=value.etag,
            metadata=dict(value.metadata),
        )

    def list_common_prefixes(
        self,
        *,
        bucket: str,
        key_prefix: str,
        delimiter: str,
    ) -> tuple[str, ...]:
        self.listed_prefixes.append((bucket, key_prefix, delimiter))
        prefixes: set[str] = set()
        for object_bucket, key in self.objects:
            if object_bucket != bucket or not key.startswith(key_prefix):
                continue
            remainder = key[len(key_prefix) :]
            if delimiter not in remainder:
                continue
            child = remainder.split(delimiter, maxsplit=1)[0]
            if child:
                prefixes.add(f"{key_prefix}{child}{delimiter}")
        return tuple(sorted(prefixes))

    def open_object(
        self,
        *,
        bucket: str,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        value = self._get(bucket, key)
        if expected_version is not None and value.etag != expected_version:
            raise StoragePreconditionFailedError(
                f"fake object version changed before read: oss://{bucket}/{key}"
            )
        payload = value.payload
        self.opened_ranges.append(byte_range)
        self.opened_objects.append((bucket, key, byte_range))
        if byte_range is not None:
            if byte_range.end > len(payload):
                raise ValueError("requested range exceeds fake object")
            payload = payload[byte_range.start : byte_range.end]
        return io.BytesIO(payload)

    def upload_file(
        self,
        *,
        bucket: str,
        key: str,
        local_path: Path,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str:
        self.uploaded_files.append((bucket, key))
        return self._put(
            bucket,
            key,
            local_path.read_bytes(),
            metadata,
            forbid_overwrite=forbid_overwrite,
            expected_etag=None,
        )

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
        self.put_objects.append((bucket, key))
        return self._put(
            bucket,
            key,
            payload,
            metadata,
            forbid_overwrite=forbid_overwrite,
            expected_etag=expected_etag,
        )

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
        self.copied_objects.append((source_bucket, source_key, target_bucket, target_key))
        payload = self._get(source_bucket, source_key).payload
        return self._put(
            target_bucket,
            target_key,
            payload,
            metadata,
            forbid_overwrite=forbid_overwrite,
            expected_etag=None,
        )

    def delete_object(self, *, bucket: str, key: str) -> None:
        self.delete_attempts += 1
        self.objects.pop((bucket, key), None)

    def probe_multipart(self, *, bucket: str, key: str, payload: bytes) -> None:
        if not self.capabilities.multipart_upload:
            raise RuntimeError("fake multipart upload is disabled")
        self._put(
            bucket,
            key,
            payload,
            {},
            forbid_overwrite=True,
            expected_etag=None,
        )

    def corrupt(self, bucket: str, key: str, payload: bytes, *, preserve_metadata: bool) -> None:
        existing = self._get(bucket, key)
        metadata = existing.metadata if preserve_metadata else {}
        self._generation += 1
        self.objects[(bucket, key)] = _FakeObject(
            payload=payload,
            metadata=dict(metadata),
            etag=self._etag(payload),
        )

    def _put(
        self,
        bucket: str,
        key: str,
        payload: bytes,
        metadata: Mapping[str, str],
        *,
        forbid_overwrite: bool,
        expected_etag: str | None,
    ) -> str:
        coordinate = (bucket, key)
        current = self.objects.get(coordinate)
        if forbid_overwrite and current is not None:
            raise StoragePreconditionFailedError("fake object already exists")
        if expected_etag is not None and (current is None or current.etag != expected_etag):
            raise StoragePreconditionFailedError("fake ETag precondition failed")
        self._generation += 1
        etag = f"{self._etag(payload)}-{self._generation}"
        self.objects[coordinate] = _FakeObject(
            payload=payload,
            metadata=dict(metadata),
            etag=etag,
        )
        return etag

    def _get(self, bucket: str, key: str) -> _FakeObject:
        try:
            return self.objects[(bucket, key)]
        except KeyError as error:
            raise StorageNotFoundError(f"missing fake object oss://{bucket}/{key}") from error

    @staticmethod
    def _etag(payload: bytes) -> str:
        return hashlib.md5(payload, usedforsecurity=False).hexdigest()
