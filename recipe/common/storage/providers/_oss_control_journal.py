"""Streaming, hash-linked OSS control journal framing (not an Artifact format)."""

from __future__ import annotations

import hashlib
import io
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO, Protocol, runtime_checkable

from recipe.common.storage.errors import StorageError
from recipe.common.storage.models import ControlRecord

MAGIC = b"RFW-OSS-CONTROL-JOURNAL\x00\x01\n"
_HEADER = struct.Struct(">QQ32s")
_ZERO = bytes(32)


@dataclass(frozen=True, slots=True)
class JournalState:
    record: ControlRecord
    position: int
    count: int
    digest: bytes
    crc64: int


@runtime_checkable
class JournalTransport(Protocol):
    @property
    def supports_control_journal(self) -> bool: ...

    def read_control_state(self, *, bucket: str, key: str) -> ControlRecord | JournalState: ...

    def append_control_bytes(
        self, *, bucket: str, key: str, payload: bytes, position: int, crc64: int
    ) -> None: ...


def journal_version(position: int, checksum: bytes) -> str:
    return f"oss-append-v1:{position}:{checksum.hex()}"


def encode_append(payload: bytes, previous: JournalState | None) -> tuple[bytes, str]:
    if not isinstance(payload, bytes):
        raise TypeError("control-record payload must be bytes")
    count = 1 if previous is None else previous.count + 1
    prior = _ZERO if previous is None else previous.digest
    frame = _HEADER.pack(len(payload), count, prior) + payload
    checksum = hashlib.sha256(frame).digest()
    data = (MAGIC if previous is None else b"") + frame + checksum
    position = len(data) + (0 if previous is None else previous.position)
    return data, journal_version(position, checksum)


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            raise StorageError("OSS control journal is truncated")
        chunks.extend(chunk)
    return bytes(chunks)


class _JournalReader(io.RawIOBase):
    """Adapt SDK read-only responses without taking ownership of their lifecycle."""

    def __init__(self, source: BinaryIO) -> None:
        self._source = source

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        data = self._source.read(min(len(buffer), 1024 * 1024))
        buffer[: len(data)] = data
        return len(data)


def read_journal(stream: BinaryIO, length: int) -> JournalState:
    """Coalesce transport reads while validating every byte of the complete history."""
    with io.BufferedReader(_JournalReader(stream), buffer_size=64 * 1024) as buffered:
        return _read_journal(buffered, length)


def _read_journal(stream: BinaryIO, length: int) -> JournalState:
    """Validate every frame, retaining only one control payload, never all history."""
    if type(length) is not int or length < len(MAGIC) + _HEADER.size + 32:
        raise StorageError("OSS control journal length is invalid")
    if _read_exact(stream, len(MAGIC)) != MAGIC:
        raise StorageError("OSS control journal magic/version is invalid")
    position, count, prior, payload = len(MAGIC), 0, _ZERO, b""
    while position < length:
        if length - position < _HEADER.size + 32:
            raise StorageError("OSS control journal frame is truncated")
        header = _read_exact(stream, _HEADER.size)
        size, sequence, predecessor = _HEADER.unpack(header)
        if sequence != count + 1 or predecessor != prior:
            raise StorageError("OSS control journal sequence/predecessor differs")
        if size > length - position - _HEADER.size - 32:
            raise StorageError("OSS control journal payload length is invalid")
        checksum = hashlib.sha256(header)
        with io.BytesIO() as body:
            remaining = size
            while remaining:
                chunk = _read_exact(stream, min(remaining, 1024 * 1024))
                checksum.update(chunk)
                body.write(chunk)
                remaining -= len(chunk)
            payload = body.getvalue()
        observed = _read_exact(stream, 32)
        if observed != checksum.digest():
            raise StorageError("OSS control journal frame checksum differs")
        prior = observed
        position += _HEADER.size + size + 32
        count += 1
    if stream.read(1):
        raise StorageError("OSS control journal exceeds its response length")
    return JournalState(
        record=ControlRecord(payload=payload, version=journal_version(position, prior)),
        position=position,
        count=count,
        digest=prior,
        crc64=0,
    )
