"""Small streaming helpers shared by storage providers."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, BinaryIO

from recipe.common.storage.models import ArtifactIdentity

_CHUNK_SIZE = 1024 * 1024


def compute_file_identity(path: str | Path) -> ArtifactIdentity:
    """Stream a local regular file and return its strong identity."""

    candidate = Path(path)
    if not candidate.exists():
        raise FileNotFoundError(f"local commit source does not exist: {candidate}")
    if not candidate.is_file():
        raise ValueError(f"local commit source must be a regular file: {candidate}")
    digest = hashlib.sha256()
    size_bytes = 0
    with candidate.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
            size_bytes += len(chunk)
            digest.update(chunk)
    return ArtifactIdentity(size_bytes=size_bytes, sha256=digest.hexdigest())


def compute_stream_identity(stream: BinaryIO) -> ArtifactIdentity:
    """Consume a binary stream and return its strong identity."""

    digest = hashlib.sha256()
    size_bytes = 0
    for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
        size_bytes += len(chunk)
        digest.update(chunk)
    return ArtifactIdentity(size_bytes=size_bytes, sha256=digest.hexdigest())


class BoundedReader(io.RawIOBase):
    """Readable wrapper that exposes at most a fixed number of bytes."""

    def __init__(self, stream: BinaryIO, length: int) -> None:
        super().__init__()
        self._stream = stream
        self._remaining = length

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        if self._remaining <= 0:
            return 0
        view = memoryview(buffer)
        requested = min(len(view), self._remaining)
        data = self._stream.read(requested)
        if not data:
            return 0
        view[: len(data)] = data
        self._remaining -= len(data)
        return len(data)

    def close(self) -> None:
        if not self.closed:
            self._stream.close()
        super().close()
