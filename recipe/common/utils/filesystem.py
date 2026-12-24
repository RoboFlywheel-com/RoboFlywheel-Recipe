"""Small durable-filesystem primitives shared across subsystems."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def fsync_directory(path: Path, *, ignore_open_errors: bool = False) -> None:
    """Persist directory entries, optionally tolerating filesystems that cannot open them."""

    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        if ignore_open_errors:
            return
        raise
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sha256_file(path: Path) -> str:
    """Hash a local file in bounded chunks, returning the lowercase hex digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
