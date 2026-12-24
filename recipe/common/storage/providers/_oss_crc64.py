"""Optional CRC64/XZ acceleration for an untouched OSS response adapter."""

from __future__ import annotations

import ctypes
import ctypes.util
from collections.abc import Callable
from typing import Any

Crc64Update = Callable[[bytes, int], int]


def load_crc64_update() -> Crc64Update | None:
    """Load the system liblzma ABI, or retain SDK CRC when it is unavailable.

    CDLL calls release the GIL. CRC64/XZ has the same reflected polynomial,
    initial state and final XOR as oss2; the public ABI supports incremental CRC.
    A loaded implementation that fails the known-answer check is an error.
    """
    path = ctypes.util.find_library("lzma")
    if path is None:
        return None
    try:
        library = ctypes.CDLL(path)
        native = library.lzma_crc64
    except (OSError, AttributeError):
        return None
    native.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
    native.restype = ctypes.c_uint64

    def update(data: bytes, crc: int) -> int:
        return int(native(data, len(data), crc))

    if (
        update(b"", 0) != 0
        or update(b"123456789", 0) != 0x995DC9BBDF1939FA
        or update(b"56789", update(b"1234", 0)) != 0x995DC9BBDF1939FA
    ):
        raise RuntimeError("liblzma CRC64 does not match the OSS CRC64/XZ algorithm")
    return update


class _Crc64:
    def __init__(self, update: Crc64Update) -> None:
        self._update = update
        self.crc = 0

    def __call__(self, data: bytes) -> None:
        self.crc = self._update(data, self.crc)


def accelerate_response_crc(result: Any, sdk: Any, update: Crc64Update) -> bool:
    """Replace only the CRC callback of the certified, unread SDK response.

    Unknown SDKs, encrypted/discarding streams and externally injected clients
    retain their SDK behavior. No SDK global or upload callback is changed.
    """
    if getattr(sdk, "__version__", None) != "2.19.1":
        return False
    if type(result) is not sdk.models.GetObjectResult:
        return False
    adapter = result.stream
    if (
        type(adapter) is not sdk.utils._FileLikeAdapter
        or type(adapter.crc_callback) is not sdk.utils.Crc64
        or adapter.crc_callback.crc != 0
        or adapter.read_all
        or adapter.offset != 0
        or adapter.discard != 0
        or adapter.cipher_callback is not None
    ):
        return False
    adapter.crc_callback = _Crc64(update)
    return True
