from __future__ import annotations

import io
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from recipe.common.storage.providers import _oss_crc64 as crc


class Response:
    def __init__(self, data: bytes):
        self.status = 200
        self.headers = {"Content-Length": str(len(data)), "ETag": '"version"'}
        self.request_id = "test"
        self.response = io.BytesIO(data)

    def read(self, amt=None):
        return self.response.read(-1 if amt is None else amt)


@pytest.fixture
def sdk():
    return pytest.importorskip("oss2")


@pytest.fixture
def native():
    result = crc.load_crc64_update()
    if result is None:
        pytest.skip("optional system liblzma unavailable")
    return result


@pytest.mark.parametrize("size", [0, 1, 7, 4095, 4096, 4097, 1048577])
@pytest.mark.parametrize("initial", [0, 1, 2**64 - 1])
def test_native_crc_matches_sdk_incrementally(sdk, native, size, initial):
    data = random.Random(size).randbytes(size)
    expected = sdk.utils.Crc64(initial)
    observed = initial
    for i in range(0, size, 4096):
        block = data[i : i + 4096]
        expected(block)
        observed = native(block, observed)
        assert observed == expected.crc
    assert native(b"", observed) == expected.crc


def test_native_crc_independent_concurrent_streams(sdk, native):
    inputs = [random.Random(i).randbytes(100000 + i) for i in range(16)]

    def check(data):
        expected = sdk.utils.Crc64()
        expected(data)
        return native(data, 0) == expected.crc

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(check, inputs))


@pytest.mark.parametrize("sizes", [[1, 7, 8192, None], [0, 65536, 1, None]])
def test_sdk_response_crc_and_bytes_unchanged(sdk, native, sizes):
    data = bytes(range(256)) * 257
    before = sdk.models.GetObjectResult(Response(data), crc_enabled=True)
    after = sdk.models.GetObjectResult(Response(data), crc_enabled=True)
    assert crc.accelerate_response_crc(after, sdk, native)
    for size in sizes:
        assert after.read(size) == before.read(size)
        assert after.client_crc == before.client_crc
    assert after.read() == before.read() == b""
    assert after.client_crc == before.client_crc
    after.close()
    before.close()
    assert after.resp.response.closed and before.resp.response.closed


@pytest.mark.parametrize("case", ["version", "disabled", "consumed", "discard", "cipher", "seed"])
def test_unknown_or_modified_sdk_stream_is_unchanged(sdk, native, case):
    result = sdk.models.GetObjectResult(Response(b"abcdef"), crc_enabled=case != "disabled")
    version = sdk if case != "version" else SimpleNamespace(__version__="future")
    if case == "consumed":
        result.read(1)
    elif case == "discard":
        result.stream.discard = 1
    elif case == "cipher":
        result.stream.cipher_callback = lambda data: data
    elif case == "seed":
        result.stream.crc_callback = sdk.utils.Crc64(5)
    original = getattr(result.stream, "crc_callback", None)
    assert not crc.accelerate_response_crc(result, version, native)
    assert getattr(result.stream, "crc_callback", None) is original
    result.close()


@pytest.mark.parametrize("fault", ["missing", "load", "symbol"])
def test_unavailable_native_retains_sdk(monkeypatch, fault):
    monkeypatch.setattr(
        crc.ctypes.util, "find_library", lambda name: None if fault == "missing" else "test"
    )

    def load(path):
        if fault == "load":
            raise OSError("missing optional library")
        return SimpleNamespace()

    monkeypatch.setattr(crc.ctypes, "CDLL", load)
    assert crc.load_crc64_update() is None


def test_loaded_wrong_crc_fails_loudly(monkeypatch):
    monkeypatch.setattr(crc.ctypes.util, "find_library", lambda name: "test")
    monkeypatch.setattr(
        crc.ctypes, "CDLL", lambda path: SimpleNamespace(lzma_crc64=lambda *args: 0)
    )
    with pytest.raises(RuntimeError, match="does not match"):
        crc.load_crc64_update()
