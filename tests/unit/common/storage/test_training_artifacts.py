import os
from contextlib import contextmanager

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import ObjectArtifactStore, PosixArtifactStore, StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_local_file_single_content_read_and_corruption(tmp_path, monkeypatch, backend):
    store = (
        PosixArtifactStore(tmp_path / "store", create=True, scope=StorageScope.CLUSTER_SHARED)
        if backend == "posix"
        else ObjectArtifactStore("oss://test/sample", transport=FakeOssTransport())
    )
    artifacts = TrainingArtifacts(StoreSet({"output": store}), "output", tmp_path / "scratch")
    path = tmp_path / "data"
    path.write_bytes(b"correct bytes")
    ref = artifacts.commit_file("data", path)
    calls = []
    original = store.open_reader

    @contextmanager
    def reader(*args, **kwargs):
        calls.append(args)
        with original(*args, **kwargs) as stream:
            yield stream

    monkeypatch.setattr(store, "open_reader", reader)
    with artifacts.local_file(ref) as local:
        assert local.read_bytes() == b"correct bytes"
    assert len(calls) == 1
    if backend == "posix":
        target = tmp_path / "store/data"
        before = target.stat()
        target.write_bytes(b"corrupt bytes")
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(ValueError, match="content identity"), artifacts.local_file(ref):
            pytest.fail("exposed corrupt local file")
