import json
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import (
    NasProbeRecord,
    OssArtifactStore,
    PosixArtifactStore,
    StorageError,
    StorageLocation,
    StorageNotFoundError,
    StorageScope,
    create_nas_probe,
    observe_nas_probe,
    probe_oss_store,
    remove_nas_probe,
)


def test_nas_probe_can_be_observed_through_an_independent_store_instance(
    tmp_path: Path,
) -> None:
    root = tmp_path / "nas"
    writer = PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED, create=True)
    observer = PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)

    probe = create_nas_probe(writer)
    observe_nas_probe(observer, probe)
    remove_nas_probe(writer, probe)

    with pytest.raises(StorageNotFoundError):
        observer.stat(probe.location)
    assert not (root / ".curator-probes").exists()


def test_failed_nas_probe_reclaims_payload_lock_and_empty_probe_directory(
    tmp_path: Path,
) -> None:
    class _FailingNasStore(PosixArtifactStore):
        def __init__(self, root: Path) -> None:
            super().__init__(root, scope=StorageScope.CLUSTER_SHARED, create=True)
            self.write_count = 0

        def write_control_record(
            self,
            target: StorageLocation,
            payload: bytes,
            *,
            expected_version: str | None = None,
        ) -> str:
            self.write_count += 1
            if self.write_count == 2:
                raise StorageError("simulated NAS probe failure")
            return super().write_control_record(
                target,
                payload,
                expected_version=expected_version,
            )

    root = tmp_path / "nas"
    store = _FailingNasStore(root)

    with pytest.raises(StorageError, match="simulated NAS probe failure"):
        create_nas_probe(store)

    assert not (root / ".curator-probes").exists()


def test_nas_probe_rejects_different_canonical_roots(tmp_path: Path) -> None:
    writer = PosixArtifactStore(
        tmp_path / "nas-a",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    wrong_observer = PosixArtifactStore(
        tmp_path / "nas-b",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    probe = create_nas_probe(writer)

    with pytest.raises(StorageError, match="different canonical roots"):
        observe_nas_probe(wrong_observer, probe)

    remove_nas_probe(writer, probe)


def test_oss_probe_exercises_commit_copy_and_cas_without_deleting_objects() -> None:
    class _DeleteTrackingTransport(FakeOssTransport):
        def __init__(self) -> None:
            super().__init__()
            self.delete_calls: list[str] = []

        def delete_object(self, *, bucket: str, key: str) -> None:
            self.delete_calls.append(key)
            super().delete_object(bucket=bucket, key=key)

    transport = _DeleteTrackingTransport()
    store = OssArtifactStore("oss://probe-bucket/root", transport=transport)

    result = probe_oss_store(store)

    assert result.multipart_upload is True
    assert result.conditional_replace is True
    assert result.server_side_copy is True
    assert transport.delete_calls == []
    assert len(transport.objects) == 5
    assert all(key.startswith("root/.curator-probes/") for _, key in transport.objects)


def test_oss_probe_uses_create_only_transition_cas_without_native_replace() -> None:
    transport = FakeOssTransport(conditional_replace=False)
    store = OssArtifactStore("oss://probe-bucket/root", transport=transport)

    result = probe_oss_store(store)

    assert result.conditional_replace is True
    assert len(transport.objects) == 5


def test_nas_probe_record_round_trips_through_json(tmp_path: Path) -> None:
    store = PosixArtifactStore(
        tmp_path / "nas",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    probe = create_nas_probe(store)

    encoded = json.loads(json.dumps(probe.to_dict()))

    assert NasProbeRecord.from_dict(encoded) == probe
    remove_nas_probe(store, probe)


def test_nas_probe_record_rejects_invalid_base64(tmp_path: Path) -> None:
    store = PosixArtifactStore(
        tmp_path / "nas",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    probe = create_nas_probe(store)
    encoded = probe.to_dict()
    encoded["payload_base64"] = "not base64!"

    with pytest.raises(ValueError, match="payload_base64 is invalid"):
        NasProbeRecord.from_dict(encoded)

    remove_nas_probe(store, probe)


def test_oss_probe_never_deletes_preexisting_objects() -> None:
    class _DeleteTrackingTransport(FakeOssTransport):
        def __init__(self) -> None:
            super().__init__()
            self.delete_calls: list[str] = []

        def delete_object(self, *, bucket: str, key: str) -> None:
            self.delete_calls.append(key)
            super().delete_object(bucket=bucket, key=key)

    transport = _DeleteTrackingTransport()
    transport.put_bytes(
        bucket="probe-bucket",
        key="root/data/original.parquet",
        payload=b"original",
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    store = OssArtifactStore("oss://probe-bucket/root", transport=transport)

    probe_oss_store(store)

    assert transport.delete_calls == []
    with transport.open_object(
        bucket="probe-bucket",
        key="root/data/original.parquet",
        byte_range=None,
    ) as stream:
        assert stream.read() == b"original"


def test_oss_probe_failure_retains_created_objects_without_delete_attempts() -> None:
    class _PrimaryFailureTransport(FakeOssTransport):
        def __init__(self) -> None:
            super().__init__()
            self.delete_calls: list[str] = []

        def probe_multipart(self, *, bucket: str, key: str, payload: bytes) -> None:
            raise RuntimeError("primary multipart failure")

        def delete_object(self, *, bucket: str, key: str) -> None:
            self.delete_calls.append(key)
            super().delete_object(bucket=bucket, key=key)

    transport = _PrimaryFailureTransport()
    store = OssArtifactStore("oss://probe-bucket/root", transport=transport)

    with pytest.raises(RuntimeError, match="primary multipart failure"):
        probe_oss_store(store)

    assert transport.delete_calls == []
    assert len(transport.objects) == 2
    assert all(key.startswith("root/.curator-probes/") for _, key in transport.objects)
