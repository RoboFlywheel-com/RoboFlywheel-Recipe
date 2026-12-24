from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import (
    ArtifactConflictError,
    ArtifactIdentity,
    ArtifactStore,
    ByteRange,
    ControlRecordConflictError,
    OssArtifactStore,
    PolicyObjectArtifactStore,
    PosixArtifactStore,
    StorageBackend,
    StorageDeletionProhibitedError,
    StorageNotFoundError,
    StoragePolicy,
    StoragePreconditionFailedError,
    StorageRole,
    StorageScope,
    StoreCapability,
    VerificationLevel,
    VerificationStatus,
)


@pytest.fixture(params=["posix", "oss", "second_object"])
def artifact_store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[ArtifactStore]:
    if request.param == "posix":
        yield PosixArtifactStore(
            tmp_path / "store",
            scope=StorageScope.NODE_LOCAL,
            create=True,
        )
        return
    if request.param == "oss":
        yield OssArtifactStore(
            "oss://contract-bucket/root",
            transport=FakeOssTransport(),
        )
        return
    yield PolicyObjectArtifactStore(
        "blobx://contract-bucket/root",
        transport=FakeOssTransport(),
        scheme="blobx",
        policy=StoragePolicy(prohibited_write_prefixes=()),
    )


def test_create_or_verify_read_range_copy_and_remove(
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    payload = b"0123456789-immutable-payload"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    identity = _identity(payload)
    target = artifact_store.resolve("objects/source.bin", role=StorageRole.ARTIFACT)

    first = artifact_store.commit_file(source, target, identity, kind="binary")
    second = artifact_store.commit_file(source, target, identity, kind="binary")

    assert first.location == second.location
    assert first.identity == identity
    assert artifact_store.stat(target).size_bytes == len(payload)
    with artifact_store.open_reader(target) as stream:
        assert stream.read() == payload
    with artifact_store.open_reader(target, byte_range=ByteRange(3, 9)) as stream:
        assert stream.read() == payload[3:9]
    existence = artifact_store.verify(first, level=VerificationLevel.EXISTENCE)
    identity_verification = artifact_store.verify(first)
    content_verification = artifact_store.verify(first, level=VerificationLevel.CONTENT)
    assert existence.valid is True
    assert existence.status is VerificationStatus.PRESENT_UNVERIFIED
    assert identity_verification.valid is True
    assert identity_verification.status is VerificationStatus.VERIFIED
    assert content_verification.valid is True
    assert content_verification.status is VerificationStatus.VERIFIED

    copied_target = artifact_store.resolve("objects/copied.bin", role=StorageRole.EXPORT)
    copied = artifact_store.copy_committed(first, copied_target, identity)
    assert copied.source_identity == identity
    assert artifact_store.verify(copied, level=VerificationLevel.CONTENT).valid is True

    if StoreCapability.EXACT_KEY_DELETE not in artifact_store.output_capabilities:
        with pytest.raises(StorageDeletionProhibitedError, match="deletion is prohibited"):
            artifact_store.remove(copied, reason="contract test cleanup")
        assert artifact_store.verify(copied, level=VerificationLevel.EXISTENCE).valid is True
    else:
        artifact_store.remove(copied, reason="contract test cleanup")
        missing = artifact_store.verify(copied, level=VerificationLevel.EXISTENCE)
        assert missing.valid is False
        assert missing.status is VerificationStatus.MISSING
        with pytest.raises(StorageNotFoundError):
            artifact_store.stat(copied_target)


def test_replace_file_overwrites_same_key_with_new_verified_content(
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    target = artifact_store.resolve("objects/replaceable.bin", role=StorageRole.GOVERNANCE)
    source = tmp_path / "replaceable.bin"

    source.write_bytes(b"first")
    first = artifact_store.replace_file(source, target, _identity(b"first"), kind="sidecar")
    source.write_bytes(b"second-version")
    second = artifact_store.replace_file(
        source,
        target,
        _identity(b"second-version"),
        kind="sidecar",
    )

    assert first.location == second.location == target
    assert first.identity == _identity(b"first")
    assert second.identity == _identity(b"second-version")
    with artifact_store.open_reader(target) as stream:
        assert stream.read() == b"second-version"
    assert artifact_store.verify(second, level=VerificationLevel.CONTENT).valid is True


def test_exact_version_read_rejects_replaced_object(
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    target = artifact_store.resolve("objects/frozen.bin", role=StorageRole.ARTIFACT)
    source = tmp_path / "frozen.bin"
    source.write_bytes(b"frozen-v1")
    first = artifact_store.replace_file(source, target, _identity(b"frozen-v1"))

    with artifact_store.open_reader(target, expected_version=first.version) as stream:
        assert stream.read() == b"frozen-v1"

    source.write_bytes(b"frozen-v2")
    artifact_store.replace_file(source, target, _identity(b"frozen-v2"))

    with pytest.raises(StoragePreconditionFailedError):
        artifact_store.open_reader(target, expected_version=first.version)


def test_same_identity_replace_is_idempotent_for_object_storage(
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    target = artifact_store.resolve("objects/frozen-same.bin", role=StorageRole.ARTIFACT)
    source = tmp_path / "frozen-same.bin"
    source.write_bytes(b"same-content")
    first = artifact_store.replace_file(source, target, _identity(b"same-content"))
    repeated = artifact_store.replace_file(source, target, _identity(b"same-content"))

    verification = artifact_store.verify(first, level=VerificationLevel.CONTENT)

    if artifact_store.backend is StorageBackend.OBJECT:
        assert repeated.version == first.version
        assert verification.valid is True
        assert verification.status is VerificationStatus.VERIFIED
    else:
        assert verification.valid is False
        assert verification.status is VerificationStatus.CONFLICT
        assert "version" in (verification.message or "")


def test_create_or_verify_rejects_same_key_with_different_content(
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    target = artifact_store.resolve("objects/conflict.bin", role=StorageRole.ARTIFACT)
    first = tmp_path / "first.bin"
    first.write_bytes(b"first")
    artifact_store.commit_file(first, target, _identity(b"first"))
    second = tmp_path / "second.bin"
    second.write_bytes(b"other")

    with pytest.raises(ArtifactConflictError, match="different"):
        artifact_store.commit_file(second, target, _identity(b"other"))


def test_control_record_requires_create_or_compare_and_swap(
    artifact_store: ArtifactStore,
) -> None:
    target = artifact_store.resolve(
        "catalog/current.json",
        role=StorageRole.RELEASE_CATALOG,
    )

    first_version = artifact_store.write_control_record(target, b'{"version":1}\n')
    with pytest.raises(ControlRecordConflictError):
        artifact_store.write_control_record(target, b'{"lost":true}\n')
    second_version = artifact_store.write_control_record(
        target,
        b'{"version":2}\n',
        expected_version=first_version,
    )

    observed = artifact_store.read_control_record(target)
    assert observed.payload == b'{"version":2}\n'
    assert observed.version == second_version
    with pytest.raises(ControlRecordConflictError):
        artifact_store.write_control_record(
            target,
            b'{"version":3}\n',
            expected_version=first_version,
        )


def _identity(payload: bytes) -> ArtifactIdentity:
    return ArtifactIdentity(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
