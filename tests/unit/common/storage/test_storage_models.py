from pathlib import Path

import pytest

from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactState,
    ProducerIdentity,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
    canonicalize_uri,
)


def test_artifact_ref_round_trips_persistent_storage_identity(tmp_path: Path) -> None:
    location = StorageLocation(
        uri=(tmp_path / "artifact.bin").resolve().as_uri(),
        backend=StorageBackend.POSIX,
        scope=StorageScope.CLUSTER_SHARED,
        role=StorageRole.SNAPSHOT,
    )
    ref = ArtifactRef(
        location=location,
        kind="snapshot-shard",
        size_bytes=5,
        sha256="a" * 64,
        state=ArtifactState.COMMITTED,
        version="opaque-version",
        producer=ProducerIdentity(
            run_id="run-1",
            stage_name="snapshot",
            task_id="task-2",
            attempt_id="attempt-1",
        ),
        source_identity=ArtifactIdentity(size_bytes=4, sha256="b" * 64),
    )

    assert ArtifactRef.from_dict(ref.to_dict()) == ref


def test_committed_artifact_requires_strong_identity() -> None:
    location = StorageLocation(
        uri="oss://example-bucket/artifacts/source.mp4",
        backend=StorageBackend.OBJECT,
        scope=StorageScope.SERVICE_SHARED,
        role=StorageRole.ARTIFACT,
    )

    with pytest.raises(ValueError, match="require sha256"):
        ArtifactRef(
            location=location,
            kind="video",
            size_bytes=10,
            state=ArtifactState.COMMITTED,
        )

    unverified = ArtifactRef(
        location=location,
        kind="video",
        size_bytes=10,
        state=ArtifactState.PRESENT_UNVERIFIED,
    )
    assert unverified.identity is None


def test_storage_uri_canonicalization_rejects_credentials_and_path_escape(
    tmp_path: Path,
) -> None:
    assert (
        canonicalize_uri(
            "oss://example-bucket/path/episode%2001.mp4",
            backend=StorageBackend.OBJECT,
        )
        == "oss://example-bucket/path/episode%2001.mp4"
    )
    assert canonicalize_uri(tmp_path.resolve().as_uri(), backend=StorageBackend.POSIX) == (
        tmp_path.resolve().as_uri()
    )

    with pytest.raises(ValueError, match="credentials"):
        canonicalize_uri(
            "oss://access:secret@example-bucket/key",
            backend=StorageBackend.OBJECT,
        )
    with pytest.raises(ValueError, match="normalized relative"):
        canonicalize_uri(
            "oss://example-bucket/path/../escape",
            backend=StorageBackend.OBJECT,
        )


def test_object_uri_trailing_slash_is_normalized() -> None:
    expected = "oss://example-bucket/data/sample"
    assert canonicalize_uri(expected, backend=StorageBackend.OBJECT) == expected
    assert canonicalize_uri(f"{expected}/", backend=StorageBackend.OBJECT) == expected
    assert canonicalize_uri(f"{expected}//", backend=StorageBackend.OBJECT) == expected
    assert (
        canonicalize_uri("oss://example-bucket", backend=StorageBackend.OBJECT)
        == "oss://example-bucket/"
    )
    assert (
        canonicalize_uri("oss://example-bucket/", backend=StorageBackend.OBJECT)
        == "oss://example-bucket/"
    )
    with pytest.raises(ValueError, match="normalized relative"):
        canonicalize_uri("oss://example-bucket/a//b", backend=StorageBackend.OBJECT)


def test_storage_keys_reject_backslashes() -> None:
    with pytest.raises(ValueError, match="backslashes"):
        canonicalize_uri(
            "oss://example-bucket/path%5Cescape.bin",
            backend=StorageBackend.OBJECT,
        )


def test_oss_store_preserves_canonical_encoded_root_uri() -> None:
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage import OssArtifactStore

    store = OssArtifactStore(
        "oss://example-bucket/prefix%20with%20spaces",
        transport=FakeOssTransport(),
    )

    assert store.root_uri == "oss://example-bucket/prefix%20with%20spaces"
    assert (
        store.resolve("artifact.bin", role=StorageRole.ARTIFACT).uri
        == "oss://example-bucket/prefix%20with%20spaces/artifact.bin"
    )


@pytest.mark.parametrize(
    "backend,scope,uri",
    [
        (StorageBackend.POSIX, StorageScope.NODE_LOCAL, "file:///tmp/version-test"),
        (StorageBackend.POSIX, StorageScope.CLUSTER_SHARED, "file:///tmp/version-test"),
        (StorageBackend.OBJECT, StorageScope.SERVICE_SHARED, "oss://test/version-test"),
    ],
)
def test_storage_version_equivalence_is_scoped_and_fail_closed(backend, scope, uri):
    from recipe.common.storage import ObjectStat

    location = StorageLocation(
        uri=canonicalize_uri(uri, backend=backend),
        backend=backend,
        scope=scope,
        role=StorageRole.ARTIFACT,
    )
    observed = ObjectStat(location=location, size_bytes=3, version="a:2:3:4")
    assert observed.matches_version("a:2:3:4")
    assert observed.matches_version("b:2:3:4") == (scope is StorageScope.CLUSTER_SHARED)
    for bad in ("a:2:3", "a:2:3:4:5", "garbage:2:3:4", ":2:3:4", "b:2:3:5", "b:2:4:4", "b:3:3:4"):
        assert not observed.matches_version(bad)
