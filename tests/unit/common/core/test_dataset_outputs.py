from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from recipe.common.core import (
    ComponentKind,
    ComponentRegistry,
    DatasetOutputDescriptor,
    DatasetOutputFallback,
    DatasetOutputFallbackKind,
    DatasetOutputKind,
    DatasetWriteMode,
    DerivedArtifactProducer,
    DerivedArtifactRecord,
)
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)


def _descriptor(key: str = "derived.score") -> DatasetOutputDescriptor:
    return DatasetOutputDescriptor(
        key=key,
        schema={"dtype": "float32", "shape": [1], "names": None},
        kind=DatasetOutputKind.NON_MEDIA,
        write_mode=DatasetWriteMode.ADD,
    )


def test_dataset_output_fallback_round_trips_and_is_frozen_in_descriptor() -> None:
    descriptor = DatasetOutputDescriptor(
        key="derived.score",
        schema={"dtype": "float32", "shape": [1], "names": None},
        kind=DatasetOutputKind.NON_MEDIA,
        write_mode=DatasetWriteMode.ADD,
        fallback=DatasetOutputFallback.source("score", "legacy.score"),
    )

    restored = DatasetOutputDescriptor.from_dict(descriptor.to_dict())

    assert restored == descriptor
    assert restored.fallback is not None
    assert restored.fallback.kind is DatasetOutputFallbackKind.SOURCE
    assert restored.fallback.source_keys == ("score", "legacy.score")


def test_media_dataset_output_rejects_constant_fallback() -> None:
    with pytest.raises(ValueError, match="only source fallback"):
        DatasetOutputDescriptor(
            key="derived.video",
            schema={"dtype": "video", "shape": [1, 1, 3], "video_info": {}},
            kind=DatasetOutputKind.MEDIA,
            write_mode=DatasetWriteMode.ADD,
            fallback=DatasetOutputFallback.constant("not-media"),
        )


def _artifact(path: Path) -> ArtifactRef:
    payload = path.read_bytes()
    return ArtifactRef(
        location=StorageLocation(
            uri=path.resolve().as_uri(),
            backend=StorageBackend.POSIX,
            scope=StorageScope.NODE_LOCAL,
            role=StorageRole.ARTIFACT,
        ),
        kind="media",
        size_bytes=len(payload),
        state=ArtifactState.VERIFIED,
        sha256=hashlib.sha256(payload).hexdigest(),
        version="v1",
    )


def test_registry_freezes_stage_owned_dataset_outputs() -> None:
    class _Operator:
        pass

    registry = ComponentRegistry()
    registry.register(
        name="producer",
        kind=ComponentKind.OPERATOR,
        factory=_Operator,
        dataset_outputs=(_descriptor(),),
    )

    registration = registry.resolve("producer", kind=ComponentKind.OPERATOR)

    assert registration.dataset_outputs == (_descriptor(),)
    with pytest.raises(AttributeError):
        registration.dataset_outputs += (_descriptor("other"),)


def test_registry_rejects_duplicate_or_non_operator_dataset_outputs() -> None:
    registry = ComponentRegistry()
    with pytest.raises(Exception, match="duplicate keys"):
        registry.register(
            name="duplicate",
            kind=ComponentKind.OPERATOR,
            factory=lambda: object(),
            dataset_outputs=(_descriptor(), _descriptor()),
        )
    with pytest.raises(Exception, match="only operator"):
        registry.register(
            name="reader",
            kind=ComponentKind.READER,
            factory=lambda: object(),
            dataset_outputs=(_descriptor(),),
        )


def test_derived_artifact_record_is_closed_world_and_round_trips(tmp_path: Path) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"video")
    artifact = _artifact(media)
    record = DerivedArtifactRecord(
        dataset_identity="factory/dataset",
        output_key="observation.images.derived",
        producer_run_id="run-1",
        producer=DerivedArtifactProducer(
            stage_name="producer",
            implementation_digest="a" * 64,
        ),
        source_refs=(artifact,),
        artifact_ref=artifact,
    )

    assert DerivedArtifactRecord.from_dict(record.to_dict()) == record
    unknown = {**record.to_dict(), "unknown": True}
    with pytest.raises(ValueError, match="fields"):
        DerivedArtifactRecord.from_dict(unknown)
    unsupported = {**record.to_dict(), "schema_version": "2"}
    with pytest.raises(ValueError, match="schema_version"):
        DerivedArtifactRecord.from_dict(unsupported)


def test_derived_artifact_record_rejects_weak_identity(tmp_path: Path) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"video")
    weak = ArtifactRef(
        location=_artifact(media).location,
        kind="media",
        size_bytes=0,
        state=ArtifactState.PRESENT_UNVERIFIED,
    )
    with pytest.raises(ValueError, match="strong"):
        DerivedArtifactRecord(
            dataset_identity="dataset",
            output_key="video",
            producer_run_id="run-1",
            producer=DerivedArtifactProducer("stage", "a" * 64),
            source_refs=(),
            artifact_ref=weak,
        )
