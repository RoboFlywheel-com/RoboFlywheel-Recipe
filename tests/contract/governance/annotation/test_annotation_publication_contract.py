from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DatasetManifest, Episode, EpisodeRef, SourceRef
from recipe.common.storage import (
    ArtifactRef,
    ArtifactStore,
    OssArtifactStore,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.govern.governance.annotation import (
    AnnotationFormat,
    AnnotationPublicationError,
    AnnotationPublisher,
    AnnotationSegment,
    AnnotationTrack,
    DerivationProducer,
    DerivationResult,
    EpisodeAnnotation,
    EpisodeDerivation,
    annotation_file_key,
    read_annotation_file,
)

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def _provider(
    provider: str,
    tmp_path: Path,
) -> tuple[DatasetManifest, ArtifactStore, AnnotationPublisher]:
    if provider == "posix":
        root = tmp_path / "store"
        dataset_uri = (root / "dataset").as_uri()
        store: ArtifactStore = PosixArtifactStore(
            root,
            scope=StorageScope.NODE_LOCAL,
            create=True,
        )
    else:
        dataset_uri = "oss://annotation-contract/root/dataset"
        store = OssArtifactStore(
            "oss://annotation-contract/root",
            transport=FakeOssTransport(),
            write_prefixes=("meta/roboflywheel/annotations",),
            write_prefix_mode="dataset_relative",
        )
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=2,
    )
    return (
        manifest,
        store,
        AnnotationPublisher(StoreSet({provider: store}), scratch_root=tmp_path / "scratch"),
    )


def _derivation(manifest: DatasetManifest, *, empty: bool) -> EpisodeDerivation:
    source_order = 1 if empty else 0
    parent = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name=manifest.format_name,
                dataset_uri=manifest.dataset_uri,
                episode_key=str(source_order),
                source_order=source_order,
            ),
            frame_count=10,
        )
    )
    producer = DerivationProducer.from_parameters(
        name="example_derivation",
        version="1",
        parameters={"fps": 30},
    )
    if empty:
        result = DerivationResult(children=(), empty_reason="no segment detected")
    else:
        result = DerivationResult.from_annotation(
            parent,
            EpisodeAnnotation(
                episode_index=source_order,
                fps=30,
                num_frames=10,
                tracks=(
                    AnnotationTrack(
                        name="subtask",
                        kind="segment",
                        segments=(
                            AnnotationSegment(
                                key="whole-episode",
                                label={"en": "example segment"},
                                start=0,
                                end=9,
                            ),
                        ),
                    ),
                ),
            ),
        )
    return EpisodeDerivation(
        parent_episode_uid=parent.episode_uid,
        parent_episode_index=source_order,
        dataset_uri=manifest.dataset_uri,
        producer=producer,
        result=result,
    )


def _download(
    store: ArtifactStore,
    ref: ArtifactRef,
    target: Path,
) -> bytes:
    with store.open_reader(ref.location) as stream:
        payload = stream.read()
    target.write_bytes(payload)
    assert ref.size_bytes == len(payload)
    assert ref.sha256 == hashlib.sha256(payload).hexdigest()
    return payload


@pytest.mark.parametrize("provider", ["posix", "oss"])
def test_recover_existing_annotation_repairs_jsonl_and_preserves_counts(
    provider: str, tmp_path: Path
) -> None:
    manifest, store, publisher = _provider(provider, tmp_path)
    assert publisher.recover_existing(manifest=manifest, run_id="resume") is None
    published = publisher.publish(
        manifest=manifest,
        run_id="resume",
        derivations=(_derivation(manifest, empty=False), _derivation(manifest, empty=True)),
    )
    assert published.jsonl_ref is not None
    if provider == "posix":
        store.remove(published.jsonl_ref.location, reason="test missing optional output")
    recovered = publisher.recover_existing(manifest=manifest, run_id="resume")
    assert recovered is not None
    assert recovered.counts == published.counts
    assert recovered.parquet_ref.identity == published.parquet_ref.identity
    assert recovered.jsonl_ref is not None
    assert recovered.jsonl_ref.identity == published.jsonl_ref.identity
    if provider == "posix":
        store.remove(published.parquet_ref.location, reason="test missing authoritative output")
        assert publisher.recover_existing(manifest=manifest, run_id="resume") is None


@pytest.mark.parametrize("provider", ["posix", "oss"])
def test_annotation_publication_replaces_same_run_and_keeps_distinct_runs(
    provider: str,
    tmp_path: Path,
) -> None:
    manifest, store, publisher = _provider(provider, tmp_path)
    child = _derivation(manifest, empty=False)
    empty = _derivation(manifest, empty=True)

    first = publisher.publish(manifest=manifest, run_id="run-a", derivations=(child,))
    replaced = publisher.publish(manifest=manifest, run_id="run-a", derivations=(empty,))
    other = publisher.publish(manifest=manifest, run_id="run-b", derivations=(child,))

    assert first.parquet_ref.location == replaced.parquet_ref.location
    assert first.jsonl_ref.location == replaced.jsonl_ref.location
    assert first.parquet_ref.identity != replaced.parquet_ref.identity
    assert first.jsonl_ref.identity != replaced.jsonl_ref.identity
    assert replaced.counts.to_dict() == {
        "annotation_row_count": 1,
        "child_row_count": 0,
        "derivation_result_count": 1,
        "empty_result_count": 1,
        "non_empty_result_count": 0,
    }
    assert other.parquet_ref.location != replaced.parquet_ref.location
    assert other.jsonl_ref.location != replaced.jsonl_ref.location

    expected_parquet = store.parse_location(
        f"{manifest.dataset_uri}/{annotation_file_key('run-a', AnnotationFormat.PARQUET)}",
        role=StorageRole.GOVERNANCE,
    )
    expected_jsonl = store.parse_location(
        f"{manifest.dataset_uri}/{annotation_file_key('run-a', AnnotationFormat.JSONL)}",
        role=StorageRole.GOVERNANCE,
    )
    assert replaced.parquet_ref.location == expected_parquet
    assert replaced.jsonl_ref.location == expected_jsonl

    parquet_path = tmp_path / f"{provider}-run-a.parquet"
    jsonl_path = tmp_path / f"{provider}-run-a.jsonl"
    _download(store, replaced.parquet_ref, parquet_path)
    _download(store, replaced.jsonl_ref, jsonl_path)
    assert read_annotation_file(
        parquet_path,
        storage_format=AnnotationFormat.PARQUET,
    ) == read_annotation_file(
        jsonl_path,
        storage_format=AnnotationFormat.JSONL,
    )

    other_parquet_path = tmp_path / f"{provider}-run-b.parquet"
    _download(store, other.parquet_ref, other_parquet_path)
    other_rows = read_annotation_file(
        other_parquet_path,
        storage_format=AnnotationFormat.PARQUET,
    )
    assert other_rows[0].child_key == "whole-episode"


@pytest.mark.parametrize("provider", ["posix", "oss"])
def test_annotation_publication_reports_parquet_ref_when_jsonl_replace_fails(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, store, publisher = _provider(provider, tmp_path)
    original_replace = publisher._replace

    def fail_jsonl_replace(*args: object, **kwargs: object) -> ArtifactRef:
        if kwargs["storage_format"] is AnnotationFormat.JSONL:
            raise OSError("injected JSONL replace failure")
        return original_replace(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(publisher, "_replace", fail_jsonl_replace)

    with pytest.raises(AnnotationPublicationError) as captured:
        publisher.publish(
            manifest=manifest,
            run_id="partial-run",
            derivations=(_derivation(manifest, empty=False),),
        )

    result = captured.value
    assert result.failed_format == "jsonl"
    assert result.parquet_status == "published"
    assert result.jsonl_status == "failed"
    assert isinstance(result.__cause__, OSError)
    assert result.parquet_ref is not None
    assert result.jsonl_ref is None
    expected_parquet = store.parse_location(
        f"{manifest.dataset_uri}/{annotation_file_key('partial-run', AnnotationFormat.PARQUET)}",
        role=StorageRole.GOVERNANCE,
    )
    assert captured.value.parquet_ref.location == expected_parquet
    _download(store, captured.value.parquet_ref, tmp_path / f"{provider}-partial-run.parquet")
