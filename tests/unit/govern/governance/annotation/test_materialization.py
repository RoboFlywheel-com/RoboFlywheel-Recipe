from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe.common.core import DatasetManifest, Episode, EpisodeRef, SourceRef
from recipe.govern.governance.annotation import (
    ANNOTATION_PARQUET_ROW_GROUP_SIZE,
    AnnotationFormat,
    AnnotationRow,
    AnnotationSchemaError,
    AnnotationSegment,
    AnnotationTrack,
    DerivationProducer,
    DerivationResult,
    EpisodeAnnotation,
    EpisodeDerivation,
    read_annotation_file,
    rows_from_derivations,
    summarize_annotation_rows,
    verify_annotation_file,
    write_annotation_bundle,
    write_annotation_file,
)


def _manifest(tmp_path: Path) -> DatasetManifest:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    return DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset.as_uri(),
        episode_index_uri=(dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=2,
    )


def _parent(manifest: DatasetManifest, source_order: int, *, frame_count: int = 10) -> Episode:
    return Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name=manifest.format_name,
                dataset_uri=manifest.dataset_uri,
                episode_key=str(source_order),
                source_order=source_order,
            ),
            frame_count=frame_count,
        )
    )


def _producer() -> DerivationProducer:
    return DerivationProducer.from_parameters(
        name="subtask_segmenter",
        version="1.0.0",
        parameters={"language": "en", "threshold": 0.5},
    )


def _child_derivation(manifest: DatasetManifest, source_order: int = 0) -> EpisodeDerivation:
    parent = _parent(manifest, source_order)
    annotation = EpisodeAnnotation(
        episode_index=source_order,
        fps=30,
        num_frames=10,
        tracks=(
            AnnotationTrack(
                name="subtask",
                kind="segment",
                segments=(
                    AnnotationSegment(
                        key=f"segment-{source_order}",
                        label={"cn": None, "en": "抓取方块。"},
                        start=1,
                        end=8,
                    ),
                ),
            ),
        ),
    )
    return EpisodeDerivation(
        parent_episode_uid=parent.episode_uid,
        parent_episode_index=source_order,
        dataset_uri=manifest.dataset_uri,
        producer=_producer(),
        result=DerivationResult.from_annotation(parent, annotation),
    )


def test_cached_parquet_readback_accepts_equivalent_payload_json_and_rejects_changed_value(
    tmp_path,
):
    from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
    from recipe.govern.governance.annotation.materialization import (
        _verify_parquet_records,
        _write_parquet_records,
    )

    manifest = _manifest(tmp_path)
    derivations = (_child_derivation(manifest, 0), _child_derivation(manifest, 1))
    with AnnotationRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_derivations(manifest, derivations)
        expected = summarize_annotation_rows(spool.rows())
        path = tmp_path / "rows.parquet"
        spool.write_verified_parquet(path, expected=expected)
        assert read_annotation_file(path, storage_format=AnnotationFormat.PARQUET) == tuple(
            spool.rows()
        )
        records = list(spool._file_records())
        wanted = [dict(record) for record in records]
        for record in records:
            record["payload"] = json.dumps(
                json.loads(record["payload"]), ensure_ascii=True, indent=2
            )
        _write_parquet_records(path, records)
        assert _verify_parquet_records(path, wanted, expected) == expected
        records[0]["payload"] = json.dumps({"changed": True})
        _write_parquet_records(path, records)
        with pytest.raises(AnnotationSchemaError, match="read-back row differs"):
            _verify_parquet_records(path, wanted, expected)


def test_annotation_row_keeps_independent_nested_payload_when_child_changes(tmp_path):
    manifest = _manifest(tmp_path)
    derivation = _child_derivation(manifest)
    child = derivation.result.children[0]
    assert isinstance(child.metadata_patch, dict)
    patch = {"values": [1]}
    child.metadata_patch["probe"] = patch
    (row,) = rows_from_derivations(manifest, (derivation,))
    patch["values"].append(2)
    observed = json.loads(row.to_file_dict()["payload"])
    assert observed["metadata_patch"]["probe"]["values"] == [1]
    assert child.metadata_patch["probe"] == {"values": [1, 2]}


def _empty_derivation(manifest: DatasetManifest, source_order: int = 1) -> EpisodeDerivation:
    parent = _parent(manifest, source_order)
    return EpisodeDerivation(
        parent_episode_uid=parent.episode_uid,
        parent_episode_index=source_order,
        dataset_uri=manifest.dataset_uri,
        producer=_producer(),
        result=DerivationResult(children=(), empty_reason="未检测到子任务"),
    )


def test_annotation_readback_detects_value_change_with_same_counts(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    rows = rows_from_derivations(manifest, (_child_derivation(manifest),))
    path = tmp_path / "changed.jsonl"
    write_annotation_file(path, rows=rows, storage_format=AnnotationFormat.JSONL)
    path.write_bytes(path.read_bytes().replace(b"segment-0", b"segment-x"))
    with pytest.raises(AnnotationSchemaError, match="read-back row differs"):
        verify_annotation_file(
            path,
            storage_format=AnnotationFormat.JSONL,
            expected=summarize_annotation_rows(rows),
            expected_rows=rows,
        )


def test_derivations_convert_to_sorted_fixed_rows_with_empty_explanation(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)

    rows = rows_from_derivations(
        manifest,
        (_empty_derivation(manifest), _child_derivation(manifest)),
    )

    assert [row.parent_episode_index for row in rows] == [0, 1]
    child, empty = rows
    assert child.dataset_id == manifest.dataset_id
    assert child.child_key == "segment-0"
    assert child.derivation_order == 0
    assert (child.sample_start, child.sample_end) == (1, 9)
    assert child.empty_reason is None
    assert child.payload["metadata_patch"] == {
        "annotation": {
            "fps": 30,
            "label": {"cn": None, "en": "抓取方块。"},
            "num_frames": 10,
            "source_range": {"end": 8, "start": 1},
            "time_ref": {"type": "frame"},
            "track": {"kind": "segment", "name": "subtask"},
        }
    }
    assert empty.child_key is None
    assert empty.derivation_order is None
    assert empty.sample_start is None
    assert empty.sample_end is None
    assert empty.empty_reason == "未检测到子任务"
    assert empty.payload == {}


@pytest.mark.parametrize("storage_format", list(AnnotationFormat))
def test_annotation_file_is_byte_deterministic_and_round_trips(
    tmp_path: Path,
    storage_format: AnnotationFormat,
) -> None:
    manifest = _manifest(tmp_path)
    rows = rows_from_derivations(
        manifest,
        (_empty_derivation(manifest), _child_derivation(manifest)),
    )
    first = tmp_path / f"first.{storage_format.value}"
    second = tmp_path / f"second.{storage_format.value}"

    first_rows = write_annotation_file(first, rows=rows, storage_format=storage_format)
    second_rows = write_annotation_file(
        second,
        rows=reversed(rows),
        storage_format=storage_format,
    )

    assert first.read_bytes() == second.read_bytes()
    assert (
        first_rows
        == second_rows
        == read_annotation_file(
            first,
            storage_format=storage_format,
        )
    )
    if storage_format is AnnotationFormat.JSONL:
        assert "抓取方块。" in first.read_text(encoding="utf-8")
        raw = json.loads(first.read_text(encoding="utf-8").splitlines()[0])
        assert isinstance(raw["payload"], str)
        assert raw["payload"] == json.dumps(
            first_rows[0].payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )


def test_parquet_and_jsonl_have_identical_logical_rows_and_fixed_row_groups(
    tmp_path: Path,
) -> None:
    parquet = pytest.importorskip("pyarrow.parquet")
    manifest = _manifest(tmp_path)
    rows = rows_from_derivations(
        manifest,
        (_empty_derivation(manifest), _child_derivation(manifest)),
    )

    result = write_annotation_bundle(tmp_path / "annotations", run_id="run-1", rows=rows)

    assert result.row_count == 2
    assert result.counts.to_dict() == {
        "annotation_row_count": 2,
        "child_row_count": 1,
        "derivation_result_count": 2,
        "empty_result_count": 1,
        "non_empty_result_count": 1,
    }
    assert read_annotation_file(
        result.parquet_path,
        storage_format=AnnotationFormat.PARQUET,
    ) == read_annotation_file(
        result.jsonl_path,
        storage_format=AnnotationFormat.JSONL,
    )
    metadata = parquet.ParquetFile(result.parquet_path).metadata
    assert metadata.num_row_groups == 1
    assert metadata.row_group(0).num_rows <= ANNOTATION_PARQUET_ROW_GROUP_SIZE


def test_parquet_supports_fixed_column_projection_and_parent_index_point_lookup(
    tmp_path: Path,
) -> None:
    parquet = pytest.importorskip("pyarrow.parquet")
    manifest = _manifest(tmp_path)
    rows = rows_from_derivations(
        manifest,
        (_empty_derivation(manifest), _child_derivation(manifest)),
    )
    result = write_annotation_bundle(tmp_path / "annotations", run_id="lookup", rows=rows)

    selected = parquet.read_table(
        result.parquet_path,
        columns=["parent_episode_uid", "child_key"],
        filters=[("parent_episode_index", "=", 1)],
    )

    assert selected.column_names == ["parent_episode_uid", "child_key"]
    assert selected.to_pylist() == [
        {
            "child_key": None,
            "parent_episode_uid": rows[1].parent_episode_uid,
        }
    ]
    parquet_file = parquet.ParquetFile(result.parquet_path)
    column_index = parquet_file.schema_arrow.get_field_index("parent_episode_index")
    statistics = parquet_file.metadata.row_group(0).column(column_index).statistics
    assert statistics is not None
    assert statistics.has_min_max
    assert (statistics.min, statistics.max) == (0, 1)


def test_same_run_bundle_overwrites_both_formats(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    output_dir = tmp_path / "annotations"
    first_rows = rows_from_derivations(manifest, (_child_derivation(manifest),))
    second_rows = rows_from_derivations(manifest, (_empty_derivation(manifest),))

    first = write_annotation_bundle(output_dir, run_id="same-run", rows=first_rows)
    first_parquet_bytes = first.parquet_path.read_bytes()
    first_jsonl_bytes = first.jsonl_path.read_bytes()
    second = write_annotation_bundle(output_dir, run_id="same-run", rows=second_rows)

    assert first.parquet_path == second.parquet_path
    assert first.jsonl_path == second.jsonl_path
    assert second.parquet_path.read_bytes() != first_parquet_bytes
    assert second.jsonl_path.read_bytes() != first_jsonl_bytes
    assert (
        read_annotation_file(
            second.parquet_path,
            storage_format=AnnotationFormat.PARQUET,
        )
        == second_rows
    )
    assert (
        read_annotation_file(
            second.jsonl_path,
            storage_format=AnnotationFormat.JSONL,
        )
        == second_rows
    )


def test_annotation_rows_reject_invalid_empty_and_duplicate_results(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    derivation = _child_derivation(manifest)

    with pytest.raises(AnnotationSchemaError, match="empty annotation rows"):
        AnnotationRow(
            dataset_id=manifest.dataset_id,
            parent_episode_uid=derivation.parent_episode_uid,
            parent_episode_index=0,
            child_key="unexpected",
            derivation_order=None,
            sample_start=None,
            sample_end=None,
            producer=_producer(),
            empty_reason="none",
            payload={},
        )

    with pytest.raises(AnnotationSchemaError, match="duplicate annotation result"):
        rows_from_derivations(manifest, (derivation, derivation))


def test_derivation_dataset_must_match_target_manifest(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    derivation = _child_derivation(manifest)
    other = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=(tmp_path / "other").as_uri(),
        episode_index_uri=(tmp_path / "other/meta/episodes.jsonl").as_uri(),
    )

    with pytest.raises(AnnotationSchemaError, match="dataset_uri"):
        rows_from_derivations(other, (derivation,))
