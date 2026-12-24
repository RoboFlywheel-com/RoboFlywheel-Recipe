from __future__ import annotations

import json

import pytest

from recipe.govern.governance.annotation import (
    AnnotationPart,
    AnnotationSchemaError,
    AnnotationShardManifest,
)


def _part(index: int, rows: int = 2) -> AnnotationPart:
    return AnnotationPart(
        path=f"meta/roboflywheel/annotations/run-1/part-{index:05d}.parquet",
        row_count=rows,
        size_bytes=100 + index,
        sha256=f"{index + 1:064x}",
        min_episode_index=index * 2,
        max_episode_index=index * 2 + rows - 1,
    )


def test_annotation_shard_manifest_round_trip_is_canonical() -> None:
    manifest = AnnotationShardManifest.create(
        dataset_id="dataset-1",
        run_id="run-1",
        row_count_total=3,
        parts=(_part(0), _part(1, rows=1)),
    )

    assert AnnotationShardManifest.from_bytes(manifest.to_bytes()) == manifest
    assert manifest.to_bytes().endswith(b"\n")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("row_count_total", True),
        ("schema_version", "1"),
        ("annotation_schema_version", "1"),
    ],
)
def test_annotation_shard_manifest_rejects_invalid_boundary_values(
    field: str, value: object
) -> None:
    manifest = AnnotationShardManifest.create(
        dataset_id="dataset-1",
        run_id="run-1",
        row_count_total=2,
        parts=(_part(0),),
    )
    raw = manifest.to_dict()
    raw[field] = value

    with pytest.raises(AnnotationSchemaError):
        AnnotationShardManifest.from_bytes(
            (json.dumps(raw, separators=(",", ":"), sort_keys=True) + "\n").encode()
        )
