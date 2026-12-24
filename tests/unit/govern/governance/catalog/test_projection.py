from __future__ import annotations

from concurrent.futures import wait
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import EpisodeRef, SourceRef
from recipe.govern.governance import (
    CatalogCollection,
    CatalogDataset,
    CatalogProjectionError,
    CatalogProjector,
    CatalogQueryProfile,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceRow,
    GovernanceSchemaDescriptor,
)
from recipe.govern.governance.finalization import GovernanceRowSpool

parquet = pytest.importorskip("pyarrow.parquet")


def _schema() -> GovernanceSchemaDescriptor:
    return GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                0,
                "quality",
                GovernanceOutputSource.SCORE,
                "quality",
                "quality_score",
                GovernanceOutputType.FLOAT64,
            ),
            GovernanceOutputDescriptor(
                1,
                "review",
                GovernanceOutputSource.TAG,
                "reviewed",
                "reviewed",
                GovernanceOutputType.BOOL,
            ),
            GovernanceOutputDescriptor(
                2,
                "audit",
                GovernanceOutputSource.TAG,
                "audited",
                "audited",
                GovernanceOutputType.BOOL,
            ),
        )
    )


def _profile() -> CatalogQueryProfile:
    return CatalogQueryProfile(_schema(), ("quality_score", "reviewed"))


def _dataset(name: str, count: int) -> CatalogDataset:
    return CatalogDataset(
        dataset_id=name,
        dataset_name=name,
        dataset_uri=f"file:///collection/{name}",
        dataset_relative_path=name,
        format_name="lerobot_v21",
        format_version="v2.1",
        source_dataset_fingerprint=("a" if name == "dataset-a" else "b") * 64,
        expected_episode_count=count,
    )


def _collection(*, a_count: int = 2, b_count: int = 1) -> CatalogCollection:
    return CatalogCollection.create(
        root_uri="file:///collection",
        datasets=(_dataset("dataset-b", b_count), _dataset("dataset-a", a_count)),
    )


def _row(
    dataset: str,
    source_order: int,
    *,
    run_id: str = "run-1",
    score: float = 0.5,
    reviewed: bool | None = False,
    schema: GovernanceSchemaDescriptor | None = None,
) -> GovernanceRow:
    descriptor = schema or _schema()
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=f"file:///collection/{dataset}",
        episode_key=f"episode-{source_order}",
        source_order=source_order,
        data_path=f"data/chunk-{source_order:03d}.parquet",
    )
    identity = GovernanceFileIdentity(
        run_id=run_id,
        dataset_id=dataset,
        dataset_uri=source_ref.dataset_uri,
        format_name="lerobot_v21",
        source_dataset_fingerprint=("a" if dataset == "dataset-a" else "b") * 64,
        governance_plan_fingerprint="c" * 64,
        governance_schema_digest=descriptor.digest,
    )
    output_values = (
        {"quality_score": score, "reviewed": reviewed, "audited": True}
        if descriptor.outputs
        else {}
    )
    return GovernanceRow.create(
        identity,
        episode_uid=EpisodeRef.from_source(source_ref).episode_uid,
        source_ref=source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        schema_descriptor=descriptor,
        frame_count=100 + source_order,
        task_names=("pick",),
        output_values=output_values,
    )


def test_projects_collection_in_canonical_dataset_order(tmp_path: Path) -> None:
    collection = _collection()
    result = CatalogProjector(
        tmp_path / "catalog",
        query_profile=_profile(),
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    ).project_collection(
        {
            "file:///collection/dataset-a": (
                _row("dataset-a", 0, score=0.9, reviewed=True),
                _row("dataset-a", 1, score=0.7),
            ),
            "file:///collection/dataset-b": (_row("dataset-b", 0, score=0.4),),
        },
        run_id="run-1",
    )

    assert result.row_count == 3
    assert len(result.shards) == 2
    assert result.query_profile_digest == _profile().digest
    rows = [row for shard in result.shards for row in parquet.read_table(shard.path).to_pylist()]
    assert [(row["dataset_ordinal"], row["source_order"]) for row in rows] == [
        (0, 0),
        (0, 1),
        (1, 0),
    ]
    assert [row["quality_score"] for row in rows] == [0.9, 0.7, 0.4]
    assert rows[0]["data_path"] == "data/chunk-000.parquet"
    assert "audited" not in rows[0]
    assert "dataset_uri" not in rows[0]
    metadata = parquet.read_schema(result.shards[0].path).metadata or {}
    assert metadata[b"roboflywheel.catalog.query_profile_digest"] == _profile().digest.encode()


def test_spooled_thin_projection_matches_governance_stream(tmp_path: Path) -> None:
    collection = _collection(a_count=2, b_count=0)
    profile = _profile()
    rows = (_row("dataset-a", 0), _row("dataset-a", 1, reviewed=True))
    spool_path = tmp_path / "rows.sqlite3"
    projector = CatalogProjector(tmp_path / "thin", query_profile=profile, collection=collection)
    with GovernanceRowSpool(
        spool_path,
        catalog_projection=lambda row: projector.project_row(
            row, dataset_ordinal=0, run_id="run-1"
        ),
    ) as spool:
        spool.append_rows(reversed(rows), dataset_uri=rows[0].source_ref.dataset_uri)
        spool.rewrite_dataset_rows(
            rows[0].source_ref.dataset_uri,
            lambda row: (
                replace(row, task_names=("patched",)) if row.source_ref.source_order == 1 else row
            ),
        )
        columns = {
            column[1] for column in spool._connection.execute("PRAGMA table_info(governance_rows)")
        }
        assert "catalog_payload_json" not in columns
        assert spool._connection.execute("SELECT COUNT(*) FROM catalog_rows").fetchone() == (2,)
    patched_rows = (rows[0], replace(rows[1], task_names=("patched",)))
    thin = projector.project_collection(
        {
            rows[0].source_ref.dataset_uri: GovernanceRowSpool.persisted_dataset_catalog_rows(
                spool_path, rows[0].source_ref.dataset_uri
            ),
            "file:///collection/dataset-b": (),
        },
        run_id="run-1",
    )
    prebuilder = CatalogProjector(
        tmp_path / "patched-prebuild", query_profile=profile, collection=collection
    ).start_spool_prebuild(spool_path, run_id="run-1")
    assert prebuilder is not None
    prebuilt = prebuilder.finish(lambda dataset_uri, start, end: True)
    regular = CatalogProjector(
        tmp_path / "regular", query_profile=profile, collection=collection
    ).project_collection(
        {
            rows[0].source_ref.dataset_uri: patched_rows,
            "file:///collection/dataset-b": (),
        },
        run_id="run-1",
    )
    assert thin.shards[0].sha256 == regular.shards[0].sha256
    assert prebuilt.shards[0].sha256 == regular.shards[0].sha256


def test_parallel_spool_shards_match_streamed_catalog(tmp_path: Path) -> None:
    collection = _collection(a_count=3, b_count=2)
    profile = _profile()
    rows = {
        dataset.dataset_uri: tuple(
            _row(dataset.dataset_id, index) for index in range(dataset.expected_episode_count)
        )
        for dataset in collection.datasets
    }
    ordinals = {dataset.dataset_uri: index for index, dataset in enumerate(collection.datasets)}
    spool_path = tmp_path / "rows.sqlite3"
    projector = CatalogProjector(
        tmp_path / "parallel",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    )
    with GovernanceRowSpool(
        spool_path,
        catalog_projection=lambda row: projector.project_row(
            row,
            dataset_ordinal=ordinals[row.source_ref.dataset_uri],
            run_id="run-1",
        ),
    ) as spool:
        for dataset_uri, dataset_rows in rows.items():
            spool.append_rows(reversed(dataset_rows), dataset_uri=dataset_uri)
    parallel = projector.project_collection_from_spool(spool_path, run_id="run-1")
    prebuilder = CatalogProjector(
        tmp_path / "prebuilt",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    ).start_spool_prebuild(spool_path, run_id="run-1")
    assert prebuilder is not None
    assert len(prebuilder._pending) == len(prebuilder.works)
    prebuilder.submit_ready(lambda dataset_uri, start, end: dataset_uri.endswith("dataset-a"))
    assert len(prebuilder._pending) == len(prebuilder.works) - 1
    prebuilder.submit_ready(lambda dataset_uri, start, end: True)
    prebuilt = prebuilder.finish(lambda dataset_uri, start, end: True)
    streamed = CatalogProjector(
        tmp_path / "streamed",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    ).project_collection(rows, run_id="run-1")
    assert parallel.row_count == streamed.row_count == 5
    assert tuple(shard.sha256 for shard in parallel.shards) == tuple(
        shard.sha256 for shard in streamed.shards
    )
    assert tuple(shard.sha256 for shard in prebuilt.shards) == tuple(
        shard.sha256 for shard in streamed.shards
    )


@pytest.mark.parametrize("fail_build", [False, True])
def test_prebuild_zero_quota_collects_completed_work_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_build: bool
) -> None:
    collection = _collection(a_count=1, b_count=1)
    projector = CatalogProjector(
        tmp_path / "prebuilt-quota",
        query_profile=_profile(),
        collection=collection,
        shard_row_limit=1,
        row_group_size=1,
    )
    path = tmp_path / "rows.sqlite3"
    ordinals = {dataset.dataset_uri: index for index, dataset in enumerate(collection.datasets)}
    with GovernanceRowSpool(
        path,
        catalog_projection=lambda row: projector.project_row(
            row, dataset_ordinal=ordinals[row.source_ref.dataset_uri], run_id="run-1"
        ),
    ) as spool:
        for dataset in collection.datasets:
            spool.append_rows((_row(dataset.dataset_id, 0),), dataset_uri=dataset.dataset_uri)
    prebuilder = projector.start_spool_prebuild(path, run_id="run-1")
    assert prebuilder is not None
    ready = lambda dataset_uri, start, end: True  # noqa: E731
    if fail_build:

        def fail(work):
            raise OSError("quota does not suppress build failures")

        monkeypatch.setattr(prebuilder, "_build", fail)
    try:
        prebuilder.submit_ready(ready, max_pending=0)
        assert prebuilder.active_count == 0
        assert len(prebuilder._pending) == len(prebuilder.works)
        prebuilder.submit_ready(ready, max_pending=1)
        assert prebuilder.active_count == 1
        assert len(prebuilder._pending) == len(prebuilder.works) - 1
        wait(tuple(prebuilder._active))
        if fail_build:
            with pytest.raises(OSError, match="quota does not suppress"):
                prebuilder.submit_ready(ready, max_pending=0)
            assert len(prebuilder._pending) == len(prebuilder.works) - 1
        else:
            prebuilder.submit_ready(ready, max_pending=0)
            assert prebuilder.active_count == 0
            assert len(prebuilder._pending) == len(prebuilder.works) - 1
            assert len(prebuilder._finished) == 1
            result = prebuilder.finish(ready)
            assert result.row_count == 2
            assert [shard.shard_index for shard in result.shards] == [0, 1]
            assert [
                parquet.read_table(shard.path)["episode_uid"][0].as_py() for shard in result.shards
            ] == [_row(dataset.dataset_id, 0).episode_uid for dataset in collection.datasets]
    finally:
        prebuilder.close()


def test_prebuild_finish_accepts_shards_completed_before_finish(tmp_path: Path) -> None:
    """finish() must not fail when the last futures complete before it collects them."""

    collection = _collection(a_count=3, b_count=2)
    profile = _profile()
    rows = {
        dataset.dataset_uri: tuple(
            _row(dataset.dataset_id, index) for index in range(dataset.expected_episode_count)
        )
        for dataset in collection.datasets
    }
    ordinals = {dataset.dataset_uri: index for index, dataset in enumerate(collection.datasets)}
    spool_path = tmp_path / "rows.sqlite3"
    projector = CatalogProjector(
        tmp_path / "prebuilt",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    )
    with GovernanceRowSpool(
        spool_path,
        catalog_projection=lambda row: projector.project_row(
            row,
            dataset_ordinal=ordinals[row.source_ref.dataset_uri],
            run_id="run-1",
        ),
    ) as spool:
        for dataset_uri, dataset_rows in rows.items():
            spool.append_rows(reversed(dataset_rows), dataset_uri=dataset_uri)
    prebuilder = projector.start_spool_prebuild(spool_path, run_id="run-1")
    assert prebuilder is not None
    ready = lambda dataset_uri, start, end: True  # noqa: E731
    while prebuilder._pending:
        prebuilder.submit_ready(ready)
        if prebuilder._active:
            wait(tuple(prebuilder._active), return_when="FIRST_COMPLETED")
    wait(tuple(prebuilder._active))
    prebuilt = prebuilder.finish(ready)
    streamed = CatalogProjector(
        tmp_path / "streamed",
        query_profile=profile,
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    ).project_collection(rows, run_id="run-1")
    assert prebuilt.row_count == streamed.row_count == 5
    assert tuple(shard.sha256 for shard in prebuilt.shards) == tuple(
        shard.sha256 for shard in streamed.shards
    )


def test_rejects_thin_projection_with_wrong_dataset_ordinal(tmp_path: Path) -> None:
    collection = _collection(a_count=1, b_count=0)
    projector = CatalogProjector(
        tmp_path / "catalog", query_profile=_profile(), collection=collection
    )
    projected = projector.project_row(_row("dataset-a", 0), dataset_ordinal=1, run_id="run-1")
    with pytest.raises(CatalogProjectionError, match="ordinal differs"):
        projector.project_collection(
            {
                "file:///collection/dataset-a": (projected,),
                "file:///collection/dataset-b": (),
            },
            run_id="run-1",
        )


def test_rejects_unsorted_governance_stream(tmp_path: Path) -> None:
    collection = _collection(a_count=2, b_count=0)
    projector = CatalogProjector(
        tmp_path / "catalog",
        query_profile=_profile(),
        collection=collection,
    )

    with pytest.raises(CatalogProjectionError, match="strictly sorted"):
        projector.project_collection(
            {
                "file:///collection/dataset-a": (
                    _row("dataset-a", 1),
                    _row("dataset-a", 0),
                ),
                "file:///collection/dataset-b": (),
            },
            run_id="run-1",
        )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ({"file:///collection/dataset-a": ()}, "Dataset coverage differs"),
        (
            {
                "file:///collection/dataset-a": (_row("dataset-a", 0, run_id="other"),),
                "file:///collection/dataset-b": (),
            },
            "run_id differs",
        ),
    ],
)
def test_rejects_mismatched_inputs(
    tmp_path: Path, rows: dict[str, tuple[GovernanceRow, ...]], message: str
) -> None:
    collection = _collection(a_count=1, b_count=0)
    projector = CatalogProjector(
        tmp_path / "catalog",
        query_profile=_profile(),
        collection=collection,
    )

    with pytest.raises(CatalogProjectionError, match=message):
        projector.project_collection(rows, run_id="run-1")


def test_rejects_governance_schema_mismatch(tmp_path: Path) -> None:
    empty_schema = GovernanceSchemaDescriptor()
    collection = _collection(a_count=1, b_count=0)
    projector = CatalogProjector(
        tmp_path / "catalog",
        query_profile=_profile(),
        collection=collection,
    )

    with pytest.raises(CatalogProjectionError, match="Governance schema differs"):
        projector.project_collection(
            {
                "file:///collection/dataset-a": (_row("dataset-a", 0, schema=empty_schema),),
                "file:///collection/dataset-b": (),
            },
            run_id="run-1",
        )
