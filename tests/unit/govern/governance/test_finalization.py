from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.govern.governance import (
    GovernanceCoverageError,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceRow,
    GovernanceSchemaError,
    GovernanceStageRecord,
)
from recipe.govern.governance.finalization import GovernanceRowSpool, governance_row_digest


@pytest.mark.parametrize("initial_durable", [False, True])
def test_scratch_reopen_keeps_existing_layout_and_committed_rows(tmp_path, initial_durable):
    manifest, refs = _manifest_and_refs(tmp_path, "page-layout", count=2)
    identity = _identity(manifest)
    rows = [_row(identity, ref, "same") for ref in refs]
    path = tmp_path / "rows.sqlite3"
    with GovernanceRowSpool(path, durable=initial_durable) as spool:
        spool.append_rows(rows[:1], dataset_uri=manifest.dataset_uri, identity=identity)
        page_size = spool._connection.execute("PRAGMA page_size").fetchone()
    with (
        GovernanceRowSpool(path, read_only=True) as reader,
        GovernanceRowSpool(path, durable=False) as writer,
    ):
        writer.append_rows(rows[1:], dataset_uri=manifest.dataset_uri, identity=identity)
        assert writer._connection.execute("PRAGMA page_size").fetchone() == page_size
        assert list(reader.dataset_rows(manifest.dataset_uri)) == rows
        assert list(reader.dataset_row_digests(manifest.dataset_uri)) == [
            governance_row_digest(row) for row in rows
        ]
        with pytest.raises(GovernanceCoverageError, match="duplicate"):
            writer.append_rows(rows[:1], dataset_uri=manifest.dataset_uri, identity=identity)
        assert list(reader.dataset_rows(manifest.dataset_uri)) == rows


@pytest.mark.parametrize("after_index,end_index", [(None, 1), (0, 1), (1, 2), (2, 2)])
def test_spool_ranges_preserve_uid_boundaries(tmp_path, after_index, end_index):
    manifest, _ = _manifest_and_refs(tmp_path, "ties", count=3)
    refs = sorted(
        (
            EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, str(i), 7))
            for i in range(3)
        ),
        key=lambda ref: ref.episode_uid,
    )
    identity = _identity(manifest)
    rows = [_row(identity, ref, "same") for ref in refs]
    after = None if after_index is None else (7, refs[after_index].episode_uid)
    end = (7, refs[end_index].episode_uid)
    expected = rows[0 if after_index is None else after_index + 1 : end_index + 1]
    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows(reversed(rows), dataset_uri=manifest.dataset_uri, identity=identity)
        assert (
            list(spool.dataset_rows_range(manifest.dataset_uri, after=after, end=end)) == expected
        )
        assert list(
            spool.dataset_records(
                manifest.dataset_uri,
                identity=identity,
                schema_descriptor=rows[0].schema_descriptor,
                after=after,
                end=end,
            )
        ) == [row.to_file_dict() for row in expected]
        assert list(
            spool.dataset_row_digests_range(manifest.dataset_uri, after=after, end=end)
        ) == [governance_row_digest(row) for row in expected]
        assert spool.range_stats(manifest.dataset_uri, after=after, end=end).row_count == len(
            expected
        )


def test_small_tail_range_does_not_scan_unrelated_prefix(tmp_path):
    manifest, refs = _manifest_and_refs(tmp_path, "tail", count=2000)
    identity = _identity(manifest)
    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows(
            (_row(identity, ref, "same") for ref in refs),
            dataset_uri=manifest.dataset_uri,
            identity=identity,
        )
        # A ten-row tail must not spend VM work proportional to the full Dataset.
        spool._connection.set_progress_handler(lambda: 1, 2000)
        try:
            assert (
                len(
                    list(
                        spool.dataset_row_digests_range(
                            manifest.dataset_uri,
                            after=(1989, refs[1989].episode_uid),
                            end=(1999, refs[1999].episode_uid),
                        )
                    )
                )
                == 10
            )
        finally:
            spool._connection.set_progress_handler(None, 0)


def test_reopens_uid_clustered_spool_without_rewriting_existing_rows(tmp_path):
    manifest, refs = _manifest_and_refs(tmp_path, "old-layout", count=2)
    identity = _identity(manifest)
    path = tmp_path / "rows.sqlite3"
    rows = [_row(identity, ref, "same") for ref in refs]
    with GovernanceRowSpool(path) as spool:
        spool.append_rows(rows[:1], dataset_uri=manifest.dataset_uri, identity=identity)
        schema = spool._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='governance_rows'"
        ).fetchone()[0]
        old_schema = schema.replace(
            "PRIMARY KEY (dataset_uri, source_order, episode_uid)",
            "PRIMARY KEY (dataset_uri, episode_uid)",
        ).replace("UNIQUE (dataset_uri, episode_uid),", "")
        spool._connection.executescript(
            "ALTER TABLE governance_rows RENAME TO old_rows;"
            + old_schema
            + "; INSERT INTO governance_rows SELECT * FROM old_rows; DROP TABLE old_rows;"
            "CREATE INDEX governance_rows_order "
            "ON governance_rows(dataset_uri, source_order, episode_uid);"
        )
    with GovernanceRowSpool(path) as spool:
        spool.append_rows(rows[1:], dataset_uri=manifest.dataset_uri, identity=identity)
        assert list(spool.dataset_rows(manifest.dataset_uri)) == rows
        assert (
            spool.range_stats(
                manifest.dataset_uri, after=(0, refs[0].episode_uid), end=(1, refs[1].episode_uid)
            ).row_count
            == 1
        )
        assert (
            spool.rewrite_dataset_rows(
                manifest.dataset_uri, lambda row: replace(row, task_names=("after",))
            )
            == 2
        )
        assert all(row.task_names == ("after",) for row in spool.dataset_rows(manifest.dataset_uri))
        assert spool._connection.execute("PRAGMA user_version").fetchone() == (2,)


def test_order_clustered_rewrite_updates_every_row_across_batches(tmp_path):
    manifest, refs = _manifest_and_refs(tmp_path, "rewrite-batches", count=10_005)
    identity = _identity(manifest)
    with GovernanceRowSpool(tmp_path / "rows.sqlite3", durable=False) as spool:
        spool.append_rows(
            (_row(identity, ref, "before") for ref in reversed(refs)),
            dataset_uri=manifest.dataset_uri,
            identity=identity,
        )
        assert list(
            spool.rewrite_dataset_rows_batches(
                manifest.dataset_uri, lambda row: replace(row, task_names=("after" * 100,))
            )
        ) == [10_000, 5]
        rows = list(spool.dataset_rows(manifest.dataset_uri))
        assert [row.episode_uid for row in rows] == [ref.episode_uid for ref in refs]
        assert all(row.task_names == ("after" * 100,) for row in rows)
        assert list(spool.dataset_row_digests(manifest.dataset_uri)) == [
            governance_row_digest(row) for row in rows
        ]


@pytest.mark.parametrize("same_uid", [False, True])
def test_clustered_rows_keep_dataset_identity_uniqueness(tmp_path, same_uid):
    manifest, refs = _manifest_and_refs(tmp_path, "unique", count=1)
    identity = _identity(manifest)
    first = _row(identity, refs[0], "first")
    changed_ref = EpisodeRef.from_source(
        replace(
            refs[0].source_ref,
            episode_key="other" if same_uid else refs[0].source_ref.episode_key,
            source_order=1,
        )
    )
    second = _row(identity, changed_ref, "second")
    if same_uid:
        # Storage must still reject a stale/deserialized row with a reused UID.
        object.__setattr__(second, "episode_uid", first.episode_uid)
    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows((first,), dataset_uri=manifest.dataset_uri, identity=identity)
        with pytest.raises(GovernanceCoverageError, match="duplicate Governance row"):
            spool.append_rows(
                (second,),
                dataset_uri=manifest.dataset_uri,
                identity=identity,
            )
        assert list(spool.dataset_rows(manifest.dataset_uri)) == [first]


def test_canonical_records_match_rows_and_keep_range_and_context(tmp_path, monkeypatch):
    manifest, refs = _manifest_and_refs(tmp_path, "records", count=3)
    identity = _identity(manifest)
    rows = tuple(_row(identity, ref, "same") for ref in refs)
    with GovernanceRowSpool(tmp_path / "records.sqlite3") as spool:
        spool.append_rows(reversed(rows), dataset_uri=manifest.dataset_uri, identity=identity)

        def no_rebuild(*args, **kwargs):
            pytest.fail("canonical records must not rebuild GovernanceRow")

        monkeypatch.setattr(GovernanceRow, "from_file_dict", no_rebuild)
        kwargs = {"identity": identity, "schema_descriptor": rows[0].schema_descriptor}
        assert list(spool.dataset_records(manifest.dataset_uri, **kwargs)) == [
            row.to_file_dict() for row in rows
        ]
        assert list(
            spool.dataset_records(
                manifest.dataset_uri,
                after=(0, refs[0].episode_uid),
                end=(1, refs[1].episode_uid),
                **kwargs,
            )
        ) == [rows[1].to_file_dict()]
        with pytest.raises(GovernanceSchemaError, match="identity or schema differs"):
            list(
                spool.dataset_records(
                    manifest.dataset_uri,
                    identity=replace(identity, run_id="different-run"),
                    schema_descriptor=rows[0].schema_descriptor,
                )
            )


@pytest.mark.parametrize("repair_digest", [False, True])
@pytest.mark.parametrize("reader", ["dataset_records", "dataset_parquet_batches"])
def test_canonical_records_detect_payload_corruption(tmp_path, repair_digest, reader):
    import hashlib

    manifest, refs = _manifest_and_refs(tmp_path, "corrupt-records", count=1)
    identity = _identity(manifest)
    row = _row(identity, refs[0], "same")
    with GovernanceRowSpool(tmp_path / "records.sqlite3") as spool:
        spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)
        raw = row.to_file_dict()
        raw["source_order"] = 99
        payload = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with spool._connection:
            spool._connection.execute("UPDATE governance_rows SET payload_json=?", (payload,))
            if repair_digest:
                spool._connection.execute(
                    "UPDATE governance_rows SET payload_digest=?",
                    (hashlib.sha256(payload.encode("utf-8")).digest(),),
                )
        with pytest.raises(GovernanceSchemaError, match="row index|digest differs"):
            list(
                getattr(spool, reader)(
                    manifest.dataset_uri,
                    identity=identity,
                    schema_descriptor=row.schema_descriptor,
                )
            )


@pytest.mark.parametrize("reader", ["dataset_records", "dataset_parquet_batches"])
def test_canonical_records_preserve_legacy_contextless_spool(tmp_path, reader):
    manifest, refs = _manifest_and_refs(tmp_path, "legacy-records", count=1)
    identity = _identity(manifest)
    row = _row(identity, refs[0], "legacy")
    path = tmp_path / "legacy.sqlite3"
    with GovernanceRowSpool(path) as spool:
        spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)
        with spool._connection:
            spool._connection.execute("DROP TABLE dataset_row_context")
            spool._connection.execute(
                "UPDATE governance_rows SET payload_json=?", (json.dumps(row.to_dict()),)
            )
    with GovernanceRowSpool(path, read_only=True) as spool:
        values = list(
            getattr(spool, reader)(
                manifest.dataset_uri,
                identity=identity,
                schema_descriptor=row.schema_descriptor,
            )
        )
        if reader == "dataset_parquet_batches":
            values = [record for table in values for record in table.to_pylist()]
        assert values == [row.to_file_dict()]


@pytest.mark.parametrize("with_artifact", [False, True])
@pytest.mark.parametrize("row_group_size", [1025, 65536])
def test_native_parquet_spool_matches_row_codec_exactly(
    tmp_path, monkeypatch, with_artifact, row_group_size
):
    import pyarrow.parquet as pq

    from recipe.common.storage import (
        ArtifactRef,
        ArtifactState,
        PosixArtifactStore,
        StorageRole,
        StorageScope,
    )
    from recipe.govern.governance import (
        GovernanceCounts,
        GovernanceFileMetadata,
        GovernanceFormat,
        GovernanceOutputDescriptor,
        GovernanceOutputSource,
        GovernanceOutputType,
        GovernanceSchemaDescriptor,
    )
    from recipe.govern.governance.schema import _write_canonical_governance_records
    from recipe.govern.governance.writer import _write_spooled_governance_file

    monkeypatch.setattr(
        "recipe.govern.governance.schema.GOVERNANCE_PARQUET_ROW_GROUP_SIZE", row_group_size
    )
    manifest, refs = _manifest_and_refs(tmp_path, "native-中文", count=1030)
    descriptor = GovernanceSchemaDescriptor(
        tuple(
            GovernanceOutputDescriptor(
                0, "stage", GovernanceOutputSource.ATTRIBUTE, name, name, kind
            )
            for name, kind in (
                ("number", GovernanceOutputType.FLOAT64),
                ("integer", GovernanceOutputType.INT64),
                ("text", GovernanceOutputType.STRING),
                ("flag", GovernanceOutputType.BOOL),
            )
        )
    )
    identity = replace(_identity(manifest), governance_schema_digest=descriptor.digest)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    artifact = ArtifactRef(
        store.parse_location((tmp_path / "artifact.bin").as_uri(), role=StorageRole.GOVERNANCE),
        "metadata",
        5,
        ArtifactState.COMMITTED,
        sha256="c" * 64,
    )
    numbers = (None, -0.0, 5e-324, 1.7976931348623157e308, 0.1)
    rows = [
        GovernanceRow.create(
            identity,
            episode_uid=ref.episode_uid,
            source_ref=ref.source_ref,
            episode_state=GovernanceEpisodeState.ACTIVE,
            schema_descriptor=descriptor,
            task_names=('中文🙂, "quoted"\nnext',),
            output_values={
                "number": numbers[index % len(numbers)],
                "integer": -(1 << 63) if index % 2 else (1 << 63) - 1,
                "text": None if index % 2 else '中文🙂, "quoted"\nnext',
                "flag": None if index % 3 else True,
            },
            records=(GovernanceStageRecord(0, "stage", GovernanceOutcome.PASSED),),
            artifact_refs=(artifact,) if with_artifact else (),
        )
        for index, ref in enumerate(refs)
    ]
    metadata = GovernanceFileMetadata(
        identity, GovernanceFormat.PARQUET, len(rows), GovernanceCounts(len(rows), 0, 0), descriptor
    )
    with GovernanceRowSpool(tmp_path / "native.sqlite3", durable=False) as spool:
        spool.append_rows(reversed(rows), dataset_uri=manifest.dataset_uri, identity=identity)
        native = tmp_path / "native.parquet"
        ordinary = tmp_path / "ordinary.parquet"
        _write_spooled_governance_file(native, metadata=metadata, spool=spool)
        _write_canonical_governance_records(
            ordinary, metadata=metadata, records=(row.to_file_dict() for row in rows)
        )
        assert native.read_bytes() == ordinary.read_bytes()
        assert (
            pq.ParquetFile(native).num_row_groups
            == (len(rows) + row_group_size - 1) // row_group_size
        )
        ranged = list(
            spool.dataset_parquet_batches(
                manifest.dataset_uri,
                identity=identity,
                schema_descriptor=descriptor,
                after=(1023, refs[1023].episode_uid),
                end=(1029, refs[1029].episode_uid),
            )
        )
        assert sum(len(table) for table in ranged) == 6
        assert [uid for table in ranged for uid in table.column("episode_uid").to_pylist()] == [
            row.episode_uid for row in rows[1024:]
        ]


def test_spool_externally_sorts_replays_and_tracks_dataset_stats(tmp_path: Path) -> None:
    first_manifest, first_refs = _manifest_and_refs(tmp_path, "first", count=2)
    second_manifest, second_refs = _manifest_and_refs(tmp_path, "second", count=1)
    first_identity = _identity(first_manifest)
    second_identity = _identity(second_manifest)

    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows(
            (_row(first_identity, first_refs[1], "z"),),
            dataset_uri=first_manifest.dataset_uri,
            identity=first_identity,
        )
        spool.append_rows(
            (_row(second_identity, second_refs[0], "b"),),
            dataset_uri=second_manifest.dataset_uri,
            identity=second_identity,
        )
        spool.append_rows(
            (_row(first_identity, first_refs[0], "a"),),
            dataset_uri=first_manifest.dataset_uri,
            identity=first_identity,
        )
        spool.append_expected_refs(first_refs, dataset_uri=first_manifest.dataset_uri)
        spool.append_expected_refs(second_refs, dataset_uri=second_manifest.dataset_uri)

        first_stats = spool.validate_coverage(
            manifest=first_manifest,
            identity=first_identity,
        )
        second_stats = spool.validate_coverage(
            manifest=second_manifest,
            identity=second_identity,
        )

        assert [
            row.source_ref.source_order for row in spool.dataset_rows(first_manifest.dataset_uri)
        ] == [0, 1]
        assert [
            row.source_ref.source_order for row in spool.dataset_rows(first_manifest.dataset_uri)
        ] == [0, 1]
        assert [row.source_ref.dataset_uri for row in spool.all_rows()] == sorted(
            [first_manifest.dataset_uri] * 2 + [second_manifest.dataset_uri]
        )
        assert first_stats.row_count == 2
        assert first_stats.counts.active == 2
        assert first_stats.payload_size_bytes > 0
        assert second_stats.row_count == 1


def test_spool_rejects_duplicate_rows_and_reports_coverage(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "dataset", count=2)
    identity = _identity(manifest)
    row = _row(identity, refs[0], "tag")

    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)
        with pytest.raises(GovernanceCoverageError, match="duplicate Governance row"):
            spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)
        spool.append_expected_refs(refs, dataset_uri=manifest.dataset_uri)
        with pytest.raises(GovernanceCoverageError, match="coverage mismatch"):
            spool.validate_coverage(manifest=manifest, identity=identity)


def test_spool_batches_results_in_one_transaction_and_rolls_back_duplicate(
    tmp_path: Path,
) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "batch", count=3)
    identity = _identity(manifest)
    first = _row(identity, refs[0], "first")
    second = _row(identity, refs[1], "second")

    with GovernanceRowSpool(
        tmp_path / "rows.sqlite3",
        catalog_projection=lambda row: {"episode_uid": row.episode_uid, "label": "中文🙂"},
    ) as spool:
        statements: list[str] = []
        spool._connection.set_trace_callback(statements.append)
        assert (
            spool.append_batches(
                (
                    (manifest.dataset_uri, identity, (first,)),
                    (manifest.dataset_uri, identity, (second,)),
                )
            )
            == 2
        )
        assert statements.count("COMMIT") == 1
        assert [row.episode_uid for row in spool.dataset_rows(manifest.dataset_uri)] == [
            first.episode_uid,
            second.episode_uid,
        ]
        catalog_bytes = spool.catalog_payload_bytes
        assert catalog_bytes > 0

        with pytest.raises(GovernanceCoverageError, match="duplicate Governance row"):
            spool.append_batches(
                (
                    (manifest.dataset_uri, identity, (_row(identity, refs[2], "new"),)),
                    (manifest.dataset_uri, identity, (_row(identity, refs[0], "retry"),)),
                )
            )
        assert len(tuple(spool.dataset_rows(manifest.dataset_uri))) == 2
        assert spool.catalog_payload_bytes == catalog_bytes


@pytest.mark.parametrize("legacy_state", ["missing", "none"])
def test_spool_canonicalizes_legacy_derived_artifacts(
    tmp_path: Path,
    legacy_state: str,
) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "legacy", count=1)
    identity = _identity(manifest)
    row = _row(identity, refs[0], "tag")
    if legacy_state == "missing":
        object.__delattr__(row, "derived_artifacts")
    else:
        object.__setattr__(row, "derived_artifacts", None)

    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)
        restored = tuple(spool.dataset_rows(manifest.dataset_uri))

    assert len(restored) == 1
    assert restored[0].derived_artifacts == ()


def test_spool_rejects_invalid_derived_artifact_values(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "invalid-derived", count=1)
    identity = _identity(manifest)
    row = _row(identity, refs[0], "tag")
    object.__setattr__(row, "derived_artifacts", (object(),))

    with (
        GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool,
        pytest.raises(GovernanceSchemaError, match="DerivedArtifactRecord"),
    ):
        spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)


def test_spool_rewrite_rejects_identity_change(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "rewrite-identity", count=1)
    identity = _identity(manifest)
    row = _row(identity, refs[0], "tag")
    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        spool.append_rows((row,), dataset_uri=manifest.dataset_uri, identity=identity)
        with pytest.raises(GovernanceSchemaError, match="preserve Dataset"):
            spool.rewrite_dataset_rows(
                manifest.dataset_uri,
                lambda value: replace(value, identity=replace(identity, run_id="other")),
            )
        assert tuple(spool.dataset_rows(manifest.dataset_uri)) == (row,)


def test_spool_row_digests_follow_order_and_rewrites(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "digest", count=3)
    identity = _identity(manifest)
    rows = tuple(_row(identity, ref, f"before-{index}") for index, ref in enumerate(refs))
    with GovernanceRowSpool(tmp_path / "digest.sqlite3") as spool:
        spool.append_rows(reversed(rows), dataset_uri=manifest.dataset_uri, identity=identity)
        assert tuple(spool.dataset_row_digests(manifest.dataset_uri)) == tuple(
            governance_row_digest(row) for row in rows
        )
        assert tuple(
            spool.dataset_row_digests_range(
                manifest.dataset_uri,
                after=(0, rows[0].episode_uid),
                end=(1, rows[1].episode_uid),
            )
        ) == (governance_row_digest(rows[1]),)
        spool.rewrite_dataset_rows(
            manifest.dataset_uri,
            lambda row: replace(row, task_names=("after",)),
        )
        assert tuple(spool.dataset_row_digests(manifest.dataset_uri)) == tuple(
            governance_row_digest(row) for row in spool.dataset_rows(manifest.dataset_uri)
        )
        assert governance_row_digest(rows[0]) not in spool.dataset_row_digests(manifest.dataset_uri)


def test_spool_stores_dataset_schema_once_and_replays_compact_rows(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "compact", count=2)
    identity = _identity(manifest)
    rows = tuple(_row(identity, ref, "tag") for ref in refs)
    path = tmp_path / "compact.sqlite3"

    with GovernanceRowSpool(path) as spool:
        spool.append_rows(rows, dataset_uri=manifest.dataset_uri, identity=identity)
        payloads = tuple(
            value
            for (value,) in spool._connection.execute(
                "SELECT payload_json FROM governance_rows ORDER BY source_order"
            )
        )
        contexts = tuple(spool._connection.execute("SELECT * FROM dataset_row_context"))
        assert len(contexts) == 1
        assert all("governance_schema" not in json.loads(value) for value in payloads)
        assert all("identity" not in json.loads(value) for value in payloads)
        assert tuple(spool.dataset_rows(manifest.dataset_uri)) == rows

    assert tuple(GovernanceRowSpool.persisted_dataset_rows(path, manifest.dataset_uri)) == rows


def test_temporary_spool_reader_does_not_block_ingestion(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, "concurrent", count=3)
    identity = _identity(manifest)
    path = tmp_path / "concurrent.sqlite3"
    reading = threading.Event()
    release = threading.Event()
    observed: list[GovernanceRow] = []

    def read_rows() -> None:
        rows = GovernanceRowSpool.persisted_dataset_rows(path, manifest.dataset_uri)
        observed.append(next(rows))
        reading.set()
        release.wait(timeout=5)
        observed.extend(rows)

    with GovernanceRowSpool(path, durable=False) as spool:
        spool.append_rows(
            (_row(identity, refs[0], "first"), _row(identity, refs[1], "second")),
            dataset_uri=manifest.dataset_uri,
            identity=identity,
        )
        reader = threading.Thread(target=read_rows)
        reader.start()
        assert reading.wait(timeout=5)
        timer = threading.Timer(2, release.set)
        timer.start()
        try:
            started = time.monotonic()
            spool.append_rows(
                (_row(identity, refs[2], "third"),),
                dataset_uri=manifest.dataset_uri,
                identity=identity,
            )
            assert time.monotonic() - started < 1
        finally:
            release.set()
            timer.cancel()
            reader.join(timeout=5)
        assert not reader.is_alive()
        assert [row.episode_uid for row in observed] == [
            refs[0].episode_uid,
            refs[1].episode_uid,
        ]
        assert len(tuple(spool.dataset_rows(manifest.dataset_uri))) == 3


def _manifest_and_refs(
    tmp_path: Path,
    name: str,
    *,
    count: int,
) -> tuple[DatasetManifest, tuple[EpisodeRef, ...]]:
    root = (tmp_path / name).resolve()
    root.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        root.as_uri(),
        (root / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=count,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", root.as_uri(), str(index), index))
        for index in range(count)
    )
    return manifest, refs


def _identity(manifest: DatasetManifest) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        "run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )


def _row(
    identity: GovernanceFileIdentity,
    ref: EpisodeRef,
    tag: str,
) -> GovernanceRow:
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        task_names=(tag,),
        records=(GovernanceStageRecord(0, "stage", GovernanceOutcome.PASSED),),
    )
