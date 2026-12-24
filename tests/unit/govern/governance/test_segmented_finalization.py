from __future__ import annotations

import gzip
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, SourceRef
from recipe.govern.governance import (
    CatalogCollection,
    CatalogDataset,
    CatalogProjector,
    CatalogQueryProfile,
    GovernanceCoverageError,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceRow,
    GovernanceSchemaDescriptor,
    GovernanceSchemaError,
)
from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool


@pytest.mark.parametrize("legacy", [False, True])
def test_range_republication_refreshes_only_existing_markers(tmp_path: Path, legacy: bool) -> None:
    path = tmp_path / "index.sqlite3"
    proof = {"run_id": "run-a", "annotations": [{"version": "new-version"}]}
    assert not SegmentedGovernanceSpool.refresh_published_completion(path, "dataset-a", proof)
    assert not path.exists()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE published_datasets (dataset_uri TEXT PRIMARY KEY)")
        if not legacy:
            db.execute("ALTER TABLE published_datasets ADD COLUMN completion_json TEXT")
        db.execute("INSERT INTO published_datasets (dataset_uri) VALUES ('dataset-a')")
    assert not SegmentedGovernanceSpool.refresh_published_completion(path, "dataset-b", proof)
    assert SegmentedGovernanceSpool.refresh_published_completion(path, "dataset-a", proof)
    with closing(sqlite3.connect(path)) as db:
        values = db.execute("SELECT dataset_uri,completion_json FROM published_datasets").fetchall()
    assert values == [("dataset-a", json.dumps(proof, sort_keys=True))]


def test_range_completion_refresh_reports_write_failure(tmp_path: Path) -> None:
    path = tmp_path / "index.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE published_datasets (dataset_uri TEXT PRIMARY KEY,completion_json TEXT);"
            "INSERT INTO published_datasets VALUES ('dataset-a','{}');"
            "CREATE TRIGGER reject_refresh BEFORE UPDATE ON published_datasets "
            "BEGIN SELECT RAISE(ABORT, 'cannot persist completion'); END;"
        )
    with pytest.raises(sqlite3.IntegrityError, match="cannot persist completion"):
        SegmentedGovernanceSpool.refresh_published_completion(path, "dataset-a", {"new": True})
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT completion_json FROM published_datasets").fetchone() == ("{}",)


@pytest.mark.parametrize("damage", [False, True])
def test_parallel_contribution_validation_keeps_full_read_and_bounded_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: bool
) -> None:
    from recipe.govern.governance import segmented_finalization as module

    monkeypatch.setattr(module, "_PARALLEL_VERIFY_MIN_ROWS", 0)
    manifest, refs = _dataset(tmp_path, "parallel-checks", 4)
    identity = _identity(manifest)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {
            "episode_uid": row.episode_uid,
            "source_order": row.source_ref.source_order,
        },
    )
    schema = GovernanceSchemaDescriptor()
    try:
        spool.append_batches(
            ((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),)
        )
        for start in (0, 2):
            spool.mark_contribution(manifest.dataset_uri, start=start, end=start + 1, schema=schema)
        spool.verify_contributions(schema)
        if damage:
            path = spool._contribution_path(manifest.dataset_uri, 2, 3)
            content = path.read_bytes()
            path.write_bytes(content[:-1])
        active_counts: list[int] = []

        def capacity(active: int) -> int:
            active_counts.append(active)
            return 0 if len(active_counts) < 3 else 2

        if damage:
            with pytest.raises(GovernanceCoverageError, match="file is invalid"):
                spool.verify_contributions(schema, max_workers=2, advance_capacity=capacity)
        else:
            spool.verify_contributions(schema, max_workers=2, advance_capacity=capacity)
        assert active_counts[:3] == [0, 0, 0]
        assert max(active_counts) <= 2
    finally:
        spool.close()


def test_serial_contribution_validation_waits_for_shared_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, refs = _dataset(tmp_path, "serial-capacity", 2)
    identity = _identity(manifest)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {"episode_uid": row.episode_uid},
    )
    schema = GovernanceSchemaDescriptor()
    attempts: list[int] = []
    original = spool._verify_dataset_contributions

    def capacity(active: int) -> int:
        attempts.append(active)
        return 0 if len(attempts) < 3 else 1

    def checked(
        connection: sqlite3.Connection,
        dataset_uri: str,
        descriptor: GovernanceSchemaDescriptor,
        *,
        frozen: bool = False,
    ) -> None:
        assert attempts == [1, 1, 1]
        assert frozen
        original(connection, dataset_uri, descriptor, frozen=frozen)

    try:
        spool.append_batches(
            ((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),)
        )
        spool.mark_contribution(manifest.dataset_uri, start=0, end=1, schema=schema)
        monkeypatch.setattr(spool, "_verify_dataset_contributions", checked)
        spool.verify_contributions(schema, max_workers=1, advance_capacity=capacity)
    finally:
        spool.close()


def test_fast_contribution_compression_preserves_identity_and_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.governance import segmented_finalization as module

    manifest, refs = _dataset(tmp_path, "compression", 100)
    identity = _identity(manifest)

    def projection(row):
        return {
            "episode_uid": row.episode_uid,
            "source_order": row.source_ref.source_order,
            "text": '中文🙂"\\abcdefghij' * 200,
            "nested": {"z": [None, True, 1.25], "a": -0.0},
        }

    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=100,
        split_large_parts=True,
        catalog_projection=projection,
    )
    try:
        spool.append_batches(
            ((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),)
        )
        path = spool._contribution_path(manifest.dataset_uri, 0, 99)
        fast = spool._write_compressed_contribution(manifest.dataset_uri, 0, 99, compresslevel=1)
        fast_size = path.stat().st_size
        fast_content = gzip.decompress(path.read_bytes())
        assert fast_content == b"".join(
            (
                json.dumps(
                    (ref.source_ref.source_order, ref.episode_uid, projection(_row(identity, ref))),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
            for ref in refs
        )
        slow = spool._write_compressed_contribution(manifest.dataset_uri, 0, 99, compresslevel=9)
        slow_size = path.stat().st_size
        assert fast == slow
        assert fast_content == gzip.decompress(path.read_bytes())
        assert slow_size < fast_size
        monkeypatch.setattr(module, "_MAX_COMPRESSED_CONTRIBUTION_BYTES", slow_size)
        levels = []
        write = spool._write_compressed_contribution

        def tracked(*args, compresslevel):
            levels.append(compresslevel)
            return write(*args, compresslevel=compresslevel)

        monkeypatch.setattr(spool, "_write_compressed_contribution", tracked)
        spool.mark_contribution(
            manifest.dataset_uri, start=0, end=99, schema=GovernanceSchemaDescriptor()
        )
        assert levels == [1, 9]
        assert path.stat().st_size == slow_size
        spool.verify_contributions(GovernanceSchemaDescriptor())
        assert not list(path.parent.glob("*.tmp"))
    finally:
        spool.close()


@pytest.mark.parametrize("side", ["prefix", "suffix"])
def test_catalog_range_skips_unselected_json_but_final_validation_rejects_it(tmp_path, side):
    manifest, refs = _dataset(tmp_path, "range-suffix", 4)
    identity = _identity(manifest)
    schema = GovernanceSchemaDescriptor()
    with closing(
        SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: identity},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=4,
            split_large_parts=True,
            catalog_projection=lambda row: {"episode_uid": row.episode_uid},
        )
    ) as spool:
        spool.append_batches(
            ((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),)
        )
        spool.mark_contribution(manifest.dataset_uri, start=0, end=3, schema=schema)
        path = spool._contribution_path(manifest.dataset_uri, 0, 3)
        content = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
        with gzip.open(path, "wb") as stream:
            stream.write(
                b"invalid prefix JSON\n" + b"".join(content[1:])
                if side == "prefix"
                else b"".join(content[:2]) + b"invalid trailing JSON\n"
            )
        start, end = (2, 3) if side == "prefix" else (0, 1)
        assert list(spool.iter_projected_rows(manifest.dataset_uri, start, end)) == [
            {"episode_uid": ref.episode_uid} for ref in refs[start : end + 1]
        ]
        with pytest.raises(GovernanceCoverageError, match="file is invalid"):
            spool.verify_contributions(schema)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("damage", ["payload", "insert", "delete", "uid", "count", "crc"])
def test_frozen_contribution_rechecks_all_bytes_and_current_thin_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int, damage: str
) -> None:
    from recipe.govern.governance import segmented_finalization as module

    monkeypatch.setattr(module, "_PARALLEL_VERIFY_MIN_ROWS", 0)
    manifest, refs = _dataset(tmp_path, "frozen-bytes", 4)
    identity = _identity(manifest)
    schema = GovernanceSchemaDescriptor()
    with closing(
        SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: identity},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=4,
            split_large_parts=True,
            catalog_projection=lambda row: {"episode_uid": row.episode_uid, "value": "original"},
        )
    ) as spool:
        spool.append_batches(
            ((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),)
        )
        spool.mark_contribution(manifest.dataset_uri, start=0, end=3, schema=schema)
        path = spool._contribution_path(manifest.dataset_uri, 0, 3)
        lines = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
        if damage == "payload":
            lines[1] = lines[1].replace(b"original", b"tampered")
        elif damage == "insert":
            lines.insert(1, lines[0])
        elif damage == "delete":
            lines.pop()
        elif damage == "uid":
            with spool._connection:
                spool._connection.execute(
                    "UPDATE row_index SET episode_uid=? WHERE dataset_uri=? AND source_order=1",
                    ("changed-uid", manifest.dataset_uri),
                )
        elif damage == "count":
            with spool._connection:
                spool._connection.execute("UPDATE contributions SET row_count=row_count+1")
        if damage in {"payload", "insert", "delete"}:
            with gzip.open(path, "wb") as stream:
                stream.write(b"".join(lines))
        elif damage == "crc":
            data = bytearray(path.read_bytes())
            data[-8] ^= 1
            path.write_bytes(data)
        with pytest.raises(GovernanceCoverageError):
            spool.verify_contributions(schema, max_workers=workers)


def test_frozen_canonical_read_avoids_payload_decode_and_legacy_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.governance import segmented_finalization as module

    manifest, refs = _dataset(tmp_path, "frozen-decode", 3)
    identity = _identity(manifest)
    with closing(
        SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: identity},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=3,
            split_large_parts=True,
            catalog_projection=lambda row: {"episode_uid": row.episode_uid},
        )
    ) as spool:
        spool.append_batches(
            ((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),)
        )
        spool.mark_contribution(
            manifest.dataset_uri, start=0, end=2, schema=GovernanceSchemaDescriptor()
        )
        path = spool._contribution_path(manifest.dataset_uri, 0, 2)
        original_loads = module.json.loads
        decoded = []

        def tracked(raw):
            decoded.append(raw)
            return original_loads(raw)

        monkeypatch.setattr(module.json, "loads", tracked)
        expected = module._read_contribution_identity(spool.path, path, manifest.dataset_uri, 0, 2)
        assert len(decoded) == 3
        decoded.clear()
        assert (
            module._read_frozen_contribution_identity(spool.path, path, manifest.dataset_uri, 0, 2)
            == expected
        )
        assert not decoded
        assert list(spool.iter_projected_rows(manifest.dataset_uri, 2, 2)) == [
            {"episode_uid": refs[2].episode_uid}
        ]
        assert len(decoded) == 1
        lines = gzip.decompress(path.read_bytes()).splitlines()
        with gzip.open(path, "wb") as stream:
            for line in lines:
                stream.write((json.dumps(original_loads(line)) + "\n").encode())
        decoded.clear()
        observed = module._read_frozen_contribution_identity(
            spool.path, path, manifest.dataset_uri, 0, 2
        )
        assert len(decoded) == 3
        assert observed == module._read_contribution_identity(
            spool.path, path, manifest.dataset_uri, 0, 2
        )


def test_batch_checks_each_part_once_and_serializes_catalog_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.governance import finalization, segmented_finalization

    manifest, refs = _dataset(tmp_path, "batch", 6)
    identity = _identity(manifest)
    rows = tuple(_row(identity, ref) for ref in refs)
    calls: list[int] = []
    encoded_catalog_rows = 0
    exists = SegmentedGovernanceSpool._contribution_exists

    def checked(self, uri, part):
        calls.append(part)
        return exists(self, uri, part)

    def projection(row):
        return {
            "episode_uid": row.episode_uid,
            "source_order": row.source_ref.source_order,
            "catalog_marker": "中文🙂",
        }

    def tracked(original):
        def encode(value):
            nonlocal encoded_catalog_rows
            if isinstance(value, dict) and "catalog_marker" in value:
                encoded_catalog_rows += 1
            return original(value)

        return encode

    monkeypatch.setattr(SegmentedGovernanceSpool, "_contribution_exists", checked)
    for module in (finalization, segmented_finalization):
        monkeypatch.setattr(module, "canonical_text", tracked(module.canonical_text))
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=projection,
    )
    try:
        assert spool.append_batches(((manifest.dataset_uri, identity, reversed(rows)),)) == 6
        assert sorted(calls) == [0, 1, 2]
        assert encoded_catalog_rows == 6
        expected_bytes = sum(
            len(
                json.dumps(
                    projection(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            )
            for row in rows
        )
        assert spool.metrics()["catalog_ingested_payload_bytes"] == expected_bytes
        assert (
            spool.validate_ordered_coverage(manifest=manifest, expected_episode_refs=refs).row_count
            == 6
        )
        for index in range(3):
            spool.mark_contribution(
                manifest.dataset_uri,
                start=2 * index,
                end=2 * index + 1,
                schema=GovernanceSchemaDescriptor(),
            )
            spool.reclaim_segment(manifest.dataset_uri, index)
        with pytest.raises(GovernanceCoverageError, match="reclaimed"):
            spool.append_batches(((manifest.dataset_uri, identity, rows[:2]),))
    finally:
        spool.close()


def test_old_spool_drops_only_redundant_index_and_keeps_order_and_uniqueness(
    tmp_path: Path,
) -> None:
    manifest, refs = _dataset(tmp_path, "migration", 4)
    identity = _identity(manifest)
    rows = tuple(_row(identity, ref) for ref in refs)
    options = dict(
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=None,
    )
    root = tmp_path / "segments"
    original = SegmentedGovernanceSpool(root, **options)
    original.append_batches(((manifest.dataset_uri, identity, reversed(rows[:2])),))
    original.close()
    with sqlite3.connect(root / "index.sqlite3") as connection:
        connection.execute(
            "CREATE INDEX row_index_order ON row_index(dataset_uri,source_order,episode_uid)"
        )
    reopened = SegmentedGovernanceSpool(root, **options)
    try:
        indexes = tuple(reopened._connection.execute("PRAGMA index_list('row_index')"))
        assert "row_index_order" not in {row[1] for row in indexes}
        assert len(indexes) == 3 and all(row[2] for row in indexes)
        assert reopened._connection.execute("PRAGMA synchronous").fetchone() == (2,)
        reopened.append_batches(((manifest.dataset_uri, identity, reversed(rows[2:])),))
        actual = tuple(
            reopened._connection.execute(
                "SELECT source_order,episode_uid FROM row_index WHERE dataset_uri=? "
                "ORDER BY source_order,episode_uid",
                (manifest.dataset_uri,),
            )
        )
        assert actual == tuple((ref.source_ref.source_order, ref.episode_uid) for ref in refs)
        plan = tuple(
            reopened._connection.execute(
                "EXPLAIN QUERY PLAN SELECT source_order,episode_uid FROM row_index "
                "WHERE dataset_uri=? ORDER BY source_order,episode_uid",
                (manifest.dataset_uri,),
            )
        )
        assert all("TEMP B-TREE" not in row[3] for row in plan)
        collision = EpisodeRef.from_source(
            SourceRef("lerobot_v21", manifest.dataset_uri, "different-key", 0)
        )
        with pytest.raises(GovernanceCoverageError, match="duplicate"):
            reopened.append_batches(
                ((manifest.dataset_uri, identity, (_row(identity, collision),)),)
            )
        assert reopened._connection.execute("SELECT COUNT(*) FROM row_index").fetchone() == (4,)
    finally:
        reopened.close()


def _dataset(
    tmp_path: Path, name: str, count: int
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
        EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, str(index), index))
        for index in range(count)
    )
    return manifest, refs


def _identity(manifest: DatasetManifest) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        "run", manifest.dataset_id, manifest.dataset_uri, "lerobot_v21", "a" * 64, "b" * 64
    )


def _row(identity: GovernanceFileIdentity, ref: EpisodeRef) -> GovernanceRow:
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
    )


def test_reclaims_verified_part_and_keeps_narrow_coverage(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "large", 5)
    identity = _identity(manifest)
    rows = tuple(_row(identity, ref) for ref in refs)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {
            "episode_uid": row.episode_uid,
            "source_order": row.source_ref.source_order,
        },
    )
    try:
        spool.append_batches(((manifest.dataset_uri, identity, reversed(rows)),))
        assert spool.part_count(manifest.dataset_uri) == 3
        assert (
            spool.validate_ordered_coverage(manifest=manifest, expected_episode_refs=refs).row_count
            == 5
        )
        first = spool.segment_path(manifest.dataset_uri, 0)
        assert first.exists()
        spool.mark_contribution(
            manifest.dataset_uri, start=0, end=1, schema=GovernanceSchemaDescriptor()
        )
        assert spool.contribution_covers(manifest.dataset_uri, 0, 1)
        assert not spool.contribution_covers(manifest.dataset_uri, 0, 2)
        assert spool.reclaim_segment(manifest.dataset_uri, 0) > 0
        assert not first.exists()
        assert (
            spool.validate_ordered_coverage(manifest=manifest, expected_episode_refs=refs).row_count
            == 5
        )
        with pytest.raises(GovernanceCoverageError, match="reclaimed"):
            spool.append_batches(((manifest.dataset_uri, identity, (rows[0],)),))
    finally:
        spool.close()


def test_reclaimed_segments_feed_global_catalog_prebuild(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    first, first_refs = _dataset(root, "first", 3)
    second, second_refs = _dataset(root, "second", 1)
    manifests = {item.dataset_uri: item for item in (first, second)}
    identities = {uri: _identity(item) for uri, item in manifests.items()}
    collection = CatalogCollection.create(
        root_uri=root.as_uri(),
        datasets=tuple(
            CatalogDataset.from_manifest(
                item, collection_root_uri=root.as_uri(), source_dataset_fingerprint="a" * 64
            )
            for item in (first, second)
        ),
    )
    projector = CatalogProjector(
        tmp_path / "catalog",
        query_profile=CatalogQueryProfile(GovernanceSchemaDescriptor()),
        collection=collection,
        shard_row_limit=2,
        row_group_size=1,
    )
    ordinals = {item.dataset_uri: index for index, item in enumerate(collection.datasets)}
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests=manifests,
        identities=identities,
        ordinals=ordinals,
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: projector.project_row(
            row, dataset_ordinal=ordinals[row.source_ref.dataset_uri], run_id="run"
        ),
    )
    try:
        for manifest, refs in ((first, first_refs), (second, second_refs)):
            spool.append_batches(
                (
                    (
                        manifest.dataset_uri,
                        identities[manifest.dataset_uri],
                        (_row(identities[manifest.dataset_uri], ref) for ref in reversed(refs)),
                    ),
                )
            )
        for manifest, ranges in ((first, ((0, 1), (2, 2))), (second, ((0, 0),))):
            for start, end in ranges:
                spool.mark_contribution(
                    manifest.dataset_uri,
                    start=start,
                    end=end,
                    schema=GovernanceSchemaDescriptor(),
                )
            for index in range(spool.part_count(manifest.dataset_uri)):
                spool.reclaim_segment(manifest.dataset_uri, index)
        spool.verify_contributions(GovernanceSchemaDescriptor())
        assert spool._connection.execute("SELECT COUNT(*) FROM catalog_rows").fetchone() == (0,)
        assert {path.name for path in (tmp_path / "segments").glob("*.sqlite3")} == {
            "index.sqlite3"
        }
        prebuilder = projector.start_spool_prebuild(
            spool.path, run_id="run", projected_rows=spool.iter_projected_rows
        )
        assert prebuilder is not None
        result = prebuilder.finish(spool.contribution_covers)
        parquet = pytest.importorskip("pyarrow.parquet")
        rows = [
            row for shard in result.shards for row in parquet.read_table(shard.path).to_pylist()
        ]
        assert [(row["dataset_ordinal"], row["source_order"]) for row in rows] == [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 0),
        ]
        assert spool.metrics()["catalog_contribution_files"] == 3

        def fail_upload(_shard: object) -> None:
            raise RuntimeError("upload failed")

        failed = CatalogProjector(
            tmp_path / "failed-catalog",
            query_profile=CatalogQueryProfile(GovernanceSchemaDescriptor()),
            collection=collection,
            shard_row_limit=2,
            row_group_size=1,
        ).start_spool_prebuild(
            spool.path,
            run_id="run",
            projected_rows=spool.iter_projected_rows,
            stage_shard=fail_upload,
        )
        assert failed is not None
        with pytest.raises(RuntimeError, match="upload failed"):
            failed.finish(spool.contribution_covers)
        assert failed.metrics()["catalog_encoded_shards"] >= 1
        assert failed.metrics()["catalog_stage_failures"] == len(failed.works)
        assert failed.metrics()["catalog_staged_shards"] == 0
    finally:
        spool.close()


def test_small_datasets_share_bounded_segment_until_all_published(tmp_path: Path) -> None:
    first, first_refs = _dataset(tmp_path, "first", 1)
    second, second_refs = _dataset(tmp_path, "second", 1)
    identities = {item.dataset_uri: _identity(item) for item in (first, second)}
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={item.dataset_uri: item for item in (first, second)},
        identities=identities,
        ordinals={first.dataset_uri: 0, second.dataset_uri: 1},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=None,
    )
    try:
        spool.append_batches(
            (
                (
                    first.dataset_uri,
                    identities[first.dataset_uri],
                    (_row(identities[first.dataset_uri], first_refs[0]),),
                ),
                (
                    second.dataset_uri,
                    identities[second.dataset_uri],
                    (_row(identities[second.dataset_uri], second_refs[0]),),
                ),
            )
        )
        path = spool.segment_path(first.dataset_uri)
        assert path == spool.segment_path(second.dataset_uri)
        assert spool.mark_dataset_published(first.dataset_uri) == 0
        assert path.exists()
        assert spool.mark_dataset_published(second.dataset_uri) > 0
        assert not path.exists()
    finally:
        spool.close()


def test_patch_updates_thin_projection_before_contribution(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "patch", 1)
    identity = _identity(manifest)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {"task_names": list(row.task_names)},
    )
    try:
        spool.append_batches(((manifest.dataset_uri, identity, (_row(identity, refs[0]),)),))
        assert (
            spool.rewrite_dataset_rows(
                manifest.dataset_uri, lambda row: replace(row, task_names=("patched",))
            )
            == 1
        )
        with sqlite3.connect(spool.segment_path(manifest.dataset_uri)) as segment:
            payload = segment.execute("SELECT payload_json FROM catalog_rows").fetchone()[0]
        assert '"patched"' in payload
        spool.mark_contribution(
            manifest.dataset_uri, start=0, end=0, schema=GovernanceSchemaDescriptor()
        )
        spool.verify_contributions(GovernanceSchemaDescriptor())
        contribution = spool._contribution_path(manifest.dataset_uri, 0, 0)
        with gzip.open(contribution, "wt", encoding="utf-8") as stream:
            stream.write('[0,"changed",{"task_names":["tampered"]}]\n')
        with pytest.raises(GovernanceCoverageError, match="differs from thin row index"):
            spool.verify_contributions(GovernanceSchemaDescriptor())
        with gzip.open(contribution, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps([0, refs[0].episode_uid, None]) + "\n")
        with pytest.raises(GovernanceCoverageError, match="Catalog contribution row order differs"):
            list(spool.iter_projected_rows(manifest.dataset_uri, 0, 0))
        with pytest.raises(GovernanceSchemaError, match="sealed Governance contribution"):
            spool.rewrite_dataset_rows(manifest.dataset_uri, lambda row: row)
    finally:
        spool.close()


def test_duplicate_contribution_cannot_overwrite_frozen_file(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "duplicate-contribution", 1)
    identity = _identity(manifest)
    schema = GovernanceSchemaDescriptor()
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {"episode_uid": row.episode_uid},
    )
    try:
        spool.append_batches(((manifest.dataset_uri, identity, (_row(identity, refs[0]),)),))
        spool.mark_contribution(manifest.dataset_uri, start=0, end=0, schema=schema)
        path = spool._contribution_path(manifest.dataset_uri, 0, 0)
        original = path.read_bytes()
        with sqlite3.connect(spool.segment_path(manifest.dataset_uri)) as segment:
            segment.execute(
                "UPDATE catalog_rows SET payload_json = ? WHERE dataset_uri = ?",
                ('{"episode_uid":"changed"}', manifest.dataset_uri),
            )
        with pytest.raises(GovernanceCoverageError, match="content differs"):
            spool.mark_contribution(manifest.dataset_uri, start=0, end=0, schema=schema)
        assert path.read_bytes() == original
        spool.verify_contributions(schema)
    finally:
        spool.close()


def test_rejects_duplicate_episode_key_across_part_segments(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "duplicate", 3)
    identity = _identity(manifest)
    first = _row(identity, refs[0])
    duplicate_ref = EpisodeRef.from_source(
        SourceRef("lerobot_v21", manifest.dataset_uri, first.source_ref.episode_key, 2)
    )
    duplicate = _row(identity, duplicate_ref)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=None,
    )
    try:
        with pytest.raises(GovernanceCoverageError, match="duplicate"):
            spool.append_batches(((manifest.dataset_uri, identity, (first, duplicate)),))
    finally:
        spool.close()


def test_empty_dataset_has_no_contribution_or_segment(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "empty", 0)
    identity = _identity(manifest)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {},
    )
    try:
        assert (
            spool.validate_ordered_coverage(manifest=manifest, expected_episode_refs=refs).row_count
            == 0
        )
        spool.verify_contributions(GovernanceSchemaDescriptor())
        assert spool.mark_dataset_published(manifest.dataset_uri) == 0
        assert spool.metrics()["contribution_count"] == 0
    finally:
        spool.close()


def test_recovered_catalog_rows_replace_replayed_projection(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "recovered", 1)
    identity = _identity(manifest)
    spool = SegmentedGovernanceSpool(
        tmp_path / "segments",
        manifests={manifest.dataset_uri: manifest},
        identities={manifest.dataset_uri: identity},
        ordinals={manifest.dataset_uri: 0},
        part_row_limit=2,
        split_large_parts=True,
        catalog_projection=lambda row: {
            "source_order": row.source_ref.source_order,
            "episode_uid": row.episode_uid,
            "task_names": list(row.task_names),
        },
    )
    try:
        spool.append_batches(((manifest.dataset_uri, identity, (_row(identity, refs[0]),)),))
        formal = tmp_path / "formal-catalog.jsonl"
        formal.write_text(
            json.dumps(
                {"source_order": 0, "episode_uid": refs[0].episode_uid, "task_names": ["formal"]}
            )
            + "\n"
        )
        assert spool.replace_recovered_catalog_rows(manifest.dataset_uri, formal) == 1
        with sqlite3.connect(spool.segment_path(manifest.dataset_uri)) as segment:
            projected = json.loads(
                segment.execute("SELECT payload_json FROM catalog_rows").fetchone()[0]
            )
        assert projected["task_names"] == ["formal"]
        spool.mark_contribution(
            manifest.dataset_uri, start=0, end=0, schema=GovernanceSchemaDescriptor()
        )
        spool.verify_contributions(GovernanceSchemaDescriptor())
    finally:
        spool.close()


def _ingest(
    spool: SegmentedGovernanceSpool,
    manifest: DatasetManifest,
    identity: GovernanceFileIdentity,
    refs: tuple[EpisodeRef, ...],
) -> None:
    spool.append_batches(((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),))


def test_reconcile_keeps_settled_dataset_and_discards_unfinished(tmp_path: Path) -> None:
    done, done_refs = _dataset(tmp_path, "done", 3)
    pending, pending_refs = _dataset(tmp_path, "pending", 3)
    manifests = {item.dataset_uri: item for item in (done, pending)}
    identities = {item.dataset_uri: _identity(item) for item in (done, pending)}
    ordinals = {done.dataset_uri: 0, pending.dataset_uri: 1}
    schema = GovernanceSchemaDescriptor()

    def open_spool() -> SegmentedGovernanceSpool:
        return SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests=manifests,
            identities=identities,
            ordinals=ordinals,
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=None,
        )

    spool = open_spool()
    try:
        _ingest(spool, done, identities[done.dataset_uri], done_refs)
        spool.mark_contribution(done.dataset_uri, start=0, end=1, schema=schema)
        spool.mark_contribution(done.dataset_uri, start=2, end=2, schema=schema)
        spool.reclaim_segment(done.dataset_uri, 0)
        spool.reclaim_segment(done.dataset_uri, 1)
        spool.mark_dataset_published(done.dataset_uri)
        _ingest(spool, pending, identities[pending.dataset_uri], pending_refs)
    finally:
        spool.close()

    reopened = open_spool()
    try:
        settled = reopened.reconcile(schema=schema)
        assert settled == frozenset({done.dataset_uri})
        assert reopened.dataset_settled(done.dataset_uri, schema=schema)
        assert not reopened.dataset_settled(pending.dataset_uri, schema=schema)
        assert reopened.dataset_stats(pending.dataset_uri).row_count == 0
        assert not reopened.segment_path(pending.dataset_uri, 0).exists()
        # Shard replay rebuilds the discarded Dataset without conflicts.
        _ingest(reopened, pending, identities[pending.dataset_uri], pending_refs)
        reopened.mark_contribution(pending.dataset_uri, start=0, end=1, schema=schema)
        reopened.mark_contribution(pending.dataset_uri, start=2, end=2, schema=schema)
        reopened.verify_contributions(schema)
    finally:
        reopened.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_dataset_completion_metadata_roundtrip_and_legacy_migration(
    tmp_path: Path, legacy: bool
) -> None:
    manifest, _ = _dataset(tmp_path, "completion", 1)
    root = tmp_path / "segments"
    if legacy:
        root.mkdir()
        with sqlite3.connect(root / "index.sqlite3") as db:
            db.execute(
                "CREATE TABLE published_datasets(dataset_uri TEXT PRIMARY KEY) WITHOUT ROWID"
            )

    def open_spool():
        return SegmentedGovernanceSpool(
            root,
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: _identity(manifest)},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=None,
        )

    completion = {"schema_version": "task-annotation-completion/v1", "annotations": [{"rows": 1}]}
    with closing(open_spool()) as spool:
        assert spool.load_dataset_completion(manifest.dataset_uri) is None
        spool.mark_dataset_published(manifest.dataset_uri, reclaim=False, completion=completion)
    with closing(open_spool()) as spool:
        assert spool.load_dataset_completion(manifest.dataset_uri) == completion
        with spool._connection as db:
            db.execute("UPDATE published_datasets SET completion_json='invalid json'")
        assert spool.load_dataset_completion(manifest.dataset_uri) is None


def test_reconcile_keeps_completed_small_dataset_with_unfinished_sibling(tmp_path: Path) -> None:
    first, first_refs = _dataset(tmp_path, "first", 1)
    second, second_refs = _dataset(tmp_path, "second", 1)
    manifests = {item.dataset_uri: item for item in (first, second)}
    identities = {item.dataset_uri: _identity(item) for item in (first, second)}
    ordinals = {first.dataset_uri: 0, second.dataset_uri: 1}
    schema = GovernanceSchemaDescriptor()

    def open_spool() -> SegmentedGovernanceSpool:
        return SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests=manifests,
            identities=identities,
            ordinals=ordinals,
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=None,
        )

    spool = open_spool()
    try:
        _ingest(spool, first, identities[first.dataset_uri], first_refs)
        _ingest(spool, second, identities[second.dataset_uri], second_refs)
        spool.mark_contribution(first.dataset_uri, start=0, end=0, schema=schema)
        spool.mark_dataset_published(first.dataset_uri)
    finally:
        spool.close()

    reopened = open_spool()
    try:
        assert reopened.reconcile(schema=schema) == frozenset({first.dataset_uri})
        assert reopened.dataset_stats(first.dataset_uri).row_count == 1
        assert reopened.dataset_stats(second.dataset_uri).row_count == 0
        assert reopened.segment_path(first.dataset_uri).exists()
        assert reopened.dataset_settled(first.dataset_uri, schema=schema)
        _ingest(reopened, second, identities[second.dataset_uri], second_refs)
        reopened.mark_contribution(second.dataset_uri, start=0, end=0, schema=schema)
        reopened.verify_contributions(schema)
        reopened.mark_dataset_published(second.dataset_uri)
        assert not reopened.segment_path(first.dataset_uri).exists()
    finally:
        reopened.close()


def test_reconcile_rejects_contribution_identity_drift(tmp_path: Path) -> None:
    manifest, refs = _dataset(tmp_path, "drift", 2)
    identity = _identity(manifest)
    schema = GovernanceSchemaDescriptor()

    def open_spool(current: GovernanceFileIdentity) -> SegmentedGovernanceSpool:
        return SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: current},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=None,
        )

    spool = open_spool(identity)
    try:
        _ingest(spool, manifest, identity, refs)
        spool.mark_contribution(manifest.dataset_uri, start=0, end=1, schema=schema)
        spool.mark_dataset_published(manifest.dataset_uri)
    finally:
        spool.close()

    drifted = open_spool(replace(identity, governance_plan_fingerprint="c" * 64))
    try:
        assert drifted.reconcile(schema=schema) == frozenset()
        assert drifted.dataset_stats(manifest.dataset_uri).row_count == 0
    finally:
        drifted.close()


@pytest.mark.parametrize("corrupt", ("file", "index"))
def test_reconcile_discards_corrupt_settled_contribution(tmp_path: Path, corrupt: str) -> None:
    manifest, refs = _dataset(tmp_path, "corrupt", 2)
    identity = _identity(manifest)
    schema = GovernanceSchemaDescriptor()

    def open_spool() -> SegmentedGovernanceSpool:
        return SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: identity},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=lambda row: {"episode_uid": row.episode_uid},
        )

    first = open_spool()
    try:
        _ingest(first, manifest, identity, refs)
        first.mark_contribution(manifest.dataset_uri, start=0, end=1, schema=schema)
        first.mark_dataset_published(manifest.dataset_uri)
    finally:
        first.close()

    resumed = open_spool()
    try:
        if corrupt == "file":
            contribution = resumed._contribution_path(manifest.dataset_uri, 0, 1)
            with gzip.open(contribution, "wt", encoding="utf-8") as stream:
                stream.write('[0,"changed",{"episode_uid":"changed"}]\n')
        else:
            with resumed._connection:
                resumed._connection.execute(
                    "UPDATE row_index SET episode_uid = ? "
                    "WHERE dataset_uri = ? AND source_order = 0",
                    ("changed", manifest.dataset_uri),
                )
        assert resumed.reconcile(schema=schema) == frozenset()
        assert resumed.dataset_stats(manifest.dataset_uri).row_count == 0
        _ingest(resumed, manifest, identity, refs)
        resumed.mark_contribution(manifest.dataset_uri, start=0, end=1, schema=schema)
        resumed.verify_contributions(schema)
    finally:
        resumed.close()


def test_task_cleanup_does_not_scan_sibling_catalog_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.common.core.tasks import EpisodeRefTask

    costs = []
    connect = sqlite3.connect
    for count in (16, 512):
        manifest, refs = _dataset(tmp_path, f"catalog-cost-{count}", count)
        identity = _identity(manifest)
        with closing(
            SegmentedGovernanceSpool(
                tmp_path / str(count),
                manifests={manifest.dataset_uri: manifest},
                identities={manifest.dataset_uri: identity},
                ordinals={manifest.dataset_uri: 0},
                part_row_limit=1024,
                split_large_parts=False,
                catalog_projection=lambda row: {"episode_uid": row.episode_uid},
                retain_inputs=True,
            )
        ) as spool:
            _ingest(spool, manifest, identity, refs)
            target = EpisodeRefTask.from_refs(refs[:1])
            sibling = EpisodeRefTask.from_refs(refs[1:2])
            sibling_row = spool._connection.execute(
                "SELECT * FROM row_index WHERE episode_uid=?",
                (sibling.episode_refs[0].episode_uid,),
            ).fetchone()
            steps = 0

            def progress():
                nonlocal steps
                steps += 1
                return 0

            def measured_connect(*args, **kwargs):
                db = connect(*args, **kwargs)
                db.set_progress_handler(progress, 1)
                return db

            with monkeypatch.context() as context:
                context.setattr(sqlite3, "connect", measured_connect)
                spool._connection.set_progress_handler(progress, 1)
                try:
                    spool.discard_task_inputs(target)
                finally:
                    spool._connection.set_progress_handler(None, 0)
            costs.append(steps)
            assert (
                spool._connection.execute(
                    "SELECT * FROM row_index WHERE episode_uid=?",
                    (target.episode_refs[0].episode_uid,),
                ).fetchone()
                is None
            )
            assert (
                spool._connection.execute(
                    "SELECT * FROM row_index WHERE episode_uid=?",
                    (sibling.episode_refs[0].episode_uid,),
                ).fetchone()
                == sibling_row
            )
    assert costs[1] < costs[0] * 2


def test_durable_unfinished_inputs_reopen_and_task_reingestion_is_idempotent(
    tmp_path: Path,
) -> None:
    from recipe.common.core.tasks import EpisodeRefTask
    from recipe.govern.governance.sqlite_inputs import input_files_proof

    manifest, refs = _dataset(tmp_path, "durable", 3)
    identity = _identity(manifest)
    task = EpisodeRefTask.from_refs(refs[:2])

    def open_spool():
        return SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: identity},
            ordinals={manifest.dataset_uri: 0},
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=lambda row: {
                "episode_uid": row.episode_uid,
                "source_order": row.source_ref.source_order,
            },
            retain_inputs=True,
        )

    with closing(open_spool()) as spool:
        _ingest(spool, manifest, identity, refs[:2])
        original = input_files_proof(
            {path.name: path for path in spool.task_input_paths(task)}, initialize=True
        )
        assert original is not None
        assert spool.reclaim_segment(manifest.dataset_uri) == 0
    with closing(open_spool()) as spool:
        assert spool.reconcile(schema=GovernanceSchemaDescriptor()) == frozenset()
        assert (
            input_files_proof({path.name: path for path in spool.task_input_paths(task)})
            == original
        )
        spool.discard_task_inputs(task)
        assert spool._connection.execute("SELECT COUNT(*) FROM row_index").fetchone()[0] == 0
        _ingest(spool, manifest, identity, refs[:2])
        assert (
            input_files_proof({path.name: path for path in spool.task_input_paths(task)})
            == original
        )
        # Lightweight capabilities deliberately do not rehash otherwise-readable contents.
        path = spool.segment_path(manifest.dataset_uri)
        with sqlite3.connect(path) as db:
            db.execute("UPDATE governance_rows SET payload_json=payload_json || ' '")
        assert (
            input_files_proof({path.name: path for path in spool.task_input_paths(task)})
            == original
        )


@pytest.mark.parametrize("committed_input", [True, False])
def test_missing_shared_wide_file_respects_committed_input_capability(
    tmp_path: Path,
    committed_input: bool,
) -> None:
    first, first_refs = _dataset(tmp_path, "first", 2)
    second, second_refs = _dataset(tmp_path, "second", 2)
    manifests = {item.dataset_uri: item for item in (first, second)}
    identities = {uri: _identity(item) for uri, item in manifests.items()}
    with closing(
        SegmentedGovernanceSpool(
            tmp_path / "segments",
            manifests=manifests,
            identities=identities,
            ordinals={first.dataset_uri: 0, second.dataset_uri: 1},
            part_row_limit=10,
            split_large_parts=True,
            catalog_projection=None,
            retain_inputs=True,
            requires_input_file=lambda _uri, _path: committed_input,
        )
    ) as spool:
        _ingest(spool, first, identities[first.dataset_uri], first_refs)
        path = spool.segment_path(first.dataset_uri)
        assert path == spool.segment_path(second.dataset_uri)
        path.unlink()
        if committed_input:
            with pytest.raises(FileNotFoundError, match="required Governance input segment"):
                _ingest(spool, second, identities[second.dataset_uri], second_refs)
            assert not path.exists()
            assert spool._connection.execute("SELECT COUNT(*) FROM row_index").fetchone()[0] == 2
        else:
            # Legacy checkpoint-only recovery rebuilds intentionally disposable wide inputs.
            _ingest(spool, second, identities[second.dataset_uri], second_refs)
            assert path.exists()
            with closing(sqlite3.connect(path)) as db:
                assert db.execute("SELECT COUNT(*) FROM governance_rows").fetchone()[0] == 2
