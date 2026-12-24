from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import (
    OutputKind,
    OutputRouter,
    PosixArtifactStore,
    StorageNotFoundError,
    StorageScope,
    StoreSet,
)
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.governance.annotation.errors import AnnotationSchemaError
from recipe.govern.governance.annotation.finalization import AnnotationRowSpool
from recipe.govern.governance.annotation.models import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
    EpisodeViewRef,
)
from recipe.govern.governance.descriptor import CATALOG_CORE_COLUMNS
from recipe.govern.governance.errors import GovernanceCoverageError, GovernanceSchemaError
from recipe.govern.governance.finalization import GovernanceRowSpool
from recipe.govern.governance.frame_detection_publication import (
    FrameDetectionSpool,
    task_detection_key,
    write_task_detections,
)
from recipe.govern.governance.replay_records import (
    ReplayEncodingSpec,
    prepare_task_replay,
)
from recipe.govern.governance.schema import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceRow,
)
from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool
from recipe.govern.pipeline.replay_decoder import ReplayDecoder
from recipe.govern.pipeline.shard_checkpoint_runtime import _validate_result
from recipe.govern.stages.writers.governance import GovernanceTaskResult


def _fixture(tmp_path):
    manifest = DatasetManifest(
        "lerobot_v21",
        tmp_path.as_uri(),
        (tmp_path / "episodes.jsonl").as_uri(),
        expected_episode_count=3,
    )
    refs = tuple(
        EpisodeRef.from_source(
            SourceRef(
                manifest.format_name,
                manifest.dataset_uri,
                str(i),
                i,
            )
        )
        for i in range(3)
    )
    task = EpisodeRefTask.from_refs(refs)
    identity = GovernanceFileIdentity(
        "run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    rows = tuple(
        GovernanceRow.create(
            identity,
            episode_uid=ref.episode_uid,
            source_ref=ref.source_ref,
            episode_state=GovernanceEpisodeState.ACTIVE,
            task_names=("中文\n🙂",),
            frame_count=10,
        )
        for ref in refs
    )
    producer = DerivationProducer.from_parameters(name="label", version="1", parameters={})
    derivations = tuple(
        EpisodeDerivation(
            ref.episode_uid,
            ref.source_ref.source_order,
            manifest.dataset_uri,
            producer,
            DerivationResult(
                ()
                if i == 0
                else tuple(
                    DerivedEpisodeSpec(
                        f"child-{j}",
                        j,
                        EpisodeViewRef(ref.episode_uid, j, j + 1),
                        {},
                        {"label": "中文\n🙂"},
                        {},
                    )
                    for j in range(i)
                ),
                "empty" if i == 0 else None,
            ),
        )
        for i, ref in enumerate(refs)
    )
    return (
        manifest,
        task,
        GovernanceTaskResult(manifest.dataset_uri, task.task_id, rows, derivations),
    )


@pytest.mark.parametrize("catalog_enabled", [False, True])
def test_prepared_records_preserve_both_sql_views_and_annotation_counts(tmp_path, catalog_enabled):
    manifest, task, result = _fixture(tmp_path)
    spec = ReplayEncodingSpec(manifest, 7, () if catalog_enabled else None)
    assert ReplayEncodingSpec.from_dict(spec.to_dict()) == spec
    prepared = prepare_task_replay(result, spec)
    _validate_result(task, prepared, manifest)

    def projection(row):
        raw = row.to_file_dict()
        return {key: 7 if key == "dataset_ordinal" else raw[key] for key in CATALOG_CORE_COLUMNS}

    projection_fn = projection if catalog_enabled else None
    with closing(
        SegmentedGovernanceSpool(
            tmp_path / "proof",
            manifests={manifest.dataset_uri: manifest},
            identities={manifest.dataset_uri: prepared.identity},
            ordinals={manifest.dataset_uri: 7},
            part_row_limit=2,
            split_large_parts=True,
            catalog_projection=projection_fn,
            retain_inputs=True,
        )
    ) as spool:
        spool.append_batches(((result.dataset_uri, prepared.identity, prepared.rows),))
        assert spool._connection.execute("SELECT COUNT(*) FROM row_index").fetchone()[0] == len(
            task.episode_refs
        )
    with (
        GovernanceRowSpool(tmp_path / "old.sqlite3", catalog_projection=projection_fn) as old,
        GovernanceRowSpool(tmp_path / "new.sqlite3", catalog_projection=projection_fn) as new,
    ):
        old.append_rows(result.rows, dataset_uri=result.dataset_uri)
        new.append_batches(((result.dataset_uri, prepared.identity, prepared.rows),))
        for table in ("governance_rows", "catalog_rows", "dataset_row_context"):
            assert (
                old._connection.execute(f"SELECT * FROM {table}").fetchall()
                == new._connection.execute(f"SELECT * FROM {table}").fetchall()
            )
        assert old.catalog_payload_bytes == new.catalog_payload_bytes
        with pytest.raises(GovernanceCoverageError, match="duplicate"):
            new.append_batches(((result.dataset_uri, prepared.identity, prepared.rows),))

    path = tmp_path / "prepared-annotations.sqlite3"
    with (
        AnnotationRowSpool(tmp_path / "old-annotations.sqlite3") as old,
        AnnotationRowSpool(path, durable=False) as new,
    ):
        old.append_derivations(manifest, result.derivations)
        assert new.append_prepared(prepared) == 4
        assert list(old.rows()) == list(new.rows())
        assert old.stats() == new.stats()
        assert list(old._file_records()) == list(new._file_records())
        with pytest.raises(AnnotationSchemaError, match="duplicate"):
            new.append_prepared(prepared)
        assert old.stats() == new.stats()

    def read_existing():
        with AnnotationRowSpool(path, read_only_dataset_id=manifest.dataset_id) as spool:
            return spool.stats(), list(spool.rows())

    with ThreadPoolExecutor(max_workers=1) as pool:
        stats, rows = pool.submit(read_existing).result()
    assert stats.row_count == len(rows) == 4
    with pytest.raises(AnnotationSchemaError, match="Dataset differs"):
        AnnotationRowSpool(path, read_only_dataset_id="wrong")


def test_prepared_packet_rejects_corruption_and_parent_coverage(tmp_path):
    manifest, task, result = _fixture(tmp_path)
    prepared = prepare_task_replay(result, ReplayEncodingSpec(manifest, 0, None))
    broken = prepared.rows[0]._replace(payload_json=prepared.rows[0].payload_json + " ")
    with GovernanceRowSpool(tmp_path / "rows.sqlite3") as spool:
        with pytest.raises(GovernanceSchemaError, match="digest differs"):
            spool.append_batches(((result.dataset_uri, prepared.identity, (broken,)),))
        assert spool.dataset_stats(result.dataset_uri).row_count == 0
    with pytest.raises(DataInvariantError, match="coverage"):
        _validate_result(task, replace(prepared, rows=prepared.rows[:-1]), manifest)
    broken_annotation = prepared.annotation_rows[0]._replace(parent_episode_uid="unknown")
    with AnnotationRowSpool(tmp_path / "annotation.sqlite3") as spool:
        with pytest.raises(AnnotationSchemaError, match="scope"):
            spool.append_prepared(replace(prepared, annotation_rows=(broken_annotation,)))
        assert spool.stats().row_count == 0
        with pytest.raises(AnnotationSchemaError, match="coverage"):
            spool.append_prepared(replace(prepared, annotation_rows=prepared.annotation_rows[:-1]))
        assert spool.stats().row_count == 0


def test_prepared_replay_reads_independent_frame_detection_artifact(tmp_path):
    manifest, _, result = _fixture(tmp_path)
    detections = tuple(
        (
            row.episode_uid,
            {
                "pipeline.0.action_trajectory_quality": {
                    "success": True,
                    "frame_count": 2,
                    "sudden_change_frames": "Ag==" if index == 0 else "AA==",
                    "extreme_value_frames": "AA==",
                    "static_frames": "AA==",
                }
            },
        )
        for index, row in enumerate(result.rows)
    )
    result = replace(result, frame_detections=detections)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    target = OutputRouter(StoreSet({"root": store})).resolve_dataset(
        OutputKind.GOVERNANCE, manifest.dataset_uri
    )
    write_task_detections(result, target, "run")
    prepared = prepare_task_replay(result, ReplayEncodingSpec(manifest, 0, None))
    with (
        FrameDetectionSpool(tmp_path / "original.sqlite3") as original,
        FrameDetectionSpool(tmp_path / "prepared.sqlite3") as replay,
    ):
        original.append(result)
        replay.append(prepared, target=target, run_id="run")
        original_rows = original._connection.execute(
            "SELECT * FROM detections ORDER BY episode_uid"
        ).fetchall()
        replay_rows = replay._connection.execute(
            "SELECT * FROM detections ORDER BY episode_uid"
        ).fetchall()
        assert original_rows == replay_rows
    artifact = tmp_path / task_detection_key("run", result.task_id)
    artifact.write_bytes(b"corrupt")
    with (
        FrameDetectionSpool(tmp_path / "corrupt.sqlite3") as spool,
        pytest.raises(ValueError, match="version"),
    ):
        spool.append(prepared, target=target, run_id="run")
    artifact.unlink()
    with (
        FrameDetectionSpool(tmp_path / "missing.sqlite3") as spool,
        pytest.raises(StorageNotFoundError),
    ):
        spool.append(prepared, target=target, run_id="run")


def test_real_decoder_prepares_old_v1_and_still_checks_sha(tmp_path):
    manifest, _, result = _fixture(tmp_path)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    spec = ReplayEncodingSpec(manifest, 2, ())
    decoder = ReplayDecoder(tmp_path / "checkpoint", budget_bytes=128 * 1024**2, max_workers=2)
    try:
        decoded = decoder.submit(descriptor, result.task_id, encoding_spec=spec).result(timeout=30)
        assert decoded.result == prepare_task_replay(result, spec)
        assert decoded.required_bytes > 0 and decoded.serial_required_bytes > 0
        legacy_decoded = decoder.submit(descriptor, result.task_id).result(timeout=30)
        assert decoded.serial_required_bytes == legacy_decoded.serial_required_bytes
        (legacy,) = tuple(files.iter_results(descriptor, task_id=result.task_id))
        assert legacy == result
        path = files.root / descriptor.relative_path
        path.write_bytes(path.read_bytes()[:-1] + b"!")
        with pytest.raises(DataInvariantError, match="Task replay failed.*SHA-256 differs"):
            decoder.submit(descriptor, result.task_id, encoding_spec=spec).result(timeout=30)
    finally:
        decoder.close()
    assert all(process.poll() is not None for process in decoder._processes)


def test_spec_rejects_false_dataset_identity_and_unknown_columns(tmp_path):
    manifest, _, result = _fixture(tmp_path)
    spec = ReplayEncodingSpec(manifest, 0, None)
    raw = spec.to_dict()
    raw["manifest"] = {**manifest.to_dict(), "dataset_id": "wrong"}
    with pytest.raises(DataInvariantError, match="Dataset identity"):
        ReplayEncodingSpec.from_dict(raw)
    with pytest.raises(DataInvariantError, match="Catalog columns"):
        prepare_task_replay(result, ReplayEncodingSpec(manifest, 0, ("unknown",)))


def test_prepared_annotation_batch_rolls_back_all_tasks(tmp_path):
    manifest, _, result = _fixture(tmp_path)
    prepared = prepare_task_replay(result, ReplayEncodingSpec(manifest, 0, None))
    with AnnotationRowSpool(tmp_path / "rows.sqlite3", durable=False) as spool:
        statements = []
        spool._connection.set_trace_callback(statements.append)
        with pytest.raises(AnnotationSchemaError, match="duplicate"):
            spool.append_prepared_many((prepared, prepared))
        assert spool.stats().row_count == 0
        assert spool.prepared_transaction_count == 0
        assert statements.count("ROLLBACK") == 1
        spool.append_prepared_many((prepared,))
        assert spool.stats().row_count == 4
        assert spool.prepared_transaction_count == 1


def test_decoder_uses_its_source_tree_when_caller_directory_shadows_recipe(tmp_path, monkeypatch):
    manifest, _, result = _fixture(tmp_path)
    files = ResultShardFiles(tmp_path / "checkpoint", run_id="run")
    descriptor = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
    shadow = tmp_path / "caller"
    package = shadow / "recipe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('caller package must not load')")
    monkeypatch.chdir(shadow)
    decoder = ReplayDecoder(Path("../checkpoint"), budget_bytes=128 * 1024**2, max_workers=2)
    try:
        decoded = decoder.submit(
            descriptor, result.task_id, encoding_spec=ReplayEncodingSpec(manifest, 0, None)
        ).result(timeout=30)
        assert decoded.result == prepare_task_replay(result, ReplayEncodingSpec(manifest, 0, None))
    finally:
        decoder.close()


def test_annotation_spool_reads_legacy_duplicate_payload_without_rewriting(tmp_path):
    import hashlib
    import sqlite3

    manifest, _, result = _fixture(tmp_path)
    path = tmp_path / "legacy.sqlite3"
    with AnnotationRowSpool(path) as spool:
        spool.append_derivations(manifest, result.derivations)
        expected = list(spool.rows())
        assert "row_json" not in {
            column[1] for column in spool._connection.execute("PRAGMA table_info(annotation_rows)")
        }
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE annotation_rows ADD COLUMN row_json TEXT")
        connection.execute("UPDATE annotation_rows SET row_json=file_json")
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    with AnnotationRowSpool(path, read_only_dataset_id=manifest.dataset_id) as reader:
        assert list(reader.rows()) == expected
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE annotation_rows SET row_json=row_json || ' '")
    with pytest.raises(AnnotationSchemaError, match="copies differ"):
        AnnotationRowSpool(path, read_only_dataset_id=manifest.dataset_id)


@pytest.mark.parametrize("durable,expected_page_size", [(True, 4096), (False, 16384)])
def test_annotation_scratch_page_layout_preserves_readonly_rows(
    tmp_path, durable, expected_page_size
):
    manifest, _, result = _fixture(tmp_path)
    path = tmp_path / "rows.sqlite3"
    with AnnotationRowSpool(path, durable=durable) as spool:
        assert spool._connection.execute("PRAGMA page_size").fetchone() == (expected_page_size,)
        spool.append_derivations(manifest, result.derivations)
        expected = list(spool.rows())
    with AnnotationRowSpool(path, read_only_dataset_id=manifest.dataset_id) as reader:
        assert reader._connection.execute("PRAGMA page_size").fetchone() == (expected_page_size,)
        assert list(reader.rows()) == expected
