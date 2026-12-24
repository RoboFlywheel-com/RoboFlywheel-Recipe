from __future__ import annotations

from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import OssArtifactStore, PosixArtifactStore, StorageScope
from recipe.govern.governance import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFormat,
    GovernanceRow,
    GovernanceStageRecord,
    GovernanceWriter,
)
from recipe.govern.governance.errors import GovernanceCoverageError
from recipe.govern.governance.finalization import GovernanceRowSpool


def test_writer_replaces_same_run_file_atomically(tmp_path: Path) -> None:
    dataset = (tmp_path / "dataset").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset.as_uri(),
        episode_index_uri=(dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), "0", 0))
    identity = GovernanceFileIdentity(
        "run-1", manifest.dataset_id, manifest.dataset_uri, manifest.format_name, "a" * 64, "b" * 64
    )
    store = PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL)
    writer = GovernanceWriter(store, scratch_root=tmp_path / "scratch")
    first = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref, "first"),),
        expected_episode_refs=(ref,),
        storage_format=GovernanceFormat.PARQUET,
    )
    second = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref, "second"),),
        expected_episode_refs=(ref,),
        storage_format=GovernanceFormat.PARQUET,
    )
    assert first.artifact_ref.location == second.artifact_ref.location
    assert first.artifact_ref.sha256 != second.artifact_ref.sha256
    assert second.counts.active == 1


def test_writer_rejects_changed_row_with_same_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.govern.governance.writer as writer_module

    dataset = (tmp_path / "dataset-readback").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        dataset.as_uri(),
        (dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), "0", 0))
    identity = GovernanceFileIdentity(
        "readback-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    writer = GovernanceWriter(
        PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL),
        scratch_root=tmp_path / "scratch",
    )
    original = writer_module._write_canonical_governance_records

    def change_value(path: Path, **kwargs: object) -> object:
        result = original(path, **kwargs)  # type: ignore[arg-type]
        path.write_bytes(path.read_bytes().replace(b'"first"', b'"other"'))
        return result

    monkeypatch.setattr(writer_module, "_write_canonical_governance_records", change_value)
    with pytest.raises(DataInvariantError, match="read-back differs"):
        writer.write_file(
            manifest=manifest,
            identity=identity,
            rows=(_row(identity, ref, "first"),),
            expected_episode_refs=(ref,),
            storage_format=GovernanceFormat.JSONL,
        )


def _row(identity: GovernanceFileIdentity, ref: EpisodeRef, tag: str) -> GovernanceRow:
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        task_names=(tag,),
        records=(GovernanceStageRecord(0, "tag", GovernanceOutcome.PASSED),),
    )


def test_spool_rewrites_dataset_rows_in_bounded_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = (tmp_path / "rewrite-dataset").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        dataset.as_uri(),
        (dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=5,
    )
    identity = GovernanceFileIdentity(
        "rewrite-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), str(i), i))
        for i in range(5)
    )
    with GovernanceRowSpool(tmp_path / "rewrite.sqlite3") as spool:
        spool.append_rows(
            (_row(identity, ref, f"before-{i}") for i, ref in enumerate(refs)),
            dataset_uri=manifest.dataset_uri,
            identity=identity,
        )
        monkeypatch.setattr("recipe.govern.governance.finalization._SQLITE_BATCH_ROW_LIMIT", 2)
        assert (
            spool.rewrite_dataset_rows(
                manifest.dataset_uri,
                lambda row: _row(
                    identity,
                    EpisodeRef.from_source(row.source_ref),
                    "after",
                ),
            )
            == 5
        )
        assert [row.task_names for row in spool.dataset_rows(manifest.dataset_uri)] == [
            ("after",)
        ] * 5
        assert (
            spool.validate_ordered_coverage(
                manifest=manifest,
                identity=identity,
                expected_episode_refs=refs,
            ).row_count
            == 5
        )


@pytest.mark.parametrize(
    "process_seal,failure",
    [
        (False, None),
        (True, None),
        (True, "launch"),
        (True, "exit"),
        (True, "reply"),
        (True, "content"),
        (True, "size"),
        (True, "sha"),
        (True, "rowcount"),
        (True, "metrics"),
        (True, "missing"),
        (True, "encode"),
    ],
)
@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
def test_seal_part_reuses_verified_uncommitted_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_seal: bool,
    failure: str | None,
    storage_format: GovernanceFormat,
) -> None:
    import recipe.govern.governance.writer as writer_module

    monkeypatch.setattr(writer_module, "_PROCESS_SEAL_MIN_ROWS", 1 if process_seal else 2)
    calls = []
    original_run = writer_module.subprocess.run

    def tracked(*args, **kwargs):
        calls.append(args)
        if failure == "launch":
            raise OSError("injected worker start failure")
        if failure == "exit":
            return writer_module.subprocess.CompletedProcess(args[0], 1, "", "injected failure")
        if failure == "reply":
            return writer_module.subprocess.CompletedProcess(args[0], 0, "{}", "")
        if failure in {"content", "encode"}:
            injection = """
import sys
from dataclasses import replace
import recipe.govern.governance._part_seal_worker as worker
from recipe.govern.governance.schema import read_governance_file, write_canonical_governance_file
original = worker._write_spooled_governance_file
def corrupt(path, *, metadata, **kwargs):
    print("fault-hook-entered", file=sys.stderr, flush=True)
    identity = original(path, metadata=metadata, **kwargs)
    _, rows = read_governance_file(path, storage_format=metadata.storage_format)
    write_canonical_governance_file(path, metadata=metadata,
        rows=(replace(row, task_names=("changed",)) for row in rows))
    return identity
def fail_partial(path, **kwargs):
    print("fault-hook-entered", file=sys.stderr, flush=True)
    path.write_bytes(b"partial")
    raise RuntimeError("injected encoding failure")
worker._write_spooled_governance_file = PATCH
worker.main()
""".replace("PATCH", "corrupt" if failure == "content" else "fail_partial")
            completed = original_run([args[0][0], "-c", injection], **kwargs)
            assert "fault-hook-entered" in completed.stderr
            return completed
        completed = original_run(*args, **kwargs)
        if failure in {"size", "sha", "rowcount", "metrics", "missing"}:
            import json

            response = json.loads(completed.stdout)
            if failure == "size":
                response["size_bytes"] += 1
            elif failure == "sha":
                response["sha256"] = "Z" * 64
            elif failure == "rowcount":
                response["row_count"] += 1
            elif failure == "metrics":
                response["cpu_seconds"] = float("nan")
            else:
                Path(json.loads(kwargs["input"])["path"]).unlink()
            return writer_module.subprocess.CompletedProcess(
                completed.args, 0, json.dumps(response), completed.stderr
            )
        return completed

    monkeypatch.setattr(writer_module.subprocess, "run", tracked)
    dataset = (tmp_path / "dataset-presealed").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        dataset.as_uri(),
        (dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), "0", 0))
    identity = GovernanceFileIdentity(
        "presealed-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    spool_path = tmp_path / "presealed.sqlite3"
    with GovernanceRowSpool(spool_path) as spool:
        spool.append_rows(
            (_row(identity, ref, "same"),),
            dataset_uri=manifest.dataset_uri,
            identity=identity,
        )
    writer = GovernanceWriter(
        PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL),
        scratch_root=tmp_path / "scratch",
    )
    kwargs = {
        "manifest": manifest,
        "identity": identity,
        "source_spool_path": spool_path,
        "part_index": 0,
        "after": None,
        "end": (0, "\U0010ffff"),
        "expected_rows": 1,
        "storage_format": storage_format,
        "schema_descriptor": writer_module.GovernanceSchemaDescriptor(),
    }
    if failure is not None:

        def must_not_publish(*args, **kwargs):
            pytest.fail("a failed validation must not publish its part")

        monkeypatch.setattr(writer, "_publish_local", must_not_publish)
        with pytest.raises(DataInvariantError, match="read-back"):
            writer.seal_part(**kwargs)  # type: ignore[arg-type]
        assert len(calls) == 1
        assert not tuple((tmp_path / "scratch").glob(".presealed-run.seal.*"))
        return
    first = writer.seal_part(**kwargs)  # type: ignore[arg-type]
    assert len(calls) == int(process_seal)

    def fail_encode(*args: object, **kwargs: object) -> None:
        raise AssertionError("valid presealed part was re-encoded")

    monkeypatch.setattr(writer_module, "_write_spooled_governance_file", fail_encode)
    repeated = writer.seal_part(**kwargs)  # type: ignore[arg-type]
    assert repeated.identity == first.identity
    assert len(calls) == int(process_seal)


@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
@pytest.mark.parametrize("count_error", ["missing", "extra", "state"])
def test_readback_checks_observed_counts_against_metadata(
    tmp_path: Path, storage_format: GovernanceFormat, count_error: str
) -> None:
    import recipe.govern.governance.writer as writer_module

    dataset = (tmp_path / "count-dataset").as_uri()
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset, "0", 0))
    manifest = DatasetManifest("lerobot_v21", dataset, dataset + "/meta/episodes.jsonl")
    identity = GovernanceFileIdentity(
        "count-run", manifest.dataset_id, dataset, "lerobot_v21", "a" * 64, "b" * 64
    )
    row = _row(identity, ref, "same")
    declared_count = {"missing": 2, "extra": 0, "state": 1}[count_error]
    counts = writer_module.GovernanceCounts(
        active=0 if count_error == "state" else declared_count,
        failed=0,
        filtered=1 if count_error == "state" else 0,
    )
    metadata = writer_module.GovernanceFileMetadata(
        identity=identity,
        storage_format=storage_format,
        row_count=declared_count,
        counts=counts,
        schema_descriptor=row.schema_descriptor,
    )
    path = tmp_path / f"wrong-count.{storage_format.value}"
    writer_module._write_canonical_governance_records(
        path, metadata=metadata, records=(row.to_file_dict(),)
    )
    with pytest.raises(DataInvariantError, match="read-back"):
        writer_module._verify_local_governance_file(
            path, metadata, (writer_module.governance_row_digest(row),), row_batch_size=1
        )


@pytest.mark.parametrize("changed", ["task_names", "records", "artifact_refs"])
def test_parquet_readback_compares_all_fields_even_with_identical_counts(tmp_path, changed):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.govern.governance import writer as writer_module

    dataset = (tmp_path / "dataset").as_uri()
    manifest = DatasetManifest("lerobot_v21", dataset, dataset + "/meta/episodes.jsonl")
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset, "0", 0))
    identity = GovernanceFileIdentity(
        "readback-run", manifest.dataset_id, dataset, "lerobot_v21", "a" * 64, "b" * 64
    )
    row = _row(identity, ref, "中文")
    metadata = writer_module.GovernanceFileMetadata(
        identity=identity,
        storage_format=GovernanceFormat.PARQUET,
        row_count=1,
        counts=writer_module.GovernanceCounts(active=1, filtered=0, failed=0),
        schema_descriptor=row.schema_descriptor,
    )
    path = tmp_path / "changed.parquet"
    writer_module._write_canonical_governance_records(
        path, metadata=metadata, records=(row.to_file_dict(),)
    )
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    records = parquet.read().to_pylist()
    if changed == "task_names":
        records[0][changed] = ["changed"]
    elif changed == "records":
        records[0][changed][0]["stage_name"] = "changed"
    else:
        records[0][changed] = ["{}"]
    pq.write_table(pa.Table.from_pylist(records, schema=schema), path)
    with pytest.raises(DataInvariantError, match="read-back"):
        writer_module._verify_local_governance_file(
            path, metadata, (writer_module.governance_row_digest(row),)
        )


@pytest.mark.parametrize("corrupt", [False, True])
def test_parquet_readback_preserves_legacy_artifact_normalization(tmp_path, corrupt):
    import json
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.storage import ArtifactRef, ArtifactState, StorageRole
    from recipe.govern.governance import writer as writer_module

    dataset = (tmp_path / "dataset").as_uri()
    manifest = DatasetManifest("lerobot_v21", dataset, dataset + "/meta/episodes.jsonl")
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", dataset, "0", 0))
    identity = GovernanceFileIdentity(
        "normalization-run", manifest.dataset_id, dataset, "lerobot_v21", "a" * 64, "b" * 64
    )
    store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    artifact = ArtifactRef(
        store.parse_location((tmp_path / "artifact.bin").as_uri(), role=StorageRole.GOVERNANCE),
        "metadata",
        5,
        ArtifactState.COMMITTED,
        sha256="c" * 64,
    )
    row = replace(_row(identity, ref, "中文"), artifact_refs=(artifact,))
    metadata = writer_module.GovernanceFileMetadata(
        identity=identity,
        storage_format=GovernanceFormat.PARQUET,
        row_count=1,
        counts=writer_module.GovernanceCounts(active=1, filtered=0, failed=0),
        schema_descriptor=row.schema_descriptor,
    )
    path = tmp_path / "legacy.parquet"
    writer_module._write_canonical_governance_records(
        path, metadata=metadata, records=(row.to_file_dict(),)
    )
    parquet = pq.ParquetFile(path)
    records = parquet.read().to_pylist()
    raw = json.loads(records[0]["artifact_refs"][0])
    raw.update(version=None, producer=None, source_identity=None, legacy_note="ignored")
    if corrupt:
        raw["sha256"] = "d" * 64
    records[0]["artifact_refs"] = [json.dumps(raw, ensure_ascii=False)]
    pq.write_table(pa.Table.from_pylist(records, schema=parquet.schema_arrow), path)
    expected = (writer_module.governance_row_digest(row),)
    if corrupt:
        with pytest.raises(DataInvariantError, match="read-back"):
            writer_module._verify_local_governance_file(path, metadata, expected)
    else:
        writer_module._verify_local_governance_file(path, metadata, expected)


@pytest.mark.parametrize("single_file_row_limit", [1, 100])
def test_writer_reuses_finalization_spool_with_exact_coverage(
    tmp_path: Path, single_file_row_limit: int
) -> None:
    dataset = (tmp_path / "dataset-spool").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        dataset.as_uri(),
        (dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=2,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), str(i), i))
        for i in range(2)
    )
    identity = GovernanceFileIdentity(
        "spool-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    rows = tuple(_row(identity, ref, f"tag-{i}") for i, ref in enumerate(refs))
    spool_path = tmp_path / "existing-rows.sqlite3"
    with GovernanceRowSpool(spool_path) as spool:
        spool.append_rows(reversed(rows), dataset_uri=manifest.dataset_uri, identity=identity)
    writer = GovernanceWriter(
        PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=single_file_row_limit,
        part_row_limit=1,
    )
    regular = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=reversed(rows),
        expected_episode_refs=refs,
        storage_format=GovernanceFormat.PARQUET,
    )
    reused = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(),
        expected_episode_refs=refs,
        storage_format=GovernanceFormat.PARQUET,
        source_spool_path=spool_path,
    )
    assert reused.output_form == regular.output_form
    assert reused.artifact_ref.identity == regular.artifact_ref.identity
    assert reused.counts == regular.counts
    with pytest.raises(GovernanceCoverageError, match="coverage differs"):
        writer.write_file(
            manifest=manifest,
            identity=identity,
            rows=(),
            expected_episode_refs=(refs[1], refs[0]),
            storage_format=GovernanceFormat.PARQUET,
            source_spool_path=spool_path,
        )


def test_writer_auto_shards_with_manifest_last_layout(tmp_path: Path) -> None:
    import json

    dataset = (tmp_path / "sharded-dataset").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset.as_uri(),
        episode_index_uri=(dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=5,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), str(index), index))
        for index in range(5)
    )
    identity = GovernanceFileIdentity(
        "sharded-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    store = PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL)
    writer = GovernanceWriter(
        store,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=2,
        part_row_limit=2,
    )

    result = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref, f"tag-{ref.source_ref.source_order}") for ref in reversed(refs)),
        expected_episode_refs=refs,
        storage_format=GovernanceFormat.PARQUET,
    )

    output = dataset / "meta/roboflywheel/governance/sharded-run"
    manifest_raw = json.loads((output / "_manifest.json").read_text())
    assert result.output_form == "sharded"
    assert result.part_count == 3
    assert result.artifact_ref.location.uri == (output / "_manifest.json").as_uri()
    assert [part["row_count"] for part in manifest_raw["parts"]] == [2, 2, 1]
    assert [part["min_episode_index"] for part in manifest_raw["parts"]] == [0, 2, 4]
    assert [part["max_episode_index"] for part in manifest_raw["parts"]] == [1, 3, 4]
    assert not (dataset / "meta/roboflywheel/governance/sharded-run.parquet").exists()
    assert sorted(path.name for path in output.glob("part-*.parquet")) == [
        "part-00000.parquet",
        "part-00001.parquet",
        "part-00002.parquet",
    ]


def test_sharded_writer_leaves_no_manifest_when_later_part_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import recipe.govern.governance.writer as writer_module

    dataset = (tmp_path / "dataset-barrier").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset.as_uri(),
        episode_index_uri=(dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=3,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), str(index), index))
        for index in range(3)
    )
    identity = GovernanceFileIdentity(
        "barrier-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    store = PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL)
    writer = GovernanceWriter(
        store,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    )
    original = writer_module._write_spooled_governance_file
    materialized = 0

    def fail_second_part(*args: object, **kwargs: object) -> object:
        nonlocal materialized
        materialized += 1
        if materialized == 2:
            raise OSError("injected local part failure")
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(writer_module, "_write_spooled_governance_file", fail_second_part)

    with pytest.raises(OSError, match="injected local part failure"):
        writer.write_file(
            manifest=manifest,
            identity=identity,
            rows=(_row(identity, ref, f"tag-{index}") for index, ref in enumerate(refs)),
            expected_episode_refs=refs,
            storage_format=GovernanceFormat.PARQUET,
        )

    assert materialized >= 2
    assert not (dataset / "meta/roboflywheel/governance/barrier-run/manifest.json").exists()
    assert list((dataset / "meta/roboflywheel/governance/barrier-run").glob("*.parquet"))


@pytest.mark.parametrize("damage_first_part", [False, True])
def test_sharded_writer_recovers_verified_part_before_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage_first_part: bool,
) -> None:
    import recipe.govern.governance.writer as writer_module

    dataset = (tmp_path / "dataset-recovery").resolve()
    dataset.mkdir()
    manifest = DatasetManifest(
        "lerobot_v21",
        dataset.as_uri(),
        (dataset / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=2,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", dataset.as_uri(), str(i), i))
        for i in range(2)
    )
    identity = GovernanceFileIdentity(
        "partial-run",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    writer = GovernanceWriter(
        PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    )
    original_publish = writer._publish_local

    def fail_second_part(*args: object, **kwargs: object) -> object:
        if kwargs["key"].endswith("part-00001.parquet"):
            raise OSError("injected upload failure")
        return original_publish(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(writer, "_publish_local", fail_second_part)
    with pytest.raises(OSError, match="injected upload failure"):
        writer.write_file(
            manifest=manifest,
            identity=identity,
            rows=(_row(identity, ref, f"tag-{i}") for i, ref in enumerate(refs)),
            expected_episode_refs=refs,
            storage_format=GovernanceFormat.PARQUET,
        )
    first_part = dataset / "meta/roboflywheel/governance/partial-run/part-00000.parquet"
    assert first_part.exists()
    if damage_first_part:
        first_part.write_bytes(b"corrupt")

    monkeypatch.setattr(writer, "_publish_local", original_publish)
    original_encode = writer_module._write_spooled_governance_file
    encoded: list[str] = []

    def track_encode(path: Path, **kwargs: object) -> object:
        encoded.append(path.name)
        return original_encode(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(writer_module, "_write_spooled_governance_file", track_encode)
    result = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref, f"tag-{i}") for i, ref in enumerate(refs)),
        expected_episode_refs=refs,
        storage_format=GovernanceFormat.PARQUET,
    )
    assert result.part_count == 2
    assert sorted(encoded) == (
        ["part-00000.parquet", "part-00001.parquet"]
        if damage_first_part
        else ["part-00001.parquet"]
    )


def test_sharded_writer_uploads_each_object_once_without_readback(
    tmp_path: Path,
) -> None:
    dataset_uri = "oss://bucket/root/dataset"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=2,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", dataset_uri, str(index), index))
        for index in range(2)
    )
    identity = GovernanceFileIdentity(
        "readback-barrier",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    transport = FakeOssTransport()
    writer = GovernanceWriter(
        OssArtifactStore(
            "oss://bucket/root",
            transport=transport,
            write_prefixes=("meta/roboflywheel/governance",),
            write_prefix_mode="dataset_relative",
        ),
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    )

    published = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref, f"tag-{index}") for index, ref in enumerate(refs)),
        expected_episode_refs=refs,
        storage_format=GovernanceFormat.PARQUET,
    )
    first_uploads = tuple(transport.uploaded_files)

    repeated = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref, f"tag-{index}") for index, ref in enumerate(refs)),
        expected_episode_refs=refs,
        storage_format=GovernanceFormat.PARQUET,
    )

    assert published.output_form == repeated.output_form == "sharded"
    assert len(first_uploads) == 3
    assert len(set(first_uploads)) == 3
    assert tuple(transport.uploaded_files) == first_uploads
    assert transport.opened_objects == []
    assert any(key.endswith("_manifest.json") for _, key in transport.objects)


def test_explicit_publication_window_bounds_native_batches_and_parquet_groups(tmp_path):
    import pyarrow.parquet as pq

    from recipe.govern.governance.schema import stream_governance_file

    uri = (tmp_path / "dataset-window").as_uri()
    manifest = DatasetManifest(
        "lerobot_v21",
        uri,
        f"{uri}/episodes.jsonl",
        expected_episode_count=7,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef(manifest.format_name, uri, str(i), i)) for i in range(7)
    )
    identity = GovernanceFileIdentity(
        "window-run",
        manifest.dataset_id,
        uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )
    rows = tuple(_row(identity, ref, "same") for ref in refs)
    with GovernanceRowSpool(tmp_path / "window.sqlite3") as spool:
        spool.append_rows(rows, dataset_uri=uri, identity=identity)
        assert [
            len(batch)
            for batch in spool.dataset_parquet_batches(
                uri,
                identity=identity,
                schema_descriptor=rows[0].schema_descriptor,
                row_batch_size=2,
            )
        ] == [2, 2, 2, 1]
    writer = GovernanceWriter(
        PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL),
        scratch_root=tmp_path / "scratch",
        row_batch_size=2,
        file_work_concurrency=1,
    )
    output = writer.write_file(
        manifest=manifest,
        identity=identity,
        rows=iter(rows),
        expected_episode_refs=iter(refs),
        storage_format=GovernanceFormat.PARQUET,
    )
    from urllib.parse import unquote, urlsplit

    path = Path(unquote(urlsplit(output.artifact_ref.location.uri).path))
    assert pq.ParquetFile(path).num_row_groups == 4
    metadata, restored = stream_governance_file(path, storage_format=GovernanceFormat.PARQUET)
    assert metadata.row_count == 7
    assert tuple(restored) == rows
