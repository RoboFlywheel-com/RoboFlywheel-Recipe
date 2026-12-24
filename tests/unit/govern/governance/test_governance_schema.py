from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.storage._io import compute_file_identity
from recipe.govern.governance import (
    CatalogQueryProfile,
    GovernanceCounts,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFileMetadata,
    GovernanceFormat,
    GovernanceLineage,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceRow,
    GovernanceSchemaDescriptor,
    GovernanceSchemaError,
    GovernanceStageRecord,
    read_governance_file,
    validate_governance_coverage,
    validate_governance_run_id,
    write_canonical_governance_file,
    write_governance_file,
)


def test_run_id_is_path_safe() -> None:
    assert validate_governance_run_id("run-1.alpha") == "run-1.alpha"
    for value in ("", " run", ".hidden", "a/b", "中文", "a" * 129):
        with pytest.raises(GovernanceSchemaError):
            validate_governance_run_id(value)


@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
def test_skipped_state_roundtrip_counts_and_explicit_version_boundary(tmp_path, storage_format):
    manifest, refs = _manifest_and_refs(tmp_path, count=2)
    descriptor = _descriptor()
    identity = _identity(manifest, "conditional", descriptor)
    active = _row(identity, descriptor, refs[0], state=GovernanceEpisodeState.ACTIVE)
    skipped = replace(
        _row(identity, descriptor, refs[1], state=GovernanceEpisodeState.ACTIVE),
        episode_state=GovernanceEpisodeState.SKIPPED,
        records=(GovernanceStageRecord(0, "quality", GovernanceOutcome.SKIPPED, "condition"),),
        output_values=(("quality_score", None), ("reviewed", None)),
    )
    path = tmp_path / f"conditional.{storage_format.value}"
    metadata, rows = write_governance_file(
        path,
        identity=identity,
        rows=(active, skipped),
        storage_format=storage_format,
        schema_descriptor=descriptor,
    )
    assert metadata.counts == GovernanceCounts(1, 0, 0, 1)
    assert metadata.counts.total == 2
    assert metadata.to_dict()["schema_version"] == "3"
    assert read_governance_file(path, storage_format=storage_format) == (metadata, rows)
    incompatible = metadata.to_dict()
    incompatible["schema_version"] = "2"
    with pytest.raises(GovernanceSchemaError, match="schema version"):
        GovernanceFileMetadata.from_dict(incompatible)
    with pytest.raises(GovernanceSchemaError, match="skip records"):
        replace(skipped, records=active.records)
    assert GovernanceCounts.from_dict({"active": 2, "filtered": 0, "failed": 0}).skipped == 0


def test_native_chunks_preserve_dictionary_fallback_bytes(tmp_path: Path) -> None:
    from dataclasses import replace

    import pyarrow as pa

    from recipe.govern.governance.schema import (
        _write_parquet_batches,
        governance_arrow_schema,
    )

    manifest, refs = _manifest_and_refs(tmp_path, count=1)
    descriptor = _descriptor()
    identity = _identity(manifest, "chunk-dictionaries", descriptor)
    original = _row(identity, descriptor, refs[0], state=GovernanceEpisodeState.ACTIVE)
    records = []
    for index in range(20_000):
        source = SourceRef(
            "lerobot_v21",
            manifest.dataset_uri,
            str(index),
            index,
            data_path=f"data/{index:08d}-{'long-path-' * 10}.parquet",
        )
        ref = EpisodeRef.from_source(source)
        records.append(
            replace(
                original,
                source_ref=source,
                episode_uid=ref.episode_uid,
                task_names=(f"{index:08d}-{'long-description-' * 10}",),
            ).to_file_dict()
        )
    metadata = GovernanceFileMetadata(
        identity,
        GovernanceFormat.PARQUET,
        len(records),
        GovernanceCounts(len(records), 0, 0),
        descriptor,
    )
    schema = governance_arrow_schema(descriptor)
    single = tmp_path / "single.parquet"
    chunked = tmp_path / "chunked.parquet"
    _write_parquet_batches(single, metadata, (pa.Table.from_pylist(records, schema=schema),))
    _write_parquet_batches(
        chunked,
        metadata,
        (
            pa.Table.from_pylist(records[offset : offset + 1024], schema=schema)
            for offset in range(0, len(records), 1024)
        ),
    )
    assert chunked.read_bytes() == single.read_bytes()


def test_frozen_schema_digest_is_not_recomputed_for_every_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import recipe.govern.governance.descriptor as descriptor_module

    original = descriptor_module.canonical_digest
    calls = 0

    def observed(value: object) -> str:
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(descriptor_module, "canonical_digest", observed)
    descriptor = _descriptor()
    initial_calls = calls

    for _ in range(100):
        assert descriptor.to_dict()["digest"] == descriptor.digest

    assert calls == initial_calls


@pytest.mark.parametrize("storage_format", list(GovernanceFormat))
def test_governance_file_round_trip_is_deterministic(
    tmp_path: Path, storage_format: GovernanceFormat
) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, count=2)
    descriptor = _descriptor()
    identity = _identity(manifest, "run-1", descriptor)
    rows = (
        _row(identity, descriptor, refs[1], state=GovernanceEpisodeState.FILTERED),
        _row(identity, descriptor, refs[0], state=GovernanceEpisodeState.ACTIVE),
    )
    first = tmp_path / f"first.{storage_format.value}"
    second = tmp_path / f"second.{storage_format.value}"

    first_meta, first_rows = write_governance_file(
        first,
        identity=identity,
        rows=rows,
        storage_format=storage_format,
        schema_descriptor=descriptor,
    )
    second_meta, _ = write_governance_file(
        second,
        identity=identity,
        rows=reversed(rows),
        storage_format=storage_format,
        schema_descriptor=descriptor,
    )
    observed_meta, observed_rows = read_governance_file(first, storage_format=storage_format)

    assert first.read_bytes() == second.read_bytes()
    assert first_meta == second_meta == observed_meta
    assert first_rows == observed_rows
    assert first_meta.counts.to_dict() == {"active": 1, "failed": 0, "filtered": 1}
    assert first_meta.row_count == 2
    streamed = tmp_path / f"streamed.{storage_format.value}"
    assert write_canonical_governance_file(
        streamed, metadata=first_meta, rows=first_rows
    ) == compute_file_identity(streamed)
    assert streamed.read_bytes() == first.read_bytes()
    old_metadata = first_meta.to_dict()
    old_metadata["schema_version"] = "1"
    with pytest.raises(GovernanceSchemaError, match="unsupported"):
        GovernanceFileMetadata.from_dict(old_metadata)
    if storage_format is GovernanceFormat.PARQUET:
        schema = pytest.importorskip("pyarrow.parquet").ParquetFile(first).schema_arrow
        assert "quality_score" in schema.names
        assert "reviewed" in schema.names
        assert "scores" not in schema.names
        assert "tags" not in schema.names


def test_parquet_small_batches_validate_and_read_the_same_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import recipe.govern.governance.schema as schema_module

    manifest, refs = _manifest_and_refs(tmp_path, count=5)
    descriptor = _descriptor()
    identity = _identity(manifest, "run-batches", descriptor)
    path = tmp_path / "rows.parquet"
    expected_metadata, expected_rows = write_governance_file(
        path,
        identity=identity,
        rows=(_row(identity, descriptor, ref, state=GovernanceEpisodeState.ACTIVE) for ref in refs),
        storage_format=GovernanceFormat.PARQUET,
        schema_descriptor=descriptor,
    )
    arrow, parquet = schema_module._load_pyarrow()
    opened = []
    batch_lengths = []

    class ObservedFile:
        def __init__(self, source: Path) -> None:
            self.file = parquet.ParquetFile(source)
            opened.append(self)

        @property
        def schema_arrow(self):
            return self.file.schema_arrow

        def iter_batches(self, *, batch_size: int):
            assert batch_size == 2
            for batch in self.file.iter_batches(batch_size=batch_size):
                batch_lengths.append(batch.num_rows)
                yield batch

    monkeypatch.setattr(
        schema_module,
        "_load_pyarrow",
        lambda: (arrow, SimpleNamespace(ParquetFile=ObservedFile)),
    )
    metadata, rows = schema_module._stream_parquet(path, row_batch_size=2)
    assert metadata == expected_metadata
    assert tuple(rows) == expected_rows
    assert len(opened) == 1
    assert batch_lengths == [2, 2, 1]


def test_governance_row_legacy_positional_constructor_round_trips(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, count=1)
    descriptor = _descriptor()
    identity = _identity(manifest, "run-legacy", descriptor)
    lineage = GovernanceLineage("parent-episode")
    row = GovernanceRow(
        identity,
        refs[0].episode_uid,
        refs[0].source_ref,
        GovernanceEpisodeState.ACTIVE,
        descriptor,
        refs[0].frame_count,
        ("task",),
        (("quality_score", 0.5), ("reviewed", True)),
        (GovernanceStageRecord(0, "quality", GovernanceOutcome.PASSED),),
        (),
        None,
        lineage,
    )

    restored = GovernanceRow.from_dict(row.to_dict())

    assert row.error is None
    assert row.lineage == lineage
    assert row.derived_artifacts == ()
    assert restored == row


def test_catalog_visibility_has_an_independent_digest() -> None:
    descriptor = _descriptor()
    hidden = CatalogQueryProfile(descriptor)
    visible = CatalogQueryProfile(descriptor, visible_outputs=("quality_score",))

    assert hidden.governance_schema.digest == visible.governance_schema.digest
    assert hidden.digest != visible.digest


def test_coverage_and_state_invariants(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, count=1)
    descriptor = _descriptor()
    identity = _identity(manifest, "run", descriptor)
    row = _row(identity, descriptor, refs[0], state=GovernanceEpisodeState.ACTIVE)
    assert validate_governance_coverage(
        (row,), manifest=manifest, expected_episode_refs=refs, identity=identity
    ) == (row,)
    with pytest.raises(GovernanceSchemaError, match="failed rows require"):
        GovernanceRow.create(
            identity,
            episode_uid=refs[0].episode_uid,
            source_ref=refs[0].source_ref,
            episode_state=GovernanceEpisodeState.FAILED,
            schema_descriptor=descriptor,
            output_values={"quality_score": None, "reviewed": None},
        )


def test_governance_models_reject_invalid_runtime_types(tmp_path: Path) -> None:
    manifest, refs = _manifest_and_refs(tmp_path, count=1)
    descriptor = _descriptor()
    identity = _identity(manifest, "run", descriptor)

    with pytest.raises(GovernanceSchemaError, match="episode_state"):
        GovernanceRow.create(
            identity,
            episode_uid=refs[0].episode_uid,
            source_ref=refs[0].source_ref,
            episode_state="active",  # type: ignore[arg-type]
            schema_descriptor=descriptor,
            output_values={"quality_score": 0.5, "reviewed": True},
        )

    with pytest.raises(GovernanceSchemaError, match="row_count"):
        GovernanceFileMetadata(
            identity=identity,
            storage_format=GovernanceFormat.PARQUET,
            row_count=True,
            counts=GovernanceCounts(active=1, filtered=0, failed=0),
            schema_descriptor=descriptor,
        )

    with pytest.raises(GovernanceSchemaError, match="counts"):
        GovernanceFileMetadata(
            identity=identity,
            storage_format=GovernanceFormat.PARQUET,
            row_count=0,
            counts={"active": 0, "filtered": 0, "failed": 0},  # type: ignore[arg-type]
            schema_descriptor=descriptor,
        )


def _descriptor() -> GovernanceSchemaDescriptor:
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
                0,
                "quality",
                GovernanceOutputSource.TAG,
                "reviewed",
                "reviewed",
                GovernanceOutputType.BOOL,
            ),
        )
    )


def _manifest_and_refs(
    tmp_path: Path, *, count: int
) -> tuple[DatasetManifest, tuple[EpisodeRef, ...]]:
    root = (tmp_path / "dataset").resolve()
    root.mkdir(exist_ok=True)
    manifest = DatasetManifest(
        "lerobot_v21",
        root.as_uri(),
        (root / "meta/episodes.jsonl").as_uri(),
        expected_episode_count=count,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", root.as_uri(), str(i), i))
        for i in range(count)
    )
    return manifest, refs


def _identity(
    manifest: DatasetManifest,
    run_id: str,
    descriptor: GovernanceSchemaDescriptor,
) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        run_id,
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
        descriptor.digest,
    )


def _row(
    identity: GovernanceFileIdentity,
    descriptor: GovernanceSchemaDescriptor,
    ref: EpisodeRef,
    *,
    state: GovernanceEpisodeState,
) -> GovernanceRow:
    outcome = (
        GovernanceOutcome.FILTERED
        if state is GovernanceEpisodeState.FILTERED
        else GovernanceOutcome.PASSED
    )
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=state,
        schema_descriptor=descriptor,
        output_values={"quality_score": 0.5, "reviewed": state is GovernanceEpisodeState.ACTIVE},
        records=(GovernanceStageRecord(0, "quality", outcome),),
    )
