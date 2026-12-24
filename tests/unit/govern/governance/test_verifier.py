from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    GovernanceDatasetVerifier,
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFormat,
    GovernancePublisher,
    GovernanceRow,
    GovernanceStageRecord,
    GovernanceVerificationError,
)


@pytest.mark.parametrize(
    ("storage_format", "sharded"),
    [
        (GovernanceFormat.PARQUET, False),
        (GovernanceFormat.JSONL, False),
        (GovernanceFormat.PARQUET, True),
    ],
)
def test_verifier_decodes_each_data_file_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage_format: GovernanceFormat,
    sharded: bool,
) -> None:
    from recipe.govern.governance import schema, verifier

    manifest, ref, stores = _fixture(tmp_path)
    manifest = replace(manifest, expected_episode_count=2)
    refs = (ref, EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, "1", 1)))
    identity = _identity(manifest, "single-scan")
    published = GovernancePublisher(
        stores,
        scratch_root=tmp_path / "scratch",
        single_file_row_limit=1 if sharded else 10,
        part_row_limit=1,
    ).publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, item) for item in refs),
        expected_episode_refs=refs,
        storage_format=storage_format,
    )
    scans: Counter[str] = Counter()
    real_stream = schema.stream_governance_file

    def counted_stream(path, **kwargs):
        scans[Path(path).name] += 1
        return real_stream(path, **kwargs)

    monkeypatch.setattr(schema, "stream_governance_file", counted_stream)
    monkeypatch.setattr(verifier, "stream_governance_file", counted_stream)
    observed = GovernanceDatasetVerifier(stores, scratch_root=tmp_path / "verify").verify(
        manifest=manifest,
        expected_episode_refs=refs,
        run_id=identity.run_id,
        storage_format=storage_format,
    )
    assert observed.metadata == published.file.metadata
    assert len(scans) == (2 if sharded else 1)
    assert set(scans.values()) == {1}


@pytest.mark.parametrize("storage_format", [GovernanceFormat.PARQUET, GovernanceFormat.JSONL])
@pytest.mark.parametrize("corruption", ["missing", "duplicate", "reversed", "state_counts"])
def test_single_scan_verifier_preserves_row_integrity_checks(
    tmp_path: Path,
    storage_format: GovernanceFormat,
    corruption: str,
) -> None:
    from recipe.govern.governance.errors import GovernanceCoverageError, GovernanceSchemaError

    manifest, ref, stores = _fixture(tmp_path)
    manifest = replace(manifest, expected_episode_count=2)
    refs = (ref, EpisodeRef.from_source(SourceRef("lerobot_v21", manifest.dataset_uri, "1", 1)))
    identity = _identity(manifest, "corrupt-rows")
    GovernancePublisher(stores, scratch_root=tmp_path / "scratch").publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, item) for item in refs),
        expected_episode_refs=refs,
        storage_format=storage_format,
    )
    path = Path(manifest.dataset_uri.removeprefix("file://")) / (
        f"meta/roboflywheel/governance/{identity.run_id}.{storage_format.value}"
    )
    indexes = {"missing": [0], "duplicate": [0, 0], "reversed": [1, 0], "state_counts": [0, 1]}
    if storage_format is GovernanceFormat.PARQUET:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(path).take(pa.array(indexes[corruption]))
        if corruption == "state_counts":
            metadata = dict(table.schema.metadata or {})
            value = json.loads(metadata[b"roboflywheel.governance.meta"])
            value["counts"] = {"active": 1, "filtered": 1, "failed": 0}
            metadata[b"roboflywheel.governance.meta"] = json.dumps(value).encode()
            table = table.replace_schema_metadata(metadata)
        pq.write_table(table, path)
    else:
        lines = path.read_text().splitlines()
        if corruption == "state_counts":
            value = json.loads(lines[0])
            value["counts"] = {"active": 1, "filtered": 1, "failed": 0}
            lines[0] = json.dumps(value)
        path.write_text(
            "\n".join([lines[0], *(lines[index + 1] for index in indexes[corruption])]) + "\n"
        )
    with pytest.raises((GovernanceCoverageError, GovernanceSchemaError)):
        GovernanceDatasetVerifier(stores, scratch_root=tmp_path / "verify").verify(
            manifest=manifest,
            expected_episode_refs=refs,
            run_id=identity.run_id,
            storage_format=storage_format,
        )


def test_verifier_reads_only_explicit_run_and_format(tmp_path: Path) -> None:
    manifest, ref, stores = _fixture(tmp_path)
    identity = _identity(manifest, "run-json")
    GovernancePublisher(stores, scratch_root=tmp_path / "scratch").publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
        storage_format=GovernanceFormat.JSONL,
    )
    verified = GovernanceDatasetVerifier(stores, scratch_root=tmp_path / "verify").verify(
        manifest=manifest,
        expected_episode_refs=(ref,),
        run_id="run-json",
        storage_format=GovernanceFormat.JSONL,
    )
    assert verified.run_id == "run-json"
    assert verified.storage_format is GovernanceFormat.JSONL
    assert verified.counts.active == 1
    with pytest.raises(GovernanceVerificationError, match="does not exist"):
        GovernanceDatasetVerifier(stores, scratch_root=tmp_path / "verify").verify(
            manifest=manifest,
            expected_episode_refs=(ref,),
            run_id="missing",
        )


def test_verifier_rejects_dual_format_residue(tmp_path: Path) -> None:
    manifest, ref, stores = _fixture(tmp_path)
    identity = _identity(manifest, "run-dual")
    publisher = GovernancePublisher(stores, scratch_root=tmp_path / "scratch")
    publisher.publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref),),
        expected_episode_refs=(ref,),
    )
    alternate = (
        Path(manifest.dataset_uri.removeprefix("file://"))
        / "meta/roboflywheel/governance/run-dual.jsonl"
    )
    alternate.write_text("residue", encoding="utf-8")
    with pytest.raises(GovernanceVerificationError, match="both Governance formats"):
        GovernanceDatasetVerifier(stores, scratch_root=tmp_path / "verify").verify(
            manifest=manifest,
            expected_episode_refs=(ref,),
            run_id="run-dual",
        )


def _fixture(tmp_path: Path) -> tuple[DatasetManifest, EpisodeRef, StoreSet]:
    root = tmp_path.resolve()
    dataset = root / "dataset"
    dataset.mkdir()
    uri = dataset.as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(SourceRef("lerobot_v21", uri, "0", 0))
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    return manifest, ref, stores


def _identity(manifest: DatasetManifest, run_id: str) -> GovernanceFileIdentity:
    return GovernanceFileIdentity(
        run_id,
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
    )


def _row(identity: GovernanceFileIdentity, ref: EpisodeRef) -> GovernanceRow:
    return GovernanceRow.create(
        identity,
        episode_uid=ref.episode_uid,
        source_ref=ref.source_ref,
        episode_state=GovernanceEpisodeState.ACTIVE,
        records=(GovernanceStageRecord(0, "tag", GovernanceOutcome.PASSED),),
    )


def test_verifier_aggregates_shards_and_rejects_tampered_part(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "sharded-dataset"
    dataset.mkdir()
    uri = dataset.as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=5,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", uri, str(index), index))
        for index in range(5)
    )
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    identity = _identity(manifest, "run-sharded")
    published = GovernancePublisher(
        stores,
        scratch_root=root / "scratch",
        single_file_row_limit=2,
        part_row_limit=2,
    ).publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref) for ref in reversed(refs)),
        expected_episode_refs=refs,
    )

    verified = GovernanceDatasetVerifier(stores, scratch_root=root / "verify").verify(
        manifest=manifest,
        expected_episode_refs=refs,
        run_id=identity.run_id,
    )

    assert published.file.output_form == "sharded"
    assert published.file.part_count == 3
    assert verified.episode_count == 5
    assert verified.row_count == 5
    assert verified.counts.active == 5
    assert verified.metadata == published.file.metadata
    assert [ref.identity for ref in verified.part_artifact_refs] == [
        ref.identity for ref in published.file.part_artifact_refs
    ]

    first_part = dataset / "meta/roboflywheel/governance/run-sharded/part-00000.parquet"
    first_part.write_bytes(first_part.read_bytes() + b"tampered")

    with pytest.raises(GovernanceVerificationError, match="physical identity mismatch"):
        GovernanceDatasetVerifier(stores, scratch_root=root / "verify").verify(
            manifest=manifest,
            expected_episode_refs=refs,
            run_id=identity.run_id,
        )


def test_verifier_wraps_missing_shard_part_as_verification_error(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "missing-part-dataset"
    dataset.mkdir()
    uri = dataset.as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=3,
    )
    refs = tuple(
        EpisodeRef.from_source(SourceRef("lerobot_v21", uri, str(index), index))
        for index in range(3)
    )
    stores = StoreSet({"root": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    identity = _identity(manifest, "run-missing-part")
    GovernancePublisher(
        stores,
        scratch_root=root / "scratch",
        single_file_row_limit=1,
        part_row_limit=1,
    ).publish(
        manifest=manifest,
        identity=identity,
        rows=(_row(identity, ref) for ref in refs),
        expected_episode_refs=refs,
    )
    missing = dataset / "meta/roboflywheel/governance/run-missing-part/part-00001.parquet"
    missing.unlink()

    with pytest.raises(GovernanceVerificationError, match="referenced by the run does not exist"):
        GovernanceDatasetVerifier(stores, scratch_root=root / "verify").verify(
            manifest=manifest,
            expected_episode_refs=refs,
            run_id=identity.run_id,
        )
