from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core import DataInvariantError
from recipe.govern.pipeline.multipass import (
    InlineEvidenceAttempt,
    InlineEvidenceProvider,
    InlineEvidenceRecord,
    InlineEvidenceStore,
    ProviderCommitError,
    ProviderCoverage,
    ProviderManifest,
    select_inline_evidence_attempts,
    validate_provider_identity,
)


def _records(*, changed: bool = False) -> tuple[InlineEvidenceRecord, ...]:
    return (
        InlineEvidenceRecord(
            dataset_id="dataset-1",
            source_order=0,
            episode_uid="episode-0",
            evidence={"score": 0.5 if changed else 0.1},
        ),
        InlineEvidenceRecord(
            dataset_id="dataset-1",
            source_order=1,
            episode_uid="episode-1",
            evidence={"score": 0.9},
        ),
    )


def _commit(
    store: InlineEvidenceStore,
    attempts: tuple[InlineEvidenceAttempt, ...],
) -> ProviderManifest:
    return store.commit(
        run_id="run-1",
        segment="pass1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        payload_schema_name="quality-score",
        payload_schema_version="1",
        coverage=ProviderCoverage(
            expected_episode_count=2,
            covered_episode_count=2,
            missing_episode_count=0,
        ),
        attempts=attempts,
    )


def test_inline_provider_attempt_commit_and_stream_round_trip(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    attempt = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-00000000",
        attempt_id="attempt-1",
        records=_records(),
    )

    manifest = _commit(store, (attempt,))
    provider = InlineEvidenceProvider(store)

    assert store.is_committed is True
    assert provider.manifest == manifest
    assert tuple(provider.iter_evidence(manifest.shards[0])) == _records()
    assert (
        validate_provider_identity(
            provider,
            source_fingerprint="source-fingerprint",
            dataset_catalog_digest="catalog-digest",
            episode_index_manifest_digest="index-digest",
        )
        == manifest
    )
    assert (store.root / "completion.json").is_file()


def test_inline_provider_attempt_replay_is_idempotent_but_same_attempt_conflict_fails(
    tmp_path: Path,
) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    first = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-1",
        records=_records(),
    )
    repeated = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-1",
        records=iter(_records()),
    )

    assert repeated == first
    with pytest.raises(DataInvariantError, match="different content"):
        store.stage_attempt(
            run_id="run-1",
            segment="pass1",
            logical_shard_id="part-0",
            attempt_id="attempt-1",
            records=_records(changed=True),
        )


def test_inline_attempt_identity_errors_report_both_sides(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    attempt = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-1",
        records=_records(),
    )

    with pytest.raises(ValueError, match="shard descriptor") as shard_error:
        replace(attempt, logical_shard_id="part-other")
    shard_message = str(shard_error.value)
    assert "attempt_logical_shard_id='part-other'" in shard_message
    assert "shard_logical_shard_id='part-0'" in shard_message

    changed_run = replace(attempt, run_id="run-2")
    with pytest.raises(DataInvariantError, match="run/segment mismatch") as run_error:
        select_inline_evidence_attempts(
            (changed_run,),
            run_id="run-1",
            segment="pass1",
        )
    run_message = str(run_error.value)
    assert "attempt_run_id='run-2', requested_run_id='run-1'" in run_message
    assert "attempt_segment='pass1', requested_segment='pass1'" in run_message
    assert "Recovery:" in run_message


def test_commit_rejects_attempt_from_a_different_provider_store(tmp_path: Path) -> None:
    target = InlineEvidenceStore(tmp_path / "target")
    external = InlineEvidenceStore(tmp_path / "external")
    attempt = external.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-a",
        records=_records(),
    )

    with pytest.raises(DataInvariantError, match="canonical store path"):
        _commit(target, (attempt,))

    assert target.is_committed is False
    assert not (target.root / "manifest.json").exists()


def test_commit_accepts_identical_retry_attempts_and_selects_stably(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    later = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-b",
        records=_records(),
    )
    earlier = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-a",
        records=_records(),
    )

    manifest = _commit(store, (later, earlier))

    assert manifest.shards[0].artifact.producer is not None
    assert manifest.shards[0].artifact.producer.attempt_id == "attempt-a"


def test_commit_rejects_conflicting_attempts_and_writes_diagnostic(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    first = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-a",
        records=_records(),
    )
    changed = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-b",
        records=_records(changed=True),
    )

    with pytest.raises(ProviderCommitError) as captured:
        _commit(store, (first, changed))

    assert store.is_committed is False
    diagnostic = json.loads(Path(captured.value.diagnostic_path).read_text())
    conflicts = diagnostic["issues"]["conflicting_logical_shards"]
    assert conflicts["count"] == 1
    assert conflicts["samples"][0]["logical_shard_id"] == "part-0"


def test_commit_rejects_incomplete_coverage_without_publishing_completion(
    tmp_path: Path,
) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    attempt = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-a",
        records=_records()[:1],
    )

    with pytest.raises(ProviderCommitError, match="provider commit failed"):
        store.commit(
            run_id="run-1",
            segment="pass1",
            source_fingerprint="source-fingerprint",
            dataset_catalog_digest="catalog-digest",
            episode_index_manifest_digest="index-digest",
            payload_schema_name="quality-score",
            payload_schema_version="1",
            coverage=ProviderCoverage(
                expected_episode_count=2,
                covered_episode_count=1,
                missing_episode_count=1,
            ),
            attempts=(attempt,),
        )

    assert store.is_committed is False
    assert not (store.root / "manifest.json").exists()


def test_commit_recovers_manifest_written_before_completion(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    attempt = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-a",
        records=_records(),
    )
    manifest = _commit(store, (attempt,))
    (store.root / "completion.json").unlink()

    recovered = _commit(store, (attempt,))

    assert recovered == manifest
    assert store.load_manifest() == manifest


def test_inline_provider_detects_tampered_shard(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    attempt = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-0",
        attempt_id="attempt-a",
        records=_records(),
    )
    manifest = _commit(store, (attempt,))
    path = Path(manifest.shards[0].artifact.location.uri.removeprefix("file://"))
    path.write_bytes(path.read_bytes().replace(b"0.1", b"0.2"))

    with pytest.raises(DataInvariantError, match="digest mismatch"):
        tuple(InlineEvidenceProvider(store).iter_evidence(manifest.shards[0]))


def test_inline_records_require_strict_order_and_finite_json(tmp_path: Path) -> None:
    store = InlineEvidenceStore(tmp_path / "provider")
    with pytest.raises(DataInvariantError, match="strictly ordered"):
        store.stage_attempt(
            run_id="run-1",
            segment="pass1",
            logical_shard_id="part-0",
            attempt_id="attempt-a",
            records=tuple(reversed(_records())),
        )
    with pytest.raises(ValueError, match="finite JSON"):
        replace(_records()[0], evidence={"score": float("nan")})
