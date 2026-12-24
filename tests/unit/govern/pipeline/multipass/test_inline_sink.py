from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from recipe.common.core import DataInvariantError, DatasetManifest, Episode, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask, EpisodeTask
from recipe.govern.pipeline.multipass import (
    InlineEvidenceProjection,
    InlineEvidenceProvider,
    InlineEvidenceRecord,
    InlineEvidenceSink,
    InlineEvidenceStore,
    ProviderCommitError,
    reconcile_inline_evidence_coverage,
    select_inline_evidence_attempts,
)


def _manifest(*, dataset_uri: str = "file:///dataset", count: int = 2) -> DatasetManifest:
    return DatasetManifest(
        format_name="demo",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=count,
    )


def _episode(
    source_order: int,
    *,
    dataset_uri: str = "file:///dataset",
    metadata: dict[str, object] | None = None,
) -> Episode:
    source = SourceRef(
        format_name="demo",
        dataset_uri=dataset_uri,
        episode_key=str(source_order),
        source_order=source_order,
    )
    return Episode(
        ref=EpisodeRef.from_source(source),
        metadata=metadata
        or {"quality_score": source_order / 10, "details": {"rank": source_order}},
    )


class _FrozenPlan:
    def __init__(self, manifest: DatasetManifest, episodes: tuple[Episode, ...]) -> None:
        self._manifests = (manifest,)
        ref_task = EpisodeTask.from_episodes(episodes)
        self.source_identity = None
        self._tasks = (EpisodeRefTask.from_refs(episode.ref for episode in ref_task.episodes),)

    @property
    def manifests(self) -> tuple[DatasetManifest, ...]:
        return self._manifests

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
        assert manifest == self._manifests[0]
        yield from self._tasks


def test_projection_maps_exact_metadata_keys_and_detaches_nested_values() -> None:
    nested = {"rank": 1}
    episode = _episode(0, metadata={"score": 0.5, "details": nested})
    projection = InlineEvidenceProjection(fields={"quality": "score", "context": "details"})

    record = projection.project(episode, dataset_id="dataset-1")
    nested["rank"] = 9

    assert record.dataset_id == "dataset-1"
    assert record.source_order == 0
    assert record.episode_uid == episode.episode_uid
    assert record.evidence == {"context": {"rank": 1}, "quality": 0.5}


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({}, "missing Episode.metadata keys"),
        ({"score": float("nan")}, "non-finite JSON value"),
        ({"score": object()}, "non-finite JSON value"),
    ],
)
def test_projection_rejects_missing_or_non_json_metadata(
    metadata: dict[str, object], message: str
) -> None:
    episode = _episode(0, metadata=metadata)

    with pytest.raises(DataInvariantError, match=message) as captured:
        InlineEvidenceProjection(fields={"quality": "score"}).project(
            episode, dataset_id="dataset-1"
        )

    assert episode.episode_uid in str(captured.value)


def test_sink_stages_ordered_attempt_and_commit_reconciles_frozen_plan(tmp_path: Path) -> None:
    manifest = _manifest()
    episodes = (_episode(0), _episode(1))
    task = EpisodeTask.from_episodes(episodes)
    store = InlineEvidenceStore(tmp_path / "provider")
    sink = InlineEvidenceSink(
        store=store,
        run_id="run-1",
        segment="pass1",
        projection=InlineEvidenceProjection(fields={"score": "quality_score"}),
        dataset_manifests=(manifest,),
    )

    attempt = sink.process(task)
    committed = store.commit(
        run_id="run-1",
        segment="pass1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        payload_schema_name=sink.projection.payload_schema_name,
        payload_schema_version=sink.projection.payload_schema_version,
        attempts=(attempt,),
        frozen_plan=_FrozenPlan(manifest, episodes),
    )

    assert attempt.logical_shard_id.startswith("dataset-00000000-00000000000000000000-")
    assert committed.coverage.is_complete is True
    assert committed.coverage.expected_episode_count == 2
    assert tuple(InlineEvidenceProvider(store).iter_evidence(committed.shards[0])) == (
        sink.projection.project(episodes[0], dataset_id=manifest.dataset_id),
        sink.projection.project(episodes[1], dataset_id=manifest.dataset_id),
    )


def test_sink_retry_attempts_keep_logical_identity_and_stable_payload(tmp_path: Path) -> None:
    manifest = _manifest()
    episodes = (_episode(0), _episode(1))
    task = EpisodeTask.from_episodes(episodes)
    store = InlineEvidenceStore(tmp_path / "provider")
    sink = InlineEvidenceSink(
        store=store,
        run_id="run-1",
        segment="pass1",
        projection=InlineEvidenceProjection(fields={"score": "quality_score"}),
        dataset_manifests=(manifest,),
    )

    first = sink.process(task)
    second = sink.process(task)
    committed = store.commit(
        run_id="run-1",
        segment="pass1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        payload_schema_name=sink.projection.payload_schema_name,
        payload_schema_version=sink.projection.payload_schema_version,
        attempts=(second, first),
        frozen_plan=_FrozenPlan(manifest, episodes),
    )

    assert first.attempt_id != second.attempt_id
    assert first.logical_shard_id == second.logical_shard_id
    assert first.shard.artifact.sha256 == second.shard.artifact.sha256
    assert committed.shards[0].artifact.producer is not None
    assert committed.shards[0].artifact.producer.attempt_id == min(
        first.attempt_id, second.attempt_id
    )


def test_sink_rejects_dataset_outside_catalog_and_non_ascending_task(tmp_path: Path) -> None:
    manifest = _manifest()
    store = InlineEvidenceStore(tmp_path / "provider")
    sink = InlineEvidenceSink(
        store=store,
        run_id="run-1",
        segment="pass1",
        projection=InlineEvidenceProjection(fields={"score": "quality_score"}),
        dataset_manifests=(manifest,),
    )

    with pytest.raises(DataInvariantError, match="outside the frozen catalog"):
        sink.process(EpisodeTask.from_episodes((_episode(0, dataset_uri="file:///other"),)))

    reversed_task = EpisodeTask.from_episodes((_episode(1), _episode(0)))
    with pytest.raises(DataInvariantError, match="strictly ascending"):
        sink.process(reversed_task)
    assert not (store.root / "attempts").exists()


def test_commit_diagnostic_contains_streaming_coverage_samples(tmp_path: Path) -> None:
    manifest = _manifest(count=3)
    frozen = (_episode(0), _episode(1), _episode(2))
    produced = (_episode(0), _episode(2), _episode(3))
    store = InlineEvidenceStore(tmp_path / "provider")
    sink = InlineEvidenceSink(
        store=store,
        run_id="run-1",
        segment="pass1",
        projection=InlineEvidenceProjection(fields={"score": "quality_score"}),
        dataset_manifests=(manifest,),
    )
    attempt = sink.process(EpisodeTask.from_episodes(produced))

    with pytest.raises(ProviderCommitError) as captured:
        store.commit(
            run_id="run-1",
            segment="pass1",
            source_fingerprint="source-fingerprint",
            dataset_catalog_digest="catalog-digest",
            episode_index_manifest_digest="index-digest",
            payload_schema_name=sink.projection.payload_schema_name,
            payload_schema_version=sink.projection.payload_schema_version,
            attempts=(attempt,),
            frozen_plan=_FrozenPlan(manifest, frozen),
        )

    import json

    diagnostic = json.loads(Path(captured.value.diagnostic_path).read_text())
    report = diagnostic["issues"]["coverage"]
    assert report["coverage"] == {
        "covered_episode_count": 2,
        "duplicate_record_count": 0,
        "expected_episode_count": 3,
        "invalid_record_count": 0,
        "missing_episode_count": 1,
        "unknown_record_count": 1,
    }
    assert report["observed_record_count"] == 3
    assert report["samples"]["missing"][0]["source_order"] == 1
    assert report["samples"]["unknown"][0]["source_order"] == 3


def test_coverage_reconciliation_distinguishes_duplicate_unknown_and_invalid_uid(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    frozen = (_episode(0), _episode(1))
    store = InlineEvidenceStore(tmp_path / "provider")
    rows = (
        InlineEvidenceRecord(
            dataset_id=manifest.dataset_id,
            source_order=0,
            episode_uid=frozen[0].episode_uid,
            evidence={"score": 0.1},
        ),
        InlineEvidenceRecord(
            dataset_id=manifest.dataset_id,
            source_order=0,
            episode_uid=frozen[0].episode_uid,
            evidence={"score": 0.1},
        ),
        InlineEvidenceRecord(
            dataset_id=manifest.dataset_id,
            source_order=1,
            episode_uid="invalid-uid",
            evidence={"score": 0.2},
        ),
        InlineEvidenceRecord(
            dataset_id=manifest.dataset_id,
            source_order=9,
            episode_uid="unknown-uid",
            evidence={"score": 0.9},
        ),
    )
    attempts = tuple(
        store.stage_attempt(
            run_id="run-1",
            segment="pass1",
            logical_shard_id=f"dataset-00000000-{index:020d}-part-{index}",
            attempt_id="attempt-a",
            records=(row,),
        )
        for index, row in enumerate(rows)
    )
    selected, conflicts = select_inline_evidence_attempts(
        attempts,
        run_id="run-1",
        segment="pass1",
    )

    report = reconcile_inline_evidence_coverage(
        selected,
        frozen_plan=_FrozenPlan(manifest, frozen),
    )

    assert conflicts == []
    assert report.coverage.to_dict() == {
        "covered_episode_count": 1,
        "duplicate_record_count": 1,
        "expected_episode_count": 2,
        "invalid_record_count": 1,
        "missing_episode_count": 1,
        "unknown_record_count": 1,
    }
    assert report.observed_record_count == 4
    assert set(report.samples) == {"duplicate", "invalid", "missing", "unknown"}


def test_state_sink_returns_transport_without_writing_worker_visible_paths(tmp_path: Path) -> None:
    from recipe.govern.pipeline.multipass.episode_state import capture_episode_baseline
    from recipe.govern.pipeline.multipass.task_state import Pass1TaskPayload

    episode = _episode(0, metadata={"quality_score": 0.7})
    episode.metadata["_multipass_baseline"] = capture_episode_baseline(episode)
    episode.metadata["business"] = {"new": True}
    episode.record_passed("first_stage")
    root = tmp_path / "driver-only"
    sink = InlineEvidenceSink(
        store=InlineEvidenceStore(root),
        run_id="run",
        segment="pass1",
        projection=InlineEvidenceProjection(
            fields={"quality": "quality_score"}, state_metadata_keys=("business",)
        ),
        dataset_manifests=(_manifest(),),
        capture_state=True,
    )
    output = sink.process(EpisodeTask.from_episodes((episode,)))
    assert isinstance(output, Pass1TaskPayload)
    assert output.states[0]["metadata_patch"]["set"] == {"business": {"new": True}}
    assert output.records[0].evidence == {"quality": 0.7}
    assert not root.exists()


def test_state_metadata_declaration_roundtrip_and_validation() -> None:
    from recipe.common.core.errors import ConfigurationError
    from recipe.govern.spec import _parse_converge_provider

    raw = {
        "type": "inline_evidence",
        "fields": {"score": "score"},
        "state_metadata_keys": ["business", "score"],
    }
    projection = _parse_converge_provider(raw, section="provider")
    assert projection.to_dict() == raw
    with pytest.raises(ConfigurationError, match="state_metadata_keys"):
        _parse_converge_provider({**raw, "state_metadata_keys": "business"}, section="provider")
