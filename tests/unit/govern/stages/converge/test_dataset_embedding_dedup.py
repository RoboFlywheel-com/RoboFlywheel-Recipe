from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.govern.governance.schema import GovernanceEpisodeState
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    DecisionOutcome,
    DecisionRecord,
    InlineEvidenceProvider,
    InlineEvidenceRecord,
    InlineEvidenceStore,
    ProviderCoverage,
)
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeExecutionContext,
    ConvergePublicationContext,
)
from recipe.govern.spec import PipelineOutputs
from recipe.govern.stages.converge.dataset_embedding_dedup import (
    CandidateBatch,
    CandidateScope,
    DatasetEmbeddingDedup,
    DedupProjection,
    OpenSearchDedupBackend,
    VectorCandidate,
    VectorReference,
    _DedupReadWorker,
    _EpisodeQuery,
)


def _reference(
    index: int, *, view: str = "main", dataset: str = "file:///source"
) -> VectorReference:
    return VectorReference(
        f"{dataset}-{view}-{index}",
        f"{dataset}/{view}/{index}.mp4",
        "algorithm",
        dataset,
        index,
        view,
    )


class MemoryBackend:
    def __init__(self, refs, vectors, *, max_candidates=100, incomplete=False):
        self.refs = {ref.vector_id: ref for ref in refs}
        self.vectors = dict(zip((ref.vector_id for ref in refs), vectors, strict=True))
        self.status = {ref.vector_id: (1, None) for ref in refs}
        self.max_candidates = max_candidates
        self.incomplete = incomplete
        self.searches = []
        self.publications = []
        self.write_guard = None

    def bind_write_guard(self, guard):
        self.write_guard = guard

    def configuration(self, parameters):
        return {"backend": "faiss", "algorithm_id": "algorithm"}

    def fetch(self, refs):
        return {
            ref.vector_id: self.vectors[ref.vector_id]
            for ref in refs
            if ref.vector_id in self.vectors
        }

    def resolve_sources(self, sources, algorithm_id):
        selected = set(sources)
        yield from (
            ref
            for ref in self.refs.values()
            if ref.algorithm_id == algorithm_id
            and (ref.video_uri, ref.dataset_path, ref.episode_index) in selected
        )

    def search(self, ref, *, scope: CandidateScope, minimum_similarity, limit):
        return self.search_vector(
            ref,
            self.vectors[ref.vector_id],
            scope=scope,
            minimum_similarity=minimum_similarity,
            limit=limit,
        )

    def search_vector(self, ref, vector, *, scope: CandidateScope, minimum_similarity, limit):
        if ref.vector_id not in self.vectors:
            raise DataInvariantError("Dataset Converge is missing a required vector")
        self.searches.append((ref.vector_id, limit))
        if not scope.same_feature_key:
            assert all(status == (0, None) for status in self.status.values())
        candidates = sorted(
            (
                VectorCandidate(
                    other,
                    math.fsum(
                        a * b
                        for a, b in zip(
                            self.vectors[ref.vector_id], self.vectors[other.vector_id], strict=True
                        )
                    ),
                )
                for other in self.refs.values()
                if other.vector_id != ref.vector_id
                and (
                    scope.scope == "both"
                    or (other.dataset_path == scope.dataset_path) == (scope.scope == "dataset")
                )
                and (not scope.earlier_only or other.episode_index < scope.episode_index)
                and not (
                    other.dataset_path == ref.dataset_path
                    and other.episode_index == ref.episode_index
                )
                and other.feature_key == ref.feature_key
            ),
            key=lambda item: (-item.similarity, item.reference.episode_index),
        )
        hits = candidates[:limit]
        exhausted = not self.incomplete and (
            len(candidates) < limit or bool(hits and hits[-1].similarity < minimum_similarity)
        )
        return CandidateBatch(tuple(hits), exhausted)

    def publish(self, projections):
        for projection in projections:
            if self.write_guard is not None:
                self.write_guard()
            self.status[projection.reference.vector_id] = (
                int(projection.retained),
                projection.representative_episode_index,
            )
            self.publications.append(projection)


def _lost_write_guard():
    raise DataInvariantError("Dataset write claim ownership was lost")


@pytest.mark.parametrize("version", [2, 3])
def test_producer_alias_resolves_namespaced_operator_result(version):
    from types import SimpleNamespace

    producer = SimpleNamespace(name="pipeline.0.video_embedding", vector_configuration=lambda: {})
    operation = DatasetEmbeddingDedup(feature_from="video_embedding", similarity_threshold=0.9)
    operation.bind_pipeline_inputs({"video_embedding": producer})
    reference = VectorReference("vec", "file:///video", "algorithm", "file:///dataset", 0, "main")
    report = {
        "result_schema_version": version,
        "success": True,
        "output_mode": "opensearch",
        "algorithm_id": "algorithm",
        "streams": [
            {
                "success": True,
                "queryable": True,
                "vector_ref": {
                    **reference.to_dict(),
                    "backend": "opensearch",
                },
            }
        ],
    }
    if version == 3:
        del report["streams"][0]["queryable"]
    _, refs = operation._reports(
        {
            "evidence": {
                "operator_results": {
                    "pipeline.0.video_embedding": report,
                }
            }
        }
    )
    assert refs == (reference,)
    validator = operation.pass1_result_validators()["pipeline.0.video_embedding"]
    active = SimpleNamespace(is_active=True, skip_remaining_stage=None)
    validator(active, report)
    report["streams"][0]["success"] = False
    with pytest.raises(DataInvariantError, match="incomplete vector streams"):
        validator(active, report)


def _vector(angle):
    return [math.cos(math.radians(angle)), math.sin(math.radians(angle))]


def _provider(tmp_path, refs_by_index, *, orders=None, terminal=(), backend="faiss"):
    records = []
    for index, refs in enumerate(refs_by_index):
        records.append(
            InlineEvidenceRecord(
                "dataset",
                index if orders is None else orders[index],
                f"episode-{index}",
                {
                    "operator_results": {
                        "video_embedding": {
                            "result_schema_version": 2,
                            "success": True,
                            "output_mode": backend,
                            "algorithm_id": "algorithm",
                            "streams": [
                                {
                                    "success": True,
                                    "queryable": True,
                                    "vector_ref": {
                                        **ref.to_dict(),
                                        "backend": backend,
                                        **({"store_name": "vectors"} if backend == "faiss" else {}),
                                    },
                                }
                                for ref in refs
                            ],
                        }
                    }
                },
            )
        )
    records.sort(key=lambda record: record.source_order)
    records = [
        replace(record, evidence={}) if index in terminal else record
        for index, record in enumerate(records)
    ]
    store = InlineEvidenceStore(tmp_path / "provider")
    attempts = ()
    if records:
        attempts = (
            store.stage_attempt(
                run_id="run",
                segment="pass1",
                logical_shard_id="part-0",
                attempt_id="attempt-0",
                records=records,
            ),
        )
    store.commit(
        run_id="run",
        segment="pass1",
        source_fingerprint="source",
        dataset_catalog_digest="catalog",
        episode_index_manifest_digest="index",
        payload_schema_name="recipe.inline_evidence",
        payload_schema_version="1",
        coverage=ProviderCoverage(len(records), len(records), 0),
        attempts=attempts,
    )
    return InlineEvidenceProvider(store)


def _operation(tmp_path, backend, *, threshold=0.9, top_k=1, max_topk_bytes=None, **parameters):
    operation = DatasetEmbeddingDedup(
        feature_from="video_embedding",
        similarity_threshold=threshold,
        top_k=top_k,
        max_topk_bytes=max_topk_bytes,
        vector_backend_factory=lambda config: backend,
        **parameters,
    )
    manifest = DatasetManifest("lerobot_v2.1", "file:///source", "file:///source/index")
    operation.bind_execution_context(
        ConvergeExecutionContext("run", "cv1", manifest, tmp_path / "scratch")
    )
    operation.bind_dataset_references(tuple(backend.refs.values()))
    return operation


def test_chain_does_not_allow_dropped_candidate_to_filter_later_episode(tmp_path):
    refs = [_reference(index) for index in range(3)]
    backend = MemoryBackend(refs, [_vector(0), _vector(20), _vector(40)])
    provider = _provider(tmp_path, [(ref,) for ref in refs])
    operation = _operation(tmp_path, backend)
    decisions = list(operation.converge(provider))
    assert [record.decision for record in decisions] == [
        DecisionOutcome.KEEP,
        DecisionOutcome.DROP,
        DecisionOutcome.KEEP,
    ]
    assert decisions[1].representative_uid == "episode-0"
    assert decisions[2].representative_uid is None
    diagnostic = json.loads(dict(decisions[2].outputs.attributes)["dedup_result_json"])["dataset"]
    assert diagnostic["matches"][0]["episode_index"] == 1
    assert diagnostic["representative"] is None
    assert any(limit > 1 for _, limit in backend.searches)
    assert all(value == (0, None) for value in backend.status.values())


@pytest.mark.parametrize("count,block_size", [(4, 2), (4, 16), (4, 128), (132, 16), (132, 128)])
def test_immutable_dataset_expands_with_cached_vectors_and_keeps_cross_block_order(
    tmp_path, count, block_size
):
    refs = [_reference(i) for i in range(count)]
    vectors = {ref.vector_id: _vector((0, 20, 40, 30)[i % 4]) for i, ref in enumerate(refs)}
    calls = []
    fetches = []

    class ReadBackend(OpenSearchDedupBackend):
        def __init__(self):
            self.refs = {ref.vector_id: ref for ref in refs}
            super().__init__(
                SimpleNamespace(
                    supports_metadata_updates=False,
                    query_workers=1,
                    query_block_size=block_size,
                    profile=SimpleNamespace(max_candidates=max(16, count)),
                )
            )

        def configuration(self, parameters):
            return {"backend": "opensearch", "algorithm_id": "algorithm"}

        def fetch(self, references):
            for reference in references:
                fetches.append(reference.vector_id)
            return {reference.vector_id: vectors[reference.vector_id] for reference in references}

        def search_vector(self, ref, vector, *, scope, minimum_similarity, limit):
            calls.append((ref.episode_index, scope.earlier_only, limit))
            all_hits = []
            for candidate in refs:
                if (
                    candidate == ref
                    or scope.earlier_only
                    and candidate.episode_index >= ref.episode_index
                ):
                    continue
                score = sum(
                    x * y for x, y in zip(vector, vectors[candidate.vector_id], strict=True)
                )
                all_hits.append(VectorCandidate(candidate, score))
            all_hits.sort(key=lambda hit: -hit.similarity)
            return CandidateBatch(tuple(all_hits[:limit]), len(all_hits) <= limit)

        def publish(self, projections):
            pytest.fail("immutable Dataset must not publish vector status")

    operation = _operation(tmp_path, ReadBackend())
    decisions = list(
        operation.converge(_provider(tmp_path, [(r,) for r in refs], backend="opensearch"))
    )
    assert [record.episode_uid for record in decisions] == [f"episode-{i}" for i in range(count)]
    assert [record.decision for record in decisions] == [
        DecisionOutcome.KEEP,
        DecisionOutcome.DROP,
        DecisionOutcome.KEEP,
        DecisionOutcome.DROP,
    ] + [DecisionOutcome.DROP] * (count - 4)
    assert [d.representative_uid for d in decisions] == [None, "episode-0", None, "episode-2"] + [
        f"episode-{0 if i % 4 < 2 else 2}" for i in range(4, count)
    ]
    assert fetches == [r.vector_id for r in refs]
    assert all(
        limit == min(100, max(16, count)) or limit == max(16, count) for _, _, limit in calls
    )
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])["dataset"]
    assert result["matches"][0]["episode_index"] == (4 if count > 4 else 1)


def test_report_only_keeps_close_episodes_and_records_their_similarity(tmp_path):
    refs = [_reference(index) for index in range(3)]
    backend = MemoryBackend(refs, [_vector(0), _vector(20), _vector(40)], max_candidates=1)
    operation = _operation(tmp_path, backend, threshold=None)
    decisions = list(operation.converge(_provider(tmp_path, [(ref,) for ref in refs])))
    assert all(record.decision is DecisionOutcome.KEEP for record in decisions)
    assert all(record.reason_code == "report_only" for record in decisions)
    for record in decisions:
        diagnostic = json.loads(dict(record.outputs.attributes)["dedup_result_json"])["dataset"]
        assert diagnostic["matches"][0]["similarity"] == pytest.approx(math.cos(math.radians(20)))
        assert diagnostic["representative"] is None
    assert backend.searches == [(ref.vector_id, 1) for ref in refs]


def test_immutable_128_episode_query_block_fits_budget_at_64_workers():
    refs = [
        _reference(
            index,
            dataset="file:///generated/datasets/long_named_dataset_for_budget/fps30",
            view="observation.images.head_left",
        )
        for index in range(128)
    ]
    fetches = []

    class ReadBackend(OpenSearchDedupBackend):
        def __init__(self):
            super().__init__(
                SimpleNamespace(
                    supports_metadata_updates=False, profile=SimpleNamespace(max_candidates=10)
                )
            )

        def fetch(self, references):
            fetches.extend(ref.vector_id for ref in references)
            return {ref.vector_id: [float(i) / 1024 for i in range(1024)] for ref in references}

        def search_vector(self, ref, vector, *, scope, minimum_similarity, limit):
            candidates = [VectorCandidate(other, 0.9) for other in refs if other != ref]
            return CandidateBatch(tuple(candidates[:limit]), False)

    budget = DatasetEmbeddingDedup.contract.max_working_set_bytes // 64
    worker = _DedupReadWorker(
        lambda config: ReadBackend(),
        {},
        None,
        10,
        budget,
        "dataset",
        DatasetEmbeddingDedup(feature_from="video_embedding", similarity_threshold=0.95),
        set(range(128)),
    )
    block = [
        _EpisodeQuery("dataset", ref.episode_index, f"episode-{i}", (ref,))
        for i, ref in enumerate(refs)
    ]
    worker.prepare(block)
    output = worker.read()
    assert [item.index for item, _ in output] == list(range(128))
    assert all(len(batches.initial[0].candidates) == 10 for _, batches in output)
    assert fetches == [ref.vector_id for ref in refs]
    assert not worker.vectors

    # The larger declaration keeps enforcement active for an undersized Worker.
    worker.block_bytes = 16 * 1024
    from recipe.govern.pipeline.multipass.converge_execution import ReadWorkerBudgetExceeded

    with pytest.raises(ReadWorkerBudgetExceeded, match="exceeded its candidate byte budget"):
        worker.prepare(block)


def test_earliest_qualifying_representative_survives_outside_topk_and_budget_fails(tmp_path):
    refs = [_reference(index) for index in range(3)]
    backend = MemoryBackend(refs, [_vector(0), _vector(40), _vector(26)])
    provider = _provider(tmp_path, [(ref,) for ref in refs])
    operation = _operation(tmp_path, backend, threshold=0.85, top_k=1)
    decisions = list(operation.converge(provider))
    last = decisions[-1]
    assert last.decision is DecisionOutcome.DROP
    assert last.representative_uid == "episode-0"
    diagnostic = json.loads(dict(last.outputs.attributes)["dedup_result_json"])["dataset"]
    assert diagnostic["matches"][0]["episode_index"] == 1
    assert diagnostic["representative"]["episode_index"] == 0
    operation.max_topk_bytes = 1
    with pytest.raises(ConfigurationError, match="complete dedup result evidence"):
        list(operation.converge(provider))


def test_processing_uses_original_episode_index_then_returns_canonical_source_order(tmp_path):
    refs = [_reference(7), _reference(2), _reference(11)]
    backend = MemoryBackend(refs, [_vector(20), _vector(0), _vector(40)])
    provider = _provider(tmp_path, [(ref,) for ref in refs], orders=[10, 20, 30])
    decisions = list(_operation(tmp_path, backend).converge(provider))
    assert [record.source_order for record in decisions] == [10, 20, 30]
    assert decisions[0].decision is DecisionOutcome.DROP
    assert decisions[0].representative_uid == "episode-1"
    assert decisions[1].decision is DecisionOutcome.KEEP
    assert decisions[2].decision is DecisionOutcome.KEEP


def test_any_comparable_view_is_sufficient(tmp_path):
    refs = [_reference(0), _reference(1), _reference(0, view="wrist"), _reference(1, view="wrist")]
    backend = MemoryBackend(refs, [_vector(0), _vector(90), _vector(20), _vector(20)])
    provider = _provider(tmp_path, [(refs[0], refs[2]), (refs[1], refs[3])])
    decisions = list(_operation(tmp_path, backend).converge(provider))
    assert decisions[1].decision is DecisionOutcome.DROP
    result = json.loads(dict(decisions[1].outputs.attributes)["dedup_result_json"])["dataset"]
    assert result["representative"]["feature_key"] == "wrist"


def test_maximum_retains_below_threshold_score_but_matches_are_empty(tmp_path):
    refs = [_reference(0), _reference(1)]
    backend = MemoryBackend(refs, [_vector(0), _vector(40)])
    provider = _provider(tmp_path, [(ref,) for ref in refs])
    decisions = list(_operation(tmp_path, backend, threshold=0.9).converge(provider))
    assert all(record.decision is DecisionOutcome.KEEP for record in decisions)
    for record in decisions:
        result = json.loads(dict(record.outputs.attributes)["dedup_result_json"])
        assert result["dataset"]["matches"] == []
        assert result["dataset"]["representative"] is None
        assert result["dataset"]["max_similarity"] == pytest.approx(math.cos(math.radians(40)))
        assert dict(record.outputs.scores)["dataset_max_similarity"] == pytest.approx(
            math.cos(math.radians(40))
        )


def test_incomplete_candidates_fail_instead_of_unique(tmp_path):
    refs = [_reference(index) for index in range(3)]
    backend = MemoryBackend(refs, [_vector(0)] * 3, max_candidates=1, incomplete=True)
    provider = _provider(tmp_path, [(ref,) for ref in refs])
    decisions = list(_operation(tmp_path, backend, top_k=2).converge(provider))
    assert all(record.decision is DecisionOutcome.FAILED for record in decisions)
    assert all(
        dict(record.outputs.attributes)["duplicate_state"] == "unknown" for record in decisions
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_source_reset_covers_omitted_views_and_empty_active_input(tmp_path, legacy):
    refs = [_reference(0), _reference(0, view="omitted")]
    backend = MemoryBackend(refs, [_vector(0)] * 2)
    provider = _provider(tmp_path, [])
    operation = _operation(tmp_path, backend)
    operation.bind_dataset_references(())
    from recipe.common.storage import (
        ArtifactRef,
        ArtifactState,
        StorageBackend,
        StorageLocation,
        StorageRole,
        StorageScope,
    )

    state = (
        {}
        if legacy
        else {
            "source_media": {
                ref.feature_key: ArtifactRef(
                    StorageLocation(
                        uri=ref.video_uri,
                        backend=StorageBackend.POSIX,
                        scope=StorageScope.NODE_LOCAL,
                        role=StorageRole.ARTIFACT,
                    ),
                    kind="media",
                    size_bytes=0,
                    state=ArtifactState.PRESENT_UNVERIFIED,
                ).to_dict()
                for ref in refs
            }
        }
    )
    operation.bind_dataset_source_states(
        (
            (
                EpisodeRef.from_source(
                    SourceRef(
                        "lerobot_v2.1",
                        "file:///source",
                        "0",
                        0,
                        media_refs=(
                            ("main/0.mp4", "etag", 1, None),
                            ("omitted/0.mp4", "etag", 1, None),
                        )
                        if legacy
                        else (),
                    )
                ),
                state,
            ),
        )
    )
    assert list(operation.converge(provider)) == []
    assert backend.status == {ref.vector_id: (0, None) for ref in refs}
    assert backend.searches == []


def test_source_reset_rejects_missing_state_when_plan_has_no_media_addresses(tmp_path):
    reference = _reference(0)
    backend = MemoryBackend([reference], [_vector(0)])
    operation = _operation(tmp_path, backend)
    operation.bind_dataset_references(())
    source = EpisodeRef.from_source(SourceRef("lerobot_v2.1", "file:///source", "0", 0))
    operation.bind_dataset_source_states([(source, {})])
    with pytest.raises(DataInvariantError, match="missing committed source media"):
        list(operation.converge(_provider(tmp_path, [])))
    assert backend.status[reference.vector_id] == (1, None)


@pytest.mark.parametrize("evidence_only", [False, True])
def test_missing_vector_is_not_a_cache_miss_or_unique(tmp_path, evidence_only):
    ref = _reference(0)
    backend = MemoryBackend([ref], [_vector(0)])
    del backend.vectors[ref.vector_id]
    provider = _provider(tmp_path, [(ref,)])
    with pytest.raises(DataInvariantError, match="missing a required vector"):
        list(_operation(tmp_path, backend, evidence_only=evidence_only).converge(provider))


def test_selected_outputs_can_be_empty_without_changing_decision(tmp_path):
    refs = [_reference(0), _reference(1)]
    backend = MemoryBackend(refs, [_vector(0)] * 2)
    operation = _operation(tmp_path, backend)
    operation._selected_governance_outputs = frozenset()
    decisions = list(operation.converge(_provider(tmp_path, [(ref,) for ref in refs])))
    assert decisions[1].decision is DecisionOutcome.DROP
    assert decisions[1].outputs.is_empty


def test_final_governance_can_withdraw_converge_keep_and_preserve_representative_zero(
    tmp_path, monkeypatch
):
    refs = [_reference(index) for index in range(3)]
    backend = MemoryBackend(refs, [_vector(0), _vector(20), _vector(40)])
    provider = _provider(tmp_path, [(ref,) for ref in refs])
    operation = _operation(tmp_path, backend)
    operation.bind_dataset_inputs(provider)
    decisions = list(operation.converge(provider))
    store = CommittedControlStore(tmp_path / "decisions")
    manifest = store.commit_decisions(
        run_id="run",
        segment="cv1",
        dataset_catalog_digest="catalog",
        episode_index_manifest_digest="index",
        records=decisions,
    )
    rows = [
        SimpleNamespace(
            episode_uid=f"episode-{index}",
            source_ref=SimpleNamespace(source_order=index),
            episode_state=GovernanceEpisodeState.ACTIVE
            if index == 0
            else GovernanceEpisodeState.FILTERED,
        )
        for index in range(3)
    ]
    monkeypatch.setattr(operation, "_published_rows", lambda context: iter(rows))
    operation.publish_dataset(
        ConvergePublicationContext(
            execution=cast(Any, operation._context),
            source=cast(Any, None),
            decisions_root=store.root,
            decisions=manifest,
            governance=cast(Any, None),
            stores=cast(Any, None),
        )
    )
    assert backend.status[refs[0].vector_id] == (1, None)
    assert backend.status[refs[1].vector_id] == (0, 0)
    assert backend.status[refs[2].vector_id] == (0, None)


@pytest.mark.parametrize("terminal", [False, True])
def test_incomplete_run_publication_rewithdraws_views_published_by_a_later_run(
    tmp_path, monkeypatch, terminal
):
    refs = [_reference(0), _reference(1)]
    omitted = [_reference(0, view="omitted"), _reference(1, view="omitted")]
    unselected = _reference(99, view="omitted")
    backend = MemoryBackend([*refs, *omitted, unselected], [_vector(0)] * 5)
    backend.status[unselected.vector_id] = (0, None)
    provider = _provider(
        tmp_path / "full", [(ref,) for ref in refs], terminal=(1,) if terminal else ()
    )
    active = _provider(tmp_path / "active", [(refs[0],)]) if terminal else provider
    operation = _operation(tmp_path, backend)
    operation.bind_dataset_references([*refs, *omitted])
    operation.bind_dataset_inputs(provider)
    decisions = list(operation.converge(active))
    if terminal:
        decisions.append(
            DecisionRecord(
                "dataset", 1, "episode-1", DecisionOutcome.DROP, "stage1_terminal_preserved"
            )
        )
    store = CommittedControlStore(tmp_path / "decisions")
    manifest = store.commit_decisions(
        run_id="run",
        segment="cv1",
        dataset_catalog_digest="catalog",
        episode_index_manifest_digest="index",
        records=decisions,
    )
    committed = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in store.root.rglob("*")
        if path.is_file()
    }
    searches = len(backend.searches)
    # A different Run completes while the first Run is paused after decisions.
    backend.status.update({ref.vector_id: (1, None) for ref in [*omitted, unselected]})
    resumed = _operation(tmp_path, backend)
    resumed.bind_dataset_references([*refs, *omitted])
    resumed.bind_dataset_inputs(provider)
    rows = [
        SimpleNamespace(
            episode_uid=f"episode-{index}",
            source_ref=SimpleNamespace(source_order=index),
            episode_state=GovernanceEpisodeState.ACTIVE
            if index == 0
            else GovernanceEpisodeState.FILTERED,
        )
        for index in range(2)
    ]
    monkeypatch.setattr(resumed, "_published_rows", lambda context: iter(rows))
    resumed.publish_dataset(
        ConvergePublicationContext(
            execution=cast(Any, resumed._context),
            source=cast(Any, None),
            decisions_root=store.root,
            decisions=manifest,
            governance=cast(Any, None),
            stores=cast(Any, None),
        )
    )
    assert backend.status[refs[0].vector_id] == (1, None)
    assert backend.status[refs[1].vector_id] == (0, None if terminal else 0)
    assert all(backend.status[ref.vector_id] == (0, None) for ref in omitted)
    assert backend.status[unselected.vector_id] == (1, None)
    assert len(backend.searches) == searches
    assert committed == {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in store.root.rglob("*")
        if path.is_file()
    }


def test_lost_dataset_claim_blocks_initial_metadata_reset_before_any_query(tmp_path):
    refs = [_reference(0), _reference(1)]
    backend = MemoryBackend(refs, [_vector(0)] * 2)
    provider = _provider(tmp_path, [(ref,) for ref in refs])
    operation = _operation(tmp_path, backend)
    operation.bind_write_guard(_lost_write_guard)
    with pytest.raises(DataInvariantError, match="ownership was lost"):
        list(operation.converge(provider))
    assert backend.status == {ref.vector_id: (1, None) for ref in refs}
    assert backend.publications == []
    assert backend.searches == []


@pytest.mark.parametrize(
    "updates",
    [
        {"top_k": True},
        {"top_k": 0},
        {"max_topk_bytes": 0},
        {"similarity_threshold": True},
        {"view_match": "all"},
        {"evidence_only": "true"},
    ],
)
def test_configuration_validation(updates):
    kwargs = {"feature_from": "video_embedding", "similarity_threshold": 0.9, **updates}
    with pytest.raises(ConfigurationError):
        DatasetEmbeddingDedup(**kwargs)


def test_projection_rejects_boolean_representative_and_retained_with_representative():
    with pytest.raises(ValueError):
        DedupProjection(_reference(0), False, True)
    with pytest.raises(ValueError):
        DedupProjection(_reference(0), True, 0)


def test_faiss_adapter_uses_real_index_and_metadata_only_publication(tmp_path):
    pytest.importorskip("faiss")
    import hashlib
    import struct

    from recipe.common.storage import PosixArtifactStore, StorageScope
    from recipe.govern.stages.converge.dataset_embedding_dedup import FaissDedupBackend
    from recipe.govern.stages.operators.opensearch_embedding_similarity import vector_identity
    from recipe.govern.vector.reusable_faiss import ReusableFaissVectorStore

    store = ReusableFaissVectorStore(
        PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    )
    refs = []
    for dataset, index, angle in (
        ("file:///source", 0, 0),
        ("file:///source", 1, 20),
        ("file:///source", 2, 40),
        ("file:///history", 0, 30),
    ):
        values = _vector(angle)
        fields = {
            "schema_version": 2,
            "video_uri": f"{dataset}/main/{index}.mp4",
            "algorithm_id": "algorithm",
            "dataset_path": dataset,
            "episode_index": index,
            "feature_key": "main",
            "dimension": 2,
            "vector_digest": hashlib.sha256(struct.pack("<ff", *values)).hexdigest(),
            "dedup_status": 0,
            "duplicate_of_episode_index": None,
        }
        fields["vector_id"] = vector_identity(fields)
        with store.writing(fields["vector_id"]):
            store.write(fields, values)
        refs.append(VectorReference.from_dict(fields))
    backend = FaissDedupBackend(store)
    before = store.metrics["write_rpc"]
    hits = backend.search(
        refs[0],
        scope=CandidateScope("dataset", "file:///source", 0),
        minimum_similarity=0.9,
        limit=10,
    )
    assert [candidate.reference.episode_index for candidate in hits.candidates] == [1, 2]
    assert hits.exhausted
    # Historical filtered vectors are eligible, and the Dataset exclusion is
    # applied inside retrieval rather than after the candidate limit.
    global_hits = backend.search_vector(
        refs[0],
        _vector(0),
        scope=CandidateScope("global", "file:///source", 0),
        minimum_similarity=0.8,
        limit=1,
    )
    assert [hit.reference for hit in global_hits.candidates] == [refs[3]]
    union_hits = backend.search_vector(
        refs[0],
        _vector(0),
        scope=CandidateScope("both", "file:///source", 0),
        minimum_similarity=0.8,
        limit=10,
    )
    assert [hit.reference for hit in union_hits.candidates] == [refs[1], refs[3], refs[2]]
    assert union_hits.exhausted

    backend.publish((DedupProjection(refs[0], True, None), DedupProjection(refs[1], False, 0)))
    documents = store.fetch([ref.vector_id for ref in refs])
    assert documents[refs[0].vector_id]["fields"]["dedup_status"] == 1
    assert documents[refs[1].vector_id]["fields"]["duplicate_of_episode_index"] == 0
    assert store.metrics["write_rpc"] == before
    metadata_before = store.metrics["metadata_rpc"]
    backend.bind_write_guard(_lost_write_guard)
    with pytest.raises(DataInvariantError, match="ownership was lost"):
        backend.publish((DedupProjection(refs[1], True, None),))
    assert store.metrics["metadata_rpc"] == metadata_before
    after = store.fetch([refs[1].vector_id])[refs[1].vector_id]["fields"]
    assert (after["dedup_status"], after["duplicate_of_episode_index"]) == (0, 0)


def test_published_artifact_is_content_verified_and_bound_to_dataset(tmp_path):
    from recipe.common.storage import PosixArtifactStore, StorageRole, StorageScope, StoreSet
    from recipe.govern.governance.schema import (
        GovernanceCounts,
        GovernanceFileIdentity,
        GovernanceFileMetadata,
        GovernanceFormat,
        GovernanceRow,
        write_canonical_governance_file,
    )

    backend = MemoryBackend([], [])
    operation = _operation(tmp_path, backend)
    execution = operation._context
    assert execution is not None
    source = SourceRef("lerobot_v2.1", execution.dataset.dataset_uri, "0", 0)
    identity = GovernanceFileIdentity(
        "run",
        execution.dataset.dataset_id,
        source.dataset_uri,
        source.format_name,
        "a" * 64,
        "b" * 64,
    )
    metadata = GovernanceFileMetadata(
        identity, GovernanceFormat.PARQUET, 1, GovernanceCounts(1, 0, 0)
    )
    row = GovernanceRow(
        identity, EpisodeRef.from_source(source).episode_uid, source, GovernanceEpisodeState.ACTIVE
    )
    path = tmp_path / "governance.parquet"
    content = write_canonical_governance_file(path, metadata=metadata, rows=(row,))
    store = PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED, create=True)
    artifact = store.commit_file(
        path, store.resolve("governance.parquet", role=StorageRole.ARTIFACT), content
    )
    dataset = SimpleNamespace(
        part_artifact_refs=(),
        output_form="single",
        artifact_ref=artifact,
        store_name="workspace",
        row_count=1,
        storage_format=GovernanceFormat.PARQUET,
    )
    context = ConvergePublicationContext(
        execution,
        cast(Any, None),
        tmp_path,
        cast(Any, None),
        cast(Any, SimpleNamespace(datasets=(dataset,))),
        StoreSet({"workspace": store}),
    )
    assert [item.episode_uid for item in operation._published_rows(context)] == [row.episode_uid]
    wrong = replace(execution, run_id="wrong")
    with pytest.raises(DataInvariantError, match="identity differs"):
        list(operation._published_rows(replace(context, execution=wrong)))
    dataset.artifact_ref = replace(artifact, sha256="c" * 64)
    with pytest.raises(DataInvariantError, match="content verification"):
        list(operation._published_rows(context))


def test_opensearch_adapter_reads_identity_from_document_id_and_updates_under_dataset_guard():
    from recipe.govern.stages.converge.dataset_embedding_dedup import OpenSearchDedupBackend
    from recipe.govern.stages.operators.opensearch_embedding_similarity import vector_identity

    fields = [
        {
            "schema_version": 2,
            "video_uri": f"file:///source/main/{index}.mp4",
            "algorithm_id": "algorithm",
            "dataset_path": "file:///source",
            "episode_index": index,
            "feature_key": "main" if index == 0 else "other-view",
            "dedup_status": 0,
            "duplicate_of_episode_index": None,
        }
        for index in range(2)
    ]
    documents = {
        vector_identity(item): {
            "id": vector_identity(item),
            "fields": item,
            "vector": _vector(index * 20),
        }
        for index, item in enumerate(fields)
    }

    class Client:
        profile = SimpleNamespace(max_candidates=10)

        def fetch(self, ids):
            return {key: documents[key] for key in ids if key in documents}

        wait_for_documents = fetch

        def validate_document(self, document, expected):
            assert "vector_id" not in expected
            assert all(document["fields"][key] == value for key, value in expected.items())
            return document["vector"]

        def query(self, vector, *, filter_expression, top_k):
            assert "dedup_status=1" not in filter_expression
            assert "feature_key=" not in filter_expression
            assert 'dataset_path="file:///source"' in filter_expression
            return [{**documents[vector_identity(fields[1])], "score": 0.94}]

        def update_metadata(self, vector_id, updates):
            documents[vector_id]["fields"].update(updates)

        def confirm_metadata(self, vector_id, expected, updates):
            assert "vector_id" not in expected
            assert all(
                documents[vector_id]["fields"][key] == value for key, value in updates.items()
            )

    backend = OpenSearchDedupBackend(Client())
    refs = [
        VectorReference.from_dict({**item, "vector_id": vector_identity(item)}) for item in fields
    ]
    assert refs[0].vector_id in backend.fetch((refs[0],))
    assert (
        list(backend.resolve_sources(((refs[0].video_uri, "file:///source", 0),), "algorithm"))
        == refs[:1]
    )
    hits = backend.search(
        refs[0],
        scope=CandidateScope("dataset", "file:///source", 0),
        minimum_similarity=0.9,
        limit=5,
    )
    assert hits.candidates[0].reference == refs[1]
    backend.publish((DedupProjection(refs[0], True, None), DedupProjection(refs[1], False, 0)))
    assert documents[refs[0].vector_id]["fields"]["dedup_status"] == 1
    assert documents[refs[1].vector_id]["fields"]["duplicate_of_episode_index"] == 0

    def lost_before_update():
        _lost_write_guard()

    backend.bind_write_guard(lost_before_update)
    with pytest.raises(DataInvariantError, match="ownership was lost"):
        backend.publish((DedupProjection(refs[1], True, None),))
    assert documents[refs[1].vector_id]["fields"]["dedup_status"] == 0
    assert documents[refs[1].vector_id]["fields"]["duplicate_of_episode_index"] == 0


@pytest.mark.parametrize(
    "query_filter",
    [
        {"all": []},
        {"field": "episode_index", "op": "eq", "value": True},
        {"field": "is_ego", "op": "eq", "value": 1},
        {"field": "task_names", "op": "eq", "value": "task"},
        {"field": "dataset_path", "op": "gt", "value": "file:///source"},
        {"field": "custom", "op": "eq", "value": float("nan")},
    ],
)
def test_typed_filter_is_validated_before_execution(query_filter):
    with pytest.raises(ConfigurationError, match="query_filter"):
        DatasetEmbeddingDedup(
            feature_from="video_embedding", similarity_threshold=0.9, query_filter=query_filter
        )


@pytest.mark.parametrize("backend,revision", [("opensearch", "5"), ("faiss", "5")])
def test_unified_output_revision_is_bound_for_all_backends(backend, revision):
    producer = SimpleNamespace(
        name="video_embedding", vector_configuration=lambda: {"output_mode": backend}
    )
    operation = DatasetEmbeddingDedup(feature_from="video_embedding")
    operation.bind_pipeline_inputs({"video_embedding": producer})
    assert operation.implementation_revision == revision


@pytest.mark.parametrize("scope", ["dataset", "global", "both"])
def test_shared_scopes_keep_independent_decisions_and_complete_direct_evidence(tmp_path, scope):
    local = [_reference(0), _reference(1)]
    historical = _reference(27, dataset="file:///history")
    backend = MemoryBackend([*local, historical], [_vector(0)] * 3)
    backend.status[historical.vector_id] = (0, None)
    searches = []
    fetches = []
    original = backend.search_vector

    def search(ref, vector, **kwargs):
        searches.append(kwargs["scope"].scope)
        return original(ref, vector, **kwargs)

    def fetch(refs):
        fetches.extend(ref.vector_id for ref in refs)
        return {ref.vector_id: backend.vectors[ref.vector_id] for ref in refs}

    backend.search_vector, backend.fetch = search, fetch
    operation = _operation(tmp_path, backend, scope=scope)
    decisions = list(operation.converge(_provider(tmp_path, [(ref,) for ref in local])))
    last = decisions[-1]
    result = json.loads(dict(last.outputs.attributes)["dedup_result_json"])
    assert result["result_schema_version"] == 3
    assert result["enabled_scopes"] == (["dataset", "global"] if scope == "both" else [scope])
    assert dict(last.outputs.attributes)["duplicate_state"] == scope
    assert fetches == [ref.vector_id for ref in local]
    assert searches == [scope, scope]
    for name, candidate in (("dataset", local[0]), ("global", historical)):
        node = result[name]
        if name not in result["enabled_scopes"]:
            assert node["reason_code"] == "not_enabled"
            assert node["retrieval_complete"] is False
            continue
        assert node["decision"] == "drop"
        assert node["retrieval_complete"] is True
        assert node["representative"] == {
            "dataset_path": candidate.dataset_path,
            "episode_index": candidate.episode_index,
            "query_feature_key": "main",
            "feature_key": "main",
            "similarity": 1.0,
            "vector_id": candidate.vector_id,
            "verification": "skipped",
        }
        assert node["matches"] == [node["representative"]]
    if scope == "both":
        assert decisions[0].decision is DecisionOutcome.DROP
        assert last.representative_uid == "episode-0"
    assert result["global"]["scope_ref"]["includes_current_batch"] is True


@pytest.mark.parametrize("scope", ["dataset", "global", "both"])
def test_evidence_only_keeps_episode_without_changing_matches_or_vector_metadata(tmp_path, scope):
    refs = [_reference(0), _reference(1)]
    history = _reference(2, dataset="file:///history")
    backend = MemoryBackend([*refs, history], [_vector(0)] * 3)
    legacy = _operation(tmp_path / "legacy", backend, scope=scope)
    old = list(legacy.converge(_provider(tmp_path / "legacy", [(ref,) for ref in refs])))
    assert old[-1].decision is DecisionOutcome.DROP
    publications = list(backend.publications)
    statuses = dict(backend.status)
    assert publications

    evidence = _operation(tmp_path / "evidence", backend, scope=scope, evidence_only=True)
    assert not evidence.requires_shared_write_coordination()
    records = list(evidence.converge(_provider(tmp_path / "evidence", [(ref,) for ref in refs])))
    assert all(record.decision is DecisionOutcome.KEEP for record in records)
    assert all(record.reason_code == "dedup_evidence_only" for record in records)
    assert evidence.implementation_revision == "6" and legacy.implementation_revision == "5"
    for record, prior in zip(records, old, strict=True):
        assert record.outputs.scores == prior.outputs.scores
        current, previous = map(dict, (record.outputs.attributes, prior.outputs.attributes))
        assert current["duplicate_state"] == previous["duplicate_state"]
        wire = json.loads(current["dedup_result_json"])
        assert wire["result_schema_version"] == 4
        wire["result_schema_version"] = 3
        for name in ("dataset", "global"):
            assert wire[name].pop("match_limit") == 1
            assert wire[name].pop("matches_truncated") is False
        assert wire == json.loads(previous["dedup_result_json"])
    evidence.publish_dataset(cast(Any, None))  # No read, binding, or projection is needed.
    assert backend.publications == publications
    assert backend.status == statuses


def test_evidence_only_requires_matching_facts_to_be_published():
    op = DatasetEmbeddingDedup
    selected = PipelineOutputs(
        attributes=tuple(
            item for item in op.GOVERNANCE_OUTPUTS.attributes if item.key == "dedup_result_json"
        )
    )
    with pytest.raises(ConfigurationError, match="evidence_only requires"):
        op.validate_governance_outputs(parameters={"evidence_only": True}, outputs=selected)
    op.validate_governance_outputs(parameters={}, outputs=selected)


def test_evidence_only_still_checks_the_frozen_episode_identity(tmp_path):
    ref = _reference(0)
    backend = MemoryBackend([ref], [_vector(0)])
    operation = _operation(tmp_path, backend, evidence_only=True)
    source = SourceRef("lerobot_v2.1", "file:///source", "1", 0)
    operation.bind_dataset_source_states([(EpisodeRef.from_source(source), {})])
    with pytest.raises(DataInvariantError, match="vector source index differs"):
        list(operation.converge(_provider(tmp_path, [(ref,)])))
    assert not backend.publications


def test_union_crowding_requires_directed_search_and_preserves_below_threshold_maximum(tmp_path):
    local = [_reference(index) for index in range(102)]
    history = _reference(0, dataset="file:///other")
    backend = MemoryBackend(
        [*local, history], [_vector(0)] * 102 + [_vector(40)], max_candidates=300
    )
    calls = []
    original = backend.search_vector

    def search(ref, vector, **kwargs):
        calls.append((kwargs["scope"].scope, kwargs["limit"]))
        return original(ref, vector, **kwargs)

    backend.search_vector = search
    operation = _operation(tmp_path, backend, threshold=0.99, scope="both")
    decisions = list(operation.converge(_provider(tmp_path, [(local[0],)])))
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])
    assert calls == [("both", 100), ("both", 300)]
    assert result["global"]["max_similarity"] == pytest.approx(math.cos(math.radians(40)))
    assert result["global"]["matches"] == []
    assert result["global"]["decision"] == "keep"

    # A union tail below the thresholds still cannot stand for the unobserved Global max.
    calls.clear()
    backend.vectors.update({ref.vector_id: _vector(20) for ref in local[1:]})
    decisions = list(operation.converge(_provider(tmp_path / "second", [(local[0],)])))
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])
    assert calls == [("both", 100), ("dataset", 100), ("dataset", 300), ("global", 100)]
    assert result["global"]["max_similarity"] == pytest.approx(math.cos(math.radians(40)))


def test_scope_thresholds_are_independent_and_mixing_alias_is_rejected(tmp_path):
    refs = [_reference(0), _reference(1), _reference(0, dataset="file:///other")]
    backend = MemoryBackend(refs, [_vector(0), _vector(20), _vector(20)])
    operation = _operation(
        tmp_path,
        backend,
        threshold=None,
        scope="both",
        dataset_similarity_threshold=0.95,
        global_similarity_threshold=0.9,
    )
    decisions = list(operation.converge(_provider(tmp_path, [(refs[0],), (refs[1],)])))
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])
    assert result["dataset"]["decision"] == "keep"
    assert result["global"]["decision"] == "drop"
    assert dict(decisions[0].outputs.attributes)["duplicate_state"] == "global"
    with pytest.raises(ConfigurationError, match="cannot be combined"):
        DatasetEmbeddingDedup(
            feature_from="video_embedding",
            similarity_threshold=0.9,
            dataset_similarity_threshold=0.9,
        )
    assert DatasetEmbeddingDedup.required_multipass_schedule({"scope": "global"}) == "all_pass1"
    assert DatasetEmbeddingDedup.required_multipass_schedule({"scope": "dataset"}) is None


@pytest.mark.parametrize("evidence_only", [False, True])
def test_shared_immutable_workers_fetch_once_and_record_global_even_after_dataset_drop(
    tmp_path, evidence_only
):
    local = [_reference(index) for index in range(3)]
    historical = _reference(3, dataset="file:///other")
    all_refs = [*local, historical]
    fetches, scopes = [], []

    class Backend(OpenSearchDedupBackend):
        def __init__(self):
            self.refs = {ref.vector_id: ref for ref in all_refs}
            super().__init__(
                SimpleNamespace(
                    supports_metadata_updates=False,
                    query_workers=1,
                    query_block_size=2,
                    profile=SimpleNamespace(max_candidates=100),
                )
            )

        def configuration(self, parameters):
            return {"backend": "opensearch", "algorithm_id": "algorithm"}

        def fetch(self, references):
            fetches.extend(ref.vector_id for ref in references)
            return {ref.vector_id: [1.0, 0.0] for ref in references}

        def search_vector(self, ref, vector, *, scope, minimum_similarity, limit):
            scopes.append(scope.scope)
            hits = [VectorCandidate(other, 1.0) for other in all_refs if other != ref]
            return CandidateBatch(tuple(hits), True)

        def publish(self, projections):
            pytest.fail("immutable backend must not mutate vector metadata")

    operation = _operation(tmp_path, Backend(), scope="both", evidence_only=evidence_only)
    decisions = list(
        operation.converge(_provider(tmp_path, [(ref,) for ref in local], backend="opensearch"))
    )
    assert fetches == [ref.vector_id for ref in local]
    assert scopes == ["both"] * len(local)
    expected = DecisionOutcome.KEEP if evidence_only else DecisionOutcome.DROP
    assert all(record.decision is expected for record in decisions)
    assert dict(decisions[0].outputs.attributes)["duplicate_state"] == "global"
    assert dict(decisions[1].outputs.attributes)["duplicate_state"] == "both"
    result = json.loads(dict(decisions[1].outputs.attributes)["dedup_result_json"])
    assert result["dataset"]["representative"]["episode_index"] == 0
    assert result["global"]["representative"]["dataset_path"] == historical.dataset_path


@pytest.mark.parametrize("strict_view", [False, True])
def test_opensearch_union_filters_keep_history_without_dedup_status_qualification(strict_view):
    from recipe.govern.stages.operators.opensearch_embedding_similarity import vector_identity

    def document(dataset, index, feature, status):
        fields = {
            "schema_version": 2,
            "video_uri": f"{dataset}/{index}/{feature}.mp4",
            "algorithm_id": "algorithm",
            "dataset_path": dataset,
            "episode_index": index,
            "feature_key": feature,
            "dedup_status": status,
        }
        return {"id": vector_identity(fields), "fields": fields, "score": 0.95}

    query = document("file:///source", 1, "main", 0)
    local = document("file:///source", 0, "wrist", 0)
    history = document("file:///other", 1, "main", 0)
    expressions = []

    class Client:
        profile = SimpleNamespace(max_candidates=100)

        def query(self, vector, *, filter_expression, top_k):
            expressions.append(filter_expression)
            return [history] if strict_view else [local, history]

    backend = OpenSearchDedupBackend(Client())
    ref = VectorReference.from_dict({**query["fields"], "vector_id": query["id"]})
    result = backend.search_vector(
        ref,
        [1.0, 0.0],
        scope=CandidateScope("both", ref.dataset_path, 1, same_feature_key=strict_view),
        minimum_similarity=-1.0,
        limit=50,
    )
    assert [hit.reference.feature_key for hit in result.candidates] == (
        ["main"] if strict_view else ["wrist", "main"]
    )
    assert "dedup_status" not in expressions[0]
    if strict_view:
        assert ' AND feature_key="main" AND (' in expressions[0]
    else:
        expected = (
            'dataset_path="file:///source" OR '
            '(dataset_path!="file:///source" AND feature_key="main")'
        )
        assert expected in expressions[0]


def test_faiss_global_pushes_scope_before_topk_and_includes_filtered_history():
    from recipe.govern.stages.converge.dataset_embedding_dedup import FaissDedupBackend

    ref = _reference(0)
    history = _reference(0, dataset="file:///history")
    seen = []

    class Store:
        def search(self, vector, **kwargs):
            seen.append(kwargs)
            return [
                {
                    "id": history.vector_id,
                    "fields": {**history.to_dict(), "dedup_status": 0},
                    "score": 0.99,
                }
            ]

    backend = FaissDedupBackend(Store())
    result = backend.search_vector(
        ref,
        [1.0, 0.0],
        scope=CandidateScope("global", ref.dataset_path, 0),
        minimum_similarity=0.9,
        limit=1,
    )
    assert result.candidates[0].reference == history
    assert seen[0]["final_only"] is False
    assert {"field": "dataset_path", "op": "ne", "value": ref.dataset_path} in seen[0][
        "query_filter"
    ]["all"]


def test_threshold_equality_expands_directly_to_ceiling_and_limits_episode_matches(tmp_path):
    local = _reference(0)
    history = [_reference(i, dataset="file:///history") for i in range(160)]
    backend = MemoryBackend([local, *history], [_vector(0)] * 161, max_candidates=300)
    operation = _operation(tmp_path, backend, threshold=1.0, top_k=10, scope="global")
    decisions = list(operation.converge(_provider(tmp_path, [(local,)])))
    assert backend.searches == [(local.vector_id, 100), (local.vector_id, 300)]
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])
    assert result["global"]["decision"] == "drop"
    assert len(result["global"]["matches"]) == 10
    assert [hit["episode_index"] for hit in result["global"]["matches"]] == list(range(10))
    assert result["global"]["representative"]["episode_index"] == 0


def test_multiple_views_merge_per_episode_and_keep_direct_stable_source_identity(tmp_path):
    refs = [_reference(0), _reference(0, view="wrist")]
    history = [
        _reference(1, dataset="file:///history"),
        _reference(1, dataset="file:///history", view="wrist"),
        _reference(1, dataset="file:///another"),
    ]
    backend = MemoryBackend([*refs, *history], [_vector(0)] * 5)
    operation = _operation(tmp_path, backend, threshold=1.0, top_k=10, scope="global")
    decision = list(operation.converge(_provider(tmp_path, [tuple(refs)])))[0]
    result = json.loads(dict(decision.outputs.attributes)["dedup_result_json"])
    assert len(result["global"]["matches"]) == 2
    assert result["global"]["representative"]["dataset_path"] == "file:///another"
    assert result["global"]["matches"][1]["query_feature_key"] == "main"


@pytest.mark.parametrize("evidence_only", [False, True])
def test_incomplete_scope_preserves_other_scope_drop_evidence(tmp_path, evidence_only):
    current, earlier = _reference(2), _reference(0)
    history = _reference(0, dataset="file:///history")
    operation = _operation(
        tmp_path, MemoryBackend([current], [_vector(0)]), scope="both", evidence_only=evidence_only
    )
    initial = CandidateBatch((VectorCandidate(history, 0.5),), False)

    def search(ref, limit, scope, earlier_only):
        if scope == "dataset":
            return CandidateBatch((VectorCandidate(earlier, 1.0),), True)
        return initial

    nodes = operation._evaluate([current], [initial], search, {0, 2}, {0}, 2, 0)
    assert nodes["dataset"]["decision"] == "drop"
    assert nodes["dataset"]["representative"]["episode_index"] == 0
    assert nodes["global"]["decision"] == "undetermined"
    decision = operation._decision("dataset", 2, "episode-2", [current], nodes, "episode-0")
    expected = DecisionOutcome.KEEP if evidence_only else DecisionOutcome.FAILED
    assert decision.decision is expected
    assert dict(decision.outputs.attributes)["duplicate_state"] == (
        "dataset" if evidence_only else "unknown"
    )
    result = json.loads(dict(decision.outputs.attributes)["dedup_result_json"])
    assert result["dataset"]["representative"]["vector_id"] == earlier.vector_id


@pytest.mark.parametrize("count", [49, 50, 51])
def test_global_evidence_cap_is_independent_of_retrieval(tmp_path, count):
    source = _reference(0)
    refs = [source, *(_reference(i, dataset="file:///history") for i in range(count + 1))]
    backend = MemoryBackend(refs, [_vector(0)] * (count + 1) + [_vector(30)])
    provider = _provider(tmp_path, [(source,)])
    operation = _operation(
        tmp_path, backend, scope="global", evidence_only=True, global_evidence_top_k=50
    )
    (record,) = operation.converge(provider)
    charges = list(backend.searches)
    list(_operation(tmp_path, backend, scope="global", evidence_only=True).converge(provider))
    assert backend.searches == charges * 2
    result = json.loads(dict(record.outputs.attributes)["dedup_result_json"])
    assert result["dataset"]["match_limit"] == 1
    global_result = result["global"]
    assert global_result["retrieval_complete"] is True
    assert len(global_result["matches"]) == min(count, 50)
    assert global_result["matches_truncated"] is (count == 51)
    assert [hit["episode_index"] for hit in global_result["matches"]] == list(range(min(count, 50)))


@pytest.mark.parametrize("has_direct_hit", [False, True])
def test_global_proven_drop_with_unfinished_retrieval(tmp_path, has_direct_hit):
    source, other = _reference(0), _reference(1, dataset="file:///history")
    backend = MemoryBackend(
        [source, other],
        [_vector(0), _vector(0 if has_direct_hit else 30)],
        max_candidates=1 if has_direct_hit else 2,
        incomplete=True,
    )
    op = _operation(tmp_path, backend, scope="global", evidence_only=True, global_evidence_top_k=50)
    (record,) = op.converge(_provider(tmp_path, [(source,)]))
    attrs = dict(record.outputs.attributes)
    evidence = json.loads(attrs["dedup_result_json"])["global"]
    assert evidence["retrieval_complete"] is False
    assert evidence["matches_truncated"] is False
    assert bool(evidence["representative"]) == has_direct_hit
    assert evidence["decision"] == ("drop" if has_direct_hit else "undetermined")
    assert attrs["duplicate_state"] == ("global" if has_direct_hit else "unknown")
    assert record.decision is DecisionOutcome.KEEP


def test_single_view_evidence_is_required_and_cross_view_is_invalid(tmp_path):
    source = _reference(0)
    second_view = _reference(0, view="wrist")
    other_view = _reference(1, view="wrist")
    backend = MemoryBackend([source, second_view, other_view], [_vector(0)] * 3)
    op = _operation(tmp_path, backend, scope="dataset", evidence_only=True)
    producer = SimpleNamespace(vector_configuration=lambda: {"streams": ["main", "wrist"]})
    with pytest.raises(ConfigurationError, match="exactly one vector view"):
        op.bind_pipeline_inputs({"video_embedding": producer})
    with pytest.raises(DataInvariantError, match="exactly one vector view"):
        list(op.converge(_provider(tmp_path, [(source, second_view)])))
    with pytest.raises(DataInvariantError, match="out-of-scope"):
        op._evaluate(
            [source],
            [CandidateBatch((VectorCandidate(other_view, 1.0),), True)],
            lambda *args: pytest.fail("invalid batch must not expand"),
            {0, 1},
            set(),
            100,
        )


def test_incomplete_dataset_needs_an_earlier_retained_representative(tmp_path):
    source, earlier, later = (_reference(i) for i in (2, 1, 3))
    op = _operation(tmp_path, MemoryBackend([source], [_vector(0)]), evidence_only=True)
    observed = CandidateBatch((VectorCandidate(earlier, 1.0), VectorCandidate(later, 0.95)), False)
    for kept, expected in (({0}, "undetermined"), ({0, 1}, "drop")):
        nodes = op._evaluate(
            [source], [observed], lambda *args: CandidateBatch((), False), {0, 1, 2, 3}, kept, 2, 0
        )
        node = nodes["dataset"]
        assert node["retrieval_complete"] is False
        assert node["decision"] == expected
        assert (node["representative"] or {}).get("episode_index") == (1 if 1 in kept else None)


@pytest.mark.parametrize("scope,threshold", [("dataset", 0.9), ("global", 0.9), ("global", None)])
def test_large_cluster_finishes_with_decision_and_report_coverage_at_candidate_ceiling(
    tmp_path, scope, threshold
):
    local = [_reference(0), _reference(1)]
    others = [
        _reference(i, dataset="file:///history" if scope == "global" else "file:///source")
        for i in range(2, 152)
    ]
    backend = MemoryBackend([*local, *others], [_vector(0)] * 152, max_candidates=100)
    operation = _operation(tmp_path, backend, threshold=threshold, top_k=10, scope=scope)
    selected = local if scope == "global" else [*local, *others]
    decisions = list(operation.converge(_provider(tmp_path, [(ref,) for ref in selected])))
    assert all(record.decision is not DecisionOutcome.FAILED for record in decisions)
    last = json.loads(dict(decisions[-1].outputs.attributes)["dedup_result_json"])[scope]
    assert last["retrieval_complete"] is True
    assert len(last["matches"]) == 10
    assert last["decision"] == ("report_only" if threshold is None else "drop")
    if threshold is not None:
        assert last["representative"]["episode_index"] == (2 if scope == "global" else 0)
    assert all(limit == 100 for _, limit in backend.searches)
    if threshold is None:
        assert all(limit == 100 for _, limit in backend.searches)


@pytest.mark.parametrize("ceiling", [100, 300])
def test_report_only_expands_past_unselected_members_when_budget_allows(tmp_path, ceiling):
    refs = [_reference(index) for index in range(111)]
    backend = MemoryBackend(refs, [_vector(0)] * 101 + [_vector(60)] * 10, max_candidates=ceiling)
    operation = _operation(tmp_path, backend, threshold=None, top_k=10)
    selected = [refs[0], *refs[101:]]
    decisions = list(operation.converge(_provider(tmp_path, [(ref,) for ref in selected])))
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])["dataset"]
    searches = [limit for vector_id, limit in backend.searches if vector_id == refs[0].vector_id]
    if ceiling == 300:
        assert searches == [100, 300]
        assert decisions[0].decision is DecisionOutcome.KEEP
        assert result["decision"] == "report_only"
        assert result["retrieval_complete"] is True
        assert result["max_similarity"] == pytest.approx(0.5)
        assert {hit["episode_index"] for hit in result["matches"]} == set(range(101, 111))
    else:
        assert searches == [100]
        assert decisions[0].decision is DecisionOutcome.FAILED
        assert result["decision"] == "undetermined"
        assert result["retrieval_complete"] is False
        assert result["max_similarity"] is None


def test_earlier_exhaustion_cannot_claim_missing_diagnostic_maximum_is_null(tmp_path):
    refs = [_reference(i) for i in range(5)]
    backend = MemoryBackend(refs, [_vector(0)] * 5, max_candidates=1)
    operation = _operation(tmp_path, backend, top_k=1)
    # Index 4 belongs to the frozen selection but is hidden by unselected 1..3.
    decisions = list(operation.converge(_provider(tmp_path, [(refs[0],), (refs[4],)])))
    result = json.loads(dict(decisions[0].outputs.attributes)["dedup_result_json"])
    assert result["dataset"]["retrieval_complete"] is False
    assert result["dataset"]["decision"] == "undetermined"
    assert dict(decisions[0].outputs.attributes)["duplicate_state"] == "unknown"


@pytest.mark.parametrize("threshold", [None, 0.99, 1.0])
@pytest.mark.parametrize("scope", ["dataset", "global", "both"])
@pytest.mark.parametrize("query_workers", [None, 4])
def test_parallel_supplements_replay_matches_ordered_adjudication(
    tmp_path, threshold, scope, query_workers
):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    local = [_reference(index) for index in range(112)]
    history = [_reference(index, dataset="file:///history") for index in range(415)]
    refs = [*local, *history]
    angles = [0] * 102 + [20] * 10 + [0] * 410 + [40] * 5
    serial = MemoryBackend(refs, [_vector(angle) for angle in angles], max_candidates=300)
    expected = list(
        _operation(
            tmp_path / "serial", serial, threshold=threshold, scope=scope, top_k=10
        ).converge(_provider(tmp_path / "serial", [(ref,) for ref in local]))
    )
    fetched, requests = [], []

    class Backend(OpenSearchDedupBackend):
        def __init__(self):
            self.data = MemoryBackend(refs, [_vector(a) for a in angles], max_candidates=300)
            self.refs = self.data.refs
            self.data.status = {ref.vector_id: (0, None) for ref in refs}
            super().__init__(
                SimpleNamespace(
                    supports_metadata_updates=False,
                    query_workers=query_workers,
                    query_block_size=16,
                    profile=SimpleNamespace(max_candidates=300),
                )
            )

        def configuration(self, parameters):
            return {"backend": "opensearch", "algorithm_id": "algorithm"}

        def fetch(self, references):
            fetched.extend(ref.vector_id for ref in references)
            return self.data.fetch(references)

        def search_vector(self, ref, vector, **kwargs):
            requests.append((ref.vector_id, kwargs["scope"].scope, kwargs["limit"]))
            return self.data.search_vector(ref, vector, **kwargs)

    operation = _operation(
        tmp_path / "parallel", Backend(), threshold=threshold, scope=scope, top_k=10
    )

    def execute(factory, blocks, width):
        assert width == 4
        # This is the existing ordered executor protocol; the consumer must never
        # invoke its synchronous RPC callback for any supplementary query.
        with ThreadPoolExecutor(max_workers=width) as pool:
            pending = deque()
            source = iter(blocks)
            for _ in range(width):
                block = next(source, None)
                if block is not None:
                    worker = factory()
                    pending.append((worker, pool.submit(worker.prepare, block)))
            while pending:
                worker, result = pending.popleft()
                count = result.result()

                # Only local prepared-page transfer is allowed at consumption.
                def transfer(method, worker=worker):
                    assert method == "read"
                    return worker.read()

                yield count, transfer
                worker.close()
                block = next(source, None)
                if block is not None:
                    worker = factory()
                    pending.append((worker, pool.submit(worker.prepare, block)))

    operation.bind_ordered_read_workers(execute)
    operation.bind_read_worker_capacity(lambda: 4)
    actual = list(
        operation.converge(
            _provider(tmp_path / "parallel", [(ref,) for ref in local], backend="opensearch")
        )
    )
    # Producer/backend lineage differs; compare all decisions and public evidence.
    assert [(d.decision, d.representative_uid, d.outputs) for d in actual] == [
        (d.decision, d.representative_uid, d.outputs) for d in expected
    ]
    assert sorted(fetched) == sorted(ref.vector_id for ref in local)
    assert all(limit in {100, 300} for _, _, limit in requests)
    if scope == "both" and threshold is not None:
        assert any(name != "both" for _, name, _ in requests)


def test_parallel_retrieval_does_not_assume_first_source_is_retained(tmp_path):
    local = [_reference(index) for index in range(103)]
    hidden = [_reference(index, dataset="file:///history") for index in range(110)]
    refs = [*local, *hidden]
    backend = MemoryBackend(refs, [_vector(0)] * len(refs), max_candidates=100)
    operation = _operation(tmp_path, backend, threshold=1.0, scope="both", top_k=10)
    members = {0, 102}
    item = _EpisodeQuery("dataset", 102, "episode-102", (local[102],))

    class Backend(OpenSearchDedupBackend):
        def __init__(self):
            super().__init__(
                SimpleNamespace(
                    supports_metadata_updates=False, profile=SimpleNamespace(max_candidates=100)
                )
            )
            backend.status = {ref.vector_id: (0, None) for ref in refs}

        def fetch(self, references):
            return backend.fetch(references)

        def search_vector(self, ref, vector, **kwargs):
            return backend.search_vector(ref, vector, **kwargs)

    worker = _DedupReadWorker(
        lambda _: Backend(), {}, None, 100, 8 * 1024 * 1024, "both", operation, members
    )
    worker.prepare((item,))
    prepared = worker.read()[0][1]
    for first in (None, 0, 102):
        expected = operation._evaluate(
            item.references,
            prepared.initial,
            lambda ref, limit, scope, earlier: backend.search_vector(
                ref,
                [1.0, 0.0],
                scope=CandidateScope(
                    scope, ref.dataset_path, ref.episode_index, earlier_only=earlier
                ),
                minimum_similarity=-1,
                limit=limit,
            ),
            members,
            set() if first is None else {first},
            100,
            first,
        )
        assert (
            operation._evaluate(
                item.references,
                prepared.initial,
                prepared.search,
                members,
                set() if first is None else {first},
                100,
                first,
            )
            == expected
        )


def test_prepared_queries_page_by_actual_remote_evidence_and_close_on_failure(tmp_path):
    from recipe.govern.stages.converge.dataset_embedding_dedup import _read_prepared_pages

    refs = [_reference(index) for index in range(10)]
    local = [_reference(index + 10) for index in range(101)]
    history = [
        replace(
            _reference(index, dataset="file:///other"),
            video_uri="file:///" + "x" * 9000 + str(index),
        )
        for index in range(100)
    ]
    fail = False

    class Backend(OpenSearchDedupBackend):
        def __init__(self):
            super().__init__(
                SimpleNamespace(
                    supports_metadata_updates=False, profile=SimpleNamespace(max_candidates=300)
                )
            )

        def fetch(self, references):
            return {ref.vector_id: [1.0, 0.0] for ref in references}

        def search_vector(self, ref, vector, *, scope, minimum_similarity, limit):
            if fail:
                raise TimeoutError("service deadline")
            candidates = history if scope.scope == "global" else local
            return CandidateBatch(
                tuple(VectorCandidate(other, 0.9) for other in candidates[:limit]),
                scope.scope == "global",
            )

    worker = _DedupReadWorker(
        lambda _: Backend(),
        {},
        None,
        100,
        2 * 1024 * 1024,
        "both",
        DatasetEmbeddingDedup(feature_from="video_embedding", scope="both"),
        set(range(111)),
    )
    queries = [_EpisodeQuery("dataset", i, f"episode-{i}", (ref,)) for i, ref in enumerate(refs)]
    count = worker.prepare(queries)
    assert count == 10
    pages = []
    while page := worker.read():
        pages.append(page)
    assert len(pages) > 1
    assert [query.index for page in pages for query, _ in page] == list(range(10))
    prior = worker._prepared
    worker.prepare(queries[:1])
    assert prior.closed
    assert len(list(_read_prepared_pages(1, lambda _: worker.read()))) == 1
    fail = True
    with pytest.raises(TimeoutError, match="service deadline"):
        worker.prepare(queries)
    assert worker._prepared is None and not worker.vectors


def test_frozen_membership_is_compact_for_dense_sparse_and_unbounded_indices():
    import pickle

    from recipe.govern.stages.converge.dataset_embedding_dedup import _FrozenMembership

    sparse = _FrozenMembership.from_boundaries(
        [n for i in range(30000) for n in (i * 4096, i * 4096 + 1)]
    )
    restored = pickle.loads(pickle.dumps(sparse))
    assert restored.memory_bytes < 1024 * 1024
    assert all(i * 4096 in restored and i * 4096 + 1 not in restored for i in range(30000))
    huge = 2**100
    dense = _FrozenMembership.from_boundaries([0, 500000, huge, huge + 10])
    assert dense.memory_bytes < 1024
    assert 0 in dense and 499999 in dense and huge + 9 in dense
    assert -1 not in dense and 500000 not in dense and huge + 10 not in dense
    assert 0 not in _FrozenMembership.from_boundaries([])


@pytest.mark.parametrize("evidence_only", [False, True])
def test_inline_verification_requires_migration_to_independent_stage(evidence_only):
    with pytest.raises(ConfigurationError, match="embedding_dedup_verification"):
        DatasetEmbeddingDedup(
            feature_from="embedding",
            evidence_only=evidence_only,
            dedup_verification={"enabled": True},
        )
