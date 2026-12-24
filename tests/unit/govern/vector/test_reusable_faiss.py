from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
from tests.unit.govern.stages.operators.test_opensearch_embedding_similarity import episode

from recipe.common.core import ConfigurationError, DataInvariantError, EpisodeTask
from recipe.common.storage import PosixArtifactStore, StorageScope
from recipe.govern.stages.operators.opensearch_embedding_similarity import (
    vector_digest,
    vector_identity,
)
from recipe.govern.stages.operators.video_embedding import (
    VideoEmbeddingOperator,
    compute_algorithm_id,
)
from recipe.govern.vector.reusable_faiss import ReusableFaissVectorStore


def _parameters():
    return {
        "model_id": "embedding-v1",
        "base_url": "https://embedding.invalid",
        "dimension": 2,
        "aggregation": "mean",
        "output_mode": "faiss",
        "streams": ["camera"],
    }


def _fields(index=0, *, angle=0, dataset="file:///dataset"):
    vector = [math.cos(angle), math.sin(angle)]
    fields = {
        "schema_version": 2,
        "video_uri": f"file:///video-{index}.mp4",
        "algorithm_id": compute_algorithm_id(_parameters()),
        "dataset_path": dataset,
        "episode_index": index,
        "feature_key": "camera",
        "model_id": "embedding-v1",
        "model_revision": "embedding-v1",
        "dimension": 2,
        "dedup_status": 0,
        "duplicate_of_episode_index": None,
        "vector_digest": vector_digest(vector, 2),
    }
    fields["vector_id"] = vector_identity(fields)
    return fields, vector


def _store(root: Path):
    return ReusableFaissVectorStore(PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED))


def test_faiss_metadata_rechecks_claim_after_read_before_cas(tmp_path, monkeypatch):
    store = _store(tmp_path)
    fields, vector = _fields()
    store.write(fields, vector)
    before = store.fetch([fields["vector_id"]])[fields["vector_id"]]
    owned = True
    original = store._load_control

    def read(key):
        nonlocal owned
        result = original(key)
        owned = False
        return result

    def guard():
        if not owned:
            raise DataInvariantError("ownership lost")

    store.mutation_guard = guard
    monkeypatch.setattr(store, "_load_control", read)
    with pytest.raises(DataInvariantError, match="ownership lost"):
        store.update_metadata(fields["vector_id"], {"dedup_status": 1})
    monkeypatch.setattr(store, "_load_control", original)
    assert store.fetch([fields["vector_id"]])[fields["vector_id"]] == before


def test_vector_assets_are_run_independent_and_metadata_updates_do_not_replace_vector(tmp_path):
    first = _store(tmp_path)
    fields, vector = _fields()
    first.write(fields, vector)
    vector_id = fields["vector_id"]
    before = first.fetch([vector_id])[vector_id]
    second = _store(tmp_path)
    with second.writing(vector_id):
        second.update_metadata(vector_id, {"dedup_status": 1})
        after = second.confirm_metadata(vector_id, {}, {"dedup_status": 1})
    assert before["vector"] == after["vector"]
    assert before["fields"]["vector_digest"] == after["fields"]["vector_digest"]
    assert second.metrics["write_rpc"] == 0
    assert len(list(second.iter_documents("file:///dataset", [0]))) == 1


def test_backend_identity_uses_the_same_unicode_canonical_json(tmp_path):
    store = _store(tmp_path)
    fields, vector = _fields()
    fields["video_uri"] = "oss://videos/相同视频.mp4"
    fields["vector_id"] = vector_identity(fields)
    store.write(fields, vector)
    assert (
        store.fetch([fields["vector_id"]])[fields["vector_id"]]["fields"]["video_uri"]
        == fields["video_uri"]
    )


def test_health_hit_does_not_create_embedding_backend(tmp_path):
    store = _store(tmp_path)
    fields, vector = _fields()
    store.write(fields, vector)
    operator = VideoEmbeddingOperator(
        **_parameters(),
        reusable_faiss_factory=lambda: store,
        _backend_factory=lambda: pytest.fail("unexpected model load"),
    )
    operator.setup()
    first = episode()
    operator.process(EpisodeTask.from_episodes([first]))
    result = first.metadata["operator_results"]["video_embedding"]
    assert result["algorithm_id"] == fields["algorithm_id"]
    assert result["streams"][0]["reused"] is True
    assert result["streams"][0]["vector_id"] == fields["vector_id"]
    assert store.metrics["write_rpc"] == 1


def test_same_address_and_algorithm_with_other_source_is_a_conflict(tmp_path):
    store = _store(tmp_path)
    fields, vector = _fields()
    store.write(fields, vector)
    operator = VideoEmbeddingOperator(
        **_parameters(),
        reusable_faiss_factory=lambda: store,
        _backend_factory=lambda: pytest.fail("unexpected model load"),
    )
    operator.setup()
    with pytest.raises(DataInvariantError, match="conflicts"):
        operator.process(EpisodeTask.from_episodes([episode(dataset_uri="file:///other")]))


def test_view_name_is_immutable_for_reuse_write_and_metadata_update(tmp_path):
    store = _store(tmp_path)
    fields, vector = _fields()
    store.write(fields, vector)
    before = store.fetch([fields["vector_id"]])
    metrics = dict(store.metrics)
    operator = VideoEmbeddingOperator(
        **{**_parameters(), "streams": ["renamed_camera"]},
        reusable_faiss_factory=lambda: store,
        _backend_factory=lambda: pytest.fail("rename must not initialize a model"),
    )
    operator.setup()
    changed = episode()
    changed.media = {"renamed_camera": changed.media["camera"]}
    with pytest.raises(DataInvariantError, match="identity conflicts"):
        operator.process(EpisodeTask.from_episodes([changed]))
    with pytest.raises(DataInvariantError, match="identity/source conflict"):
        store.write({**fields, "feature_key": "renamed_camera"}, vector)
    with pytest.raises(ConfigurationError, match="protected"):
        store.update_metadata(fields["vector_id"], {"feature_key": "renamed_camera"})
    assert store.fetch([fields["vector_id"]]) == before
    assert store.metrics["write_rpc"] == metrics["write_rpc"]
    assert store.metrics["metadata_rpc"] == metrics["metadata_rpc"]


def test_dataset_search_snapshot_avoids_repeated_reads_and_global_stays_live(tmp_path, monkeypatch):
    pytest.importorskip("faiss")
    from recipe.govern.stages.converge.dataset_embedding_dedup import (
        CandidateScope,
        DedupProjection,
        FaissDedupBackend,
        VectorReference,
    )

    store = _store(tmp_path)
    references = []
    for index in range(20):
        fields, vector = _fields(index, angle=index * 0.01)
        store.write(fields, vector)
        references.append(VectorReference.from_dict(fields))
    backend = FaissDedupBackend(store)
    scope = CandidateScope("dataset", "file:///dataset", 0)
    expected = backend.search(references[0], scope=scope, minimum_similarity=-1, limit=2)
    reads = []
    original = store.store.read_control_record

    def read(location):
        reads.append(location.uri)
        return original(location)

    monkeypatch.setattr(store.store, "read_control_record", read)
    for _ in range(20):
        result = backend.search(references[0], scope=scope, minimum_similarity=-1, limit=2)
        assert result == expected
    # Only the current query vector is revalidated; the candidate set is frozen once.
    assert len(reads) == 20
    assert all(f"metadata/{references[0].vector_id}.json" in uri for uri in reads)

    other = _store(tmp_path)
    other.update_metadata(references[1].vector_id, {"dedup_status": 1})
    kwargs = {"algorithm_id": fields["algorithm_id"], "feature_key": "camera", "limit": 20}
    assert [hit["id"] for hit in store.search([1.0, 0.0], final_only=True, **kwargs)] == [
        references[1].vector_id
    ]
    other.update_metadata(references[1].vector_id, {"dedup_status": 0})
    assert store.search([1.0, 0.0], final_only=True, **kwargs) == []

    new_fields, new_vector = _fields(20, angle=0.001)
    other.write(new_fields, new_vector)
    assert backend.search(references[0], scope=scope, minimum_similarity=-1, limit=2) == expected
    backend.publish((DedupProjection(references[0], True, None),))
    refreshed = backend.search(references[0], scope=scope, minimum_similarity=-1, limit=2)
    assert refreshed.candidates[0].reference.episode_index == 20


def test_local_only_store_is_not_valid_cross_worker_vector_storage(tmp_path):
    with pytest.raises(ConfigurationError, match="shared durable"):
        ReusableFaissVectorStore(PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL))


@pytest.mark.parametrize(
    "updates",
    [
        {"dedup_status": True},
        {"dedup_status": 2},
        {"dedup_status": 1, "duplicate_of_episode_index": 0},
    ],
)
def test_invalid_reference_eligibility_is_rejected(tmp_path, updates):
    store = _store(tmp_path)
    fields, vector = _fields()
    store.write(fields, vector)
    with pytest.raises(DataInvariantError):
        store.update_metadata(fields["vector_id"], updates)


def test_actual_faiss_queries_latest_metadata_and_preserves_zero_representative(tmp_path):
    pytest.importorskip("faiss")
    store = _store(tmp_path)
    first, vector = _fields(0)
    second, _ = _fields(1, angle=0.2)
    store.write(first, vector)
    store.write(second, [math.cos(0.2), math.sin(0.2)])
    store.update_metadata(second["vector_id"], {"duplicate_of_episode_index": 0})
    assert (
        store.fetch([second["vector_id"]])[second["vector_id"]]["fields"][
            "duplicate_of_episode_index"
        ]
        == 0
    )
    kwargs = {"algorithm_id": first["algorithm_id"], "feature_key": "camera", "limit": 2}
    assert store.search(vector, final_only=True, **kwargs) == []
    store.update_metadata(first["vector_id"], {"dedup_status": 1})
    hits = store.search(vector, final_only=True, **kwargs)
    assert len(hits) == 1 and hits[0]["id"] == first["vector_id"]
    store.update_metadata(first["vector_id"], {"dedup_status": 0})
    assert store.search(vector, final_only=True, **kwargs) == []


@pytest.mark.parametrize("interrupted", ["buckets", "metadata"])
def test_committed_blob_recovers_without_second_inference(tmp_path, monkeypatch, interrupted):
    store = _store(tmp_path)
    original = store.store.write_control_record
    failed = False

    def interrupt(target, payload, **kwargs):
        nonlocal failed
        if not failed and f"/{interrupted}/" in target.uri:
            failed = True
            raise TimeoutError("interrupted after immutable vector publication")
        return original(target, payload, **kwargs)

    monkeypatch.setattr(store.store, "write_control_record", interrupt)
    model_calls = []

    def backend():
        model_calls.append(True)
        return lambda frames: []

    first = VideoEmbeddingOperator(
        **_parameters(), reusable_faiss_factory=lambda: store, _backend_factory=backend
    )
    monkeypatch.setattr(
        first,
        "_embed_stream",
        lambda ep, stream: {"stream": stream, "success": True, "embedding": [1.0, 0.0]},
    )
    first.setup()
    with pytest.raises(TimeoutError, match="immutable vector"):
        first.process(EpisodeTask.from_episodes([episode()]))
    assert failed and len(model_calls) == 1
    recovered_store = _store(tmp_path)
    recovered = VideoEmbeddingOperator(
        **_parameters(),
        reusable_faiss_factory=lambda: recovered_store,
        _backend_factory=lambda: pytest.fail("partial committed vector caused another inference"),
    )
    recovered.setup()
    ep = episode()
    recovered.process(EpisodeTask.from_episodes([ep]))
    result = ep.metadata["operator_results"]["video_embedding"]["streams"][0]
    assert result["reused"] and recovered_store.metrics["write_rpc"] == 0
    assert len(list(recovered_store.iter_documents("file:///dataset", [0]))) == 1


@pytest.fixture
def projected_vectors(tmp_path):
    store = _store(tmp_path)
    fields, vector = _fields()
    store.write(fields, vector)
    definitions = {
        "is_ego": {"type": "bool", "metadata_key": "ego", "missing": None},
        "meta_robot": {"type": "STRING[]", "metadata_key": "robots", "missing": []},
        "meta_quality": {
            "type": "DOUBLE",
            "stage_name": "quality",
            "attribute": "score",
            "missing": None,
        },
    }
    operator = VideoEmbeddingOperator(
        **_parameters(),
        metadata_fields=definitions,
        reusable_faiss_factory=lambda: store,
        _backend_factory=lambda: pytest.fail("healthy metadata update loaded model"),
    )
    operator.setup()

    def project(task_names, ego, robot, quality):
        ep = episode()
        ep.ref = replace(ep.ref, task_names=task_names)
        ep.metadata.update({"ego": ego, "robots": [robot]})
        ep.record_attribute("score", quality, stage_name="quality")
        operator.process(EpisodeTask.from_episodes([ep]))

    project(("pick",), True, "robot-a", 0.75)
    return store, fields, vector, project


def test_faiss_metadata_projection_is_independent_and_healthy_updates_are_vector_free(
    projected_vectors,
):
    store, fields, vector, project = projected_vectors
    first = store.fetch([fields["vector_id"]])[fields["vector_id"]]["fields"]
    assert first["task_names"] == ["pick"] and first["is_ego"] is True
    assert first["meta_robot"] == ["robot-a"] and first["meta_quality"] == 0.75
    project((), False, "robot-b", 0.25)
    doc = store.fetch([fields["vector_id"]])[fields["vector_id"]]
    assert doc["fields"]["task_names"] == [] and doc["fields"]["is_ego"] is False
    assert doc["fields"]["meta_robot"] == ["robot-b"] and doc["fields"]["meta_quality"] == 0.25
    assert doc["vector"] == vector and store.metrics["write_rpc"] == 1


def test_faiss_search_filters_use_latest_projected_metadata(projected_vectors):
    pytest.importorskip("faiss")
    store, fields, vector, project = projected_vectors
    kwargs = {"algorithm_id": fields["algorithm_id"], "feature_key": "camera", "limit": 2}
    assert (
        len(
            store.search(
                vector,
                query_filter={"field": "task_names", "op": "contains_any", "value": ["pick"]},
                **kwargs,
            )
        )
        == 1
    )
    assert (
        len(
            store.search(
                vector,
                query_filter={
                    "all": [
                        {"field": "is_ego", "op": "eq", "value": True},
                        {"field": "meta_robot", "op": "contains_any", "value": ["robot-a"]},
                        {"field": "meta_quality", "op": "gt", "value": 0.5},
                    ]
                },
                **kwargs,
            )
        )
        == 1
    )
    project((), False, "robot-b", 0.25)
    assert (
        store.search(
            vector,
            query_filter={"field": "task_names", "op": "contains_any", "value": ["pick"]},
            **kwargs,
        )
        == []
    )


@pytest.mark.parametrize(
    "definition",
    [
        {"type": "STRING", "metadata_key": "robot"},
        {"type": "BYTES", "metadata_key": "robot", "missing": None},
        {
            "type": "STRING",
            "metadata_key": "robot",
            "stage_name": "other",
            "attribute": "robot",
            "missing": None,
        },
    ],
)
def test_faiss_projection_configuration_fails_before_initialization(definition):
    with pytest.raises(ConfigurationError):
        VideoEmbeddingOperator(
            **_parameters(),
            metadata_fields={"meta_robot": definition},
            reusable_faiss_factory=lambda: pytest.fail("configuration initialized Store"),
        )
