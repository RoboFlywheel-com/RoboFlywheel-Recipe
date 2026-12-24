"""Candidate envelopes and ordinary Episode verification preserve direct evidence."""

from __future__ import annotations

import json
from typing import Any

import pytest

from recipe.common.core import Episode, EpisodeRef, SourceRef
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.tasks import EpisodeTask
from recipe.govern.stages.converge.dataset_embedding_dedup import (
    CandidateBatch,
    DatasetEmbeddingDedup,
    VectorCandidate,
    VectorReference,
)
from recipe.govern.stages.operators.embedding_dedup_verification import (
    EmbeddingDedupVerificationOperator,
)


class Producer:
    name = "vector_producer"
    base_url = "https://example.invalid/embedding"
    api_key_env = "EMBEDDING_API_KEY"
    dimension = 512
    model_id = "qwen3-vl-embedding"
    image_size = 224
    timeout = 30
    max_retries = 2
    inference_batch_size = 8

    def vector_configuration(self) -> dict[str, Any]:
        return {"output_mode": "opensearch", "streams": None}


class Verifier:
    def __init__(self, results: dict[str, Any]) -> None:
        self.results = results
        self.calls: list[str] = []
        self.closed = False

    def __call__(self, query: VectorReference, candidate: VectorReference) -> str:
        self.calls.append(candidate.vector_id)
        result = self.results[candidate.vector_id]
        if isinstance(result, BaseException):
            raise result
        return str(result)

    def close(self) -> None:
        self.closed = True


def make_input(
    candidates: list[tuple[str, int, float, str]],
    *,
    enabled: bool = True,
    upper_threshold: float | None = 0.998,
    complete: bool = True,
    top_k: int = 10,
    scope: str = "both",
) -> tuple[EmbeddingDedupVerificationOperator, Episode, DatasetEmbeddingDedup]:
    producer = DatasetEmbeddingDedup(
        feature_from="pipeline.0.video_embedding",
        evidence_only=True,
        result_mode="candidates",
        scope=scope,
        dataset_similarity_threshold=0.993,
        global_similarity_threshold=0.993,
        top_k=top_k,
    )
    producer.name = "cv1"  # type: ignore[attr-defined]
    producer.bind_pipeline_inputs({producer.feature_from: Producer()})
    episode = Episode(
        ref=EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot",
                dataset_uri="file:///dataset-a",
                episode_key="50",
                source_order=50,
            )
        )
    )
    reference = VectorReference(
        "query", "file:///dataset-a/video-50.mp4", "algorithm", "file:///dataset-a", 50, "main"
    )
    references = [reference]
    if any(feature != "main" for _, _, _, feature in candidates):
        references.append(
            VectorReference(
                "query-side",
                "file:///dataset-a/side-50.mp4",
                "algorithm",
                "file:///dataset-a",
                50,
                "side",
            )
        )
    observations: dict[str, dict[Any, Any]] = {"dataset": {}, "global": {}}
    for n, (dataset, index, score, feature) in enumerate(candidates):
        name = "dataset" if dataset == "a" else "global"
        query_id = "query" if feature == "main" else "query-side"
        hit = {
            "dataset_path": f"file:///dataset-{dataset}",
            "episode_index": index,
            "similarity": score,
            "query_feature_key": feature,
            "feature_key": feature,
            "vector_id": f"candidate-{n}",
            "_query_vector_id": query_id,
            "_video_uri": f"file:///dataset-{dataset}/video-{index}-{feature}.mp4",
        }
        observations[name][n] = hit
    nodes = producer._adjudicate(
        references, observations, {"dataset": complete, "global": complete}, set()
    )
    decision = producer._decision("dataset-id", 50, episode.episode_uid, references, nodes, None)
    for name, value in decision.outputs.attributes:
        episode.record_attribute(name, value, stage_name="cv1")
    operator = EmbeddingDedupVerificationOperator(
        candidates_from="pipeline.1.dataset_embedding_dedup",
        dedup_verification={"enabled": enabled, "upper_threshold": upper_threshold},
        source_stores_factory=lambda: None,
    )
    operator.bind_pipeline_inputs({operator.candidates_from: producer})
    return operator, episode, producer


def payload(episode: Episode) -> dict[str, Any]:
    return json.loads(next(a.value for a in episode.attributes if a.name == "dedup_result_json"))


def test_candidate_mode_has_no_media_and_keeps_full_prepublication_evidence() -> None:
    operator, episode, _ = make_input([("a", n, 0.997 - n * 0.0001, "main") for n in range(12)])
    raw = json.loads(episode.attributes[0].value)
    assert len(raw["observations"]["dataset"]) == 12
    verifier = Verifier(
        {f"candidate-{n}": "confirmed" if n == 11 else "rejected" for n in range(12)}
    )
    operator._verifier = verifier
    operator.process_episode(episode)
    result = payload(episode)
    assert result["result_schema_version"] == 4
    assert len(result["dataset"]["matches"]) == 10
    assert result["dataset"]["representative"]["vector_id"] == "candidate-11"
    assert result["dataset"]["representative"] in result["dataset"]["matches"]
    assert verifier.calls == [f"candidate-{n}" for n in range(12)]
    assert result["dataset"]["max_similarity"] == 0.997
    assert all(not key.startswith("_") for hit in result["dataset"]["matches"] for key in hit)


def test_multiview_high_reject_does_not_hide_lower_confirm() -> None:
    operator, episode, _ = make_input(
        [("a", 1, 0.997, "main"), ("a", 1, 0.996, "side"), ("a", 2, 0.995, "main")]
    )
    verifier = Verifier({"candidate-0": "rejected", "candidate-1": "confirmed"})
    operator._verifier = verifier
    operator.process_episode(episode)
    result = payload(episode)["dataset"]
    assert result["representative"]["feature_key"] == "side"
    assert verifier.calls == ["candidate-0", "candidate-1"]
    assert len(result["matches"]) == 2
    assert result["matches"][1]["verification"] == "skipped"


@pytest.mark.parametrize("complete", [True, False])
def test_only_complete_negative_can_mean_unique(complete: bool) -> None:
    operator, episode, _ = make_input([("a", 1, 0.997, "main")], complete=complete)
    operator._verifier = Verifier({"candidate-0": "rejected"})
    operator.process_episode(episode)
    assert payload(episode)["dataset"]["decision"] == ("keep" if complete else "undetermined")
    assert payload(episode)["dataset"]["verification"] == "exhausted"


def test_transient_error_does_not_poison_other_scope() -> None:
    operator, episode, _ = make_input([("a", 1, 0.997, "main"), ("b", 2, 0.996, "main")])
    operator._verifier = Verifier({"candidate-0": TimeoutError(), "candidate-1": "confirmed"})
    operator.process_episode(episode)
    result = payload(episode)
    assert result["dataset"]["decision"] == "undetermined"
    assert result["dataset"]["verification"] == "error"
    assert result["global"]["verification"] == "confirmed"
    assert next(a.value for a in episode.attributes if a.name == "duplicate_state") == "global"


@pytest.mark.parametrize(
    "error",
    [
        ConfigurationError("bad credentials"),
        DataInvariantError("bad identity"),
        KeyboardInterrupt(),
    ],
)
def test_fatal_errors_propagate_and_task_always_releases_media(error: BaseException) -> None:
    operator, episode, _ = make_input([("a", 1, 0.997, "main")])
    verifier = Verifier({"candidate-0": error})
    operator._verifier = verifier
    with pytest.raises(type(error)):
        operator.process(EpisodeTask.from_episodes([episode]))
    assert verifier.closed
    assert operator._verifier is None


def test_inclusive_upper_threshold_needs_no_model_or_media() -> None:
    operator, episode, _ = make_input([("a", 1, 0.998, "main")])
    operator.process_episode(episode)
    assert operator._verifier is None
    assert payload(episode)["dataset"]["verification"] == "above_upper"
    assert payload(episode)["dataset"]["matches"][0]["verification"] == "skipped"


def test_no_upper_threshold_verifies_even_exact_similarity() -> None:
    operator, episode, _ = make_input([("a", 1, 1.0, "main")], upper_threshold=None)
    verifier = Verifier({"candidate-0": "rejected"})
    operator._verifier = verifier
    operator.process_episode(episode)
    assert verifier.calls == ["candidate-0"]
    assert payload(episode)["dataset"]["verification"] == "exhausted"


def test_disabled_verification_has_no_model_or_media() -> None:
    operator, episode, _ = make_input([("a", 1, 0.997, "main")], enabled=False)
    operator.process_episode(episode)
    assert operator._verifier is None
    assert payload(episode)["dataset"]["verification"] == "disabled"
    assert payload(episode)["dataset"]["decision"] == "drop"


@pytest.mark.parametrize(
    "field,value",
    [
        ("episode_uid", "another"),
        ("configuration_id", "another"),
        ("schema_version", True),
        ("source_order", 49),
    ],
)
def test_input_identity_cannot_be_rebound(field: str, value: Any) -> None:
    from dataclasses import replace

    operator, episode, _ = make_input([])
    raw = json.loads(episode.attributes[0].value)
    raw[field] = value
    episode.attributes[0] = replace(episode.attributes[0], value=json.dumps(raw))
    with pytest.raises(DataInvariantError, match="frozen input contract"):
        operator.process_episode(episode)


def test_dataset_direction_uses_source_order_without_retained_eligibility() -> None:
    operator, episode, producer = make_input([("a", 1, 0.997, "main"), ("a", 60, 0.999, "main")])
    raw = json.loads(episode.attributes[0].value)
    assert [h["episode_index"] for h in raw["observations"]["dataset"]] == [1]
    assert raw["max_similarity"]["dataset"] == 0.999
    assert producer._adjudicate(
        [VectorReference("q", "file:///q", "a", "file:///dataset-a", 50, "main")],
        {"dataset": {1: raw["observations"]["dataset"][0]}, "global": {}},
        {"dataset": True},
        set(),
    )["dataset"]["matches"]  # no kept representatives are required
    operator._verifier = Verifier({"candidate-0": "confirmed"})
    operator.process_episode(episode)
    assert payload(episode)["dataset"]["max_similarity"] == 0.999
    assert payload(episode)["dataset"]["representative"]["episode_index"] == 1


def test_candidate_envelope_ignores_worker_backend_resolution_mutation() -> None:
    operator, episode, producer = make_input([])
    frozen = producer.candidates_configuration_id()
    producer._configuration["algorithm_id"] = "worker-resolved"
    assert producer.candidates_configuration_id() == frozen
    operator.process_episode(episode)


def test_old_inline_production_configuration_has_explicit_migration_error() -> None:
    with pytest.raises(ConfigurationError, match="separate"):
        DatasetEmbeddingDedup(
            feature_from="pipeline.0.video_embedding", dedup_verification={"enabled": True}
        )


def test_candidate_collection_retains_distinct_comparable_views() -> None:
    operator, episode, producer = make_input([("a", 1, 0.997, "main"), ("a", 1, 0.996, "side")])
    raw = json.loads(episode.attributes[0].value)
    refs = [VectorReference.from_dict(v) for v in raw["references"]]
    candidates = [
        VectorReference(
            f"v-{n}", f"file:///v-{n}", "algorithm", "file:///dataset-a", 1, r.feature_key
        )
        for n, r in enumerate(refs)
    ]
    reports = [
        CandidateBatch((VectorCandidate(c, 0.997 - n * 0.001),), True)
        for n, c in enumerate(candidates)
    ]
    observations, complete = producer._collect_candidates(
        refs, reports, lambda *_: None, {1, 50}, 200, None
    )
    assert len(observations["dataset"]) == 2
    assert complete["dataset"]
    assert operator._verifier is None


@pytest.mark.parametrize("scope", ["dataset", "global", "both"])
def test_empty_candidates_publish_existing_unknown_or_unique_scope_contract(scope: str) -> None:
    operator, episode, _ = make_input([], scope=scope)
    operator.process_episode(episode)
    result = payload(episode)
    assert result["enabled_scopes"] == (["dataset", "global"] if scope == "both" else [scope])
    for name in ("dataset", "global"):
        enabled = scope == "both" or name == scope
        assert result[name]["decision"] == ("keep" if enabled else "undetermined")
        assert result[name]["verification"] == ("no_candidates" if enabled else "disabled")
        assert result[name]["max_similarity"] is None
    assert operator._verifier is None


def test_positive_evidence_can_survive_incomplete_retrieval() -> None:
    operator, episode, _ = make_input([("a", 1, 0.997, "main")], complete=False)
    operator._verifier = Verifier({"candidate-0": "confirmed"})
    operator.process_episode(episode)
    result = payload(episode)["dataset"]
    assert result["decision"] == "drop"
    assert result["retrieval_complete"] is False
    assert result["verification"] == "confirmed"


def test_successful_task_releases_media_at_existing_task_boundary() -> None:
    operator, episode, _ = make_input([("a", 1, 0.997, "main")])
    verifier = Verifier({"candidate-0": "confirmed"})
    operator._verifier = verifier
    output = operator.process(EpisodeTask.from_episodes([episode]))
    assert output.episodes[0].is_active
    assert verifier.closed
    assert operator._verifier is None
    assert payload(episode)["dataset"]["verification"] == "confirmed"


def test_lower_threshold_excludes_unqualified_candidates_from_model_calls() -> None:
    operator, episode, _ = make_input([("a", 1, 0.992, "main")])
    operator.process_episode(episode)
    assert operator._verifier is None
    result = payload(episode)["dataset"]
    assert result["max_similarity"] == 0.992
    assert result["matches"] == []
    assert result["verification"] == "no_candidates"


def test_source_order_direction_does_not_assume_numeric_index_order() -> None:
    _, _, producer = make_input([])
    producer._candidate_orders = {50: 2, 100: 1, 1: 3}
    ref = VectorReference("query", "file:///query", "algorithm", "file:///dataset-a", 50, "main")
    raw = {"dataset": {}, "global": {}}
    for index, similarity in ((100, 0.996), (1, 0.997)):
        raw["dataset"][index] = {
            "dataset_path": "file:///dataset-a",
            "episode_index": index,
            "similarity": similarity,
            "query_feature_key": "main",
            "feature_key": "main",
            "vector_id": str(index),
            "_query_vector_id": "query",
            "_video_uri": f"file:///{index}",
        }
    nodes = producer._adjudicate([ref], raw, {"dataset": True}, set())
    assert [hit["episode_index"] for hit in nodes["dataset"]["matches"]] == [100]
    assert nodes["dataset"]["matches"][0]["_candidate_source_order"] == 1
    assert nodes["dataset"]["max_similarity"] == 0.997


@pytest.mark.parametrize(
    "field,value",
    [
        ("_candidate_source_order", 51),
        ("query_feature_key", "other"),
        ("similarity", float("nan")),
        ("dataset_path", "file:///dataset-b"),
    ],
)
def test_candidate_match_validation_precedes_media_access(field: str, value: Any) -> None:
    from dataclasses import replace

    operator, episode, _ = make_input([("a", 1, 0.997, "main")])
    raw = json.loads(episode.attributes[0].value)
    raw["observations"]["dataset"][0][field] = value
    episode.attributes[0] = replace(episode.attributes[0], value=json.dumps(raw))
    with pytest.raises(DataInvariantError):
        operator.process_episode(episode)
    assert operator._verifier is None


def test_truncated_numeric_index_prefix_cannot_prove_source_order_coverage() -> None:
    _, episode, producer = make_input([], scope="dataset", top_k=1)
    producer._candidate_orders = {50: 1, 1: 2, 100: 0}
    query = VectorReference(
        "query", "file:///query.mp4", "algorithm", "file:///dataset-a", 50, "main"
    )
    later = VectorReference(
        "later", "file:///later.mp4", "algorithm", "file:///dataset-a", 1, "main"
    )
    # The higher score belongs to a later source Episode. The earlier source
    # Episode (index=100) is hidden beyond the ANN ceiling of one candidate.
    truncated = CandidateBatch((VectorCandidate(later, 0.997),), False)
    calls = []

    def query_prefix(reference, limit, scope, earlier):
        calls.append(earlier)
        assert not earlier, "numeric prefix cannot prove source-order coverage"
        return truncated

    observations, complete = producer._collect_candidates(
        [query], [truncated], query_prefix, {1, 50, 100}, 1, None
    )
    nodes = producer._adjudicate([query], observations, complete, set())
    assert nodes["dataset"]["matches"] == []
    assert nodes["dataset"]["retrieval_complete"] is False
    assert nodes["dataset"]["max_similarity"] == 0.997
    assert calls == []


@pytest.mark.parametrize("ego", ["flag", "mano", "observed_wrist"])
def test_ego_does_not_invoke_action_or_spatial_on_direct_hit(ego: str) -> None:
    operator, episode, _ = make_input([("a", 1, 1.0, "main")])
    schema: dict[str, Any] = {"arm_joint": [{"action": [{}]}]}
    if ego == "mano":
        schema["mano"] = [{"observation": [{}]}]
    if ego == "observed_wrist":
        schema = {"ee_pose": [{"observation": [{}]}]}
    episode.metadata["dataset_operator_results"] = {
        "dataset_semantic_parsing": schema,
        "dataset_format_validation": {"is_ego": ego == "flag"},
    }
    operator.process_episode(episode)
    scope = payload(episode)["dataset"]
    assert scope["verification"] == "above_upper"
    assert "action_evidence" not in scope["matches"][0]
    assert operator._verifier is None


def test_robot_verifier_binds_rows_and_gripper_and_reuses_the_query(tmp_path: Any) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.storage import (
        PosixArtifactStore,
        StorageScope,
        StoreSet,
        TransferBudget,
        TransferStorageProfile,
    )
    from recipe.govern.stages.operators.embedding_dedup_verification import _ActionVerifier

    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    info = dict(
        codebase_version="v2.1",
        total_episodes=6,
        chunks_size=1000,
        fps=10,
        data_path="data/{episode_index}.parquet",
        video_path="video/{video_key}/{episode_index}.mp4",
        features={
            "action": {"shape": [3], "dtype": "float32"},
            "main": {"dtype": "video", "shape": [64, 64, 3]},
        },
    )
    schema = {
        k: [
            dict(
                side="left",
                action=[dict(data=[dict(col_name="action", shape=[3], col_arr_idx=idx)])],
            )
        ]
        for k, idx in [("arm_joint", [0, 2]), ("gripper", [2, 3])]
    }
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    motion = [[i * 0.01, i * 0.02, i % 2] for i in range(300)]
    for i, vals in enumerate(
        (motion, motion[23:123], [[a, b, 1 - c] for a, b, c in motion], motion, motion, motion)
    ):
        pq.write_table(
            pa.table(
                {
                    "action": pa.array(vals, type=pa.list_(pa.float32())),
                    "timestamp": [j / (8 if i == 4 else 10) for j in range(len(vals))],
                    "episode_index": [99 if i == 3 else i] * len(vals),
                }
            ),
            tmp_path / f"data/{i}.parquet",
        )

    def ref(i: int) -> VectorReference:
        return VectorReference(
            str(i),
            (tmp_path / f"video/main/{i}.mp4").as_uri(),
            "algorithm",
            tmp_path.as_uri(),
            i,
            "main",
        )

    stores = StoreSet(
        {"source": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)},
        transfer_budget=TransferBudget(TransferStorageProfile()),
    )
    try:
        verifier = _ActionVerifier(
            stores.source_set, dict(min_match_seconds=10, min_match_fraction=0.5)
        )
        assert verifier.compare(ref(5), ref(0), schema)["match"] == "whole"
        (tmp_path / "data/5.parquet").unlink()
        assert verifier.compare(ref(5), ref(1), schema) == dict(
            match="segment", start=2.3, offset=-2.3, duration=5.0
        )
        assert verifier.compare(ref(5), ref(2), schema)["match"] == "different"
        for index in (3, 4):
            assert verifier.compare(ref(5), ref(index), schema)["match"] == "fallback"
        other = VectorReference(
            "cross", "file:///other/0.mp4", "algorithm", "file:///other", 0, "main"
        )
        assert verifier.compare(ref(5), other, schema) == dict(
            match="fallback", reason="unknown_conventions"
        )
    finally:
        stores.close()


@pytest.mark.parametrize("sim", [True, False])
def test_robot_no_direct_acceptance_even_at_one(sim: bool, monkeypatch: Any) -> None:
    from recipe.govern.stages.operators import embedding_dedup_verification as mod

    operator, episode, _ = make_input([("a", 1, 1.0, "main"), ("b", 1, 1.0, "main")])
    episode.metadata["dataset_operator_results"] = {
        "dataset_format_validation": {"is_simulation": sim},
        "dataset_semantic_parsing": {} if sim else {"arm_joint": [{"action": [{}]}]},
    }
    monkeypatch.setattr(
        mod._EmbeddingSequenceVerifier,
        "verify_robot",
        lambda *args: ("rejected", {"match": "different"}),
    )
    operator.process_episode(episode)
    result = payload(episode)
    for key in ("dataset", "global"):
        assert result[key]["decision"] == "keep"
        assert result[key]["matches"][0]["action_evidence"]["match"] == "different"
