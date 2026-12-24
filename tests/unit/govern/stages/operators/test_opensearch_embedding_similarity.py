from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import re
from copy import deepcopy
from dataclasses import replace
from typing import Any
from urllib.error import HTTPError

import pytest
from tests.deployment_fixtures import deployment_document

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.registry import ComponentKind
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.deployment.configuration import DeploymentProfile
from recipe.deployment.profiles import OpenSearchProfile
from recipe.govern.pipeline.multipass.episode_state import (
    capture_episode_baseline,
    capture_episode_state,
    restore_episode_state,
)
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators.opensearch_embedding_similarity import (
    IncompleteRetrievalError,
    OpenSearchEmbeddingSimilarityOperator,
    OpenSearchVectorClient,
    bounded_topk,
    compact_json,
    compile_query_filter,
    vector_digest,
    vector_identity,
)
from recipe.govern.stages.operators.video_embedding import VideoEmbeddingOperator

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def profile(**kwargs: Any) -> OpenSearchProfile:
    kwargs.setdefault("visibility_timeout", 0.01)
    kwargs.setdefault("visibility_poll_seconds", 0.001)
    return OpenSearchProfile(
        binding_id="videos",
        endpoint="https://test.invalid",
        instance_id="ha-test",
        table_name="videos",
        service_generation="generation-1",
        model_revision="immutable-sha",
        dimension=2,
        reference_set={"ref": "oss://references/sealed.json", "sha256": "a" * 64, "epoch": 7},
        **kwargs,
    )


def episode(key: str = "0", dataset_uri: str = "file:///dataset") -> Episode:
    return Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri=dataset_uri,
                episode_key=key,
                source_order=int(key),
                data_path=f"data/{key}.parquet",
                data_version="v1",
            )
        ),
        media={
            "camera": EpisodeMedia(
                source_ref=ArtifactRef(
                    location=StorageLocation(
                        uri=f"file:///video-{key}.mp4",
                        backend=StorageBackend.POSIX,
                        scope=StorageScope.NODE_LOCAL,
                        role=StorageRole.ARTIFACT,
                    ),
                    kind="media",
                    size_bytes=1,
                    version="frozen-v1",
                    state=ArtifactState.PRESENT_UNVERIFIED,
                )
            )
        },
    )


class Control:
    def __init__(self) -> None:
        self.query_permits = 0

    def acquire_query(self) -> None:
        self.query_permits += 1


class Response(io.BytesIO):
    status = 200


class Service:
    """Development-side protocol double, never evidence of real service acceptance."""

    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, Any]] = []
        self.hits: list[dict[str, Any]] = []
        self.errors: list[Exception] = []
        self.fetch_reverse = True
        self.update_response = b""
        self.write_error_after_accept: Exception | None = None
        self.delay_writes = False
        self.pending_updates: dict[str, dict[str, Any]] = {}
        self.query_fields: dict[str, dict[str, Any]] = {}
        self.fetch_decimal_places: int | None = None

    def __call__(self, request: Any, **kwargs: Any) -> Response:
        assert kwargs["timeout"] > 0
        if self.errors:
            raise self.errors.pop(0)
        body = json.loads(request.data)
        self.requests.append((request.full_url, body))
        if request.full_url.endswith("/fetch"):
            items = [deepcopy(self.docs[key]) for key in body["ids"] if key in self.docs]
            if self.fetch_decimal_places is not None:
                factor = 10**self.fetch_decimal_places
                for item in items:
                    item["vector"] = [math.trunc(v * factor) / factor for v in item["vector"]]
            if self.fetch_reverse:
                items.reverse()
        elif request.full_url.endswith("/query"):
            assert body["includeVector"] is False
            assert "scoreThreshold" not in body
            if body["filter"].startswith("vector_id="):
                key = json.loads(
                    re.match(r'vector_id=("(?:\\.|[^"\\])*")', body["filter"]).group(1)
                )
                fields = self.query_fields.get(key, self.docs.get(key, {}).get("fields", {}))
                items = (
                    []
                    if key not in self.docs
                    or not _matches_self_filter(body["filter"], dict(fields, vector_id=key))
                    else [{"id": key, "score": 1.0, "fields": fields}]
                )
            else:
                items = deepcopy(self.hits[: body["topK"]])
        else:
            assert request.full_url.endswith("/update/ha-test_videos/actions/bulk")
            assert request.get_header("X-opensearch-swift-pk-field") == "vector_id"
            if self.update_response:
                return Response(self.update_response)
            for action in body:
                fields = deepcopy(action["fields"])
                key = fields.pop("vector_id")
                target = self.pending_updates if self.delay_writes else self.docs
                if action["cmd"] == "update_field":
                    target[key] = deepcopy(self.docs[key])
                    target[key]["fields"].update(fields)
                else:
                    vector = fields.pop("vector")
                    target[key] = {"id": key, "vector": vector, "fields": fields}
            if self.write_error_after_accept is not None:
                error, self.write_error_after_accept = self.write_error_after_accept, None
                raise error
            return Response(self.update_response)
        return Response(compact_json({"result": items, "totalCount": len(items)}).encode())


def _matches_self_filter(expression, fields):
    for field, op, raw in re.findall(
        r'([a-z_][a-z_0-9]*)(!=|<=|>=|=|<|>)("(?:\\.|[^"\\])*"|[-+0-9.eE]+)', expression
    ):
        wanted, value = json.loads(raw), fields.get(field)
        if isinstance(value, list) and wanted not in value:
            return False
        if isinstance(value, list):
            continue
        if (
            op == "="
            and value != wanted
            or op == "!="
            and value == wanted
            or op in {"<", ">", "<=", ">="}
            and (
                value is None
                or not {
                    "<": value < wanted,
                    ">": value > wanted,
                    "<=": value <= wanted,
                    ">=": value >= wanted,
                }[op]
            )
        ):
            return False
    return True


class Factory:
    def __init__(self, binding: OpenSearchProfile | None = None) -> None:
        self.profile = binding or profile()
        self.service, self.control = Service(), Control()
        self.datasets = {
            "file:///dataset": {
                "dataset_id": "dataset_A",
                "source_version": "source_A",
                "plan_ref": "dataset-task-plan:abc",
            }
        }
        self.client = OpenSearchVectorClient(
            self.profile,
            username="user",
            password="secret",
            datasets=self.datasets,
            control=self.control,
            _opener=self.service,
            _sleep=lambda seconds: None,
        )

    def __call__(self) -> OpenSearchVectorClient:
        return self.client


def embed(
    factory: Factory,
    ep: Episode,
    monkeypatch: pytest.MonkeyPatch,
    streams: list[str] | None = None,
    *,
    vector: list[float] | None = None,
) -> VideoEmbeddingOperator:
    op = VideoEmbeddingOperator(
        model_id="embedding-v1",
        base_url="https://embedding.invalid",
        streams=streams or ["camera"],
        output_mode="opensearch",
        opensearch_client_factory=factory,
        _backend_factory=lambda: lambda frames: [],
    )
    op.setup()
    monkeypatch.setattr(
        op,
        "_embed_stream",
        lambda ep, stream: {
            "stream": stream,
            "success": True,
            "embedding": [1.0, 0.0] if vector is None else vector,
            "total_frames": 2,
            "sampled_frame_indices": [0],
            "sampled_frame_count": 1,
        },
    )
    op.process(EpisodeTask.from_episodes([ep]))
    return op


def hit(
    factory: Factory,
    ep: Episode,
    *,
    uid: str = "ep_neighbor",
    score: float = 0.987654321234,
    dataset_id: str = "dataset_history",
    version: str = "old",
    stream: str = "camera",
    epoch: int = 3,
) -> dict[str, Any]:
    result = ep.metadata["operator_results"]["video_embedding"]
    fields = {
        "schema_version": 2,
        "video_uri": f"file:///{dataset_id}/{uid}/{version}.mp4",
        "dataset_path": ep.source_ref.dataset_uri
        if dataset_id == "dataset_A"
        else f"file:///{dataset_id}",
        "episode_index": int(hashlib.sha256(uid.encode()).hexdigest()[:6], 16) + 1,
        "algorithm_id": result["algorithm_id"],
        "feature_key": stream,
        "model_id": "embedding-v1",
        "model_revision": factory.profile.model_revision,
        "dimension": factory.profile.dimension,
        "dedup_status": int(epoch > 0),
        "duplicate_of_episode_index": None,
        "vector_digest": result["streams"][0]["vector_digest"],
    }
    return {"id": vector_identity(fields), "score": score, "fields": fields}


def query(
    factory: Factory, ep: Episode, *, scope: str = "global", **kwargs: Any
) -> OpenSearchEmbeddingSimilarityOperator:
    op = OpenSearchEmbeddingSimilarityOperator(
        scope=scope,
        feature_from="video_embedding",
        top_k=kwargs.pop("top_k", 2),
        opensearch_client_factory=factory,
        **kwargs,
    )
    op.name = scope + "_similarity"
    op.setup()
    op.process(EpisodeTask.from_episodes([ep]))
    return op


def payload(ep: Episode, stage: str) -> dict[str, Any]:
    return json.loads(
        next(a.value for a in ep.attributes if a.name == "topk_json" and a.stage_name == stage)
    )


def _write_fields():
    fields = {
        "schema_version": 2,
        "video_uri": "file:///video.mp4",
        "algorithm_id": "algorithm",
        "model_id": "embedding-v1",
        "model_revision": "immutable-sha",
        "dataset_path": "file:///dataset",
        "episode_index": 0,
        "feature_key": "camera",
        "dimension": 2,
        "vector_digest": vector_digest([1.0, 0.0], 2),
        "dedup_status": 0,
        "duplicate_of_episode_index": None,
    }
    return {**fields, "vector_id": vector_identity(fields)}


def test_successful_write_ack_has_no_readback_or_ann():
    factory = Factory()
    fields = _write_fields()
    factory.service.delay_writes = True
    doc = factory.client.write(fields, [1.0, 0.0])
    assert doc["id"] == fields["vector_id"]
    assert doc["vector"] == [1.0, 0.0]
    assert not factory.service.docs
    assert factory.client.metrics["fetch_rpc"] == 0
    assert factory.client.metrics["query_rpc"] == 0
    assert factory.client.metrics["write_rpc"] == 1


def test_metadata_confirmation_polls_by_key_without_ann():
    factory = Factory()
    fields = _write_fields()
    doc = factory.client.write(fields, [1.0, 0.0])
    key = fields["vector_id"]
    polls = []

    def publish(_seconds):
        polls.append(True)
        factory.service.docs[key]["fields"]["is_ego"] = 1

    factory.client._sleep = publish
    result = factory.client.confirm_metadata(key, {}, {"is_ego": 1})
    assert result["fields"]["is_ego"] == 1
    assert polls == [True]
    assert factory.client.metrics["fetch_rpc"] == 2
    assert factory.client.metrics["query_rpc"] == 0
    assert doc["vector"] == result["vector"]


def test_metadata_confirmation_rejects_corrupt_readback():
    factory = Factory()
    fields = _write_fields()
    factory.client.write(fields, [1.0, 0.0])
    with pytest.raises(DataInvariantError, match="conflict"):
        factory.client.confirm_metadata(fields["vector_id"], {"algorithm_id": "different"}, {})
    assert factory.client.metrics["fetch_rpc"] == 1
    assert factory.client.metrics["query_rpc"] == 0


def test_embedding_reuse_uses_one_fetch_and_no_ann(monkeypatch) -> None:
    factory = Factory()
    embed(factory, episode(), monkeypatch)
    before = dict(factory.client.metrics)
    reused = episode()
    embed(factory, reused, monkeypatch)
    assert reused.metadata["operator_results"]["video_embedding"]["streams"][0]["reused"]
    assert factory.client.metrics["fetch_rpc"] - before["fetch_rpc"] == 1
    assert factory.client.metrics["query_rpc"] - before["query_rpc"] == 0
    assert factory.client.metrics["write_rpc"] == before["write_rpc"]


def test_address_algorithm_identity_reuses_after_source_plan_changes_without_model(monkeypatch):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    report = ep.metadata["operator_results"]["video_embedding"]["streams"][0]
    assert "embedding" not in report
    assert "queryable" not in report and "visibility_ref" not in report
    assert not report["reused"]
    assert ep.metadata["operator_results"]["video_embedding"]["result_schema_version"] == 3
    first_id = report["vector_id"]
    assert factory.client.metrics["write_rpc"] == 1
    factory.datasets["file:///dataset"]["source_version"] = "another-subset-task-plan"
    op = VideoEmbeddingOperator(
        model_id="embedding-v1",
        base_url="https://embedding.invalid",
        streams=["camera"],
        output_mode="opensearch",
        opensearch_client_factory=factory,
        _backend_factory=lambda: pytest.fail("healthy reuse initialized the embedding client"),
    )
    op.setup()
    fresh = episode()
    op.process(EpisodeTask.from_episodes([fresh]))
    reused = fresh.metadata["operator_results"]["video_embedding"]["streams"][0]
    assert reused["vector_id"] == first_id and reused["reused"]
    assert reused["sampled_frame_count"] is None
    assert factory.client.metrics["write_rpc"] == 1
    changed = dict(factory.service.docs[first_id]["fields"], video_uri="file:///different.mp4")
    assert vector_identity(changed) != first_id
    assert (
        vector_identity(dict(changed, video_uri=report["video_uri"], algorithm_id="other-model"))
        != first_id
    )


def test_corrupt_video_leaves_healthy_episode_writeable_with_zero_budget(tmp_path):
    from tests.unit.govern.stages.operators.test_video_embedding import _write_video

    from recipe.common.core import FailurePolicy, GovernanceOutcome
    from recipe.executor.base import StageAdapter

    corrupt, healthy = tmp_path / "corrupt.mp4", tmp_path / "healthy.avi"
    corrupt.write_bytes(b"not a video")
    _write_video(healthy, [0, 40, 80])
    bad, good = episode("0"), episode("1")
    bad.media = {"camera": corrupt.as_uri()}
    good.media = {"camera": healthy.as_uri()}
    factory = Factory()
    op = VideoEmbeddingOperator(
        model_id="embedding-v1",
        base_url="https://embedding.invalid",
        aggregation="mean",
        streams=["camera"],
        output_mode="opensearch",
        opensearch_client_factory=factory,
        _backend_factory=lambda: lambda frames: [[1.0, 0.0] for _ in frames],
    )
    op.setup_on_node()
    op.setup()
    result = StageAdapter(
        op, failure_policy=FailurePolicy(max_attempts=1, max_failed_episode_ratio=0)
    ).process_batch([EpisodeTask.from_episodes([bad, good])])
    assert not result.failures
    (output,) = result.outputs
    assert [entry.terminal_outcome for entry in output.episodes] == [
        GovernanceOutcome.FAILED,
        GovernanceOutcome.PASSED,
    ]
    assert factory.client.metrics["vector_write_rpc"] == 1
    failure = output.episodes[0].metadata["operator_results"][op.name]
    assert failure["streams"][0]["video_uri"] == corrupt.as_uri()
    assert not failure["success"]


def test_reused_vector_rejects_view_rename_before_any_write(monkeypatch):
    factory, first = Factory(), episode()
    embed(factory, first, monkeypatch)
    key = next(iter(factory.service.docs))
    before = deepcopy(factory.service.docs)
    before_writes = factory.client.metrics["write_rpc"]
    changed = episode()
    changed.media = {"renamed_camera": changed.media["camera"]}
    operator = VideoEmbeddingOperator(
        model_id="embedding-v1",
        base_url="https://embedding.invalid",
        streams=["renamed_camera"],
        output_mode="opensearch",
        opensearch_client_factory=factory,
        _backend_factory=lambda: pytest.fail("rename must not initialize a model"),
    )
    operator.setup()
    with pytest.raises(DataInvariantError, match="identity conflicts"):
        operator.process(EpisodeTask.from_episodes([changed]))
    with pytest.raises(ConfigurationError, match="protected"):
        factory.client.update_metadata(key, {"feature_key": "renamed_camera"})
    assert factory.service.docs == before
    assert factory.client.metrics["write_rpc"] == before_writes


def test_metadata_status_update_is_vector_free_and_nullable_representative_is_encoded(monkeypatch):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    vector_id = ep.metadata["operator_results"]["video_embedding"]["streams"][0]["vector_id"]
    assert factory.service.docs[vector_id]["fields"]["duplicate_of_episode_index"] == -1
    updates = {"dedup_status": 0, "duplicate_of_episode_index": 0}
    factory.client.update_metadata(vector_id, updates)
    factory.client.confirm_metadata(vector_id, {}, updates)
    assert factory.client.fetch([vector_id])[vector_id]["fields"]["duplicate_of_episode_index"] == 0
    updates = {"dedup_status": 1, "duplicate_of_episode_index": None}
    factory.client.update_metadata(vector_id, updates)
    factory.client.confirm_metadata(vector_id, {}, updates)
    assert factory.service.docs[vector_id]["fields"]["duplicate_of_episode_index"] == -1
    assert (
        factory.client.fetch([vector_id])[vector_id]["fields"]["duplicate_of_episode_index"] is None
    )
    writes = [body for url, body in factory.service.requests if "/update/" in url]
    assert [body[0]["cmd"] for body in writes] == ["add", "update_field", "update_field"]
    assert all("vector" not in body[0]["fields"] for body in writes[1:])


def test_metadata_mutation_rechecks_dataset_guard_after_blocking_read(monkeypatch):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    key = next(iter(factory.service.docs))
    original = factory.client.fetch
    owned = True

    def guard():
        if not owned:
            raise DataInvariantError("ownership lost")

    def fetch(ids):
        nonlocal owned
        result = original(ids)
        owned = False
        return result

    factory.client.mutation_guard = guard
    monkeypatch.setattr(factory.client, "fetch", fetch)
    before = factory.client.metrics["metadata_write_rpc"]
    with pytest.raises(DataInvariantError, match="ownership lost"):
        factory.client.update_metadata(key, {"dedup_status": 1})
    assert factory.client.metrics["metadata_write_rpc"] == before


def test_lost_add_ack_is_read_back_without_intent_or_second_inference(monkeypatch):
    factory, ep = Factory(), episode()
    factory.service.write_error_after_accept = HTTPError(
        "https://test.invalid", 503, "lost ack", None, None
    )
    embed(factory, ep, monkeypatch)
    assert len(factory.service.docs) == 1
    assert factory.client.metrics["vector_write_rpc"] == 1
    fresh = episode()
    operator = VideoEmbeddingOperator(
        model_id="embedding-v1",
        base_url="https://embedding.invalid",
        streams=["camera"],
        output_mode="opensearch",
        opensearch_client_factory=factory,
        _backend_factory=lambda: pytest.fail("healthy hit initialized a model"),
    )
    operator.setup()
    operator.process(EpisodeTask.from_episodes([fresh]))
    assert fresh.metadata["operator_results"][operator.name]["streams"][0]["reused"]
    assert factory.client.metrics["vector_write_rpc"] == 1


def test_qwen_request_dimension_must_match_opensearch_before_fetch_or_inference():
    factory = Factory(replace(profile(), dimension=2560))
    with pytest.raises(ConfigurationError, match="output dimension must match"):
        VideoEmbeddingOperator(
            model_id="qwen3-vl-embedding",
            base_url="https://embedding.invalid",
            output_mode="opensearch",
            opensearch_client_factory=factory,
            _backend_factory=lambda: pytest.fail("dimension conflict initialized inference"),
        )
    assert factory.client.metrics.get("fetch_rpc", 0) == 0
    matched = VideoEmbeddingOperator(
        model_id="qwen3-vl-embedding",
        base_url="https://embedding.invalid",
        dimension=2560,
        aggregation="mean",
        output_mode="opensearch",
        opensearch_client_factory=factory,
    )
    matched.setup()
    assert matched.dimension == matched.output_dimension == 2560
    temporal = VideoEmbeddingOperator(
        model_id="qwen3-vl-embedding",
        base_url="https://embedding.invalid",
        output_mode="opensearch",
        opensearch_client_factory=Factory(replace(profile(), dimension=1024)),
    )
    temporal.setup()
    assert temporal.dimension == 512 and temporal.output_dimension == 1024


def test_native512_temporal_vectors_write_1024_and_reuse_without_legacy_mean(tmp_path):
    from tests.unit.govern.stages.operators.test_video_embedding import _episode_media
    from tests.unit.govern.stages.operators.test_video_sampling import _write_video

    path = tmp_path / "source.avi"
    _write_video(path, [0, 40, 80])
    factory = Factory(replace(profile(), dimension=1024))
    calls = []

    def backend(dimension):
        def embed_batch(frames):
            calls.append(dimension)
            return [[float(frame.mean()) + 1, 1.0] + [0.0] * (dimension - 2) for frame in frames]

        return lambda: embed_batch

    reports = []
    for aggregation, dimension in [("mean", 1024), ("temporal_ab3", 512), ("temporal_ab3", 512)]:
        op = VideoEmbeddingOperator(
            model_id="qwen3-vl-embedding",
            base_url="https://embedding.invalid",
            dimension=dimension,
            aggregation=aggregation,
            frame_rate=5.0,
            output_mode="opensearch",
            opensearch_client_factory=factory,
            _backend_factory=backend(dimension),
        )
        ep = episode()
        ep.media["camera"] = _episode_media(path)
        op.setup_on_node()
        op.setup()
        op.process(EpisodeTask.from_episodes([ep]))
        reports.append(ep.metadata["operator_results"]["video_embedding"])
    assert calls == [1024, 512]
    assert len(factory.service.docs) == 2
    assert len({doc["fields"]["algorithm_id"] for doc in factory.service.docs.values()}) == 2
    assert all(len(doc["vector"]) == 1024 for doc in factory.service.docs.values())
    assert [r["streams"][0]["reused"] for r in reports] == [False, False, True]
    assert all(r["model"]["embedding_dim"] == 1024 for r in reports)


def test_duplicate_write_reuses_healthy_same_key_without_original_digest():
    factory = Factory()
    fields = _write_fields()
    other = {**fields, "vector_digest": vector_digest([0.0, 1.0], 2)}
    factory.client.write(other, [0.0, 1.0])
    factory.service.update_response = b'[{"code":3007}]'
    doc = factory.client.write(fields, [1.0, 0.0])
    assert doc["fields"]["vector_digest"] == other["vector_digest"]
    assert doc["vector"] == [0.0, 1.0]
    assert len(factory.service.docs) == 1


@pytest.mark.parametrize("failures,status", [(3, 429), (4, 429), (1, 403)])
def test_native_query_retries_three_times_only_for_transient_errors(failures, status):
    factory = Factory(profile(max_retries=3))
    sleeps = []
    factory.client._sleep = sleeps.append
    factory.service.errors = [
        HTTPError("https://test.invalid/fetch", status, "synthetic", None, None)
        for _ in range(failures)
    ]
    if failures == 3:
        assert factory.client.fetch(["vec_missing"]) == {}
    else:
        with pytest.raises(RuntimeError, match="fetch request failed"):
            factory.client.fetch(["vec_missing"])
    assert factory.client.metrics["fetch_rpc"] == (1 if status == 403 else 4)
    assert sleeps == ([] if status == 403 else [1, 2, 4])


def test_duplicate_write_waits_for_delayed_visibility():
    factory = Factory(profile(max_retries=2, visibility_timeout=10, visibility_poll_seconds=1))
    fields = _write_fields()
    factory.client.write(fields, [1.0, 0.0])
    original = factory.client._opener
    reads = 0
    sleeps = []

    def opener(request, **kwargs):
        nonlocal reads
        if request.full_url.endswith("/actions/bulk"):
            return Response(b'[{"code":3007}]')
        if request.full_url.endswith("/fetch"):
            reads += 1
            if reads == 1:
                return Response(b'{"result":[],"totalCount":0}')
        return original(request, **kwargs)

    factory.client._opener = opener
    factory.client._sleep = sleeps.append
    assert factory.client.write(fields, [1.0, 0.0])["id"] == fields["vector_id"]
    assert reads == 2 and sleeps == [1]
    assert factory.client.metrics["vector_write_rpc"] == 2


def test_write_readback_error_is_not_a_miss_or_another_insert():
    factory = Factory(profile(max_retries=2))
    original = factory.client._opener
    inserted = False

    def opener(request, **kwargs):
        nonlocal inserted
        if "/actions/bulk" in request.full_url:
            original(request, **kwargs)
            inserted = True
            raise TimeoutError("lost acknowledgement")
        if inserted:
            raise HTTPError(request.full_url, 403, "denied", None, None)
        return original(request, **kwargs)

    factory.client._opener = opener
    with pytest.raises(RuntimeError, match="fetch"):
        factory.client.write(_write_fields(), [1.0, 0.0])
    assert factory.client.metrics["vector_write_rpc"] == 1


@pytest.mark.parametrize("dimension", [256, 1536, 2560])
def test_decimal_readback_preserves_producer_identity_and_normalizes_queries(
    monkeypatch, dimension
):
    binding = replace(profile(), dimension=dimension)
    factory, ep = Factory(binding), episode()
    factory.service.fetch_decimal_places = 6
    weights = [float(index % 17 + 1) for index in range(dimension)]
    norm = math.sqrt(sum(v * v for v in weights))
    source = [v / norm for v in weights]
    source_digest = vector_digest(source, dimension)
    embed(factory, ep, monkeypatch, vector=source)
    report = ep.metadata["operator_results"]["video_embedding"]["streams"][0]
    assert report["vector_digest"] == source_digest
    assert "embedding" not in report
    key = report["vector_id"]
    rounded = factory.client.fetch([key])[key]["vector"]
    with pytest.raises(DataInvariantError, match="normalized"):
        vector_digest(rounded, dimension)
    for scope in ("global", "dataset"):
        factory.service.hits = [
            hit(
                factory,
                ep,
                dataset_id="dataset_A" if scope == "dataset" else "history",
                version="source_A",
            )
        ]
        query(factory, ep, scope=scope)
        request = factory.service.requests[-1][1]
        assert math.isclose(sum(v * v for v in request["vector"]), 1.0, abs_tol=1e-6)
        assert payload(ep, scope + "_similarity")["stored_k"] == 1
    reuse = VideoEmbeddingOperator(
        model_id="embedding-v1",
        base_url="https://embedding.invalid",
        streams=["camera"],
        output_mode="opensearch",
        opensearch_client_factory=factory,
        _backend_factory=lambda: pytest.fail("rounded healthy feature caused re-inference"),
    )
    reuse.setup()
    fresh = episode()
    reuse.process(EpisodeTask.from_episodes([fresh]))
    reused = fresh.metadata["operator_results"][reuse.name]["streams"][0]
    assert reused["reused"] and reused["vector_digest"] == source_digest
    assert factory.client.metrics["write_rpc"] == 1


def test_rounded_metadata_update_keeps_producer_digest_and_reference_epoch(monkeypatch):
    binding = replace(
        profile(
            metadata_fields={"is_ego": {"type": "bool", "metadata_key": "is_ego", "missing": None}}
        ),
        dimension=2560,
    )
    factory, ep = Factory(binding), episode()
    factory.service.fetch_decimal_places = 6
    ep.metadata["is_ego"] = False
    weights = [float(index % 17 + 1) for index in range(2560)]
    norm = math.sqrt(sum(v * v for v in weights))
    source = [v / norm for v in weights]
    embed(factory, ep, monkeypatch, vector=source)
    key = next(iter(factory.service.docs))
    factory.service.docs[key]["fields"]["dedup_status"] = 1
    original_digest = factory.service.docs[key]["fields"]["vector_digest"]
    rounded = factory.client.fetch([key])[key]
    normalized = factory.client.validate_document(rounded, {})
    assert vector_digest(normalized, 2560) != original_digest
    fresh = episode()
    fresh.metadata["is_ego"] = True
    embed(factory, fresh, monkeypatch)
    fields = factory.service.docs[key]["fields"]
    assert fields["vector_digest"] == original_digest and fields["dedup_status"] == 1
    assert fields["is_ego"] == 1
    assert factory.client.metrics["write_rpc"] == 2


@pytest.mark.parametrize(
    "vector",
    [
        [0.0, 0.0],
        [0.5, 0.5],
        [True, 0.0],
        [float("nan"), 0.0],
        [float("inf"), 0.0],
        [1e40, 0.0],
        [1.0],
    ],
)
def test_readback_rejects_invalid_vectors_with_matching_identity(monkeypatch, vector):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    doc = next(iter(factory.client.fetch(list(factory.service.docs)).values()))
    doc["vector"] = vector
    with pytest.raises(DataInvariantError):
        factory.client.validate_document(doc, {}, doc["fields"]["vector_digest"])


@pytest.mark.parametrize("digest", [None, "", "a" * 63, "G" * 64])
def test_readback_rejects_malformed_producer_digest(monkeypatch, digest):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    doc = next(iter(factory.client.fetch(list(factory.service.docs)).values()))
    doc["fields"]["vector_digest"] = digest
    with pytest.raises(DataInvariantError, match="digest"):
        factory.client.validate_document(doc, {})


def test_readback_tolerance_is_explicit_frozen_and_dimension_aware(monkeypatch, tmp_path):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch, vector=[0.6, 0.8])
    doc = next(iter(factory.client.fetch(list(factory.service.docs)).values()))
    doc["vector"] = [0.599999, 0.799999]
    assert factory.client.validate_document(doc, {})
    changed = replace(profile(), readback_component_abs_error=2e-6)
    raw = deployment_document(tmp_path)
    raw["opensearch"] = changed.to_dict()
    deployed = DeploymentProfile.from_dict(raw)
    assert deployed.freeze().thaw().opensearch.readback_component_abs_error == 2e-6
    assert OpenSearchProfile.from_dict(changed.to_dict()) == changed
    # Unit-vector norm validation still applies with a zero transport error budget.
    strict = Factory(replace(profile(), readback_component_abs_error=0))
    doc["vector"] = [0.59999, 0.79999]
    with pytest.raises(DataInvariantError, match="error bound"):
        strict.client.validate_document(doc, {})


@pytest.mark.parametrize("error", [True, -1.0, float("nan"), float("inf"), 1.0])
def test_invalid_readback_error_budget_is_rejected(error):
    with pytest.raises(ConfigurationError, match="readback"):
        profile(readback_component_abs_error=error)


def test_global_topk_filters_and_formal_attributes_preserve_full_precision(monkeypatch):
    factory, ep = Factory(), episode()
    baseline = capture_episode_baseline(ep)
    embed(factory, ep, monkeypatch)
    factory.service.hits = [hit(factory, ep), hit(factory, ep, uid="ep_second", score=0.7)]
    query(factory, ep, query_filter={"field": "is_ego", "op": "eq", "value": True})
    result = payload(ep, "global_similarity")
    assert result["matches"][0]["similarity"] == 0.987654321234
    assert result["stored_k"] == result["returned_k"] == 2
    assert ep.is_active and all(r.outcome.value == "passed" for r in ep.governance)
    summary = ep.metadata["operator_results"]["global_similarity"]
    assert "matches" not in summary and "topk_json" not in summary
    expression = factory.service.requests[-1][1]["filter"]
    assert "dedup_status=1" in expression and "reference_epoch" not in expression
    assert 'dataset_path!="file:///dataset"' in expression and "is_ego=1" in expression
    assert factory.client.metrics["query_rpc"] == factory.control.query_permits
    state = capture_episode_state(ep, baseline, metadata_keys=())
    restored = episode()
    restore_episode_state(restored, state)
    assert payload(restored, "global_similarity") == result


@pytest.mark.parametrize(("threshold", "active"), [(None, True), (0.99, True), (0.98, False)])
def test_global_filter_is_opt_in_and_keeps_topk_for_filtered_episodes(
    monkeypatch, threshold, active
):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    factory.service.hits = [hit(factory, ep)]
    query(factory, ep, similarity_threshold=threshold)
    assert ep.is_active is active
    match = payload(ep, "global_similarity")["matches"][0]
    assert match["dataset_path"] != ep.source_ref.dataset_uri
    assert match["similarity"] == 0.987654321234
    assert factory.client.metrics["write_rpc"] == 1


def test_immutable_global_uses_historical_vectors_without_lookup_of_keep_status(monkeypatch):
    factory, ep = Factory(), episode()
    factory.client.supports_metadata_updates = False
    factory.datasets["file:///another_current_dataset"] = {}
    embed(factory, ep, monkeypatch)
    match = hit(factory, ep)
    del match["fields"]["dedup_status"]
    del match["fields"]["duplicate_of_episode_index"]
    factory.service.hits = [match]
    query(factory, ep, similarity_threshold=0.98)
    assert not ep.is_active
    search_filter = factory.service.requests[-1][1]["filter"]
    assert "dedup_status" not in search_filter
    assert 'dataset_path!="file:///another_current_dataset"' in search_filter
    assert (
        payload(ep, "global_similarity")["matches"][0]["dataset_path"] == "file:///dataset_history"
    )


def test_immutable_short_result_count_retries_transient_failures():
    from recipe.govern.vector.service_transport import RetryableVectorReadError

    factory = Factory(profile(max_retries=1))
    factory.client.supports_metadata_updates = False
    calls = []

    class Transport:
        def count(self, expression):
            calls.append(expression)
            if len(calls) == 1:
                raise RetryableVectorReadError("transient count failure")
            return 1

    factory.client._transport = Transport()
    assert factory.client.query_exhausted("episode_index<2", returned=1, limit=2)
    assert calls == ["episode_index<2", "episode_index<2"]
    assert factory.client.metrics["count_rpc"] == 2


def test_dataset_and_global_outputs_are_independent_and_empty_is_valid(monkeypatch):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    query(factory, ep)
    factory.service.hits = [hit(factory, ep, dataset_id="dataset_A", version="source_A")]
    query(factory, ep, scope="dataset")
    assert payload(ep, "global_similarity")["matches"] == []
    assert payload(ep, "dataset_similarity")["stored_k"] == 1
    expression = factory.service.requests[-1][1]["filter"]
    assert 'dataset_path="file:///dataset"' in expression
    assert "episode_index!=0" in expression
    assert not any(s.stage_name == "global_similarity" for s in ep.scores)
    assert ep.is_active


def test_multiversion_candidates_are_merged_by_episode_and_expanded_with_a_cap(monkeypatch):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    factory.service.hits = [
        hit(factory, ep, uid="ep_B", score=0.99, version="v1"),
        hit(factory, ep, uid="ep_B", score=0.98, version="v2"),
        hit(factory, ep, uid="ep_C", score=0.9),
    ]
    query(factory, ep)
    result = payload(ep, "global_similarity")
    assert [m["episode_index"] for m in result["matches"]] == [
        hit(factory, ep, uid="ep_B")["fields"]["episode_index"],
        hit(factory, ep, uid="ep_C")["fields"]["episode_index"],
    ]
    assert result["matches"][0]["vector_id"] == factory.service.hits[0]["id"]
    assert [b["topK"] for url, b in factory.service.requests if url.endswith("/query")][-2:] == [
        2,
        4,
    ]
    capped = Factory(profile(max_candidates=2))
    other = episode()
    embed(capped, other, monkeypatch)
    capped.service.hits = factory.service.hits[:2]
    op = OpenSearchEmbeddingSimilarityOperator(
        scope="global", feature_from="video_embedding", top_k=2, opensearch_client_factory=capped
    )
    op.setup()
    with pytest.raises(IncompleteRetrievalError):
        op.process(EpisodeTask.from_episodes([other]))
    assert other.metadata["operator_results"][op.name]["status"] == "incomplete"
    assert not any(a.name == "topk_json" for a in other.attributes)


@pytest.mark.parametrize(
    "corrupt", ["digest", "source", "candidate_scope", "nan_score", "missing_source"]
)
def test_corruption_is_a_failure_not_successful_empty_topk(monkeypatch, corrupt):
    factory, ep = Factory(), episode()
    embed(factory, ep, monkeypatch)
    key = next(iter(factory.service.docs))
    factory.service.hits = [hit(factory, ep)]
    if corrupt == "digest":
        factory.service.docs[key]["fields"]["vector_digest"] = "0" * 64
    elif corrupt == "source":
        factory.service.docs[key]["fields"]["episode_index"] = 9999
    elif corrupt == "candidate_scope":
        factory.service.hits = [hit(factory, ep, dataset_id="dataset_A")]
    elif corrupt == "nan_score":
        factory.service.hits[0]["score"] = float("nan")
    else:
        del factory.service.docs[key]
    op = OpenSearchEmbeddingSimilarityOperator(
        scope="global", feature_from="video_embedding", top_k=2, opensearch_client_factory=factory
    )
    op.setup()
    with pytest.raises(
        TimeoutError if corrupt == "missing_source" else (DataInvariantError, ValueError)
    ):
        op.process(EpisodeTask.from_episodes([ep]))
    assert ep.metadata["operator_results"][op.name]["success"] is False
    assert not any(a.name == "topk_json" for a in ep.attributes)


def test_byte_cap_counts_utf8_and_preserves_pairs_and_minimum_result():
    header = {"scope": "global", "returned_k": 3}
    matches = [{"episode_uid": "你好" * 10 + str(i), "similarity": 1.0 - i / 10} for i in range(3)]
    expected = compact_json(
        {**header, "stored_k": 1, "storage_truncated": True, "matches": matches[:1]}
    )
    result, count = bounded_topk(header, matches, len(expected.encode("utf-8")))
    assert count == 1 and result == expected
    assert len(result.encode("utf-8")) > len(result)
    with pytest.raises(DataInvariantError, match="minimum"):
        bounded_topk(header, matches, len(expected.encode("utf-8")) - 1)
    empty, count = bounded_topk(header, [], None)
    assert count == 0 and json.loads(empty)["matches"] == []


@pytest.mark.parametrize(
    "raw",
    [
        {"field": "feature_space_id", "op": "eq", "value": "x"},
        {"field": "is_ego", "op": "eq", "value": 1},
        {"field": "episode_uid", "op": "gt", "value": "x"},
        {"field": "episode_uid", "op": "eq", "value": 42},
        {"all": []},
        {"field": "unknown", "op": "eq", "value": "x"},
    ],
)
def test_filters_reject_unknown_protected_fields_and_wrong_types(raw):
    with pytest.raises(ConfigurationError):
        compile_query_filter(raw, profile())


def test_filter_escaping_projection_and_mutable_attributes_do_not_change_vectors(monkeypatch):
    p = profile(
        metadata_fields={"is_ego": {"type": "bool", "metadata_key": "is_ego", "missing": None}}
    )
    factory, ep = Factory(p), episode()
    ep.metadata["is_ego"] = True
    embed(factory, ep, monkeypatch)
    key = next(iter(factory.service.docs))
    factory.service.docs[key]["fields"]["dedup_status"] = 1
    before = deepcopy(factory.service.docs[key])
    fresh = episode()
    fresh.metadata["is_ego"] = False
    embed(factory, fresh, monkeypatch)
    after = factory.service.docs[key]
    assert after["fields"]["is_ego"] == 0
    assert after["fields"]["dedup_status"] == 1
    assert before["vector"] == after["vector"]
    assert before["fields"]["vector_digest"] == after["fields"]["vector_digest"]
    expression = compile_query_filter(
        {"field": "dataset_path", "op": "eq", "value": 'x" OR is_ego=1'}, p
    )
    assert expression == 'dataset_path="x\\" OR is_ego=1"'


def test_fetch_is_keyed_not_response_order_and_service_errors_are_explicit():
    factory = Factory()
    factory.service.docs = {
        "a": {"id": "a", "fields": {}, "vector": [1, 0]},
        "b": {"id": "b", "fields": {}, "vector": [0, 1]},
    }
    assert list(factory.client.fetch(["a", "b"])) == ["b", "a"]
    factory.service.errors = [HTTPError("https://test.invalid", 503, "test", None, None)]
    factory.client.fetch(["a"])
    assert factory.client.metrics["fetch_rpc"] == 3
    factory.service.errors = [HTTPError("https://test.invalid", 400, "test", None, None)]
    with pytest.raises(RuntimeError, match="fetch"):
        factory.client.fetch(["a"])
    factory.service.update_response = b'[{"code":3012}]'
    fields = _write_fields()
    with (
        pytest.raises(RuntimeError, match="acknowledgement"),
    ):
        factory.client.write(fields, [1.0, 0.0])


def test_deployment_binding_freezes_and_roundtrips_without_secret_values(tmp_path):
    raw = deployment_document(tmp_path)
    raw["opensearch"] = profile().to_dict()
    deployment = DeploymentProfile.from_dict(raw)
    frozen = deployment.freeze()
    assert frozen.thaw().opensearch == deployment.opensearch
    assert deployment.to_dict()["opensearch"] == raw["opensearch"]
    assert "secret" not in frozen.deployment_json
    with pytest.raises(ConfigurationError):
        OpenSearchProfile.from_dict(dict(raw["opensearch"], password="secret"))


def recipe_spec(
    *, scope: str = "global", converge: bool = False, output_mode: str = "opensearch"
) -> GovernSpec:
    pipeline = [
        {
            "video_embedding": {
                "model_id": "embedding-v1",
                "base_url": "https://embedding.invalid",
                "output_mode": output_mode,
            }
        }
    ]
    if converge:
        pipeline.append(
            {
                "converge": {
                    "op": "example_noop_converge",
                    "provider": {"type": "inline_evidence", "fields": {"uid": "episode_uid"}},
                }
            }
        )
    pipeline.append(
        {
            "opensearch_embedding_similarity": {
                "scope": scope,
                "feature_from": "pipeline.0.video_embedding",
                "top_k": 2,
            }
        }
    )
    return GovernSpec.from_dict(
        {
            "name": "similarity",
            "reader": {"type": "lerobot", "paths": ["/dataset"]},
            "pipeline": pipeline,
            "writer": {"type": "governance_sidecar", "format": "parquet"},
        }
    )


def test_production_binding_enforces_scope_phase_storage_and_producer_address():
    factory = Factory()
    registry = create_builtin_registry(opensearch_client_factory=factory)
    spec = recipe_spec()
    components = spec.bind(registry)
    assert components.operators[1].feature_from == "pipeline.0.video_embedding"
    defaults = components.recipe.resolve_governance_schema(components)[0]
    assert "global_topk_json" in [o.physical_name for o in defaults.outputs]
    recipe_spec(scope="dataset", converge=True).bind(registry)
    with pytest.raises(ConfigurationError, match="Pass 1"):
        recipe_spec(scope="dataset").bind(registry)
    with pytest.raises(ConfigurationError, match="output_mode opensearch"):
        recipe_spec(output_mode="inline").bind(registry)
    with pytest.raises(ConfigurationError, match="first pass"):
        recipe_spec(converge=True).bind(registry)
    with pytest.raises(ConfigurationError, match="Deployment"):
        recipe_spec().bind(create_builtin_registry())


@pytest.mark.parametrize(
    ("scope", "boundary", "producer_mode", "address", "message"),
    [
        ("dataset", False, "opensearch", "pipeline.0.video_embedding", "Pass 1"),
        ("global", True, "opensearch", "pipeline.0.video_embedding", "first pass"),
        ("global", False, "inline", "pipeline.0.video_embedding", "output_mode opensearch"),
        ("global", False, "opensearch", "video_embedding", "preceding"),
        ("global", False, "opensearch", "govern.other/pipeline.0.video_embedding", "preceding"),
    ],
)
def test_invalid_similarity_wiring_fails_before_component_construction(
    scope, boundary, producer_mode, address, message
):
    document = recipe_spec(scope=scope, converge=boundary, output_mode=producer_mode).to_dict()
    document["pipeline"][-1]["opensearch_embedding_similarity"]["feature_from"] = address
    leaf = replace(GovernSpec.from_dict(document), module_address="govern.quality")
    with pytest.raises(ConfigurationError, match=message):
        leaf.validate_registry(create_builtin_registry())


@pytest.mark.parametrize("module_address", [None, "govern.quality"])
def test_similarity_addresses_and_producer_only_pipeline_preserve_stage_names(module_address):
    registry = create_builtin_registry(opensearch_client_factory=Factory())
    document = recipe_spec().to_dict()
    document["pipeline"].insert(0, {"example_tag": {"tag": "visible"}})
    prefix = f"{module_address}/" if module_address else ""
    source_address = f"{prefix}pipeline.1.video_embedding"
    for selector in {source_address, "pipeline.1.video_embedding"}:
        document["pipeline"][-1]["opensearch_embedding_similarity"]["feature_from"] = selector
        spec = replace(GovernSpec.from_dict(document), module_address=module_address)
        bound = spec.bind(registry)
        assert [stage.name for stage in bound.operators] == [
            f"{prefix}pipeline.0.example_tag",
            source_address,
            f"{prefix}pipeline.2.opensearch_embedding_similarity",
        ]
        assert bound.operators[-1].feature_from == source_address
    document["pipeline"].pop()
    spec = replace(GovernSpec.from_dict(document), module_address=module_address)
    assert spec.bind(registry).operators[0].name == f"{prefix}pipeline.0.example_tag"
    document["pipeline"][1]["video_embedding"]["output_mode"] = "inline"
    spec = replace(GovernSpec.from_dict(document), module_address=module_address)
    expected = f"{prefix}pipeline.0.example_tag" if module_address else "example_tag"
    assert spec.bind(registry).operators[0].name == expected


def test_dataset_query_rejects_a_second_later_boundary_during_validation():
    document = recipe_spec(scope="dataset", converge=True).to_dict()
    document["pipeline"].append(deepcopy(document["pipeline"][1]))
    with pytest.raises(ConfigurationError, match="Pass 1"):
        GovernSpec.from_dict(document).validate_registry(create_builtin_registry())


def test_indexed_pipeline_checks_the_registered_or_factory_produced_reader():
    from recipe.govern.stages.readers import LeRobotReader

    registry = create_builtin_registry(opensearch_client_factory=Factory())

    class UnsupportedReader:
        def __init__(self, **kwargs):
            pytest.fail("known-incompatible reader was constructed")

    document = recipe_spec().to_dict()
    for name, factory in (
        ("unsupported_reader", UnsupportedReader),
        ("wrapped_lerobot", lambda **kwargs: LeRobotReader(**kwargs)),
        ("wrapped_unsupported", lambda **kwargs: object()),
    ):
        registry.register(name=name, kind=ComponentKind.READER, factory=factory)
    document["reader"]["type"] = "unsupported_reader"
    with pytest.raises(ConfigurationError, match="requires Reader LeRobotReader"):
        GovernSpec.from_dict(document).validate_registry(registry)
    document["reader"]["type"] = "wrapped_lerobot"
    assert isinstance(GovernSpec.from_dict(document).bind(registry).reader, LeRobotReader)
    document["reader"]["type"] = "wrapped_unsupported"
    with pytest.raises(ConfigurationError, match="requires Reader LeRobotReader"):
        GovernSpec.from_dict(document).bind(registry)


@pytest.mark.parametrize(
    "outputs",
    [
        {"scores": [{"key": "max_similarity"}]},
        {"attributes": [{"key": "topk_json", "type": "bool"}]},
    ],
)
def test_topk_output_is_required_during_static_validation(outputs):
    document = recipe_spec().to_dict()
    document["pipeline"][-1]["outputs"] = outputs
    with pytest.raises(ConfigurationError, match="must retain the topk_json attribute"):
        GovernSpec.from_dict(document).validate_registry(create_builtin_registry())


@pytest.mark.parametrize("scope", ["global", "dataset"])
@pytest.mark.parametrize(
    "state",
    [
        "filtered",
        "skipped",
        "skip_remaining",
        "missing",
        "v2",
        "v3",
        "incomplete",
        "unversioned",
        "not_queryable",
    ],
)
def test_pass1_vector_gate_preserves_skips_and_requires_dataset_vectors(tmp_path, scope, state):
    from recipe.common.core import DatasetManifest
    from recipe.govern.pipeline.multipass.inline_provider import InlineEvidenceStore
    from recipe.govern.pipeline.multipass.inline_sink import (
        InlineEvidenceProjection,
        InlineEvidenceSink,
    )
    from recipe.govern.pipeline.multipass.pass1 import _build_pass1_pipeline

    factory = Factory()
    registry = create_builtin_registry(opensearch_client_factory=factory)
    document = recipe_spec(scope=scope, converge=scope == "dataset").to_dict()
    if scope == "global":
        document["pipeline"].append(recipe_spec(converge=True).to_dict()["pipeline"][1])
    spec = GovernSpec.from_dict(document)
    components = spec.bind(registry)
    plan = spec.compile_plan(registry)
    embedding = components.operators[0]
    ep = episode()
    ep.metadata["fps"] = 30
    baseline = capture_episode_baseline(ep)
    ep.metadata["_multipass_baseline"] = baseline
    if state == "filtered":
        ep.mark_filtered("earlier_filter", "filtered before embedding")
        embedding.process(EpisodeTask.from_episodes([ep]))
    elif state == "skip_remaining":
        ep.mark_remaining_skipped("earlier_condition", "condition false")
        ep.record_skipped(embedding.name, "remaining stages skipped")
    elif state == "skipped":
        ep.record_skipped(embedding.name, "stage condition false")
    elif state != "missing":
        ref = {
            "backend": "opensearch",
            "binding_id": factory.profile.binding_id,
            "service_generation": factory.profile.service_generation,
            "video_uri": ep.media["camera"].source_ref.location.uri,
            "algorithm_id": "test-algorithm",
            "dataset_path": ep.source_ref.dataset_uri,
            "episode_index": 0,
            "feature_key": "camera",
        }
        ref["vector_id"] = vector_identity(ref)
        stream = {
            "stream": "camera",
            "vector_ref": ref,
            "vector_id": ref["vector_id"],
            "success": state != "incomplete",
        }
        result = {
            "success": True,
            "output_mode": "opensearch",
            "algorithm_id": "test-algorithm",
            "streams": [stream],
        }
        if state != "unversioned":
            result["result_schema_version"] = 2 if state in {"v2", "not_queryable"} else 3
        if state in {"v2", "not_queryable"}:
            stream["queryable"] = state == "v2"
        ep.metadata["operator_results"] = {embedding.name: result}
        ep.record_passed(embedding.name)
    manifest = DatasetManifest(
        format_name=ep.source_ref.format_name,
        dataset_uri=ep.source_ref.dataset_uri,
        episode_index_uri="file:///dataset/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    sink = InlineEvidenceSink(
        store=InlineEvidenceStore(tmp_path),
        run_id="vector-gate",
        segment="pass1",
        projection=InlineEvidenceProjection(fields={"fps": "fps"}),
        dataset_manifests=(manifest,),
        capture_state=True,
    )
    _build_pass1_pipeline(
        plan=plan,
        segment=plan.segments[0],
        reader=components.reader,
        components=components,
        sink=sink,
    )
    assert tuple(name for name, _ in sink.result_validators) == (
        (embedding.name,) if scope == "dataset" else ()
    )
    task = EpisodeTask.from_episodes([ep])
    if scope == "dataset" and state in {"missing", "incomplete", "unversioned", "not_queryable"}:
        with pytest.raises(DataInvariantError, match="invalid Pass 1 result"):
            sink.process(task)
    else:
        payload = sink.process(task)
        restored = episode()
        restore_episode_state(restored, payload.states[0])
        assert restored.terminal_outcome == ep.terminal_outcome
        assert restored.governance == ep.governance
        assert restored.skip_remaining_stage == ep.skip_remaining_stage
    assert not factory.service.requests


@pytest.mark.parametrize("planning", ["streaming", "materialized"])
@pytest.mark.parametrize("selection", ["default", "explicit", "mixed", "fallback", "missing"])
def test_address_planning_preserves_streams_without_reading_media(tmp_path, planning, selection):
    from tests.lerobot_test_data import write_lerobot_dataset

    from recipe.common.core.stage import Stage, StageRole
    from recipe.govern.stages.operators.video_embedding import video_embedding_streams

    root = tmp_path / "dataset"
    write_lerobot_dataset(root, episode_count=1, video_key="main_camera")
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["aux_camera"] = deepcopy(info["features"]["main_camera"])
    info["total_videos"] = 2
    info_path.write_text(json.dumps(info))
    aux = root / "videos/chunk-000/aux_camera/episode_000000.mp4"
    if selection in {"mixed", "fallback"}:
        aux.parent.mkdir(parents=True)
        aux.write_bytes((root / "videos/chunk-000/main_camera/episode_000000.mp4").read_bytes())
    semantics = (
        {}
        if selection in {"fallback", "missing"}
        else {"dataset_semantic_parsing": {"main_video_view": {"key_name": "main_camera"}}}
    )

    class SemanticStage(Stage):
        def __init__(self):
            super().__init__(name="dataset_semantic_parsing", role=StageRole.PROCESSOR)

        def process(self, task):
            task.operator_results.update(semantics)
            return task

    document = recipe_spec().to_dict()
    document["reader"]["paths"] = [str(root)]
    if selection == "explicit":
        document["pipeline"][0]["video_embedding"]["streams"] = ["main_camera"]
    elif selection == "mixed":
        extra = deepcopy(document["pipeline"][0])
        extra["video_embedding"]["streams"] = ["aux_camera"]
        document["pipeline"].append(extra)
    components = GovernSpec.from_dict(document).bind(
        create_builtin_registry(opensearch_client_factory=Factory())
    )
    reader = components.reader
    reader.dataset_stages = (SemanticStage(),)

    def plan_tasks():
        if planning == "streaming":
            source = reader.freeze_task_plan()
            return list(source.iter_dataset_tasks(source.manifests[0]))
        return reader.enumerate_dataset(
            reader.discover_datasets()[0], dataset_operator_results=semantics
        ).tasks

    tasks = plan_tasks()
    ep = reader.read_episode_task(tasks[0]).episodes[0]
    selected = {
        stream
        for op in components.operators
        if isinstance(op, VideoEmbeddingOperator)
        for stream in video_embedding_streams(ep, op.streams)
    }
    expected = {"main_camera", "aux_camera"} if selection == "mixed" else {"main_camera"}
    assert selected == expected
    assert ep.metadata["dataset_operator_results"] == semantics
    assert ep.source_ref.media_refs == ()
    assert ep.source_ref.data_version is None


def test_shared_query_control_has_no_unbounded_history():
    from recipe.executor.ray_client import _VectorServiceControlActor

    async def scenario():
        control = _VectorServiceControlActor(qps=100)
        await control.check_binding(100)
        with pytest.raises(ValueError):
            await control.check_binding(101)
        await control.acquire_query()
        assert not hasattr(control, "_writers")
        assert not hasattr(control, "_pending")

    asyncio.run(scenario())


@pytest.mark.parametrize("retries", [0, 2])
def test_missing_readback_exhausts_budget_and_new_attempt_may_reinfer(monkeypatch, retries):
    factory = Factory(
        profile(max_retries=retries, visibility_timeout=0.001, visibility_poll_seconds=0.001)
    )
    factory.service.delay_writes = True
    original = factory.client._opener

    def uncertain(request, **kwargs):
        response = original(request, **kwargs)
        if request.full_url.endswith("/actions/bulk"):
            raise TimeoutError("lost acknowledgement")
        return response

    factory.client._opener = uncertain
    with pytest.raises(RuntimeError, match="not readable"):
        embed(factory, episode(), monkeypatch)
    assert factory.client.metrics["vector_write_rpc"] == retries + 1
    factory.service.delay_writes = False
    factory.client._opener = original
    fresh = episode()
    embed(factory, fresh, monkeypatch)
    assert fresh.metadata["operator_results"]["video_embedding"]["success"]
    assert factory.client.metrics["vector_write_rpc"] == retries + 2


@pytest.mark.parametrize("rejection", ["http401", "service3007"])
def test_definite_write_rejection_allows_same_key_recovery(monkeypatch, rejection):
    factory, ep = Factory(profile(visibility_timeout=0.001)), episode()
    if rejection == "http401":
        original = factory.client._opener
        rejected = False

        def opener(request, **kwargs):
            nonlocal rejected
            if request.full_url.endswith("/actions/bulk") and not rejected:
                rejected = True
                raise HTTPError(request.full_url, 401, "denied", None, None)
            return original(request, **kwargs)

        factory.client._opener = opener
    else:
        factory.service.update_response = b'[{"code":3007}]'
    with pytest.raises(RuntimeError):
        embed(factory, ep, monkeypatch)
    assert not factory.service.docs
    factory.service.update_response = b""
    fresh = episode()
    embed(factory, fresh, monkeypatch)
    assert fresh.metadata["operator_results"]["video_embedding"]["success"]
    failed_attempts = 1 if rejection == "http401" else factory.profile.max_retries + 1
    assert factory.client.metrics["write_rpc"] == failed_attempts + 1
    assert len(factory.service.docs) == 1


def test_local_request_validation_rejects_oversized_body_before_transport():
    factory = Factory()
    fields = _write_fields()
    with (
        pytest.raises(ConfigurationError, match="2 MiB"),
    ):
        factory.client.write(
            {
                **fields,
                "oversized": "x" * (2 * 1024 * 1024),
            },
            [1.0, 0.0],
        )
    assert factory.client.metrics["write_rpc"] == 0


@pytest.mark.parametrize(
    ("field", "kind", "old", "new"),
    [
        ("is_ego", "bool", False, True),
        ("meta_quality", "DOUBLE", 0.1, 0.2),
        ("meta_robot", "STRING[]", [], ["robot-a"]),
    ],
)
def test_metadata_publication_waits_by_key_without_ann(monkeypatch, field, kind, old, new):
    binding = profile(
        visibility_timeout=10,
        metadata_fields={field: {"type": kind, "metadata_key": "current", "missing": None}},
    )
    factory, ep = Factory(binding), episode()
    clock = [0.0]
    factory.client._clock = lambda: clock[0]
    ep.metadata["current"] = old
    embed(factory, ep, monkeypatch)
    key = next(iter(factory.service.docs))
    previous = deepcopy(factory.service.docs[key])
    factory.service.delay_writes = True
    sleeps = []

    def advance(seconds):
        clock[0] += seconds
        sleeps.append(seconds)
        if len(sleeps) == 1:
            factory.service.docs.update(factory.service.pending_updates)
            factory.service.pending_updates.clear()
            factory.service.query_fields[key] = previous["fields"]
        else:
            factory.service.query_fields.clear()

    factory.client._sleep = advance
    fresh = episode()
    fresh.metadata["current"] = new
    embed(factory, fresh, monkeypatch)
    assert not sleeps
    assert factory.client.metrics["query_rpc"] == 0
    factory.client.confirm_metadata(key, {}, {field: new})
    assert len(sleeps) == 1
    assert factory.service.docs[key]["fields"][field] == (int(new) if kind == "bool" else new)
    assert previous["vector"] == factory.service.docs[key]["vector"]
    assert (
        previous["fields"]["vector_digest"] == factory.service.docs[key]["fields"]["vector_digest"]
    )


def test_two_datasets_address_reuse_pass_restore_and_formal_parquet_readback(tmp_path, monkeypatch):
    from tests.lerobot_test_data import write_lerobot_dataset

    from recipe.common.storage import StoreSet, create_default_storage_registry
    from recipe.deployment.worker import WorkerOperatorResources
    from recipe.govern.checkpoint.result_shards import ResultShardFiles
    from recipe.govern.governance import GovernanceFormat, GovernancePublisher, read_governance_file
    from recipe.govern.operator_resources import OpenSearchResources, bind_opensearch_source
    from recipe.govern.pipeline.task_plan_store import TaskPlanStore
    from recipe.govern.stages.writers import GovernanceFinalizationSession

    roots = [tmp_path / "source" / name for name in ("a", "b")]
    for root in roots:
        write_lerobot_dataset(root, episode_count=2, video_key="camera")
    raw = deployment_document(tmp_path / "deployment", source=(tmp_path / "source").as_uri())
    deployment = DeploymentProfile.from_dict(raw)
    workers = WorkerOperatorResources(deployment.freeze(), create_default_storage_registry())
    factory = Factory()

    class LocalProtocolResources(OpenSearchResources):
        def __call__(self):
            assert self.datasets is not None
            factory.client.datasets = self.datasets
            return factory.client

    resources = LocalProtocolResources(factory.profile, workers)
    document = recipe_spec(scope="dataset", converge=True).to_dict()
    document["pipeline"][0]["video_embedding"]["aggregation"] = "mean"
    document["reader"]["paths"] = [str(root) for root in roots]
    document["reader"]["max_episodes_per_task"] = 1
    # Retain a Global result before the existing KEEP boundary as well.
    document["pipeline"].insert(
        1,
        {
            "opensearch_embedding_similarity": {
                "scope": "global",
                "feature_from": "pipeline.0.video_embedding",
                "top_k": 2,
            }
        },
    )
    spec = GovernSpec.from_dict(document)
    components = spec.bind(
        create_builtin_registry(
            opensearch_client_factory=resources, media_accessor_factory=workers.media_accessor
        )
    )
    reader = components.reader
    from recipe.common.storage import OutputRouter

    reader.configure_runtime_storage(
        stores=workers.source_stores(),
        router=OutputRouter(workers.source_stores()),
        deployment=deployment.freeze(),
    )
    source = (
        TaskPlanStore(tmp_path / "plan")
        .prepare(reader.freeze_task_plan(), memory_budget_bytes=0, persist=True)
        .source
    )
    bind_opensearch_source(components, source)
    assert len(resources.datasets) == 2
    embedding, global_op, dataset_op = components.operators
    embedding._backend_factory = lambda: lambda frames: [[1.0, 0.0] for frame in frames]
    for op in (embedding, global_op, dataset_op):
        op.setup_on_node()
        op.setup()
    schema, catalog_profile = components.recipe.resolve_governance_schema(components)
    assert {"global_topk_json", "dataset_topk_json"} <= {o.physical_name for o in schema.outputs}
    writer = components.writer
    writer.prepare_sealed_source(
        source,
        run_id="opensearch-local",
        governance_plan_fingerprint="a" * 64,
        governance_schema=schema,
        catalog_query_profile=catalog_profile,
    )
    publisher = GovernancePublisher(
        StoreSet({"datasets": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)}),
        scratch_root=tmp_path / "scratch",
    )
    session = GovernanceFinalizationSession(writer, publisher=publisher)
    stored_global = {}
    all_results = []
    relay = ResultShardFiles(tmp_path / "checkpoint", run_id="opensearch-local")
    for manifest in source.manifests:
        pending = []
        for ref_task in source.iter_dataset_tasks(manifest):
            task = reader.read_episode_task(ref_task)
            ep = task.episodes[0]
            assert ep.source_ref.data_version is None and not ep.source_ref.media_refs
            baseline = capture_episode_baseline(ep)
            embedding.process(task)
            producer = ep.metadata["operator_results"][embedding.name]
            # Give the protocol response a compatible sealed historical neighbor.
            original = ep.metadata["operator_results"].get("video_embedding")
            ep.metadata["operator_results"]["video_embedding"] = producer
            factory.service.hits = [hit(factory, ep)]
            if original is None:
                del ep.metadata["operator_results"]["video_embedding"]
            global_op.process(task)
            state = capture_episode_state(ep, baseline, metadata_keys=())
            assert '"embedding":' not in json.dumps(state)
            stored_global[ep.episode_uid] = next(
                a.value
                for a in ep.attributes
                if a.stage_name == global_op.name and a.name == "topk_json"
            )
            pending.append((ref_task, state))
        # This is the existing per-Dataset Pass 1 boundary; all vectors were confirmed.
        for ref_task, state in reversed(pending):
            task = reader.read_episode_task(ref_task)
            ep = task.episodes[0]
            restore_episode_state(ep, state)
            feature_space = ep.metadata["operator_results"][embedding.name]["feature_space_id"]
            factory.service.hits = [
                {"id": key, "fields": doc["fields"], "score": 1.0}
                for key, doc in factory.service.docs.items()
                if doc["fields"]["dataset_path"] == ep.source_ref.dataset_uri
                and doc["fields"]["episode_index"] != int(ep.source_ref.episode_key)
                and doc["fields"]["algorithm_id"] == feature_space
            ]
            dataset_op.process(task)
            assert ep.is_active
            result = writer.process(task)
            descriptor = relay.write(
                (result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64
            )
            (result,) = relay.iter_results(descriptor)
            assert result.rows[0].source_ref == ep.source_ref
            assert (
                result.rows[0].output_mapping["global_topk_json"] == stored_global[ep.episode_uid]
            )
            all_results.append(result)
            session.append(result)
        session.complete_dataset(manifest.dataset_id)
    output = session.finish()
    assert len(output.datasets) == 2 and len(all_results) == 4
    for root in roots:
        path = root / "meta/roboflywheel/governance/opensearch-local.parquet"
        _, rows = read_governance_file(path, storage_format=GovernanceFormat.PARQUET)
        assert len(rows) == 2
        for row in rows:
            values = row.output_mapping
            assert (
                json.loads(values["global_topk_json"])["matches"][0]["similarity"] == 0.987654321234
            )
            assert (
                json.loads(values["dataset_topk_json"])["stored_k"]
                == values["dataset_topk_count"]
                == 1
            )
    # URI-based reuse deliberately does not pre-stat video payloads.
    assert all(
        not ref.source_ref.media_refs
        for task in source.iter_dataset_tasks(source.manifests[0])
        for ref in task.episode_refs
    )
    workers.source_stores().close()


def test_actual_retrieval_waits_only_for_missing_committed_keys():
    factory = Factory(profile(visibility_timeout=1))
    fields = _write_fields()
    document = factory.client.write(fields, [1.0, 0.0])
    clock = [0.0]
    factory.client._clock = lambda: clock[0]
    requests = []
    original = factory.client.fetch

    def fetch(ids):
        requests.append(list(ids))
        return original(ids)

    factory.client.fetch = fetch

    def publish(seconds):
        clock[0] += seconds
        factory.service.docs["later"] = {**document, "id": "later"}

    factory.client._sleep = publish
    documents = factory.client.wait_for_documents([fields["vector_id"], "later"])
    assert set(documents) == {fields["vector_id"], "later"}
    assert requests == [[fields["vector_id"], "later"], ["later"]]
    assert factory.client.metrics["query_rpc"] == 0


def test_missing_committed_key_has_a_bounded_wait_and_never_means_no_duplicates():
    factory = Factory(profile(visibility_timeout=0.1, visibility_poll_seconds=0.05))
    clock, sleeps = [0.0], []
    factory.client._clock = lambda: clock[0]

    def advance(seconds):
        clock[0] += seconds
        sleeps.append(seconds)

    factory.client._sleep = advance
    with pytest.raises(TimeoutError, match="committed vectors are not readable"):
        factory.client.wait_for_documents(["missing"])
    assert sleeps == [0.05, 0.05]
    assert factory.client.metrics["fetch_rpc"] == 3
    assert factory.client.metrics["query_rpc"] == 0


@pytest.mark.parametrize("scope,revision", [("dataset", "2"), ("global", None)])
def test_similarity_scope_revision_is_in_plan_even_after_another_converge(scope, revision):
    factory = Factory()
    plan = recipe_spec(scope=scope, converge=scope == "dataset").compile_plan(
        create_builtin_registry(opensearch_client_factory=factory)
    )
    names = [
        stage.component_implementation
        for stage in plan.stages
        if "OpenSearchEmbeddingSimilarityOperator" in stage.component_implementation
    ]
    assert names
    assert all(name.endswith("@2") if revision else "@" not in name for name in names)
