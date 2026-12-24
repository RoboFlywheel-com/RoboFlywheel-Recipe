from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import pytest

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.conditional import StageCondition, StageExecutionRule
from recipe.common.media import MediaAccessor
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.executor.ray_data import is_actor_stage
from recipe.govern.stages.operators import video_embedding
from recipe.govern.stages.operators._video import SampledVideoFrames
from recipe.govern.stages.operators.video_embedding import (
    VideoEmbeddingOperator as _VideoEmbeddingOperator,
)

cv2 = import_module("cv2")
np = import_module("numpy")
_DEFAULT_INDEX_METADATA = {
    "model_id": "local-model",
    "base_url": "https://example.invalid",
    "frame_rate": 1.0,
    "image_size": 224,
}


@pytest.mark.parametrize(
    "kind,key",
    [
        ("tags", "video_embedding_evaluated"),
        ("attributes", "video_embedding_feature_space_id"),
        ("attributes", "video_embedding_output_mode"),
        ("attributes", "video_embedding_result_schema_version"),
    ],
)
def test_retired_embedding_outputs_are_rejected_during_configuration(kind, key):
    from recipe.common.core.errors import ConfigurationError
    from recipe.govern.registry import create_builtin_registry
    from recipe.govern.spec import GovernSpec

    output = {"key": key} if kind == "tags" else {"key": key, "type": "string"}
    spec = GovernSpec.from_dict(
        {
            "name": "embedding-output-contract",
            "reader": {"type": "lerobot", "paths": ["/not-read"]},
            "pipeline": [
                {
                    "video_embedding": {
                        "model_id": "local-model",
                        "base_url": "https://example.invalid",
                    },
                    "outputs": {kind: [output]},
                }
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )
    with pytest.raises(ConfigurationError, match="exposes only"):
        spec.validate_registry(create_builtin_registry(), require_runtime_bindings=False)


VideoEmbeddingOperator = partial(
    _VideoEmbeddingOperator,
    model_id=_DEFAULT_INDEX_METADATA["model_id"],
    base_url=_DEFAULT_INDEX_METADATA["base_url"],
)


class _FakeLease:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> _FakeLease:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeMediaAccessor:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[str, str]] = []

    def acquire(self, episode: Episode, stream: str) -> _FakeLease:
        self.calls.append((episode.episode_uid, stream))
        return _FakeLease(self.path)


class RecordingCoordinator:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.submissions: list[dict[str, object]] = []

    def submit_episode(self, **submission: object) -> dict[str, int]:
        self.submissions.append(submission)
        if self.error is not None:
            raise self.error
        vectors = cast(dict[str, list[float]], submission["vectors"])
        return {stream: index + 10 for index, stream in enumerate(vectors)}


def test_conditional_skip_notifies_faiss_without_setup_or_media_io(tmp_path):
    coordinator = RecordingCoordinator()
    operator = VideoEmbeddingOperator(output_mode="faiss", faiss_index_coordinator=coordinator)
    task = _video_task(tmp_path / "never-read.avi")
    episode = task.episodes[0]
    episode.record_score("ratio", 0.05, stage_name="A")
    episode.record_passed("A")
    operator.execution_rule = StageExecutionRule(
        ("A",), StageCondition("A", "score", "ratio", 0.2, 1.0), "skip_stage"
    )
    result = operator.process_task(task)
    assert result.task_id == task.task_id
    assert episode.is_active
    assert len(coordinator.submissions) == 1
    assert coordinator.submissions[0]["vectors"] == {}
    assert episode.governance[-1].outcome.value == "skipped"


def _recording_coordinator(error: Exception | None = None) -> Any:
    return RecordingCoordinator(error)


def _write_video(path: Path, values: list[int]) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (16, 12),
    )
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for value in values:
            writer.write(np.full((12, 16, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def _video_task(path: Path) -> EpisodeTask:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=path.parent.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    episode = Episode(
        EpisodeRef.from_source(source_ref),
        media={"camera": path.resolve().as_uri()},  # type: ignore[dict-item]
    )
    return EpisodeTask.from_episodes([episode])


def _episode_media(path: Path) -> EpisodeMedia:
    return EpisodeMedia(
        source_ref=ArtifactRef(
            location=StorageLocation(
                uri=path.resolve().as_uri(),
                backend=StorageBackend.POSIX,
                scope=StorageScope.NODE_LOCAL,
                role=StorageRole.ARTIFACT,
            ),
            kind="media",
            size_bytes=path.stat().st_size,
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
    )


def _two_stream_task(tmp_path: Path) -> EpisodeTask:
    path = tmp_path / "sample.avi"
    _write_video(path, [0, 40, 80])
    task = _video_task(path)
    task.episodes[0].media["wrist"] = path.resolve().as_uri()  # type: ignore[assignment]
    return task


def _fake_backend_factory() -> Callable[[Sequence[Any]], Sequence[Sequence[float]]]:
    return lambda frames: [[float(frame.mean()) + 1.0, 1.0] for frame in frames]


def test_video_embedding_requires_recipe_model_and_endpoint() -> None:
    with pytest.raises(TypeError, match="model_id"):
        _VideoEmbeddingOperator()  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="base_url"):
        _VideoEmbeddingOperator(model_id="recipe-model")  # type: ignore[call-arg]


def test_video_embedding_is_actor_and_constructor_does_not_create_client() -> None:
    def fail_if_loaded() -> Callable[[Sequence[Any]], Sequence[Sequence[float]]]:
        raise AssertionError("constructor created the client")

    operator = VideoEmbeddingOperator(
        streams=["camera"],
        _backend_factory=fail_if_loaded,
    )

    assert is_actor_stage(operator)
    assert operator._embed_batch is None


def test_video_embedding_normalizes_and_stores_one_vector_per_stream(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path, [0, 40, 80])
    task = _video_task(path)
    operator = VideoEmbeddingOperator(
        streams=["camera"],
        frame_rate=5.0,
        inference_batch_size=2,
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    result = task.episodes[0].metadata["operator_results"]["video_embedding"]
    assert result["success"] is True
    assert result["model"] == {
        "model_id": _DEFAULT_INDEX_METADATA["model_id"],
        "base_url": _DEFAULT_INDEX_METADATA["base_url"],
        "embedding_dim": 4,
    }
    assert result["error_message"] == ""
    (stream_result,) = result["streams"]
    assert stream_result["stream"] == "camera"
    assert stream_result["success"] is True
    assert stream_result["total_frames"] == 3
    assert stream_result["sampled_frame_indices"] == [0, 1, 2]
    assert stream_result["sampled_frame_count"] == 3
    assert np.linalg.norm(stream_result["embedding"]) == pytest.approx(1.0)
    assert stream_result["error_message"] == ""
    assert task.episodes[0].is_active
    assert "video_embedding_available" in task.episodes[0].tags
    assert "video_embedding_evaluated" not in task.episodes[0].tags


def test_video_embedding_materializes_remote_media(tmp_path: Path) -> None:
    path = tmp_path / "remote.avi"
    _write_video(path, [0, 40, 80])
    task = _video_task(path)
    task.episodes[0].media = {"camera": "oss://dataset/video.avi"}  # type: ignore[dict-item]
    accessor = _FakeMediaAccessor(path)
    operator = VideoEmbeddingOperator(
        streams=["camera"],
        frame_rate=5.0,
        media_accessor_factory=lambda: cast(MediaAccessor, accessor),
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    result = task.episodes[0].metadata["operator_results"]["video_embedding"]
    assert result["success"] is True
    assert accessor.calls == [(task.episodes[0].episode_uid, "camera")]


@pytest.mark.parametrize("failed_count", [1, 5, 6])
@pytest.mark.parametrize("output_mode", ["inline", "faiss"])
def test_transient_media_read_errors_use_task_episode_budget(tmp_path, failed_count, output_mode):
    from recipe.common.core import FailurePolicy, GovernanceOutcome
    from recipe.common.storage.errors import RetryableStorageError
    from recipe.executor.base import StageAdapter

    path = tmp_path / "sample.avi"
    _write_video(path, [40])

    class Accessor(_FakeMediaAccessor):
        def acquire(self, episode, stream):
            if int(episode.source_ref.episode_key) < failed_count:
                raise RetryableStorageError("OSS HEAD failed (status=503)")
            return super().acquire(episode, stream)

    episodes = [
        Episode(
            EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot_v21",
                    dataset_uri=tmp_path.as_uri(),
                    episode_key=str(index),
                    source_order=index,
                )
            ),
            media={"camera": path.as_uri()},
        )
        for index in range(100)
    ]
    task = EpisodeTask.from_episodes(episodes)
    coordinator = RecordingCoordinator() if output_mode == "faiss" else None
    stage = VideoEmbeddingOperator(
        streams=["camera"],
        output_mode=output_mode,
        faiss_index_coordinator=coordinator,
        media_accessor_factory=lambda: cast(MediaAccessor, Accessor(path)),
        _backend_factory=_fake_backend_factory,
    )
    stage.setup_on_node()
    stage.setup()
    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=1, max_failed_episode_ratio=0.05),
    ).process_batch([task])
    assert len(result.failures) == int(failed_count > 5)
    assert len(result.outputs) == int(failed_count <= 5)
    assert all(e.terminal_outcome is GovernanceOutcome.FAILED for e in episodes[:failed_count])
    assert all(e.is_active for e in episodes[failed_count:])
    assert all(
        '"category": "transient_io"' in e.governance[-1].message for e in episodes[:failed_count]
    )
    if coordinator is not None:
        assert len(coordinator.submissions) == len(episodes)
        assert sum(bool(item["failures"]) for item in coordinator.submissions) == failed_count


@pytest.mark.parametrize("budget", [None, 0.05])
@pytest.mark.parametrize(
    "error_name",
    ["StoragePermissionError", "StoragePreconditionFailedError", "RetryableStorageError"],
)
def test_media_read_error_boundaries(tmp_path, budget, error_name):
    from recipe.common.core import FailurePolicy
    from recipe.common.storage import errors
    from recipe.executor.base import StageAdapter

    path = tmp_path / "not-downloaded.avi"
    error_type = getattr(errors, error_name)

    class Accessor(_FakeMediaAccessor):
        def acquire(self, episode, stream):
            raise error_type("media access failed")

    task = _video_task(path)
    stage = VideoEmbeddingOperator(
        streams=["camera"],
        media_accessor_factory=lambda: cast(MediaAccessor, Accessor(path)),
        _backend_factory=_fake_backend_factory,
    )
    stage.setup_on_node()
    stage.setup()
    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=1, max_failed_episode_ratio=budget),
    ).process_batch([task])
    assert len(result.failures) == 1
    if error_name == "RetryableStorageError" and budget is not None:
        assert result.failures[0].error_type == "TaskStageFailureBudgetError"
    else:
        assert result.failures[0].error_type == error_name


def test_storage_error_after_media_acquisition_is_not_tolerated(tmp_path):
    from recipe.common.core import FailurePolicy
    from recipe.common.storage.errors import RetryableStorageError
    from recipe.executor.base import StageAdapter

    path = tmp_path / "sample.avi"
    _write_video(path, [40])

    def backend():
        def fail(frames):
            raise RetryableStorageError("consumer storage failed")

        return fail

    task = _video_task(path)
    stage = VideoEmbeddingOperator(streams=["camera"], _backend_factory=backend)
    stage.setup_on_node()
    stage.setup()
    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=1, max_failed_episode_ratio=1),
    ).process_batch([task])
    assert len(result.failures) == 1
    assert result.failures[0].error_type == "RetryableStorageError"


def test_video_embedding_promotes_successful_decoder_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _two_stream_task(tmp_path)
    orders: list[str] = []

    def sample(*_args: object, **kwargs: object) -> SampledVideoFrames:
        backend = cast(str, kwargs["backend"])
        orders.append(backend)
        if backend == "opencv":
            raise RuntimeError("synthetic decoder failure")
        consume = cast(Callable[[Any], None], kwargs["consume"])
        consume(np.zeros((2, 2, 3), dtype=np.uint8))
        return SampledVideoFrames(
            1,
            (0,),
            (),
            5.0,
            backend,
        )

    monkeypatch.setattr("recipe.govern.stages.operators.video_embedding.consume_rgb_frames", sample)
    operator = VideoEmbeddingOperator(
        streams=["camera", "wrist"],
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    assert orders == ["opencv", "ffmpeg", "ffmpeg"]


def test_video_embedding_faiss_mode_writes_each_stream_without_inline_vectors(
    tmp_path: Path,
) -> None:
    coordinator = _recording_coordinator()
    task = _two_stream_task(tmp_path)
    operator = VideoEmbeddingOperator(
        streams=["camera", "wrist"],
        output_mode="faiss",
        faiss_index_coordinator=coordinator,
        frame_rate=5.0,
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    episode = task.episodes[0]
    result = episode.metadata["operator_results"]["video_embedding"]
    assert len(coordinator.submissions) == 1
    submission = coordinator.submissions[0]
    assert submission["dataset_uri"] == episode.source_ref.dataset_uri
    assert submission["episode_uid"] == episode.episode_uid
    assert submission["source_order"] == episode.source_ref.source_order
    vectors = cast(dict[str, list[float]], submission["vectors"])
    assert set(vectors) == {"camera", "wrist"}
    assert submission["failures"] == {}
    assert all(np.asarray(vector).dtype == np.float64 for vector in vectors.values())
    assert all(
        np.array_equal(np.asarray(vector), np.asarray(vector, dtype=np.float32))
        for vector in vectors.values()
    )
    assert all(np.linalg.norm(vector) == pytest.approx(1.0) for vector in vectors.values())
    assert submission["index_metadata"] == {
        "model_id": _DEFAULT_INDEX_METADATA["model_id"],
        "base_url": _DEFAULT_INDEX_METADATA["base_url"],
        "frame_rate": 5.0,
        "image_size": 224,
    }
    assert submission["index_fingerprint"] == operator._index_fingerprint()
    assert all("embedding" not in stream for stream in result["streams"])
    assert [stream["faiss_id"] for stream in result["streams"]] == [10, 11]


def test_video_embedding_faiss_mode_reports_failed_stream_without_vector(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path, [20])
    task = _video_task(path)
    coordinator = _recording_coordinator()
    operator = VideoEmbeddingOperator(
        streams=["camera", "missing"],
        output_mode="faiss",
        faiss_index_coordinator=coordinator,
        frame_rate=5.0,
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    submission = coordinator.submissions[0]
    assert set(cast(dict[str, object], submission["vectors"])) == {"camera"}
    assert submission["failures"] == {"missing": "data_invariant"}
    assert submission["index_metadata"] == {**_DEFAULT_INDEX_METADATA, "frame_rate": 5.0}
    streams = task.episodes[0].metadata["operator_results"]["video_embedding"]["streams"]
    assert all("embedding" not in stream for stream in streams)
    assert "faiss_id" not in streams[1]
    assert "does not provide media stream 'missing'" in streams[1]["error_message"]


@pytest.mark.parametrize("streams", [["missing"], None])
def test_video_embedding_faiss_mode_submits_completion_without_vectors(
    tmp_path: Path,
    streams: list[str] | None,
) -> None:
    task = _video_task(tmp_path / "unused.avi")
    if streams is None:
        task.episodes[0].media = {}
    coordinator = _recording_coordinator()
    operator = VideoEmbeddingOperator(
        streams=streams,
        output_mode="faiss",
        faiss_index_coordinator=coordinator,
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    assert coordinator.submissions[0]["vectors"] == {}
    assert coordinator.submissions[0]["failures"] == (
        {"missing": "data_invariant"} if streams else {}
    )
    assert coordinator.submissions[0]["index_metadata"] == _DEFAULT_INDEX_METADATA


def test_video_embedding_faiss_mode_does_not_publish_metadata_before_ack(
    tmp_path: Path,
) -> None:
    task = _two_stream_task(tmp_path)
    coordinator = _recording_coordinator(RuntimeError("coordinator failed"))
    operator = VideoEmbeddingOperator(
        streams=["camera", "wrist"],
        output_mode="faiss",
        faiss_index_coordinator=coordinator,
        frame_rate=5.0,
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    with pytest.raises(RuntimeError, match="coordinator failed"):
        operator.process(task)

    assert "video_embedding" not in task.episodes[0].metadata.get("operator_results", {})
    assert task.episodes[0].governance == []


def test_video_embedding_faiss_mode_completes_inactive_episode_then_records_skip(
    tmp_path: Path,
) -> None:
    task = _video_task(tmp_path / "unused.avi")
    episode = task.episodes[0]
    episode.mark_filtered("upstream_filter", "filtered upstream")
    coordinator = _recording_coordinator()
    operator = VideoEmbeddingOperator(
        output_mode="faiss",
        faiss_index_coordinator=coordinator,
        _backend_factory=_fake_backend_factory,
    )

    operator.process(task)

    assert coordinator.submissions == [
        {
            "dataset_uri": episode.source_ref.dataset_uri,
            "episode_uid": episode.episode_uid,
            "source_order": episode.source_ref.source_order,
            "vectors": {},
            "failures": {"__episode__": "upstream_inactive"},
            "index_fingerprint": operator._index_fingerprint(),
            "index_metadata": _DEFAULT_INDEX_METADATA,
        }
    ]
    assert episode.governance[-1].stage_name == "video_embedding"
    assert episode.governance[-1].outcome.value == "skipped"
    assert "video_embedding" not in episode.metadata.get("operator_results", {})


def test_video_embedding_faiss_mode_propagates_inactive_completion_ack_failure(
    tmp_path: Path,
) -> None:
    task = _video_task(tmp_path / "unused.avi")
    episode = task.episodes[0]
    episode.mark_filtered("upstream_filter", "filtered upstream")
    original_governance = list(episode.governance)
    operator = VideoEmbeddingOperator(
        output_mode="faiss",
        faiss_index_coordinator=_recording_coordinator(RuntimeError("coordinator failed")),
        _backend_factory=_fake_backend_factory,
    )

    with pytest.raises(RuntimeError, match="coordinator failed"):
        operator.process(task)

    assert episode.governance == original_governance
    assert "video_embedding" not in episode.metadata.get("operator_results", {})


def test_video_embedding_index_fingerprint_tracks_only_vector_semantics() -> None:
    base = VideoEmbeddingOperator(
        output_mode="faiss", faiss_index_coordinator=_recording_coordinator()
    )
    operationally_different = VideoEmbeddingOperator(
        output_mode="faiss",
        faiss_index_coordinator=_recording_coordinator(),
        inference_batch_size=1,
    )

    assert base._index_fingerprint() == operationally_different._index_fingerprint()
    assert (
        base._index_fingerprint()
        != VideoEmbeddingOperator(
            output_mode="faiss", faiss_index_coordinator=_recording_coordinator(), dimension=1024
        )._index_fingerprint()
    )

    assert (
        base._index_fingerprint()
        != VideoEmbeddingOperator(
            output_mode="faiss",
            faiss_index_coordinator=_recording_coordinator(),
            model_id="other-model",
        )._index_fingerprint()
    )
    assert (
        base._index_fingerprint()
        != VideoEmbeddingOperator(
            output_mode="faiss",
            faiss_index_coordinator=_recording_coordinator(),
            base_url="https://embedding.example/api/v1",
        )._index_fingerprint()
    )
    assert (
        base._index_fingerprint()
        != VideoEmbeddingOperator(
            output_mode="faiss",
            faiss_index_coordinator=_recording_coordinator(),
            frame_rate=2.0,
        )._index_fingerprint()
    )
    assert (
        base._index_fingerprint()
        != VideoEmbeddingOperator(
            output_mode="faiss",
            faiss_index_coordinator=_recording_coordinator(),
            image_size=336,
        )._index_fingerprint()
    )
    assert base._index_fingerprint() == operationally_different._index_fingerprint()


def test_video_embedding_preprocessing_is_part_of_vector_and_index_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operator = VideoEmbeddingOperator()
    algorithm_id = video_embedding.compute_algorithm_id(operator.vector_configuration())
    index_fingerprint = operator._index_fingerprint()

    monkeypatch.setattr(video_embedding, "_PREPROCESSING", "bicubic-center-crop-jpeg90-rgb-v1")

    assert video_embedding.compute_algorithm_id(operator.vector_configuration()) != algorithm_id
    assert operator._index_fingerprint() != index_fingerprint


@pytest.mark.parametrize("count", [1, 2, 17, 200])
def test_temporal_ab3_matches_unprojected_experiment(count):
    values = np.random.default_rng(20261127).normal(size=(count, 512))
    normalized = values / np.linalg.norm(values, axis=1, keepdims=True)
    weights = -np.sqrt(2) * np.cos(np.pi * (np.arange(count) + 0.5) / count)
    expected = np.concatenate(
        [
            normalized.mean(axis=0),
            3 * np.einsum("n,nd->d", weights, normalized) / count,
        ]
    )
    expected /= np.linalg.norm(expected)
    actual = video_embedding._aggregate_embeddings(values.tolist())
    assert len(actual) == 1024
    np.testing.assert_array_equal(actual, expected.astype(np.float32))
    assert np.linalg.norm(actual) == pytest.approx(1.0)


def test_temporal_ab3_preserves_mean_and_changes_temporal_sign_when_reordered():
    values = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    first = np.array(video_embedding._aggregate_embeddings(values))
    reverse = np.array(video_embedding._aggregate_embeddings(values[::-1]))
    np.testing.assert_allclose(first[:2], reverse[:2])
    np.testing.assert_allclose(first[2:], -reverse[2:])
    assert float(np.einsum("i,i->", first, reverse)) < 0.99


def test_temporal_ab3_and_mean_have_distinct_vector_and_index_identity():
    temporal = VideoEmbeddingOperator(dimension=512)
    mean = VideoEmbeddingOperator(dimension=1024, aggregation="mean")
    assert temporal.output_dimension == mean.output_dimension == 1024
    assert temporal._feature_space_id(["camera"]) != mean._feature_space_id(["camera"])
    assert temporal._index_fingerprint() != mean._index_fingerprint()


def test_temporal_ab3_is_default_and_unknown_aggregation_is_rejected():
    operator = VideoEmbeddingOperator(dimension=512)
    assert operator.dimension == 512
    assert operator.output_dimension == 1024
    assert operator.aggregation == "temporal_ab3"
    with pytest.raises(ValueError, match="aggregation"):
        VideoEmbeddingOperator(aggregation="unknown")


def test_explicit_mean_retains_previous_float32_algorithm():
    values = np.array([[1.0, 0.0], [0.2, 0.9]], dtype=np.float32)
    normalized = values / np.linalg.norm(values, axis=1, keepdims=True)
    expected = normalized.mean(axis=0)
    expected /= np.linalg.norm(expected)
    actual = video_embedding._aggregate_embeddings(values.tolist(), "mean")
    np.testing.assert_array_equal(actual, expected)


def test_video_embedding_metadata_matches_faiss_consumer_schema():
    from recipe.govern.vector.faiss_index import normalize_faiss_operator_metadata

    operator = VideoEmbeddingOperator(
        output_mode="faiss", faiss_index_coordinator=_recording_coordinator()
    )
    assert (
        normalize_faiss_operator_metadata(
            operator._index_metadata(),
            operator_fingerprint=operator._index_fingerprint(),
            expected_episode_uids=("ep",),
        )
        == operator._index_metadata()
    )


def test_video_embedding_metadata_is_accepted_by_real_faiss_consumer():
    pytest.importorskip("faiss")
    from recipe.govern.vector.faiss_index import FaissDatasetPlan
    from recipe.govern.vector.faiss_ray import _FaissActorImpl

    operator = VideoEmbeddingOperator(
        output_mode="faiss", faiss_index_coordinator=_recording_coordinator()
    )
    actor = _FaissActorImpl(
        FaissDatasetPlan("dataset", "file:///dataset", "run", ("ep",)),
        lambda: pytest.fail("submission unexpectedly published an artifact"),
    )
    try:
        result = actor.submit_episode(
            {
                "episode_uid": "ep",
                "source_order": 0,
                "vectors": {"camera": [1.0] + [0.0] * 1023},
                "failures": {},
                "index_fingerprint": operator._index_fingerprint(),
                "index_metadata": operator._index_metadata(),
            }
        )
        assert set(result) == {"camera"}
        assert actor._index._dimension == 1024
    finally:
        actor.close()


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"output_mode": "other"}, "output_mode"),
        ({"faiss_index_type": "ivf"}, "faiss_index_type"),
        ({"output_mode": "faiss"}, "faiss_index_coordinator"),
    ],
)
def test_video_embedding_rejects_invalid_output_configuration(
    parameters: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        VideoEmbeddingOperator(**cast(Any, parameters))


@pytest.mark.parametrize("output_mode", ["inline", "faiss"])
def test_video_embedding_declares_external_api_side_effects(output_mode: str) -> None:
    operator = VideoEmbeddingOperator(
        output_mode=output_mode,
        faiss_index_coordinator=_recording_coordinator() if output_mode == "faiss" else None,
    )

    assert operator.properties.has_side_effects is True
    assert operator.properties.deterministic is False
    assert operator.properties.idempotent is False
    assert operator.properties.allows_retry is False


def test_video_embedding_reports_missing_stream_without_filtering_episode(
    tmp_path: Path,
) -> None:
    task = _video_task(tmp_path / "unused.avi")
    operator = VideoEmbeddingOperator(
        streams=["missing"],
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    result = task.episodes[0].metadata["operator_results"]["video_embedding"]
    assert result["success"] is False
    assert result["model"]["embedding_dim"] == 0
    assert result["streams"][0]["success"] is False
    assert "does not provide media stream 'missing'" in result["error_message"]
    assert task.episodes[0].is_active


def test_video_embedding_decode_failure_with_episode_media_stores_uri(
    tmp_path: Path,
) -> None:
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"not a video")
    task = _video_task(path)
    task.episodes[0].media = {"camera": _episode_media(path)}
    operator = VideoEmbeddingOperator(
        streams=["camera"],
        _backend_factory=_fake_backend_factory,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    result = task.episodes[0].metadata["operator_results"]["video_embedding"]
    assert result["success"] is False
    assert result["streams"][0]["video_uri"] == path.resolve().as_uri()
    assert task.episodes[0].terminal_outcome.value == "failed"


@pytest.mark.parametrize("semantics", [None, {"main_video_view": []}])
def test_video_embedding_defaults_to_first_source_view(tmp_path: Path, semantics) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path, [20])
    task = _video_task(path)
    task.episodes[0].media = {
        "z_camera": path.resolve().as_uri(),  # type: ignore[dict-item]
        "a_camera": path.resolve().as_uri(),  # type: ignore[dict-item]
    }
    if semantics is not None:
        task.episodes[0].metadata["dataset_operator_results"] = {
            "dataset_semantic_parsing": semantics
        }
    operator = VideoEmbeddingOperator(_backend_factory=_fake_backend_factory)
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    streams = task.episodes[0].metadata["operator_results"]["video_embedding"]["streams"]
    assert [result["stream"] for result in streams] == ["z_camera"]


def test_video_embedding_prefers_semantic_main_streams_when_unconfigured(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.avi"
    _write_video(path, [20])
    task = _video_task(path)
    episode = task.episodes[0]
    episode.media = {
        "a_camera": path.resolve().as_uri(),  # type: ignore[dict-item]
        "z_camera": path.resolve().as_uri(),  # type: ignore[dict-item]
    }
    episode.metadata = {
        "dataset_operator_results": {
            "dataset_semantic_parsing": {
                "main_video_view": [
                    {"key_name": "raw_main_camera", "type": "image", "distort": "common"},
                    {"key_name": "a_camera", "type": "image", "distort": "common"},
                ]
            }
        },
        "source_to_episode_fields": {"raw_main_camera": "z_camera"},
    }
    operator = VideoEmbeddingOperator(_backend_factory=_fake_backend_factory)
    operator.setup_on_node()
    operator.setup()

    operator.process(task)

    streams = episode.metadata["operator_results"]["video_embedding"]["streams"]
    assert [result["stream"] for result in streams] == ["z_camera"]


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"streams": []}, "streams"),
        ({"streams": [""]}, "streams"),
        ({"model_id": ""}, "model_id"),
        ({"base_url": ""}, "base_url"),
        ({"api_key_env": ""}, "api_key_env"),
        ({"frame_rate": 0}, "frame_rate"),
        ({"frame_rate": float("inf")}, "frame_rate"),
        ({"image_size": 0}, "image_size"),
        ({"inference_batch_size": 0}, "inference_batch_size"),
        ({"inference_batch_size": 11}, "inference_batch_size"),
        ({"timeout": 0}, "timeout"),
        ({"max_retries": -1}, "max_retries"),
    ],
)
def test_video_embedding_rejects_invalid_configuration(
    parameters: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        VideoEmbeddingOperator(**cast(Any, parameters))


def test_video_embedding_uses_no_gpu_for_external_service() -> None:
    operator = VideoEmbeddingOperator()

    assert operator.resources.gpu_memory_gb is None


def test_video_embedding_requires_worker_setup_before_processing(tmp_path: Path) -> None:
    operator = VideoEmbeddingOperator(_backend_factory=_fake_backend_factory)

    with pytest.raises(RuntimeError, match=r"setup\(\) must run"):
        operator.process(_video_task(tmp_path / "unused.avi"))
