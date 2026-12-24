"""Temporal embedding evidence and real local media lifecycle regression tests."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.common.media import MediaAccessor
from recipe.common.media.dedup_verification import DedupVerificationConfig, match_seconds_for_pair
from recipe.common.storage import (
    PosixArtifactStore,
    StorageScope,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
)
from recipe.govern.stages.converge.dataset_embedding_dedup import VectorReference
from recipe.govern.stages.operators import video_embedding
from recipe.govern.stages.operators.embedding_dedup_verification import (
    _EmbeddingSequenceVerifier,
    _verification_holdout_decision,
    _verification_local_path,
    _verification_proposals,
    _VerificationSearchConfig,
)


def _sequence(*, vectors=None, times=None):
    vectors = np.eye(16) if vectors is None else np.asarray(vectors)
    times = np.arange(len(vectors), dtype=float) if times is None else np.asarray(times)
    return {"times": times, "vectors": vectors, "ranges": [(times[0], times[-1] + 1)]}


@pytest.fixture
def config():
    # Low-level proposal functions take an already resolved duration.
    return DedupVerificationConfig(enabled=True, min_match_seconds=5).to_dict()


def _holdout(a, b, speed, offset, config):
    return _verification_holdout_decision(
        a, b, {"speed": speed, "offset": offset}, _VerificationSearchConfig(config)
    )["confirmed"]


@pytest.mark.parametrize("speed,offset", [(1.0, 0.0), (1.1, 0.0), (0.8, 0.0), (1.0, 7.0)])
def test_temporal_proposal_fits_same_crop_and_speed_clocks(config, speed, offset):
    left = _sequence()
    # A seven-second crop starts at original frame 7, with a new zero-based clock.
    if offset:
        left = _sequence(vectors=np.eye(16)[7:], times=np.arange(9, dtype=float))
        right = _sequence()
    else:
        right = _sequence(times=np.arange(16, dtype=float) * speed)
    proposals = _verification_proposals(left, right, config)
    assert proposals
    assert proposals[0]["speed"] == pytest.approx(speed)
    assert proposals[0]["offset"] == pytest.approx(offset)
    assert proposals[0]["end"] - proposals[0]["start"] >= config["min_match_seconds"]
    # Different timestamps exercise the frozen fitted clock, without refitting.
    holdout_times = np.arange(16, dtype=float) * 0.45 + 0.25
    a = _sequence(times=holdout_times)
    b = _sequence(times=holdout_times * speed + offset)
    assert _holdout(a, b, speed, offset, config)


def test_local_path_is_monotone_and_contrast_is_not_a_hard_gate(config):
    path, score = _verification_local_path(np.eye(16), config)
    np.testing.assert_array_equal(path, np.column_stack([np.arange(16), np.arange(16)]))
    assert score > 0
    assert np.all(np.diff(path, axis=0) > 0)
    path, score = _verification_local_path(np.ones((16, 16)), config)
    assert len(path) == 16
    assert score > 0
    static = _sequence(vectors=np.tile(np.eye(16)[0], (16, 1)))
    assert _verification_proposals(static, static, config)
    fine = {**static, "times": np.arange(16) / 3}
    assert _holdout(fine, fine, 1, 0, config)


@pytest.mark.parametrize("kind", ["reverse", "shuffle", "intro_only"])
def test_temporal_holdout_rejects_reordering_and_partial_intro(config, kind):
    vectors = np.eye(16)
    if kind == "reverse":
        other = vectors[::-1]
    elif kind == "shuffle":
        other = vectors[np.random.default_rng(42).permutation(16)]
    else:
        other = vectors.copy()
        other[5:] = np.roll(vectors[5:], 1, axis=0)
    a, b = _sequence(), _sequence(vectors=other)
    assert not _holdout(a, b, 1, 0, config)
    if kind == "reverse":
        assert not _verification_proposals(a, b, config)


@pytest.mark.parametrize("fault", ["repeated_query_pts", "repeated_match_pts", "clock_drift"])
def test_holdout_rejects_duplicate_pts_and_unfitted_clock(config, fault):
    a, b = _sequence(), _sequence()
    if fault == "repeated_query_pts":
        a["times"][8] = a["times"][7]
    elif fault == "repeated_match_pts":
        b["times"][8] = b["times"][7]
    else:
        b["times"] += 0.75
    assert not _holdout(a, b, 1, 0, config)


@pytest.mark.parametrize("matrix", [np.empty((0, 0)), np.ones(4), np.full((4, 4), np.nan)])
def test_local_alignment_rejects_malformed_similarity(matrix, config):
    with pytest.raises(DataInvariantError, match="finite similarity matrix"):
        _verification_local_path(matrix, config)


@pytest.mark.parametrize(
    "shorter,expected", [(3.0, 1.5), (6.0, 3.0), (19.98, 9.99), (20.0, 10.0), (25.0, 10.0)]
)
def test_pair_duration_is_symmetric_and_preserves_custom_settings(shorter, expected):
    for a, b in [(shorter, 30.0), (30.0, shorter)]:
        assert match_seconds_for_pair(a, b) == 5.0
        assert match_seconds_for_pair(a, b, robot=True) == pytest.approx(expected)
        assert match_seconds_for_pair(a, b, robot=True, min_match_seconds=5) == 5.0
        assert match_seconds_for_pair(
            a, b, min_match_seconds=10, min_match_fraction=0.5
        ) == pytest.approx(expected)
        assert match_seconds_for_pair(a, b, min_match_seconds=7.0) == 7.0


def _write_video(path: Path, fps: int = 12, *, seconds: int = 16, patch: bool = False) -> None:
    """Generate one distinct luminance per second."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(seconds * fps):
            pixels = np.full((48, 64, 3), 20 + 14 * (index // fps), dtype=np.uint8)
            if patch:
                # Preserve average luminance while moving localized visual evidence.
                pixels[12:24, 16:32] = [0, pixels[0, 0, 0], 255]
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class _FrameEmbeddings:
    """Deterministic test embeddings; no credentials or network service."""

    def __init__(self):
        self.batches = []
        self.fail = False

    def __call__(self, frames):
        if self.fail:
            raise RuntimeError("embedding transport unavailable")
        self.batches.append(len(frames))
        indices = [int(np.clip(np.rint((frame.mean() - 20) / 14), 0, 15)) for frame in frames]
        return np.eye(16)[indices].tolist()


@pytest.fixture(params=[6, 12])
def local_verifier(tmp_path, monkeypatch, request):
    config = DedupVerificationConfig(enabled=True).to_dict()
    paths = [tmp_path / f"{name}.mp4" for name in ("query", "dataset", "global")]
    for path in paths:
        _write_video(path, request.param)
    client = _FrameEmbeddings()
    monkeypatch.setattr(video_embedding, "DashScopeEmbeddingClient", lambda **kwargs: client)
    stores = StoreSet(
        {"source": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)},
        transfer_budget=TransferBudget(TransferStorageProfile()),
    )
    closes = []
    close = StoreSet.close

    def tracked_close(self, **kwargs):
        if self is stores:
            closes.append(True)
        close(self, **kwargs)

    monkeypatch.setattr(StoreSet, "close", tracked_close)
    acquired = []
    directories = {}
    acquire = MediaAccessor.acquire

    def tracked_acquire(self, episode, key, **kwargs):
        uri = episode.media[key].source_ref.location.uri
        acquired.append(uri)
        directories[uri] = self._source_files.root
        return acquire(self, episode, key, **kwargs)

    monkeypatch.setattr(MediaAccessor, "acquire", tracked_acquire)
    producer = {
        "model_id": "test-frame-embeddings",
        "base_url": "https://unused.invalid",
        "api_key_env": "UNUSED_TEST_KEY",
        "image_size": 48,
        "dimension": 16,
        "timeout": 1,
        "max_retries": 0,
        "inference_batch_size": 8,
    }
    verifier = _EmbeddingSequenceVerifier(config, producer, lambda: stores)
    references = [
        VectorReference(str(i), path.as_uri(), "test-algorithm", tmp_path.as_uri(), i, "camera")
        for i, path in enumerate(paths)
    ]
    try:
        yield verifier, references, client, acquired, closes, directories
    finally:
        verifier.close()
        stores.close()


def test_automatic_duration_is_scoped_to_robot_fallback(local_verifier, tmp_path):
    verifier, (query, short, _), *_ = local_verifier
    _write_video(tmp_path / "dataset.mp4", seconds=4)
    verdict, evidence = verifier.verify_robot(query, short, {})
    assert verdict == "confirmed"
    assert evidence["conflict_ratio"] == 0
    assert verifier(query, short) == "rejected"


def test_short_candidate_uses_pair_duration_without_changing_cached_query(local_verifier, tmp_path):
    verifier, (query, short, other), *_ = local_verifier
    verifier.config.update(min_match_seconds=10, min_match_fraction=0.5, spatial_diagnostics=True)
    _write_video(tmp_path / "dataset.mp4", seconds=4)
    assert verifier(query, short) == "confirmed"
    assert 2 <= verifier._last_traces[-1]["coverage"] < 5
    assert verifier(short, query) == "confirmed"
    assert verifier.config["min_match_seconds"] == 10
    assert verifier(query, other) == "confirmed"
    assert verifier._last_traces[-1]["coverage"] >= 10
    assert verifier._last_traces[-1]["spatial"]["conflict_ratio"] == 0


def test_fixed_duration_and_observation_do_not_override_temporal_result(local_verifier, tmp_path):
    verifier, (query, short, other), *_ = local_verifier
    verifier.config.update(spatial_diagnostics=True)
    _write_video(tmp_path / "dataset.mp4", seconds=4)
    assert verifier(query, short) == "rejected"
    assert all("spatial" not in t for t in verifier._last_traces)
    assert verifier(query, other) == "confirmed"
    trace = verifier._last_traces[-1]
    assert trace["spatial"]["frames"] == trace["pairs"]
    assert trace["spatial"]["by_bin"] == [0] * 5
    assert "veto" not in trace["spatial"]


def test_actual_media_query_cache_is_shared_across_dataset_and_global(local_verifier):
    verifier, (query, dataset, global_ref), client, acquired, closes, _ = local_verifier
    assert verifier(query, dataset) == "confirmed"
    cached_query = verifier._cache[query.video_uri]
    first_batches = len(client.batches)
    assert verifier(query, global_ref) == "confirmed"
    assert verifier._cache[query.video_uri] is cached_query
    assert acquired.count(query.video_uri) == 1
    assert acquired.count(dataset.video_uri) == 1
    assert acquired.count(global_ref.video_uri) == 1
    assert len(client.batches) > first_batches  # Independent holdout still runs.
    directories = [Path(item["temporary"].name) for item in verifier._cache.values()]
    assert all(directory.is_dir() for directory in directories)
    verifier.close()
    assert not verifier._cache
    assert verifier._bytes == 0
    assert verifier._client is None
    assert closes == []
    assert all(not directory.exists() for directory in directories)


def test_coarse_sampling_omits_legal_tail_without_a_ceil_frame(local_verifier, tmp_path):
    from fractions import Fraction

    verifier, _, client, _, _, _ = local_verifier
    path = tmp_path / "fractional-fps.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(30000, 1001))
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(300):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), index % 255, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    reference = VectorReference(
        "fractional", path.as_uri(), "test-algorithm", tmp_path.as_uri(), 0, "camera"
    )
    item = verifier._video(reference)
    assert item["duration"] == pytest.approx(10.01)
    assert len(item["times"]) == 10
    assert np.isfinite(item["times"]).all()
    assert item["times"][-1] < 10
    assert sum(client.batches) == 10


def test_actual_media_failure_propagates_and_close_releases_query(local_verifier):
    verifier, (query, candidate, _), client, acquired, closes, directories = local_verifier
    cached = verifier._video(query)
    query_directory = Path(cached["temporary"].name)
    client.fail = True
    with pytest.raises(RuntimeError, match="embedding transport unavailable"):
        verifier(query, candidate)
    assert verifier._cache[query.video_uri] is cached
    assert candidate.video_uri not in verifier._cache
    assert not directories[candidate.video_uri].exists()
    assert acquired.count(query.video_uri) == 1
    verifier.close()
    assert closes == []
    assert not query_directory.exists()
    assert not verifier._cache


def test_task_cleanup_preserves_shared_sources_for_next_task(local_verifier):
    verifier, (query, candidate, _), _, _, closes, directories = local_verifier
    stores = verifier._stores_factory()
    assert verifier(query, candidate) == "confirmed"
    verifier.close()
    assert not closes
    assert all(not path.exists() for path in directories.values())
    assert stores.transfer_budget is not None
    with stores.transfer_budget.request():
        pass
    following = _EmbeddingSequenceVerifier(
        verifier.config, verifier.producer, verifier._stores_factory
    )
    try:
        assert following(query, candidate) == "confirmed"
    finally:
        following.close()
    assert not closes
    assert all(not path.exists() for path in directories.values())
    with stores.transfer_budget.request():
        pass
    stores.close()
    with (
        pytest.raises(RuntimeError, match="transfer budget is closed"),
        stores.transfer_budget.request(),
    ):
        pass


def test_cache_capacity_one_pins_query_until_pair_completes(local_verifier):
    verifier, (query, dataset, global_ref), _, acquired, _, directories = local_verifier
    verifier.config["max_cached_videos"] = 1
    assert verifier(query, dataset) == "confirmed"
    assert list(verifier._cache) == [query.video_uri]
    assert not directories[dataset.video_uri].exists()
    assert verifier(query, global_ref) == "confirmed"
    assert list(verifier._cache) == [query.video_uri]
    assert not directories[global_ref.video_uri].exists()
    assert acquired.count(query.video_uri) == 1


def test_post_sampling_failure_logs_error_instead_of_rejected(local_verifier, monkeypatch, caplog):
    from recipe.govern.stages.operators import embedding_dedup_verification as module

    verifier, (query, candidate, _), *_ = local_verifier

    def fail_alignment(*args):
        raise DataInvariantError("alignment failed after sampling")

    monkeypatch.setattr(module, "_verification_proposals", fail_alignment)
    caplog.set_level("INFO", logger=module.__name__)
    with pytest.raises(DataInvariantError, match="alignment failed after sampling"):
        verifier(query, candidate)
    records = [r.message for r in caplog.records if "dedup verification query=" in r.message]
    assert len(records) == 1
    assert "result=error" in records[0]


@pytest.mark.parametrize("fps", [2, 3])
def test_low_fps_without_independent_coverage_rejects_without_decoder_error(local_verifier, fps):
    verifier, (query, candidate, _), _, _, _, directories = local_verifier
    for reference in (query, candidate):
        _write_video(Path(reference.video_uri.removeprefix("file://")), fps)
    assert verifier(query, candidate) == "rejected"
    assert verifier._last_traces
    assert all(not trace["confirmed"] for trace in verifier._last_traces)
    assert any(
        trace["reason"] == "insufficient_independent_frames" for trace in verifier._last_traces
    )
    verifier.close()
    assert all(not path.exists() for path in directories.values())


def test_dense_search_discards_unavailable_final_frame_before_embedding(local_verifier):
    verifier, (query, _, _), client, *_ = local_verifier
    _write_video(Path(query.video_uri.removeprefix("file://")), 2)
    item = verifier._video(query)
    before = sum(client.batches)
    result = verifier._dense_sample(item, np.array([15.1, 15.6, 16.1]))
    np.testing.assert_array_equal(result["times"], [15.5])
    assert sum(client.batches) - before == 1


def test_independent_partner_uses_actual_a_pts_and_never_refits(local_verifier, monkeypatch):
    from recipe.govern.stages.operators import embedding_dedup_verification as module

    verifier, *_ = local_verifier
    calls = []

    def probe(path, targets):
        targets = np.asarray(targets)
        calls.append((path, targets.copy()))
        return targets + (0.02 if path == "a" else 0.01)

    def sample(path, targets, actual_times):
        return {
            "times": actual_times,
            "vectors": np.tile(np.eye(16)[0], (len(actual_times), 1)),
        }

    monkeypatch.setattr(verifier, "_probe_times", probe)
    monkeypatch.setattr(verifier, "_sample_cached", sample)
    proposal = {"speed": 1.1, "offset": 3.0, "start": 0.0, "end": 8.0}
    result = verifier._independent_holdout(
        {"path": "a"},
        {"path": "b", "duration": 40},
        proposal,
        [set(), set()],
        module._VerificationSearchConfig(dict(verifier.config, min_match_seconds=5)),
    )
    assert result["confirmed"]
    np.testing.assert_allclose(calls[1][1], (calls[0][1] + 0.02) * 1.1 + 3)
    assert result["proposal"] == proposal
    assert result["independent_search_overlap"] == 0


def test_parallel_loaders_and_requests_preserve_logging_scope(local_verifier, monkeypatch):
    from recipe.common.observability import (
        CorrelationContext,
        bind_log_context,
        current_correlation_context,
    )

    verifier, (query, candidate, _), client, *_ = local_verifier
    observed = []
    load = verifier._load_video

    def tracked_load(reference):
        observed.append(current_correlation_context())
        return load(reference)

    def infer(frames):
        observed.append(current_correlation_context())
        return client(frames)

    monkeypatch.setattr(verifier, "_load_video", tracked_load)
    verifier._client = infer
    context = CorrelationContext(run_id="parallel-log-scope", stage_name="dedup")
    with bind_log_context(context):
        assert verifier(query, candidate) == "confirmed"
    assert len(observed) > 2
    assert all(item == context for item in observed)
    assert current_correlation_context() is None


def test_parallel_requests_share_pair_bound_and_preserve_frame_order(local_verifier):
    import threading
    import time

    verifier, (query, candidate, _), _, _, _, _ = local_verifier
    verifier._prepare_resources()
    active, peak = 0, 0
    lock = threading.Lock()
    completions = []
    delegate = _FrameEmbeddings()

    def embeddings(frames):
        nonlocal active, peak
        label = round(float(frames[0].mean()), 1)
        with lock:
            active += 1
            peak = max(peak, active)
        # Make later batches complete before an earlier request.
        time.sleep(0.06 if label < 30 else 0.005)
        try:
            result = delegate(frames)
            with lock:
                completions.append(label)
            return result
        finally:
            with lock:
                active -= 1

    verifier._client = embeddings
    assert verifier(query, candidate) == "confirmed"
    assert 1 < peak <= verifier.config["max_in_flight_requests"]
    assert active == 0
    assert verifier._metrics["peak_in_flight"] == peak
    assert verifier._metrics["in_flight"] == 0
    assert all(
        verifier._metrics[key] >= 0
        for key in (
            "coarse_seconds",
            "alignment_seconds",
            "holdout_seconds",
            "decode_seconds",
            "request_seconds",
            "request_wait_seconds",
        )
    )
    assert completions
    for uri in (query.video_uri, candidate.video_uri):
        item = verifier._cache[uri]
        expected = np.floor(item["times"] + 1e-6).astype(int)
        np.testing.assert_array_equal(np.argmax(item["vectors"], axis=1), expected)
    verifier.close()
    assert verifier._pair_pool is None
    assert verifier._request_pool is None


def test_parallel_loader_failure_waits_for_peer_and_releases_media(local_verifier):
    import threading
    import time

    verifier, (query, candidate, _), _, _, closes, directories = local_verifier
    verifier._prepare_resources()
    peer_running = threading.Event()
    peer_finished = threading.Event()
    delegate = _FrameEmbeddings()
    calls = 0
    lock = threading.Lock()

    def embeddings(frames):
        nonlocal calls
        with lock:
            calls += 1
            ordinal = calls
        if ordinal == 1:
            assert peer_running.wait(timeout=3)
            raise RuntimeError("first concurrent request failed")
        peer_running.set()
        time.sleep(0.02)
        result = delegate(frames)
        peer_finished.set()
        return result

    verifier._client = embeddings
    with pytest.raises(RuntimeError, match="first concurrent request failed"):
        verifier(query, candidate)
    assert peer_finished.is_set()
    verifier.close()
    assert closes == []
    assert all(not path.exists() for path in directories.values())
    assert not verifier._cache


def test_request_width_one_keeps_serial_pair_processing(local_verifier):
    import threading

    original, (query, candidate, _), _, _, _, _ = local_verifier
    config = {**original.config, "max_in_flight_requests": 1}
    verifier = _EmbeddingSequenceVerifier(config, original.producer, original._stores_factory)
    verifier._prepare_resources()
    delegate = _FrameEmbeddings()
    active, peak = 0, 0
    lock = threading.Lock()

    def embeddings(frames):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            return delegate(frames)
        finally:
            with lock:
                active -= 1

    verifier._client = embeddings
    try:
        assert verifier(query, candidate) == "confirmed"
        assert peak == 1
        assert verifier._pair_pool is None
        assert verifier._request_pool is None
    finally:
        verifier.close()


def test_holdout_prefilter_preserves_original_valid_pts_and_reuses_embeddings(local_verifier):
    verifier, (query, candidate, _), client, *_ = local_verifier
    a, b = verifier._video(query), verifier._video(candidate)
    targets = np.arange(1 / 6, 15, 1 / 3)
    old_left, old_right = verifier._sample(a["path"], targets), verifier._sample(b["path"], targets)
    valid = np.array(
        [
            not np.any(np.isclose(t, a["times"], rtol=0, atol=1e-6))
            and not np.any(np.isclose(u, b["times"], rtol=0, atol=1e-6))
            for t, u in zip(old_left["times"], old_right["times"], strict=True)
        ]
    )
    last_a, last_b = -np.inf, -np.inf
    for index, (t, u) in enumerate(zip(old_left["times"], old_right["times"], strict=True)):
        if valid[index] and t > last_a and u > last_b:
            last_a, last_b = t, u
        else:
            valid[index] = False
    before = sum(client.batches)
    left, right = verifier._holdout_samples(a, b, targets, targets)
    assert sum(client.batches) - before == 2 * int(valid.sum())
    for expected, actual in ((old_left, left), (old_right, right)):
        np.testing.assert_array_equal(actual["times"], expected["times"][valid])
        np.testing.assert_array_equal(actual["vectors"], expected["vectors"][valid])
    assert verifier._metrics["filtered_before_embedding"] == 2 * int((~valid).sum())
    before = sum(client.batches)
    repeated = verifier._holdout_samples(a, b, targets, targets)
    assert sum(client.batches) == before
    assert verifier._metrics["frame_cache_hits"] == 2 * int(valid.sum())
    for expected, actual in zip((left, right), repeated, strict=True):
        np.testing.assert_array_equal(actual["vectors"], expected["vectors"])
    assert verifier._metrics["pts_probe_seconds"] > 0


def test_all_coarse_pts_are_excluded_before_model_calls(local_verifier):
    verifier, (query, candidate, _), client, *_ = local_verifier
    a, b = verifier._video(query), verifier._video(candidate)
    before = sum(client.batches)
    left, right = verifier._holdout_samples(a, b, np.arange(10.0), np.arange(10.0))
    assert sum(client.batches) == before
    assert len(left["times"]) == len(right["times"]) == 0
    assert not verifier._frame_cache
    assert verifier._metrics["filtered_pairs_before_embedding"] == 10
    assert verifier._metrics["filtered_before_embedding"] == 20


def test_frame_cache_obeys_combined_budget_and_video_eviction(local_verifier, monkeypatch):
    from recipe.govern.stages.operators import embedding_dedup_verification as module

    verifier, (query, candidate, _), _, *_ = local_verifier
    a, b = verifier._video(query), verifier._video(candidate)
    budget = verifier._bytes + 5 * (16 * 4 + 8)
    monkeypatch.setattr(module, "_VERIFICATION_VECTOR_BUDGET_BYTES", budget)
    targets = np.arange(1 / 6, 15, 1 / 3)
    assert len(verifier._holdout_samples(a, b, targets, targets)[0]["times"]) >= 3
    assert verifier._frame_cache
    assert verifier._frame_bytes + verifier._bytes <= budget
    assert len(verifier._frame_cache) <= 5
    verifier.config["max_cached_videos"] = 1
    verifier._trim_cache()
    assert query.video_uri not in verifier._cache
    assert not Path(a["temporary"].name).exists()
    assert all(key[1] != str(a["path"]) for key in verifier._frame_cache)
    verifier.close()
    assert verifier._frame_bytes == verifier._bytes == 0
    assert not verifier._frame_cache


def test_cached_sample_failure_does_not_admit_partial_results(local_verifier):
    verifier, (query, candidate, _), client, *_ = local_verifier
    a, _ = verifier._video(query), verifier._video(candidate)
    targets = np.array([0.25, 1.25, 2.25, 3.25])
    times = verifier._probe_times(a["path"], targets)
    client.fail = True
    with pytest.raises(RuntimeError, match="embedding transport unavailable"):
        verifier._sample_cached(a["path"], targets, times)
    assert not verifier._frame_cache
    assert verifier._frame_bytes == 0


def test_cached_sample_never_crosses_video_or_model_scope(local_verifier):
    verifier, (query, candidate, _), client, *_ = local_verifier
    a, b = verifier._video(query), verifier._video(candidate)
    targets = np.array([0.25, 1.25, 2.25])
    times = verifier._probe_times(a["path"], targets)
    before = sum(client.batches)
    verifier._sample_cached(a["path"], targets, times)
    assert sum(client.batches) - before == 3
    before = sum(client.batches)
    verifier._sample_cached(b["path"], targets, times)
    assert sum(client.batches) - before == 3
    other = _EmbeddingSequenceVerifier(
        verifier.config, {**verifier.producer, "model_id": "other-model"}, verifier._stores_factory
    )
    try:
        assert other._producer_identity != verifier._producer_identity
        assert not other._frame_cache
    finally:
        other.close()


def test_planned_pts_drift_is_rejected_before_model_calls(local_verifier):
    verifier, (query, _, _), client, *_ = local_verifier
    a = verifier._video(query)
    before = sum(client.batches)
    with pytest.raises(DataInvariantError, match="actual PTS changed"):
        verifier._sample(a["path"], [0.5], [0.6])
    assert sum(client.batches) == before


def test_active_pair_above_cache_budget_runs_without_retaining_frame_cache(
    local_verifier, monkeypatch
):
    from recipe.govern.stages.operators import embedding_dedup_verification as module

    verifier, (query, candidate, _), _, _, _, directories = local_verifier
    monkeypatch.setattr(module, "_VERIFICATION_VECTOR_BUDGET_BYTES", 1)
    assert verifier(query, candidate) == "confirmed"
    assert not verifier._cache
    assert not verifier._frame_cache
    assert verifier._frame_bytes == verifier._bytes == verifier._pinned_vector_bytes == 0
    assert all(not path.exists() for path in directories.values())


def test_full_pair_reuses_query_holdout_across_candidates(local_verifier):
    verifier, (query, candidate, other_candidate), _, *_ = local_verifier
    assert verifier(query, candidate) == "confirmed"
    first_misses = verifier._metrics["frame_cache_misses"]
    assert verifier(query, other_candidate) == "confirmed"
    assert verifier._metrics["frame_cache_hits"] > 0
    assert verifier._metrics["frame_cache_misses"] * 2 == first_misses
    assert verifier(query, other_candidate) == "confirmed"
    assert verifier._metrics.get("requests", 0) == 0
    assert verifier._metrics["frame_cache_misses"] == 0


def test_same_media_holdout_does_not_double_infer_identical_pts(local_verifier):
    verifier, (query, _, _), client, *_ = local_verifier
    a = verifier._video(query)
    targets = np.arange(1 / 6, 15, 1 / 3)
    before = sum(client.batches)
    left, right = verifier._holdout_samples(a, a, targets, targets)
    assert sum(client.batches) - before == len(left["times"])
    np.testing.assert_array_equal(left["times"], right["times"])
    np.testing.assert_array_equal(left["vectors"], right["vectors"])


def test_robot_fallback_reads_spatial_frames_only_on_temporal_confirmation(local_verifier):
    verifier, (query, partner, _), *_ = local_verifier
    verdict, evidence = verifier.verify_robot(query, partner, {})
    assert verdict == "confirmed"
    assert evidence["match"] == "fallback"
    assert evidence["conflict_ratio"] == 0
    assert evidence["vetoed_windows"] == 0
    assert verifier(query, partner) == "confirmed"
    assert all("spatial" not in t for t in verifier._last_traces)


@pytest.mark.parametrize(
    "fraction,bins,expected",
    [
        (0.50, [2, 0, 3, 0, 0], "rejected"),
        (0.49, [2, 0, 3, 0, 0], "confirmed"),
        (0.50, [5, 0, 0, 0, 0], "confirmed"),
    ],
)
def test_robot_spatial_cutoff_and_persistence(
    local_verifier, monkeypatch, fraction, bins, expected
):
    from recipe.govern.stages.operators import embedding_dedup_verification as mod

    verifier, (query, partner, _), *_ = local_verifier
    monkeypatch.setattr(
        mod,
        "_aligned_spatial_diagnostics",
        lambda *args: dict(conflict_ratio=fraction, by_bin=bins),
    )
    verdict, evidence = verifier.verify_robot(query, partner, {})
    assert verdict == expected
    assert (evidence["vetoed_windows"] > 0) == (expected == "rejected")
    assert all(t["proposal"]["speed"] == 1 for t in verifier._last_traces)


def test_robot_window_veto_does_not_end_search(local_verifier, monkeypatch):
    from recipe.govern.stages.operators import embedding_dedup_verification as mod

    verifier, (query, partner, _), *_ = local_verifier
    proposals = mod._verification_pair_proposals
    verifier.config.update(min_match_seconds=5, min_match_fraction=0)

    def windows(a, b, policy):
        initial = proposals(a, b, policy)[0]
        return [dict(initial, end=initial["start"] + 6), dict(initial, start=initial["start"] + 6)]

    monkeypatch.setattr(mod, "_verification_pair_proposals", windows)

    def spatial(a, b, ta, tb):
        return (
            dict(conflict_ratio=1, by_bin=[1] * 5)
            if ta[0] < 6
            else dict(conflict_ratio=0, by_bin=[0] * 5)
        )

    monkeypatch.setattr(mod, "_aligned_spatial_diagnostics", spatial)
    verdict, evidence = verifier.verify_robot(query, partner, {})
    assert verdict == "confirmed"
    assert evidence["vetoed_windows"] == 1


def test_robot_spatial_failure_cannot_confirm_or_leak_to_ego(local_verifier, monkeypatch):
    from recipe.govern.stages.operators import embedding_dedup_verification as mod

    verifier, (query, partner, _), *_ = local_verifier

    def unavailable(*args):
        raise ValueError("unavailable")

    monkeypatch.setattr(mod, "_aligned_spatial_diagnostics", unavailable)
    with pytest.raises(mod._SpatialUnavailable):
        verifier.verify_robot(query, partner, {})
    assert verifier(query, partner) == "confirmed"


def test_robot_motion_match_requires_one_common_offset_and_no_retiming():
    from recipe.govern.stages.operators.embedding_dedup_verification import _compare_actions

    config = DedupVerificationConfig(enabled=True).to_dict()
    a = np.arange(600, dtype=float).reshape(200, 3)

    def check(b):
        return _compare_actions(a, b, 10, config)

    assert check(a)["match"] == "whole"
    b = np.full_like(a, -1000.0)
    b[25:125] = a[37:137]
    assert check(b) == dict(match="segment", offset=-1.2, start=3.7, duration=10)
    b[25] = -1000.0
    assert check(b)["match"] != "segment"
    assert check(a[17:57])["duration"] == 2
    assert check(np.repeat(a, 2, axis=0))["match"] == "fallback"
    assert check(a + 1e-8)["match"] == "fallback"
    assert check(a + 900)["match"] == "different"


def test_real_spatial_veto_filters_local_visual_conflict(local_verifier, tmp_path):
    verifier, (query, partner, _), client, *_ = local_verifier
    _write_video(tmp_path / "dataset.mp4", patch=True)
    # The temporal model sees the same coarse luminance pattern.
    assert verifier(query, partner) == "confirmed"
    verdict, evidence = verifier.verify_robot(query, partner, {})
    assert verdict == "rejected"
    assert evidence["conflict_ratio"] >= 0.5
    assert evidence["vetoed_windows"] >= 1
