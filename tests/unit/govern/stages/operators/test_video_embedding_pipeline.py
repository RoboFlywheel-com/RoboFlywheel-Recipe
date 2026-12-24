"""Real HTTP and real video boundaries for bounded embedding production."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import threading
import time
import weakref
from concurrent.futures import CancelledError
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from typing import Any

import numpy as np
import pytest
from tests.unit.govern.stages.operators.test_video_embedding import _video_task
from tests.unit.govern.stages.operators.test_video_sampling import _write_video

from recipe.govern.stages.operators import _video, video_embedding
from recipe.govern.stages.operators.video_embedding import VideoEmbeddingOperator


@contextmanager
def embedding_service(
    *, statuses=(), wait=None, first_body_delay=0.0, error_body=None, error_headers=()
):
    bodies: list[dict[str, Any]] = []
    started = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            started.set()
            if wait is not None and not wait.wait(10):
                self.send_error(500)
                return
            status = statuses[len(bodies) - 1] if len(bodies) <= len(statuses) else 200
            count = len(body["input"]["contents"])
            response = {
                "output": {
                    "embeddings": [
                        {"index": index, "type": "image", "embedding": [float(index + 1), 1.0]}
                        for index in reversed(range(count))
                    ]
                }
            }
            data = (
                error_body
                if status != 200 and error_body is not None
                else json.dumps(response).encode()
            )
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            if status != 200:
                for key, value in error_headers:
                    self.send_header(key, value)
            self.end_headers()
            if len(bodies) == 1 and first_body_delay:
                time.sleep(first_body_delay)
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data)

        def log_message(self, *_args):
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", bodies, started
    finally:
        if wait is not None:
            wait.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def operator(url, monkeypatch, **kwargs):
    monkeypatch.setenv("LOCAL_EMBEDDING_KEY", "local-test-token-do-not-log")
    stage = VideoEmbeddingOperator(
        model_id="local-fixture",
        base_url=url,
        dimension=2,
        image_size=12,
        api_key_env="LOCAL_EMBEDDING_KEY",
        **kwargs,
    )
    stage.setup_on_node()
    stage.setup()
    return stage


@pytest.mark.parametrize("level,disabled", [("INFO", False), ("WARNING", False), ("INFO", True)])
def test_http_attempts_and_retries_follow_logging_configuration(
    tmp_path: Path, monkeypatch, capsys, caplog, level, disabled
):
    path = tmp_path / "visible-logs.avi"
    _write_video(path, [1], fps=1.0)
    caplog.set_level(level, logger=video_embedding.__name__)
    monkeypatch.setattr(video_embedding._LOGGER, "disabled", disabled)
    with embedding_service(statuses=(429, 200)) as (url, bodies, _):
        stage = operator(url, monkeypatch, max_retries=1)
        stage.process(_video_task(path))
    assert "video_embedding" not in capsys.readouterr().err
    logs = caplog.text
    events = [
        json.loads(line.split("video_embedding_http ", 1)[1])
        for line in logs.splitlines()
        if "video_embedding_http " in line
    ]
    info_enabled = level == "INFO" and not disabled
    assert [event["status"] for event in events] == ([429, 200] if info_enabled else [])
    assert len(bodies) == 2
    assert ("embedding retry" in logs) == (not disabled)
    assert ("video_embedding_perf" in logs) == info_enabled
    assert "local-test-token-do-not-log" not in logs


def test_http_overlaps_next_batch_with_identical_pixels_order_and_bounded_frames(
    tmp_path: Path, monkeypatch, caplog
):
    path = tmp_path / "pipeline.avi"
    _write_video(path, list(range(19)), fps=1.0)
    expected = _video.sample_rgb_frames(
        _video_task(path).episodes[0], "camera", frame_rate=1.0, max_duration_seconds=200
    )
    expected_payloads = [
        video_embedding._jpeg_data_url(video_embedding._resize_short_side(frame, 12))
        for frame in expected.frames
    ]
    next_batch_ready = threading.Event()
    resized_count = 0
    resize = video_embedding._resize_short_side

    def traced_resize(frame, size):
        nonlocal resized_count
        result = resize(frame, size)
        resized_count += 1
        if resized_count == 16:
            next_batch_ready.set()
        return result

    monkeypatch.setattr(video_embedding, "_resize_short_side", traced_resize)
    caplog.set_level("INFO", logger=video_embedding.__name__)
    with embedding_service(wait=next_batch_ready) as (url, bodies, _):
        stage = operator(url, monkeypatch, max_retries=0)
        task = stage.process(_video_task(path))
    result = task.episodes[0].metadata["operator_results"]["video_embedding"]
    assert result["success"]
    stream = result["streams"][0]
    assert stream["sampled_frame_indices"] == list(expected.frame_indices)
    assert stream["total_frames"] == expected.total_frames
    payloads = [item["image"] for body in bodies for item in body["input"]["contents"]]
    assert payloads == expected_payloads
    assert [len(body["input"]["contents"]) for body in bodies] == [8, 8, 3]
    expected_vectors = [[float(i + 1), 1.0] for count in (8, 8, 3) for i in range(count)]
    assert stream["embedding"] == video_embedding._aggregate_embeddings(expected_vectors)
    assert stage._perf["http_attempts"] == 3
    assert stage._perf["http_retries"] == 0
    assert stage._perf["max_buffered_frames"] == 16
    assert stage._perf["max_buffered_rgb_bytes"] == 16 * 12 * 16 * 3
    assert resized_count == 19  # No second resize in the client.
    assert stage._perf["decode_seconds"] >= 0
    assert stage._perf["http_seconds"] > 0
    assert not any(t.name == "video-embedding-io" for t in threading.enumerate())
    assert "video_embedding_perf" in caplog.text
    assert "local-test-token-do-not-log" not in caplog.text


@pytest.mark.parametrize("status,attempts", [(429, 2), (503, 2), (403, 1), (201, 1)])
def test_async_retry_budget_does_not_fall_back_to_another_decoder(
    tmp_path: Path, monkeypatch, status, attempts
):
    path = tmp_path / "retry.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    with embedding_service(statuses=[status]) as (url, bodies, _):
        stage = operator(url, monkeypatch, max_retries=1)
        if attempts == 1:
            with pytest.raises(RuntimeError, match="embedding service request failed"):
                stage.process(_video_task(path))
        else:
            stage.process(_video_task(path))
    assert len(bodies) == attempts
    assert stage._perf["http_attempts"] == attempts
    assert stage._perf["http_retries"] == attempts - 1
    assert stage._perf["decoder_attempts"] == 1
    assert not any(t.name == "video-embedding-io" for t in threading.enumerate())


@pytest.mark.parametrize("exhausted", [False, True])
def test_media_download_timeout_400_retries_and_consumes_episode_budget(
    tmp_path: Path, monkeypatch, caplog, exhausted
):
    from recipe.common.core import (
        Episode,
        EpisodeRef,
        EpisodeTask,
        FailurePolicy,
        GovernanceOutcome,
        SourceRef,
    )
    from recipe.executor.base import StageAdapter

    path = tmp_path / "media-timeout.avi"
    _write_video(path, [1], fps=1.0)
    body = json.dumps(
        {
            "code": "InvalidParameter",
            "message": (
                "<400> InternalError.Algo.InvalidParameter: "
                "Downloading media from the URL timed out"
            ),
        }
    ).encode()
    task = EpisodeTask.from_episodes(
        [
            Episode(
                EpisodeRef.from_source(
                    SourceRef(
                        format_name="lerobot_v21",
                        dataset_uri=tmp_path.as_uri(),
                        episode_key=str(index),
                        source_order=index,
                    )
                ),
                media={"camera": path.as_uri()},  # type: ignore[dict-item]
            )
            for index in range(20)
        ]
    )
    statuses = (400, 400) if exhausted else (400, 200)
    with embedding_service(statuses=statuses, error_body=body) as (url, bodies, _):
        stage = operator(url, monkeypatch, max_retries=1)
        result = StageAdapter(
            stage,
            failure_policy=FailurePolicy(max_attempts=1, max_failed_episode_ratio=0.05),
        ).process_batch([task])
    assert len(bodies) == 21
    assert bodies[0] == bodies[1]
    assert stage._perf["decoder_attempts"] == 1
    assert not result.failures
    (task,) = result.outputs
    episode = task.episodes[0]
    assert len(task.episodes) == 20
    assert all(
        episode.metadata["operator_results"][stage.name]["success"] for episode in task.episodes[1:]
    )
    if exhausted:
        assert episode.terminal_outcome is GovernanceOutcome.FAILED
        assert '"category": "transient_io"' in episode.governance[-1].message
    else:
        assert episode.metadata["operator_results"][stage.name]["success"]
    events = [
        json.loads(record.getMessage().split(" ", 1)[1])
        for record in caplog.records
        if record.getMessage().startswith("video_embedding_http_error ")
    ]
    assert len(events) == (2 if exhausted else 1)
    assert events[0]["status"] == 400 and events[0]["will_retry"]
    if exhausted:
        assert not events[-1]["will_retry"] and events[-1]["attempt"] == 2
    assert not any(t.name == "video-embedding-io" for t in threading.enumerate())


def test_decoder_failure_cancels_active_http_and_releases_thread_and_media(
    tmp_path: Path, monkeypatch
):
    path = tmp_path / "cancel.avi"
    _write_video(path, [1] * 20, fps=1.0)
    unblock = threading.Event()
    with embedding_service(wait=unblock) as (url, _bodies, request_started):
        stage = operator(url, monkeypatch, timeout=30, max_retries=0)
        stage._decoder_backend_order = ["opencv"]

        # Raising outside the consumer boundary represents a decoder error.
        def fail_decoder(*args, **kwargs):
            for _ in range(8):
                kwargs["consume"](np.zeros((12, 16, 3), dtype=np.uint8))
            assert request_started.wait(3)
            raise RuntimeError("synthetic decoder failure")

        monkeypatch.setattr(video_embedding, "consume_rgb_frames", fail_decoder)
        started = time.perf_counter()
        task = stage.process(_video_task(path))
        assert time.perf_counter() - started < 5
        assert not task.episodes[0].metadata["operator_results"]["video_embedding"]["success"]
        assert not any(t.name == "video-embedding-io" for t in threading.enumerate())


def test_async_timeout_has_no_hidden_retry_or_decoder_fallback(tmp_path: Path, monkeypatch):
    path = tmp_path / "timeout.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    unblock = threading.Event()
    with embedding_service(wait=unblock) as (url, bodies, _):
        stage = operator(url, monkeypatch, timeout=0.1, max_retries=0)
        with pytest.raises(RuntimeError, match="embedding service request failed"):
            stage.process(_video_task(path))
        assert len(bodies) == 1
        assert stage._perf["decoder_attempts"] == 1
        assert stage._perf["http_retries"] == 0
        assert not any(t.name == "video-embedding-io" for t in threading.enumerate())


def test_failed_decoder_batch_is_released_before_fallback(tmp_path: Path, monkeypatch):
    path = tmp_path / "fallback.avi"
    _write_video(path, [1] * 20, fps=1.0)
    references = []
    resize = video_embedding._resize_short_side

    def track(frame, size):
        result = resize(frame, size)
        references.append(weakref.ref(result))
        return result

    monkeypatch.setattr(video_embedding, "_resize_short_side", track)

    def decode(_path, *, backend, consume, **_kwargs):
        if backend == "ffmpeg":
            assert not any(reference() is not None for reference in references)
        for _ in range(15 if backend == "opencv" else 16):
            consume(np.zeros((12, 16, 3), dtype=np.uint8))
        if backend == "opencv":
            raise RuntimeError("decoder failed after a partially prepared batch")
        return _video.SampledVideoFrames(16, tuple(range(16)), (), 1.0, backend)

    monkeypatch.setattr(video_embedding, "consume_rgb_frames", decode)
    with embedding_service() as (url, _bodies, _started):
        stage = operator(url, monkeypatch, max_retries=0)
        result = stage.process(_video_task(path))
    assert result.episodes[0].metadata["operator_results"]["video_embedding"]["success"]
    assert stage._perf["decoder_backend"] == "ffmpeg"
    assert stage._perf["decoder_attempts"] == 2


def test_cancel_during_backoff_counts_only_started_retry_and_actual_wait(tmp_path, monkeypatch):
    path = tmp_path / "cancel-backoff.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    original_sleep = video_embedding.asyncio.sleep

    async def cancel_sleep(_delay):
        await original_sleep(0.02)
        raise video_embedding.asyncio.CancelledError

    monkeypatch.setattr(video_embedding.asyncio, "sleep", cancel_sleep)
    with embedding_service(statuses=[429]) as (url, bodies, _started):
        stage = operator(url, monkeypatch, max_retries=1)
        with pytest.raises(CancelledError):
            stage.process(_video_task(path))
    assert len(bodies) == stage._perf["http_attempts"] == 1
    assert stage._perf["http_retries"] == 0
    assert 0.01 < stage._perf["retry_sleep_seconds"] < 0.2


def test_dns_timeout_closes_resolver_without_executor_thread(tmp_path, monkeypatch):
    import aiodns

    path = tmp_path / "dns.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    pending = []
    closed = []
    original_close = aiodns.DNSResolver.close

    def hold_dns(self, *_args, **_kwargs):
        future = video_embedding.asyncio.get_running_loop().create_future()
        pending.append(future)
        return future

    async def close_dns(self):
        await original_close(self)
        closed.append(self)

    def reject_blocking_dns(*_args, **_kwargs):
        raise AssertionError("blocking system DNS must not run")

    monkeypatch.setenv("no_proxy", "*")
    stage = operator("http://embedding-dns-hold.invalid", monkeypatch, timeout=0.05, max_retries=0)
    monkeypatch.setattr(aiodns.DNSResolver, "getaddrinfo", hold_dns)
    monkeypatch.setattr(aiodns.DNSResolver, "close", close_dns)
    monkeypatch.setattr(socket, "getaddrinfo", reject_blocking_dns)
    before = set(threading.enumerate())
    started = time.perf_counter()
    for _ in range(3):
        with pytest.raises(RuntimeError, match="embedding service request failed"):
            stage.process(_video_task(path))
    assert time.perf_counter() - started < 3
    assert len(pending) == len(closed) == 3
    assert all(future.cancelled() for future in pending)
    new_threads = set(threading.enumerate()) - before
    # pycares owns one process-wide daemon for native channel destruction.
    assert len(new_threads) <= 1
    assert all(t.daemon and "_run_safe_shutdown_loop" in t.name for t in new_threads)


def test_real_async_dns_resolves_localhost_for_http(tmp_path, monkeypatch):
    path = tmp_path / "localhost.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    with embedding_service() as (url, bodies, _started):
        stage = operator(url.replace("127.0.0.1", "localhost"), monkeypatch, max_retries=0)
        task = stage.process(_video_task(path))
    assert len(bodies) == 1
    assert task.episodes[0].metadata["operator_results"]["video_embedding"]["success"]


def test_http_200_body_timeout_uses_network_retry_budget(tmp_path, monkeypatch):
    path = tmp_path / "slow-body.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    with embedding_service(first_body_delay=0.3) as (url, bodies, _started):
        stage = operator(url, monkeypatch, timeout=0.1, max_retries=1)
        result = stage.process(_video_task(path))
    assert result.episodes[0].metadata["operator_results"]["video_embedding"]["success"]
    assert len(bodies) == stage._perf["http_attempts"] == 2
    assert stage._perf["http_retries"] == 1


def test_transport_error_keeps_original_acyclic_cause(tmp_path, monkeypatch):
    path = tmp_path / "cause.avi"
    _write_video(path, [1], fps=1.0)
    with embedding_service(statuses=[403]) as (url, _bodies, _started):
        stage = operator(url, monkeypatch, max_retries=0)
        with pytest.raises(RuntimeError, match="embedding service request failed") as caught:
            stage.process(_video_task(path))
    error = caught.value
    visited = set()
    while error is not None:
        assert id(error) not in visited
        visited.add(id(error))
        assert not isinstance(error, _video.FrameConsumerError)
        error = error.__cause__ or error.__context__


@pytest.mark.parametrize("backend", ["opencv", "ffmpeg", "pyav"])
def test_prepared_jpegs_match_existing_pipeline_for_each_backend(tmp_path: Path, backend):
    if backend == "ffmpeg" and not (which("ffmpeg") and which("ffprobe")):
        pytest.skip("FFmpeg CLI is unavailable")
    path = tmp_path / "prepared.avi"
    _write_video(path, [index % 240 for index in range(201)], fps=1.0)
    collected = _video.sample_rgb_frames(
        _video_task(path).episodes[0],
        "camera",
        frame_rate=1.0,
        max_duration_seconds=200,
        backend_order=(backend,),
    )

    def digest(frame):
        encoded = video_embedding._jpeg_data_url(video_embedding._resize_short_side(frame, 12))
        return hashlib.sha256(base64.b64decode(encoded.split(",", 1)[1])).hexdigest()

    expected = [digest(frame) for frame in collected.frames]
    actual = []
    _video.consume_rgb_frames(
        path,
        frame_rate=1.0,
        max_duration_seconds=200,
        backend=backend,
        consume=lambda frame: actual.append(digest(frame)),
    )
    assert actual == expected
