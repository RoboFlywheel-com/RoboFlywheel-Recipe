"""Only known terminal HTTP failures can become attributable Episode failures."""

from __future__ import annotations

import asyncio
import errno
import json
import pickle
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

from recipe.common.core import (
    Episode,
    EpisodeRef,
    EpisodeTask,
    FailurePolicy,
    GovernanceOutcome,
    SourceRef,
)
from recipe.executor.base import StageAdapter
from recipe.govern.stages.operators import video_embedding


@pytest.mark.parametrize(
    "status,code,message,temporary,attempts",
    [
        (429, "Throttling.RateQuota", None, True, 2),
        (503, "ServiceUnavailable", None, True, 2),
        (401, "InvalidApiKey", None, False, 1),
        (403, "AccessDenied", None, False, 1),
        (403, "Throttling.RateQuota", None, True, 2),
        (403, "", None, False, 2),
        (400, "InvalidParameter", None, False, 1),
        (
            400,
            "InvalidParameter",
            "<400> InternalError.Algo.InvalidParameter: Downloading media from the URL timed out",
            True,
            2,
        ),
        (400, "InvalidParameter", "Invalid image dimensions", False, 1),
        (400, "AccessDenied", "Downloading media from the URL timed out", False, 1),
    ],
)
@pytest.mark.parametrize("ratio", [None, 1])
def test_terminal_http_classification_only_tolerated_when_enabled(
    monkeypatch,
    status,
    code,
    message,
    temporary,
    attempts,
    ratio,
):
    monkeypatch.setenv("BUDGET_TEST_KEY", "local-secret")
    calls, sleeps = [], []

    def opener(*args, **kwargs):
        calls.append(1)
        body = json.dumps({"code": code, "message": message}).encode() if code else b""
        raise HTTPError("https://example.invalid", status, "rejected", {}, BytesIO(body))

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="fixture",
        base_url="https://example.invalid",
        image_size=12,
        api_key_env="BUDGET_TEST_KEY",
        max_retries=1,
        _opener=opener,
        _sleep=sleeps.append,
    )
    operator = video_embedding.VideoEmbeddingOperator(
        model_id="fixture",
        base_url="https://example.invalid",
    )
    monkeypatch.setattr(
        operator,
        "_process_episode",
        lambda episode: client(
            [
                np.zeros((12, 12, 3), dtype=np.uint8),
            ]
        ),
    )
    task = EpisodeTask.from_episodes(
        [
            Episode(
                EpisodeRef.from_source(
                    SourceRef(
                        format_name="lerobot_v21",
                        dataset_uri="file:///fixture",
                        episode_key="0",
                        source_order=0,
                    ),
                    frame_count=1,
                )
            )
        ]
    )
    result = StageAdapter(
        operator,
        failure_policy=FailurePolicy(
            max_attempts=1,
            max_failed_episode_ratio=ratio,
        ),
    ).process_batch([task])
    assert len(calls) == attempts
    assert len(sleeps) == attempts - 1
    if temporary and ratio is not None:
        assert result.outputs and not result.failures
        episode = result.outputs[0].episodes[0]
        assert episode.terminal_outcome is GovernanceOutcome.FAILED
        assert '"category": "transient_io"' in episode.governance[-1].message
        assert operator.name not in episode.metadata.get("operator_results", {})
    else:
        assert not result.outputs and result.failures
        assert result.failures[0].error_type == "_EmbeddingRequestError"


@pytest.mark.parametrize(
    "reason,temporary",
    [
        (TimeoutError("timeout"), True),
        (asyncio.TimeoutError("timeout"), True),
        (ConnectionResetError("reset"), True),
        ("unknown transport error", False),
    ],
)
def test_network_errors_require_an_explicit_temporary_cause(monkeypatch, reason, temporary):
    monkeypatch.setenv("BUDGET_TEST_KEY", "local-secret")

    def opener(*args, **kwargs):
        raise URLError(reason)

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="fixture",
        base_url="https://example.invalid",
        image_size=12,
        api_key_env="BUDGET_TEST_KEY",
        max_retries=0,
        _opener=opener,
    )
    with pytest.raises(video_embedding._EmbeddingRequestError) as caught:
        client([np.zeros((12, 12, 3), dtype=np.uint8)])
    assert caught.value.temporary is temporary
    restored = pickle.loads(pickle.dumps(caught.value))
    assert restored.temporary is temporary


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "cause",
    [
        PermissionError(errno.EACCES, "denied"),
        PermissionError(errno.EPERM, "forbidden"),
        TimeoutError(),
    ],
)
def test_connector_permissions_stop_task_while_timeout_consumes_budget(
    monkeypatch, asynchronous, cause
):
    from tests.unit.executor.test_episode_failure_budget import make_task

    calls = []
    monkeypatch.setenv("BUDGET_TEST_KEY", "local-secret")

    def reject(*args, **kwargs):
        calls.append(1)
        if asynchronous:
            import aiohttp

            key = SimpleNamespace(host="example.invalid", port=443, ssl=True)
            raise aiohttp.ClientConnectorError(key, cause) from cause
        raise URLError(cause) from cause

    async def no_sleep(delay):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    client = video_embedding.DashScopeEmbeddingClient(
        model_id="fixture",
        base_url="https://example.invalid",
        image_size=12,
        api_key_env="BUDGET_TEST_KEY",
        max_retries=1,
        _opener=reject,
        _sleep=lambda _: None,
    )
    stage = video_embedding.VideoEmbeddingOperator(
        model_id="fixture", base_url="https://example.invalid"
    )

    def process(episode):
        if episode.source_ref.source_order == 0:
            frames = [np.zeros((12, 12, 3), dtype=np.uint8)]
            if asynchronous:
                asyncio.run(
                    client._embed_prepared(frames, SimpleNamespace(post=reject), stage._perf)
                )
            else:
                client(frames)
        episode.metadata["operator_results"] = {stage.name: {"success": True}}

    monkeypatch.setattr(stage, "_process_episode", process)
    result = StageAdapter(
        stage, failure_policy=FailurePolicy(max_attempts=3, max_failed_episode_ratio=0.05)
    ).process_batch([make_task(20)])
    if isinstance(cause, PermissionError):
        (failure,) = result.failures
        assert failure.attempts == 1 and not result.outputs and len(calls) == 1
    else:
        (output,) = result.outputs
        assert len(calls) == 2 and not result.failures
        assert [e.governance[-1].outcome for e in output.episodes] == [
            GovernanceOutcome.FAILED,
            *([GovernanceOutcome.PASSED] * 19),
        ]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("ratio", [None, 1])
@pytest.mark.parametrize(
    "read_error",
    [TimeoutError, asyncio.TimeoutError, RuntimeError],
    ids=["builtin-timeout", "asyncio-timeout", "unknown"],
)
def test_success_headers_do_not_hide_exhausted_body_timeout(
    monkeypatch,
    caplog,
    asynchronous,
    ratio,
    read_error,
):
    import asyncio

    monkeypatch.setenv("BUDGET_TEST_KEY", "local-secret")
    calls, sleeps = [], []

    class Response:
        status = 200

        def __enter__(self):
            calls.append(1)
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            raise read_error("body read failed after success headers")

        async def __aenter__(self):
            return self.__enter__()

        async def __aexit__(self, *_):
            return None

    class AsyncResponse(Response):
        async def read(self):
            return super().read()

    class HTTP:
        def post(self, *_args, **_kwargs):
            return AsyncResponse()

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(video_embedding.asyncio, "sleep", sleep)
    client = video_embedding.DashScopeEmbeddingClient(
        model_id="fixture",
        base_url="https://example.invalid",
        image_size=12,
        api_key_env="BUDGET_TEST_KEY",
        max_retries=1,
        _opener=lambda *_args, **_kwargs: Response(),
        _sleep=sleeps.append,
    )
    stage = video_embedding.VideoEmbeddingOperator(
        model_id="fixture",
        base_url="https://example.invalid",
    )
    frames = [np.zeros((12, 12, 3), dtype=np.uint8)]

    def invoke(episode):
        if asynchronous:
            return asyncio.run(client._embed_prepared(frames, HTTP(), stage._perf))
        return client(frames)

    monkeypatch.setattr(stage, "_process_episode", invoke)
    task = EpisodeTask.from_episodes(
        [
            Episode(
                EpisodeRef.from_source(
                    SourceRef(
                        format_name="lerobot_v21",
                        dataset_uri="file:///fixture",
                        episode_key="0",
                        source_order=0,
                    ),
                    frame_count=1,
                )
            )
        ]
    )
    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(
            max_attempts=1,
            max_failed_episode_ratio=ratio,
        ),
    ).process_batch([task])
    if issubclass(read_error, (TimeoutError, asyncio.TimeoutError)):
        assert len(calls) == 2 and sleeps == [2.0]
        if asynchronous:
            events = [
                json.loads(record.getMessage().split(" ", 1)[1])
                for record in caplog.records
                if record.getMessage().startswith("video_embedding_http_error ")
            ]
            assert len(events) == 2 and all(event["status"] == 200 for event in events)
            assert stage._perf["http_attempts"] == 2
            assert stage._perf["http_retries"] == 1
        if ratio is not None:
            assert result.outputs and not result.failures
            episode = result.outputs[0].episodes[0]
            assert episode.terminal_outcome is GovernanceOutcome.FAILED
            assert '"category": "transient_io"' in episode.governance[-1].message
        else:
            assert not result.outputs and result.failures
            assert result.failures[0].error_type == "_EmbeddingRequestError"
    else:
        assert len(calls) == 1 and not sleeps
        assert not result.outputs and result.failures
        assert result.failures[0].error_type == "RuntimeError"


@pytest.mark.parametrize("status", [400, 401, 403])
@pytest.mark.parametrize(
    "read_error", [TimeoutError, asyncio.TimeoutError], ids=["builtin-timeout", "asyncio-timeout"]
)
def test_rejected_http_status_is_fatal_even_when_diagnostic_body_times_out(
    monkeypatch,
    status,
    read_error,
):
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setenv("BUDGET_TEST_KEY", "local-secret")

    class Response:
        headers = {}
        history = ()
        request_info = SimpleNamespace(real_url="https://example.invalid")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def read(self, *_):
            raise read_error("diagnostic body timed out")

    response = Response()
    response.status = status
    response.content = response
    client = video_embedding.DashScopeEmbeddingClient(
        model_id="fixture",
        base_url="https://example.invalid",
        image_size=12,
        api_key_env="BUDGET_TEST_KEY",
        max_retries=0,
    )
    metrics = dict(
        jpeg_seconds=0,
        max_request_bytes=0,
        http_batches=0,
        http_attempts=0,
        http_retries=0,
        http_seconds=0,
        retry_sleep_seconds=0,
        episode_uid="fixture",
        run_id="fixture",
        dataset_uri="file:///fixture",
    )
    with pytest.raises(video_embedding._EmbeddingRequestError) as caught:
        asyncio.run(
            client._embed_prepared(
                [np.zeros((12, 12, 3), dtype=np.uint8)],
                SimpleNamespace(post=lambda *_args, **_kwargs: response),
                metrics,
            )
        )
    assert not caught.value.temporary
    assert metrics["http_attempts"] == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("failures", [2, 3], ids=["eventual-success", "exhausted"])
def test_identified_403_throttling_uses_existing_bounded_retry_loop(
    monkeypatch,
    asynchronous,
    failures,
):
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setenv("BUDGET_TEST_KEY", "local-secret")
    calls, sleeps = [], []
    rejection = json.dumps({"code": "Throttling.RateQuota"}).encode()
    success = json.dumps(
        {
            "output": {
                "embeddings": [
                    {"index": 0, "type": "vl", "embedding": [1.0, 0.0]},
                ]
            }
        }
    ).encode()

    class Response:
        headers = {}
        history = ()
        request_info = SimpleNamespace(real_url="https://example.invalid")

        def __init__(self):
            calls.append(1)
            self.status = 403 if len(calls) <= failures else 200
            self.content = self
            self.body = rejection if self.status == 403 else success

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self, *_):
            result, self.body = self.body, b""
            return result

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    class AsyncResponse(Response):
        async def read(self, *_):
            return super().read()

    def opener(*_args, **_kwargs):
        response = Response()
        if response.status == 403:
            raise HTTPError("https://example.invalid", 403, "throttled", {}, BytesIO(rejection))
        return response

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(video_embedding.asyncio, "sleep", sleep)
    client = video_embedding.DashScopeEmbeddingClient(
        model_id="fixture",
        base_url="https://example.invalid",
        image_size=12,
        api_key_env="BUDGET_TEST_KEY",
        max_retries=2,
        _opener=opener,
        _sleep=sleeps.append,
    )
    stage = video_embedding.VideoEmbeddingOperator(
        model_id="fixture",
        base_url="https://example.invalid",
    )
    frames = [np.zeros((12, 12, 3), dtype=np.uint8)]

    def invoke(episode):
        vectors = (
            asyncio.run(
                client._embed_prepared(
                    frames,
                    SimpleNamespace(post=lambda *_args, **_kwargs: AsyncResponse()),
                    stage._perf,
                )
            )
            if asynchronous
            else client(frames)
        )
        assert vectors == [[1.0, 0.0]]
        episode.metadata["operator_results"] = {stage.name: {"success": True}}

    monkeypatch.setattr(stage, "_process_episode", invoke)
    task = EpisodeTask.from_episodes(
        [
            Episode(
                EpisodeRef.from_source(
                    SourceRef(
                        format_name="lerobot_v21",
                        dataset_uri="file:///fixture",
                        episode_key="0",
                        source_order=0,
                    ),
                    frame_count=1,
                )
            )
        ]
    )
    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(
            max_attempts=1,
            max_failed_episode_ratio=1,
        ),
    ).process_batch([task])
    assert len(calls) == 3 and sleeps == [2.0, 4.0]
    assert result.outputs and not result.failures
    assert result.outputs[0].episodes[0].terminal_outcome is (
        GovernanceOutcome.PASSED if failures == 2 else GovernanceOutcome.FAILED
    )
    if failures == 3:
        assert '"category": "transient_io"' in result.outputs[0].episodes[0].governance[-1].message
    if asynchronous:
        assert stage._perf["http_attempts"] == 3 and stage._perf["http_retries"] == 2
