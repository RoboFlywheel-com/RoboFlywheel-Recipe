from __future__ import annotations

import json
from email.message import Message
from http.client import IncompleteRead
from io import BytesIO
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
from tests.unit.govern.stages.operators.test_video_embedding import _video_task
from tests.unit.govern.stages.operators.test_video_embedding_pipeline import (
    embedding_service,
    operator,
)
from tests.unit.govern.stages.operators.test_video_sampling import _write_video

from recipe.common.observability import CorrelationContext, bind_log_context
from recipe.govern.stages.operators import video_embedding


def error_events(caplog):
    return [
        (record.levelname, json.loads(record.getMessage().split(" ", 1)[1]))
        for record in caplog.records
        if record.getMessage().startswith("video_embedding_http_error ")
    ]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "status,body,headers,retries,persistent,attempts",
    [
        (403, b"", (), 1, False, 2),
        (403, b"<html>temporary refusal</html>", (), 1, False, 2),
        (403, b"", (), 1, True, 2),
        (403, b"", (), 0, True, 1),
        (403, b'{"code":"AccessDenied","message":"denied"}', (), 1, False, 1),
        (403, b"{}", (), 1, False, 1),
        (403, b"", (("X-Request-Id", "service-id"),), 1, False, 1),
        (401, b"", (), 1, False, 1),
        (400, b"<html>bad request</html>", (), 1, False, 1),
    ],
)
def test_opaque_403_retries_without_retrying_identified_rejections(
    tmp_path,
    monkeypatch,
    caplog,
    asynchronous,
    status,
    body,
    headers,
    retries,
    persistent,
    attempts,
):
    monkeypatch.setenv("DIAGNOSTICS_KEY", "local-key")
    path = tmp_path / "source.avi"
    _write_video(path, [1, 2, 3], fps=1.0)
    succeeds = attempts == 2 and not persistent
    with embedding_service(
        statuses=[status] * (retries + 1 if persistent else 1),
        error_body=body,
        error_headers=headers,
    ) as (url, bodies, _):
        if asynchronous:
            stage = operator(url, monkeypatch, max_retries=retries)

            def invoke():
                return stage.process(_video_task(path))
        else:
            client = video_embedding.DashScopeEmbeddingClient(
                model_id="local-fixture",
                base_url=url,
                api_key_env="DIAGNOSTICS_KEY",
                image_size=12,
                dimension=2,
                max_retries=retries,
                _sleep=lambda _: None,
            )

            def invoke():
                return client([np.zeros((12, 12, 3), dtype=np.uint8)])

        if succeeds:
            assert invoke() is not None
        else:
            with pytest.raises(RuntimeError, match="embedding service request failed"):
                invoke()
    assert len(bodies) == attempts
    assert all(payload == bodies[0] for payload in bodies)
    events = error_events(caplog)
    assert events[0][1]["will_retry"] is (attempts == 2)
    assert events[-1][1]["will_retry"] is succeeds
    if asynchronous:
        assert stage._perf["http_attempts"] == attempts
        assert stage._perf["decoder_attempts"] == 1
    assert "local-key" not in caplog.text


@pytest.mark.parametrize("status,expected_attempts", [(429, 2), (503, 2), (400, 1)])
def test_sync_logs_each_failure_and_final_attempt(monkeypatch, caplog, status, expected_attempts):
    monkeypatch.setenv("DIAGNOSTICS_KEY", "secret-do-not-log")
    headers = Message()
    headers["X-Request-Id"] = "header-id"
    headers["Retry-After"] = "9"
    headers["X-RateLimit-Remaining-Requests"] = "0"
    headers["Set-Cookie"] = "hidden-cookie"
    sleeps = []

    def opener(*args, **kwargs):
        raise HTTPError(
            "https://example.invalid/embedding",
            status,
            "error",
            headers,
            BytesIO(
                json.dumps(
                    {
                        "error": {
                            "code": "Throttling.RateQuota",
                            "message": (
                                "requests exceeded secret-do-not-log\npassword=hidden-password"
                            ),
                        },
                        "request_id": "body-id",
                        "input": "hidden-payload",
                    }
                ).encode()
            ),
        )

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="local-fixture",
        base_url="https://example.invalid/embedding?token=url-secret",
        api_key_env="DIAGNOSTICS_KEY",
        image_size=12,
        dimension=2,
        max_retries=1,
        _opener=opener,
        _sleep=sleeps.append,
    )
    with (
        bind_log_context(
            CorrelationContext(run_id="diagnostic-run", stage_name="embedding", task_id="task-1")
        ),
        pytest.raises(RuntimeError, match="embedding service request failed"),
    ):
        client([np.zeros((12, 12, 3), dtype=np.uint8)])
    events = error_events(caplog)
    assert len(events) == expected_attempts
    assert events[-1][0] == "ERROR"
    assert events[-1][1]["will_retry"] is False
    assert sleeps == ([2.0] if expected_attempts == 2 else [])
    if expected_attempts == 2:
        assert events[0][0] == "WARNING"
        assert events[0][1]["will_retry"] is True
        assert events[0][1]["delay_seconds"] == 2.0  # Retry-After is evidence, not a policy change.
    for _, event in events:
        assert event["request_id"] == "body-id"
        assert event["service_error_code"] == "Throttling.RateQuota"
        assert event["retry_after"] == "9"
        assert event["response_headers"]["x-ratelimit-remaining-requests"] == "0"
        assert event["run_id"] == "diagnostic-run" and event["task_id"] == "task-1"
        assert event["stage"] == "embedding"
        assert event["max_attempts"] == 2
        assert event["request_bytes"] > 0 and event["frames"] == 1
    for secret in (
        "secret-do-not-log",
        "hidden-cookie",
        "hidden-payload",
        "hidden-password",
        "url-secret",
        "data:image",
    ):
        assert secret not in caplog.text


@pytest.mark.parametrize(
    "body,truncated",
    [(b"<html>proxy error secret-do-not-log</html>", False), (b"x" * 20000, True), (b"[]", False)],
    ids=["html", "oversized", "non-object"],
)
def test_sync_non_json_and_oversized_error_remain_bounded(monkeypatch, caplog, body, truncated):
    monkeypatch.setenv("DIAGNOSTICS_KEY", "secret-do-not-log")
    read_sizes = []

    class BoundedStream(BytesIO):
        def read(self, size=-1):
            read_sizes.append(size)
            return super().read(size)

    stream = BoundedStream(body)

    def opener(*args, **kwargs):
        raise HTTPError("https://example.invalid", 429, "error", None, stream)

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="local-fixture",
        base_url="https://example.invalid",
        api_key_env="DIAGNOSTICS_KEY",
        image_size=12,
        dimension=2,
        max_retries=0,
        _opener=opener,
    )
    with pytest.raises(RuntimeError):
        client([np.zeros((12, 12, 3), dtype=np.uint8)])
    event = error_events(caplog)[0][1]
    assert event["response_body_truncated"] is truncated
    assert event["response_format"] == "unavailable_or_non_json"
    assert read_sizes == [8193]
    assert len(caplog.text) < 4000
    assert "secret-do-not-log" not in caplog.text


@pytest.mark.parametrize(
    "read_error", [OSError("private transport detail"), IncompleteRead(b"partial")]
)
def test_sync_diagnostic_read_failure_preserves_http_status(monkeypatch, caplog, read_error):
    monkeypatch.setenv("DIAGNOSTICS_KEY", "local-key")

    class Unreadable(BytesIO):
        def read(self, size=-1):
            raise read_error

    def opener(*args, **kwargs):
        raise HTTPError("https://example.invalid", 429, "error", None, Unreadable())

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="local-fixture",
        base_url="https://example.invalid",
        api_key_env="DIAGNOSTICS_KEY",
        image_size=12,
        dimension=2,
        max_retries=0,
        _opener=opener,
    )
    with pytest.raises(RuntimeError) as caught:
        client([np.zeros((12, 12, 3), dtype=np.uint8)])
    assert isinstance(caught.value.__cause__, HTTPError)
    event = error_events(caplog)[0][1]
    assert event["status"] == 429 and event["diagnostic_read_error"] == type(read_error).__name__
    assert "private transport detail" not in caplog.text


def test_sync_connection_error_logs_no_untrusted_exception_text(monkeypatch, caplog):
    monkeypatch.setenv("DIAGNOSTICS_KEY", "local-key")

    def opener(*args, **kwargs):
        raise URLError("private error local-key")

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="local-fixture",
        base_url="https://example.invalid",
        api_key_env="DIAGNOSTICS_KEY",
        image_size=12,
        dimension=2,
        max_retries=0,
        _opener=opener,
    )
    with pytest.raises(RuntimeError):
        client([np.zeros((12, 12, 3), dtype=np.uint8)])
    event = error_events(caplog)[0][1]
    assert event["status"] is None and event["exception_type"] == "URLError"
    assert "private error" not in caplog.text


@pytest.mark.parametrize(
    "status,body",
    [
        (
            429,
            b'{"code":"Throttling.AllocationQuota","message":"TPM exceeded",'
            b'"request_id":"quota-id"}',
        ),
        (400, b'{"error":{"code":"InvalidParameter","message":"invalid"}}'),
        (503, b"gateway failed"),
        (429, b"x" * 20000),
    ],
    ids=["token-quota", "invalid-parameter", "gateway-html", "oversized"],
)
def test_async_operator_logs_terminal_failures_at_warning_level(
    tmp_path, monkeypatch, caplog, status, body
):
    path = tmp_path / "failure.avi"
    _write_video(path, [1], fps=1.0)
    caplog.set_level("WARNING", logger=video_embedding.__name__)
    with embedding_service(
        statuses=(status,),
        error_body=body,
        error_headers=(("X-Request-Id", "fallback-id"), ("Retry-After", "3")),
    ) as (url, bodies, _):
        stage = operator(url, monkeypatch, max_retries=0)
        with pytest.raises(RuntimeError):
            stage.process(_video_task(path))
    level, event = error_events(caplog)[0]
    assert level == "ERROR" and event["status"] == status
    assert event["will_retry"] is False and len(bodies) == 1
    assert event["request_id"] == ("quota-id" if b"quota-id" in body else "fallback-id")
    assert event["retry_after"] == "3"
    assert event["episode_uid"] and event["stage"]
    if b"TPM" in body:
        assert event["service_error_code"] == "Throttling.AllocationQuota"
        assert event["service_error_message"] == "TPM exceeded"
    assert "video_embedding_http " not in caplog.text
    assert "local-test-token-do-not-log" not in caplog.text
    assert "data:image" not in caplog.text


def test_async_retry_logs_quota_then_success(tmp_path, monkeypatch, caplog):
    path = tmp_path / "retry.avi"
    _write_video(path, [1], fps=1.0)
    caplog.set_level("INFO", logger=video_embedding.__name__)
    with embedding_service(
        statuses=(429, 200), error_body=b'{"code":"Throttling.RateQuota","message":"RPM exceeded"}'
    ) as (url, bodies, _):
        stage = operator(url, monkeypatch, max_retries=1)
        stage.process(_video_task(path))
    level, event = error_events(caplog)[0]
    assert level == "WARNING" and event["will_retry"] is True
    assert event["service_error_message"] == "RPM exceeded"
    assert event["attempt"] == 1 and event["max_attempts"] == 2
    assert len(bodies) == 2 and stage._perf["http_retries"] == 1


def test_async_slow_error_body_preserves_original_429(tmp_path, monkeypatch, caplog):
    path = tmp_path / "slow-error.avi"
    _write_video(path, [1], fps=1.0)
    with embedding_service(
        statuses=(429,),
        error_body=b"{}",
        first_body_delay=1.3,
        error_headers=(("X-Request-Id", "slow-id"),),
    ) as (url, _, _):
        stage = operator(url, monkeypatch, max_retries=0, timeout=5.0)
        with pytest.raises(RuntimeError):
            stage.process(_video_task(path))
    event = error_events(caplog)[0][1]
    assert event["status"] == 429 and event["request_id"] == "slow-id"
    assert event["diagnostic_read_error"] == "TimeoutError"
    assert event["elapsed_seconds"] < 2.0


def test_async_outer_deadline_during_diagnostics_does_not_retry_400(tmp_path, monkeypatch, caplog):
    path = tmp_path / "slow-permanent-error.avi"
    _write_video(path, [1], fps=1.0)
    with embedding_service(statuses=(400,), error_body=b"{}", first_body_delay=0.3) as (
        url,
        bodies,
        _,
    ):
        stage = operator(url, monkeypatch, max_retries=2, timeout=0.1)
        with pytest.raises(RuntimeError):
            stage.process(_video_task(path))
    event = error_events(caplog)[0][1]
    assert event["status"] == 400 and event["will_retry"] is False
    assert event["diagnostic_read_error"] == "TimeoutError"
    assert len(bodies) == 1 and stage._perf["http_retries"] == 0
