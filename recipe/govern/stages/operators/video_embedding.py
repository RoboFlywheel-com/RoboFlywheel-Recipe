"""External multimodal image embeddings aggregated per video stream."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import socket
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import ExitStack
from contextvars import copy_context
from http.client import HTTPException
from importlib import import_module
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any, TypeAlias, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, getproxies, proxy_bypass, urlopen

from recipe.common.core import Episode
from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.errors import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    EpisodeExecutionError,
    ExecutionContext,
    PermanentEpisodeDataError,
)
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageResources
from recipe.common.media import MediaAccessor
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.logging.context import current_correlation_context
from recipe.common.storage.errors import RetryableStorageError
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.spec import PipelineOutputDeclaration, PipelineOutputs
from recipe.govern.stages.datasets.semantic_parsing import _load_api_key, _validate_base_url
from recipe.govern.stages.operators._dataset_semantics import semantic_streams
from recipe.govern.stages.operators._video import (
    FrameConsumerError,
    SampledVideoFrames,
    acquire_video_path,
    consume_rgb_frames,
    video_uri,
)
from recipe.govern.stages.operators.episode_tagging import _jpeg_data_url
from recipe.govern.stages.operators.opensearch_embedding_similarity import (
    OpenSearchClientFactory,
    OpenSearchVectorClient,
    identity_digest,
    project_vector_metadata,
    validate_vector_metadata_fields,
    vector_digest,
    vector_identity,
)

if TYPE_CHECKING:
    from recipe.deployment.profiles import OpenSearchProfile
    from recipe.govern.spec import GovernSpec
    from recipe.govern.vector.faiss_ray import FaissIndexCoordinator
    from recipe.govern.vector.reusable_faiss import ReusableFaissFactory, ReusableFaissVectorStore

EmbedBatch: TypeAlias = Callable[[Sequence[Any]], Sequence[Sequence[float]]]
EmbeddingBackendFactory: TypeAlias = Callable[[], EmbedBatch]

_SAMPLING = "sequential-source-fps-floor-rgb24-v1"
_MAX_SAMPLE_DURATION_SECONDS = 200
_PREPROCESSING = "bicubic-resize-short-side-jpeg90-rgb-v1"
_AGGREGATIONS = {
    "mean": "frame-l2-mean-video-l2-float32-v1",
    "temporal_ab3": "frame-l2-mean-cosine-midpoint-sqrt2-concat-gain3-video-l2-float32-v1",
}
_LOGGER = logging.getLogger(__name__)
_ERROR_BODY_LIMIT = 8192


class _EmbeddingRequestError(RuntimeError):
    """An exhausted HTTP request; only explicitly temporary causes are budgetable."""

    def __init__(
        self, message: str = "embedding service request failed", *, temporary: bool = False
    ) -> None:
        self.temporary = temporary
        super().__init__(message)


def _temporary_transport_failure(cause: object) -> bool:
    if isinstance(cause, socket.gaierror):
        return cause.errno == socket.EAI_AGAIN
    if isinstance(cause, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    return isinstance(cause, OSError) and cause.errno in {
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
        errno.EPIPE,
        errno.ETIMEDOUT,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
    }


def _temporary_request_failure(status: int, details: Mapping[str, Any]) -> bool:
    message = details.get("service_error_message")
    return (
        status == 429
        or status >= 500
        or (
            status == 400
            and details.get("service_error_code") == "InvalidParameter"
            and isinstance(message, str)
            and message.endswith("Downloading media from the URL timed out")
        )
        or (
            status == 403
            and details.get("service_error_code")
            in {
                "Throttling",
                "Throttling.RateQuota",
                "Throttling.RateLimit",
                "Throttling.AllocationQuota",
            }
        )
    )


def _episode_index(episode: Episode) -> int:
    try:
        index = int(episode.source_ref.episode_key)
    except (ValueError, TypeError) as error:
        raise DataInvariantError(
            "video embedding requires a numeric source Episode index"
        ) from error
    if index < 0:
        raise DataInvariantError("source Episode index must be nonnegative")
    return index


def compute_algorithm_id(
    parameters: Mapping[str, object],
    *,
    profile: OpenSearchProfile | None = None,
    preprocessing_context: Mapping[str, object] | None = None,
) -> str:
    """Compute the model/config identity without loading models or reading media."""
    model_id = str(parameters["model_id"])
    frame_dimension = _resolve_embedding_dimension(
        model_id, cast(int | None, parameters.get("dimension"))
    )
    aggregation = str(parameters.get("aggregation", "temporal_ab3"))
    dimension = (
        profile.dimension
        if profile is not None
        else _output_dimension(frame_dimension, aggregation)
    )
    return identity_digest(
        {
            "model_id": model_id,
            "model_revision": profile.model_revision if profile is not None else model_id,
            "dimension": dimension,
            "metric": "cosine",
            "frame_rate": float(cast(float, parameters.get("frame_rate", 1.0))),
            "image_size": parameters.get("image_size", 224),
            "media_preprocessing": dict(preprocessing_context or {}),
            "aggregation": _AGGREGATIONS[aggregation],
            "preprocessing": _PREPROCESSING,
            "sampling": _SAMPLING,
            "max_sample_duration_seconds": _MAX_SAMPLE_DURATION_SECONDS,
        }
    )


def video_embedding_streams(episode: Episode, streams: Sequence[str] | None) -> tuple[str, ...]:
    """Default to one view in semantic priority or Reader source declaration order."""
    if streams is not None:
        return tuple(streams)
    main = semantic_streams(episode, "main")
    return main[:1] or tuple(episode.media)[:1]


def _resolve_embedding_dimension(model_id: str, dimension: int | None) -> int | None:
    if dimension is None:
        return 512 if model_id == "qwen3-vl-embedding" else None
    _validate_positive_integer(dimension, "dimension")
    if model_id == "qwen3-vl-embedding" and dimension not in {
        256,
        512,
        768,
        1024,
        1536,
        2048,
        2560,
    }:
        raise ValueError("unsupported qwen3-vl-embedding dimension")
    return dimension


def _output_dimension(dimension: int | None, aggregation: str) -> int | None:
    if aggregation not in _AGGREGATIONS:
        raise ValueError("aggregation must be 'mean' or 'temporal_ab3'")
    return None if dimension is None else dimension * (2 if aggregation == "temporal_ab3" else 1)


class DashScopeEmbeddingClient:
    """Small standard-library client for independent multimodal image embeddings."""

    def __init__(
        self,
        *,
        model_id: str,
        base_url: str,
        api_key_env: str,
        image_size: int,
        dimension: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        _opener: Callable[..., Any] = urlopen,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url
        self.api_key = _load_api_key(api_key_env)
        self.image_size = image_size
        self.dimension = _resolve_embedding_dimension(model_id, dimension)
        self.timeout = timeout
        self.max_retries = max_retries
        self._opener = _opener
        self._sleep = _sleep
        target = urlsplit(base_url)
        self._proxy = (
            None if proxy_bypass(target.hostname or "") else getproxies().get(target.scheme)
        )

    def __call__(self, frames: Sequence[Any]) -> list[list[float]]:
        if not frames:
            return []
        if len(frames) > 10:
            raise ValueError("DashScope embedding accepts at most 10 images per request")
        payload = self._prepared_payload(
            [_resize_short_side(frame, self.image_size) for frame in frames]
        )
        request = Request(
            self.base_url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                with self._opener(request, timeout=self.timeout) as response:
                    status = int(getattr(response, "status", 200))
                    data = response.read()
            except (OSError, asyncio.TimeoutError) as error:
                details = self._response_diagnostics(None, b"")
                if isinstance(error, HTTPError):
                    details = self._response_diagnostics(error.headers, b"")
                    try:
                        details.update(
                            self._response_diagnostics(
                                error.headers, error.read(_ERROR_BODY_LIMIT + 1)
                            )
                        )
                    except (OSError, HTTPException, asyncio.TimeoutError) as read_error:
                        details["diagnostic_read_error"] = type(read_error).__name__
                    temporary = _temporary_request_failure(error.code, details)
                    retryable = self._retryable_http_status(error.code, details)
                else:
                    cause = error.reason if isinstance(error, URLError) else error
                    retryable = temporary = _temporary_transport_failure(cause)
                self._log_http_error(
                    details,
                    status=error.code if isinstance(error, HTTPError) else None,
                    error=error,
                    attempt=attempt,
                    retryable=retryable,
                    delay=delay,
                    frames=len(frames),
                    request_bytes=len(payload),
                    elapsed=time.perf_counter() - started,
                )
                if not retryable or attempt == self.max_retries:
                    raise _EmbeddingRequestError(temporary=temporary) from error
                self._sleep(delay)
                delay *= 2
                continue
            if status != 200:
                raise RuntimeError(f"embedding service returned HTTP {status}")
            return self._response_vectors(data, len(frames))
        raise AssertionError("unreachable")

    @staticmethod
    def _retryable_http_status(status: int, details: Mapping[str, Any]) -> bool:
        return _temporary_request_failure(status, details) or (
            status == 403
            and details.get("response_format") == "unavailable_or_non_json"
            and not details.get("service_error_code")
            and not details.get("request_id")
        )

    def _response_diagnostics(self, headers: Any, data: bytes) -> dict[str, Any]:
        def safe(value: object) -> str | None:
            if not isinstance(value, str):
                return None
            if self.api_key:
                value = value.replace(self.api_key, "<redacted>")
            if "data:" in value.lower():
                return "<redacted>"
            return sanitize_text(value, limit=512)

        selected = {}
        for name in (
            "x-request-id",
            "x-dashscope-request-id",
            "x-acs-request-id",
            "retry-after",
            "x-ratelimit-limit-requests",
            "x-ratelimit-remaining-requests",
            "x-ratelimit-reset-requests",
            "x-ratelimit-limit-tokens",
            "x-ratelimit-remaining-tokens",
            "x-ratelimit-reset-tokens",
        ):
            value = None if headers is None else safe(headers.get(name))
            if value is not None:
                selected[name] = value
        truncated = len(data) > _ERROR_BODY_LIMIT
        try:
            body = json.loads(data[:_ERROR_BODY_LIMIT]) if data else None
        except (ValueError, UnicodeDecodeError, RecursionError):
            body = None
        details = body.get("error", body) if isinstance(body, dict) else {}
        if not isinstance(details, dict):
            details = {}
        return {
            "service_error_code": safe(details.get("code")),
            "service_error_message": safe(details.get("message")),
            "request_id": (
                safe(details.get("request_id"))
                or (safe(body.get("request_id")) if isinstance(body, dict) else None)
                or selected.get("x-request-id")
                or selected.get("x-dashscope-request-id")
                or selected.get("x-acs-request-id")
            ),
            "retry_after": selected.get("retry-after"),
            "response_headers": selected,
            "response_body_truncated": truncated,
            "response_format": "json" if isinstance(body, dict) else "unavailable_or_non_json",
        }

    def _log_http_error(
        self,
        details: Mapping[str, Any],
        *,
        status: int | None,
        error: BaseException,
        attempt: int,
        retryable: bool,
        delay: float,
        frames: int,
        request_bytes: int,
        elapsed: float,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        context = current_correlation_context()
        identity = {} if context is None else context.to_dict()
        identity.update(
            {
                name: (metrics or {}).get(name, identity.get(name))
                for name in ("run_id", "task_id", "actor_id", "episode_uid", "stage")
            }
        )
        identity["stage"] = identity.get("stage") or identity.get("stage_name")
        will_retry = retryable and attempt < self.max_retries
        _LOGGER.log(
            logging.WARNING if will_retry else logging.ERROR,
            "video_embedding_http_error %s",
            json.dumps(
                {
                    **identity,
                    **details,
                    "schema_version": 1,
                    "model_id": self.model_id,
                    "endpoint_host": urlsplit(self.base_url).hostname,
                    "batch": (metrics or {}).get("http_batches"),
                    "attempt": attempt + 1,
                    "max_attempts": self.max_retries + 1,
                    "status": status,
                    "exception_type": type(error).__name__,
                    "retryable": retryable,
                    "will_retry": will_retry,
                    "delay_seconds": delay if will_retry else 0.0,
                    "frames": frames,
                    "request_bytes": request_bytes,
                    "elapsed_seconds": elapsed,
                    "observed_at_unix": time.time(),
                },
                sort_keys=True,
            ),
        )

    def _prepared_payload(self, frames: Sequence[Any]) -> bytes:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "input": {"contents": [{"image": _jpeg_data_url(frame)} for frame in frames]},
        }
        if self.dimension is not None:
            payload["parameters"] = {"dimension": self.dimension}
        return json.dumps(payload).encode()

    def _response_vectors(self, data: bytes, count: int) -> list[list[float]]:
        vectors = _parse_embeddings(json.loads(data.decode("utf-8")), count)
        if self.dimension is not None and any(len(v) != self.dimension for v in vectors):
            raise RuntimeError("embedding service returned a different dimension than requested")
        return vectors

    async def _embed_prepared(
        self, frames: Sequence[Any], http: Any, metrics: dict[str, Any]
    ) -> list[list[float]]:
        aiohttp = import_module("aiohttp")
        started = time.perf_counter()
        payload = self._prepared_payload(frames)
        metrics["jpeg_seconds"] += time.perf_counter() - started
        metrics["max_request_bytes"] = max(metrics["max_request_bytes"], len(payload))
        metrics["http_batches"] += 1
        batch_index = metrics["http_batches"]
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            metrics["http_attempts"] += 1
            metrics["http_retries"] += int(attempt > 0)
            started = time.perf_counter()
            started_unix = time.time()
            status: int | None = None
            succeeded = False
            details = self._response_diagnostics(None, b"")
            try:
                # Bound the whole attempt, including response body and DNS/connect.
                async def read_response() -> bytes:
                    nonlocal status, details
                    async with http.post(
                        self.base_url,
                        data=payload,
                        proxy=self._proxy,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {self.api_key}",
                        },
                    ) as response:
                        status = response.status
                        if status != 200:
                            details = self._response_diagnostics(response.headers, b"")

                            async def read_error_body() -> bytes:
                                data = bytearray()
                                while len(data) <= _ERROR_BODY_LIMIT:
                                    chunk = await response.content.read(
                                        _ERROR_BODY_LIMIT + 1 - len(data)
                                    )
                                    if not chunk:
                                        break
                                    data.extend(chunk)
                                return bytes(data)

                            try:
                                body = await asyncio.wait_for(
                                    read_error_body(), timeout=min(1.0, self.timeout)
                                )
                                details = self._response_diagnostics(response.headers, body)
                            except (
                                aiohttp.ClientError,
                                asyncio.TimeoutError,
                                TimeoutError,
                            ) as read_error:
                                details["diagnostic_read_error"] = type(read_error).__name__
                            raise aiohttp.ClientResponseError(
                                response.request_info, response.history, status=status
                            )
                        return cast(bytes, await response.read())

                data = await asyncio.wait_for(read_response(), timeout=self.timeout)
                vectors = self._response_vectors(data, len(frames))
                succeeded = True
                return vectors
            except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError) as error:
                if status is not None and status != 200:
                    temporary = _temporary_request_failure(status, details)
                    retryable = self._retryable_http_status(status, details)
                    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
                        details["diagnostic_read_error"] = type(error).__name__
                else:
                    cause = (
                        error.os_error if isinstance(error, aiohttp.ClientConnectorError) else error
                    )
                    temporary = not isinstance(
                        error, (aiohttp.ClientSSLError, aiohttp.ServerFingerprintMismatch)
                    ) and (
                        _temporary_transport_failure(cause)
                        or isinstance(error, aiohttp.ServerDisconnectedError)
                    )
                    retryable = temporary
                self._log_http_error(
                    details,
                    status=status,
                    error=error,
                    attempt=attempt,
                    retryable=retryable,
                    delay=delay,
                    frames=len(frames),
                    request_bytes=len(payload),
                    elapsed=time.perf_counter() - started,
                    metrics=metrics,
                )
                if not retryable or attempt == self.max_retries:
                    raise _EmbeddingRequestError(temporary=temporary) from error
                _LOGGER.warning(
                    f"embedding retry episode_uid={metrics['episode_uid']} "
                    f"run_id={metrics.get('run_id')} stage={metrics.get('stage')} "
                    f"task_id={metrics.get('task_id')} actor_id={metrics.get('actor_id')} "
                    f"attempt={attempt + 1} status={status} delay_seconds={delay:.1f}",
                )
            finally:
                elapsed = time.perf_counter() - started
                metrics["http_seconds"] += elapsed
                if _LOGGER.isEnabledFor(logging.INFO):
                    _LOGGER.info(
                        "video_embedding_http "
                        + json.dumps(
                            {
                                "schema_version": 1,
                                "episode_uid": metrics["episode_uid"],
                                "run_id": metrics["run_id"],
                                "stage": metrics.get("stage"),
                                "task_id": metrics.get("task_id"),
                                "actor_id": metrics.get("actor_id"),
                                "dataset_uri": metrics["dataset_uri"],
                                "batch": batch_index,
                                "attempt": attempt + 1,
                                "frames": len(frames),
                                "model_id": self.model_id,
                                "request_bytes": len(payload),
                                "max_attempts": self.max_retries + 1,
                                "status": status,
                                "success": succeeded,
                                "started_at_unix": started_unix,
                                "elapsed_seconds": elapsed,
                            },
                            sort_keys=True,
                        ),
                    )
            sleep_started = time.perf_counter()
            try:
                await asyncio.sleep(delay)
            finally:
                metrics["retry_sleep_seconds"] += time.perf_counter() - sleep_started
            delay *= 2
        raise AssertionError("unreachable")


class _EmbeddingResolver:
    """Own cancellable c-ares DNS instead of an uninterruptible executor thread."""

    def __init__(self) -> None:
        self.aiodns = import_module("aiodns")
        self.resolver = self.aiodns.DNSResolver()

    async def resolve(self, host: str, port: int, family: int) -> list[dict[str, Any]]:
        try:
            result = await self.resolver.getaddrinfo(
                host, port=port, family=family, type=socket.SOCK_STREAM
            )
        except self.aiodns.error.DNSError as error:
            codes = self.aiodns.error
            if error.args and error.args[0] in (
                codes.ARES_ETIMEOUT,
                codes.ARES_ESERVFAIL,
                codes.ARES_ECONNREFUSED,
            ):
                raise socket.gaierror(
                    socket.EAI_AGAIN, "temporary embedding DNS failure"
                ) from error
            raise OSError("embedding DNS resolution failed") from error
        addresses = []
        for node in result.nodes:
            address = node.addr[0].decode("ascii")
            if node.family == socket.AF_INET6 and len(node.addr) > 3 and node.addr[3]:
                address += f"%{node.addr[3]}"
            addresses.append(
                {
                    "hostname": host,
                    "host": address,
                    "port": node.addr[1],
                    "family": node.family,
                    "proto": 0,
                    "flags": socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
                }
            )
        return addresses

    async def close(self) -> None:
        await self.resolver.close()


class _EmbeddingIO:
    """One cancellable HTTP request overlapping the caller's next frame batch.

    A stream owns its I/O loop and connection pool. All batches reuse the pool;
    leaving the stream joins the loop before releasing its media lease.
    """

    def __init__(self, client: DashScopeEmbeddingClient, metrics: dict[str, Any]) -> None:
        self.client = client
        self.metrics = metrics
        self.loop = asyncio.new_event_loop()
        self.thread = Thread(
            target=copy_context().run,
            args=(self.loop.run_forever,),
            name="video-embedding-io",
            daemon=True,
        )
        self.http: Any = None
        self.resolver: _EmbeddingResolver | None = None
        self.task: asyncio.Task[list[list[float]]] | None = None
        self.future: Future[list[list[float]]] | None = None

    def __enter__(self) -> _EmbeddingIO:
        self.thread.start()
        return self

    async def _request(self, frames: list[Any]) -> list[list[float]]:
        if self.http is None:
            try:
                aiohttp = import_module("aiohttp")
                self.resolver = _EmbeddingResolver()
            except ModuleNotFoundError as error:
                raise ConfigurationError(
                    "video_embedding HTTP requires the 'models' or 'media' extra"
                ) from error
            self.http = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.client.timeout),
                connector=aiohttp.TCPConnector(resolver=self.resolver, limit=1),
            )
        self.task = asyncio.current_task()
        try:
            return await self.client._embed_prepared(frames, self.http, self.metrics)
        finally:
            self.task = None
            frames.clear()

    def submit(self, frames: list[Any]) -> None:
        if self.future is not None:
            raise RuntimeError("only one embedding batch may be in flight")
        self.future = asyncio.run_coroutine_threadsafe(self._request(frames), self.loop)

    def result(self) -> list[list[float]]:
        if self.future is None:
            return []
        future = self.future
        # HTTP attempts and retry sleeps have their own bounds. This is a final
        # watchdog for a broken I/O loop, rather than a second retry mechanism.
        budget = (self.client.max_retries + 1) * self.client.timeout
        budget += 2 * (2**self.client.max_retries - 1) + 10
        result = future.result(timeout=budget)
        self.future = None
        return result

    async def _close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.http is not None:
            await self.http.close()
        if self.resolver is not None:
            await self.resolver.close()

    def __exit__(self, *_args: object) -> None:
        try:
            asyncio.run_coroutine_threadsafe(self._close(), self.loop).result(timeout=5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("embedding I/O loop did not stop")
            self.loop.close()


def _resize_short_side(frame: Any, size: int) -> Any:
    try:
        image = import_module("PIL.Image")
    except ModuleNotFoundError as error:
        raise ConfigurationError("video_embedding requires the 'media' extra") from error
    source = image.fromarray(frame).convert("RGB")
    width, height = source.size
    scale = size / min(width, height)
    resized = source.resize(
        (max(size, round(width * scale)), max(size, round(height * scale))),
        resample=image.Resampling.BICUBIC,
    )
    return import_module("numpy").asarray(resized)


def _parse_embeddings(body: object, count: int) -> list[list[float]]:
    if not isinstance(body, dict) or not isinstance(body.get("output"), dict):
        raise RuntimeError("embedding service response has no output")
    items = body["output"].get("embeddings")
    if not isinstance(items, list) or len(items) != count:
        raise RuntimeError("embedding service returned the wrong number of embeddings")
    vectors: list[list[float] | None] = [None] * count
    dimension = 0
    for item in items:
        if not isinstance(item, dict):
            raise RuntimeError("embedding service returned an invalid embedding")
        index, vector = item.get("index"), item.get("embedding")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < count
            or vectors[index] is not None
            or item.get("type") not in {"vl", "image"}
            or not isinstance(vector, list)
            or not vector
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            )
        ):
            raise RuntimeError("embedding service returned an invalid image embedding")
        if dimension and len(vector) != dimension:
            raise RuntimeError("embedding service returned inconsistent dimensions")
        dimension = len(vector)
        vectors[index] = [float(value) for value in vector]
    return cast(list[list[float]], vectors)


@component(
    name="video_embedding",
    kind=ComponentKind.OPERATOR,
    inject=(
        "media_accessor_factory",
        "faiss_index_coordinator",
        "opensearch_client_factory",
        "reusable_faiss_factory",
    ),
)
class VideoEmbeddingOperator(Operator):
    """Record one normalized external-service video embedding per media stream."""

    implementation_revision = "4"

    GOVERNANCE_OUTPUTS = PipelineOutputs(
        tags=tuple(
            PipelineOutputDeclaration(key=name, physical_name=name, catalog_visible=True)
            for name in ("video_embedding_available",)
        ),
        attributes=tuple(
            PipelineOutputDeclaration(
                key=name, physical_name=name, physical_type=kind, catalog_visible=True
            )
            for name, kind in (
                ("video_embedding_stream_count", GovernanceOutputType.INT64),
                ("video_embedding_dimension", GovernanceOutputType.INT64),
                ("video_embedding_model", GovernanceOutputType.STRING),
            )
        ),
    )

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, object], outputs: PipelineOutputs
    ) -> None:
        del parameters
        allowed = VideoEmbeddingOperator.GOVERNANCE_OUTPUTS
        for kind in ("tags", "attributes", "scores"):
            supported = {item.key for item in getattr(allowed, kind)}
            unknown = {item.key for item in getattr(outputs, kind)} - supported
            if unknown:
                raise ConfigurationError(
                    "video_embedding exposes only available, dimension, model and stream_count; "
                    f"unsupported {kind}: {', '.join(sorted(unknown))}"
                )

    @staticmethod
    def indexed_pipeline_reader(
        *, parameters: Mapping[str, Any], recipe: GovernSpec, index: int
    ) -> type | None:
        """OpenSearch persists indexed producer names against the Reader's frozen Task plan."""
        from recipe.govern.stages.readers import LeRobotReader

        return LeRobotReader if parameters["output_mode"] == "opensearch" else None

    @staticmethod
    def validate_configuration(
        *,
        model_id: str,
        base_url: str,
        dimension: int | None = None,
        aggregation: str = "temporal_ab3",
        streams: Sequence[str] | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        frame_rate: float = 1.0,
        image_size: int = 224,
        inference_batch_size: int = 8,
        timeout: float = 120.0,
        max_retries: int = 2,
        output_mode: str = "inline",
        faiss_index_type: str = "flat_ip",
        faiss_index_coordinator: FaissIndexCoordinator | None = None,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        opensearch_client_factory: OpenSearchClientFactory | None = None,
        reusable_faiss_factory: ReusableFaissFactory | None = None,
        metadata_fields: Mapping[str, object] | None = None,
    ) -> None:
        _validate_streams(streams)
        validate_vector_metadata_fields(metadata_fields)
        profile = getattr(opensearch_client_factory, "profile", None)
        if (
            output_mode == "opensearch"
            and profile is not None
            and any(
                profile.metadata_fields.get(key) != value
                for key, value in (metadata_fields or {}).items()
            )
        ):
            raise ConfigurationError(
                "OpenSearch metadata_fields conflict with its Deployment projection"
            )
        _validate_non_empty(model_id, "model_id")
        output_dimension = _output_dimension(
            _resolve_embedding_dimension(model_id, dimension), aggregation
        )
        if (
            output_mode == "opensearch"
            and profile is not None
            and output_dimension is not None
            and output_dimension != profile.dimension
        ):
            raise ConfigurationError(
                "video_embedding output dimension must match Deployment opensearch.dimension"
            )
        _validate_base_url(base_url)
        _validate_non_empty(api_key_env, "api_key_env")
        _validate_positive_number(frame_rate, "frame_rate")
        _validate_positive_integer(image_size, "image_size")
        _validate_positive_integer(inference_batch_size, "inference_batch_size")
        if inference_batch_size > 10:
            raise ValueError("inference_batch_size must be at most 10")
        _validate_positive_number(timeout, "timeout")
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")
        if output_mode not in {"inline", "faiss", "opensearch"}:
            raise ValueError("output_mode must be 'inline', 'faiss' or 'opensearch'")
        if opensearch_client_factory is not None and not callable(opensearch_client_factory):
            raise ConfigurationError("opensearch output requires a Deployment client binding")
        if reusable_faiss_factory is not None and not callable(reusable_faiss_factory):
            raise ConfigurationError("reusable_faiss_factory must be callable")
        if (
            output_mode == "faiss"
            and reusable_faiss_factory is not None
            and _resolve_embedding_dimension(model_id, dimension) is None
        ):
            raise ConfigurationError("reusable Faiss requires an explicit embedding dimension")
        if faiss_index_type != "flat_ip":
            raise ValueError("faiss_index_type must be 'flat_ip'")

    def __init__(
        self,
        *,
        model_id: str,
        base_url: str,
        dimension: int | None = None,
        aggregation: str = "temporal_ab3",
        streams: Sequence[str] | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        frame_rate: float = 1.0,
        image_size: int = 224,
        inference_batch_size: int = 8,
        timeout: float = 120.0,
        max_retries: int = 2,
        output_mode: str = "inline",
        faiss_index_type: str = "flat_ip",
        faiss_index_coordinator: FaissIndexCoordinator | None = None,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        opensearch_client_factory: OpenSearchClientFactory | None = None,
        reusable_faiss_factory: ReusableFaissFactory | None = None,
        metadata_fields: Mapping[str, object] | None = None,
        _backend_factory: EmbeddingBackendFactory | None = None,
    ) -> None:
        VideoEmbeddingOperator.validate_configuration(
            model_id=model_id,
            base_url=base_url,
            dimension=dimension,
            aggregation=aggregation,
            streams=streams,
            api_key_env=api_key_env,
            frame_rate=frame_rate,
            image_size=image_size,
            inference_batch_size=inference_batch_size,
            timeout=timeout,
            max_retries=max_retries,
            output_mode=output_mode,
            faiss_index_type=faiss_index_type,
            faiss_index_coordinator=faiss_index_coordinator,
            media_accessor_factory=media_accessor_factory,
            opensearch_client_factory=opensearch_client_factory,
            reusable_faiss_factory=reusable_faiss_factory,
            metadata_fields=metadata_fields,
        )
        if (
            output_mode == "faiss"
            and faiss_index_coordinator is None
            and reusable_faiss_factory is None
        ):
            raise ValueError(
                "faiss output_mode requires reusable_faiss_factory or faiss_index_coordinator"
            )
        if output_mode == "opensearch" and opensearch_client_factory is None:
            raise ConfigurationError("opensearch output requires a Deployment client binding")

        super().__init__(
            name="video_embedding",
            properties=OperatorProperties(
                deterministic=False,
                idempotent=False,
                has_side_effects=True,
                allows_retry=False,
            ),
            resources=StageResources(cpus=1),
        )
        self.streams = tuple(streams) if streams is not None else None
        self.model_id = model_id
        self.dimension = _resolve_embedding_dimension(model_id, dimension)
        self.aggregation = aggregation
        self.output_dimension = _output_dimension(self.dimension, aggregation)
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.frame_rate = float(frame_rate)
        self.image_size = image_size
        self.inference_batch_size = inference_batch_size
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self.output_mode = output_mode
        self.faiss_index_type = faiss_index_type
        self._faiss_index_coordinator = faiss_index_coordinator
        self._media_accessor_factory = media_accessor_factory
        self._media_accessor: MediaAccessor | None = None
        self._backend_factory = _backend_factory
        self._embed_batch: EmbedBatch | None = None
        self._decoder_backend_order = ["opencv", "ffmpeg", "pyav"]
        self.opensearch_client_factory = opensearch_client_factory
        self._opensearch: OpenSearchVectorClient | None = None
        self.reusable_faiss_factory = reusable_faiss_factory
        self._faiss_store: ReusableFaissVectorStore | None = None
        self.metadata_fields = validate_vector_metadata_fields(metadata_fields)
        self._perf: dict[str, Any] = {}

    def setup_on_node(self) -> None:
        """Prepare optional media access on the worker node."""

        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()

    def setup(self) -> None:
        """Create one HTTP client for the lifetime of the Ray worker actor."""

        if self.output_mode == "faiss" and self.reusable_faiss_factory is not None:
            self._faiss_store = self.reusable_faiss_factory()
            return
        if self.output_mode == "opensearch":
            assert self.opensearch_client_factory is not None
            self._opensearch = self.opensearch_client_factory()
            if any(
                self._opensearch.profile.metadata_fields.get(key) != value
                for key, value in self.metadata_fields.items()
            ):
                raise ConfigurationError(
                    "OpenSearch metadata_fields conflict with its Deployment projection"
                )
            if (
                self.output_dimension is not None
                and self.output_dimension != self._opensearch.profile.dimension
            ):
                raise ConfigurationError(
                    "video_embedding output dimension must match Deployment opensearch.dimension"
                )
            return
        self._initialize_embedding_client()

    def _initialize_embedding_client(self) -> None:
        self._embed_batch = (
            self._backend_factory()
            if self._backend_factory is not None
            else DashScopeEmbeddingClient(
                model_id=self.model_id,
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                image_size=self.image_size,
                dimension=self.dimension,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        )

    def on_episode_skipped(self, episode: Episode) -> None:
        if self.output_mode == "faiss" and self.reusable_faiss_factory is None:
            self._submit_faiss_episode(
                episode, vectors={}, failures={"__episode__": "upstream_inactive"}
            )

    def process_episode(self, episode: Episode) -> None:
        context = current_correlation_context()
        self._perf = {
            "schema_version": 1,
            "episode_uid": episode.episode_uid,
            "dataset_uri": episode.source_ref.dataset_uri,
            "episode_index": episode.source_ref.episode_key,
            "stage": self.name,
            "run_id": context.run_id if context is not None else None,
            "task_id": context.task_id if context is not None else None,
            "actor_id": context.actor_id if context is not None else None,
            "started_at_unix": time.time(),
            "frame_rate": self.frame_rate,
            "inference_batch_size": self.inference_batch_size,
            "media_acquire_seconds": 0.0,
            "decode_seconds": 0.0,
            "resize_seconds": 0.0,
            "jpeg_seconds": 0.0,
            "http_seconds": 0.0,
            "retry_sleep_seconds": 0.0,
            "http_wait_seconds": 0.0,
            "compute_seconds": 0.0,
            "vector_service_seconds": 0.0,
            "http_attempts": 0,
            "http_batches": 0,
            "http_retries": 0,
            "sampled_frames": 0,
            "reused_streams": 0,
            "decoder_attempts": 0,
            "max_buffered_frames": 0,
            "max_buffered_rgb_bytes": 0,
            "max_request_bytes": 0,
            "success": False,
        }
        started, cpu_started = time.perf_counter(), time.process_time()
        try:
            self._process_episode(episode)
            self._perf["success"] = episode.metadata["operator_results"][self.name]["success"]
        except _EmbeddingRequestError as error:
            if not self.tolerates_episode_execution_errors or not error.temporary:
                raise
            if self.output_mode == "faiss" and self._faiss_store is None:
                self._submit_faiss_episode(
                    episode, vectors={}, failures={"__episode__": "transient_io"}
                )
            raise EpisodeExecutionError(
                str(error),
                context=ExecutionContext(
                    stage_name=self.name,
                    episode_uid=episode.episode_uid,
                    task_id=None if context is None else context.task_id,
                    run_id=None if context is None else context.run_id,
                ),
            ) from error
        finally:
            self._perf["elapsed_seconds"] = time.perf_counter() - started
            self._perf["finished_at_unix"] = time.time()
            self._perf["process_cpu_seconds"] = time.process_time() - cpu_started
            if _LOGGER.isEnabledFor(logging.INFO):
                _LOGGER.info("video_embedding_perf %s", json.dumps(self._perf, sort_keys=True))

    def _process_episode(self, episode: Episode) -> None:
        if self._embed_batch is None and self._opensearch is None and self._faiss_store is None:
            raise RuntimeError("video_embedding setup() must run before processing")

        stream_names = video_embedding_streams(episode, self.streams)
        if not stream_names and (self._opensearch is not None or self._faiss_store is not None):
            raise DataInvariantError("vector embedding requires at least one media stream")
        feature_space_id = (
            self._feature_space_id(stream_names)
            if self.output_mode in {"opensearch", "faiss"}
            else None
        )
        reports: list[dict[str, Any]] = []
        errors: list[str] = []
        permanent_input_errors = 0
        embedding_dim = 0
        for stream in stream_names:
            stream_started = time.perf_counter()
            compute_before = self._perf["compute_seconds"]
            try:
                report = (
                    self._opensearch_stream(episode, stream, cast(str, feature_space_id))
                    if self._opensearch is not None
                    else self._reusable_faiss_stream(episode, stream, cast(str, feature_space_id))
                    if self._faiss_store is not None
                    else self._embed_stream(episode, stream)
                )
                report.setdefault("reused", False)
                self._perf["reused_streams"] += int(report["reused"])
                current_dim = (
                    self._opensearch.profile.dimension
                    if self._opensearch is not None
                    else cast(int, self.output_dimension)
                    if self._faiss_store is not None
                    else len(cast(list[float], report["embedding"]))
                )
                if embedding_dim not in (0, current_dim):
                    raise RuntimeError("embedding service returned inconsistent dimensions")
                embedding_dim = current_dim
            except (DataInvariantError, PermanentEpisodeDataError) as error:
                message = str(error)
                report = _failed_stream_report(episode, stream, message)
                errors.append(f"{stream}: {message}")
                if isinstance(error, PermanentEpisodeDataError):
                    permanent_input_errors += 1
            finally:
                if self._opensearch is not None or self._faiss_store is not None:
                    self._perf["vector_service_seconds"] += (
                        time.perf_counter()
                        - stream_started
                        - (self._perf["compute_seconds"] - compute_before)
                    )
            reports.append(report)

        if self.output_mode == "opensearch":
            for report in reports:
                report.pop("embedding", None)

        if self.output_mode == "faiss" and self._faiss_store is None:
            successful = [report for report in reports if report["success"]]
            failed = [report for report in reports if not report["success"]]
            faiss_ids = self._submit_faiss_episode(
                episode,
                vectors={report["stream"]: report["embedding"] for report in successful},
                failures={report["stream"]: "data_invariant" for report in failed},
            )
            for report in reports:
                report.pop("embedding", None)
                if report["success"]:
                    report["faiss_id"] = faiss_ids[report["stream"]]

        result = {
            "result_schema_version": 3
            if self._opensearch is not None
            else 2
            if self._faiss_store is not None
            else 1,
            "output_mode": self.output_mode,
            "feature_space_id": feature_space_id,
            "algorithm_id": feature_space_id,
            "success": not errors,
            "model": {
                "model_id": self.model_id,
                "base_url": self.base_url,
                "embedding_dim": embedding_dim,
                **(
                    {"model_revision": self._opensearch.profile.model_revision}
                    if self._opensearch is not None
                    else {}
                ),
            },
            "streams": reports,
            "error_message": "; ".join(errors),
        }
        store_operator_result(episode, self.name, result)
        if errors and permanent_input_errors == len(errors):
            raise PermanentEpisodeDataError("; ".join(errors))
        if errors and (self._opensearch is not None or self._faiss_store is not None):
            raise DataInvariantError(
                "vector embedding coverage is incomplete: " + "; ".join(errors)
            )
        selected = getattr(self, "_selected_governance_outputs", None)
        if result["success"] and (
            selected is None or ("tags", "video_embedding_available") in selected
        ):
            episode.add_tag("video_embedding_available", stage_name=self.name)
        for name, value in (
            ("video_embedding_stream_count", len(reports) - len(errors)),
            ("video_embedding_dimension", embedding_dim),
            ("video_embedding_model", self.model_id),
        ):
            if selected is None or ("attributes", name) in selected:
                episode.record_attribute(name, value, stage_name=self.name)
        episode.record_passed(
            self.name,
            f"embedded_streams={len(reports) - len(errors)}; stream_errors={len(errors)}",
        )

    def _feature_space_id(self, streams: Sequence[str]) -> str:
        del streams
        return compute_algorithm_id(
            self.vector_configuration(),
            profile=self._opensearch.profile if self._opensearch else None,
            preprocessing_context=(
                self._opensearch.preprocessing_context
                if self._opensearch
                else self._faiss_store.preprocessing_context
                if self._faiss_store
                else None
            ),
        )

    def vector_configuration(self) -> dict[str, object]:
        """Return pure producer configuration for Dataset workers, without clients."""
        return {
            "output_mode": self.output_mode,
            "model_id": self.model_id,
            "dimension": self.dimension,
            "aggregation": self.aggregation,
            "frame_rate": self.frame_rate,
            "image_size": self.image_size,
            "streams": self.streams,
            "metadata_fields": self.metadata_fields,
        }

    def _opensearch_stream(
        self, episode: Episode, stream: str, feature_space_id: str
    ) -> dict[str, Any]:
        client = self._opensearch
        assert client is not None
        client.dataset(episode)
        fields: dict[str, object] = {
            "schema_version": 2,
            "video_uri": video_uri(episode, stream),
            "dataset_path": episode.source_ref.dataset_uri,
            "episode_index": _episode_index(episode),
            "algorithm_id": feature_space_id,
            "feature_key": stream,
            "model_id": self.model_id,
            "model_revision": client.profile.model_revision,
            "dimension": client.profile.dimension,
        }
        vector_id = vector_identity(fields)
        report: dict[str, Any] = {}
        metadata = client.project_metadata(episode)
        existing: dict[str, Any] | None
        existing = client.fetch([vector_id]).get(vector_id)
        reused = existing is not None
        if existing is None:
            if self._embed_batch is None:
                self._initialize_embedding_client()
            report = self._embed_stream(episode, stream)
            vector = report.pop("embedding")
            existing = client.write(
                {
                    **fields,
                    "vector_id": vector_id,
                    "vector_digest": vector_digest(vector, client.profile.dimension),
                    "dedup_status": 0,
                    "duplicate_of_episode_index": None,
                    **metadata,
                },
                vector,
            )
        client.validate_document(existing, fields)
        digest = str(existing["fields"]["vector_digest"])
        if any(existing["fields"].get(k) != v for k, v in metadata.items()):
            if not client.supports_metadata_updates:
                raise DataInvariantError("immutable vector query metadata has changed")
            client.update_metadata(vector_id, metadata)
        # Sampling evidence is not part of the service schema; a reuse must not invent it.
        return {
            "stream": stream,
            "success": True,
            "video_uri": video_uri(episode, stream),
            "total_frames": report.get("total_frames"),
            "sampled_frame_indices": report.get("sampled_frame_indices"),
            "sampled_frame_count": report.get("sampled_frame_count"),
            "error_message": "",
            "reused": reused,
            "vector_id": vector_id,
            "vector_digest": digest,
            "vector_ref": {
                "backend": "opensearch",
                "binding_id": client.profile.binding_id,
                "service_generation": client.profile.service_generation,
                "algorithm_id": feature_space_id,
                "vector_id": vector_id,
                "video_uri": fields["video_uri"],
                "dataset_path": fields["dataset_path"],
                "episode_index": fields["episode_index"],
                "feature_key": stream,
            },
        }

    def _reusable_faiss_stream(
        self, episode: Episode, stream: str, algorithm_id: str
    ) -> dict[str, Any]:
        store = self._faiss_store
        assert store is not None
        if self.output_dimension is None:
            raise ConfigurationError("reusable Faiss requires an explicit embedding dimension")
        fields: dict[str, object] = {
            "schema_version": 2,
            "video_uri": video_uri(episode, stream),
            "algorithm_id": algorithm_id,
            "dataset_path": episode.source_ref.dataset_uri,
            "episode_index": _episode_index(episode),
            "feature_key": stream,
            "model_id": self.model_id,
            "model_revision": self.model_id,
            "dimension": self.output_dimension,
        }
        vector_id = vector_identity(fields)
        metadata = project_vector_metadata(episode, self.metadata_fields)
        report: dict[str, Any] = {}
        with store.writing(vector_id):
            existing = store.fetch([vector_id]).get(vector_id)
            reused = existing is not None
            if existing is None:
                if self._embed_batch is None:
                    self._initialize_embedding_client()
                report = self._embed_stream(episode, stream)
                vector = report.pop("embedding")
                digest = vector_digest(vector, self.output_dimension)
                store.write(
                    {
                        **fields,
                        **metadata,
                        "vector_id": vector_id,
                        "vector_digest": digest,
                        "dedup_status": 0,
                        "duplicate_of_episode_index": None,
                    },
                    vector,
                )
            else:
                if any(existing["fields"].get(k) != v for k, v in fields.items()):
                    raise DataInvariantError("Faiss vector source/algorithm identity conflicts")
                digest = existing["fields"]["vector_digest"]
                updates = {
                    key: value
                    for key, value in metadata.items()
                    if existing["fields"].get(key) != value
                }
                if updates:
                    store.update_metadata(vector_id, updates)
        return {
            "stream": stream,
            "success": True,
            "video_uri": fields["video_uri"],
            "total_frames": report.get("total_frames"),
            "sampled_frame_indices": report.get("sampled_frame_indices"),
            "sampled_frame_count": report.get("sampled_frame_count"),
            "error_message": "",
            "reused": reused,
            "vector_id": vector_id,
            "vector_digest": digest,
            "queryable": True,
            "vector_ref": {
                "backend": "faiss",
                "store_name": store.store_name,
                "vector_id": vector_id,
                **{
                    key: fields[key]
                    for key in (
                        "video_uri",
                        "algorithm_id",
                        "dataset_path",
                        "episode_index",
                        "feature_key",
                    )
                },
            },
        }

    def _submit_faiss_episode(
        self,
        episode: Episode,
        *,
        vectors: Mapping[str, Sequence[float]],
        failures: Mapping[str, str],
    ) -> dict[str, int]:
        coordinator = self._faiss_index_coordinator
        if coordinator is None:  # pragma: no cover - guarded by constructor
            raise RuntimeError("faiss_index_coordinator is unavailable")
        return coordinator.submit_episode(
            dataset_uri=episode.source_ref.dataset_uri,
            episode_uid=episode.episode_uid,
            source_order=episode.source_ref.source_order,
            vectors=vectors,
            failures=failures,
            index_fingerprint=self._index_fingerprint(),
            index_metadata=self._index_metadata(),
        )

    def _index_fingerprint(self) -> str:
        payload = {
            **self._index_metadata(),
            "dimension": self.output_dimension,
            "aggregation": _AGGREGATIONS[self.aggregation],
            "preprocessing": _PREPROCESSING,
            "sampling": _SAMPLING,
            "max_sample_duration_seconds": _MAX_SAMPLE_DURATION_SECONDS,
        }
        return canonical_digest(payload)

    def _index_metadata(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "base_url": self.base_url,
            "frame_rate": self.frame_rate,
            "image_size": self.image_size,
        }

    def _embed_stream(self, episode: Episode, stream: str) -> dict[str, Any]:
        if self._embed_batch is None:  # pragma: no cover - guarded by process_episode
            raise RuntimeError("video_embedding setup() must run before processing")
        started = time.perf_counter()
        try:
            with ExitStack() as media:
                try:
                    path = media.enter_context(
                        acquire_video_path(episode, stream, self._media_accessor)
                    )
                except RetryableStorageError as error:
                    if not self.tolerates_episode_execution_errors:
                        raise
                    if self.output_mode == "faiss" and self._faiss_store is None:
                        self._submit_faiss_episode(
                            episode, vectors={}, failures={"__episode__": "transient_io"}
                        )
                    context = current_correlation_context()
                    raise EpisodeExecutionError(
                        str(error),
                        context=ExecutionContext(
                            stage_name=self.name,
                            episode_uid=episode.episode_uid,
                            task_id=None if context is None else context.task_id,
                            run_id=None if context is None else context.run_id,
                        ),
                    ) from error
                self._perf["media_acquire_seconds"] += time.perf_counter() - started
                last_error: Exception | None = None
                invalid_input: PermanentEpisodeDataError | None = None
                for backend in tuple(self._decoder_backend_order):
                    self._perf["decoder_attempts"] += 1
                    consumer_error: BaseException | None = None
                    try:
                        sampled, frame_embeddings = self._consume_embedding_frames(path, backend)
                    except FrameConsumerError as error:
                        consumer_error = error.__cause__
                        assert consumer_error is not None
                    except (MemoryError, PermissionError, ContractError):
                        raise
                    except Exception as error:  # noqa: BLE001 - existing decoder fallback
                        # Preserve the diagnostic stack without keeping a failed
                        # decoder's frame arrays and batches alive across fallback.
                        chain: list[BaseException] = [error]
                        cleared: set[int] = set()
                        while chain:
                            item = chain.pop()
                            if id(item) in cleared:
                                continue
                            cleared.add(id(item))
                            if item.__traceback__ is not None:
                                traceback.clear_frames(item.__traceback__)
                            chain.extend(
                                child
                                for child in (item.__cause__, item.__context__)
                                if child is not None
                            )
                        last_error = error
                        if isinstance(error, PermanentEpisodeDataError):
                            invalid_input = error
                        _LOGGER.warning(
                            "embedding decoder fallback episode_uid=%s stream=%s backend=%s "
                            "error_type=%s",
                            episode.episode_uid,
                            stream,
                            backend,
                            type(error).__name__,
                        )
                        continue
                    if consumer_error is not None:
                        # Re-raise outside the wrapper handler to preserve the
                        # original transport cause instead of creating a cycle.
                        raise consumer_error
                    if backend != self._decoder_backend_order[0]:
                        self._decoder_backend_order.remove(backend)
                        self._decoder_backend_order.insert(0, backend)
                    self._perf["decoder_backend"] = backend
                    return {
                        "stream": stream,
                        "success": True,
                        "video_uri": video_uri(episode, stream),
                        "total_frames": sampled.total_frames
                        if sampled.total_frames_known
                        else None,
                        "sampled_frame_indices": list(sampled.frame_indices),
                        "sampled_frame_count": len(sampled.frame_indices),
                        "embedding": _aggregate_embeddings(frame_embeddings, self.aggregation),
                        "error_message": "",
                    }
                if invalid_input is not None:
                    raise invalid_input
                raise DataInvariantError(
                    f"cannot decode episode media: {path}: {last_error}"
                ) from last_error
        finally:
            self._perf["compute_seconds"] += time.perf_counter() - started

    def _consume_embedding_frames(
        self, path: Path, backend: str
    ) -> tuple[SampledVideoFrames, list[Sequence[float]]]:
        client = self._embed_batch
        assert client is not None
        # The private injected callback stays on the Stage thread. Default remote
        # inference uses the explicit prepared-frame entry on its owned I/O loop.
        io = (
            _EmbeddingIO(client, self._perf)
            if isinstance(client, DashScopeEmbeddingClient)
            else None
        )
        batch: list[Any] = []
        vectors: list[Sequence[float]] = []
        pending_count = pending_bytes = 0
        consumer_seconds = 0.0

        def finish() -> None:
            nonlocal pending_count, pending_bytes
            if io is None or not pending_count:
                return
            waited = time.perf_counter()
            try:
                result = io.result()
                if len(result) != pending_count:
                    raise RuntimeError("embedding service returned the wrong batch size")
                vectors.extend(result)
            except Exception as error:
                raise FrameConsumerError("embedding batch failed") from error
            finally:
                self._perf["http_wait_seconds"] += time.perf_counter() - waited
            pending_count = pending_bytes = 0

        def submit() -> None:
            nonlocal batch, pending_count, pending_bytes
            if io is not None:
                finish()
                pending_count = len(batch)
                pending_bytes = sum(frame.nbytes for frame in batch)
                io.submit(batch)
            else:
                result = list(client(batch))
                if len(result) != len(batch):
                    raise RuntimeError("embedding service returned the wrong batch size")
                vectors.extend(result)
            batch = []

        def consume(frame: Any) -> None:
            nonlocal consumer_seconds
            visit_started = time.perf_counter()
            try:
                resized = _resize_short_side(frame, self.image_size)
                self._perf["resize_seconds"] += time.perf_counter() - visit_started
                batch.append(resized)
                self._perf["sampled_frames"] += 1
                self._perf["max_buffered_frames"] = max(
                    self._perf["max_buffered_frames"], pending_count + len(batch)
                )
                self._perf["max_buffered_rgb_bytes"] = max(
                    self._perf["max_buffered_rgb_bytes"],
                    pending_bytes + sum(item.nbytes for item in batch),
                )
                if len(batch) == self.inference_batch_size:
                    submit()
            finally:
                consumer_seconds += time.perf_counter() - visit_started

        def decode() -> SampledVideoFrames:
            decode_started = time.perf_counter()
            try:
                return consume_rgb_frames(
                    path,
                    frame_rate=self.frame_rate,
                    max_duration_seconds=_MAX_SAMPLE_DURATION_SECONDS,
                    backend=backend,
                    consume=consume,
                )
            finally:
                self._perf["decode_seconds"] += (
                    time.perf_counter() - decode_started - consumer_seconds
                )

        try:
            if io is None:
                sampled = decode()
                if batch:
                    try:
                        submit()
                    except Exception as error:
                        raise FrameConsumerError("embedding batch failed") from error
            else:
                with io:
                    sampled = decode()
                    if batch:
                        submit()
                    finish()
            return sampled, vectors
        finally:
            batch.clear()


def _failed_stream_report(episode: Episode, stream: str, message: str) -> dict[str, Any]:
    return {
        "stream": stream,
        "success": False,
        "video_uri": video_uri(episode, stream) if stream in episode.media else "",
        "total_frames": 0,
        "sampled_frame_indices": [],
        "sampled_frame_count": 0,
        "embedding": [],
        "error_message": message,
    }


def _aggregate_embeddings(
    values: Sequence[Sequence[float]], aggregation: str = "temporal_ab3"
) -> list[float]:
    try:
        np = import_module("numpy")
    except ModuleNotFoundError as error:  # pragma: no cover - optional dependency boundary
        raise ConfigurationError("video_embedding requires the 'media' extra") from error
    _output_dimension(None, aggregation)
    matrix = np.asarray(values, dtype=np.float64 if aggregation == "temporal_ab3" else np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise RuntimeError("embedding service returned an invalid embedding matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or (norms == 0).any():
        raise RuntimeError("embedding service returned non-finite or zero embeddings")
    normalized = matrix / norms
    vector = normalized.mean(axis=0)
    if aggregation == "temporal_ab3":
        time_positions = (np.arange(len(matrix)) + 0.5) / len(matrix)
        weights = -np.sqrt(2.0) * np.cos(np.pi * time_positions)
        temporal = np.einsum("n,nd->d", weights, normalized) / len(matrix)
        vector = np.concatenate((vector, 3.0 * temporal))
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm == 0:
        raise RuntimeError("embedding service returned a zero video embedding")
    return cast(list[float], (vector / norm).astype(np.float32).tolist())


def _validate_streams(streams: Sequence[str] | None) -> None:
    if (
        isinstance(streams, str)
        or streams is not None
        and (
            not isinstance(streams, Sequence)
            or not streams
            or any(not isinstance(stream, str) or not stream for stream in streams)
        )
    ):
        raise ValueError("streams must contain non-empty strings or be null")


def _validate_non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _validate_positive_number(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")


def _validate_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
