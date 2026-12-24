"""Worker-side access to the named checkpoint actor without importing LMDB."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Iterable
from typing import Any

try:
    import ray
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "Ray checkpoint support requires the 'ray' extra: "
        "pip install 'roboflywheel-recipe[ray,checkpoint]'"
    ) from error

from recipe.common.checkpoint.limits import DEFAULT_LOOKUP_MAX_RECORDS
from recipe.common.core.errors import ContractError

CHECKPOINT_ACTOR_NAMESPACE = "roboflywheel_curator_checkpoint"


def vector_service_control_actor_name(
    endpoint: str, instance_id: str, table_name: str, generation: str
) -> str:
    identity = json.dumps([endpoint.rstrip("/"), instance_id, table_name, generation])
    return "vector-service-" + hashlib.sha256(identity.encode()).hexdigest()


class _VectorServiceControlActor:
    """Binding-wide query permits without per-vector state."""

    def __init__(self, qps: float) -> None:
        self.qps = qps
        self._query_lock = asyncio.Lock()
        self._last_query = 0.0

    async def check_binding(self, qps: float) -> None:
        if self.qps != qps:
            raise ValueError("OpenSearch shared binding has a different query_qps")

    async def acquire_query(self) -> None:
        async with self._query_lock:
            delay = self._last_query + 1.0 / self.qps - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._last_query = time.monotonic()


class RayVectorServiceControl:
    """Worker adapter; it serializes small permits only, never embedding payloads."""

    def __init__(
        self,
        *,
        endpoint: str,
        instance_id: str,
        table_name: str,
        generation: str,
        qps: float,
        timeout: float = 30.0,
    ) -> None:
        if not ray.is_initialized():
            raise RuntimeError(
                "OpenSearch shared control requires an initialized execution cluster"
            )
        self.timeout = timeout
        self._actor = (
            ray.remote(_VectorServiceControlActor)
            .options(
                name=vector_service_control_actor_name(
                    endpoint, instance_id, table_name, generation
                ),
                namespace="roboflywheel_vector_service",
                lifetime="detached",
                get_if_exists=True,
                num_cpus=0,
                max_restarts=0,
                max_task_retries=0,
            )
            .remote(qps)
        )
        self._get(self._actor.check_binding.remote(qps))

    def _get(self, value: Any) -> Any:
        return ray.get(value, timeout=self.timeout)

    def acquire_query(self) -> None:
        self._get(self._actor.acquire_query.remote())


def checkpoint_actor_name(run_id: str, *, actor_scope: str | None = None) -> str:
    normalized = _validate_run_id(run_id)
    if actor_scope is not None:
        _validate_run_id(actor_scope)
        normalized = json.dumps(
            [normalized, actor_scope], ensure_ascii=False, separators=(",", ":")
        )
    return f"checkpoint-{hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:24]}"


def get_checkpoint_actor_handle(*, run_id: str, actor_scope: str | None = None) -> Any | None:
    if not ray.is_initialized():
        return None
    try:
        return ray.get_actor(
            name=checkpoint_actor_name(run_id, actor_scope=actor_scope),
            namespace=CHECKPOINT_ACTOR_NAMESPACE,
        )
    except ValueError:
        return None


def lookup_result_tasks(
    *, run_id: str, task_ids: Iterable[str]
) -> tuple[dict[str, object] | None, ...]:
    """Query complete Task commits; partial Episode completion is unsupported."""
    actor = get_checkpoint_actor_handle(run_id=run_id)
    if actor is None:
        raise ContractError(f"checkpoint actor unavailable for run_id={run_id!r}")
    from itertools import islice

    values = iter(task_ids)
    found: list[dict[str, object] | None] = []
    while batch := tuple(islice(values, DEFAULT_LOOKUP_MAX_RECORDS)):
        result = ray.get(actor.lookup_result_tasks.remote(list(batch)))
        if not isinstance(result, list) or len(result) != len(batch):
            raise ContractError("checkpoint Task lookup length differs")
        found.extend(result)
    return tuple(found)


def _validate_run_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("run_id must be non-empty")
    return value
