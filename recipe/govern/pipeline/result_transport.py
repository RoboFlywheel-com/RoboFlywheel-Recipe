"""Stage complete results in bounded, node-owned Ray memory."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.executor.ray_data.dataset_admission import compute_task_coverage
from recipe.executor.ray_data.object_transport import NodeResultReference
from recipe.govern.checkpoint.result_shards import (
    DEFAULT_RESULT_SHARD_MAX_BYTES,
    ResultShardDescriptor,
    encode_result_shard,
    encode_task_result_identity,
)
from recipe.govern.pipeline.result_processing import ResultMemoryEstimator
from recipe.govern.stages.writers.governance import GovernanceTaskResult


@dataclass(frozen=True)
class StagedTaskResult:
    dataset_id: str
    object: NodeResultReference
    task_id: str
    coverage: tuple[int, str]
    raw_bytes: int
    encoded_bytes: int
    descriptor: ResultShardDescriptor


@dataclass
class WorkerResultStager:
    owners: dict[str, Any]
    run_id: str
    plan_fingerprint: str
    source_fingerprint: str
    max_episode_rows: int = 1
    max_input_batch_rows: int = 1
    _work_token: str | None = None
    _work_bytes: int = 0
    _work_rows: int = 0

    def scheduling_admission(self, resources: dict[str, Any], batch_size: int) -> Any:
        from recipe.executor.ray_data.result_admission import (
            NodeOutputAdmission,
            install_result_admission,
        )

        install_result_admission()
        return NodeOutputAdmission(
            self.owners,
            self.max_episode_rows * max(batch_size, self.max_input_batch_rows),
            resources,
        )

    @contextmanager
    def processing_scope(self, items: Sequence[object]) -> Iterator[None]:
        import ray
        from ray.data._internal.execution.interfaces.task_context import TaskContext

        context = TaskContext.get_current()
        lease = None if context is None else context.kwargs.get("recipe_result_lease")
        if lease is None:
            raise RuntimeError("terminal result lacks a scheduler output reservation")
        node_id, token = lease
        if node_id != ray.get_runtime_context().get_node_id():
            raise RuntimeError("terminal reservation differs from actual execution node")
        self._work_token = token
        self._work_bytes = self._work_rows = 0
        try:
            yield
        finally:
            self._work_token = None

    def encode_with_context(self, envelope: Any) -> object:
        from recipe.executor.ray_data.dynamic_stream import BackendTaskEnvelope

        if not isinstance(envelope, BackendTaskEnvelope):
            raise DataInvariantError("context-aware result encoder requires a backend envelope")
        views = [
            view
            for view in envelope.context.stage_views
            if hasattr(view, "plan_fingerprint") and hasattr(view, "source_fingerprint")
        ]
        if len(views) != 1:
            raise DataInvariantError("dynamic result requires exactly one checkpoint identity view")
        view = views[0]
        if isinstance(envelope.item, GovernanceTaskResult) and any(
            row.identity.dataset_id != envelope.context.dataset_id
            or row.identity.governance_plan_fingerprint != view.plan_fingerprint
            for row in envelope.item.rows
        ):
            raise DataInvariantError("dynamic result differs from its prepared Dataset identity")
        return self._encode(envelope.item, view.plan_fingerprint, view.source_fingerprint)

    def __call__(self, result: object) -> object:
        return self._encode(result, self.plan_fingerprint, self.source_fingerprint)

    def _encode(self, result: object, plan_fingerprint: str, source_fingerprint: str) -> object:
        if not isinstance(result, GovernanceTaskResult):
            return result
        import ray

        owner = self.owners[ray.get_runtime_context().get_node_id()]
        measurement = ResultMemoryEstimator().measure(result)
        # Small Tasks still need a Parquet footer and complete typed schema.
        hint = max(64 * 1024, measurement.encoded_hint_bytes)
        self._work_bytes += measurement.raw_bytes + 3 * hint
        self._work_rows += len(result.rows)
        if self._work_token is None:
            raise RuntimeError("worker result staging requires a batch processing lease")
        ray.get(owner.observe_work.remote(self._work_token, self._work_bytes, self._work_rows))
        # The work lease covers producer encoding; the node lease covers Actor
        # decoding, retained checkpoint bytes and object-store serialization.
        amount = measurement.raw_bytes + 2 * hint
        token = ray.get(owner.take_result_lease.remote(self._work_token, amount))
        self._work_bytes = max(0, self._work_bytes - amount)
        try:
            started = time.monotonic()
            identity, encoded_bytes = encode_task_result_identity(result)
            if encoded_bytes > DEFAULT_RESULT_SHARD_MAX_BYTES:
                raise DataInvariantError("one complete Task exceeds result shard budget")
            descriptor, payload = encode_result_shard(
                (result,),
                run_id=self.run_id,
                max_bytes=min(DEFAULT_RESULT_SHARD_MAX_BYTES, hint),
                plan_fingerprint=plan_fingerprint,
                source_fingerprint=source_fingerprint,
                task_identities=(identity,),
            )
            ray.get(
                owner.store.options(concurrency_group="store").remote(
                    result,
                    token,
                    checkpoint=payload,
                    encoding_seconds=time.monotonic() - started,
                )
            )
            return StagedTaskResult(
                result.rows[0].identity.dataset_id,
                NodeResultReference(owner, token),
                result.task_id,
                compute_task_coverage(result.episode_uids),
                measurement.raw_bytes,
                hint,
                descriptor,
            )
        except BaseException:
            ray.get(owner.release.remote(token))
            raise


def terminal_task_coverage(item: object) -> tuple[int, str]:
    if isinstance(item, StagedTaskResult):
        return item.coverage
    return compute_task_coverage(getattr(item, "episode_uids", ()))
