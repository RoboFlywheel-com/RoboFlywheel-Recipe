"""Ray detached actor lifecycle for per-run checkpoint persistence."""

from __future__ import annotations

import logging
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from typing import Any, cast

try:
    import ray
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "Ray checkpoint support requires the 'ray' extra: "
        "pip install 'roboflywheel-recipe[ray,checkpoint]'"
    ) from error

from recipe.common.checkpoint._paths import normalize_local_checkpoint_path
from recipe.common.checkpoint.limits import DEFAULT_LMDB_MAP_SIZE, DEFAULT_LOOKUP_MAX_RECORDS
from recipe.common.checkpoint.records import CompletionIdentity
from recipe.common.core.errors import ConfigurationError, ContractError, DataInvariantError
from recipe.executor.ray_client import (
    CHECKPOINT_ACTOR_NAMESPACE,
    checkpoint_actor_name,
    get_checkpoint_actor_handle,
)
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.checkpoint.result_shards import ResultShardCommitStore, ResultShardDescriptor
from recipe.govern.checkpoint.run import load_run_checkpoint

_LOGGER = logging.getLogger(__name__)


class _CheckpointActorImpl:
    def __init__(
        self,
        checkpoint_path: str,
        run_id: str,
        map_size: int,
        result_protocol: str,
        shared_datasets: bool = False,
    ) -> None:
        self._checkpoint_path = str(
            normalize_local_checkpoint_path(checkpoint_path).expanduser().resolve()
        )
        self._run_id = run_id
        self._configured_map_size = map_size
        run_record = load_run_checkpoint(self._checkpoint_path, run_id=run_id)
        if run_record is None:
            raise DataInvariantError(
                f"checkpoint actor requires an existing run checkpoint for run_id={run_id!r}"
            )
        self._identity = CompletionIdentity.from_hex(
            plan_fingerprint=run_record.plan_fingerprint,
            source_fingerprint=run_record.source_fingerprint,
        )
        if result_protocol != "result-shard/v1":
            raise ConfigurationError("old checkpoint result protocols are unsupported")
        if run_record.result_protocol != result_protocol:
            raise ContractError("checkpoint actor result protocol differs from run.json")
        self._result_protocol = result_protocol
        self._shard_store = ResultShardCommitStore(
            self._checkpoint_path,
            run_id=run_id,
            plan_fingerprint=run_record.plan_fingerprint,
            source_fingerprint=run_record.source_fingerprint,
            map_size=map_size,
            shared_datasets=shared_datasets,
        )

    def _require_shard_store(self) -> ResultShardCommitStore:
        return self._shard_store

    def register_dataset_binding(self, binding: dict[str, object]) -> None:
        self._shard_store.register_dataset_binding(DatasetCheckpointBinding.from_dict(binding))

    def get_dataset_binding(self, dataset_id: str) -> dict[str, object] | None:
        binding = self._shard_store.get_dataset_binding(dataset_id)
        return None if binding is None else binding.to_dict()

    def mark_dataset_published(
        self, dataset_id: str, binding_digest: str, completion_digest: str
    ) -> None:
        self._shard_store.mark_dataset_published(dataset_id, binding_digest, completion_digest)

    def get_dataset_publication(self, dataset_id: str) -> dict[str, object] | None:
        return self._shard_store.get_dataset_publication(dataset_id)

    def get_aggregate_completion(self, dataset_id: str) -> dict[str, object] | None:
        return self._require_shard_store().get_aggregate_completion(dataset_id)

    def record_aggregate_completion(self, dataset_id: str, completion: dict[str, object]) -> None:
        self._require_shard_store().record_aggregate_completion(dataset_id, completion)

    def aggregate_task_digests(self, task_ids: list[str]) -> tuple[str | None, ...]:
        if len(task_ids) > DEFAULT_LOOKUP_MAX_RECORDS:
            raise ValueError("Task identity lookup batch is too large")
        return self._require_shard_store().aggregate_task_digests(task_ids)

    def record_dataset_output(
        self, dataset_id: str, binding_digest: str, output_summary: dict[str, object]
    ) -> None:
        self._shard_store.record_dataset_output(dataset_id, binding_digest, output_summary)

    def get_dataset_output(self, dataset_id: str) -> dict[str, object] | None:
        return self._shard_store.get_dataset_output(dataset_id)

    def describe(self) -> dict[str, object]:
        context = ray.get_runtime_context()
        from ray.util import get_node_ip_address

        get_node_ip = cast(Callable[[], str], get_node_ip_address)

        return {
            "node_id": str(context.get_node_id()),
            "node_ip": str(get_node_ip()),
            "checkpoint_path": self._checkpoint_path,
            "run_id": self._run_id,
            "database_path": str(self._shard_store.path),
            "configured_map_size": self._configured_map_size,
            "map_size": self._configured_map_size,
            "result_protocol": self._result_protocol,
            "shared_datasets": self._shard_store.shared_datasets,
        }

    def commit_result_shard(
        self,
        descriptor: dict[str, object],
        local_inputs: dict[str, dict[str, object]] | None = None,
        task_bindings: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self._require_shard_store().commit(
            ResultShardDescriptor.from_dict(descriptor),
            local_inputs=local_inputs,
            task_bindings=task_bindings,
        )

    def commit_result_shards(
        self,
        descriptors: list[dict[str, object]],
        local_inputs: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self._require_shard_store().commit_many(
            tuple(ResultShardDescriptor.from_dict(item) for item in descriptors),
            local_inputs=local_inputs,
        )

    def commit_replayed_task(
        self,
        descriptor: dict[str, object],
        task_id: str,
        proof: dict[str, object],
        task_binding: dict[str, object] | None = None,
    ) -> None:
        self._require_shard_store().commit(
            ResultShardDescriptor.from_dict(descriptor),
            local_inputs={task_id: proof},
            task_ids=(task_id,),
            task_bindings=None if task_binding is None else {task_id: task_binding},
        )

    def lookup_local_inputs(self, task_ids: list[str]) -> list[dict[str, object] | None]:
        if len(task_ids) > DEFAULT_LOOKUP_MAX_RECORDS:
            raise ValueError("local input Task lookup batch is too large")
        return list(self._require_shard_store().lookup_local_inputs(task_ids))

    def has_input_bindings(self) -> bool:
        return self._require_shard_store().has_input_bindings()

    def invalidate_inputs(self, task_ids: list[str], *, recompute: bool = False) -> None:
        if len(task_ids) > DEFAULT_LOOKUP_MAX_RECORDS:
            raise ValueError("Task invalidation batch is too large")
        self._require_shard_store().invalidate_inputs(task_ids, recompute=recompute)

    def lookup_task_commits(self, task_ids: list[str]) -> list[dict[str, object] | None]:
        """Read committed facts and SQL capabilities without opening result files."""
        if len(task_ids) > DEFAULT_LOOKUP_MAX_RECORDS:
            raise ValueError("Task lookup batch is too large")
        store = self._require_shard_store()
        descriptors = store.lookup_many(task_ids, validate_files=False)
        proofs = store.lookup_local_inputs(task_ids)
        return [
            None
            if descriptor is None
            else {"descriptor": descriptor.to_dict(), "local_inputs": proof}
            for descriptor, proof in zip(descriptors, proofs, strict=True)
        ]

    def reclaim_finalized_result_shards(self) -> None:
        self._require_shard_store().reclaim_finalized()

    def lookup_result_tasks(self, task_ids: list[str]) -> list[dict[str, object] | None]:
        if len(task_ids) > DEFAULT_LOOKUP_MAX_RECORDS:
            raise ValueError("result shard Task lookup batch is too large")
        return [
            None if item is None else item.to_dict()
            for item in self._require_shard_store().lookup_many(task_ids)
        ]

    def scan_result_shards(
        self, after_shard_id: str | None = None, limit: int = 1024
    ) -> list[dict[str, object]]:
        if not 0 < limit <= 1024:
            raise ValueError("result shard scan limit must be 1..1024")
        descriptors = (
            descriptor.to_dict()
            for descriptor in self._require_shard_store().iter_shards(after_shard_id=after_shard_id)
        )
        return list(islice(descriptors, limit))

    def close(self) -> None:
        store = self._shard_store
        store.close()


_CheckpointActor = cast(
    Any,
    cast(Any, ray.remote)(num_cpus=0, max_concurrency=1)(_CheckpointActorImpl),
)


def create_or_get_checkpoint_actor(
    checkpoint_path: str | Path,
    *,
    run_id: str,
    result_protocol: str,
    map_size: int = DEFAULT_LMDB_MAP_SIZE,
    actor_scope: str | None = None,
    shared_datasets: bool = False,
) -> Any:
    """Create or reconnect to the detached single writer for one logical run."""

    _require_initialized_ray()
    if not isinstance(map_size, int) or isinstance(map_size, bool) or map_size <= 0:
        raise ValueError("map_size must be a positive integer")
    if type(shared_datasets) is not bool:
        raise ValueError("shared_datasets must be a boolean")
    normalized_path = str(normalize_local_checkpoint_path(checkpoint_path).expanduser().resolve())
    options: dict[str, object] = {
        "name": checkpoint_actor_name(run_id, actor_scope=actor_scope),
        "namespace": CHECKPOINT_ACTOR_NAMESPACE,
        "lifetime": "detached",
        "get_if_exists": True,
    }
    heads = [
        node
        for node in ray.nodes()
        if node["Alive"] and node.get("Resources", {}).get("node:__internal_head__")
    ]
    if len(heads) != 1:
        raise ConfigurationError("checkpoint requires exactly one live Ray Head")
    head_id = heads[0]["NodeID"]
    if ray.get_runtime_context().get_node_id() != head_id:
        raise ConfigurationError("checkpoint Driver must run on the Ray Head with paths.local_root")
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(head_id, soft=False)
    actor_class = _CheckpointActor.options(**options)
    actor = (
        actor_class.remote(normalized_path, run_id, map_size, result_protocol, shared_datasets=True)
        if shared_datasets
        else actor_class.remote(normalized_path, run_id, map_size, result_protocol)
    )
    description = ray.get(actor.describe.remote())
    if description["checkpoint_path"] != normalized_path:
        raise ConfigurationError(
            f"run_id {run_id!r} already owns checkpoint path "
            f"{description['checkpoint_path']!r}, not {normalized_path!r}"
        )
    if description["configured_map_size"] != map_size:
        raise ConfigurationError(
            f"run_id {run_id!r} checkpoint actor already uses LMDB map_size "
            f"{description['configured_map_size']}, not {map_size}"
        )
    if description.get("shared_datasets", False) != shared_datasets:
        raise ConfigurationError("checkpoint actor shared Dataset layout differs")
    if description["result_protocol"] != result_protocol:
        raise ConfigurationError(
            f"run_id {run_id!r} checkpoint actor uses result protocol "
            f"{description['result_protocol']!r}, not {result_protocol!r}"
        )
    if description["node_ip"] != heads[0]["NodeManagerAddress"]:
        raise ConfigurationError("checkpoint actor must remain on the Ray Head")
    return actor


def get_checkpoint_actor(*, run_id: str, actor_scope: str | None = None) -> Any | None:
    return get_checkpoint_actor_handle(run_id=run_id, actor_scope=actor_scope)


def shutdown_checkpoint_actor(*, run_id: str, actor_scope: str | None = None) -> None:
    """Close and kill the detached actor after a normally handled Driver run."""

    actor = get_checkpoint_actor(run_id=run_id, actor_scope=actor_scope)
    if actor is None:
        return
    try:
        ray.get(actor.close.remote(), timeout=30)
    except Exception:
        _LOGGER.warning("failed to close checkpoint actor for run_id=%s", run_id, exc_info=True)
    finally:
        ray.kill(actor, no_restart=True)


def _require_initialized_ray() -> None:
    if not ray.is_initialized():
        raise ContractError("checkpoint actor requires an initialized Ray cluster")
