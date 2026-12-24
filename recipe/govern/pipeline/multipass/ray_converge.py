"""Dataset execution adapter with bounded, verified Driver-to-Worker transfer."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import CancelledError
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

from recipe.common.core import DataInvariantError
from recipe.common.storage import (
    ArtifactRef,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
    VerificationLevel,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.artifacts import exclusive_claim
from recipe.common.storage.errors import ControlRecordConflictError
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeExecutionContext,
    ConvergePublicationContext,
    ReadWorkerBudgetExceeded,
    ReadWorkerFactory,
    requires_shared_write_coordination,
)
from recipe.govern.pipeline.multipass.inline_provider import InlineEvidenceRecord
from recipe.govern.pipeline.multipass.models import DecisionRecord, canonical_json_bytes
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.task_plan_store import _task_from_dict, task_to_dict

# Transfer budgets bound transport buffers; persisted Episode evidence is never decoded media.
_TRANSFER_BYTES = 1024 * 1024
_CLEANUP_TIMEOUT_SECONDS = 30
_CANCEL_POLL_SECONDS = 0.25
_LOGGER = logging.getLogger(__name__)


@dataclass
class _WorkerClaimGuard:
    profile: Any
    registry: Any
    store_name: str
    root_uri: str
    key: str
    owner: str
    _store: Any = None

    def __call__(self) -> None:
        if self._store is None:
            if self.profile is None:
                from urllib.parse import unquote, urlsplit

                self._store = PosixArtifactStore(
                    Path(unquote(urlsplit(self.root_uri).path)), scope=StorageScope.CLUSTER_SHARED
                )
            else:
                from recipe.common.storage import NodeCredentialResolver, StorageFactory

                self._store = (
                    StorageFactory(self.registry, credentials=NodeCredentialResolver(os.environ))
                    .build(self.profile)
                    .require(self.store_name)
                )
        record = self._store.read_control_record(
            self._store.resolve(self.key, role=StorageRole.RUN_METADATA)
        )
        value = json.loads(record.payload)
        if value.get("owner") != self.owner or value.get("expires", 0) <= time.time():
            raise DataInvariantError("Dataset Worker write claim ownership was lost")


def _compute_node(nodes: list[dict[str, Any]], dataset_id: str) -> str:
    candidates = sorted(
        node["NodeID"]
        for node in nodes
        if node.get("Alive") and node.get("Resources", {}).get("CPU", 0) >= 1
    )
    if not candidates:
        raise RuntimeError("Dataset Converge requires a live CPU Worker node")
    ordinal = int(hashlib.sha256(dataset_id.encode()).hexdigest(), 16)
    return str(candidates[ordinal % len(candidates)])


class _SpoolProvider:
    def __init__(self, connection: sqlite3.Connection, manifest: Any) -> None:
        self.connection, self.manifest = connection, manifest

    def iter_records(self, shard: Any) -> Iterator[Mapping[str, object]]:
        if shard not in self.manifest.shards:
            raise DataInvariantError("unknown transferred provider shard")
        count = 0
        for (raw,) in self.connection.execute(
            "SELECT record FROM evidence WHERE shard=? ORDER BY position", (shard.logical_shard_id,)
        ):
            count += 1
            yield InlineEvidenceRecord.from_dict(json.loads(raw)).to_dict()
        if count != shard.record_count:
            raise DataInvariantError("transferred provider coverage differs")


class _SpoolState:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def iter_terminal_states(self, task_id: str) -> Iterator[tuple[int, dict[str, Any]]]:
        for position, raw in self.connection.execute(
            "SELECT state_position,state FROM evidence WHERE task=? ORDER BY state_position",
            (task_id,),
        ):
            yield position, json.loads(raw)


class _SpoolSource:
    def __init__(self, connection: sqlite3.Connection, manifest: Any) -> None:
        self.connection, self.manifests = connection, (manifest,)

    def iter_dataset_tasks(self, manifest: Any) -> Iterator[Any]:
        if manifest != self.manifests[0]:
            raise DataInvariantError("transferred source crosses Dataset boundary")
        for (raw,) in self.connection.execute("SELECT record FROM tasks ORDER BY position"):
            yield _task_from_dict(json.loads(raw), manifest)


class _TransferredStore(PosixArtifactStore):
    """Read-only original-reference view of verified Worker-local artifact copies."""

    def __init__(self, root: Path, refs: Mapping[str, ArtifactRef]) -> None:
        super().__init__(root, scope=StorageScope.NODE_LOCAL)
        self.refs = refs

    def verify(self, ref: ArtifactRef, *, level: Any = VerificationLevel.IDENTITY) -> Any:
        return super().verify(self.refs[ref.location.uri], level=level)

    def open_reader(self, location: Any, **kwargs: Any) -> Any:
        mapped = self.refs.get(location.uri)
        kwargs.pop("expected_version", None)
        return super().open_reader(location if mapped is None else mapped.location, **kwargs)

    def stat(self, location: Any) -> Any:
        mapped = self.refs.get(location.uri)
        return super().stat(location if mapped is None else mapped.location)

    def parse_location(self, uri: str, *, role: Any) -> Any:
        mapped = self.refs.get(uri)
        return mapped.location if mapped is not None else super().parse_location(uri, role=role)


class _DatasetWorker:
    def __init__(
        self,
        operation: Any,
        context: ConvergeExecutionContext,
        manifest: Any,
        stateful: bool,
        write_guard: Any = None,
        workspace: str | None = None,
        artifact_refs: Mapping[str, ArtifactRef] | None = None,
    ) -> None:
        self.root = (
            Path(workspace)
            if workspace is not None
            else Path(tempfile.mkdtemp(prefix="recipe-dataset-converge-"))
        )
        self.operation, self.manifest, self.stateful = operation, manifest, stateful
        self.write_guard = write_guard
        self.context = replace(context, scratch_root=self.root, source=None)
        self.connection = sqlite3.connect(self.root / "input.sqlite")
        if workspace is None:
            self.connection.executescript(
                "CREATE TABLE evidence(shard TEXT,task TEXT,position INTEGER,"
                "record TEXT,state_position INTEGER,state TEXT,"
                "PRIMARY KEY(shard,position));"
                "CREATE UNIQUE INDEX task_states ON evidence(task,state_position);"
                "CREATE TABLE tasks(position INTEGER PRIMARY KEY,record TEXT);"
            )
        self.refs: dict[str, ArtifactRef] = dict(artifact_refs or {})
        self.output: Any = None
        self.output_complete = False

    def node_id(self) -> str:
        import ray

        return str(ray.get_runtime_context().get_node_id())

    def phase_input(self) -> tuple[Any, ...]:
        return (
            self.operation,
            self.context,
            self.manifest,
            self.stateful,
            self.write_guard,
            str(self.root),
            self.refs,
        )

    def append_records(
        self,
        shard: str,
        task: str,
        offset: int,
        rows: list[tuple[dict[str, Any], int, dict[str, Any]]],
    ) -> None:
        self.connection.executemany(
            "INSERT INTO evidence VALUES(?,?,?,?,?,?)",
            (
                (
                    shard,
                    task,
                    offset + i,
                    canonical_json_bytes(record).decode(),
                    state_position,
                    canonical_json_bytes(state).decode(),
                )
                for i, (record, state_position, state) in enumerate(rows)
            ),
        )
        self.connection.commit()

    def append_tasks(self, offset: int, tasks: list[dict[str, object]]) -> None:
        self.connection.executemany(
            "INSERT INTO tasks VALUES(?,?)",
            ((offset + i, canonical_json_bytes(task).decode()) for i, task in enumerate(tasks)),
        )
        self.connection.commit()

    def _bind(self) -> _SpoolSource:
        if self.write_guard is not None:
            self.write_guard()
            binder = getattr(self.operation, "bind_write_guard", None)
            if binder is not None:
                binder(self.write_guard)
        source = _SpoolSource(self.connection, self.context.dataset)
        self.context = replace(self.context, source=cast(Any, source))
        for name, value in (
            ("bind_execution_context", self.context),
            ("bind_ordered_read_workers", _ordered_read_workers),
            ("bind_read_worker_capacity", _read_worker_capacity),
            ("bind_dataset_source_states", self._source_states(source)),
            ("bind_dataset_inputs", _SpoolProvider(self.connection, self.manifest)),
        ):
            callback = getattr(self.operation, name, None)
            if callback is not None:
                callback(value)
        return source

    def _source_states(self, source: _SpoolSource) -> Iterator[tuple[Any, Mapping[str, Any]]]:
        for task in source.iter_dataset_tasks(self.context.dataset):
            rows = self.connection.execute(
                "SELECT s.state_position,r.record,s.state FROM evidence s "
                "JOIN evidence r ON r.shard=s.shard AND r.position=s.state_position "
                "WHERE s.task=? ORDER BY s.state_position",
                (task.task_id,),
            )
            for position, (ref, row) in enumerate(zip(task.episode_refs, rows, strict=True)):
                offset, record, state = row
                if offset != position or json.loads(record)["episode_uid"] != ref.episode_uid:
                    raise DataInvariantError("transferred state and frozen source identity differ")
                yield ref, json.loads(state)

    def run(self) -> dict[str, object]:
        from recipe.govern.pipeline.multipass.dataset_runtime import _StateAwareConverge

        started = time.time_ns()
        self._bind()
        provider = _SpoolProvider(self.connection, self.manifest)
        operation = (
            _StateAwareConverge(self.operation, cast(Any, _SpoolState(self.connection)))
            if self.stateful
            else self.operation
        )
        with (self.root / "decisions.jsonl").open("wb") as stream:
            for record in operation.converge(provider):
                if not isinstance(record, DecisionRecord):
                    raise DataInvariantError("Worker emitted a noncanonical decision")
                stream.write(canonical_json_bytes(record.to_dict()) + b"\n")
        return {
            "pid": os.getpid(),
            "node_id": self.node_id(),
            "dataset_id": self.context.dataset.dataset_id,
            "started_ns": started,
            "finished_ns": time.time_ns(),
        }

    def next_decisions(self) -> list[dict[str, object]]:
        # CPU phase and staging Actor share only this transient, ordered stream.
        # Its contents have no authority once emitted to the Driver.
        spool = self.root / "decisions.jsonl"
        if self.output is None:
            if self.output_complete and not spool.exists():
                return []
            self.output = spool.open("rb")
            self.output_complete = False
        lines = self.output.readlines(_TRANSFER_BYTES)
        if not lines:
            self.output.close()
            self.output = None
            self.output_complete = True
            spool.unlink()
        return [json.loads(line) for line in lines]

    def append_file(self, name: str, chunk: bytes) -> None:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise DataInvariantError("invalid transferred artifact path")
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("ab") as stream:
            stream.write(chunk)

    def finish_file(self, name: str, expected: ArtifactRef | None, size: int, digest: str) -> None:
        path = self.root / name
        identity = compute_file_identity(path)
        if identity.size_bytes != size or identity.sha256 != digest:
            raise DataInvariantError("transferred artifact content identity differs")
        if expected is not None:
            store = PosixArtifactStore(self.root, scope=StorageScope.NODE_LOCAL)
            self.refs[expected.location.uri] = store.commit_file(
                path, store.resolve("artifacts/" + digest, role=StorageRole.ARTIFACT), identity
            )

    def publish(self, decisions: Any, governance: Any) -> dict[str, object]:
        source = self._bind()
        root = self.root / "committed-decisions"
        root.mkdir(exist_ok=True)
        committed = CommittedControlStore(root).load_decisions_manifest(validate_shards=True)
        if committed != decisions:
            raise DataInvariantError("transferred decisions differ from published facts")
        stores = StoreSet(
            {
                item.store_name: _TransferredStore(self.root, self.refs)
                for item in governance.datasets
            }
        )
        self.operation.publish_dataset(
            ConvergePublicationContext(
                execution=self.context,
                source=cast(Any, source),
                decisions_root=root,
                decisions=decisions,
                governance=governance,
                stores=stores,
            )
        )
        return {"pid": os.getpid(), "node_id": self.node_id()}

    def close(self, *, remove_scratch: bool = True) -> None:
        if self.output is not None:
            self.output.close()
        self.connection.close()
        if remove_scratch:
            shutil.rmtree(self.root)


def _run_phase(request: tuple[Any, ...], method: str, args: tuple[Any, ...]) -> Any:
    # Only staging uses the zero-CPU Actor. Business work runs directly in this
    # scheduled CPU Task; waiting for another Actor would yield its reservation.
    operation, context, manifest, stateful, guard, workspace, refs = request
    worker = _DatasetWorker(operation, context, manifest, stateful, guard, workspace, refs)
    try:
        from recipe.common.observability import (
            CorrelationContext,
            bind_log_context,
            bootstrap_operational_logging,
        )

        with (
            bootstrap_operational_logging(
                log_file=worker.root / "operational.jsonl", run_id=context.run_id
            ),
            bind_log_context(
                CorrelationContext(
                    run_id=context.run_id,
                    stage_name=context.segment,
                    worker_id=f"pid:{os.getpid()}",
                )
            ),
        ):
            return getattr(worker, method)(*args)
    finally:
        worker.close(remove_scratch=False)


class _ReadWorker:
    def __init__(self, factory: Any) -> None:
        self.worker = factory()

    def call(self, method: str, *args: Any) -> Any:
        return getattr(self.worker, method)(*args)


def _read_worker_capacity() -> int:
    """Use registered cluster CPU capacity, not transient free CPU snapshots.

    Read actors reserve zero CPUs to avoid deadlocking resident ordered pools
    behind their consuming phase. Service admission is owned by the transport.
    """
    import math

    import ray

    return max(1, math.floor(float(ray.cluster_resources().get("CPU", 0))))


def _ordered_read_workers(factory: Any, blocks: Any, width: int) -> Any:
    """Bound private work, replay memory-rejected blocks, and preserve input order."""
    from collections import deque
    from itertools import chain

    import ray

    actors: list[Any] = []
    pending: Any = deque()
    blocks = iter(blocks)
    actor_type = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(_ReadWorker)

    def clear_pool() -> None:
        for worker in actors:
            ray.kill(worker, no_restart=True)
        actors.clear()
        pending.clear()

    def fill_pool() -> None:
        for _ in range(width):
            block = next(blocks, None)
            if block is None:
                break
            worker = actor_type.remote(factory)
            actors.append(worker)
            pending.append((worker, block, worker.call.remote("prepare", block)))

    try:
        fill_pool()
        while pending:
            worker, current, result = pending.popleft()
            try:
                count = ray.get(result)
            except ReadWorkerBudgetExceeded:
                if not isinstance(factory, ReadWorkerFactory) or width == 1:
                    raise
                # Previously yielded blocks are committed in order and never replayed.
                # Only private read preparations may be discarded and retried.
                retry = [current, *(block for _, block, _ in pending)]
                clear_pool()
                width = max(1, width // 2)
                factory = factory.with_width(width)
                blocks = chain(retry, blocks)
                _LOGGER.warning("read_worker_pool_budget_retry workers=%s", width)
                fill_pool()
                continue

            def call(method: str, *args: Any, worker: Any = worker) -> Any:
                return ray.get(worker.call.remote(method, *args))

            yield count, call
            block = next(blocks, None)
            if block is not None:
                pending.append((worker, block, worker.call.remote("prepare", block)))
    finally:
        clear_pool()


class RayConvergeWorkerExecutor:
    """One Dataset session, shared write claim and node-local execution scratch."""

    def __init__(self, stores: StoreSet, *, coordination_store: str | None = None) -> None:
        self.stores = stores
        name = coordination_store or (
            stores.profile.manifests.store
            if stores.profile is not None and stores.profile.manifests is not None
            else "publication"
            if "publication" in stores
            else "workspace"
        )
        self.store_name = name
        self.store = stores.require(name)
        if self.store.scope is StorageScope.NODE_LOCAL:
            raise ValueError("Dataset Worker coordination requires a shared durable Store")
        self.sessions: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}
        self.lock = threading.RLock()
        self._cancelled = threading.Event()
        self._phases: dict[int, Any] = {}

    def cancel(self) -> None:
        """Release preparation waiters before the host joins its thread pool."""
        self._cancelled.set()

    def _check_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise CancelledError("Dataset Converge execution was cancelled")

    def _wait(self, reference: Any) -> Any:
        import ray

        while True:
            self._check_cancelled()
            try:
                value = ray.get(reference, timeout=_CANCEL_POLL_SECONDS)
            except ray.exceptions.GetTimeoutError:
                continue
            self._check_cancelled()
            return value

    @staticmethod
    def _cancel_phase(reference: Any) -> None:
        import ray

        ray.cancel(reference, force=True, recursive=True)
        try:
            ray.get(reference, timeout=_CLEANUP_TIMEOUT_SECONDS)
        except ray.exceptions.GetTimeoutError as error:
            raise RuntimeError("Dataset Converge cancellation was not acknowledged") from error
        except ray.exceptions.RayError:
            # A terminal Ray error acknowledges cancellation, not business success.
            pass

    @staticmethod
    def _no_shared_write_check() -> None:
        return None

    @staticmethod
    def _key(context: ConvergeExecutionContext) -> tuple[str, str, str]:
        return context.run_id, context.segment, context.dataset.dataset_id

    def _claim(self, context: ConvergeExecutionContext) -> tuple[Any, Any]:
        dataset = context.dataset.dataset_id
        # Dataset identity, not Run identity, serializes overlapping executions.
        deadline = time.monotonic() + 120
        while True:
            self._check_cancelled()
            claim = exclusive_claim(self.store, f"converge/claims/{dataset}.json", dataset)
            try:
                return claim, claim.__enter__()
            except (ValueError, ControlRecordConflictError) as error:
                if isinstance(error, ValueError) and "already active" not in str(error):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Dataset write claim busy dataset_id={dataset}") from error
                time.sleep(0.1)

    def _session(self, operation: Any, provider: Any, context: ConvergeExecutionContext) -> Any:
        import ray

        from recipe.govern.pipeline.multipass.dataset_runtime import _StateAwareConverge, _task_id

        key = self._key(context)
        self._check_cancelled()
        with self.lock:
            existing = self.sessions.get(key)
        if existing is not None:
            existing[2]()
            return existing[0]
        stateful = isinstance(operation, _StateAwareConverge)
        original = operation.operation if stateful else operation
        shared_writes = requires_shared_write_coordination(original)
        if shared_writes:
            claim, owned = self._claim(context)
        else:
            claim = nullcontext(self._no_shared_write_check)
            owned = claim.__enter__()
        actor = None
        try:
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            node = _compute_node(ray.nodes(), context.dataset.dataset_id)
            guard = None
            if shared_writes:
                claim_key = f"converge/claims/{context.dataset.dataset_id}.json"
                value = json.loads(
                    self.store.read_control_record(
                        self.store.resolve(claim_key, role=StorageRole.RUN_METADATA)
                    ).payload
                )
                guard = _WorkerClaimGuard(
                    self.stores.profile,
                    self.stores.registry,
                    self.store_name,
                    self.store.root_uri,
                    claim_key,
                    value["owner"],
                )
            actor = (
                ray.remote(num_cpus=0, max_restarts=0)(_DatasetWorker)
                .options(scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False))
                .remote(original, replace(context, source=None), provider.manifest, stateful, guard)
            )
            for shard in provider.manifest.shards:
                records = provider.iter_records(shard)
                task = _task_id(shard) if stateful else shard.logical_shard_id
                states = (
                    operation.state.iter_terminal_states(
                        task,
                        include_source_media=callable(
                            getattr(original, "bind_dataset_source_states", None)
                        ),
                    )
                    if stateful
                    else None
                )
                rows: list[tuple[dict[str, Any], int, dict[str, Any]]] = []
                size, offset = 0, 0
                for position, record in enumerate(records):
                    self._check_cancelled()
                    entry: tuple[int, dict[str, Any]] | None = (
                        next(states, None) if states is not None else (position, {})
                    )
                    if entry is None:
                        raise DataInvariantError("transferred state coverage differs")
                    state_position, state = entry
                    row = (dict(record), state_position, state)
                    row_size = len(canonical_json_bytes({"record": record, "state": state}))
                    if rows and size + row_size > _TRANSFER_BYTES:
                        owned()
                        self._wait(
                            actor.append_records.remote(shard.logical_shard_id, task, offset, rows)
                        )
                        offset += len(rows)
                        rows, size = [], 0
                    rows.append(row)
                    size += row_size
                if states is not None and next(states, None) is not None:
                    raise DataInvariantError("transferred state coverage differs")
                if rows:
                    self._wait(
                        actor.append_records.remote(shard.logical_shard_id, task, offset, rows)
                    )
            if context.source is not None:
                for offset, task in enumerate(context.source.iter_dataset_tasks(context.dataset)):
                    owned()
                    self._wait(
                        actor.append_tasks.remote(
                            offset, [task_to_dict(task, manifest=context.dataset)]
                        )
                    )
            with self.lock:
                self._check_cancelled()
                self.sessions[key] = actor, claim, owned
            _LOGGER.info(
                "Converge input ready run_id=%s dataset_id=%s stage_name=%s "
                "shared_write_coordination=%s",
                context.run_id,
                context.dataset.dataset_id,
                context.segment,
                shared_writes,
            )
            return actor
        except BaseException:
            try:
                if actor is not None:
                    self._stop_actor(actor)
            except Exception:
                _LOGGER.exception(
                    "Converge transfer cleanup failed run_id=%s dataset_id=%s stage_name=%s",
                    context.run_id,
                    context.dataset.dataset_id,
                    context.segment,
                )
            finally:
                try:
                    claim.__exit__(None, None, None)
                except Exception:
                    _LOGGER.exception(
                        "Converge claim cleanup failed run_id=%s dataset_id=%s stage_name=%s",
                        context.run_id,
                        context.dataset.dataset_id,
                        context.segment,
                    )
            raise

    def _phase(self, actor: Any, method: str, *args: Any) -> Any:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        node_id = self._wait(actor.node_id.remote())
        request = self._wait(actor.phase_input.remote())
        # Hold a CPU only during work, on the node actually hosting that Actor.
        with self.lock:
            self._check_cancelled()
            reference = (
                ray.remote(num_cpus=1, max_retries=0)(_run_phase)
                .options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False))
                .remote(request, method, args)
            )
            self._phases[id(actor)] = reference
        terminal = False
        try:
            try:
                result = self._wait(reference)
            except CancelledError:
                self._cancel_phase(reference)
                terminal = True
                raise
            except ray.exceptions.RayError:
                terminal = True
                raise
            terminal = True
            return result
        finally:
            if terminal:
                with self.lock:
                    self._phases.pop(id(actor), None)

    def execute(
        self, operation: Any, provider: Any, context: ConvergeExecutionContext
    ) -> Iterable[DecisionRecord]:

        actor = self._session(operation, provider, context)
        result = self._phase(actor, "run")
        context.scratch_root.mkdir(parents=True, exist_ok=True)
        (context.scratch_root / "worker.json").write_bytes(canonical_json_bytes(result))
        count = 0
        while rows := self._wait(actor.next_decisions.remote()):
            self.sessions[self._key(context)][2]()
            for row in rows:
                self._check_cancelled()
                count += 1
                yield DecisionRecord.from_dict(row)
        _LOGGER.info(
            "Converge decisions received run_id=%s dataset_id=%s stage_name=%s records=%d",
            context.run_id,
            context.dataset.dataset_id,
            context.segment,
            count,
        )

    def publish(self, operation: Any, context: ConvergePublicationContext) -> None:

        key = self._key(context.execution)
        with self.lock:
            session = self.sessions.get(key)
        if session is None:
            raise DataInvariantError("Dataset publication requires rebound Worker input")
        actor, _, owned = session
        owned()
        store = CommittedControlStore(context.decisions_root)
        store.load_decisions_manifest(validate_shards=True)
        for control_name in ("manifest.json", "completion.json"):
            path = context.decisions_root / control_name
            identity = compute_file_identity(path)
            name = "committed-decisions/" + control_name
            self._wait(actor.append_file.remote(name, path.read_bytes()))
            self._wait(actor.finish_file.remote(name, None, identity.size_bytes, identity.sha256))
        for shard in context.decisions.shards:
            path = context.decisions_root / shard.path
            with path.open("rb") as stream:
                while chunk := stream.read(_TRANSFER_BYTES):
                    self._wait(actor.append_file.remote("committed-decisions/" + shard.path, chunk))
            self._wait(
                actor.finish_file.remote(
                    "committed-decisions/" + shard.path, None, shard.byte_count, shard.sha256
                )
            )
        for dataset in context.governance.datasets:
            for ref in (dataset.artifact_ref, *dataset.part_artifact_refs):
                source_store = context.stores.require(dataset.store_name)
                verified = source_store.verify(ref, level=VerificationLevel.CONTENT)
                if not verified.valid:
                    raise DataInvariantError("formal Governance artifact is not valid")
                name = "transfer/" + hashlib.sha256(ref.location.uri.encode()).hexdigest()
                with source_store.open_reader(ref.location, expected_version=ref.version) as stream:
                    while chunk := stream.read(_TRANSFER_BYTES):
                        owned()
                        self._wait(actor.append_file.remote(name, chunk))
                self._wait(actor.finish_file.remote(name, ref, ref.size_bytes, ref.sha256))
        result = self._phase(actor, "publish", context.decisions, context.governance)
        context.execution.scratch_root.mkdir(parents=True, exist_ok=True)
        (context.execution.scratch_root / "publication-worker.json").write_bytes(
            canonical_json_bytes(result)
        )
        owned()

    def complete(self, context: ConvergeExecutionContext) -> None:
        """Release the write session only after Dataset completion is committed."""
        self.release(context)

    def rebind(self, operation: Any, provider: Any, context: ConvergeExecutionContext) -> None:
        self._session(operation, provider, context)

    def release(self, context: ConvergeExecutionContext) -> None:
        self._release_key(self._key(context))

    def _release_key(self, key: tuple[str, str, str]) -> None:
        with self.lock:
            session = self.sessions.pop(key, None)
        if session is not None:
            actor, claim, _ = session
            try:
                self._stop_actor(actor)
            finally:
                claim.__exit__(None, None, None)

    @staticmethod
    def _stop_actor(actor: Any) -> None:
        import ray

        try:
            ray.get(actor.close.remote(), timeout=_CLEANUP_TIMEOUT_SECONDS)
        finally:
            ray.kill(actor)

    def close(self) -> None:
        with self.lock:
            phases = tuple(self._phases.items())
        if phases:
            self.cancel()
            for actor, reference in phases:
                self._cancel_phase(reference)
                with self.lock:
                    self._phases.pop(actor, None)
        with self.lock:
            contexts = list(self.sessions)
        errors = []
        for key in contexts:
            try:
                self._release_key(key)
            except Exception as error:
                errors.append(error)
                _LOGGER.exception(
                    "Converge session cleanup failed run_id=%s dataset_id=%s stage_name=%s",
                    key[0],
                    key[2],
                    key[1],
                )
        if errors:
            raise RuntimeError(
                f"failed to clean {len(errors)} Dataset Worker sessions"
            ) from errors[0]
