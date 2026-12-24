"""Bounded Ray execution of reference-only checkpoint range preparation."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    OutputBinding,
    ResolvedOutputTarget,
    StorageProfile,
    StoreProfile,
    TransferStorageProfile,
)
from recipe.govern.checkpoint.result_shards import ResultShardFiles, TaskReplayError
from recipe.govern.governance.range_assembly import (
    AssembledReplayDataset,
    ReplayRangeSeal,
    assemble_replay_ranges,
)
from recipe.govern.governance.range_publication import (
    PreparedReplayCatalog,
    prepare_replay_catalog,
    publish_replay_dataset,
)
from recipe.govern.governance.range_replay import (
    ReplayRangeArtifacts,
    ReplayRangeCapacityError,
    ReplayRangeRequest,
    prepare_replay_range,
)
from recipe.govern.pipeline.replay_memory import ReplayByteOwner, ReplayMemory

if TYPE_CHECKING:
    from recipe.common.core import DatasetManifest
    from recipe.common.storage import CredentialResolver, StorageProviderRegistry, StoreSet
    from recipe.govern.governance.annotation.publication import AnnotationPublishResult
    from recipe.govern.governance.descriptor import CatalogQueryProfile
    from recipe.govern.stages.writers.governance import GovernanceDatasetWriteResult


@dataclass(frozen=True, slots=True)
class ReplayWorkerStorage:
    profile: StoreProfile
    credentials: CredentialResolver | None = None
    registry: StorageProviderRegistry | None = None
    transfer: TransferStorageProfile = field(default_factory=TransferStorageProfile)
    worker_scratch_root: Path | None = None

    def build(self, *, profiles: Mapping[str, StoreProfile] | None = None) -> StoreSet:
        from recipe.common.storage import (
            NodeCredentialResolver,
            StorageFactory,
            create_default_storage_registry,
        )
        from recipe.deployment.worker import worker_storage_profile

        profile = StorageProfile(
            stores={"replay": self.profile} if profiles is None else profiles,
            transfer=self.transfer,
            worker_scratch_root=self.worker_scratch_root,
        )
        if self.worker_scratch_root is not None:
            profile = worker_storage_profile(
                profile, multipart_root=self.worker_scratch_root / "oss-multipart"
            )

        return StorageFactory(
            self.registry or create_default_storage_registry(),
            credentials=self.credentials or NodeCredentialResolver(),
        ).build(profile)


@dataclass(frozen=True, slots=True)
class RangeWorkerReceipt:
    artifacts: ReplayRangeArtifacts
    node_id: str
    pid: int
    source_path: str
    source_sha256: str
    input_seconds: float = 0.0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class ReplayPublicationTarget:
    profile: StoreProfile
    binding: OutputBinding
    store_name: str
    root_uri: str
    source_uri: str | None

    @classmethod
    def freeze(cls, target: ResolvedOutputTarget, profile: StoreProfile) -> ReplayPublicationTarget:
        return cls(profile, target.binding, target.store_name, target.root_uri, target.source_uri)

    def resolve(self, stores: StoreSet) -> ResolvedOutputTarget:
        return ResolvedOutputTarget(
            self.binding, self.store_name, stores[self.store_name], self.root_uri, self.source_uri
        )


def _publish_dataset_on_worker(
    value: AssembledReplayDataset,
    storage: ReplayWorkerStorage,
    governance: ReplayPublicationTarget,
    annotations: ReplayPublicationTarget | None,
    annotation_formats: tuple[str, ...],
    governance_rows: int,
    governance_bytes: int,
    memory: ReplayMemory,
) -> tuple[GovernanceDatasetWriteResult, AnnotationPublishResult | None]:
    stores = storage.build(
        profiles={
            governance.store_name: governance.profile,
            **({} if annotations is None else {annotations.store_name: annotations.profile}),
        }
    )
    inputs = memory.build()
    try:
        with tempfile.TemporaryDirectory(prefix="rf-replay-publication-") as directory:
            return publish_replay_dataset(
                value,
                source_store=inputs,
                governance_target=governance.resolve(stores),
                annotation_target=None if annotations is None else annotations.resolve(stores),
                scratch_root=Path(directory),
                annotation_formats=annotation_formats,
                governance_rows=governance_rows,
                governance_bytes=governance_bytes,
            )
    finally:
        stores.close()
        inputs.close()


def _prepare_catalog_on_worker(
    datasets: tuple[AssembledReplayDataset, ...],
    profile: CatalogQueryProfile,
    memory: ReplayMemory,
    prefix: str,
    shard_row_limit: int,
    row_group_size: int,
    budget_bytes: int,
) -> PreparedReplayCatalog:
    import pyarrow

    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    store = memory.build()
    try:
        with tempfile.TemporaryDirectory(prefix="rf-replay-catalog-") as directory:
            return prepare_replay_catalog(
                datasets,
                profile=profile,
                store=store,
                scratch_root=Path(directory),
                output_prefix=prefix,
                shard_row_limit=shard_row_limit,
                row_group_size=row_group_size,
                budget_bytes=budget_bytes,
            )
    finally:
        store.close()


def _stage_checkpoint_range(
    checkpoint_path: str,
    request: ReplayRangeRequest,
    memory: ReplayMemory,
    prefix: str,
) -> dict[str, ArtifactRef]:
    """Read unchanged committed file bytes on the checkpoint-owning node."""
    from recipe.common.storage import StorageRole

    files = ResultShardFiles(checkpoint_path, run_id=request.identity.run_id)
    store = memory.build()
    try:
        result = {}
        for item in request.tasks:
            descriptor = item.descriptor
            if descriptor.shard_id in result:
                continue
            try:
                files.validate(descriptor)
                result[descriptor.shard_id] = store.commit_file(
                    files.root / descriptor.relative_path,
                    store.resolve(
                        f"{prefix}/{descriptor.shard_id}.parquet", role=StorageRole.GOVERNANCE
                    ),
                    ArtifactIdentity(descriptor.size_bytes, descriptor.shard_id),
                    kind="checkpoint_replay_input",
                )
            except ReplayRangeCapacityError:
                raise
            except DataInvariantError as error:
                raise TaskReplayError(item.task.task_id, str(error)) from error
        return result
    finally:
        store.close()


def _prepare_range_on_worker(
    request: ReplayRangeRequest,
    inputs: dict[str, ArtifactRef],
    memory: ReplayMemory,
    prefix: str,
) -> RangeWorkerReceipt:
    import pyarrow
    import ray

    started = time.monotonic()
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    store = memory.build()
    try:
        with tempfile.TemporaryDirectory(prefix="rf-replay-worker-") as directory:
            root = Path(directory)
            files = ResultShardFiles(root / "checkpoint", run_id=request.identity.run_id)
            copied: set[str] = set()
            for item in request.tasks:
                descriptor = item.descriptor
                ref = inputs[descriptor.shard_id]
                if ref.identity != ArtifactIdentity(descriptor.size_bytes, descriptor.shard_id):
                    raise DataInvariantError(
                        "staged checkpoint identity differs from committed shard"
                    )
                if descriptor.shard_id not in copied:
                    with store.open_reader(ref.location, expected_version=ref.version) as source:
                        files.import_blocks(descriptor, iter(lambda: source.read(1024**2), b""))
                    copied.add(descriptor.shard_id)
            input_seconds = time.monotonic() - started
            artifacts = prepare_replay_range(
                request,
                files=files,
                store=store,
                scratch_root=root / "scratch",
                output_prefix=prefix,
            )
        module_path = Path(__file__)
        return RangeWorkerReceipt(
            artifacts,
            str(ray.get_runtime_context().get_node_id()),
            os.getpid(),
            str(module_path.resolve()),
            hashlib.sha256(module_path.read_bytes()).hexdigest(),
            input_seconds,
            time.monotonic() - started,
        )
    finally:
        store.close()


def _assemble_on_worker(
    manifest: DatasetManifest,
    seals: tuple[ReplayRangeSeal, ...],
    ranges: tuple[ReplayRangeArtifacts, ...],
    memory: ReplayMemory,
    prefix: str,
    budget_bytes: int,
) -> AssembledReplayDataset:
    import pyarrow

    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    store = memory.build()
    try:
        with tempfile.TemporaryDirectory(prefix="rf-assembly-worker-") as directory:
            return assemble_replay_ranges(
                manifest,
                seals,
                ranges,
                store=store,
                scratch_root=Path(directory),
                output_prefix=prefix,
                budget_bytes=budget_bytes,
            )
    finally:
        store.close()


class RayReplayRangeExecutor:
    """Reserve aggregate memory and keep copy/render submissions bounded."""

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        storage: ReplayWorkerStorage,
        budget_bytes: int,
        memory_budget_bytes: int,
        max_workers: int = 8,
        output_prefix: str,
    ) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        if not ray.is_initialized():
            raise ConfigurationError("range replay requires an initialized Ray runtime")
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("range replay Worker count must be positive")
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("range replay byte budget must be positive")
        self.budget_bytes = budget_bytes
        self.worker_limit = max_workers
        self.reserved_bytes = self.peak_reserved_bytes = 0
        self.checkpoint_path = str(checkpoint_path.resolve())
        self.storage = storage
        owner = (
            ray.remote(num_cpus=0, max_restarts=0)(ReplayByteOwner)
            .options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    str(ray.get_runtime_context().get_node_id()), soft=False
                )
            )
            .remote(memory_budget_bytes)
        )
        self.memory = ReplayMemory(owner, f"memory://replay-{uuid4().hex}/")
        self.memory_summary: dict[str, int] = {}
        self._input_remaining: dict[str, int] = {}
        self._assembly_keys: dict[Any, tuple[str, ...]] = {}
        self.prefix = f"{output_prefix}/{uuid4().hex}"
        self._active: dict[Any, tuple[ReplayRangeRequest, Any]] = {}
        self._copying: dict[Any, ReplayRangeRequest] = {}
        self._pending: deque[ReplayRangeRequest] = deque()
        self._assemblies: dict[Any, tuple[DatasetManifest, int]] = {}
        self._operations: dict[Any, int] = {}
        self._submitted_at: dict[Any, float] = {}
        self.copy_rpc_seconds = self.prepare_rpc_seconds = 0.0
        self.preparation_trace: list[dict[str, object]] = []
        self.started = time.monotonic()
        self.receipts: list[RangeWorkerReceipt] = []
        self._closed = False
        # Keep checkpoint reads local; prefer local consumers without waiting
        # for this node's occupied CPU slots when another node can run them.
        node_id = str(ray.get_runtime_context().get_node_id())
        self._stage = ray.remote(num_cpus=0, max_retries=0)(_stage_checkpoint_range).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False)
        )
        preferred = NodeAffinitySchedulingStrategy(node_id, soft=True, _spill_on_unavailable=True)
        self._prepare = ray.remote(num_cpus=1, max_retries=0)(_prepare_range_on_worker).options(
            scheduling_strategy=preferred
        )
        self._assemble = ray.remote(num_cpus=1, max_retries=0)(_assemble_on_worker).options(
            scheduling_strategy=preferred
        )
        self._publish = ray.remote(num_cpus=1, max_retries=0)(_publish_dataset_on_worker).options(
            scheduling_strategy=preferred
        )
        self._catalog = ray.remote(num_cpus=1, max_retries=0)(_prepare_catalog_on_worker).options(
            scheduling_strategy=preferred
        )

    @property
    def pending_count(self) -> int:
        return (
            len(self._pending)
            + len(self._copying)
            + len(self._active)
            + len(self._assemblies)
            + len(self._operations)
        )

    @staticmethod
    def _memory_key(ref: ArtifactRef) -> str:
        from urllib.parse import unquote, urlsplit

        return unquote(urlsplit(ref.location.uri).path.lstrip("/"))

    def _run_operation(
        self,
        operation: Any,
        args: tuple[Any, ...],
        *,
        budget_bytes: int,
        allow_closed: bool = False,
    ) -> Any:
        import ray

        if not self.can_submit(budget_bytes) and not (
            allow_closed
            and self._closed
            and not self.pending_count
            and type(budget_bytes) is int
            and 0 < budget_bytes <= self.budget_bytes
        ):
            raise DataInvariantError("replay operation exceeds its processing reservation")
        ref = operation.remote(*args)
        self._operations[ref] = budget_bytes
        self.reserved_bytes += budget_bytes
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, self.reserved_bytes)
        try:
            return ray.get(ref)
        finally:
            ready, _ = ray.wait([ref], timeout=0)
            if ready:
                self.reserved_bytes -= self._operations.pop(ref)

    def publish_dataset(
        self,
        value: AssembledReplayDataset,
        *,
        governance: ReplayPublicationTarget,
        annotations: ReplayPublicationTarget | None,
        annotation_formats: tuple[str, ...],
        governance_rows: int,
        governance_bytes: int,
        budget_bytes: int,
    ) -> tuple[GovernanceDatasetWriteResult, AnnotationPublishResult | None]:
        result: tuple[GovernanceDatasetWriteResult, AnnotationPublishResult | None] = (
            self._run_operation(
                self._publish,
                (
                    value,
                    self.storage,
                    governance,
                    annotations,
                    annotation_formats,
                    governance_rows,
                    governance_bytes,
                    self.memory,
                ),
                budget_bytes=budget_bytes,
            )
        )
        import ray

        ray.get(
            self.memory.owner.remove.remote(
                tuple(
                    self._memory_key(ref)
                    for ref in (value.governance, value.annotations)
                    if ref is not None
                )
            )
        )
        return result

    def prepare_catalog(
        self,
        datasets: tuple[AssembledReplayDataset, ...],
        *,
        profile: CatalogQueryProfile,
        shard_row_limit: int,
        row_group_size: int,
    ) -> PreparedReplayCatalog:
        if not datasets or type(shard_row_limit) is not int or shard_row_limit <= 0:
            raise ValueError("replay Catalog requires Datasets and a positive shard row limit")
        result: PreparedReplayCatalog = self._run_operation(
            self._catalog,
            (
                datasets,
                profile,
                self.memory,
                f"{self.prefix}/catalog",
                shard_row_limit,
                row_group_size,
                self.budget_bytes,
            ),
            budget_bytes=self.budget_bytes,
        )
        return result

    def cleanup_artifacts(self) -> int:
        """Release this attempt's in-memory files after all readers have stopped."""
        import ray

        if not self._closed or self.pending_count:
            raise RuntimeError("replay memory cleanup requires stopped, drained operations")
        try:
            ray.get(self.memory.owner.clear.remote())
            self.memory_summary = ray.get(self.memory.owner.snapshot.remote())
            return self.memory_summary["released_objects"]
        finally:
            ray.kill(self.memory.owner, no_restart=True)

    def can_submit(self, amount: int) -> bool:
        return (
            type(amount) is int
            and amount > 0
            and not self._closed
            and self.pending_count < self.worker_limit
            and amount <= self.budget_bytes - self.reserved_bytes
        )

    def submit(self, request: ReplayRangeRequest) -> None:
        if not self.can_submit(request.budget_bytes):
            raise DataInvariantError("range submission exceeds its admitted capacity")
        for item in request.tasks:
            self._input_remaining.setdefault(item.descriptor.shard_id, len(item.descriptor.tasks))
        self._pending.append(request)
        self.reserved_bytes += request.budget_bytes
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, self.reserved_bytes)
        self._advance()

    def _advance(self) -> None:
        import ray

        for ref in tuple(self._copying):
            ready, _ = ray.wait([ref], timeout=0)
            if ready:
                request = self._copying.pop(ref)
                self.copy_rpc_seconds += time.monotonic() - self._submitted_at.pop(ref)
                inputs = ray.get(ref)
                job = self._prepare.remote(
                    request, inputs, self.memory, f"{self.prefix}/ranges/{request.digest}"
                )
                self._active[job] = request, inputs
                self._submitted_at[job] = time.monotonic()
        while self._pending and len(self._copying) < 2:
            request = self._pending.popleft()
            ref = self._stage.remote(
                self.checkpoint_path, request, self.memory, f"{self.prefix}/inputs"
            )
            self._copying[ref] = request
            self._submitted_at[ref] = time.monotonic()

    def poll(self, *, timeout: float = 0.0) -> list[RangeWorkerReceipt]:
        import ray

        self._advance()
        if not self._active:
            if self._copying and timeout > 0:
                ray.wait(list(self._copying), timeout=timeout)
                self._advance()
            return []
        ready, _ = ray.wait(list(self._active), num_returns=1, timeout=timeout)
        result = []
        for ref in ready:
            request, _ = self._active.pop(ref)
            elapsed = time.monotonic() - self._submitted_at.pop(ref)
            self.prepare_rpc_seconds += elapsed
            try:
                receipt = ray.get(ref)
                if (
                    not isinstance(receipt, RangeWorkerReceipt)
                    or receipt.artifacts.input_digest != request.digest
                    or receipt.artifacts.task_ids != tuple(t.task.task_id for t in request.tasks)
                ):
                    raise DataInvariantError("range Worker receipt differs from frozen request")
                result.append(receipt)
                self.receipts.append(receipt)
                self._release_inputs(request)
                self.preparation_trace.append(
                    {
                        "tasks": len(receipt.artifacts.task_ids),
                        "rpc_seconds": elapsed,
                        "input_seconds": receipt.input_seconds,
                        "worker_seconds": receipt.elapsed_seconds,
                        "codec_seconds": receipt.artifacts.preparation_seconds,
                        "worker_cpu_seconds": receipt.artifacts.cpu_seconds,
                        "received_seconds": time.monotonic() - self.started,
                        "pid": receipt.pid,
                        "node_id": receipt.node_id,
                    }
                )
            finally:
                self.reserved_bytes -= request.budget_bytes
        self._advance()
        return result

    def _release_inputs(self, request: ReplayRangeRequest) -> None:
        import ray

        keys = []
        for item in request.tasks:
            key = item.descriptor.shard_id
            self._input_remaining[key] -= 1
            if self._input_remaining[key] == 0:
                keys.append(f"{self.prefix}/inputs/{key}.parquet")
        if keys:
            ray.get(self.memory.owner.remove.remote(tuple(keys)))

    def prepare_all(self, requests: Iterable[ReplayRangeRequest]) -> Iterator[RangeWorkerReceipt]:
        pending = iter(requests)
        request = next(pending, None)
        while request is not None or self.pending_count:
            if request is not None and self.can_submit(request.budget_bytes):
                self.submit(request)
                request = next(pending, None)
            else:
                if request is not None and not self.pending_count:
                    raise DataInvariantError("one replay range exceeds the total processing budget")
                yield from self.poll(timeout=0.05)

    def assemble(
        self,
        manifest: DatasetManifest,
        seals: tuple[ReplayRangeSeal, ...],
        ranges: tuple[ReplayRangeArtifacts, ...],
    ) -> AssembledReplayDataset:
        self.submit_assembly(manifest, seals, ranges, budget_bytes=self.budget_bytes)
        return self.poll_assemblies(timeout=None)[0]

    def submit_assembly(
        self,
        manifest: DatasetManifest,
        seals: tuple[ReplayRangeSeal, ...],
        ranges: tuple[ReplayRangeArtifacts, ...],
        *,
        budget_bytes: int,
    ) -> None:
        if not self.can_submit(budget_bytes):
            raise DataInvariantError("assembly submission exceeds its admitted capacity")
        job = self._assemble.remote(
            manifest,
            seals,
            ranges,
            self.memory,
            f"{self.prefix}/datasets/{manifest.dataset_id}",
            budget_bytes,
        )
        self._assemblies[job] = manifest, budget_bytes
        self._assembly_keys[job] = tuple(
            self._memory_key(ref)
            for value in ranges
            for ref in (value.governance, value.annotations, value.catalog)
            if ref is not None
        )
        self.reserved_bytes += budget_bytes
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, self.reserved_bytes)

    def poll_assemblies(self, *, timeout: float | None = 0.0) -> list[AssembledReplayDataset]:
        import ray

        if not self._assemblies:
            return []
        ready, _ = ray.wait(list(self._assemblies), num_returns=1, timeout=timeout)
        result = []
        for job in ready:
            manifest, budget = self._assemblies.pop(job)
            try:
                value = ray.get(job)
                if (
                    not isinstance(value, AssembledReplayDataset)
                    or value.metadata.identity.dataset_id != manifest.dataset_id
                    or value.metadata.identity.dataset_uri != manifest.dataset_uri
                    or value.metadata.row_count != manifest.expected_episode_count
                ):
                    raise DataInvariantError("assembly Worker returned an invalid Dataset result")
                result.append(value)
                ray.get(self.memory.owner.remove.remote(self._assembly_keys.pop(job)))
            finally:
                self.reserved_bytes -= budget
        return result

    def prepare_datasets(
        self, requests: Iterable[ReplayRangeRequest], *, assembly_budget_bytes: int
    ) -> Iterator[AssembledReplayDataset]:
        """Finish each Dataset as soon as its own ranges and memory lease are ready."""
        if not 0 < assembly_budget_bytes <= self.budget_bytes:
            raise ValueError("assembly lease must fit the total processing budget")
        pending = iter(requests)
        request = next(pending, None)
        seals: dict[str, list[ReplayRangeSeal]] = {}
        ranges: dict[str, list[ReplayRangeArtifacts]] = {}
        manifests: dict[str, DatasetManifest] = {}
        rows: dict[str, int] = {}
        assembling: set[str] = set()
        while request is not None or self.pending_count:
            for receipt in self.poll():
                value = receipt.artifacts
                key = value.metadata.identity.dataset_id
                ranges.setdefault(key, []).append(value)
                rows[key] = rows.get(key, 0) + value.metadata.row_count
                expected = manifests[key].expected_episode_count
                if expected is None or rows[key] > expected:
                    raise DataInvariantError("replay ranges exceed frozen Dataset coverage")
            yield from self.poll_assemblies()
            # Prefer ready Dataset work over admitting more unrelated ranges.
            for key, manifest in manifests.items():
                if (
                    key not in assembling
                    and rows.get(key, 0) == manifest.expected_episode_count
                    and self.can_submit(assembly_budget_bytes)
                ):
                    self.submit_assembly(
                        manifest,
                        tuple(sorted(seals[key], key=lambda seal: seal.first_order)),
                        tuple(sorted(ranges[key], key=lambda part: part.first_order)),
                        budget_bytes=assembly_budget_bytes,
                    )
                    assembling.add(key)
                    del ranges[key]
            if request is not None and self.can_submit(request.budget_bytes):
                key = request.manifest.dataset_id
                if key in assembling:
                    raise DataInvariantError("replay range arrived after complete Dataset coverage")
                manifests[key] = request.manifest
                seals.setdefault(key, []).append(ReplayRangeSeal.from_request(request))
                self.submit(request)
                request = next(pending, None)
            elif request is not None and not self.pending_count:
                raise DataInvariantError("one replay range exceeds the total processing budget")
            else:
                # Wait on owned refs only. Completions are collected at loop entry.
                import ray

                refs = list(self._copying) + list(self._active) + list(self._assemblies)
                if refs:
                    ray.wait(refs, num_returns=1, timeout=0.05)
        if set(manifests) != assembling:
            raise DataInvariantError("replay input ended before complete Dataset coverage")

    def close(self) -> None:
        import ray

        self._closed = True
        refs = (
            list(self._active)
            + list(self._copying)
            + list(self._assemblies)
            + list(self._operations)
        )
        for ref in refs:
            ray.cancel(ref, force=False)
        if refs:
            # Leave no running attempt using a source or scratch reservation.
            remaining = refs
            deadline = time.monotonic() + 5
            while remaining:
                _, remaining = ray.wait(remaining, num_returns=1, timeout=1)
                if remaining and time.monotonic() >= deadline:
                    for ref in remaining:
                        ray.cancel(ref, force=True)
        self._active.clear()
        self._copying.clear()
        self._pending.clear()
        self._assemblies.clear()
        self._operations.clear()
        self._submitted_at.clear()
        self.reserved_bytes = 0
