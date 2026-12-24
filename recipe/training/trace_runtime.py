"""Episode scheduling, completion recovery, and independent trace libraries."""

from __future__ import annotations

import hashlib
import itertools
import tempfile
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionCommit, CompletionIdentity
from recipe.common.core.contracts import digest
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.stage import Stage, StageResources, StageRole
from recipe.common.storage import ArtifactRef, StorageRole, StoreCapability, store_capabilities
from recipe.common.storage.artifacts import TrainingArtifacts, exclusive_claim
from recipe.deployment.worker import WorkerOperatorResources
from recipe.mix.consume import source_file
from recipe.training.frame_alignment import select_frames
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_library import FrozenJobs, freeze_jobs, read_jobs
from recipe.training.sample_runtime import (
    SampleCompletion,
    SampleTask,
    SampleTerminalStage,
    execute_sample_pipeline,
    recovered_episodes,
    sample_execution_context,
)
from recipe.training.trace_storage import (
    TRACE_SCHEMA,
    trace_table,
    validate_trace_receipt,
    write_trace_shards,
)


def trace_implementation() -> dict[str, Any]:
    return {
        "schema": TRACE_SCHEMA,
        "precision": "fp16",
        "seed": 0,
        "chunk": 48,
        "overlap": 16,
        "grid": 16,
        "horizon": 50,
        "compensate": True,
        "depth_m": [0.1, 3.0],
        "visibility": 0.5,
        "implementation": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "trace_backend.py",
                "trace_geometry.py",
                "trace_storage.py",
                "trace_runtime.py",
                "frame_alignment.py",
            )
        },
    }


def encode_trace_episode(
    job: Mapping[str, Any],
    view: str,
    backend: Any,
    artifacts: TrainingArtifacts,
    *,
    prefix: str,
    shard_bytes: int,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq

    row, files = job["row"], job["files"]
    if view not in files["media"]:
        raise ValueError(f"trace view missing for episode {row['episode_uid']}: {view}")
    with source_file(files["data"], artifacts) as path:
        source_times = pq.read_table(path, columns=["timestamp"])["timestamp"].to_numpy()
        timestamp_dtype = "float32" if source_times.dtype == np.float32 else "float64"
        times = np.asarray(source_times, dtype=np.float64)
        # Aligned DROID stores original float32 timestamps in a float64 parquet column.
        if "rfw" in job and np.array_equal(times, times.astype(np.float32)):
            timestamp_dtype = "float32"
    if (
        times.shape != (row["frame_count"],)
        or not len(times)
        or not np.isfinite(times).all()
        or (np.diff(times) < 0).any()
    ):
        raise ValueError("trace data timestamps/frame count differ")
    with (
        source_file(files["media"][view], artifacts) as video,
        closing(backend.traces(video)) as traces,
    ):

        def tables() -> Iterator[Any]:
            for index, (video_index, timestamp, trace) in enumerate(
                select_frames(traces, times, timestamp_dtype=timestamp_dtype)
            ):
                if "rfw" in job and index != video_index:
                    raise ValueError("RFW native frame ordinal differs from trace anchor")
                yield trace_table(row["episode_uid"], index, video_index, timestamp, trace)
            # Full decoding/inference must succeed even if the data rows end before the video.
            for _ in traces:
                continue

        shards = write_trace_shards(tables(), artifacts, prefix, shard_bytes)
    return {
        "episode_uid": row["episode_uid"],
        "dataset_id": row["dataset_id"],
        "frame_count": len(times),
        "shards": shards,
        "files": [s["artifact"] for s in shards],
        "implementation_digest": digest(trace_implementation()),
    }


class TraceStage(Stage[SampleTask, SampleCompletion]):
    def __init__(
        self,
        resources: WorkerOperatorResources,
        view: str,
        prefix: str,
        store_name: str,
        shard_bytes: int,
        nonce: str,
    ) -> None:
        super().__init__(
            name="training_samples.track4world_trace",
            role=StageRole.SOURCE,
            resources=StageResources(cpus=1, gpus=1),
            fusion_barrier=True,
        )
        self.worker_resources, self.view, self.prefix = resources, view, prefix
        self.store_name, self.shard_bytes, self.nonce = store_name, shard_bytes, nonce
        self.backend: Any = None

    def setup(self) -> None:
        from recipe.training.trace_backend import Track4WorldBackend

        self.worker_resources.source_stores()
        runtime = self.worker_resources.deployment.thaw().track4world
        if runtime is None:
            raise ValueError("training.trace requires deployment.track4world")
        self.backend = Track4WorldBackend(runtime)

    def process(self, task: SampleTask) -> SampleCompletion:
        with tempfile.TemporaryDirectory(prefix="trace-episode-") as temporary:
            artifacts = TrainingArtifacts(
                self.worker_resources.source_stores(), self.store_name, Path(temporary)
            )
            result = encode_trace_episode(
                task.job,
                self.view,
                self.backend,
                artifacts,
                prefix=f"{self.prefix}/staging/{task.job['ordinal']:08d}/{uuid.uuid4().hex}",
                shard_bytes=self.shard_bytes,
            )
            for ref in result["files"]:
                artifacts.verify(ref)
            result["verified_files_digest"] = digest(result["files"])
            return SampleCompletion(
                task.episode_uids, result, digest({"nonce": self.nonce, "result": result})
            )


def _cleanup_trace_staging(
    jobs: Path,
    checkpoint: LmdbCompletionStore,
    identity: CompletionIdentity,
    artifacts: TrainingArtifacts,
    prefix: str,
    owned: Callable[[], None],
) -> None:
    if StoreCapability.EXACT_KEY_DELETE not in store_capabilities(artifacts.store):
        return
    for job in read_jobs(jobs):
        found = checkpoint.lookup_many((job["row"]["episode_uid"],), expected_identity=identity)[0]
        # Final receipts remain reusable if local completion metadata has been retired.
        if found is None:
            continue
        result = found.restore_payload
        if result is None or bytes.fromhex(digest(result)) != found.record.governance_row_digest:
            raise ValueError("trace cleanup completion payload is missing or damaged")
        expected = artifacts.store.resolve(
            f"{prefix}/staging/{job['ordinal']:08d}", role=StorageRole.ARTIFACT
        )
        refs = [ArtifactRef.from_dict(raw) for raw in result["files"]]
        for ref in refs:
            if (
                ref.location.role != expected.role
                or ref.location.scope != expected.scope
                or ref.location.backend != expected.backend
                or not ref.location.uri.startswith(expected.uri + "/")
            ):
                raise ValueError("trace cleanup file outside its Episode staging namespace")
        for ref in refs:
            owned()
            # Exact-key remove is idempotent; do not verify already deleted staging files.
            artifacts.store.remove(ref, reason="trace library finalized and verified")


def build_trace_library(
    driver: Any,
    source: Mapping[str, Any],
    spec: TrainingSampleSpec,
    mix: Mapping[str, Any],
    artifacts: TrainingArtifacts,
    *,
    nas_probe: Any = None,
    frozen_jobs: FrozenJobs | None = None,
) -> tuple[dict[str, Any], bool]:
    source_id = source["source_id"]
    resources = replace(
        driver.source_resources[source_id],
        _stores=None,
        training_target=driver.target_identity(),
        training_probe=nas_probe,
    )
    runtime = resources.deployment.thaw().track4world
    if runtime is None:
        raise ValueError("training.trace requires deployment.track4world")
    view = spec.bindings[source_id]["trace_view"]
    work = artifacts.scratch / "trace" / source_id
    work.mkdir(parents=True, exist_ok=True)
    local = TrainingArtifacts(
        driver.stores,
        driver.route.store,
        work,
        artifacts.resources,
        verification=artifacts.verification,
    )
    if frozen_jobs is None:
        jobs = work / "jobs.jsonl"
        frozen_jobs = FrozenJobs(jobs, *freeze_jobs(jobs, mix, source, spec, local))
    jobs, frozen, count, frames = (
        frozen_jobs.path,
        frozen_jobs.fingerprint,
        frozen_jobs.episodes,
        frozen_jobs.frames,
    )
    implementation = trace_implementation()
    inputs = {
        "input": frozen,
        "source_id": source_id,
        "view": view,
        "model": dict(runtime.identity),
        "implementation": implementation,
        "shard_bytes": driver.route.shard_size_mib * 1024**2,
    }
    identity = digest(inputs)
    prefix = f"roboflywheel/training_samples/trace_libraries/{identity}"
    completion_identity = CompletionIdentity.from_hex(
        plan_fingerprint=identity, source_fingerprint=frozen
    )
    with exclusive_claim(
        local.store, prefix + "/claim.json", identity, append_journal=True
    ) as owned:
        existing = local.load_key(prefix + "/receipt.json")
        if existing is not None:
            validate_trace_receipt(existing, local)
            if existing["identity"] != identity or existing["inputs"] != inputs:
                raise ValueError("trace library differs from frozen identity")
            if StoreCapability.EXACT_KEY_DELETE not in store_capabilities(local.store):
                return local.commit_json(prefix + "/receipt.json", existing), True
        with LmdbCompletionStore(
            driver.checkpoint_root,
            run_id="trace-" + digest({"library": identity, "target": driver.target_identity()}),
            map_size=driver.checkpoint_map_size,
        ) as checkpoint:
            if existing is not None:
                _cleanup_trace_staging(jobs, checkpoint, completion_identity, local, prefix, owned)
                return local.commit_json(prefix + "/receipt.json", existing), True
            nonce = uuid.uuid4().hex

            def commit(item: object) -> None:
                if not isinstance(item, SampleCompletion) or len(item.episode_uids) != 1:
                    raise ValueError("trace Episode failed")
                result = item.result
                if (
                    result["episode_uid"] != item.episode_uids[0]
                    or result["implementation_digest"] != digest(implementation)
                    or item.verification_digest != digest({"nonce": nonce, "result": result})
                    or result["verified_files_digest"] != digest(result["files"])
                ):
                    raise ValueError("trace worker verification/provenance differs")
                for raw in result["files"]:
                    ref = ArtifactRef.from_dict(raw)
                    expected = (
                        local.store.resolve(prefix + "/staging", role=StorageRole.ARTIFACT).uri
                        + "/"
                    )
                    if not ref.location.uri.startswith(expected):
                        raise ValueError("trace worker file outside its staging namespace")
                checkpoint.put_commits(
                    [
                        CompletionCommit(
                            episode_uid=result["episode_uid"],
                            dataset_id=result["dataset_id"],
                            artifacts=(),
                            governance_row_digest=bytes.fromhex(digest(result)),
                            restore_payload=result,
                        )
                    ],
                    identity=completion_identity,
                    before_commit=owned,
                )

            with closing(
                recovered_episodes(read_jobs(jobs), checkpoint, completion_identity, local)
            ) as recovered:
                pending = (SampleTask(job) for job, result in recovered if result is None)
                first = next(pending, None)
                if first is not None:
                    pipeline = Pipeline.from_stages(
                        (
                            TraceStage(
                                resources,
                                view,
                                prefix,
                                driver.route.store,
                                inputs["shard_bytes"],
                                nonce,
                            ),
                            SampleTerminalStage(),
                        ),
                        name="trace-library",
                    )
                    with sample_execution_context(resources, driver.environment) as context:
                        execute_sample_pipeline(
                            pipeline,
                            itertools.chain((first,), pending),
                            resources=resources,
                            environment=driver.environment,
                            commit=commit,
                            run_id=checkpoint.run_id,
                            execution_context=context,
                        )

            def tables() -> Iterator[Any]:
                import pyarrow.parquet as pq

                with closing(
                    recovered_episodes(read_jobs(jobs), checkpoint, completion_identity, local)
                ) as recovered:
                    for job, result in recovered:
                        if result is None or result["frame_count"] != job["row"]["frame_count"]:
                            raise ValueError("trace Episode completion/coverage missing")
                        cursor = 0
                        for ref in result["files"]:
                            with local.local_file(ref) as path, pq.ParquetFile(path) as parquet:
                                for group in range(parquet.num_row_groups):
                                    table = parquet.read_row_group(group, use_threads=False)
                                    if (
                                        table["episode_uid"][0].as_py() != job["row"]["episode_uid"]
                                        or table["data_frame_index"][0].as_py() != cursor
                                    ):
                                        raise ValueError("trace Episode rows are misaligned")
                                    yield table
                                    cursor += 1
                        if cursor != job["row"]["frame_count"]:
                            raise ValueError("trace Episode row coverage differs")

            shards = write_trace_shards(tables(), local, prefix + "/data", inputs["shard_bytes"])
            payload = {
                "kind": "training_trace",
                "trace_schema": TRACE_SCHEMA,
                "identity": identity,
                "inputs": inputs,
                "source_id": source_id,
                "view": view,
                "selection_digest": source["selection_digest"],
                "episode_count": count,
                "frame_count": frames,
                "shards": shards,
            }
            candidate = {"schema_version": "1", **payload}
            candidate["receipt_digest"] = digest(candidate)
            validate_trace_receipt(candidate, local)
            owned()
            receipt = local.commit_receipt(prefix + "/receipt.json", payload)
            _cleanup_trace_staging(jobs, checkpoint, completion_identity, local, prefix, owned)
            return local.commit_json(prefix + "/receipt.json", receipt), False
