"""Driver-side dataset aggregation after every Writer task reaches a terminal result."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, cast

import ray

from recipe.common.checkpoint.limits import DEFAULT_LOOKUP_MAX_RECORDS
from recipe.common.core.aggregation import AggregateEpisodeRecord, DatasetAggregateTask
from recipe.common.core.errors import (
    ContractError,
    DataInvariantError,
    ExecutionContext,
    ExecutionError,
    FailurePolicy,
)
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.stage import Stage, StageRole, initialize_stage
from recipe.common.core.tasks import DatasetTaskPlan, FailedTask, SkippedTask
from recipe.common.media._artifacts import operator_file_ref
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.storage import StoreSet, VerificationLevel
from recipe.common.utils.filesystem import fsync_directory
from recipe.executor.ray_data.executor import RayDataExecutor
from recipe.govern.pipeline.task_plan_store import TaskPlanSource
from recipe.govern.stages.aggregates import DatasetAggregateStage
from recipe.govern.stages.writers import GovernanceTaskResult

_LOGGER = logging.getLogger(__name__)


def run_dataset_aggregates(
    *,
    stages: Sequence[DatasetAggregateStage],
    plans: Sequence[DatasetTaskPlan],
    results: Iterable[GovernanceTaskResult],
) -> dict[str, dict[str, Any]]:
    """Validate terminal coverage and run every aggregate once per dataset."""

    manifests_by_dataset: dict[str, DatasetManifest] = {}
    operator_results_by_dataset: dict[str, Mapping[str, Any]] = {}
    expected_by_episode_uid: dict[str, EpisodeRef] = {}
    for plan in plans:
        dataset_uri = plan.manifest.dataset_uri
        if dataset_uri in manifests_by_dataset:
            raise ContractError(f"duplicate dataset plan for aggregation: {dataset_uri!r}")
        manifests_by_dataset[dataset_uri] = plan.manifest
        operator_results_by_dataset[dataset_uri] = plan.dataset_operator_results
        for ref in plan.episode_refs:
            if ref.episode_uid in expected_by_episode_uid:
                raise ContractError(f"duplicate expected aggregate episode: {ref.episode_uid!r}")
            expected_by_episode_uid[ref.episode_uid] = ref
    return _run_aggregates(
        stages=stages,
        manifests_by_dataset=manifests_by_dataset,
        operator_results_by_dataset=operator_results_by_dataset,
        expected_by_episode_uid=expected_by_episode_uid,
        results=results,
    )


def run_task_source_aggregates(
    *,
    stages: Sequence[DatasetAggregateStage],
    source: TaskPlanSource,
    results: Iterable[GovernanceTaskResult],
) -> dict[str, dict[str, Any]]:
    manifests_by_dataset: dict[str, DatasetManifest] = {}
    operator_results_by_dataset: dict[str, Mapping[str, Any]] = {}
    expected_by_episode_uid: dict[str, EpisodeRef] = {}
    for manifest in source.manifests:
        dataset_uri = manifest.dataset_uri
        if dataset_uri in manifests_by_dataset:
            raise ContractError(f"duplicate dataset plan for aggregation: {dataset_uri!r}")
        manifests_by_dataset[dataset_uri] = manifest
        operator_results_by_dataset[dataset_uri] = source.dataset_operator_results(manifest)
        for task in source.iter_dataset_tasks(manifest):
            for ref in task.episode_refs:
                if ref.episode_uid in expected_by_episode_uid:
                    raise ContractError(
                        f"duplicate expected aggregate episode: {ref.episode_uid!r}"
                    )
                expected_by_episode_uid[ref.episode_uid] = ref
    return _run_aggregates(
        stages=stages,
        manifests_by_dataset=manifests_by_dataset,
        operator_results_by_dataset=operator_results_by_dataset,
        expected_by_episode_uid=expected_by_episode_uid,
        results=results,
    )


def _run_aggregates(
    *,
    stages: Sequence[DatasetAggregateStage],
    manifests_by_dataset: Mapping[str, DatasetManifest],
    operator_results_by_dataset: Mapping[str, Mapping[str, Any]],
    expected_by_episode_uid: Mapping[str, EpisodeRef],
    results: Iterable[GovernanceTaskResult],
) -> dict[str, dict[str, Any]]:

    records_by_dataset = _validate_results(manifests_by_dataset, expected_by_episode_uid, results)

    for stage in stages:
        initialize_stage(stage)

    aggregated = {}
    for dataset_uri, manifest in sorted(manifests_by_dataset.items()):
        task = DatasetAggregateTask(
            manifest=manifest,
            episodes=tuple(
                sorted(
                    records_by_dataset[dataset_uri],
                    key=lambda record: record.source_ref.source_order,
                )
            ),
            operator_results=operator_results_by_dataset[dataset_uri],
        )
        for stage in stages:
            task = stage.process(task)
            if not isinstance(task, DatasetAggregateTask):
                raise ContractError(
                    f"aggregate stage {stage.name!r} must return DatasetAggregateTask"
                )
        aggregated[dataset_uri] = _copy_operator_results(task.operator_results)
    return aggregated


def _validate_results(
    manifests: Mapping[str, DatasetManifest],
    expected_by_episode_uid: Mapping[str, EpisodeRef],
    results: Iterable[GovernanceTaskResult],
) -> dict[str, list[AggregateEpisodeRecord]]:
    records_by_dataset: dict[str, list[AggregateEpisodeRecord]] = {
        dataset_uri: [] for dataset_uri in manifests
    }
    seen_episode_uids: set[str] = set()
    for result in results:
        for record in result.aggregate_episodes:
            if not isinstance(record, AggregateEpisodeRecord):
                raise ContractError(
                    "Writer aggregate_episodes must contain AggregateEpisodeRecord values"
                )
            expected = expected_by_episode_uid.get(record.episode_uid)
            if expected is None:
                raise ContractError(f"unknown aggregate episode record: {record.episode_uid!r}")
            if record.episode_uid in seen_episode_uids:
                raise ContractError(f"duplicate aggregate episode record: {record.episode_uid!r}")
            if record.source_ref.dataset_uri != expected.source_ref.dataset_uri:
                raise ContractError(
                    f"aggregate episode record crosses dataset boundary: {record.episode_uid!r}"
                )
            if record.source_ref != expected.source_ref:
                raise ContractError(
                    f"aggregate episode record differs from frozen plan: {record.episode_uid!r}"
                )
            seen_episode_uids.add(record.episode_uid)
            records_by_dataset[record.source_ref.dataset_uri].append(record)

    missing = sorted(set(expected_by_episode_uid) - seen_episode_uids)
    if missing:
        raise ContractError(f"missing aggregate episode records: {missing[:5]}")

    return records_by_dataset


def _copy_operator_results(results: Mapping[str, Any]) -> dict[str, Any]:
    return {name: _mutable_json(value) for name, value in results.items()}


def _mutable_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {name: _mutable_json(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return [_mutable_json(item) for item in value]
    return deepcopy(value)


@dataclass(frozen=True, slots=True)
class AggregateInput:
    manifest: DatasetManifest
    operator_results: Mapping[str, Any]
    episode_refs: Callable[[], Iterable[EpisodeRef]]
    task_ids: Callable[[], Iterable[str]]
    results: Callable[[], Iterable[GovernanceTaskResult]]
    binding: str = ""

    def load(self) -> DatasetAggregateTask:
        expected: dict[str, EpisodeRef] = {}
        for ref in self.episode_refs():
            if ref.episode_uid in expected:
                raise ContractError(f"duplicate expected aggregate episode: {ref.episode_uid!r}")
            expected[ref.episode_uid] = ref
        uri = self.manifest.dataset_uri
        records = _validate_results({uri: self.manifest}, expected, self.results())
        return DatasetAggregateTask(
            manifest=self.manifest,
            episodes=tuple(records[uri]),
            operator_results=self.operator_results,
        )


def aggregate_inputs(
    source: TaskPlanSource,
    results: Callable[[str], Iterable[GovernanceTaskResult]],
) -> Iterator[AggregateInput]:
    def task_refs(item: DatasetManifest) -> Iterator[EpisodeRef]:
        for task in source.iter_dataset_tasks(item):
            yield from task.episode_refs

    def task_ids(item: DatasetManifest) -> Iterator[str]:
        for task in source.iter_dataset_tasks(item):
            yield task.task_id

    for manifest in source.manifests:
        yield AggregateInput(
            manifest,
            source.dataset_operator_results(manifest),
            partial(task_refs, manifest),
            partial(task_ids, manifest),
            partial(results, manifest.dataset_uri),
            source.collection.plan_fingerprint,
        )


def aggregate_plan_inputs(
    plans: Iterable[DatasetTaskPlan],
    results: Callable[[str], Iterable[GovernanceTaskResult]],
) -> Iterator[AggregateInput]:
    def refs(plan: DatasetTaskPlan) -> Iterable[EpisodeRef]:
        return plan.episode_refs

    def task_ids(plan: DatasetTaskPlan) -> Iterator[str]:
        return (task.task_id for task in plan.tasks)

    for plan in plans:
        yield AggregateInput(
            plan.manifest,
            plan.dataset_operator_results,
            partial(refs, plan),
            partial(task_ids, plan),
            partial(results, plan.manifest.dataset_uri),
        )


@dataclass(frozen=True, slots=True)
class _AggregateResult:
    dataset_id: str
    dataset_uri: str
    results: dict[str, Any]


class _AggregateSource(Stage[DatasetAggregateTask, DatasetAggregateTask]):
    def __init__(self) -> None:
        super().__init__(name="aggregate.input", role=StageRole.SOURCE)

    def process(self, task: DatasetAggregateTask) -> DatasetAggregateTask:
        return task


class _AggregateSink(Stage[DatasetAggregateTask, _AggregateResult]):
    def __init__(self) -> None:
        super().__init__(name="aggregate.result", role=StageRole.SINK)

    def process(self, task: DatasetAggregateTask) -> _AggregateResult:
        uids = {episode.episode_uid for episode in task.episodes}
        for value in task.operator_results.values():
            if isinstance(value, Mapping) and "episode_governance" in value:
                patches = value["episode_governance"]
                if not isinstance(patches, Mapping) or not uids.issuperset(patches):
                    raise ContractError("Aggregate emitted a patch outside its Dataset")
        return _AggregateResult(
            task.manifest.dataset_id,
            task.manifest.dataset_uri,
            _copy_operator_results(task.operator_results),
        )


def _aggregate_id(item: object) -> str:
    if isinstance(item, (FailedTask, SkippedTask)):
        return item.task_id
    if isinstance(item, _AggregateResult):
        return item.dataset_id
    if isinstance(item, DatasetAggregateTask):
        return item.manifest.dataset_id
    raise ContractError("invalid aggregate work item")


def _aggregate_coverage(item: object) -> tuple[int, str]:
    return 1, hashlib.sha256(_aggregate_id(item).encode()).hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class AggregateCheckpoint:
    def __init__(
        self, *, root: Path, actor: Any, fingerprint: str, stores: StoreSet | None
    ) -> None:
        self.root = root / "aggregate"
        self.actor = actor
        self.fingerprint = fingerprint
        self.stores = stores

    def binding(self, item: AggregateInput) -> str:
        digest = hashlib.sha256(
            _digest(
                {
                    "fingerprint": self.fingerprint,
                    "binding": item.binding,
                    "manifest": item.manifest.to_dict(),
                    "seed": _copy_operator_results(item.operator_results),
                }
            ).encode()
        )
        ids = iter(item.task_ids())
        while batch := list(islice(ids, DEFAULT_LOOKUP_MAX_RECORDS)):
            committed = ray.get(self.actor.aggregate_task_digests.remote(batch))
            for task_id, result in zip(batch, committed, strict=True):
                if result is None:
                    raise DataInvariantError(f"Aggregate input Task is uncommitted: {task_id}")
                digest.update(_digest((task_id, result)).encode())
        return digest.hexdigest()

    def restore(self, dataset_id: str, binding: str) -> dict[str, Any] | None:
        record = ray.get(self.actor.get_aggregate_completion.remote(dataset_id))
        if record is None:
            return None
        digest = record.get("digest")
        if (
            record.get("version") != 1
            or record.get("binding") != binding
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise DataInvariantError(f"Aggregate completion identity differs: {dataset_id}")
        size = record.get("size_bytes")
        if type(size) is not int or size <= 0:
            raise DataInvariantError(f"Aggregate completion result size is invalid: {dataset_id}")
        result = self._read(dataset_id, digest, size)
        _LOGGER.info("reused Aggregate checkpoint dataset_id=%s", dataset_id)
        return result

    def _read(self, dataset_id: str, digest: str, size: int) -> dict[str, Any]:
        path = self.root / f"{digest}.json"
        try:
            if path.stat().st_size != size:
                raise ValueError("result file size differs")
            result = json.loads(path.read_bytes())
            if not isinstance(result, dict) or _digest(result) != digest:
                raise ValueError("content digest differs")
        except (OSError, ValueError) as error:
            raise DataInvariantError(
                f"Aggregate completion has invalid result: dataset_id={dataset_id}, path={path}"
            ) from error
        self._verify_artifacts(result)
        return cast(dict[str, Any], result)

    def _verify_artifacts(self, result: Mapping[str, Any]) -> None:
        verified: set[str] = set()
        for stage_result in result.values():
            if not isinstance(stage_result, Mapping):
                continue
            artifacts = stage_result.get("artifacts")
            if not isinstance(artifacts, (tuple, list)):
                continue
            for raw in artifacts:
                if not isinstance(raw, Mapping) or "artifact_ref" not in raw:
                    continue
                ref = operator_file_ref(raw)
                key = _digest(ref.to_dict())
                if key in verified:
                    continue
                if self.stores is None:
                    raise DataInvariantError("Aggregate artifact verification requires a StoreSet")
                _, store = self.stores.select_for_uri(ref.location.uri)
                verdict = store.verify(ref, level=VerificationLevel.CONTENT)
                if not verdict.valid:
                    raise DataInvariantError(
                        f"Aggregate artifact cannot be verified: {ref.location.uri}: "
                        f"{verdict.message}"
                    )
                verified.add(key)

    def commit(self, dataset_id: str, binding: str, result: dict[str, Any]) -> None:
        digest = _digest(result)
        path = self.root / f"{digest}.json"
        if not path.exists():
            write_json_object_atomic(path, result)
            fsync_directory(self.root)
            fsync_directory(self.root.parent)
        size = path.stat().st_size
        self._read(dataset_id, digest, size)
        ray.get(
            self.actor.record_aggregate_completion.remote(
                dataset_id, {"version": 1, "binding": binding, "digest": digest, "size_bytes": size}
            )
        )
        _LOGGER.info("committed Aggregate checkpoint dataset_id=%s", dataset_id)


def execute_aggregates(
    inputs: Iterable[AggregateInput],
    *,
    stages: Sequence[DatasetAggregateStage],
    executor: RayDataExecutor,
    run_id: str,
    failure_policy: FailurePolicy,
    checkpoint: AggregateCheckpoint | Mapping[str, AggregateCheckpoint] | None = None,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    pending: dict[str, tuple[str, str, AggregateCheckpoint | None]] = {}

    outstanding: list[AggregateInput] = []
    for item in inputs:
        manifest = item.manifest
        dataset_id, uri = manifest.dataset_id, manifest.dataset_uri
        if dataset_id in pending or uri in results:
            raise ContractError(f"Duplicate Aggregate Dataset: {uri}")
        owner = checkpoint[dataset_id] if isinstance(checkpoint, Mapping) else checkpoint
        binding = "" if owner is None else owner.binding(item)
        restored = None if owner is None else owner.restore(dataset_id, binding)
        if restored is not None:
            results[uri] = restored
        else:
            pending[dataset_id] = (uri, binding, owner)
            outstanding.append(item)

    if not outstanding:
        return results

    def receive(item: object) -> None:
        if isinstance(item, FailedTask):
            raise ExecutionError(
                f"{item.error_type}: {item.message}",
                context=ExecutionContext(
                    stage_name=item.stage_name, task_id=item.task_id, run_id=run_id
                ),
                category=item.category,
            )
        if isinstance(item, SkippedTask):
            raise ContractError(
                f"Aggregate skipped: run_id={run_id} dataset_id={item.task_id} "
                f"stage={item.stage_name}: {item.reason}"
            )
        if not isinstance(item, _AggregateResult):
            raise ContractError("invalid Aggregate result")
        uri, binding, owner = pending.pop(item.dataset_id)
        if uri != item.dataset_uri or uri in results:
            raise ContractError(f"Aggregate result crosses Dataset boundary: {uri}")
        if owner is not None:
            owner.commit(item.dataset_id, binding, item.results)
        results[uri] = item.results

    executor.execute_task_stream(
        Pipeline.from_stages((_AggregateSource(), *stages, _AggregateSink()), name="aggregate"),
        tasks=(item.load() for item in outstanding),
        failure_policy=failure_policy,
        run_id=run_id,
        terminal_event_consumer=receive,
        task_identity=_aggregate_id,
        task_coverage=_aggregate_coverage,
    )
    if pending:
        raise ContractError(f"missing Aggregate results: {list(pending)[:5]}")
    return results
