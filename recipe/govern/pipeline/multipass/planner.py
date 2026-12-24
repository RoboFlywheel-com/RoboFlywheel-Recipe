"""Pass 2 planning from committed decisions and a frozen Episode index."""

from __future__ import annotations

import hashlib
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, TypeGuard, cast

from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.tasks import DatasetTaskPlan
from recipe.govern.pipeline.multipass.models import (
    ConvergeOutputs,
    DecisionOutcome,
    DecisionRecord,
    DecisionsManifest,
    Pass2PlanManifest,
    Pass2PlanningError,
    Pass2PlanRecord,
    canonical_json_bytes,
    digest_json,
)
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.task_plan_store import TaskPlanInput

FrozenDatasetPlans: TypeAlias = Iterable[DatasetTaskPlan] | TaskPlanInput


def _is_task_source(plans: FrozenDatasetPlans) -> TypeGuard[TaskPlanInput]:
    return callable(getattr(plans, "iter_dataset_tasks", None)) and hasattr(plans, "manifests")


def _ordered_manifests(plans: FrozenDatasetPlans) -> tuple[DatasetManifest, ...]:
    if _is_task_source(plans):
        return tuple(sorted(plans.manifests, key=lambda manifest: manifest.dataset_id))
    return tuple(
        plan.manifest
        for plan in sorted(
            cast(Iterable[DatasetTaskPlan], plans), key=lambda plan: plan.manifest.dataset_id
        )
    )


_HARD_ISSUES = frozenset(
    {
        "dataset_catalog_mismatch",
        "decision_order_mismatch",
        "episode_identity_mismatch",
        "episode_index_manifest_mismatch",
        "missing_frame_count",
        "unexpected_decision",
    }
)


@dataclass(frozen=True, slots=True)
class FrozenPlanIdentity:
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    total_count: int


@dataclass(frozen=True, slots=True)
class _DecisionGroup:
    position: tuple[str, int]
    first: DecisionRecord
    decision_ref: tuple[int, int] | None
    count: int
    episode_uid_samples: tuple[str, ...]


def compute_episode_index_row(
    dataset_id: str, source_task_id: str, ref: EpisodeRef
) -> dict[str, object]:
    """Use one canonical Episode index representation for both passes."""
    return {
        "dataset_id": dataset_id,
        "episode_uid": ref.episode_uid,
        "frame_count": ref.frame_count,
        "source_order": ref.source_ref.source_order,
        "source_task_id": source_task_id,
        "task_names": list(ref.task_names),
        **({"task_indices": list(ref.task_indices)} if ref.task_indices is not None else {}),
        **{
            key: value
            for key, value in (
                ("data_version", ref.source_ref.data_version),
                ("data_size_bytes", ref.source_ref.data_size_bytes),
                ("data_sha256", ref.source_ref.data_sha256),
            )
            if value is not None
        },
    }


def compute_frozen_plan_identity(plans: FrozenDatasetPlans) -> FrozenPlanIdentity:
    """Hash the dataset catalog and canonical Episode index without copying payload data."""

    prepared = plans if _is_task_source(plans) else tuple(cast(Iterable[DatasetTaskPlan], plans))
    catalog_rows = [manifest.to_dict() for manifest in _ordered_manifests(prepared)]
    catalog_digest = digest_json({"datasets": catalog_rows, "schema_version": "1"})
    hasher = hashlib.sha256()
    total = 0
    for dataset_id, task_id, ref in _iter_frozen_task_index(prepared):
        hasher.update(canonical_json_bytes(compute_episode_index_row(dataset_id, task_id, ref)))
        hasher.update(b"\n")
        total += 1
    return FrozenPlanIdentity(catalog_digest, hasher.hexdigest(), total)


def iter_frozen_episode_index(
    plans: FrozenDatasetPlans,
) -> Iterator[tuple[str, EpisodeRef]]:
    for dataset_id, _, ref in _iter_frozen_task_index(plans):
        yield dataset_id, ref


def _iter_frozen_task_index(
    plans: FrozenDatasetPlans,
) -> Iterator[tuple[str, str, EpisodeRef]]:
    if _is_task_source(plans):
        for manifest in _ordered_manifests(plans):
            for task in plans.iter_dataset_tasks(manifest):
                for ref in task.episode_refs:
                    yield manifest.dataset_id, task.task_id, ref
        return
    for plan in sorted(
        cast(Iterable[DatasetTaskPlan], plans), key=lambda item: item.manifest.dataset_id
    ):
        for task in plan.tasks:
            for ref in task.episode_refs:
                yield plan.manifest.dataset_id, task.task_id, ref


def build_pass2_plan(
    *,
    decisions_store: CommittedControlStore,
    decisions_manifest: DecisionsManifest,
    dataset_plans: FrozenDatasetPlans,
    output_store: CommittedControlStore,
    planning_scratch_root: str | Path | None = None,
    segment: str = "pass2",
    shard_size: int = 10_000,
    episode_index_partition_size: int = 100_000,
) -> Pass2PlanManifest:
    """Commit a full-coverage plan while quarantining attributable Episode failures.

    Dataset/index identity violations and orphan decisions remain hard failures. Missing,
    duplicate, and explicit failed decisions become one failed disposition for the frozen
    Episode. Execution exceptions remain governed by the Recipe FailurePolicy.
    """

    if episode_index_partition_size <= 0:
        raise ValueError("episode_index_partition_size must be positive")

    plans = (
        dataset_plans
        if _is_task_source(dataset_plans)
        else tuple(cast(Iterable[DatasetTaskPlan], dataset_plans))
    )
    identity = compute_frozen_plan_identity(plans)
    issues: Counter[str] = Counter()
    samples: dict[str, list[dict[str, object]]] = {}
    quarantined_count = 0

    def add_issue(name: str, **context: object) -> None:
        issues[name] += 1
        bucket = samples.setdefault(name, [])
        if len(bucket) < 20:
            bucket.append(context)

    if decisions_manifest.dataset_catalog_digest != identity.dataset_catalog_digest:
        add_issue("dataset_catalog_mismatch")
    if decisions_manifest.episode_index_manifest_digest != identity.episode_index_manifest_digest:
        add_issue("episode_index_manifest_mismatch")
    if decisions_manifest.total_count != identity.total_count:
        add_issue(
            "coverage_count_mismatch",
            decision_count=decisions_manifest.total_count,
            frozen_episode_count=identity.total_count,
        )

    def record_for(
        dataset_id: str,
        source_task_id: str,
        ref: EpisodeRef,
        *,
        decision: DecisionOutcome,
        reason_code: str,
        outputs: ConvergeOutputs | None = None,
        decision_ref: tuple[int, int] | None = None,
    ) -> Pass2PlanRecord:
        nonlocal quarantined_count
        if decision is DecisionOutcome.FAILED:
            quarantined_count += 1
        frame_count = ref.frame_count
        if frame_count is None:
            add_issue(
                "missing_frame_count",
                dataset_id=dataset_id,
                source_order=ref.source_ref.source_order,
                episode_uid=ref.episode_uid,
            )
            frame_count = 0
        index = ref.source_ref.source_episode_index
        return Pass2PlanRecord(
            source_episode_index=index if index != ref.source_ref.source_order else None,
            dataset_id=dataset_id,
            source_order=ref.source_ref.source_order,
            episode_uid=ref.episode_uid,
            frame_count=frame_count,
            task_names=ref.task_names,
            task_indices=ref.task_indices,
            data_version=ref.source_ref.data_version,
            data_size_bytes=ref.source_ref.data_size_bytes,
            data_sha256=ref.source_ref.data_sha256,
            source_task_id=source_task_id,
            decision=decision,
            reason_code=reason_code,
            episode_index_partition=ref.source_ref.source_order // episode_index_partition_size,
            outputs=outputs or ConvergeOutputs(),
            decision_ref=decision_ref,
        )

    def located_decisions() -> Iterator[tuple[DecisionRecord, tuple[int, int] | None]]:
        for shard_index, shard in enumerate(decisions_manifest.shards):
            columnar = shard.path.endswith(".parquet")
            rows = decisions_store.iter_decision_shard(shard, include_outputs=not columnar)
            for row_index, row in enumerate(rows):
                yield row, (shard_index, row_index) if columnar else None

    def records() -> Iterator[Pass2PlanRecord]:
        expected_iter = iter(_iter_frozen_task_index(plans))
        groups = iter(
            _iter_decision_groups(
                located_decisions(),
                add_issue=add_issue,
            )
        )
        expected = next(expected_iter, None)
        group = next(groups, None)

        while expected is not None or group is not None:
            if expected is None:
                assert group is not None
                add_issue(
                    "unexpected_decision",
                    dataset_id=group.position[0],
                    source_order=group.position[1],
                    episode_uid=group.first.episode_uid,
                    decision_count=group.count,
                )
                group = next(groups, None)
                continue

            dataset_id, source_task_id, ref = expected
            expected_position = (dataset_id, ref.source_ref.source_order)
            if group is None or expected_position < group.position:
                add_issue(
                    "missing_decision",
                    dataset_id=dataset_id,
                    source_order=ref.source_ref.source_order,
                    episode_uid=ref.episode_uid,
                )
                yield record_for(
                    dataset_id,
                    source_task_id,
                    ref,
                    decision=DecisionOutcome.FAILED,
                    reason_code="missing_decision",
                )
                expected = next(expected_iter, None)
                continue

            if group.position < expected_position:
                add_issue(
                    "unexpected_decision",
                    dataset_id=group.position[0],
                    source_order=group.position[1],
                    episode_uid=group.first.episode_uid,
                    decision_count=group.count,
                )
                group = next(groups, None)
                continue

            mismatched_uids = tuple(
                uid for uid in group.episode_uid_samples if uid != ref.episode_uid
            )
            if mismatched_uids:
                add_issue(
                    "episode_identity_mismatch",
                    dataset_id=dataset_id,
                    source_order=ref.source_ref.source_order,
                    expected_episode_uid=ref.episode_uid,
                    decision_episode_uids=list(mismatched_uids),
                )
                yield record_for(
                    dataset_id,
                    source_task_id,
                    ref,
                    decision=DecisionOutcome.FAILED,
                    reason_code="episode_identity_mismatch",
                )
            elif group.count > 1:
                add_issue(
                    "duplicate_decision",
                    dataset_id=dataset_id,
                    source_order=ref.source_ref.source_order,
                    episode_uid=ref.episode_uid,
                    decision_count=group.count,
                )
                yield record_for(
                    dataset_id,
                    source_task_id,
                    ref,
                    decision=DecisionOutcome.FAILED,
                    reason_code="duplicate_decision",
                )
            else:
                decision = group.first
                if decision.decision is DecisionOutcome.FAILED:
                    add_issue(
                        "failed_decision",
                        dataset_id=dataset_id,
                        source_order=ref.source_ref.source_order,
                        episode_uid=ref.episode_uid,
                        reason_code=decision.reason_code,
                    )
                yield record_for(
                    dataset_id,
                    source_task_id,
                    ref,
                    decision=decision.decision,
                    reason_code=decision.reason_code,
                    outputs=decision.outputs,
                    decision_ref=group.decision_ref,
                )
            expected = next(expected_iter, None)
            group = next(groups, None)

    staging_parent = (
        output_store.root.parent
        if planning_scratch_root is None
        else Path(planning_scratch_root).expanduser().resolve(strict=False)
    )
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging_prefix = f".{output_store.root.name}.planning-"
    with tempfile.TemporaryDirectory(
        prefix=staging_prefix,
        dir=staging_parent,
    ) as staging_directory:
        staged_store = CommittedControlStore(staging_directory)
        try:
            manifest = staged_store.commit_pass2_plan(
                run_id=decisions_manifest.run_id,
                segment=segment,
                decisions_manifest_digest=decisions_manifest.manifest_digest,
                dataset_catalog_digest=identity.dataset_catalog_digest,
                episode_index_manifest_digest=identity.episode_index_manifest_digest,
                total_count=identity.total_count,
                records=records(),
                shard_size=shard_size,
            )
        except Exception as error:
            if issues:
                _raise_planning_error(
                    output_store,
                    decisions_manifest,
                    identity,
                    issues,
                    samples,
                    quarantined_count=quarantined_count,
                    cause=error,
                )
            raise

        hard_issues = sorted(_HARD_ISSUES.intersection(issues))
        if hard_issues:
            _raise_planning_error(
                output_store,
                decisions_manifest,
                identity,
                issues,
                samples,
                quarantined_count=quarantined_count,
            )

        if issues:
            _write_planning_diagnostic(
                staged_store,
                decisions_manifest,
                identity,
                issues,
                samples,
                status="committed_with_quarantined_episodes",
                quarantined_count=quarantined_count,
                pass2_plan_manifest_digest=manifest.manifest_digest,
            )
        return output_store.publish_staged_pass2_plan(staged_store, manifest)


def _iter_decision_groups(
    records: Iterable[tuple[DecisionRecord, tuple[int, int] | None]],
    *,
    add_issue: Callable[..., None],
) -> Iterator[_DecisionGroup]:
    iterator = iter(records)
    pending = next(iterator, None)
    previous_key: tuple[str, int, str] | None = None
    while pending is not None:
        first, first_ref = pending
        position = (first.dataset_id, first.source_order)
        count = 0
        uid_samples: list[str] = []
        while pending is not None and pending[0].key[:2] == position:
            current, _ = pending
            if previous_key is not None and current.key < previous_key:
                add_issue(
                    "decision_order_mismatch",
                    previous_key=list(previous_key),
                    current_key=list(current.key),
                )
            previous_key = current.key
            count += 1
            if current.episode_uid not in uid_samples and len(uid_samples) < 20:
                uid_samples.append(current.episode_uid)
            pending = next(iterator, None)
        yield _DecisionGroup(position, first, first_ref, count, tuple(uid_samples))


def _write_planning_diagnostic(
    store: CommittedControlStore,
    manifest: DecisionsManifest,
    identity: FrozenPlanIdentity,
    issues: Counter[str],
    samples: dict[str, list[dict[str, object]]],
    *,
    status: str,
    quarantined_count: int,
    pass2_plan_manifest_digest: str | None = None,
) -> str:
    failed_ratio = quarantined_count / identity.total_count if identity.total_count else 0.0
    path = store.write_diagnostic(
        {
            "dataset_catalog_digest": identity.dataset_catalog_digest,
            "decisions_manifest_digest": manifest.manifest_digest,
            "episode_index_manifest_digest": identity.episode_index_manifest_digest,
            "failed_episode_count": quarantined_count,
            "failed_episode_ratio": failed_ratio,
            "issue_counts": dict(sorted(issues.items())),
            "pass2_plan_manifest_digest": pass2_plan_manifest_digest,
            "run_id": manifest.run_id,
            "samples": {name: values for name, values in sorted(samples.items())},
            "schema_version": "2",
            "status": status,
        }
    )
    return str(path)


def _raise_planning_error(
    store: CommittedControlStore,
    manifest: DecisionsManifest,
    identity: FrozenPlanIdentity,
    issues: Counter[str],
    samples: dict[str, list[dict[str, object]]],
    *,
    quarantined_count: int,
    cause: BaseException | None = None,
) -> None:
    path = _write_planning_diagnostic(
        store,
        manifest,
        identity,
        issues,
        samples,
        status="failed",
        quarantined_count=quarantined_count,
    )
    error = Pass2PlanningError("Pass 2 planning failed", diagnostic_path=path)
    if cause is None:
        raise error
    raise error from cause
