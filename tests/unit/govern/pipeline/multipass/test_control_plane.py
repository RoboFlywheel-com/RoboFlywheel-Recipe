from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.core import DataInvariantError
from recipe.common.core.tasks import DatasetTaskPlan
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    DecisionOutcome,
    DecisionRecord,
    DecisionsManifest,
    Pass2PlanningError,
    build_pass2_plan,
    compute_frozen_plan_identity,
)
from recipe.govern.pipeline.multipass.models import Pass2PlanRecord
from recipe.govern.pipeline.multipass.pass1 import compute_frozen_source_identity
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.stages.readers import LeRobotReader


def _plans(tmp_path: Path) -> tuple[DatasetTaskPlan, ...]:
    source = tmp_path / "source"
    write_lerobot_dataset(source)
    return LeRobotReader(paths=[source]).build_task_plans()


@pytest.mark.parametrize(
    "field,value", [("data_version", "v2"), ("data_size_bytes", 1362), ("data_sha256", "a" * 64)]
)
def test_pass2_rejects_decisions_for_a_different_frozen_payload(
    tmp_path: Path, field: str, value: object
) -> None:
    plans = _plans(tmp_path)
    store, decisions = _commit_decisions(tmp_path / "decisions", plans, _decisions(plans))
    plan = plans[0]
    task = plan.tasks[0]
    ref = task.episode_refs[0]
    changed = replace(ref, source_ref=replace(ref.source_ref, **{field: value}))
    changed_plan = replace(
        plan, tasks=(replace(task, episode_refs=(changed, *task.episode_refs[1:])), *plan.tasks[1:])
    )
    assert compute_frozen_plan_identity((changed_plan,)) != compute_frozen_plan_identity(plans)
    with pytest.raises(Pass2PlanningError) as captured:
        build_pass2_plan(
            decisions_store=store,
            decisions_manifest=decisions,
            dataset_plans=(changed_plan,),
            output_store=CommittedControlStore(tmp_path / "pass2"),
        )
    diagnostic = json.loads(Path(captured.value.diagnostic_path).read_text())
    assert diagnostic["issue_counts"]["episode_index_manifest_mismatch"] == 1


def test_pass1_and_pass2_agree_on_fallback_source_identity(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=1)
    (source / "meta/episodes.jsonl").write_text(
        '{"episode_index":0,"tasks":["unknown"],"length":3}\n'
    )
    pq.write_table(
        pa.table({"task_index": [0] * 3}), source / "data/chunk-000/episode_000000.parquet"
    )
    reader = LeRobotReader([source])
    plans = reader.build_task_plans()
    assert plans[0].episode_refs[0].source_ref.data_version is not None
    _, pass1_identity = compute_frozen_source_identity(reader.freeze_task_plan())
    assert pass1_identity == compute_frozen_plan_identity(plans)


def test_pass2_planning_streams_a_sealed_source_without_materializing_plans(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    reader = LeRobotReader([tmp_path / "source"])
    source = (
        TaskPlanStore(tmp_path / "frozen")
        .prepare(reader.freeze_task_plan(), memory_budget_bytes=1024 * 1024)
        .source
    )
    store, decisions = _commit_decisions(tmp_path / "decisions", plans, _decisions(plans))
    assert compute_frozen_plan_identity(source) == compute_frozen_plan_identity(plans)
    output = CommittedControlStore(tmp_path / "pass2")
    manifest = build_pass2_plan(
        decisions_store=store,
        decisions_manifest=decisions,
        dataset_plans=source,
        output_store=output,
    )
    assert manifest.total_count == 2
    assert [record.decision for record in output.iter_pass2_plan(manifest)] == [
        DecisionOutcome.KEEP,
        DecisionOutcome.DROP,
    ]


def test_pass2_plan_payload_identity_round_trip_and_legacy_records() -> None:
    record = Pass2PlanRecord(
        dataset_id="dataset_test",
        source_order=0,
        episode_uid="ep_test",
        frame_count=1,
        task_names=("test",),
        task_indices=(0,),
        source_task_id="task_test",
        decision=DecisionOutcome.KEEP,
        reason_code="keep",
        episode_index_partition=0,
        data_version="v1",
        data_size_bytes=1362,
        data_sha256="a" * 64,
    )
    assert Pass2PlanRecord.from_dict(record.to_dict()) == record
    legacy = record.to_dict()
    for key in ("data_version", "data_size_bytes", "data_sha256"):
        del legacy[key]
    restored = Pass2PlanRecord.from_dict(legacy)
    assert (restored.data_version, restored.data_size_bytes, restored.data_sha256) == (
        None,
        None,
        None,
    )
    assert restored.to_dict() == legacy
    for key, value in (
        ("data_version", ""),
        ("data_size_bytes", True),
        ("data_size_bytes", -1),
        ("data_sha256", "invalid"),
    ):
        with pytest.raises(ValueError, match=key):
            Pass2PlanRecord.from_dict({**legacy, key: value})


def _decisions(
    plans: tuple[DatasetTaskPlan, ...],
    outcomes: Iterable[DecisionOutcome] = (DecisionOutcome.KEEP, DecisionOutcome.DROP),
) -> tuple[DecisionRecord, ...]:
    refs = plans[0].episode_refs
    return tuple(
        DecisionRecord(
            dataset_id=plans[0].manifest.dataset_id,
            source_order=ref.source_ref.source_order,
            episode_uid=ref.episode_uid,
            decision=outcome,
            reason_code=f"demo_{outcome.value}",
        )
        for ref, outcome in zip(refs, outcomes, strict=True)
    )


def _commit_decisions(
    root: Path,
    plans: tuple[DatasetTaskPlan, ...],
    records: Iterable[DecisionRecord],
) -> tuple[CommittedControlStore, DecisionsManifest]:
    identity = compute_frozen_plan_identity(plans)
    store = CommittedControlStore(root)
    manifest = store.commit_decisions(
        run_id="run-1",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=records,
        shard_size=1,
    )
    return store, manifest


def test_decisions_commit_is_deterministic_idempotent_and_manifest_last(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    records = _decisions(plans)
    store, manifest = _commit_decisions(tmp_path / "decisions", plans, records)

    assert manifest.total_count == 2
    assert manifest.keep_count == 1
    assert manifest.drop_count == 1
    assert manifest.failed_count == 0
    assert len(manifest.shards) == 2
    assert store.is_committed is True
    assert store.load_decisions_manifest() == manifest
    assert tuple(store.iter_decisions(manifest)) == records

    identity = compute_frozen_plan_identity(plans)
    repeated = store.commit_decisions(
        run_id="run-1",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=iter(records),
        shard_size=2,
    )
    assert repeated == manifest

    conflicting = list(records)
    conflicting[0] = DecisionRecord(
        dataset_id=conflicting[0].dataset_id,
        source_order=conflicting[0].source_order,
        episode_uid=conflicting[0].episode_uid,
        decision=DecisionOutcome.DROP,
        reason_code="changed",
    )
    with pytest.raises(DataInvariantError, match="already exists"):
        store.commit_decisions(
            run_id="run-1",
            segment="cv1",
            dataset_catalog_digest=identity.dataset_catalog_digest,
            episode_index_manifest_digest=identity.episode_index_manifest_digest,
            records=conflicting,
        )
    assert store.load_decisions_manifest() == manifest
    assert tuple(store.iter_decisions(manifest)) == records


def test_committed_store_resolves_symlink_root_before_validating_shard_paths(
    tmp_path: Path,
) -> None:
    plans = _plans(tmp_path)
    physical_root = tmp_path / "physical"
    physical_root.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(physical_root, target_is_directory=True)

    store, manifest = _commit_decisions(linked_root / "decisions", plans, _decisions(plans))

    assert store.root == (physical_root / "decisions").resolve()
    assert tuple(store.iter_decisions(manifest)) == _decisions(plans)


def test_committed_store_rejects_missing_completion_and_tampered_shard(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    records = _decisions(plans)

    missing_store, _ = _commit_decisions(tmp_path / "missing", plans, records)
    (missing_store.root / "completion.json").unlink()
    assert missing_store.is_committed is False
    with pytest.raises(DataInvariantError, match="not committed"):
        missing_store.load_decisions_manifest()

    tampered_store, manifest = _commit_decisions(tmp_path / "tampered", plans, records)
    shard_path = tampered_store.shard_path(manifest.shards[0])
    shard_path.write_bytes(shard_path.read_bytes().replace(b"demo_keep", b"demo_keez"))
    assert tampered_store.load_decisions_manifest() == manifest
    with pytest.raises(DataInvariantError, match="digest mismatch") as captured:
        tuple(tampered_store.iter_decisions(manifest))
    message = str(captured.value)
    assert f"path={shard_path}" in message
    assert f"expected_sha256={manifest.shards[0].sha256!r}" in message
    assert "actual_sha256=" in message
    with pytest.raises(DataInvariantError, match="digest mismatch"):
        tampered_store.load_decisions_manifest(validate_shards=True)


def test_manifest_digest_errors_report_stored_and_computed_values(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    _, decisions = _commit_decisions(tmp_path / "decisions", plans, _decisions(plans))
    raw = decisions.to_dict()
    raw["manifest_digest"] = "tampered-decisions-digest"

    with pytest.raises(ValueError, match="decisions manifest_digest") as captured:
        DecisionsManifest.from_dict(raw)

    message = str(captured.value)
    assert "stored_manifest_digest='tampered-decisions-digest'" in message
    assert f"computed_manifest_digest={decisions.manifest_digest!r}" in message


def test_build_pass2_plan_rejects_non_positive_index_partition_size(
    tmp_path: Path,
) -> None:
    plans = _plans(tmp_path)
    decisions_store, decisions = _commit_decisions(tmp_path / "decisions", plans, _decisions(plans))

    with pytest.raises(ValueError, match="episode_index_partition_size must be positive"):
        build_pass2_plan(
            decisions_store=decisions_store,
            decisions_manifest=decisions,
            dataset_plans=plans,
            output_store=CommittedControlStore(tmp_path / "pass2"),
            episode_index_partition_size=0,
        )


def test_build_pass2_plan_commits_full_coverage_dispositions(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    decisions_store, decisions = _commit_decisions(tmp_path / "decisions", plans, _decisions(plans))
    plan_store = CommittedControlStore(tmp_path / "pass2")
    staging = tmp_path / "external-staging"

    manifest = build_pass2_plan(
        decisions_store=decisions_store,
        decisions_manifest=decisions,
        dataset_plans=plans,
        output_store=plan_store,
        planning_scratch_root=staging,
        shard_size=1,
    )

    records = tuple(plan_store.iter_pass2_plan(manifest))
    assert manifest.total_count == 2
    assert manifest.keep_count == 1
    assert manifest.drop_count == 1
    assert manifest.failed_count == 0
    assert len(records) == 2
    assert records[0].episode_uid == plans[0].episode_refs[0].episode_uid
    assert [record.decision for record in records] == [
        DecisionOutcome.KEEP,
        DecisionOutcome.DROP,
    ]
    assert [record.reason_code for record in records] == ["demo_keep", "demo_drop"]
    assert manifest.partial_policy == "quarantine"
    assert plan_store.load_pass2_plan_manifest() == manifest
    assert list(staging.iterdir()) == []


@pytest.mark.parametrize("case", ["duplicate", "missing", "failed"])
def test_episode_attributable_planning_failures_commit_as_failed_dispositions(
    tmp_path: Path,
    case: str,
) -> None:
    plans = _plans(tmp_path)
    base = list(_decisions(plans))
    if case == "duplicate":
        source_records = [base[0], base[0], base[1]]
        expected_reasons = ["duplicate_decision", "demo_drop"]
    elif case == "missing":
        source_records = [base[0]]
        expected_reasons = ["demo_keep", "missing_decision"]
    else:
        source_records = [
            DecisionRecord(
                dataset_id=base[0].dataset_id,
                source_order=base[0].source_order,
                episode_uid=base[0].episode_uid,
                decision=DecisionOutcome.FAILED,
                reason_code="converge_failed",
            ),
            base[1],
        ]
        expected_reasons = ["converge_failed", "demo_drop"]

    decisions_store, decisions = _commit_decisions(tmp_path / "decisions", plans, source_records)
    plan_store = CommittedControlStore(tmp_path / "pass2")
    manifest = build_pass2_plan(
        decisions_store=decisions_store,
        decisions_manifest=decisions,
        dataset_plans=plans,
        output_store=plan_store,
    )

    records = tuple(plan_store.iter_pass2_plan(manifest))
    assert len(records) == len(plans[0].episode_refs)
    assert manifest.failed_count == 1
    assert [record.reason_code for record in records] == expected_reasons
    assert sum(record.decision is DecisionOutcome.FAILED for record in records) == 1
    diagnostic = json.loads(
        (plan_store.root / "diagnostics" / "pass2-planning.json").read_text(encoding="utf-8")
    )
    assert diagnostic["status"] == "committed_with_quarantined_episodes"
    assert diagnostic["failed_episode_count"] == 1


def test_failed_dispositions_have_no_percentage_gate(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    decisions_store, decisions = _commit_decisions(
        tmp_path / "decisions",
        plans,
        _decisions(plans, (DecisionOutcome.FAILED, DecisionOutcome.FAILED)),
    )
    plan_store = CommittedControlStore(tmp_path / "pass2")
    manifest = build_pass2_plan(
        decisions_store=decisions_store,
        decisions_manifest=decisions,
        dataset_plans=plans,
        output_store=plan_store,
    )
    assert manifest.failed_count == manifest.total_count == 2
    assert "max_failed_episode_ratio" not in manifest.to_dict()
    assert manifest.schema_version == "3"
    assert plan_store.is_committed


@pytest.mark.parametrize(
    "case",
    ["identity", "catalog_digest"],
)
def test_strict_pass2_planning_writes_diagnostics_and_does_not_commit(
    tmp_path: Path,
    case: str,
) -> None:
    plans = _plans(tmp_path)
    base = list(_decisions(plans))
    identity = compute_frozen_plan_identity(plans)
    catalog_digest = identity.dataset_catalog_digest
    if case == "identity":
        records = [
            DecisionRecord(
                dataset_id=base[0].dataset_id,
                source_order=base[0].source_order,
                episode_uid="ep_wrong_identity",
                decision=DecisionOutcome.KEEP,
                reason_code="wrong",
            ),
            base[1],
        ]
    else:
        records = base
        catalog_digest = "different-catalog-digest"

    decisions_store = CommittedControlStore(tmp_path / "decisions")
    decisions = decisions_store.commit_decisions(
        run_id="run-1",
        segment="cv1",
        dataset_catalog_digest=catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=records,
        shard_size=10,
    )
    plan_store = CommittedControlStore(tmp_path / "pass2")

    with pytest.raises(Pass2PlanningError) as captured:
        build_pass2_plan(
            decisions_store=decisions_store,
            decisions_manifest=decisions,
            dataset_plans=plans,
            output_store=plan_store,
        )

    diagnostic_path = Path(captured.value.diagnostic_path)
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    expected_issue = {
        "duplicate": "duplicate_decision",
        "missing": "missing_decision",
        "failed": "failed_decision",
        "identity": "episode_identity_mismatch",
        "catalog_digest": "dataset_catalog_mismatch",
    }[case]
    assert diagnostic["status"] == "failed"
    assert diagnostic["issue_counts"][expected_issue] >= 1
    assert not plan_store.is_committed
    assert not (plan_store.root / "manifest.json").exists()
    assert not (plan_store.root / "shards").exists()


def test_planning_preserves_corrupt_decision_error_as_failure_cause(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    base = list(_decisions(plans))
    decisions_store, decisions = _commit_decisions(
        tmp_path / "decisions",
        plans,
        [base[0], base[0], base[1]],
    )
    shard_path = decisions_store.shard_path(decisions.shards[-1])
    shard_path.write_bytes(shard_path.read_bytes().replace(b"demo_drop", b"demo_drip"))
    plan_store = CommittedControlStore(tmp_path / "pass2")

    with pytest.raises(Pass2PlanningError) as captured:
        build_pass2_plan(
            decisions_store=decisions_store,
            decisions_manifest=decisions,
            dataset_plans=plans,
            output_store=plan_store,
        )

    assert isinstance(captured.value.__cause__, DataInvariantError)
    assert "digest mismatch" in str(captured.value.__cause__)
    assert not plan_store.is_committed
    assert not (plan_store.root / "manifest.json").exists()
    assert not (plan_store.root / "shards").exists()
