from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.core import DataInvariantError, Episode, GovernanceOutcome
from recipe.common.core.tasks import DatasetTaskPlan
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    DecisionOutcome,
    DecisionRecord,
    Pass2PlanManifest,
    build_pass2_plan,
    compute_frozen_plan_identity,
)
from recipe.govern.stages.operators import Operator, OperatorProperties
from recipe.govern.stages.readers import (
    LeRobotReader,
    Pass2PlanShardTask,
    Pass2ReadAndSeedStage,
    Pass2RefSource,
)


def _pass2_store(
    tmp_path: Path,
    *,
    freeze_source: bool = False,
    sparse: bool = False,
    max_episodes_per_task: int = 1,
) -> tuple[CommittedControlStore, Pass2PlanManifest, DatasetTaskPlan]:
    source = tmp_path / "source"
    write_lerobot_dataset(source)
    if freeze_source:
        import pyarrow as pa
        import pyarrow.parquet as pq

        (source / "meta/episodes.jsonl").write_text(
            '{"episode_index":0,"length":3,"tasks":["unknown"]}\n'
            '{"episode_index":1,"length":3,"tasks":["test"]}\n'
        )
        pq.write_table(
            pa.table(
                {"task_index": [0] * 3, "action": [[1.0]] * 3, "observation.state": [[1.0]] * 3}
            ),
            source / "data/chunk-000/episode_000000.parquet",
        )
    if sparse:
        meta = source / "meta/episodes.jsonl"
        rows = [json.loads(line) for line in meta.read_text().splitlines()]
        rows[1]["episode_index"] = 73
        meta.write_text("".join(json.dumps(row) + "\n" for row in rows))
        for file in source.rglob("episode_000001.*"):
            file.rename(file.with_name("episode_000073" + file.suffix))
    reader = LeRobotReader(
        paths=[source],
        max_episodes_per_task=max_episodes_per_task,
        allow_sparse_episode_indices=sparse,
    )
    plans = reader.build_task_plans()
    if freeze_source:
        task = plans[0].tasks[0]
        ref = task.episode_refs[0]
        assert ref.source_ref.data_version is not None
        ref = replace(
            ref,
            source_ref=replace(
                ref.source_ref,
                data_sha256=hashlib.sha256(
                    (source / "data/chunk-000/episode_000000.parquet").read_bytes()
                ).hexdigest(),
            ),
        )
        plans = (
            replace(plans[0], tasks=(replace(task, episode_refs=(ref,)), *plans[0].tasks[1:])),
        )
    identity = compute_frozen_plan_identity(plans)
    records = tuple(
        DecisionRecord(
            dataset_id=plans[0].manifest.dataset_id,
            source_order=ref.source_ref.source_order,
            episode_uid=ref.episode_uid,
            decision=DecisionOutcome.KEEP,
            reason_code="keep_all",
        )
        for ref in plans[0].episode_refs
    )
    decisions_store = CommittedControlStore(tmp_path / "decisions")
    decisions = decisions_store.commit_decisions(
        run_id="run-1",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=records,
        shard_size=1,
    )
    plan_store = CommittedControlStore(tmp_path / "pass2")
    manifest = build_pass2_plan(
        decisions_store=decisions_store,
        decisions_manifest=decisions,
        dataset_plans=plans,
        output_store=plan_store,
        shard_size=1,
    )
    return plan_store, manifest, plans[0]


def test_driver_state_restore_keeps_original_positions_after_partial_resume(tmp_path: Path) -> None:
    from recipe.govern.pipeline.multipass.episode_state import (
        capture_episode_baseline,
        capture_episode_state,
    )
    from recipe.govern.pipeline.multipass.pass2 import _iter_state_tasks
    from recipe.govern.pipeline.multipass.task_state import TaskStateStore, task_state_identity

    plan_store, manifest, plan = _pass2_store(tmp_path, max_episodes_per_task=2)
    original = plan.tasks[0]
    reader = LeRobotReader([tmp_path / "source"])
    episodes = reader.read_episode_task(original).episodes
    states = []
    for position, episode in enumerate(episodes):
        baseline = capture_episode_baseline(episode)
        episode.record_score("quality", 0.1 + position, stage_name="stage1")
        episode.record_passed("stage1")
        if position == 1:
            episode.mark_filtered("stage1.filter", "preserve me")
        states.append(capture_episode_state(episode, baseline))
    state_store = TaskStateStore(
        tmp_path / "state", run_id="run-1", segment="pass1", plan_digest="p"
    )
    state_store.write(
        original.task_id, task_digest=task_state_identity(original.episode_refs), states=states
    )
    source = Pass2RefSource({plan.manifest.dataset_id: plan.manifest})
    descriptor = replace(
        Pass2PlanShardTask.from_shard(root=plan_store.root, shard=manifest.shards[0]),
        excluded_episode_uids=(original.episode_refs[0].episode_uid,),
    )
    (task,) = tuple(_iter_state_tasks(iter((descriptor,)), source, state_store))
    assert task.source_task_id == original.task_id
    assert task.episode_positions == (1,)
    (episode,) = Pass2ReadAndSeedStage(reader, decision_stage_name="cv1").process(task).episodes
    assert episode.scores[0].value == 1.1
    assert episode.terminal_outcome is GovernanceOutcome.FILTERED
    assert episode.governance[-1].stage_name == "cv1"
    assert episode.governance[-1].outcome is GovernanceOutcome.SKIPPED


@pytest.mark.parametrize("sparse", [False, True])
def test_ref_source_reconstructs_shards_in_any_descriptor_order(
    tmp_path: Path, sparse: bool
) -> None:
    store, manifest, plan = _pass2_store(tmp_path, sparse=sparse)
    source = Pass2RefSource({plan.manifest.dataset_id: plan.manifest})
    descriptors = [
        Pass2PlanShardTask.from_shard(root=store.root, shard=shard)
        for shard in reversed(manifest.shards)
    ]

    reconstructed = {
        ref.episode_uid: ref.task_indices
        for descriptor in descriptors
        for task in source.process(descriptor)
        for ref in task.episode_refs
    }

    assert reconstructed == {ref.episode_uid: ref.task_indices for ref in plan.episode_refs}


@pytest.mark.parametrize("replace_payload", [False, True])
def test_pass2_preserves_frozen_payload_identity_and_validates_fields(
    tmp_path: Path, replace_payload: bool
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.storage import StoragePreconditionFailedError

    store, manifest, plan = _pass2_store(tmp_path, freeze_source=True)
    frozen = plan.episode_refs[0]
    record = next(store.iter_pass2_plan(manifest))
    assert (record.data_version, record.data_size_bytes, record.data_sha256) == (
        frozen.source_ref.data_version,
        frozen.source_ref.data_size_bytes,
        frozen.source_ref.data_sha256,
    )
    source = Pass2RefSource({plan.manifest.dataset_id: plan.manifest})
    (task,) = source.process(
        Pass2PlanShardTask.from_shard(root=store.root, shard=manifest.shards[0])
    )
    assert task.episode_refs[0] == frozen
    reader = LeRobotReader([tmp_path / "source"])
    (episode,) = Pass2ReadAndSeedStage(reader, decision_stage_name="cv1").process(task).episodes
    assert episode.metadata["task_indices"] == (0,)
    assert episode.metadata["task_names"] == ("test",)
    assert not episode.fields.is_materialized
    if replace_payload:
        replacement = tmp_path / "replacement.parquet"
        pq.write_table(
            pa.table({"action": [[999.0]] * 3, "observation.state": [[999.0]] * 3}), replacement
        )
        replacement.replace(tmp_path / "source/data/chunk-000/episode_000000.parquet")
        with pytest.raises(StoragePreconditionFailedError, match=episode.episode_uid):
            _ = episode.fields["action"]
        assert not episode.fields.is_materialized
    else:
        assert episode.fields["action"] == [[1.0]] * 3


def test_ref_source_excludes_fully_restored_plan_shard(tmp_path: Path) -> None:
    store, manifest, plan = _pass2_store(tmp_path)
    source = Pass2RefSource({plan.manifest.dataset_id: plan.manifest})
    base = Pass2PlanShardTask.from_shard(root=store.root, shard=manifest.shards[0])
    descriptor = Pass2PlanShardTask(
        plan_uri=base.plan_uri,
        logical_shard_id=base.logical_shard_id,
        sha256=base.sha256,
        row_count=base.row_count,
        dataset_id=base.dataset_id,
        first_source_order=base.first_source_order,
        last_source_order=base.last_source_order,
        excluded_episode_uids=(plan.episode_refs[0].episode_uid,),
    )

    assert source.process(descriptor) == ()


def test_ref_source_rejects_tampered_descriptor_digest(tmp_path: Path) -> None:
    store, manifest, plan = _pass2_store(tmp_path)
    source = Pass2RefSource({plan.manifest.dataset_id: plan.manifest})
    base = Pass2PlanShardTask.from_shard(root=store.root, shard=manifest.shards[0])
    descriptor = Pass2PlanShardTask(
        plan_uri=base.plan_uri,
        logical_shard_id=base.logical_shard_id,
        sha256="0" * 64,
        row_count=base.row_count,
        dataset_id=base.dataset_id,
        first_source_order=base.first_source_order,
        last_source_order=base.last_source_order,
    )

    with pytest.raises(DataInvariantError, match="digest mismatch"):
        source.process(descriptor)


class _ProbeOperator(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="pass2_probe",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.visited_source_orders: list[int] = []

    def process_episode(self, episode: Episode) -> None:
        self.visited_source_orders.append(episode.source_ref.source_order)


@pytest.mark.parametrize(
    ("second_decision", "expected_terminal"),
    [
        (DecisionOutcome.DROP, GovernanceOutcome.FILTERED),
        (DecisionOutcome.FAILED, GovernanceOutcome.FAILED),
    ],
)
def test_pass2_preserves_frozen_task_and_short_circuits_inactive_episodes(
    tmp_path: Path,
    second_decision: DecisionOutcome,
    expected_terminal: GovernanceOutcome,
) -> None:
    source_dataset = tmp_path / "source"
    write_lerobot_dataset(source_dataset)
    reader = LeRobotReader(paths=[source_dataset], max_episodes_per_task=2)
    plans = reader.build_task_plans()
    original_task = plans[0].tasks[0]
    identity = compute_frozen_plan_identity(plans)
    decisions_store = CommittedControlStore(tmp_path / "decisions")
    decisions = decisions_store.commit_decisions(
        run_id="run-1",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=(
            DecisionRecord(
                dataset_id=plans[0].manifest.dataset_id,
                source_order=plans[0].episode_refs[0].source_ref.source_order,
                episode_uid=plans[0].episode_refs[0].episode_uid,
                decision=DecisionOutcome.KEEP,
                reason_code="keep",
            ),
            DecisionRecord(
                dataset_id=plans[0].manifest.dataset_id,
                source_order=plans[0].episode_refs[1].source_ref.source_order,
                episode_uid=plans[0].episode_refs[1].episode_uid,
                decision=second_decision,
                reason_code=second_decision.value,
            ),
        ),
        shard_size=1,
    )
    plan_store = CommittedControlStore(tmp_path / "pass2")
    manifest = build_pass2_plan(
        decisions_store=decisions_store,
        decisions_manifest=decisions,
        dataset_plans=plans,
        output_store=plan_store,
        shard_size=1,
    )

    # A control shard may exceed the target size, but never splits a frozen Reader Task.
    assert [shard.row_count for shard in manifest.shards] == [2]
    source = Pass2RefSource({plans[0].manifest.dataset_id: plans[0].manifest})
    ref_tasks = source.process(
        Pass2PlanShardTask.from_shard(root=plan_store.root, shard=manifest.shards[0])
    )
    assert len(ref_tasks) == 1
    assert ref_tasks[0].task_id == original_task.task_id

    seeded = Pass2ReadAndSeedStage(reader, decision_stage_name="cv1").process(ref_tasks[0])
    probe = _ProbeOperator()
    probe.process(seeded)

    assert seeded.task_id == original_task.task_id
    assert probe.visited_source_orders == [0]
    assert seeded.episodes[0].terminal_outcome is GovernanceOutcome.PASSED
    assert seeded.episodes[1].terminal_outcome is expected_terminal
    assert [record.outcome for record in seeded.episodes[1].governance] == [
        expected_terminal,
        GovernanceOutcome.SKIPPED,
    ]
