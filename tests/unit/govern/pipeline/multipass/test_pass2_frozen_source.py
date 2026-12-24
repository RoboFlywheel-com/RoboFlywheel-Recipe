from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    commit_demo_decisions,
    create_executable_multi_pass_registry,
    load_runtime_recipe,
)

from recipe.common.core.models import DatasetManifest, Episode, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.ray_client import checkpoint_actor_name
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    DecisionOutcome,
    DecisionRecord,
    build_pass2_plan,
    compute_frozen_plan_identity,
)
from recipe.govern.pipeline.multipass.episode_state import (
    capture_episode_baseline,
    capture_episode_state,
)
from recipe.govern.pipeline.multipass.pass2 import GovernancePass2Runner, _iter_state_tasks
from recipe.govern.pipeline.multipass.task_state import TaskStateStore, task_state_identity
from recipe.govern.pipeline.task_plan_store import TaskPlanStore
from recipe.govern.stages.readers import LeRobotReader, Pass2PlanShardTask, Pass2RefSource
from recipe.govern.stages.writers import GovernanceSidecarWriter


def test_scoped_checkpoint_names_preserve_single_pass_names() -> None:
    expected = f"checkpoint-{hashlib.sha256(b'run').hexdigest()[:24]}"
    assert checkpoint_actor_name("run") == expected
    assert checkpoint_actor_name("run", actor_scope=None) == expected
    assert checkpoint_actor_name("run", actor_scope="A") != expected
    assert checkpoint_actor_name("run", actor_scope="A") != checkpoint_actor_name(
        "run", actor_scope="B"
    )
    with pytest.raises(ValueError, match="non-empty"):
        checkpoint_actor_name("run", actor_scope="")


def test_driver_expansion_uses_original_media_identity_and_dataset_results(tmp_path: Path) -> None:
    root = tmp_path / "source"
    write_lerobot_dataset(root)
    reader = LeRobotReader([root])
    original = reader.build_task_plans()[0]
    task = original.tasks[0]
    ref = task.episode_refs[0]
    ref = replace(ref, source_ref=replace(ref.source_ref, media_refs=(("v.mp4", "v1", 10, None),)))
    task = replace(
        task,
        episode_refs=(ref, *task.episode_refs[1:]),
        dataset_operator_results={"analysis": {"score": 0.7}},
    )
    plan = replace(original, tasks=(task,), dataset_operator_results=task.dataset_operator_results)

    class Source:
        manifests = (plan.manifest,)
        source_identity = hashlib.sha256(b"frozen").hexdigest()

        def iter_dataset_tasks(self, manifest):
            assert manifest == plan.manifest
            return iter(plan.tasks)

        def dataset_operator_results(self, manifest):
            return plan.dataset_operator_results

    frozen = (
        TaskPlanStore(tmp_path / "frozen").prepare(Source(), memory_budget_bytes=1024 * 1024).source
    )
    identity = compute_frozen_plan_identity(frozen)
    decision_store = CommittedControlStore(tmp_path / "decisions")
    decisions = decision_store.commit_decisions(
        run_id="run",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=(
            DecisionRecord(
                dataset_id=plan.manifest.dataset_id,
                source_order=item.source_ref.source_order,
                episode_uid=item.episode_uid,
                decision=DecisionOutcome.KEEP,
                reason_code="keep",
            )
            for item in task.episode_refs
        ),
    )
    plan_store = CommittedControlStore(tmp_path / "pass2")
    manifest = build_pass2_plan(
        decisions_store=decision_store,
        decisions_manifest=decisions,
        dataset_plans=frozen,
        output_store=plan_store,
    )
    descriptors = (
        Pass2PlanShardTask.from_shard(root=plan_store.root, shard=shard)
        for shard in manifest.shards
    )
    (expanded,) = tuple(
        _iter_state_tasks(
            descriptors,
            Pass2RefSource({plan.manifest.dataset_id: plan.manifest}),
            None,
            frozen_source=frozen,
        )
    )
    assert expanded.episode_refs == task.episode_refs
    assert expanded.episode_refs[0].source_ref.media_refs == (("v.mp4", "v1", 10, None),)
    assert expanded.dataset_operator_results == {"analysis": {"score": 0.7}}


def test_oss_frozen_refs_expand_on_driver_without_reading_source_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = "oss://example-bucket/frozen-dataset"
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=2,
    )
    refs = tuple(
        EpisodeRef.from_source(
            SourceRef(
                format_name=manifest.format_name,
                dataset_uri=uri,
                episode_key=str(position),
                source_order=position,
                data_path=f"data/episode_{position}.parquet",
                data_version=f"data-v{position}",
                media_refs=((f"videos/{position}.mp4", "video-v1", 42, None),),
            ),
            frame_count=3,
            task_names=("frozen task",),
            task_indices=(7,),
        )
        for position in range(2)
    )
    original = replace(
        EpisodeRefTask.from_refs(refs), dataset_operator_results={"analysis": {"score": 0.9}}
    )

    class Source:
        manifests = (manifest,)
        source_identity = hashlib.sha256(b"oss-frozen").hexdigest()

        def iter_dataset_tasks(self, dataset):
            assert dataset == manifest
            return iter((original,))

        def dataset_operator_results(self, dataset):
            return original.dataset_operator_results

    frozen = (
        TaskPlanStore(tmp_path / "frozen").prepare(Source(), memory_budget_bytes=1024 * 1024).source
    )
    identity = compute_frozen_plan_identity(frozen)
    decisions_store = CommittedControlStore(tmp_path / "decisions")
    decisions = decisions_store.commit_decisions(
        run_id="oss-run",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=(
            DecisionRecord(
                dataset_id=manifest.dataset_id,
                source_order=ref.source_ref.source_order,
                episode_uid=ref.episode_uid,
                decision=DecisionOutcome.KEEP,
                reason_code="keep",
            )
            for ref in refs
        ),
    )
    plan_store = CommittedControlStore(tmp_path / "pass2")
    plan = build_pass2_plan(
        decisions_store=decisions_store,
        decisions_manifest=decisions,
        dataset_plans=frozen,
        output_store=plan_store,
    )
    states = []
    for position, ref in enumerate(refs):
        episode = Episode(ref=ref)
        baseline = capture_episode_baseline(episode)
        episode.record_score("score", position + 0.1, stage_name="first")
        states.append(capture_episode_state(episode, baseline))
    state_store = TaskStateStore(
        tmp_path / "state", run_id="oss-run", segment="pass1", plan_digest="plan"
    )
    state_store.write(original.task_id, task_digest=task_state_identity(refs), states=states)
    descriptor = replace(
        Pass2PlanShardTask.from_shard(root=plan_store.root, shard=plan.shards[0]),
        excluded_episode_uids=(refs[0].episode_uid,),
        pending_episode_uids=(refs[1].episode_uid,),
    )

    def forbid_source_access(*args, **kwargs):
        raise AssertionError("frozen Driver expansion must not inspect source metadata")

    monkeypatch.setattr(Pass2RefSource, "process", forbid_source_access)
    monkeypatch.setattr(LeRobotReader, "build_task_plans", forbid_source_access)
    (task,) = tuple(
        _iter_state_tasks(
            iter((descriptor,)),
            Pass2RefSource({manifest.dataset_id: manifest}),
            state_store,
            frozen_source=frozen,
        )
    )
    assert task.episode_refs == (refs[1],)
    assert task.source_task_id == original.task_id
    assert task.episode_positions == (1,)
    assert task.episode_states[0]["scores"][0]["value"] == 1.1
    assert task.dataset_operator_results == {"analysis": {"score": 0.9}}


def test_pass2_frozen_source_avoids_reader_analysis_and_materialized_writer_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.govern.pipeline.multipass.test_pass2 import _RecordingClusterClient

    registry = create_executable_multi_pass_registry()
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    reader = recipe.bind(registry).reader
    frozen = (
        TaskPlanStore(tmp_path / "frozen")
        .prepare(reader.freeze_task_plan(), memory_budget_bytes=1024 * 1024)
        .source
    )
    commit_demo_decisions(
        recipe, registry=registry, decisions_path=tmp_path / "decisions", run_id="r"
    )

    def forbid(*args, **kwargs):
        raise AssertionError("materialized plan path must not run")

    def stop_at_actor(*args, **kwargs):
        assert kwargs["actor_scope"] == "dataset-scope"
        raise RuntimeError("actor boundary reached")

    monkeypatch.setattr(LeRobotReader, "build_task_plans", forbid)
    monkeypatch.setattr(GovernanceSidecarWriter, "prepare", forbid)
    monkeypatch.setattr(
        "recipe.govern.pipeline.multipass.pass2.create_or_get_checkpoint_actor", stop_at_actor
    )
    with pytest.raises(RuntimeError, match="actor boundary reached"):
        GovernancePass2Runner(
            registry=registry,
            cluster_client=_RecordingClusterClient(),
            stores=StoreSet(
                {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            governance_scratch_root=tmp_path / "scratch",
        ).run(
            recipe,
            decisions_path=tmp_path / "decisions",
            checkpoint_path=tmp_path / "checkpoint",
            run_id="r",
            frozen_source=frozen,
            checkpoint_scope="dataset-scope",
            defer_collection_catalog=True,
        )


def test_pass2_reuses_explicit_prepared_reader_without_rebinding_source_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = create_executable_multi_pass_registry()
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    prepared = recipe.bind(registry).reader
    frozen = (
        TaskPlanStore(tmp_path / "frozen")
        .prepare(prepared.freeze_task_plan(), memory_budget_bytes=1024 * 1024)
        .source
    )
    commit_demo_decisions(
        recipe, registry=registry, decisions_path=tmp_path / "decisions", run_id="prepared"
    )

    class CaptureSeed:
        def __init__(self, reader, *, decision_stage_name):
            assert reader is prepared
            assert decision_stage_name == "cv1"
            raise RuntimeError("prepared Reader preserved")

    monkeypatch.setattr("recipe.govern.pipeline.multipass.pass2.Pass2ReadAndSeedStage", CaptureSeed)
    with pytest.raises(RuntimeError, match="prepared Reader preserved"):
        GovernancePass2Runner(
            registry=registry,
            stores=StoreSet(
                {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            governance_scratch_root=tmp_path / "scratch",
        ).run(
            recipe,
            decisions_path=tmp_path / "decisions",
            checkpoint_path=tmp_path / "checkpoint",
            run_id="prepared",
            frozen_source=frozen,
            prepared_reader=prepared,
        )
