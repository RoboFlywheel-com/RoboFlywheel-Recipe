from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any, cast

import pytest

from recipe.common.core import DataInvariantError, Episode, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import PosixArtifactStore, StorageRole, StorageScope, StoreSet
from recipe.common.storage._io import compute_file_identity
from recipe.deployment.multipass import MultiPassStorageConfig
from recipe.govern.checkpoint.run import (
    RunCheckpointRecord,
    create_run_checkpoint,
    finalize_run_checkpoint,
)
from recipe.govern.governance.schema import GovernanceCounts, GovernanceFormat
from recipe.govern.pipeline.multipass.dataset_completion import (
    cleanup_dataset_payloads,
    commit_dataset_result,
)
from recipe.govern.pipeline.multipass.episode_state import (
    capture_episode_baseline,
    capture_episode_state,
)
from recipe.govern.pipeline.multipass.inline_provider import (
    InlineEvidenceRecord,
    InlineEvidenceStore,
)
from recipe.govern.pipeline.multipass.inline_sink import build_logical_shard_id
from recipe.govern.pipeline.multipass.models import digest_json
from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage
from recipe.govern.pipeline.multipass.task_state import TaskStateStore, task_state_identity
from recipe.govern.stages.writers.governance import (
    GovernanceCollectionWriteResult,
    GovernanceDatasetWriteResult,
)


def _completed_inputs(
    tmp_path,
    *,
    run_id="run",
    dataset_id="dataset",
    provider_root=None,
    final_root=None,
    state_plan_digest="p",
):
    ref = EpisodeRef.from_source(
        SourceRef("lerobot_v2.1", (tmp_path / "input").as_uri(), "0", 0),
        frame_count=1,
        task_names=("test",),
    )
    task = EpisodeRefTask.from_refs((ref,))
    provider = InlineEvidenceStore(provider_root or tmp_path / "provider")
    storage = TaskStateStorage(MultiPassStorageConfig())
    state = TaskStateStore(
        provider.root / "task-state",
        run_id=run_id,
        segment="pass1",
        plan_digest=state_plan_digest,
        storage=storage,
    )
    episode = Episode(ref)
    baseline = capture_episode_baseline(episode)
    episode.record_passed("stage1")
    state.write(
        task.task_id,
        task_digest=task_state_identity((ref,)),
        states=[capture_episode_state(episode, baseline)],
    )
    logical = build_logical_shard_id(dataset_ordinal=0, source_order=0, task_id=task.task_id)
    attempt = provider.stage_attempt(
        run_id=run_id,
        segment="pass1",
        logical_shard_id=logical,
        attempt_id="attempt-1",
        records=[InlineEvidenceRecord(dataset_id, 0, ref.episode_uid, {"score": 1})],
    )
    root = final_root or tmp_path / "final"
    root.mkdir(parents=True)
    authorization = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "execution_plan_fingerprint": "execution",
        "pass1_completion_digest": "completion",
        "provider_manifest_digest": "provider",
        "state_manifest_digest": state.commit(),
        "cleanup_eligible": True,
    }
    (root / "dataset-completion.json").write_text(
        json.dumps({**authorization, "record_digest": digest_json(authorization)})
    )
    result = SimpleNamespace(
        pass1=SimpleNamespace(
            state_root=str(state.root),
            run_id=run_id,
            segment="pass1",
            state_plan_digest=state_plan_digest,
            state_manifest_digest=authorization["state_manifest_digest"],
            plan=SimpleNamespace(fingerprint="execution"),
            completion=SimpleNamespace(completion_digest="completion"),
            provider_manifest=SimpleNamespace(manifest_digest="provider"),
        ),
        manifest=SimpleNamespace(dataset_id=dataset_id),
    )
    return root, cast(Any, result), provider, storage, attempt


def test_repeated_cleanup_uses_attempt_controls_without_reading_deleted_evidence(
    tmp_path, monkeypatch
):
    root, result, provider, storage, _ = _completed_inputs(tmp_path)
    cleanup_dataset_payloads(root, result, provider_root=provider.root, storage=storage)
    assert not list(provider.root.rglob("records.jsonl"))
    assert not list(provider.root.rglob("*.parquet"))

    def forbidden(*args, **kwargs):
        raise AssertionError("cleanup must not open reclaimed evidence")

    monkeypatch.setattr(InlineEvidenceStore, "load_attempt", forbidden)
    cleanup_dataset_payloads(root, result, provider_root=provider.root, storage=storage)
    assert json.loads((root / "cleanup.json").read_text())["status"] == "complete"


def test_cleanup_refuses_attempt_control_pointing_outside_its_dataset(tmp_path):
    root, result, provider, storage, _ = _completed_inputs(tmp_path)
    foreign = tmp_path / "foreign.jsonl"
    foreign.write_text("preserve")
    (control,) = tuple(provider.root.rglob("attempt.json"))
    raw = json.loads(control.read_bytes())
    raw["shard"]["artifact"]["location"]["uri"] = foreign.as_uri()
    control.write_text(json.dumps(raw))
    with pytest.raises(DataInvariantError, match="outside its Dataset root"):
        cleanup_dataset_payloads(root, result, provider_root=provider.root, storage=storage)
    assert foreign.read_text() == "preserve"


def test_cleanup_requires_matching_authorization_before_removing_any_payload(tmp_path):
    root, result, provider, storage, _ = _completed_inputs(tmp_path)
    control = root / "dataset-completion.json"
    raw = json.loads(control.read_bytes())
    raw.pop("record_digest")
    raw["cleanup_eligible"] = False
    control.write_text(json.dumps({**raw, "record_digest": digest_json(raw)}))
    with pytest.raises(DataInvariantError, match="authorization differs"):
        cleanup_dataset_payloads(root, result, provider_root=provider.root, storage=storage)
    assert list(provider.root.rglob("records.jsonl"))
    assert list(provider.root.rglob("*.parquet"))


@pytest.mark.parametrize("damage", [None, "missing", "same_size", "wrong_dataset"])
def test_final_checkpoint_alone_cannot_authorize_reclamation(tmp_path, damage):
    root, result, provider, _, _ = _completed_inputs(tmp_path)
    completion = root / "dataset-completion.json"
    completion.unlink()
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    source_file = tmp_path / "output.bin"
    source_file.write_bytes(b"success")
    ref = store.commit_file(
        source_file,
        store.resolve("final.parquet", role=StorageRole.ARTIFACT),
        compute_file_identity(source_file),
    )
    dataset_uri = (tmp_path / "input").as_uri()
    output = GovernanceCollectionWriteResult(
        datasets=(
            GovernanceDatasetWriteResult(
                dataset_id="other" if damage == "wrong_dataset" else "dataset",
                source_dataset_uri=dataset_uri,
                run_id="run",
                storage_format=GovernanceFormat.PARQUET,
                store_name="workspace",
                artifact_ref=ref,
                row_count=1,
                counts=GovernanceCounts(active=1, filtered=0, failed=0),
                published=True,
            ),
        )
    )
    checkpoint_root = tmp_path / "checkpoints"
    record = RunCheckpointRecord("run", "execution", "source")
    create_run_checkpoint(checkpoint_root, record=record)
    finalize_run_checkpoint(
        checkpoint_root, record=record, output_summary=output.to_checkpoint_dict()
    )
    result.manifest.dataset_uri = dataset_uri
    result.pass2 = SimpleNamespace(
        run_id="run", output=output, plan=SimpleNamespace(manifest_digest="pass2")
    )
    result.converge = SimpleNamespace(
        decisions_manifest=SimpleNamespace(manifest_digest="decisions"),
        completion=SimpleNamespace(completion_digest="converge"),
        operation_identity=SimpleNamespace(to_dict=lambda: {}),
    )
    source = SimpleNamespace(collection=SimpleNamespace(plan_fingerprint="frozen", episode_count=1))
    published = tmp_path / "final.parquet"
    if damage == "missing":
        published.unlink()
    elif damage == "same_size":
        stat = published.stat()
        published.write_bytes(b"failure")
        os.utime(published, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert published.stat().st_ino == stat.st_ino

    def commit():
        commit_dataset_result(
            root,
            result,
            source=cast(Any, source),
            plan=result.pass1.plan,
            checkpoint_root=checkpoint_root,
            stores=StoreSet({"workspace": store}),
        )

    if damage is None:
        commit()
        assert json.loads(completion.read_bytes())["cleanup_eligible"] is True
    else:
        with pytest.raises(DataInvariantError, match="failed validation|frozen coverage"):
            commit()
        assert not completion.exists()
    assert list(provider.root.rglob("*.parquet"))
    assert list(provider.root.rglob("records.jsonl"))


def test_shared_completion_is_independent_of_mutable_run_header(tmp_path):
    from recipe.common.core.models import DatasetManifest
    from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
    from recipe.govern.checkpoint.run import load_run_checkpoint
    from recipe.govern.pipeline.multipass.dataset_completion import load_dataset_completion
    from recipe.govern.pipeline.task_plan_store import TaskPlanStore

    root, result, _, _, _ = _completed_inputs(tmp_path)
    (root / "dataset-completion.json").unlink()
    dataset_uri = (tmp_path / "input").as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v2.1",
        dataset_uri=dataset_uri,
        episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    ref = EpisodeRef.from_source(
        SourceRef(manifest.format_name, dataset_uri, "0", 0),
        frame_count=1,
        task_names=("test",),
    )
    task = EpisodeRefTask.from_refs((ref,))
    source = (
        TaskPlanStore(tmp_path / "plan")
        .prepare(
            SimpleNamespace(
                manifests=(manifest,),
                source_identity=digest_json({"source": 1}),
                iter_dataset_tasks=lambda _: iter((task,)),
            ),
            memory_budget_bytes=1024,
            force_spill=True,
        )
        .source
    )
    binding = DatasetCheckpointBinding(
        manifest.dataset_id,
        "a" * 64,
        "b" * 64,
        str(source.persisted_root),
        source.full_plan_fingerprint,
        1,
        1,
    )
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    source_file = tmp_path / "output.bin"
    source_file.write_bytes(b"success")
    ref_output = store.commit_file(
        source_file,
        store.resolve("final.parquet", role=StorageRole.ARTIFACT),
        compute_file_identity(source_file),
    )
    output = GovernanceCollectionWriteResult(
        datasets=(
            GovernanceDatasetWriteResult(
                dataset_id=manifest.dataset_id,
                source_dataset_uri=dataset_uri,
                run_id="run",
                storage_format=GovernanceFormat.PARQUET,
                store_name="workspace",
                artifact_ref=ref_output,
                row_count=1,
                counts=GovernanceCounts(active=1, filtered=0, failed=0),
                published=True,
            ),
        )
    )
    result.manifest.dataset_id = manifest.dataset_id
    result.manifest.dataset_uri = dataset_uri
    result.pass2 = SimpleNamespace(
        run_id="run",
        output=output,
        plan=SimpleNamespace(manifest_digest="pass2"),
        checkpoint_binding=binding.to_dict(),
    )
    result.converge = SimpleNamespace(
        decisions_manifest=SimpleNamespace(manifest_digest="decisions"),
        completion=SimpleNamespace(completion_digest="converge"),
        operation_identity=SimpleNamespace(to_dict=lambda: {}),
    )
    checkpoint_root = tmp_path / "shared-checkpoint"
    record = RunCheckpointRecord("run", "e" * 64, source.full_plan_fingerprint)
    create_run_checkpoint(checkpoint_root, record=record)
    stores = StoreSet({"workspace": store})
    completion_digest = commit_dataset_result(
        root,
        result,
        source=source,
        plan=SimpleNamespace(fingerprint="execution"),
        checkpoint_root=checkpoint_root,
        stores=stores,
    )
    completion = load_dataset_completion(root)
    assert completion["schema_version"] == "dataset-completion/v2"
    assert completion["record_digest"] == completion_digest
    assert "checkpoint_digest" not in completion
    assert completion["checkpoint_binding"] == binding.to_dict()
    assert completion["output_summary"] == output.to_checkpoint_dict()
    assert load_run_checkpoint(checkpoint_root, run_id="run").status == "running"
    finalize_run_checkpoint(checkpoint_root, record=record, output_summary={"other_dataset": True})
    assert load_dataset_completion(root) == completion
    assert (
        commit_dataset_result(
            root,
            result,
            source=source,
            plan=SimpleNamespace(fingerprint="execution"),
            checkpoint_root=checkpoint_root,
            stores=stores,
        )
        == completion_digest
    )
