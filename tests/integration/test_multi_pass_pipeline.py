# ruff: noqa: E402, I001
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    create_executable_multi_pass_registry,
    run_multi_pass_fixture as main,
)
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.executor.cluster import ClusterClient, ClusterState
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    DecisionOutcome,
    DecisionRecord,
    compute_frozen_plan_identity,
)
from recipe.govern.spec import GovernSpec
from recipe.govern.pipeline.multipass.pass2 import GovernancePass2Runner
from recipe.govern.governance import GovernanceEpisodeState, GovernanceFormat, read_governance_file
from recipe.govern.stages.readers import LeRobotReader
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.common.core import DataInvariantError


@pytest.mark.ray
def test_executable_multi_pass_example_runs_and_finalized_resume_is_noop(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work_dir = tmp_path / "multi-pass"
    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=2, frames_per_episode=10)
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = [str(source)]
    recipe_path = tmp_path / "recipe.yaml"
    GovernSpec.from_dict(document).to_yaml(recipe_path)
    arguments = [
        "--recipe",
        str(recipe_path),
        "--work-dir",
        str(work_dir),
        "--run-id",
        "multi-pass-e2e",
        "--num-cpus",
        "2",
    ]

    assert main(arguments) == 0
    first = dict(line.split("=", maxsplit=1) for line in capsys.readouterr().out.splitlines())
    assert first["multi_pass_pipeline"] == "completed"
    assert first["decision_keep"] == "1"
    assert first["decision_drop"] == "1"
    assert first["restored_episodes"] == "0"
    assert first["processed_episodes"] == "2"
    assert first["output_episodes"] == "2"
    assert first["cluster_state"] == "closed"

    run_directory = work_dir / "runs" / "multi-pass-e2e"
    (provider_path,) = tuple((run_directory / "multipass-state" / "provider").glob("dataset_*"))
    decisions_path = run_directory / "datasets" / provider_path.name / "decisions"
    assert not (work_dir / ".curator_metadata" / "runs").exists()
    assert (provider_path / "completion.json").is_file()
    assert (provider_path / "terminal-spool" / "completion.v2.json").is_file()
    assert (provider_path / "pass1-segment-completion.json").is_file()
    assert (decisions_path / "completion.json").is_file()
    assert (decisions_path / "segment-completion.json").is_file()
    assert (decisions_path.parent / "dataset-completion.json").is_file()
    assert (work_dir / "plans/runs/multi-pass-e2e/multipass/collection.v3.seal.json").is_file()
    assert not list(provider_path.rglob("tasks/**/*.parquet"))
    assert not list(provider_path.rglob("records.jsonl"))

    provider_manifest = json.loads((provider_path / "manifest.json").read_text(encoding="utf-8"))
    decisions_manifest = json.loads((decisions_path / "manifest.json").read_text(encoding="utf-8"))
    assert provider_manifest["coverage"]["expected_episode_count"] == 2
    assert provider_manifest["coverage"]["covered_episode_count"] == 2
    assert decisions_manifest["total_count"] == 2
    assert decisions_manifest["keep_count"] == 1
    assert decisions_manifest["drop_count"] == 1
    assert decisions_manifest["failed_count"] == 0

    governance_path = Path(unquote(urlsplit(first["governance_uri"]).path))
    metadata, governance = read_governance_file(
        governance_path,
        storage_format=(
            GovernanceFormat.PARQUET
            if governance_path.suffix == ".parquet"
            else GovernanceFormat.JSONL
        ),
    )
    assert metadata.row_count == 2
    assert [record.source_ref.source_order for record in governance] == [0, 1]
    by_source_order = {record.source_ref.source_order: record for record in governance}
    assert by_source_order[0].episode_state is GovernanceEpisodeState.ACTIVE
    assert [(fact.stage_name, fact.outcome.value) for fact in by_source_order[0].records] == [
        ("demo_signature", "passed"),
        ("cv1", "passed"),
        ("demo_pass2_audit", "passed"),
    ]
    assert by_source_order[1].episode_state is GovernanceEpisodeState.FILTERED
    assert [(fact.stage_name, fact.outcome.value) for fact in by_source_order[1].records] == [
        ("demo_signature", "passed"),
        ("cv1", "filtered"),
        ("demo_pass2_audit", "skipped"),
    ]

    assert main(arguments) == 0
    resumed = dict(line.split("=", maxsplit=1) for line in capsys.readouterr().out.splitlines())
    assert resumed["restored_episodes"] == "2"
    assert resumed["processed_episodes"] == "0"
    assert resumed["output_episodes"] == "2"
    assert resumed["cluster_state"] == "new"

    original = governance_path.read_bytes()
    governance_path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(Exception, match="completed Dataset artifact failed validation"):
        main(arguments)


@pytest.mark.parametrize("damage", ["missing", "same_size"])
def test_finalized_checkpoint_gap_preserves_stage1_when_final_output_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    import recipe.govern.pipeline.multipass.dataset_runtime as dataset_runtime

    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=2, frames_per_episode=10)
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = [str(source)]
    recipe_path = tmp_path / "recipe.yaml"
    GovernSpec.from_dict(document).to_yaml(recipe_path)
    work = tmp_path / "work"
    arguments = [
        "--recipe",
        str(recipe_path),
        "--work-dir",
        str(work),
        "--run-id",
        "completion-gap",
        "--num-cpus",
        "2",
    ]
    captured = []
    original_commit = dataset_runtime.commit_dataset_result

    def interrupt(root, result, **kwargs):
        captured.append(result)
        raise RuntimeError("after finalized checkpoint, before Dataset completion")

    monkeypatch.setattr(dataset_runtime, "commit_dataset_result", interrupt)
    with pytest.raises(RuntimeError, match="after finalized checkpoint"):
        main(arguments)
    monkeypatch.setattr(dataset_runtime, "commit_dataset_result", original_commit)
    output = captured[0].pass2.output.datasets[0]
    published = Path(unquote(urlsplit(output.artifact_ref.location.uri).path))
    original_bytes, stat = published.read_bytes(), published.stat()
    backup = tmp_path / "final-backup.parquet"
    os.link(published, backup)
    run = work / "runs" / "completion-gap"
    states = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (run / "multipass-state").rglob("*.parquet")
    }
    assert states
    assert not list((run / "datasets").glob("*/dataset-completion.json"))
    if damage == "missing":
        published.unlink()
    else:
        published.write_bytes(bytes([original_bytes[0] ^ 1]) + original_bytes[1:])
        os.utime(published, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    with pytest.raises(DataInvariantError, match="completed Dataset artifact failed validation"):
        main(arguments)
    assert not list((run / "datasets").glob("*/dataset-completion.json"))
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == sha for path, sha in states.items())

    if damage == "missing":
        os.link(backup, published)
    else:
        published.write_bytes(original_bytes)
        os.utime(published, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert main(arguments) == 0
    assert all(not path.exists() for path in states)
    assert list((run / "datasets").glob("*/dataset-completion.json"))


@pytest.mark.ray
def test_failed_decision_is_written_with_single_pass_skip_semantics(tmp_path: Path) -> None:
    work_dir = tmp_path / "failed-decision"
    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=2, frames_per_episode=10)
    registry = create_executable_multi_pass_registry()
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = [str(source)]
    recipe = GovernSpec.from_dict(document)
    components = recipe.bind(registry)
    assert isinstance(components.reader, LeRobotReader)
    plans = components.reader.build_task_plans()
    identity = compute_frozen_plan_identity(plans)
    decisions = []
    for plan in plans:
        for ref in plan.episode_refs:
            failed = ref.source_ref.source_order == 1
            decisions.append(
                DecisionRecord(
                    dataset_id=plan.manifest.dataset_id,
                    source_order=ref.source_ref.source_order,
                    episode_uid=ref.episode_uid,
                    decision=DecisionOutcome.FAILED if failed else DecisionOutcome.KEEP,
                    reason_code="demo_converge_failed" if failed else "demo_keep",
                )
            )
    decisions_path = work_dir / "decisions"
    CommittedControlStore(decisions_path).commit_decisions(
        run_id="failed-decision-e2e",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=decisions,
        shard_size=1,
    )
    cluster = ClusterClient(num_cpus=2)

    result = GovernancePass2Runner(
        registry=registry,
        cluster_client=cluster,
        stores=StoreSet(
            {
                "workspace": PosixArtifactStore(
                    tmp_path.resolve(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        governance_scratch_root=work_dir / "governance-scratch",
    ).run(
        recipe,
        decisions_path=decisions_path,
        checkpoint_path=work_dir / "checkpoints",
        run_id="failed-decision-e2e",
        plan_shard_size=1,
    )

    governance_path = Path(
        unquote(urlsplit(result.output.datasets[0].artifact_ref.location.uri).path)
    )
    _, governance = read_governance_file(
        governance_path,
        storage_format=result.output.datasets[0].storage_format,
    )
    by_source_order = {record.source_ref.source_order: record for record in governance}
    assert result.output.total_episodes == 2
    assert result.plan.failed_count == 1
    assert by_source_order[1].episode_state is GovernanceEpisodeState.FAILED
    assert [(fact.stage_name, fact.outcome.value) for fact in by_source_order[1].records] == [
        ("cv1", "failed"),
        ("demo_pass2_audit", "skipped"),
    ]
    assert cluster.state is ClusterState.CLOSED
