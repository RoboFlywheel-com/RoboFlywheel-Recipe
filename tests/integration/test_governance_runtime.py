# ruff: noqa: E402, I001
from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.govern.governance import GovernanceDatasetVerifier, read_governance_parquet
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import load_status_snapshot
from recipe.common.observability.evidence.inspection import EvidenceState, inspect_evidence
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceCollectionWriteResult
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet

DATASET_NAMES = ("lerobot_pusht", "lerobot_sample_dataset")


def _recipe(dataset_paths: list[Path]) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "governance-runtime",
            "reader": {
                "type": "lerobot",
                "paths": [str(path) for path in dataset_paths],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )


@pytest.mark.ray
def test_runtime_publishes_two_source_colocated_sidecars_and_restores_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    dataset_paths = []
    for name in DATASET_NAMES:
        target = dataset_root / name
        write_lerobot_dataset(target)
        dataset_paths.append(target)

    store = PosixArtifactStore(dataset_root, scope=StorageScope.CLUSTER_SHARED)
    stores = StoreSet({"datasets": store})
    checkpoint_root = tmp_path / "checkpoint"
    workspace_root = tmp_path / "workspace"
    environment = {
        "EC_CHECKPOINT_DIR": str(checkpoint_root),
        "EC_RUN_DIR": str(workspace_root),
        "EC_EVIDENCE_SAMPLE_SECONDS": "0.05",
    }
    recipe = _recipe(dataset_paths)

    reader = recipe.bind(Runtime().registry).reader
    assert isinstance(reader, LeRobotReader)
    plans = reader.build_task_plans()

    first = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "publish-scratch",
        environment=environment,
    ).run(recipe, run_id="governance-runtime-run")

    assert isinstance(first.output, GovernanceCollectionWriteResult)
    scratch_report = json.loads(
        (workspace_root / "runs/governance-runtime-run/governance-scratch.json").read_text()
    )
    assert scratch_report["schema_version"] == "1"
    assert scratch_report["peak_segment_bytes"] > 0
    publish_scratch = tmp_path / "publish-scratch"
    assert publish_scratch.is_dir()
    assert not (publish_scratch / ".governance-finalize.governance-runtime-run").exists()
    first_publication: dict[str, tuple[Path, bytes, int]] = {}
    results_by_dataset = {result.dataset_id: result for result in first.output.datasets}
    for plan in plans:
        result = results_by_dataset[plan.manifest.dataset_id]
        dataset_path = next(
            path for path in dataset_paths if path.resolve().as_uri() == plan.manifest.dataset_uri
        )
        sidecar_path = (
            dataset_path / "meta" / "roboflywheel" / "governance" / f"{result.run_id}.parquet"
        )
        identity, rows = read_governance_parquet(sidecar_path)
        expected_refs = {ref.episode_uid: ref.source_ref for ref in plan.episode_refs}

        assert result.run_id == "governance-runtime-run"
        assert result.artifact_ref.identity is not None
        assert sidecar_path.resolve().as_uri() == result.artifact_ref.location.uri
        assert identity.run_id == result.run_id
        assert identity.dataset_id == result.dataset_id
        assert len(rows) == result.row_count
        assert {row.episode_uid: row.source_ref for row in rows} == expected_refs

        first_publication[plan.manifest.dataset_id] = (
            sidecar_path,
            sidecar_path.read_bytes(),
            sidecar_path.stat().st_mtime_ns,
        )

    resumed = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "publish-scratch",
        environment=environment,
    ).run(recipe, run_id="governance-runtime-run")

    assert isinstance(resumed.output, GovernanceCollectionWriteResult)
    assert first.resume is not None
    assert first.resume.restored_episodes == 0
    assert first.resume.processed_episodes == 4
    assert first.resume.unresolved_episodes == 0
    # A finalized run restores its persisted output summary before rebuilding the
    # source plan, so no page-level ResumeAccounting is produced on this fast path.
    assert resumed.resume is None
    assert first.output == resumed.output
    assert resumed.execution.outputs == ()
    assert len(first.output.datasets) == 2
    assert {dataset.run_id for dataset in first.output.datasets} == {"governance-runtime-run"}
    assert len({dataset.dataset_id for dataset in first.output.datasets}) == 2
    assert not (tmp_path / "output").exists()

    run_paths = resolve_run_control_paths("governance-runtime-run", environment=environment)
    status = load_status_snapshot(run_paths.status_file)
    inspection = inspect_evidence(
        "governance-runtime-run",
        resolve_evidence_paths(run_paths),
    )
    assert status.phase.value == "terminal"
    assert status.outcome is not None and status.outcome.value == "succeeded"
    assert status.progress.terminal_episodes == first.output.total_episodes
    assert inspection.state is EvidenceState.COMPLETE
    assert inspection.run_manifest is not None
    assert len(inspection.run_manifest.datasets) == len(DATASET_NAMES)
    assert inspection.bundle_manifest is not None
    assert inspection.bundle_manifest.sample_count >= 2

    for plan in plans:
        sidecar_path, sidecar_bytes, sidecar_mtime = first_publication[plan.manifest.dataset_id]
        assert sidecar_path.read_bytes() == sidecar_bytes
        assert sidecar_path.stat().st_mtime_ns == sidecar_mtime
        assert tuple(sidecar_path.parent.glob("*.parquet")) == (sidecar_path,)

    verifier = GovernanceDatasetVerifier(
        stores,
        scratch_root=tmp_path / "verify-scratch",
    )
    verified = [
        verifier.verify(
            manifest=plan.manifest,
            expected_episode_refs=plan.episode_refs,
            run_id="governance-runtime-run",
        )
        for plan in plans
    ]
    assert {item.run_id for item in verified} == {"governance-runtime-run"}
    assert sum(item.episode_count for item in verified) == first.output.total_episodes
    assert (
        checkpoint_run_directory(checkpoint_root, run_id="governance-runtime-run") / "run.json"
    ).is_file()
