from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe.cli.verify import main, verify_dataset
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernancePublisher,
    GovernanceRow,
)
from recipe.govern.stages.readers import LeRobotReader


def test_verify_dataset_cli_prints_published_identity_and_counts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_root = _write_lerobot_fixture(tmp_path / "dataset")
    plan = LeRobotReader([dataset_root]).build_task_plans()[0]
    identity = GovernanceFileIdentity(
        run_id="cli-verify-run",
        dataset_id=plan.manifest.dataset_id,
        source_dataset_fingerprint="a" * 64,
        governance_plan_fingerprint="b" * 64,
        dataset_uri=plan.manifest.dataset_uri,
        format_name=plan.manifest.format_name,
    )
    rows = tuple(
        GovernanceRow.create(
            identity,
            episode_uid=ref.episode_uid,
            source_ref=ref.source_ref,
            episode_state=GovernanceEpisodeState.ACTIVE,
        )
        for ref in plan.episode_refs
    )
    GovernancePublisher(
        StoreSet(
            {
                "dataset": PosixArtifactStore(
                    dataset_root,
                    scope=StorageScope.NODE_LOCAL,
                )
            }
        ),
        scratch_root=tmp_path / "scratch",
    ).publish(
        manifest=plan.manifest,
        identity=identity,
        rows=rows,
        expected_episode_refs=plan.episode_refs,
    )

    result = verify_dataset(dataset_root, run_id=identity.run_id)
    assert result.run_id == identity.run_id
    assert result.episode_count == 1

    assert main(["dataset", str(dataset_root), "--run-id", identity.run_id]) == 0
    output = capsys.readouterr().out
    assert "PASS dataset" in output
    assert "run_id=cli-verify-run" in output
    assert "episodes=1" in output
    assert "rows=1" in output
    assert "active=1" in output
    assert "filtered=0" in output
    assert "failed=0" in output


def test_verify_dataset_cli_returns_nonzero_when_run_file_is_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_root = _write_lerobot_fixture(tmp_path / "dataset")

    assert main(["dataset", str(dataset_root), "--run-id", "missing-run"]) == 1
    error = capsys.readouterr().err
    assert "FAIL dataset:" in error
    assert "missing-run.parquet" in error


def test_verify_dataset_cli_checks_source_data_files_before_governance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_root = _write_lerobot_fixture(tmp_path / "dataset")
    (dataset_root / "data/chunk-000/episode_000000.parquet").unlink()

    assert main(["dataset", str(dataset_root), "--run-id", "missing-run"]) == 1
    error = capsys.readouterr().err
    assert "FAIL dataset:" in error
    assert "missing episode data files" in error


def _write_lerobot_fixture(root: Path) -> Path:
    meta = root / "meta"
    data = root / "data/chunk-000"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "total_episodes": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "fps": 30,
        "features": {},
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 3, "tasks": ["test"]}) + "\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "test"}) + "\n",
        encoding="utf-8",
    )
    (data / "episode_000000.parquet").write_bytes(b"fixture")
    return root
