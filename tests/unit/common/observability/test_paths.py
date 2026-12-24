from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability.common.paths import resolve_run_control_paths


def test_run_control_paths_include_stable_operational_log_locations(tmp_path: Path) -> None:
    paths = resolve_run_control_paths("run-1", run_root=tmp_path)

    expected_root = (tmp_path / "runs").resolve()
    assert paths.directory.parent == expected_root
    assert paths.status_file == paths.directory / "status.json"
    assert paths.errors_file == paths.directory / "errors.jsonl"
    assert paths.logs_directory == paths.directory / "logs"
    assert paths.driver_log_file == paths.directory / "logs" / "driver.jsonl"
    assert paths.log_manifest_file == paths.directory / "logs" / "manifest.json"
    assert not paths.directory.exists()


def test_explicit_shared_run_directory_wins_over_checkpoint_directory(tmp_path: Path) -> None:
    run_root = tmp_path / "shared-workspace"
    checkpoint_root = tmp_path / "head-checkpoints"

    paths = resolve_run_control_paths(
        "run-1",
        environment={
            "EC_RUN_DIR": str(run_root),
            "EC_CHECKPOINT_DIR": str(checkpoint_root),
        },
    )

    assert paths.directory == (run_root / "runs" / "run-1").resolve()


def test_checkpoint_directory_is_not_a_run_control_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_root = tmp_path / "head-checkpoints"
    monkeypatch.chdir(tmp_path)

    paths = resolve_run_control_paths(
        "run-1",
        environment={"EC_CHECKPOINT_DIR": str(checkpoint_root)},
    )

    assert paths.directory == tmp_path / "runs" / "run-1"


def test_run_control_paths_read_process_environment_when_not_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "configured-run-root"
    monkeypatch.setenv("EC_RUN_DIR", str(run_root))

    paths = resolve_run_control_paths("run-1")

    assert paths.directory == (run_root / "runs" / "run-1").resolve()


def test_run_control_rejects_legacy_only_layout(tmp_path: Path) -> None:
    legacy = tmp_path / ".curator_metadata" / "runs" / "run-1"
    legacy.mkdir(parents=True)

    with pytest.raises(ConfigurationError, match="legacy run control layout detected"):
        resolve_run_control_paths("run-1", run_root=tmp_path)


def test_run_control_rejects_split_brain_layout(tmp_path: Path) -> None:
    (tmp_path / "runs" / "run-1").mkdir(parents=True)
    (tmp_path / ".curator_metadata" / "runs" / "run-1").mkdir(parents=True)

    with pytest.raises(ConfigurationError, match="run control layout conflict"):
        resolve_run_control_paths("run-1", run_root=tmp_path)
