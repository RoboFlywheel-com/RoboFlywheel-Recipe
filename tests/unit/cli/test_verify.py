from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.cli.verify import EnvironmentCheck, inspect_environment, main, verify_pipeline

pytestmark = pytest.mark.usefixtures("example_stage_registry")

RECIPE_PATH = Path("tests/fixtures/recipes/manual_ray_pipeline.yaml")


def test_inspect_environment_reports_all_m0_dependencies() -> None:
    checks = inspect_environment()

    assert [check.name for check in checks] == [
        "python",
        "ray",
        "pyarrow",
        "ffmpeg",
        "ray-cli",
    ]
    assert next(check for check in checks if check.name == "python").passed is True
    assert next(check for check in checks if check.name == "ray").passed is (
        importlib.util.find_spec("ray") is not None
    )
    assert next(check for check in checks if check.name == "pyarrow").passed is True


def test_verify_pipeline_enumerates_input_without_starting_ray(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_lerobot_dataset(source)
    ray = importlib.import_module("ray") if importlib.util.find_spec("ray") is not None else None
    if ray is not None:
        assert ray.is_initialized() is False

    result = verify_pipeline(
        str(RECIPE_PATH),
        overrides=(
            f"reader.paths=[{source}]",
            "pipeline.0.example_tag.tag=verify",
        ),
    )

    assert result.plan.name == "manual_ray_pipeline"
    assert result.datasets == 1
    assert result.episodes == 2
    assert result.frames == 6
    assert result.tasks == 1
    if ray is not None:
        assert ray.is_initialized() is False


def test_verify_env_returns_nonzero_and_remediation_for_failed_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "recipe.cli.verify.inspect_environment",
        lambda: (
            EnvironmentCheck("python", True, "3.10.20", "unused"),
            EnvironmentCheck("ffmpeg", False, "not found", "install ffmpeg"),
        ),
    )

    assert main(["env"]) == 1
    captured = capsys.readouterr()
    assert "PASS python: 3.10.20" in captured.out
    assert "FAIL ffmpeg: not found" in captured.out
    assert "fix: install ffmpeg" in captured.out


def test_verify_pipeline_cli_prints_plan_and_counts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "source"
    write_lerobot_dataset(source)
    assert (
        main(
            [
                "pipeline",
                "--config",
                str(RECIPE_PATH),
                "--set",
                f"reader.paths=[{source}]",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "PASS pipeline" in output
    assert "ExecutionPlan manual_ray_pipeline" in output
    assert "datasets=1" in output
    assert "episodes=2" in output
    assert "frames=6" in output
    assert "tasks=1" in output


def test_verify_storage_cli_reports_retained_create_only_probe_objects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from recipe.cli.verify import StorageVerification
    from recipe.common.storage import ObjectProbeResult

    observed: dict[str, object] = {}

    def fake_verify_storage(
        deployment_path: str | Path,
        *,
        store_name: str,
        credentials_path: str | Path | None,
    ) -> StorageVerification:
        observed.update(
            deployment_path=deployment_path,
            store_name=store_name,
            credentials_path=credentials_path,
        )
        return StorageVerification(
            store_name=store_name,
            root_uri="oss://bucket/test-prefix",
            probe=ObjectProbeResult(
                multipart_upload=True,
                conditional_create=True,
                conditional_replace=True,
                server_side_copy=True,
                probe_prefix_uri="oss://bucket/test-prefix/.curator-probes/probe-id",
                retained_object_count=4,
            ),
        )

    monkeypatch.setattr("recipe.cli.verify.verify_storage", fake_verify_storage)
    deployment = tmp_path / "deployment.yaml"
    credentials = tmp_path / "credentials.toml"

    assert (
        main(
            [
                "storage",
                "--deployment",
                str(deployment),
                "--store",
                "datasets",
                "--credentials-file",
                str(credentials),
            ]
        )
        == 0
    )

    assert observed == {
        "deployment_path": str(deployment),
        "store_name": "datasets",
        "credentials_path": str(credentials),
    }
    assert capsys.readouterr().out.splitlines() == [
        "PASS storage",
        "store=datasets",
        "root_uri=oss://bucket/test-prefix",
        "multipart_upload=true",
        "conditional_create=true",
        "conditional_replace=true",
        "server_side_copy=true",
        "probe_prefix_uri=oss://bucket/test-prefix/.curator-probes/probe-id",
        "retained_objects=4",
        "delete_attempts=0",
    ]


def test_verify_governance_storage_cli_reports_replacement_and_coexistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from recipe.cli.verify import GovernanceStorageVerification
    from recipe.govern.governance import GovernanceStorageProbeResult

    observed: dict[str, object] = {}

    def fake_verify_governance_storage(
        deployment_path: str | Path,
        *,
        store_name: str,
        credentials_path: str | Path | None,
    ) -> GovernanceStorageVerification:
        observed.update(
            deployment_path=deployment_path,
            store_name=store_name,
            credentials_path=credentials_path,
        )
        return GovernanceStorageVerification(
            store_name=store_name,
            root_uri="oss://bucket/test-prefix",
            probe=GovernanceStorageProbeResult(
                dataset_uri=(
                    "oss://bucket/test-prefix/.curator-governance-probes/probe-id/dataset"
                ),
                first_run_id="governance-probe-a",
                second_run_id="governance-probe-b",
                same_run_overwrite_verified=True,
                distinct_runs_coexist=True,
                verified_row_count=1,
                retained_object_uris=(
                    "oss://bucket/test-prefix/.curator-governance-probes/probe-id/dataset/"
                    "meta/roboflywheel/governance/governance-probe-a.parquet",
                    "oss://bucket/test-prefix/.curator-governance-probes/probe-id/dataset/"
                    "meta/roboflywheel/governance/governance-probe-b.parquet",
                ),
            ),
        )

    monkeypatch.setattr(
        "recipe.cli.verify.verify_governance_storage",
        fake_verify_governance_storage,
    )
    deployment = tmp_path / "deployment.yaml"
    credentials = tmp_path / "credentials.toml"

    assert (
        main(
            [
                "governance-storage",
                "--deployment",
                str(deployment),
                "--store",
                "datasets",
                "--credentials-file",
                str(credentials),
            ]
        )
        == 0
    )

    assert observed == {
        "deployment_path": str(deployment),
        "store_name": "datasets",
        "credentials_path": str(credentials),
    }
    output = capsys.readouterr().out
    assert "PASS governance-storage" in output
    assert "same_run_overwrite_verified=true" in output
    assert "distinct_runs_coexist=true" in output
    assert "verified_rows=1" in output
    assert "retained_objects=2" in output
    assert output.count("retained_object_uri=") == 2
    assert "delete_attempts=0" in output
