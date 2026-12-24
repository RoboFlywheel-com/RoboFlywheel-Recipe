from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pyarrow import parquet
from tests.collection_fixtures import (
    load_deployment_fixture,
    load_govern_fixture,
    load_test_collection,
)
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.storage import (
    DatasetRoute,
    PosixArtifactStore,
    PublicationMode,
    PublicationStorageProfile,
    StorageProfile,
    StorageScope,
    StoreProfile,
    StoreSet,
)
from recipe.deployment import load_deployment_profile
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.ray


def test_bad_episode_parquet_keeps_other_episodes_and_datasets(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    for name in ("lerobot_pusht", "lerobot_sample_dataset"):
        write_lerobot_dataset(input_root / name, episode_count=2)
    bad_data = input_root / "lerobot_sample_dataset/data/chunk-000/episode_000000.parquet"
    parquet.write_table(parquet.read_table(bad_data).slice(0, 0), bad_data)

    leaf = yaml.safe_load((load_govern_fixture()).read_text())
    leaf["reader"]["paths"] = [
        str(input_root / name) for name in ("lerobot_pusht", "lerobot_sample_dataset")
    ]
    leaf["pipeline"].insert(
        0,
        {
            "episode_format_validation": {},
            "outputs": {
                "tags": [
                    {"key": key}
                    for key in ("format_evaluated", "format_passed", "format_has_warning")
                ],
                "attributes": [
                    {"key": key, "type": "int64"}
                    for key in ("format_issue_count", "format_error_count", "format_warning_count")
                ],
            },
        },
    )
    leaf["pipeline"].insert(
        1,
        {
            "action_trajectory_quality": {},
            "outputs": {
                "scores": [
                    "action_smoothness_score",
                    "action_path_efficiency_score",
                    "action_collision_score",
                    "action_joint_stability_score",
                    "action_gripper_consistency_score",
                    "action_actuator_saturation_score",
                    "action_sudden_change_score",
                    "action_trend_alignment_score",
                    "action_extreme_value_score",
                    "action_static_score",
                    "action_quality_score",
                ],
                "tags": [
                    "action_trajectory_evaluated",
                    "action_trajectory_passed",
                    "action_collision_detected",
                    "action_sudden_change_detected",
                    "action_extreme_value_detected",
                    "action_static_detected",
                ],
                "attributes": [
                    {"key": "action_quality_frame_count", "type": "int64"},
                    {"key": "action_quality_dimension_count", "type": "int64"},
                    {"key": "action_extreme_value_scope", "type": "string"},
                ],
            },
        },
    )
    recipe = {
        "recipe": {"name": "episode-payload-skip", "schema_version": "1.0"},
        "govern": {"input": {key: value for key, value in leaf.items() if key != "name"}},
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))

    workspace = tmp_path / "workspace"
    deployment = load_deployment_profile(load_deployment_fixture()).to_dict()
    deployment["paths"] = {"local_root": str(workspace), "worker_root": str(tmp_path / "workers")}
    deployment["storage"]["sources"][0]["root_uri"] = input_root.as_uri()
    deployment["storage"]["publication"]["root_uri"] = str(workspace / "publication")
    deployment["runtime"]["stage_extensions"] = {
        "contract_version": 1,
        "files": [
            {"path": str(Path(__file__).resolve().parents[1] / "stage_fixtures/example_tag.py")}
        ],
    }
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment))

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.cli.run",
            "--config",
            str(recipe_path),
            "--deployment",
            str(deployment_path),
            "--execution-id",
            "episode-payload-skip",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(
        next(
            line.removeprefix("summary=")
            for line in result.stdout.splitlines()
            if line.startswith("summary=")
        )
    )
    episode_counts = {
        key: summary["episodes"][key] for key in ("total", "succeeded", "failed", "filtered")
    }
    assert episode_counts == {
        "total": 4,
        "succeeded": 3,
        "failed": 1,
        "filtered": 0,
    }
    outputs = list(
        (workspace / "publication").glob("datasets/**/meta/roboflywheel/governance/*.parquet")
    )
    assert len(outputs) == 2
    rows = [row for path in outputs for row in parquet.read_table(path).to_pylist()]
    assert len(rows) == 4
    failed = [row for row in rows if row["episode_state"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["dataset_uri"] == (input_root / "lerobot_sample_dataset").as_uri()
    assert failed[0]["episode_key"] == "0"
    assert failed[0]["error_stage"].endswith("episode_format_validation")
    assert "index declares 3, Parquet contains 0" in failed[0]["error_message"]
    assert any(
        record["stage_name"].endswith("action_trajectory_quality")
        and record["outcome"] == "skipped"
        for record in failed[0]["records"]
    )


@pytest.mark.usefixtures("example_stage_registry")
def test_runtime_attributes_external_symlinks_without_changing_dataset_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    source_root = load_test_collection()
    sources = [source_root / name for name in ("lerobot_pusht", "lerobot_sample_dataset")]
    input_roots = [tmp_path / "inputs" / source.name for source in sources]
    for input_root, source in zip(input_roots, sources, strict=True):
        input_root.mkdir(parents=True)
        (input_root / "dataset").symlink_to(source, target_is_directory=True)
    document = yaml.safe_load((load_govern_fixture()).read_text())
    document["reader"]["paths"] = [str(root) for root in input_roots]
    spec = GovernSpec.from_dict(document)
    publication = tmp_path / "publication"
    profile = StorageProfile(
        stores={
            "source": StoreProfile(
                provider="posix",
                root_uri=source_root.as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
            ),
            "publication": StoreProfile(
                provider="posix",
                root_uri=publication.as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
                options={"create": True},
            ),
        },
        datasets=(DatasetRoute(source_root_uri=source_root.as_uri()),),
        publication=PublicationStorageProfile(mode=PublicationMode.UNIFIED, store="publication"),
    )
    stores = StoreSet(
        {
            "source": PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED),
            "publication": PosixArtifactStore(
                publication, scope=StorageScope.CLUSTER_SHARED, create=True
            ),
        },
        profile=profile,
    )
    result = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "governance-scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(spec, run_id="symlink-input-duration")

    assert result.output.total_episodes == 208
    assert len(result.output.datasets) == 2
    assert sum(dataset.counts.failed for dataset in result.output.datasets) == 0
    summary = json.loads(
        (tmp_path / "workspace/runs/symlink-input-duration/input-data-summary.json").read_text()
    )
    assert [root["input_root_uri"] for root in summary["roots"]] == [
        root.as_uri() for root in input_roots
    ]
    assert [root["duration_seconds"] for root in summary["roots"]] == [2060 / 30, 20 / 30]
    assert summary["total"]["episode_count"] == 208
    assert summary["total"]["duration_seconds"] == pytest.approx(2080 / 30)
    governance = sorted(publication.glob("datasets/**/meta/roboflywheel/governance/*.parquet"))
    assert len(governance) == 2
    rows = [
        row
        for path in governance
        for row in parquet.read_table(path, columns=["dataset_uri"]).to_pylist()
    ]
    assert len(rows) == 208
    assert {row["dataset_uri"] for row in rows} == {source.as_uri() for source in sources}
