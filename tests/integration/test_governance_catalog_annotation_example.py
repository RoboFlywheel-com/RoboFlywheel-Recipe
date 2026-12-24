from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import (
    load_deployment_fixture,
    load_full_recipe_fixture,
    load_test_collection,
)

from recipe.deployment import load_deployment_profile
from recipe.govern.execution import RunRequest, run_govern
from recipe.govern.spec import GovernSpec
from recipe.loader import load_recipe

pytest.importorskip("ray")
pq = pytest.importorskip("pyarrow.parquet")
pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]

SOURCE_ROOT = load_test_collection()
DATASET_NAMES = ("lerobot_pusht", "lerobot_sample_dataset")


def test_facade_closes_governance_catalog_annotations_and_resumes(tmp_path: Path) -> None:
    datasets_root = tmp_path / "source"
    for name in DATASET_NAMES:
        shutil.copytree(
            SOURCE_ROOT / name,
            datasets_root / name,
            ignore=_ignore_generated_source_files,
        )
    source_data_before = _tree_identities(datasets_root, relative_root="data")
    recipe_path = _write_local_closure_recipe(tmp_path, datasets_root)
    deployment_path = _write_local_deployment(tmp_path, datasets_root)
    run_id = "governance-closure-test"

    result = run_govern(RunRequest(recipe=recipe_path, deployment=deployment_path, run_id=run_id))
    resumed = run_govern(RunRequest(recipe=recipe_path, deployment=deployment_path, run_id=run_id))

    assert len(result.output.datasets) == len(DATASET_NAMES) == 2
    assert result.output.total_episodes == 208
    assert len(result.output.catalogs) == 1
    assert result.output.catalogs[0].row_count == 208
    assert resumed.output == result.output
    assert resumed.execution.output_count == 0
    assert _tree_identities(datasets_root, relative_root="data") == source_data_before
    for name in DATASET_NAMES:
        sidecar_root = datasets_root / name / "meta" / "roboflywheel"
        assert (sidecar_root / "governance" / f"{run_id}.parquet").is_file()
        assert not (sidecar_root / "annotations" / f"{run_id}.jsonl").exists()
        annotations = pq.read_table(sidecar_root / "annotations" / f"{run_id}.parquet")
        assert annotations.num_rows == (206 if name == "lerobot_pusht" else 2)


def test_example_100_column_recipe_materializes_governance_and_catalog(tmp_path: Path) -> None:
    datasets_root = tmp_path / "source"
    for name in DATASET_NAMES:
        shutil.copytree(
            SOURCE_ROOT / name,
            datasets_root / name,
            ignore=_ignore_generated_source_files,
        )
    document = load_recipe(str(load_full_recipe_fixture())).govern[0][1].to_dict()
    # This gate checks governance on the two generic fixtures, without DROID materialization.
    document["pipeline"] = document["pipeline"][:2]
    document.pop("materialization", None)
    document["reader"]["paths"] = [str(datasets_root)]
    document["pipeline"].insert(0, {"example_parquet": {}})
    recipe_path = tmp_path / "finalization-100-columns.yaml"
    recipe_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    deployment_path = _write_local_deployment(tmp_path, datasets_root)
    run_id = "finalization-100-columns-test"

    result = run_govern(RunRequest(recipe=recipe_path, deployment=deployment_path, run_id=run_id))

    assert result.output.total_episodes == 208
    assert result.output.catalogs[0].row_count == 208
    run_root = tmp_path / "workspace/runs" / run_id
    status = json.loads((run_root / "status.json").read_text(encoding="utf-8"))
    assert any(stage["name"].endswith("example_tag") for stage in status["timing"]["stages"])
    scratch = json.loads((run_root / "governance-scratch.json").read_text(encoding="utf-8"))
    assert scratch["peak_segment_bytes"] > 0
    publish_scratch = run_root / "scratch/publish"
    assert publish_scratch.is_dir()
    assert not (publish_scratch / f".governance-finalize.{run_id}").exists()
    assert scratch["catalog_staged_shards"] == 1
    for name in DATASET_NAMES:
        path = datasets_root / name / "meta" / "roboflywheel" / "governance" / f"{run_id}.parquet"
        table = pq.read_table(path)
        assert table.num_rows > 0
        assert sum("stress_" in field.name for field in table.schema) == 100
    catalog_path = next((datasets_root / "roboflywheel" / "catalogs").rglob("*.parquet"))
    assert sum("stress_" in name for name in pq.read_schema(catalog_path).names) == 100

    log_path = tmp_path / "workspace" / "runs" / run_id / "logs" / "driver.jsonl"
    logs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    events = {item["event"] for item in logs}
    assert "governance.write_step.completed" in events
    assert "runtime.finalization_step.completed" in events
    assert "cluster.close_step.completed" in events
    operations = {item.get("operation") for item in logs}
    assert {"encode", "verify", "publish", "checkpoint_finalize", "ray_shutdown"} <= operations


def _write_local_closure_recipe(tmp_path: Path, datasets_root: Path) -> Path:
    source = Path("tests/fixtures/recipes/govern_oss.yaml")
    document = GovernSpec.from_yaml(source).to_dict()
    document["reader"]["paths"] = [str(datasets_root)]
    recipe_path = tmp_path / "governance-closure.yaml"
    recipe_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return recipe_path


def _write_local_deployment(tmp_path: Path, datasets_root: Path) -> Path:
    workspace = tmp_path / "workspace"
    document = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    source_uri = datasets_root.resolve().as_uri()
    document["paths"]["local_root"] = str(workspace)
    document["paths"]["worker_root"] = str(Path(str(workspace / "datasets")).parent)
    document["storage"]["sources"][0]["root_uri"] = source_uri
    document["storage"]["publication"].update(mode="sidecar", root_uri=source_uri)
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return deployment_path


def _ignore_generated_source_files(directory: str, names: list[str]) -> set[str]:
    ignored = {name for name in names if name == ".DS_Store"}
    if Path(directory).name == "meta" and "roboflywheel" in names:
        ignored.add("roboflywheel")
    return ignored


def _tree_identities(root: Path, *, relative_root: str) -> dict[str, str]:
    identities: dict[str, str] = {}
    for dataset_name in DATASET_NAMES:
        data_root = root / dataset_name / relative_root
        for path in sorted(data_root.rglob("*")):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                identities[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return identities
