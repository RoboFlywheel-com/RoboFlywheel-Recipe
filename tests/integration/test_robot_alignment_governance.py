"""Publish aligned fields through the Recipe Governance Sidecar path."""

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset
from tests.robot_alignment_fixtures import alignment_contract

from recipe.execution import run_recipe
from recipe.govern.governance.schema import read_governance_parquet

pytest.importorskip("ray")
pytestmark = pytest.mark.ray


def test_two_datasets_publish_alignment_only_in_governance(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    datasets = (sources / "first", sources / "second")
    governs = {}
    original = {}
    for root, dtype in zip(datasets, ("float32", "float64"), strict=True):
        write_lerobot_dataset(root, episode_count=1, video_key="main")
        data = next(root.glob("data/*/*.parquet"))
        info = root / "meta/info.json"
        columns = {
            "state_pose": [[1, 2, 3, 0, 0, 0]] * 3,
            "action_pose": [[4, 5, 6, 0, 0, 0]] * 3,
            "feedback": [[0.25]] * 3,
            "command": [[0.75]] * 3,
        }
        metadata = json.loads(info.read_bytes())
        table = pq.read_table(data)
        for column, values in columns.items():
            metadata["features"][column] = {"dtype": "float64", "shape": [len(values[0])]}
            table = table.append_column(column, pa.array(values, type=pa.list_(pa.float64())))
        pq.write_table(table, data)
        info.write_text(json.dumps(metadata), encoding="utf-8")
        original.update({path: path.read_bytes() for path in root.rglob("*") if path.is_file()})

        contract = alignment_contract(root.as_uri())
        contract["views"] = []
        contract["output"]["dtype"] = dtype
        contract_path = tmp_path / f"{root.name}.json"
        contract_path.write_text(json.dumps(contract), encoding="utf-8")
        governs[root.name] = {
            "reader": {"type": "lerobot", "paths": [str(root)]},
            "pipeline": [{"robot_alignment": {"alignment_path": contract_path.name}}],
            "writer": {"type": "governance_sidecar"},
        }

    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {"recipe": {"name": "alignment", "schema_version": "1.0"}, "govern": governs}
        ),
        encoding="utf-8",
    )
    deployment = tmp_path / "deployment.yaml"
    profile = deployment_document(tmp_path / "run", source=sources.as_uri())
    profile["storage"]["publication"].update(mode="sidecar", root_uri=sources.as_uri())
    deployment.write_text(yaml.safe_dump(profile), encoding="utf-8")

    result = run_recipe(recipe, deployment, execution_id="alignment-governance")
    assert result.status == "executed"
    for root, dtype in zip(datasets, (pa.float32(), pa.float64()), strict=True):
        sidecar = (
            root / "meta/roboflywheel/governance" / f"alignment-governance.{root.name}.parquet"
        )
        identity, (row,) = read_governance_parquet(sidecar)
        assert identity.dataset_uri == root.as_uri()
        assert row.episode_state.value == "active"
        (manifest_ref,) = row.artifact_refs
        manifest_path = Path(unquote(urlsplit(manifest_ref.location.uri).path))
        manifest = json.loads(manifest_path.read_bytes())
        assert manifest["episode_uid"] == row.episode_uid
        fields_file = next(
            file
            for file in manifest["files"]
            if file["name"] == manifest["outputs"]["aligned_fields"]
        )
        path = Path(unquote(urlsplit(fields_file["artifact_ref"]["location"]["uri"]).path))
        aligned = pq.read_table(path)
        assert aligned.schema.field("observation.state").type == pa.list_(dtype, 8)
        assert aligned.num_rows == 3
        assert aligned["observation.state"][0].as_py() == pytest.approx(
            [1, 2, 3.159, 1, 0, 0, 0, 0.25]
        )
        assert aligned["action"][0].as_py() == pytest.approx([4, 5, 6.159, 1, 0, 0, 0, 0.75])
        descriptor_path = (
            sources / "receipts/govern/training" / f"alignment-governance.{root.name}/data.json"
        )
        descriptor = json.loads(descriptor_path.read_bytes())["datasets"][0]
        assert descriptor["read_root_uri"] == root.as_uri()
        assert len(descriptor["fields"]["action"]["components"]) == 1
        assert "transform_digest" not in descriptor["fields"]["action"]

    resumed = run_recipe(recipe, deployment, execution_id="alignment-governance")
    assert resumed.receipts == result.receipts
    assert sorted(tmp_path.rglob("info.json")) == [root / "meta/info.json" for root in datasets]
    assert not list(tmp_path.rglob("source_refs.json"))
    assert all(path.read_bytes() == content for path, content in original.items())
