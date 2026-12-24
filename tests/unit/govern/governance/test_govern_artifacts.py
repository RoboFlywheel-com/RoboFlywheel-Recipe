"""Data descriptors use metadata and locators, without auditing Dataset files."""

import json
import math
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.storage import StorageFactory, create_default_storage_registry
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.sources import ArtifactStoreDatasetSource
from recipe.deployment import DeploymentProfile
from recipe.govern.contracts import native_components
from recipe.govern.govern_artifacts import prepare_inputs, publish_training_outputs
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader


def test_prepare_inputs_indexes_only_accepted_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "sources"
    good = source / "good"
    excluded = source / "excluded"
    write_lerobot_dataset(good)
    write_lerobot_dataset(excluded)
    (excluded / "meta/episodes.jsonl").write_text("invalid source index\n")
    reader = LeRobotReader((str(source),))
    monkeypatch.setattr(
        reader, "discover_datasets", lambda: pytest.fail("the published Dataset set is frozen")
    )
    deployment = DeploymentProfile.from_dict(
        deployment_document(tmp_path / "workspace", source=source.as_uri())
    )
    with closing(
        StorageFactory(create_default_storage_registry()).build(deployment.storage)
    ) as stores:
        artifacts = TrainingArtifacts(stores, "receipts", tmp_path / "scratch")
        inputs = prepare_inputs(
            reader,
            deployment,
            artifacts,
            tmp_path / "inputs",
            metadata_directory=tmp_path / "metadata",
            included_dataset_uris={good.as_uri()},
        )
    rows = [json.loads(line) for line in inputs["index"].read_text().splitlines()]
    assert len(rows) == 2
    assert {item["dataset_uri"] for item in inputs["datasets"]} == {good.as_uri()}


@pytest.mark.parametrize("explicit_width", [0, 1, 25])
def test_prepare_and_publish_locators_without_payload_io(
    tmp_path: Path, monkeypatch, explicit_width
):
    root = tmp_path / "input"
    write_lerobot_dataset(root, video_key="observation.images.front")
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"].update(
        tactile={"dtype": "tactile", "shape": [3, 288, 384]},
        huge_vector={"dtype": "float32", "shape": [10**12]},
        at_limit={"dtype": "float32", "shape": [24]},
        above_limit={"dtype": "float32", "shape": [25]},
        grouped={"dtype": "float32", "shape": [2], "names": {"axes": ["x", "y"]}},
        small_tensor={"dtype": "float32", "shape": [2, 3]},
    )
    pipeline = []
    declared = [{"name": f"joint_{i}", "unit": "normalized"} for i in range(explicit_width)]
    if explicit_width:
        info["features"]["transform_input"] = {"dtype": "float32", "shape": [explicit_width]}
        info["features"]["roboflywheel.action"] = {"dtype": "float32", "shape": [explicit_width]}
        pipeline = [
            {
                "action_transform": {
                    "fields": {
                        "action": {
                            "inputs": [
                                {"field": "transform_input", "indices": list(range(explicit_width))}
                            ],
                            "components": declared,
                        }
                    }
                }
            }
        ]
    info_path.write_text(json.dumps(info))
    original_info = info_path.read_bytes()

    expanded = []

    def bounded_expansion(field, feature):
        assert 1 <= math.prod(feature["shape"]) <= 24, "large array expanded before size check"
        expanded.append(field)
        return native_components(field, feature)

    monkeypatch.setattr("recipe.govern.govern_artifacts.native_components", bounded_expansion)
    # Metadata alone must suffice, even when payloads have not been made available.
    for directory in (root / "data", root / "videos"):
        for path in directory.rglob("*"):
            if path.is_file():
                path.unlink()
    deployment = DeploymentProfile.from_dict(
        deployment_document(tmp_path / "workspace", source=root.as_uri())
    )

    def forbid_stat(*args, **kwargs):
        pytest.fail("descriptor preparation/publication attempted a source file audit")

    original_open = ArtifactStoreDatasetSource.open_reader

    def metadata_only(self, location, **kwargs):
        assert "/meta/" in location.uri
        return original_open(self, location, **kwargs)

    monkeypatch.setattr(ArtifactStoreDatasetSource, "stat", forbid_stat)
    monkeypatch.setattr(ArtifactStoreDatasetSource, "open_reader", metadata_only)
    with closing(
        StorageFactory(create_default_storage_registry()).build(deployment.storage)
    ) as stores:
        artifacts = TrainingArtifacts(stores, "receipts", tmp_path / "scratch")
        inputs = prepare_inputs(
            LeRobotReader((str(root),)),
            deployment,
            artifacts,
            tmp_path / "inputs",
            metadata_directory=tmp_path / "metadata",
        )
        rows = [json.loads(line) for line in inputs["index"].read_text().splitlines()]
        assert len(rows) == 2
        files = json.loads(rows[0]["files_json"])
        assert files["data"] == {"uri": (root / "data/chunk-000/episode_000000.parquet").as_uri()}
        assert all(set(value) == {"uri"} for value in files["media"].values())
        leaf = GovernSpec.from_dict(
            {
                "name": "locators",
                "reader": {"type": "lerobot", "paths": [str(root)]},
                "pipeline": pipeline,
                "writer": {"type": "governance_sidecar"},
            }
        )
        training = publish_training_outputs(
            inputs,
            SimpleNamespace(
                total_episodes=2,
                dataset_publications=[
                    SimpleNamespace(
                        dataset_id=inputs["datasets"][0]["dataset_id"],
                        dataset_root_uri=root.as_uri(),
                    )
                ],
            ),
            leaf,
            deployment,
            "test.locators",
            artifacts,
        )
        descriptor = artifacts.read_json(training["data_descriptor"])
        assert descriptor["schema_version"] == "1"
        dataset = descriptor["datasets"][0]
        assert dataset["info"] == info
        assert dataset["fields"] == training["datasets"][0]["fields"]
        expected_native = {
            key
            for key, feature in info["features"].items()
            if feature["dtype"] != "video"
            and key != "roboflywheel.action"
            and 1 <= math.prod(feature["shape"]) <= 24
        }
        assert set(expanded) == expected_native
        assert set(dataset["fields"]) == expected_native | (
            {"roboflywheel.action"} if explicit_width else set()
        )
        for key in expected_native:
            assert dataset["fields"][key] == {
                "components": native_components(key, info["features"][key])
            }
        assert dataset["fields"]["grouped"]["components"] == [
            {"name": "x", "unit": "unspecified"},
            {"name": "y", "unit": "unspecified"},
        ]
        if explicit_width:
            assert dataset["fields"]["roboflywheel.action"]["components"] == declared
            assert "transform_digest" in dataset["fields"]["roboflywheel.action"]
        assert len(json.dumps(dataset)) < 20_000
        assert info_path.read_bytes() == original_info
        published = list(artifacts.iter_rows(descriptor["index"]))
        assert published == rows
        assert "input_seal" not in descriptor
        assert "input_seal" not in training
        assert all(set(value) == {"uri"} for value in descriptor["datasets"][0]["metadata"])


def test_duplicate_source_publishes_effective_v1_counts_and_unique_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "input"
    write_lerobot_dataset(root)
    info_path = root / "meta/info.json"
    original = json.loads(info_path.read_text())
    episodes_path = root / "meta/episodes.jsonl"
    rows = [json.loads(line) for line in episodes_path.read_text().splitlines()]
    duplicate = {**rows[0], "length": 999, "tasks": ["ignored"]}
    episodes_path.write_text("".join(json.dumps(row) + "\n" for row in [*rows, duplicate]))
    info_path.write_text(
        json.dumps(
            {**original, "total_episodes": 3, "total_frames": original["total_frames"] + 999}
        )
    )
    source_bytes = info_path.read_bytes(), episodes_path.read_bytes()
    deployment = DeploymentProfile.from_dict(
        deployment_document(tmp_path / "workspace", source=root.as_uri())
    )
    with closing(
        StorageFactory(create_default_storage_registry()).build(deployment.storage)
    ) as stores:
        artifacts = TrainingArtifacts(stores, "receipts", tmp_path / "scratch")
        inputs = prepare_inputs(
            LeRobotReader([root]),
            deployment,
            artifacts,
            tmp_path / "inputs",
            metadata_directory=tmp_path / "metadata",
        )
        assert inputs["datasets"][0]["episode_count"] == 2
        assert inputs["datasets"][0]["info"] == original
        monkeypatch.setattr(
            ArtifactStoreDatasetSource,
            "open_reader",
            lambda *args, **kwargs: pytest.fail("publication must use the frozen source metadata"),
        )
        leaf = GovernSpec.from_dict(
            {
                "name": "dedup",
                "reader": {"type": "lerobot", "paths": [str(root)]},
                "pipeline": [],
                "writer": {"type": "governance_sidecar"},
            }
        )
        output = publish_training_outputs(
            inputs,
            SimpleNamespace(total_episodes=2, dataset_publications=[]),
            leaf,
            deployment,
            "dedup",
            artifacts,
        )
        descriptor = artifacts.read_json(output["data_descriptor"])
        assert descriptor["schema_version"] == "1"
        assert descriptor["datasets"][0]["info"] == original
        assert descriptor["datasets"][0]["episode_count"] == 2
        index = list(artifacts.iter_rows(descriptor["index"]))
        assert [row["source_order"] for row in index] == [0, 1]
        assert sum(row["frame_count"] for row in index) == original["total_frames"]
    assert (info_path.read_bytes(), episodes_path.read_bytes()) == source_bytes
