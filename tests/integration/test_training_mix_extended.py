"""Recipe adapter: delivered fields/media, independent statistics and raw consumption."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tests.lerobot_test_data import write_lerobot_dataset
from tests.storage_fakes import FakeOssTransport

from recipe import run
from recipe.common.storage import (
    OssArtifactStore,
    StorageProviderRegistry,
    create_default_storage_registry,
)
from recipe.common.storage.sources import ArtifactStoreDatasetSource
from recipe.execution import run_recipe
from recipe.govern.driver import GovernRuntimeAdapter
from recipe.mix.consume import main as consume
from recipe.mix.mix import resolve_mix_source_uri

pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]


def test_transformed_dataset_statistics_and_independent_consumption(tmp_path, monkeypatch):
    data = tmp_path / "inputs"
    for name in ("arms", "mobile"):
        root = data / name
        write_lerobot_dataset(root, episode_count=4, video_key="observation.images.front")
        # The distributed Dataset Sink preserves the explicit LeRobot frame topology.
        for index, path in enumerate(sorted((root / "data").rglob("*.parquet"))):
            table = pq.read_table(path)
            for field, values in {
                "index": list(range(index * 3, index * 3 + 3)),
                "episode_index": [index] * 3,
                "frame_index": list(range(3)),
                "task_index": [0] * 3,
                "timestamp": [i / 30 for i in range(3)],
            }.items():
                table = table.append_column(field, pa.array(values))
            pq.write_table(table, path)
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["features"].update(
            {
                field: {"dtype": "float64" if field == "timestamp" else "int64", "shape": [1]}
                for field in ("index", "episode_index", "frame_index", "task_index", "timestamp")
            }
        )
        info_path.write_text(json.dumps(info))
    from tests.deployment_fixtures import deployment_document

    deployment = deployment_document(tmp_path / "workspace", source=data.as_uri())
    deployment["training"] = {"batch_size": 2, "sort_budget_bytes": 2048, "merge_fan_in": 2}
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment))
    components = [{"name": "x", "unit": "test_only"}]
    fields = {"roboflywheel.action": {"components": components}}
    recipe = {
        "recipe": {"name": "extended", "schema_version": "1.0"},
        "govern": {
            name: {
                "reader": {"type": "lerobot", "paths": [str(data / name)]},
                "pipeline": [
                    {
                        "action_transform": {
                            "fields": {
                                "action": {
                                    "inputs": [
                                        {
                                            "field": "action",
                                            "indices": [0],
                                            "scale": [2],
                                            "offset": [1],
                                        }
                                    ],
                                    "components": components,
                                }
                            }
                        }
                    },
                    {
                        "video_resize_encode": {
                            "views": {"observation.images.front": {"width": 8, "height": 8}}
                        }
                    },
                ],
                "statistics": {"fields": fields},
                "materialization": {"source_passthrough": "all"},
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
            for name in ("arms", "mobile")
        },
        "mixes": {
            label: {
                "sources": [
                    {
                        "use": "arms",
                        "weight": 0.7,
                        "frac": frac,
                        "seed": 42,
                    },
                    {
                        "use": "mobile",
                        "weight": 0.3,
                        "frac": frac,
                        "seed": 42,
                    },
                ]
            }
            for label, frac in (("half", 0.5), ("full", 1), ("empty", 0))
        },
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    result = run(recipe_path, deployment_path, execution_id="extended")
    errors = tmp_path / "workspace/executions/extended/errors.jsonl"
    assert result.status == "executed", errors.read_text() if errors.exists() else result
    for path in (tmp_path / "workspace/publication/receipts/govern").glob("*.json"):
        assert len(json.loads(path.read_text())["training"]["statistics"]) == 2
    receipts = {
        doc["name"].removeprefix("mix."): (path, doc)
        for path in (tmp_path / "workspace/publication/manifests").glob("**/receipt.json")
        for doc in [json.loads(path.read_text())]
    }
    assert {name: doc["row_count"] for name, (_, doc) in receipts.items()} == {
        "half": 4,
        "full": 8,
        "empty": 0,
    }
    for name in ("half", "full"):
        path, receipt = receipts[name]
        report_path = tmp_path / f"{name}-consumption.json"
        assert (
            consume(
                [
                    "--receipt",
                    str(path),
                    "--deployment",
                    str(deployment_path),
                    "--report",
                    str(report_path),
                ]
            )
            == 0
        )
        report = json.loads(report_path.read_text())
        assert report["verified"]
        assert all("parameter_digest" not in source for source in report["sources"])
        row = pq.read_table(path.with_name("manifest.parquet")).to_pylist()[0]
        uri = resolve_mix_source_uri(receipt, row)
        table = pq.read_table(unquote(urlsplit(uri).path))
        np.testing.assert_allclose(table["action"].to_pylist(), [[0], [1], [2]])
        np.testing.assert_allclose(table["roboflywheel.action"].to_pylist(), [[1], [3], [5]])
    path, empty = receipts["empty"]
    assert not empty["trainable"]
    with pytest.raises(ValueError, match="not trainable"):
        consume(
            [
                "--receipt",
                str(path),
                "--deployment",
                str(deployment_path),
                "--report",
                str(tmp_path / "empty-report.json"),
            ]
        )

    def forbidden(*args, **kwargs):
        pytest.fail("Mix reuse invoked Govern")

    monkeypatch.setattr(GovernRuntimeAdapter, "run", forbidden)
    from recipe.common.storage.providers.posix import PosixArtifactStore

    original_open = PosixArtifactStore.open_reader

    def metadata_only(self, location, **kwargs):
        if "/data/" in location.uri or "/videos/" in location.uri:
            pytest.fail("Mix reuse read an Episode payload or video")
        return original_open(self, location, **kwargs)

    monkeypatch.setattr(PosixArtifactStore, "open_reader", metadata_only)
    resumed = run(recipe_path, deployment_path, execution_id="extended", modules=["mix"])
    assert resumed.status == "executed"
    assert resumed.receipts == {
        key: value for key, value in result.receipts.items() if key.startswith("mix.")
    }


def test_mix_fake_oss_and_same_execution_reuse(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=1)
    fake = FakeOssTransport()
    for path in source.rglob("*"):
        if path.is_file():
            fake.put_bytes(
                bucket="bucket",
                key=f"root/dataset/{path.relative_to(source).as_posix()}",
                payload=path.read_bytes(),
                metadata={},
                forbid_overwrite=True,
                expected_etag=None,
            )

    from tests.deployment_fixtures import deployment_document

    deployment = deployment_document(tmp_path / "workspace")
    deployment["storage"]["sources"] = [
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://bucket/root",
            "auth_strategy": "anonymous",
            "options": {"endpoint": "https://oss.invalid"},
        }
    ]
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    recipe = {
        "recipe": {"name": "fake_oss", "schema_version": "1.0"},
        "govern": {
            "one": {
                "reader": {"type": "lerobot", "paths": ["oss://bucket/root/dataset"]},
                "pipeline": [
                    {
                        "example_tag": {"tag": "reviewed"},
                        "outputs": {"tags": [{"key": "reviewed", "catalog_visible": True}]},
                    }
                ],
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        },
    }
    recipe["mixes"] = {"selected": {"sources": [{"use": "one", "frac": 1, "seed": 5, "weight": 1}]}}
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    defaults = create_default_storage_registry()
    registry = StorageProviderRegistry()
    registry.register(defaults.require("posix"))
    registry.register(
        replace(
            defaults.require("aliyun_oss"),
            validate_profile=lambda _profile: None,
            validate_credential_strategy=lambda _profile, _credentials: None,
            build_source=lambda profile, _credentials, _budget: ArtifactStoreDatasetSource(
                OssArtifactStore(profile.root_uri, transport=fake, write_prefixes=()), owned=True
            ),
            build=lambda profile, _credentials, _budget: OssArtifactStore(
                profile.root_uri or "oss://bucket/root", transport=fake, write_prefixes=()
            ),
        )
    )
    registry.freeze()

    first = run_recipe(
        recipe_path, deployment_path, execution_id="first", storage_registry=registry
    )
    assert first.status == "executed"
    assert first.modules == {"govern.one": "executed", "mix.selected": "executed"}
    resumed = run_recipe(
        recipe_path, deployment_path, execution_id="first", storage_registry=registry
    )
    assert resumed.receipts == first.receipts
    second = run_recipe(
        recipe_path, deployment_path, execution_id="second", storage_registry=registry
    )
    assert second.status == "executed"
    assert second.modules == {"govern.one": "executed", "mix.selected": "executed"}
    assert second.receipts != first.receipts
