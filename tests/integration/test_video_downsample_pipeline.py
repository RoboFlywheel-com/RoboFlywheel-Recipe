"""Two-Dataset Run coverage for optional Worker video downsampling."""

from __future__ import annotations

from pathlib import Path

import av
import pyarrow.parquet as pq
import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import load_operator_fixture
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.execution import run_recipe

pytest.importorskip("ray")
pytestmark = pytest.mark.ray


def test_two_dataset_run_prefers_downsampled_videos(tmp_path: Path) -> None:
    source_root = tmp_path / "sources"
    names = ("first", "second")
    for name in names:
        write_lerobot_dataset(
            source_root / name, episode_count=1, frames_per_episode=3, video_key="camera"
        )
    deployment = deployment_document(tmp_path / "workspace", source=source_root.as_uri())
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    example = yaml.safe_load(Path(str(load_operator_fixture())).read_text(encoding="utf-8"))
    stages = example["govern"]["operators"]["pipeline"]
    format_validation = next(stage for stage in stages if "episode_format_validation" in stage)
    video_quality = next(stage for stage in stages if "video_quality" in stage)
    video_quality["video_quality"]["streams"] = ["camera"]
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "recipe": {"name": "video_downsample_e2e", "schema_version": "1.0"},
                "govern": {
                    name: {
                        "video_downsample": {
                            "enabled": True,
                            "threshold": 12,
                            "target_resolution": [12, 12],
                            "path": "downsampled",
                        },
                        "reader": {"type": "lerobot", "paths": [str(source_root / name)]},
                        "pipeline": [format_validation, video_quality],
                        "writer": {"type": "governance_sidecar"},
                    }
                    for name in names
                },
            }
        ),
        encoding="utf-8",
    )

    result = run_recipe(recipe_path, deployment_path, execution_id="downsample-e2e")

    assert result.status == "executed"
    assert set(result.modules.values()) == {"executed"}
    datasets = tmp_path / "workspace" / "publication" / "datasets"
    sidecars = sorted(datasets.glob("*/meta/roboflywheel/governance/*.parquet"))
    assert sorted(path.name for path in sidecars) == [
        f"downsample-e2e.{name}.parquet" for name in names
    ]
    for sidecar in sidecars:
        rows = pq.read_table(sidecar).to_pylist()
        assert len(rows) == 1
        assert rows[0]["episode_state"] == "active"
        assert rows[0]["video_cpbd_score"] is not None
        assert [
            (record["stage_name"].split(".")[-1], record["outcome"])
            for record in rows[0]["records"]
        ] == [
            ("episode_format_validation", "passed"),
            ("video_quality", "passed"),
        ]
    source_videos = sorted(source_root.rglob("*.mp4"))
    assert len(source_videos) == 2
    cache_videos = sorted((tmp_path / "workspace" / "workers").rglob("downsampled/**/*.mp4"))
    assert len(cache_videos) == 2
    for path in cache_videos:
        with av.open(str(path)) as reader:
            stream = reader.streams.video[0]
            assert (stream.width, stream.height) == (12, 12)
            assert len(list(reader.decode(stream))) == 3
    for path in source_videos:
        with av.open(str(path)) as reader:
            assert (reader.streams.video[0].width, reader.streams.video[0].height) == (16, 16)
