"""Lazy media measurement through the full Recipe facade and finalized reuse."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml
from tests.collection_fixtures import load_operator_fixture
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset

from recipe import run
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.stages.operators.video_quality import VideoQualityOperator

pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]


def test_full_recipe_reads_lazy_media_before_converge_and_reuses_completed_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = [tmp_path / "input/a", tmp_path / "input/b"]
    for source in sources:
        write_lerobot_dataset(source, episode_count=2, frames_per_episode=5, video_key="camera")
    workload = yaml.safe_load(Path(str(load_operator_fixture(ego=True))).read_text())
    declared_outputs = {
        next(iter(entry)): entry["outputs"]
        for entry in workload["govern"]["ego"]["pipeline"]
        if "outputs" in entry
    }

    def outputs(component: str, prefix: str) -> dict:
        return {
            group: [{**item, "name": prefix + "_" + item["key"]} for item in declarations]
            for group, declarations in declared_outputs[component].items()
        }

    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "recipe": {"name": "lazy_media", "schema_version": "1.0"},
                "govern": {
                    "ego": {
                        "reader": {"type": "lerobot", "paths": [str(path) for path in sources]},
                        "pipeline": [
                            {
                                "episode_format_validation": {"is_ego": True},
                                "outputs": outputs("episode_format_validation", "before"),
                            },
                            {
                                "converge": {
                                    "op": "example_noop_converge",
                                    "provider": {
                                        "type": "inline_evidence",
                                        "fields": {"frame_count": "frame_count"},
                                    },
                                }
                            },
                            {
                                "video_quality": {"sample_frame_interval": 1},
                                "outputs": outputs("video_quality", "after"),
                            },
                            {
                                "camera_motion_filter": {
                                    "skip_frames": 1,
                                    "decode_width": 32,
                                    "decode_height": 32,
                                },
                                "outputs": outputs("camera_motion_filter", "after_motion"),
                            },
                        ],
                        "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
                    }
                },
            }
        )
    )
    root = tmp_path / "runtime"
    deployment = deployment_document(root, source=str(tmp_path / "input"))
    deployment["execution"] = {"max_episodes_per_task": 1}
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment))
    first = run(str(recipe_path), str(deployment_path), execution_id="lazy-media")
    assert first.status == "executed"
    governance_paths = list((root / "publication").rglob("lazy-media.ego.parquet"))
    assert len(governance_paths) == 2
    for path in governance_paths:
        metadata, rows = read_governance_file(path, storage_format=GovernanceFormat.PARQUET)
        assert metadata.row_count == len(rows) == 2
        assert all(
            [record.outcome.value for record in row.records] == ["passed"] * 4 for row in rows
        )
        table = pq.read_table(path)
        assert "after_motion_camera_motion_ratio_mean" in table.column_names
        assert table.column("after_motion_camera_motion_ratio_mean").null_count == 2
        assert not any(
            name.endswith(("camera_motion_px_mean", "camera_motion_report"))
            for name in table.column_names
        )
    catalogs = list((root / "publication").rglob("catalog-*.parquet"))
    assert len(catalogs) == 1
    catalog = pq.read_table(catalogs[0])
    assert catalog.num_rows == 4
    assert catalog.column("after_motion_camera_motion_ratio_mean").null_count == 4
    assert not any(
        name.endswith(("camera_motion_px_mean", "camera_motion_report"))
        for name in catalog.column_names
    )
    before = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root / "publication").rglob("*")
        if path.is_file()
    }

    def unexpected_compute(self: VideoQualityOperator, episode: object) -> None:
        raise AssertionError("finalized resume must not execute video quality")

    monkeypatch.setattr(VideoQualityOperator, "process_episode", unexpected_compute)
    resumed = run(str(recipe_path), str(deployment_path), execution_id="lazy-media")
    assert resumed.status == "executed" and resumed.receipts == first.receipts
    assert before == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root / "publication").rglob("*")
        if path.is_file()
    }
