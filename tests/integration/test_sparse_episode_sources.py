"""Sparse source IDs survive real execution, publication and recovery."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from tests.collection_fixtures import load_operator_fixture
from tests.deployment_fixtures import deployment_document
from tests.sparse_lerobot_fixtures import write_sparse_dataset

from recipe.execution import run_recipe
from recipe.govern.execution import RunRequest, run_govern
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.governance.publisher import GovernancePublisher

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytestmark = pytest.mark.ray


@pytest.mark.parametrize(
    ("entry", "main_view_only"), [("govern", False), ("recipe", False), ("recipe", True)]
)
def test_two_sparse_sources_publish_reports_and_resume(
    tmp_path: Path, monkeypatch, entry: str, main_view_only: bool
) -> None:
    sources = tmp_path / "sources"
    camera = "observation.images.camera"
    wrist = "observation.images.wrist"
    expected_streams = {camera} if main_view_only else {camera, wrist}
    for name in ("first", "second"):
        source = sources / name
        write_sparse_dataset(source, (0, 2, 1001, 1003), video=True)
        info_path = source / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["features"][wrist] = info["features"][camera]
        info_path.write_text(json.dumps(info))
        for video in source.glob(f"videos/*/{camera}/*.mp4"):
            target = video.parent.parent / wrist / video.name
            target.parent.mkdir(exist_ok=True)
            copyfile(video, target)
        if main_view_only:
            view = {
                "type": "image",
                "distort": "common",
                "camera_extrinsics": None,
                "camera_intrinsics": None,
                "undistorted_from": None,
            }
            semantics = {
                **dict.fromkeys(("ee_pose", "gripper", "hands", "arm_joint", "mano", "others"), []),
                **dict.fromkeys(("head", "waist", "mobile_base"), {}),
                "main_video_view": [{**view, "key_name": camera, "side": "front"}],
                "wrist_video_view": [{**view, "key_name": wrist, "side": "right"}],
                "other_video_view": [],
            }
            (source / "meta/schema.json").write_text(json.dumps(semantics))
    original = {
        p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.rglob("*") if p.is_file()
    }
    example = yaml.safe_load(Path(str(load_operator_fixture())).read_text())
    stages = example["govern"]["operators"]["pipeline"]
    video_quality = next(s for s in stages if "video_quality" in s)
    video_quality["video_quality"].pop("emit_stream_scores")
    pipeline = [
        next(s for s in stages if "episode_format_validation" in s),
        video_quality,
    ]
    leaf = {
        "name": "source-gaps",
        "reader": {
            "type": "lerobot",
            "paths": [str(sources)],
            "dataset_pipeline": [
                {
                    "dataset_format_validation": {"is_ego": True},
                    "outputs": {
                        "tags": ["dataset_format_valid"],
                        "attributes": [
                            {"key": key, "type": "int64"}
                            for key in (
                                "dataset_format_issue_count",
                                "dataset_episode_count",
                                "dataset_task_count",
                                "dataset_video_stream_count",
                            )
                        ],
                    },
                }
            ],
        },
        "pipeline": pipeline,
        "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
    }
    if main_view_only:
        video_quality["video_quality"]["main_view_only"] = True
        semantic_parsing = {
            "dataset_semantic_parsing": {
                "model": "fixture",
                "base_url": "http://127.0.0.1:1",
            },
            "outputs": {
                "tags": ["dataset_semantics_available"],
                "attributes": [{"key": "dataset_semantic_group_count", "type": "int64"}],
            },
        }
        leaf["reader"]["dataset_pipeline"].append(semantic_parsing)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            leaf
            if entry == "govern"
            else {
                "recipe": {"name": "sparse", "schema_version": "1.0"},
                "govern": {"check": {k: v for k, v in leaf.items() if k != "name"}},
            }
        )
    )
    workspace = tmp_path / "workspace"
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(deployment_document(workspace, source=sources.as_uri())))
    original_init = GovernancePublisher.__init__

    def small_parts(self, *args, **kwargs):
        original_init(self, *args, **{**kwargs, "single_file_row_limit": 2, "part_row_limit": 2})

    monkeypatch.setattr(GovernancePublisher, "__init__", small_parts)

    def execute():
        if entry == "govern":
            return run_govern(
                RunRequest(recipe=recipe, deployment=deployment, run_id="source-gaps")
            )
        return run_recipe(recipe, deployment, execution_id="source-gaps")

    first = execute()
    if entry == "govern":
        assert first.output.total_episodes == 8
        reports = [r.to_dict() for r in first.output.dataset_reports]
        part_refs = [ref.to_dict() for d in first.output.datasets for ref in d.part_artifact_refs]
        assert all(d.part_count == 2 for d in first.output.datasets)
        for dataset in first.output.datasets:
            index_ref = dataset.frame_detection_index_ref
            assert index_ref is not None
            index = json.loads(Path(unquote(urlsplit(index_ref.location.uri).path)).read_text())
            assert index["source_order_ranges"] == [[0, 1], [2, 3], [1001, 1002], [1003, 1004]]
    else:
        assert first.modules["govern.check"] == "executed"
        digest = first.receipts["govern.check"]
        receipt = json.loads(next(workspace.rglob(digest + ".json")).read_text())
        assert receipt["coverage"] == 8
        reports = receipt["dataset_reports"]
        part_refs = [
            ref for dataset in receipt["datasets"] for ref in dataset["part_artifact_refs"]
        ]
        for report in reports:
            assert report["artifact_ref"] in receipt["artifacts"]
    assert len(reports) == 4
    source_reports = []
    detail_paths = []
    format_by_uid = {}
    for report in reports:
        ref = report["artifact_ref"]
        path = Path(unquote(urlsplit(ref["location"]["uri"]).path))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
        if path.name == "qc-details.jsonl.zst":
            detail_paths.append(path)
            with pa.input_stream(str(path), compression="zstd") as stream:
                header, *episodes = [json.loads(line) for line in stream.read().splitlines()]
            assert header["schema_version"] == "qc-details/v1"
            dataset_format = next(iter(header["dataset_format"].values()))
            assert dataset_format["counts"] == {"episodes": 4, "tasks": 1, "video_keys": 2}
            assert any(
                issue["file_path"] == "meta/episodes.jsonl" for issue in dataset_format["issues"]
            )
            assert len(episodes) == 4
            for episode in episodes:
                (checks,) = episode["video_checks"].values()
                assert set(checks) == expected_streams
                for stream, check in checks.items():
                    roles = ["main"] if main_view_only and stream == camera else []
                    assert check == {"success": True, "semantic_roles": roles}
                format_by_uid[episode["episode_uid"]] = next(
                    iter(episode["episode_format"].values())
                )
        else:
            document = json.loads(path.read_text())
            source_reports.append(report)
            assert report["summary"]["missing_index_count"] == 1000
            assert document["accepted_episode_count"] == 4
            assert document["gap_range_count"] == 3
    assert len(source_reports) == 2
    assert len(detail_paths) == 2
    assert len(format_by_uid) == 8
    assert len(part_refs) == 4
    assert not list(workspace.rglob("video-quality-scores.parquet"))
    episode_uids = set()
    for ref in part_refs:
        path = Path(unquote(urlsplit(ref["location"]["uri"]).path))
        assert pq.read_schema(path).field("video_quality_stream_scores_json").type == pa.string()
        _, rows = read_governance_file(
            path,
            storage_format=GovernanceFormat.PARQUET,
        )
        for row in rows:
            assert row.episode_uid not in episode_uids
            episode_uids.add(row.episode_uid)
            values = row.output_mapping
            assert "episode_format_report_json" not in values
            episode_format = format_by_uid[row.episode_uid]
            assert episode_format["video_frame_counts"] == {camera: 3, wrist: 3}
            assert isinstance(episode_format["issues"], list)
            stream_scores = json.loads(str(values["video_quality_stream_scores_json"]))
            assert values["video_quality_stream_count"] == len(expected_streams)
            assert set(stream_scores) == expected_streams
            for stream_result in stream_scores.values():
                assert stream_result["success"] is True
                assert stream_result["scores"]["video_cpbd_score"] == values["video_cpbd_score"]
    assert len(episode_uids) == 8
    resumed = execute()
    if entry == "govern":
        assert resumed.output.dataset_reports == first.output.dataset_reports
    else:
        assert resumed.receipts == first.receipts
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in original} == original
    if entry == "govern":
        detail_paths[0].write_bytes(b"corrupted")
        with pytest.raises(Exception, match="report failed verification"):
            execute()
