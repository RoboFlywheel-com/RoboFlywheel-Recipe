import json
from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import pytest

from recipe.common.core import DataInvariantError, DatasetManifest, DatasetTask
from recipe.govern.stages.datasets import DatasetFormatValidationStage

av = import_module("av")
np = import_module("numpy")


def write_dataset(
    root: Path,
    *,
    with_action: bool = True,
    episode_tasks: list[str] | None = None,
    episode_length: int = 3,
) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    features: dict[str, object] = {
        "observation.state": {"dtype": "float32", "shape": [2]},
        "observation.images.cam": {"dtype": "video", "shape": [8, 8, 3]},
    }
    if with_action:
        features["action"] = {"dtype": "float32", "shape": [1]}
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 1,
        "total_frames": episode_length,
        "total_tasks": 1,
        "total_videos": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    episode = {
        "episode_index": 0,
        "tasks": ["pick"] if episode_tasks is None else episode_tasks,
        "length": episode_length,
    }
    (meta / "episodes.jsonl").write_text(f"{json.dumps(episode)}\n", encoding="utf-8")
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'pick'})}\n",
        encoding="utf-8",
    )


def dataset_task(root: Path) -> DatasetTask:
    canonical = root.resolve()
    return DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=canonical.as_uri(),
            episode_index_uri=(canonical / "meta/episodes.jsonl").as_uri(),
        )
    )


def _write_video(path: Path, *, width: int, height: int, fps: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    try:
        for index in range(3):
            frame = av.VideoFrame.from_ndarray(
                np.full((height, width, 3), index * 20, dtype=np.uint8), format="rgb24"
            )
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def test_validator_records_v21_dataset_report(tmp_path: Path) -> None:
    write_dataset(tmp_path)

    result = DatasetFormatValidationStage().process(dataset_task(tmp_path))

    report = result.operator_results["dataset_format_validation"]
    assert report["success"] is True
    assert report["dataset_version"] == "v2.1"
    assert report["counts"] == {"episodes": 1, "tasks": 1, "video_keys": 1}
    assert report["video_keys"] == ["observation.images.cam"]
    assert report["issues"] == [
        {
            "category": "meta",
            "episode_index": None,
            "file_path": str(tmp_path / "meta/episodes_stats.jsonl"),
            "level": "warning",
            "message": "optional metadata file is missing: meta/episodes_stats.jsonl",
        }
    ]


def test_validator_accepts_sparse_source_and_reports_warning(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    path = tmp_path / "meta/episodes.jsonl"
    record = json.loads(path.read_text())
    record["episode_index"] = 1001
    path.write_text(json.dumps(record) + "\n")
    result = DatasetFormatValidationStage().process(dataset_task(tmp_path))
    report = result.operator_results["dataset_format_validation"]
    assert report["counts"]["episodes"] == 1
    warnings = [
        issue for issue in report["issues"] if "missing Episode indexes" in issue["message"]
    ]
    assert len(warnings) == 1 and warnings[0]["level"] == "warning"
    assert "1001" in warnings[0]["message"]


def test_validator_accepts_empty_task_annotation(tmp_path: Path) -> None:
    write_dataset(tmp_path, episode_tasks=[""])
    (tmp_path / "meta/tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': ''})}\n",
        encoding="utf-8",
    )

    result = DatasetFormatValidationStage().process(dataset_task(tmp_path))

    assert result.operator_results["dataset_format_validation"]["success"] is True


def test_validator_requires_action_unless_dataset_is_ego(tmp_path: Path) -> None:
    write_dataset(tmp_path, with_action=False)

    with pytest.raises(DataInvariantError, match="action"):
        DatasetFormatValidationStage().process(dataset_task(tmp_path))

    result = DatasetFormatValidationStage(is_ego=True).process(dataset_task(tmp_path))
    assert result.operator_results["dataset_format_validation"]["success"] is True


def test_simulation_accepts_action_or_observation(tmp_path: Path) -> None:
    write_dataset(tmp_path, with_action=False)
    task = dataset_task(tmp_path)

    observation_result = DatasetFormatValidationStage(is_simulation=True).process(task)
    assert observation_result.operator_results["dataset_format_validation"]["is_simulation"] is True

    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"] = {
        "action": {"dtype": "float32", "shape": [1]},
        "camera": {"dtype": "video", "shape": [8, 8, 3]},
    }
    info_path.write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(DataInvariantError, match="observation"):
        DatasetFormatValidationStage().process(task)
    assert (
        DatasetFormatValidationStage(is_simulation=True)
        .process(task)
        .operator_results["dataset_format_validation"]["success"]
        is True
    )

    del info["features"]["action"]
    info_path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(DataInvariantError, match="action or observation"):
        DatasetFormatValidationStage(is_simulation=True).process(task)


@pytest.mark.parametrize(
    ("dataset_uri", "is_simulation"),
    [
        ("oss://test-data/InternData-M1/simulated/agilex", True),
        ("oss://test-data/InternData-M1/simulated/agilex/1", True),
        ("oss://test-data/InternData-M1/simulated/agilex-other/1", False),
        ("oss://other-data/InternData-M1/simulated/agilex/1", False),
        ("oss://test-data/InternData-M1/real/agilex/1", False),
    ],
)
def test_simulation_roots_only_relax_selected_datasets(
    tmp_path: Path, dataset_uri: str, is_simulation: bool
) -> None:
    write_dataset(tmp_path, with_action=False)
    task = dataset_task(tmp_path)
    task = replace(
        task,
        manifest=replace(
            task.manifest,
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        ),
    )
    stage = DatasetFormatValidationStage(
        simulation_dataset_roots=["oss://test-data/InternData-M1/simulated/agilex/"],
        dataset_root_resolver=lambda _: tmp_path,
    )
    if not is_simulation:
        with pytest.raises(DataInvariantError, match="action"):
            stage.process(task)
        return
    result = stage.process(task)
    assert result.operator_results["dataset_format_validation"]["is_simulation"] is True


@pytest.mark.parametrize(
    "roots",
    ["oss://test-data/sim", [None], [""], ["relative"], ["oss://test-data/sim?token=secret"]],
)
def test_simulation_roots_reject_invalid_configuration(roots: object) -> None:
    with pytest.raises((TypeError, ValueError), match="simulation_dataset_roots"):
        DatasetFormatValidationStage.validate_configuration(simulation_dataset_roots=roots)


def test_validator_rejects_declared_total_frames_mismatch(tmp_path: Path) -> None:
    write_dataset(tmp_path, episode_length=3)
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_frames"] = 4
    info_path.write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(DataInvariantError, match="total_frames=4.*sum to 3"):
        DatasetFormatValidationStage().process(dataset_task(tmp_path))


def test_validator_records_cross_episode_video_resolution_changes(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(total_episodes=2, total_frames=6, total_videos=2)
    info_path.write_text(json.dumps(info), encoding="utf-8")
    (tmp_path / "meta/episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "tasks": ["pick"], "length": 3}) + "\n"
            for index in range(2)
        ),
        encoding="utf-8",
    )
    _write_video(
        tmp_path / "videos/chunk-000/observation.images.cam/episode_000000.mp4",
        width=8,
        height=8,
    )
    _write_video(
        tmp_path / "videos/chunk-000/observation.images.cam/episode_000001.mp4",
        width=10,
        height=8,
    )

    result = DatasetFormatValidationStage().process(dataset_task(tmp_path))
    report = result.operator_results["dataset_format_validation"]

    assert report["success"] is True
    assert [
        issue["level"]
        for issue in report["issues"]
        if "inconsistent video resolutions" in issue["message"]
    ] == ["warning"]


@pytest.mark.parametrize(
    ("episode_tasks", "episode_length", "message"),
    [
        ([], 3, "non-empty tasks"),
        (["pick"], 0, "positive length"),
    ],
)
def test_validator_rejects_invalid_episode_metadata(
    tmp_path: Path,
    episode_tasks: list[str],
    episode_length: int,
    message: str,
) -> None:
    write_dataset(
        tmp_path,
        episode_tasks=episode_tasks,
        episode_length=episode_length,
    )

    with pytest.raises(DataInvariantError, match=message):
        DatasetFormatValidationStage().process(dataset_task(tmp_path))


def test_validator_accepts_episode_description_not_in_tasks(tmp_path: Path) -> None:
    write_dataset(tmp_path, episode_tasks=["episode fallback"])
    result = DatasetFormatValidationStage().process(dataset_task(tmp_path))
    assert result.operator_results["dataset_format_validation"]["success"] is True


@pytest.mark.parametrize(
    ("stream", "is_depth", "skip"),
    [
        ("camera.depth", False, True),
        ("camera.semantic", False, True),
        ("camera.semantics", False, True),
        ("camera.leftDepth", False, True),
        ("camera.opaque", True, True),
        ("camera.depthwise", False, False),
    ],
)
def test_validator_skips_auxiliary_video_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: str, is_depth: bool, skip: bool
) -> None:
    root = tmp_path / "semantic"
    write_dataset(root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"][stream] = {
        "dtype": "video",
        "shape": [8, 8, 3],
        "info": {"video.is_depth_map": is_depth},
    }
    info_path.write_text(json.dumps(info))
    probes = []
    for key in ("observation.images.cam", stream):
        path = root / f"videos/chunk-000/{key}/episode_000000.mp4"
        path.parent.mkdir(parents=True)
        path.touch()

    def probe(path: Path) -> tuple[int, int, float]:
        probes.append(path.parent.name)
        return 8, 8, 30.0

    monkeypatch.setattr("recipe.govern.stages.datasets.format_validation._video_signature", probe)
    result = DatasetFormatValidationStage().process(dataset_task(root))
    expected = ["observation.images.cam"] if skip else sorted(["observation.images.cam", stream])
    assert probes == expected
    assert result.operator_results["dataset_format_validation"]["video_keys"] == expected
