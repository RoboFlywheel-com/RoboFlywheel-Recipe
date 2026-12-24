from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from recipe.common.core import (
    DatasetManifest,
    DatasetTask,
    Episode,
    EpisodeRef,
    EpisodeTask,
    SourceRef,
)
from recipe.govern.stages.operators import ActionTrajectoryQualityOperator

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _write_dataset(root: Path) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 2,
        "total_frames": 8,
        "total_tasks": 1,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "features": {"action": {"dtype": "float32", "shape": [2]}},
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": index, "tasks": ["move"], "length": 4})
            for index in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "move"}) + "\n",
        encoding="utf-8",
    )
    for index, values in enumerate(
        (
            [[0.0, 100.0], [1.0, 101.0], [2.0, 102.0], [3.0, 103.0]],
            [[4.0, 104.0], [5.0, 105.0], [6.0, 106.0], [100.0, 107.0]],
        )
    ):
        path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"action": values}), path)


def _task(root: Path) -> DatasetTask:
    root = root.resolve()
    return DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=root.as_uri(),
            episode_index_uri=(root / "meta/episodes.jsonl").as_uri(),
        )
    )


def _stage_type() -> type:
    return import_module(
        "recipe.govern.stages.datasets.action_trajectory_statistics"
    ).ActionTrajectoryStatisticsStage


def test_short_sequence_jerk_floor_pools_independent_unsampled_episodes(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _write_dataset(root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=4, total_frames=101)
    info_path.write_text(json.dumps(info))
    episodes = []
    for index, (length, amplitude) in enumerate([(32, 0.001), (32, 0.002), (32, 0.1), (5, 1)]):
        episodes.append({"episode_index": index, "tasks": ["move"], "length": length})
        values = [[(-1.0) ** i * amplitude, 0.0] for i in range(length)]
        path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        pq.write_table(pa.table({"action": values}), path)
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(ep) + "\n" for ep in episodes))

    stage = _stage_type()(compute_short_sequence_jerk_floor=True, max_frames_per_episode=8)
    report = stage.process(_task(root)).operator_results["action_trajectory_statistics"]
    profile = report["short_sequence_jerk_floor"]

    assert profile["fps"] == 30
    assert profile["columns"]["action"] == {"0": pytest.approx(0.016), "1": 0.0}


def test_quantization_floor_requires_repeatable_plateau_steps(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    _write_dataset(root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=4, total_frames=4 * 64)
    info_path.write_text(json.dumps(info))
    episodes = []
    for index, step in enumerate([0.000997, 0.001, 0.001005, 0.06]):
        episodes.append({"episode_index": index, "tasks": ["move"], "length": 64})
        values = [[step if 20 <= i < 40 else 0.0, 0.05 if i >= 20 else 0.0] for i in range(64)]
        path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        pq.write_table(pa.table({"action": values}), path)
    episode_index_path = root / "meta/episodes.jsonl"
    episode_index_path.write_text("".join(json.dumps(ep) + "\n" for ep in episodes))
    stage = _stage_type()(compute_quantization_step_floor=True, max_frames_per_episode=8)

    stats = stage.process(_task(root)).operator_results["action_trajectory_statistics"]
    assert stats["quantization_step_floor"] == {
        "fps": 30,
        "columns": {"action": {"0": pytest.approx(0.001)}},
    }

    episode_index_path.write_text("".join(json.dumps(ep) + "\n" for ep in episodes[:2]))
    info.update(total_episodes=2, total_frames=2 * 64)
    info_path.write_text(json.dumps(info))
    stats = stage.process(_task(root)).operator_results["action_trajectory_statistics"]
    assert "quantization_step_floor" not in stats


_SPLIT_LEFT = (
    [[0.0, 10.0], [1.0, 11.0], [2.0, 12.0], [3.0, 13.0]],
    [[4.0, 14.0], [5.0, 15.0], [6.0, 16.0], [7.0, 17.0]],
)


def _write_split_dataset(root: Path, *, right_dim: int = 2) -> None:
    """Write a dataset whose action schema is split across dotted columns."""

    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 2,
        "total_frames": 8,
        "total_tasks": 1,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "features": {
            "action.left_arm": {"dtype": "float32", "shape": [2]},
            "action.right_arm": {"dtype": "float32", "shape": [right_dim]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": index, "tasks": ["move"], "length": 4})
            for index in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "move"}) + "\n",
        encoding="utf-8",
    )
    for index, left in enumerate(_SPLIT_LEFT):
        base = 100.0 + 4 * index
        right = [[base + row + column for column in range(right_dim)] for row in range(4)]
        path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"action.left_arm": left, "action.right_arm": right}),
            path,
        )


def _split_semantics(right_dim: int = 2) -> dict[str, object]:
    return {
        "arm_joint": [
            {
                "side": "left",
                "action": [
                    {
                        "pair_id": "left_arm",
                        "data": [
                            {
                                "col_name": "action.left_arm",
                                "shape": [2],
                                "col_arr_idx": [0, 2],
                            }
                        ],
                    }
                ],
            },
            {
                "side": "right",
                "action": [
                    {
                        "pair_id": "right_arm",
                        "data": [
                            {
                                "col_name": "action.right_arm",
                                "shape": [right_dim],
                                "col_arr_idx": [0, right_dim],
                            }
                        ],
                    }
                ],
            },
        ]
    }


def _split_task(root: Path, right_dim: int = 2) -> DatasetTask:
    return _task(root).with_operator_result("dataset_semantic_parsing", _split_semantics(right_dim))


def test_action_trajectory_statistics_computes_dataset_bounds(tmp_path: Path) -> None:
    _write_dataset(tmp_path)

    result = _stage_type()(
        action_key="action",
        motion_start=0,
        motion_end=1,
    ).process(_task(tmp_path))

    report = result.operator_results["action_trajectory_statistics"]
    values = pa.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0]).to_numpy()
    low, high = __import__("numpy").quantile(values, [0.01, 0.99])
    width = high - low
    assert report == {
        "success": True,
        "action_key": "action",
        "selection_source": "configured_slice",
        "action_indices": [0],
        "num_episodes_used": 2,
        "num_frames_used": 8,
        "lower_bound": pytest.approx([low - width]),
        "upper_bound": pytest.approx([high + width]),
        "group_name": None,
        "source": "action",
        "sides": [{"side": None, "action_indices": [0], "columns": ["action"]}],
        "pooled_across_sides": False,
        "motion_dim": 1,
        "num_episodes_skipped": 0,
        "quantile_bounds": {},
    }


def test_action_trajectory_statistics_uses_sampled_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_dataset(tmp_path)
    module = import_module("recipe.govern.stages.datasets.action_trajectory_statistics")
    monkeypatch.setattr(module.import_module("numpy").random, "choice", lambda *_args, **_kw: [0])

    result = module.ActionTrajectoryStatisticsStage(
        motion_start=0,
        motion_end=1,
        sample_episode_count=1,
    ).process(_task(tmp_path))

    report = result.operator_results["action_trajectory_statistics"]
    assert report["num_episodes_used"] == 1
    assert report["num_frames_used"] == 4
    assert report["lower_bound"] == pytest.approx([-2.91])
    assert report["upper_bound"] == pytest.approx([5.91])


def test_action_trajectory_statistics_default_includes_frames_beyond_500(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    values = [[float(index), 0.0] for index in range(600)]
    for episode_index in range(2):
        pq.write_table(
            pa.table({"action": values}),
            tmp_path / f"data/chunk-000/episode_{episode_index:06d}.parquet",
        )
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_frames"] = 1200
    info_path.write_text(json.dumps(info), encoding="utf-8")
    (tmp_path / "meta/episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": index, "tasks": ["move"], "length": 600})
            for index in range(2)
        )
        + "\n",
        encoding="utf-8",
    )

    report = (
        _stage_type()(motion_start=0, motion_end=1)
        .process(_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    assert report["num_episodes_used"] == 2
    assert report["num_frames_used"] == 1200
    assert report["lower_bound"] == pytest.approx([-581.03])
    assert report["upper_bound"] == pytest.approx([1180.03])


def test_action_trajectory_statistics_prefers_arm_joint_over_ee_pose(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    task = _task(tmp_path).with_operator_result(
        "dataset_semantic_parsing",
        {
            "arm_joint": [
                {
                    "action": [
                        {
                            "pair_id": "arm",
                            "data": [{"col_name": "action", "col_arr_idx": [0, 1], "shape": [2]}],
                        }
                    ]
                }
            ],
            "ee_pose": [
                {
                    "action": [
                        {
                            "pair_id": "ee",
                            "data": [{"col_name": "action", "col_arr_idx": [1, 2], "shape": [2]}],
                        }
                    ]
                }
            ],
        },
    )
    stage_type = import_module(
        "recipe.govern.stages.datasets.action_trajectory_statistics"
    ).ActionTrajectoryStatisticsStage

    result = stage_type().process(task)

    assert result.operator_results["action_trajectory_statistics"]["action_indices"] == [0]
    assert result.operator_results["action_trajectory_statistics"]["group_name"] == "arm_joint"


def test_action_trajectory_statistics_flattens_nd_semantic_dimensions(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    table = pa.table(
        {
            "action": [
                [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
                [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]],
                [[12.0, 13.0, 14.0], [15.0, 16.0, 17.0]],
                [[18.0, 19.0, 20.0], [21.0, 22.0, 23.0]],
            ]
        }
    )
    for index in range(2):
        pq.write_table(table, tmp_path / f"data/chunk-000/episode_{index:06d}.parquet")
    task = _task(tmp_path).with_operator_result(
        "dataset_semantic_parsing",
        {
            "arm_joint": [
                {
                    "action": [
                        {
                            "pair_id": "arm",
                            "data": [
                                {
                                    "col_name": "action",
                                    "shape": [2, 3],
                                    "col_arr_idx": [[0, 2], [1, 3]],
                                }
                            ],
                        }
                    ]
                }
            ]
        },
    )
    stage_type = import_module(
        "recipe.govern.stages.datasets.action_trajectory_statistics"
    ).ActionTrajectoryStatisticsStage

    result = stage_type().process(task)

    assert result.operator_results["action_trajectory_statistics"]["action_indices"] == [
        1,
        2,
        4,
        5,
    ]


def _pooled_split_frames() -> Any:
    np = import_module("numpy")
    return np.concatenate(
        [
            np.array(_SPLIT_LEFT[0], dtype=float),
            np.array([[100.0, 101.0], [101.0, 102.0], [102.0, 103.0], [103.0, 104.0]]),
            np.array(_SPLIT_LEFT[1], dtype=float),
            np.array([[104.0, 105.0], [105.0, 106.0], [106.0, 107.0], [107.0, 108.0]]),
        ],
        axis=0,
    )


def test_action_trajectory_statistics_reads_split_action_columns_by_side(tmp_path: Path) -> None:
    _write_split_dataset(tmp_path)
    np = import_module("numpy")

    report = (
        _stage_type()()
        .process(_split_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    pooled = _pooled_split_frames()
    low = np.quantile(pooled, 0.01, axis=0)
    high = np.quantile(pooled, 0.99, axis=0)
    width = high - low
    assert report["success"] is True
    assert report["selection_source"] == "dataset_semantic_parsing"
    assert report["group_name"] == "arm_joint"
    assert report["pooled_across_sides"] is True
    assert report["motion_dim"] == 2
    assert report["num_episodes_used"] == 2
    assert report["num_frames_used"] == 16
    assert report["num_episodes_skipped"] == 0
    assert report["action_indices"] == [0, 1]
    assert report["sides"] == [
        {"side": "left", "action_indices": [0, 1], "columns": ["action.left_arm"]},
        {"side": "right", "action_indices": [0, 1], "columns": ["action.right_arm"]},
    ]
    assert report["lower_bound"] == pytest.approx((low - width).tolist())
    assert report["upper_bound"] == pytest.approx((high + width).tolist())


def test_action_trajectory_statistics_publishes_aidata_quantile_bounds(tmp_path: Path) -> None:
    _write_split_dataset(tmp_path)
    np = import_module("numpy")

    report = (
        _stage_type()()
        .process(_split_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    pooled = _pooled_split_frames()
    low = np.quantile(pooled, 0.01, axis=0)
    high = np.quantile(pooled, 0.99, axis=0)
    entries = report["quantile_bounds"]["arm_joint"]
    assert [entry["side"] for entry in entries] == ["left", "right"]
    for entry in entries:
        assert entry["source"] == "action"
        assert [item["q01"] for item in entry["stat"]] == pytest.approx(low.tolist())
        assert [item["q99"] for item in entry["stat"]] == pytest.approx(high.tolist())
        assert [item["q01"] - (item["q99"] - item["q01"]) for item in entry["stat"]] == (
            pytest.approx(report["lower_bound"])
        )
        assert [item["q99"] + (item["q99"] - item["q01"]) for item in entry["stat"]] == (
            pytest.approx(report["upper_bound"])
        )


def test_action_trajectory_statistics_uses_first_side_when_dimensions_differ(
    tmp_path: Path,
) -> None:
    _write_split_dataset(tmp_path, right_dim=3)
    np = import_module("numpy")

    report = (
        _stage_type()()
        .process(_split_task(tmp_path, right_dim=3))
        .operator_results["action_trajectory_statistics"]
    )

    left = np.concatenate(
        [np.array(_SPLIT_LEFT[0], dtype=float), np.array(_SPLIT_LEFT[1], dtype=float)], axis=0
    )
    low = np.quantile(left, 0.01, axis=0)
    high = np.quantile(left, 0.99, axis=0)
    assert report["pooled_across_sides"] is False
    assert report["motion_dim"] == 2
    assert report["num_frames_used"] == 8
    assert report["lower_bound"] == pytest.approx((low - (high - low)).tolist())
    assert [entry["side"] for entry in report["quantile_bounds"]["arm_joint"]] == ["left"]


def test_action_trajectory_statistics_marks_single_side_unpooled(tmp_path: Path) -> None:
    _write_split_dataset(tmp_path)
    semantics = {"arm_joint": [_split_semantics()["arm_joint"][0]]}
    task = _task(tmp_path).with_operator_result("dataset_semantic_parsing", semantics)

    report = _stage_type()().process(task).operator_results["action_trajectory_statistics"]

    assert report["pooled_across_sides"] is False
    assert report["motion_dim"] == 2
    assert report["num_frames_used"] == 8
    assert [entry["side"] for entry in report["quantile_bounds"]["arm_joint"]] == ["left"]


def test_action_trajectory_statistics_subsamples_after_pooling_sides(tmp_path: Path) -> None:
    _write_split_dataset(tmp_path)
    np = import_module("numpy")

    report = (
        _stage_type()(max_frames_per_episode=2)
        .process(_split_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    sampled = np.array([[0.0, 10.0], [101.0, 102.0], [4.0, 14.0], [105.0, 106.0]], dtype=float)
    low = np.quantile(sampled, 0.01, axis=0)
    high = np.quantile(sampled, 0.99, axis=0)
    assert report["num_frames_used"] == 4
    assert report["lower_bound"] == pytest.approx((low - (high - low)).tolist())
    assert report["upper_bound"] == pytest.approx((high + (high - low)).tolist())


def test_action_trajectory_statistics_skips_episodes_without_parquet(tmp_path: Path) -> None:
    _write_split_dataset(tmp_path)
    (tmp_path / "data/chunk-000/episode_000001.parquet").unlink()

    report = (
        _stage_type()()
        .process(_split_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    assert report["success"] is True
    assert report["num_episodes_skipped"] == 1
    assert report["num_episodes_used"] == 1
    assert report["num_frames_used"] == 8


def test_action_trajectory_statistics_skips_episodes_missing_motion_columns(
    tmp_path: Path,
) -> None:
    _write_split_dataset(tmp_path)
    pq.write_table(
        pa.table({"action.left_arm": _SPLIT_LEFT[1]}),
        tmp_path / "data/chunk-000/episode_000001.parquet",
    )

    report = (
        _stage_type()()
        .process(_split_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    assert report["success"] is True
    assert report["num_episodes_skipped"] == 1
    assert report["num_episodes_used"] == 1


def test_action_trajectory_statistics_reports_failure_without_valid_frames(
    tmp_path: Path,
) -> None:
    _write_split_dataset(tmp_path)
    for index in range(2):
        (tmp_path / f"data/chunk-000/episode_{index:06d}.parquet").unlink()

    report = (
        _stage_type()()
        .process(_split_task(tmp_path))
        .operator_results["action_trajectory_statistics"]
    )

    assert report["success"] is False
    assert report["error_message"]
    assert report["num_episodes_used"] == 0
    assert report["num_episodes_skipped"] == 2
    assert "lower_bound" not in report
    assert "upper_bound" not in report


def test_action_trajectory_statistics_falls_back_to_ee_pose_group(tmp_path: Path) -> None:
    _write_split_dataset(tmp_path)
    task = _task(tmp_path).with_operator_result(
        "dataset_semantic_parsing", {"ee_pose": _split_semantics()["arm_joint"]}
    )

    report = _stage_type()().process(task).operator_results["action_trajectory_statistics"]

    assert report["group_name"] == "ee_pose"
    assert report["pooled_across_sides"] is True
    assert list(report["quantile_bounds"]) == ["ee_pose"]
    assert [entry["side"] for entry in report["quantile_bounds"]["ee_pose"]] == ["left", "right"]


def test_action_trajectory_quality_consumes_matching_dataset_bounds() -> None:
    source = SourceRef("lerobot_v21", "file:///dataset", "0", 0)
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=3),
        fields={"action": [[0.0], [5.0], [10.0]]},
        metadata={
            "dataset_operator_results": {
                "action_trajectory_statistics": {
                    "success": True,
                    "action_key": "action",
                    "selection_source": "all_dimensions",
                    "action_indices": [0],
                    "num_episodes_used": 2,
                    "num_frames_used": 20,
                    "lower_bound": [1.0],
                    "upper_bound": [9.0],
                }
            }
        },
    )

    ActionTrajectoryQualityOperator().process(EpisodeTask.from_episodes([episode]))

    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["extreme_value_scope"] == "dataset"
    assert report["extreme_value_frames"] == [0, 2]
    assert report["extreme_value_score"] == pytest.approx(1 / 3)
