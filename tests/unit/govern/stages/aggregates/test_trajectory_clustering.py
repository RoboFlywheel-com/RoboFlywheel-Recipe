from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import AggregateEpisodeRecord, DatasetAggregateTask, DatasetManifest
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.media._artifacts import read_operator_file
from recipe.common.storage import OssArtifactStore, PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.stages.aggregates.trajectory_clustering import (
    TrajectoryClusteringStage,
    TrajectoryFieldRef,
)


def _refs(field="action", rotation_width=4):
    return {
        "position_ref": {"field": field, "start": 0, "end": 3},
        "rotation_ref": {"field": field, "start": 3, "end": 3 + rotation_width},
        "gripper_ref": {"field": field, "start": 3 + rotation_width, "end": 4 + rotation_width},
    }


def _stage(**kwargs):
    return TrajectoryClusteringStage(
        **{
            "arms": {"right": _refs()},
            "recursive": False,
            "cluster_method": "hierarchical",
            "n_clusters": 2,
            **kwargs,
        }
    )


def _row(x=0.0):
    return [x, 0, 0, 0, 0, 0, 1, 0]


def _episode(tmp_path, order, *, description="pick", columns=None, mapping=None, uri=None):
    data_path = f"data/chunk-003/custom_{order}.parquet"
    path = tmp_path / data_path
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns or {"action": [_row(float(order))] * 2}), path)
    return AggregateEpisodeRecord.from_dict(
        {
            "episode_uid": f"uid-{order}",
            "activity": "active",
            "terminal_outcome": "passed",
            "fps": 10.0,
            "frame_count": 2,
            "task_description": description,
            "operator_results": {},
            "source_to_episode_fields": mapping or {},
            "source_ref": {
                "format_name": "lerobot_v21",
                "dataset_uri": uri or tmp_path.as_uri(),
                "episode_key": f"source-{order}",
                "source_order": order,
                "data_path": data_path,
            },
        }
    )


def _task(tmp_path, *episodes, uri=None):
    uri = uri or tmp_path.as_uri()
    return DatasetAggregateTask(
        DatasetManifest("lerobot_v21", uri, uri + "/meta/episodes.jsonl"), episodes
    )


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _report(stage, task):
    pytest.importorskip("scipy")
    return _thaw(stage.process(task).operator_results["trajectory_clustering"])


def _files(report, store=None):
    return {item["name"]: read_operator_file(item, store) for item in report["artifacts"]}


def _matrix(report, store=None):
    files = _files(report, store)
    return np.load(
        io.BytesIO(files[report["tasks"][0]["task_key"] + "/distance_matrix.npz"]),
        allow_pickle=False,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_by": "action_tag"},
        {"representation": "guess"},
        {"side": "single"},
        {"rotation_mode": "rot6d"},
        {"euler_order": "xxx"},
        {"euler_order": "xy"},
        {"arms": {}},
        {"arms": {"left": _refs()}},
        {"arms": {"right": _refs(), "left": _refs()}},
        {"arms": {"right": {**_refs(), "joint_ref": {"field": "action", "start": 0, "end": 1}}}},
        {"arms": {"right": _refs(rotation_width=3)}},
        {"arms": {"right": {**_refs(), "position_ref": {"field": "action", "start": 0, "end": 2}}}},
        {"rotation_mode": "euler", "arms": {"right": _refs()}},
        {"representation": "joint"},
        {"cluster_method": "spectral"},
        {"linkage_method": "centroid"},
        {"n_jobs": 0},
        {"n_jobs": True},
        {"n_jobs": 1.5},
        {"n_clusters": -1},
        {"n_clusters": True},
        {"n_clusters": None},
        {"max_depth": -1},
        {"max_depth": True},
        {"min_cluster_size": 0},
        {"window": -1},
        {"window": True},
        {"normalize": 1},
        {"recursive": 1},
        {"visualization": 1},
        {"w_pos": -1},
        {"w_rot": float("nan")},
        {"w_grip": True},
        {"min_rel_gap": float("inf")},
    ],
)
def test_constructor_rejects_invalid_configuration(kwargs):
    with pytest.raises(ConfigurationError):
        _stage(**kwargs)


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"field": "action", "start": 0, "end": 1, "other": 1},
        {"field": " ", "start": 0, "end": 1},
        {"field": 1, "start": 0, "end": 1},
        {"field": "action", "start": True, "end": 2},
        {"field": "action", "start": 0, "end": True},
        {"field": "action", "start": 0, "end": 0},
        {"field": "action", "start": -1, "end": 2},
        {"field": "action", "start": 0.0, "end": 2},
        None,
    ],
)
def test_field_refs_reject_invalid_half_open_slices(raw):
    with pytest.raises(ConfigurationError):
        TrajectoryFieldRef.from_raw(raw, name="right.position_ref")


def test_field_ref_select_is_half_open_and_checks_source_width():
    ref = TrajectoryFieldRef.from_raw({"field": "action", "start": 1, "end": 3}, name="joint_ref")
    np.testing.assert_array_equal(ref.select(np.array([[0, 1, 2, 3]])), [[1, 2]])
    with pytest.raises(DataInvariantError):
        ref.select(np.zeros((2, 2)))
    with pytest.raises(DataInvariantError):
        ref.select(np.zeros(4))


@pytest.mark.parametrize(
    "mode,width,rotations,want",
    [
        ("quaternion", 4, [[0, 0, 0, 0.25], [0, 0, 0, 2]], 10 + 2 * math.pi / 3),
        ("euler", 3, [[0, 0, 0], [math.pi / 2, 0, 0]], 10 + math.pi / 2),
        ("axis_angle", 3, [[0, 0, 0], [math.pi / 2, 0, 0]], 10 + math.pi / 2),
    ],
)
def test_eef_uses_distinct_mapped_source_columns_and_exact_required_projection(
    tmp_path, monkeypatch, mode, width, rotations, want
):
    refs = {
        "position_ref": {"field": "position", "start": 1, "end": 4},
        "rotation_ref": {"field": "rotation", "start": 0, "end": width},
        "gripper_ref": {"field": "grip", "start": 0, "end": 2},
    }
    mapping = {"raw.p": "position", "raw.r": "rotation", "raw.g": "grip"}
    episodes = tuple(
        _episode(
            tmp_path,
            i,
            columns={
                "raw.p": [[999, i * 3, i * 4, 0]],
                "raw.r": [rotations[i]],
                "raw.g": [[i * 6, i * 8]],
                "unused": ["not trajectory data"],
            },
            mapping=mapping,
        )
        for i in [0, 1]
    )
    read_table = pq.read_table
    projections = []

    def projected(path, *, columns, **kwargs):
        projections.append(columns)
        return read_table(path, columns=columns, **kwargs)

    monkeypatch.setattr(pq, "read_table", projected)
    report = _report(_stage(arms={"right": refs}, rotation_mode=mode), _task(tmp_path, *episodes))
    np.testing.assert_allclose(_matrix(report)["distance_matrix"], [[0, want], [want, 0]])
    assert projections == [["raw.g", "raw.p", "raw.r"]] * 2


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("normalize,want", [(True, 6.0), (False, 12.0)])
def test_joint_distance_uses_position_weight_and_no_rotation(tmp_path, side, normalize, want):
    refs = {
        "joint_ref": {"field": "joints", "start": 0, "end": 2},
        "gripper_ref": {"field": "gripper", "start": 0, "end": 1},
    }
    episodes = tuple(
        _episode(tmp_path, i, columns={"joints": [[i * 3, i * 4]] * 2, "gripper": [[i * 2]] * 2})
        for i in [0, 1]
    )
    report = _report(
        _stage(representation="joint", side=side, arms={side: refs}, normalize=normalize, window=0),
        _task(tmp_path, *episodes),
    )
    np.testing.assert_allclose(_matrix(report)["distance_matrix"], [[0, want], [want, 0]])


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_both_intersects_episode_sets_before_pair_matrices_and_preserves_source_order(
    tmp_path, n_jobs
):
    episodes = tuple(
        _episode(tmp_path, i, columns={"left": [_row(i * 2)], "right": [_row(i * 3)]})
        for i in [7, 2, 4]
    )
    missing = _episode(tmp_path, 3, columns={"left": [_row(300)]})
    report = _report(
        _stage(side="both", arms={side: _refs(side) for side in ["left", "right"]}, n_jobs=n_jobs),
        _task(tmp_path, *episodes, missing),
    )
    matrix = _matrix(report)
    np.testing.assert_array_equal(matrix["episode_ids"], [2, 4, 7])
    np.testing.assert_allclose(matrix["distance_matrix"], [[0, 10, 25], [10, 0, 15], [25, 15, 0]])
    assert report["diagnostics"][0]["episode_uid"] == "uid-3"
    assert "right" in report["diagnostics"][0]["reason"]


def test_parallel_pair_results_are_placed_by_index_not_completion_order(tmp_path, monkeypatch):
    from recipe.govern.stages.aggregates import trajectory_clustering as module

    class Future:
        def __init__(self, result):
            self.value = result

        def result(self):
            return self.value

    class ReversePool:
        def __init__(self, *, max_workers):
            assert max_workers == 3

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            return Future(function(*args))

    monkeypatch.setattr(module, "ProcessPoolExecutor", ReversePool)
    monkeypatch.setattr(module, "as_completed", lambda futures: reversed(futures))
    report = _report(_stage(n_jobs=3), _task(tmp_path, *[_episode(tmp_path, i) for i in [1, 4, 9]]))
    np.testing.assert_allclose(
        _matrix(report)["distance_matrix"], [[0, 3, 8], [3, 0, 5], [8, 5, 0]]
    )


@pytest.mark.parametrize(
    "invalid",
    ["empty", "nan", "ragged", "scalar", "short", "missing", "unreadable", "ambiguous", "path"],
)
def test_unreadable_or_invalid_trajectory_is_reported_while_valid_group_continues(
    tmp_path, invalid
):
    columns = {
        "empty": {"action": []},
        "nan": {"action": [_row(float("nan"))]},
        "ragged": {"action": [_row(), [0]]},
        "scalar": {"action": [1, 2]},
        "short": {"action": [[0, 0]]},
        "missing": {"other": [_row()]},
    }.get(invalid, {"action": [_row()]})
    record = _episode(tmp_path, 9, columns=columns)
    if invalid == "unreadable":
        (tmp_path / record.source_ref.data_path).write_bytes(b"not parquet")
    if invalid == "ambiguous":
        record = replace(record, source_to_episode_fields={"a": "action", "b": "action"})
    if invalid == "path":
        record = replace(
            record, source_ref=replace(record.source_ref, data_path="../escape.parquet")
        )
    report = _report(
        _stage(), _task(tmp_path, _episode(tmp_path, 0), _episode(tmp_path, 1), record)
    )
    assert report["tasks"][0]["episode_count"] == 2
    assert report["diagnostics"][0]["episode_uid"] == "uid-9"
    assert report["diagnostics"][0]["reason"]


def test_exact_task_groups_skips_zero_and_singleton_and_uses_collision_safe_keys(tmp_path):
    episodes = [
        _episode(tmp_path, 1, description="取"),
        _episode(tmp_path, 2, description="取"),
        _episode(tmp_path, 3, description="放"),
        _episode(tmp_path, 4, description="放"),
        _episode(tmp_path, 5, description="取 "),
        _episode(tmp_path, 6, description="broken", columns={"other": [1]}),
        _episode(tmp_path, 7, description=None),
    ]
    report = _report(_stage(), _task(tmp_path, *episodes))
    assert report["task_count"] == 2
    assert {item["task_key"] for item in report["tasks"]} == {
        "task-" + hashlib.sha256(text.encode()).hexdigest()[:10] for text in ["取", "放"]
    }
    assert {
        (item["task_description"], item["episode_count"]) for item in report["skipped_groups"]
    } == {("broken", 0), ("取 ", 1)}
    assert any(item["episode_uid"] == "uid-7" for item in report["diagnostics"])


@pytest.mark.parametrize("count", [0, 1])
def test_all_groups_skipped_fails_with_dataset_context(tmp_path, count):
    pytest.importorskip("scipy")
    with pytest.raises(DataInvariantError, match="no valid.*" + tmp_path.name):
        _stage().process(_task(tmp_path, *[_episode(tmp_path, i) for i in range(count)]))


@pytest.mark.parametrize("remote", [False, True])
def test_immutable_artifacts_include_matrix_mapping_and_strict_json(tmp_path, remote):
    store = (
        OssArtifactStore("oss://trajectory-test/artifacts", transport=FakeOssTransport())
        if remote
        else PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    )
    task = _task(
        tmp_path, *[_episode(tmp_path, i, columns={"action": [_row()]}) for i in [0, 2, 4, 6, 8]]
    )
    stage = _stage(artifact_store_factory=lambda: store, n_clusters=0)
    report = _report(stage, task)
    assert report == _report(stage, task)
    assert all(set(item) == {"name", "artifact_ref"} for item in report["artifacts"])
    files = _files(report, store)
    key = report["tasks"][0]["task_key"]
    assert set(files) == {
        "task_per_episode.json",
        *[
            f"{key}/{name}"
            for name in ["distance_matrix.npz", "distance_matrix.json", "cluster_results.json"]
        ],
    }
    matrix = _matrix(report, store)
    assert matrix["episode_uids"].tolist() == ["uid-0", "uid-2", "uid-4", "uid-6", "uid-8"]
    for name, data in files.items():
        if name.endswith(".json"):
            json.loads(data, parse_constant=lambda value: pytest.fail(f"non-finite JSON {value}"))
    distances = json.loads(files[f"{key}/distance_matrix.json"])
    assert distances["episode_ids"] == [0, 2, 4, 6, 8]
    assert distances["distance_matrix"] == [[0] * 5] * 5
    clusters = json.loads(files[f"{key}/cluster_results.json"])
    assert clusters["n_clusters"] == 2
    assert clusters["auto_k_info"]["confidence_ratio"] is None
    assert clusters["cluster_representation"] == {"1": {"source_order": 6, "episode_uid": "uid-6"}}
    assert report["tasks"][0]["representatives"] == clusters["cluster_representation"]
    assert all("distance_matrix" not in item for item in report["tasks"])
    manifest = json.loads(files["task_per_episode.json"])
    assert manifest["episodes"][0] == {
        "source_order": 0,
        "episode_uid": "uid-0",
        "task_description": "pick",
        "task_key": key,
    }


def test_fake_oss_reads_exact_source_keys_and_matches_local_results(tmp_path):
    uri = "oss://trajectory-test/dataset"
    transport = FakeOssTransport()
    source = OssArtifactStore(uri, transport=transport)
    records = [_episode(tmp_path, i, uri=uri) for i in [4, 2]]
    for record in records:
        transport.put_bytes(
            bucket="trajectory-test",
            key="dataset/" + record.source_ref.data_path,
            payload=(tmp_path / record.source_ref.data_path).read_bytes(),
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
    remote = _report(
        _stage(source_stores_factory=lambda: StoreSet({"source": source})),
        _task(tmp_path, *records, uri=uri),
    )
    local = _report(
        _stage(),
        _task(
            tmp_path,
            *[
                replace(
                    record, source_ref=replace(record.source_ref, dataset_uri=tmp_path.as_uri())
                )
                for record in records
            ],
        ),
    )
    np.testing.assert_array_equal(
        _matrix(remote)["distance_matrix"], _matrix(local)["distance_matrix"]
    )


def test_large_artifacts_require_injected_store(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    from recipe.common.media import _artifacts

    monkeypatch.setattr(_artifacts, "_INLINE_LIMIT", 1)
    with pytest.raises(ConfigurationError, match="artifact_store_factory"):
        _stage().process(_task(tmp_path, _episode(tmp_path, 0), _episode(tmp_path, 1)))


def test_core_value_error_has_framework_type_and_task_context(tmp_path):
    pytest.importorskip("scipy")
    with pytest.raises(DataInvariantError, match="trajectory_clustering.*pick.*n_clusters"):
        _stage(n_clusters=3).process(_task(tmp_path, _episode(tmp_path, 0), _episode(tmp_path, 1)))


@pytest.mark.parametrize("option", [{"visualization": True}, {"linkage_method": "ward"}])
def test_requested_optional_dependencies_fail_during_setup_with_extra_name(monkeypatch, option):
    from recipe.govern.stages.aggregates import trajectory_clustering as module

    original = module.import_module

    def without_diversity(name, *args, **kwargs):
        if name.split(".")[0] in {"matplotlib", "seaborn", "sklearn"}:
            raise ImportError("optional dependency unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(module, "import_module", without_diversity)
    with pytest.raises(ConfigurationError, match="diversity"):
        stage = _stage(**option)
        stage.setup()


@pytest.mark.parametrize(
    "recursive,method,expected",
    [
        (False, "hierarchical", {"distance_heatmap.png", "dendrogram.png", "mds_embedding.png"}),
        (True, "both", {"distance_heatmap.png", "mds_embedding.png"}),
        (False, "kmedoids", {"distance_heatmap.png", "mds_embedding.png"}),
    ],
)
def test_visualization_dispatch_publishes_available_plots_without_changing_numeric_artifacts(
    tmp_path, monkeypatch, recursive, method, expected
):
    from recipe.govern.stages.aggregates import trajectory_clustering as module

    def plot(data, episode_ids, labels_or_count, output_path):
        assert episode_ids == [0, 1, 2]
        assert len(data)
        output_path.write_bytes(b"plot payload")

    monkeypatch.setattr(module, "_load_diversity", lambda **kwargs: None)
    for name in ["plot_distance_heatmap", "plot_dendrogram", "plot_mds_embedding"]:
        monkeypatch.setattr(module, name, plot)
    task = _task(tmp_path, *[_episode(tmp_path, i) for i in range(3)])
    options = {"recursive": recursive, "cluster_method": method}
    plain = _files(_report(_stage(**options), task))
    drawn = _files(_report(_stage(**options, visualization=True), task))
    assert {Path(name).name for name in drawn if name.endswith(".png")} == expected
    assert all(drawn[name] == data for name, data in plain.items())


@pytest.mark.parametrize(
    "recursive,method,expected",
    [
        (False, "hierarchical", {"distance_heatmap.png", "dendrogram.png", "mds_embedding.png"}),
        (True, "both", {"distance_heatmap.png", "mds_embedding.png"}),
        (False, "kmedoids", {"distance_heatmap.png", "mds_embedding.png"}),
    ],
)
@pytest.mark.filterwarnings("ignore:The default value of `init`:FutureWarning")
@pytest.mark.filterwarnings("ignore:The parameter `dissimilarity`:FutureWarning")
def test_optional_plots_preserve_numerical_reports_and_close_figures(
    tmp_path, recursive, method, expected
):
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("seaborn")
    pytest.importorskip("sklearn")
    task = _task(tmp_path, *[_episode(tmp_path, i) for i in range(3)])
    options = {"recursive": recursive, "cluster_method": method}
    plain = _files(_report(_stage(**options), task))
    figures_before = plt.get_fignums()
    drawn = _files(_report(_stage(**options, visualization=True), task))
    assert {Path(name).name for name in drawn if name.endswith(".png")} == expected
    assert all(drawn[name] == data for name, data in plain.items())
    assert all(data.startswith(b"\x89PNG") for name, data in drawn.items() if name.endswith(".png"))
    assert plt.get_fignums() == figures_before
