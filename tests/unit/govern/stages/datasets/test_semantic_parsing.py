from __future__ import annotations

import json
import logging
import shutil
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import numpy as np
import pytest

from recipe.common.core import (
    DataInvariantError,
    DatasetManifest,
    DatasetTask,
    FailedTask,
    FailurePolicy,
)
from recipe.common.storage import ArtifactRef, StorageError, StorageNotFoundError
from recipe.executor.ray_data import create_stage_actor, is_actor_stage
from recipe.govern.stages.datasets import DatasetSemanticParsingStage, semantic_parsing
from recipe.govern.stages.datasets.semantic_parsing import LLMPermanentError, OpenAIChatClient

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
TEST_BASE_URL = "https://llm.example/v1"


def test_validated_llm_schema_is_published_before_process_returns(tmp_path: Path) -> None:
    from tests.unit.govern.governance.test_semantic_schema_publication import schema_publisher

    publisher, manifest, store = schema_publisher(tmp_path)
    source = Path(manifest.dataset_uri.removeprefix("file://"))
    write_dataset(source)
    client = FakeClient(
        json.dumps(
            semantic_mapping(
                action=[{"col_name": "action", "col_idx": 2, "shape": [1], "col_arr_idx": [0, 1]}]
            )
        )
    )
    stage = stage_with_client(client)
    stage.bind_schema_publisher(publisher)
    result = stage.process(dataset_task(source))
    ref = ArtifactRef.from_dict(result.operator_results["dataset_semantic_schema"])
    with store.open_reader(ref.location) as stream:
        saved = json.load(stream)
    assert saved == result.operator_results["dataset_semantic_parsing"]
    assert saved["arm_joint"][0]["action"][0]["data"][0]["col_idx"] == 0
    assert not (source / "meta/schema.json").exists()


@pytest.mark.parametrize("failure_mode", ["skip", "terminate"])
def test_invalid_llm_schema_is_never_published(tmp_path: Path, failure_mode: str) -> None:
    from tests.unit.govern.governance.test_semantic_schema_publication import schema_publisher

    publisher, manifest, _ = schema_publisher(tmp_path)
    source = Path(manifest.dataset_uri.removeprefix("file://"))
    write_dataset(source)
    stage = stage_with_client(FakeClient("{}"), on_validation_failure=failure_mode)
    stage.bind_schema_publisher(publisher)
    if failure_mode == "terminate":
        with pytest.raises(DataInvariantError):
            stage.process(dataset_task(source))
    else:
        result = stage.process(dataset_task(source))
        assert "dataset_semantic_schema" not in result.operator_results
    assert not list((tmp_path / "output").rglob("schema.json"))


def test_schema_upload_failure_propagates_without_llm_retry(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    client = FakeClient(json.dumps(semantic_mapping()))
    stage = stage_with_client(client)

    def fail_upload(_manifest: DatasetManifest, _mapping: object) -> ArtifactRef:
        raise StorageError("schema upload unavailable")

    stage.bind_schema_publisher(fail_upload)
    with pytest.raises(StorageError, match="schema upload unavailable"):
        stage.process(dataset_task(tmp_path))
    assert len(client.calls) == 1


def test_reader_serialization_omits_driver_schema_publisher(tmp_path: Path) -> None:
    from ray import cloudpickle
    from tests.unit.govern.governance.test_semantic_schema_publication import schema_publisher

    from recipe.govern.stages.readers import LeRobotReader

    publisher, _, _ = schema_publisher(tmp_path)
    stage = stage_with_client(FakeClient(json.dumps(semantic_mapping())))
    stage.bind_schema_publisher(publisher)
    reader = LeRobotReader([tmp_path], dataset_stages=(stage,))
    worker_reader = cloudpickle.loads(cloudpickle.dumps(reader))
    assert worker_reader.dataset_stages[0]._schema_publisher is None
    assert stage._schema_publisher is publisher


def write_dataset(
    root: Path,
    *,
    video_keys: tuple[str, ...] = ("observation.images.cam",),
) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 1,
        "total_frames": 3,
        "total_tasks": 1,
        "total_videos": len(video_keys),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": {
            "action": {"dtype": "float32", "shape": [1]},
            "observation.state": {"dtype": "float32", "shape": [2]},
            **{key: {"dtype": "video", "shape": [8, 8, 3]} for key in video_keys},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        f"{json.dumps({'episode_index': 0, 'tasks': ['pick'], 'length': 3})}\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'pick'})}\n",
        encoding="utf-8",
    )
    data_path = root / "data/chunk-000/episode_000000.parquet"
    data_path.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": [[0.1], [0.2], [0.3]],
                "observation.state": [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
                "observation.matrix": [
                    [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
                    [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]],
                    [[12.0, 13.0, 14.0], [15.0, 16.0, 17.0]],
                ],
                "frame_index": [0, 1, 2],
            }
        ),
        data_path,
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


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
        self.calls.append({"messages": messages, **parameters})
        return self.response


def semantic_mapping(
    *,
    action: list[dict[str, Any]] | None = None,
    observation: list[dict[str, Any]] | None = None,
    video_keys: tuple[str, ...] = ("observation.images.cam",),
) -> dict[str, Any]:
    return {
        "ee_pose": [],
        "gripper": [],
        "hands": [],
        "arm_joint": [
            {
                "action": [{"pair_id": "arm", "data": action}] if action else [],
                "observation": [{"pair_id": "arm", "data": observation}] if observation else [],
            }
        ],
        "head": {},
        "waist": {},
        "mobile_base": {},
        "mano": [],
        "others": [],
        "main_video_view": [
            {
                "key_name": key,
                "side": "front",
                "type": "image",
                "distort": "common",
                "camera_extrinsics": None,
                "camera_intrinsics": None,
                "undistorted_from": None,
            }
            for key in video_keys
        ],
        "wrist_video_view": [],
        "other_video_view": [],
    }


def test_semantic_v3_pair_group_uses_column_name_over_stale_index(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(
        action=[{"col_name": "action", "col_idx": 2, "shape": [1], "col_arr_idx": [0, 1]}]
    )
    parsed = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))
    group = parsed.operator_results["dataset_semantic_parsing"]["arm_joint"][0]["action"][0]
    assert group["pair_id"] == "arm"
    assert group["data"][0]["col_idx"] == 0


def test_semantic_parser_materializes_remote_sample_on_demand(tmp_path: Path) -> None:
    source = tmp_path / "source"
    mirror = tmp_path / "mirror"
    write_dataset(source)
    shutil.copytree(source / "meta", mirror / "meta")
    dataset_uri = "oss://example/dataset"
    task = DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        )
    )
    fetched: list[str] = []

    def materialize(uri: str, key: str) -> Path:
        assert uri == dataset_uri
        fetched.append(key)
        target = mirror / key
        origin = source / key
        if not origin.is_file():
            raise StorageNotFoundError(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
        return target

    client = FakeClient(json.dumps(semantic_mapping()))
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        dataset_root_resolver=lambda uri: mirror,
        dataset_artifact_loader=materialize,
        _client_factory=lambda **_: client,
    )
    stage.setup()
    result = stage.process(task)
    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping()
    assert "data/chunk-000/episode_000000.parquet" in fetched


def test_semantic_parser_fetches_remote_schema_before_llm(tmp_path: Path) -> None:
    source = tmp_path / "source"
    mirror = tmp_path / "mirror"
    write_dataset(source)
    schema = semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])
    (source / "meta/schema.json").write_text(json.dumps(schema), encoding="utf-8")
    shutil.copytree(source / "meta", mirror / "meta", ignore=shutil.ignore_patterns("schema.json"))
    dataset_uri = "oss://example/dataset"
    task = DatasetTask(
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
        )
    )
    fetched: list[str] = []

    def materialize(uri: str, key: str) -> Path:
        assert uri == dataset_uri
        fetched.append(key)
        target = mirror / key
        if not (source / key).is_file():
            raise StorageNotFoundError(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / key, target)
        return target

    client = FakeClient(json.dumps(semantic_mapping()))
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        dataset_root_resolver=lambda uri: mirror,
        dataset_artifact_loader=materialize,
        _client_factory=lambda **_: client,
    )
    stage.setup()
    result = stage.process(task)

    schema["arm_joint"][0]["action"][0]["data"][0]["col_name"] = "action"
    assert result.operator_results["dataset_semantic_parsing"] == schema
    assert "dataset_semantic_parsing_status" not in result.operator_results
    assert fetched[:2] == ["meta/schema.json", "data/chunk-000/episode_000000.parquet"]
    assert client.calls == []


def test_semantic_parser_refreshes_existing_remote_schema(tmp_path: Path) -> None:
    source = tmp_path / "source"
    mirror = tmp_path / "mirror"
    write_dataset(source)
    schema = semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])
    (source / "meta/schema.json").write_text(json.dumps(schema), encoding="utf-8")
    shutil.copytree(source / "meta", mirror / "meta")
    (mirror / "meta/schema.json").write_text('{"stale": true}', encoding="utf-8")
    dataset_uri = "oss://example/dataset"
    task = DatasetTask(
        DatasetManifest("lerobot_v21", dataset_uri, f"{dataset_uri}/meta/episodes.jsonl")
    )
    fetched: list[str] = []

    def materialize(uri: str, key: str) -> Path:
        assert uri == dataset_uri
        fetched.append(key)
        target = mirror / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / key, target)
        return target

    client = FakeClient(json.dumps(semantic_mapping()))
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        dataset_root_resolver=lambda uri: mirror,
        dataset_artifact_loader=materialize,
        _client_factory=lambda **_: client,
    )
    stage.setup()
    parsed = stage.process(task)

    assert (
        parsed.operator_results["dataset_semantic_parsing"]["arm_joint"][0]["action"][0]["data"][0][
            "col_name"
        ]
        == "action"
    )
    assert fetched == ["meta/schema.json", "data/chunk-000/episode_000000.parquet"]
    assert client.calls == []


def test_semantic_parser_refreshes_existing_remote_sample(tmp_path: Path) -> None:
    source = tmp_path / "source"
    mirror = tmp_path / "mirror"
    write_dataset(source)
    shutil.copytree(source / "meta", mirror / "meta")
    stale_path = mirror / "data/chunk-000/episode_000000.parquet"
    stale_path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"stale_action": [[0.1], [0.2], [0.3]]}), stale_path)
    dataset_uri = "oss://example/dataset"
    task = DatasetTask(
        DatasetManifest("lerobot_v21", dataset_uri, f"{dataset_uri}/meta/episodes.jsonl")
    )
    fetched: list[str] = []

    def materialize(uri: str, key: str) -> Path:
        assert uri == dataset_uri
        fetched.append(key)
        target = mirror / key
        if not (source / key).is_file():
            raise StorageNotFoundError(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / key, target)
        return target

    client = FakeClient(
        json.dumps(semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}]))
    )
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        dataset_root_resolver=lambda uri: mirror,
        dataset_artifact_loader=materialize,
        _client_factory=lambda **_: client,
    )
    stage.setup()
    parsed = stage.process(task)

    assert (
        parsed.operator_results["dataset_semantic_parsing"]["arm_joint"][0]["action"][0]["data"][0][
            "col_name"
        ]
        == "action"
    )
    assert "data/chunk-000/episode_000000.parquet" in fetched


def test_semantic_parser_accepts_pinhole_intrinsics_from_local_schema(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    schema = semantic_mapping()
    schema["main_video_view"][0]["camera_intrinsics"] = {
        "type": "pinhole",
        "observation": {"data": []},
    }
    (tmp_path / "meta/schema.json").write_text(json.dumps(schema), encoding="utf-8")
    client = FakeClient(json.dumps(semantic_mapping()))

    result = stage_with_client(client).process(dataset_task(tmp_path))

    assert result.operator_results["dataset_semantic_parsing"] == schema
    assert client.calls == []


def test_semantic_v3_allows_null_pair_id_for_unpaired_data(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])
    mapping["arm_joint"][0]["action"][0]["pair_id"] = None
    parsed = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))
    assert (
        parsed.operator_results["dataset_semantic_parsing"]["arm_joint"][0]["action"][0]["data"][0][
            "col_name"
        ]
        == "action"
    )


def test_semantic_parser_normalizes_single_element_index_in_array(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(observation=[{"col_idx": 1, "col_arr_idx": 1}])
    parsed = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))
    entry = parsed.operator_results["dataset_semantic_parsing"]["arm_joint"][0]["observation"][0][
        "data"
    ][0]
    assert entry["shape"] == [2]
    assert entry["col_arr_idx"] == [1, 2]


def test_semantic_prompt_camera_extrinsics_live_on_each_video_view(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["main_video_view"][0]["camera_extrinsics"] = {
        "rotation_type": "euler",
        "rotation_order": "xyz",
        "rotation_confidence": "high",
        "observation": {
            "data": [
                {
                    "col_idx": 2,
                    "shape": [2, 3],
                    "col_arr_idx": [[0, 1], [0, 3]],
                }
            ]
        },
    }
    parsed = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))
    view = parsed.operator_results["dataset_semantic_parsing"]["main_video_view"][0]
    assert view["camera_extrinsics"]["observation"]["data"][0]["col_name"] == "observation.matrix"
    assert "main_camera_extrinsics" not in parsed.operator_results["dataset_semantic_parsing"]


def test_semantic_v3_rejects_pair_id_reused_across_groups(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    entry = {"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}
    mapping = semantic_mapping(action=[entry])
    mapping["gripper"] = [{"action": [{"pair_id": "arm", "data": [entry]}]}]
    with pytest.raises(DataInvariantError, match="pair_id must be globally unique"):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


def test_semantic_v3_orders_dual_arm_groups_left_to_right(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["arm_joint"] = [
        {
            "side": side,
            "action": [
                {
                    "pair_id": side,
                    "data": [{"col_idx": 1, "shape": [2], "col_arr_idx": [index, index + 1]}],
                }
            ],
        }
        for index, side in enumerate(("right", "left"))
    ]
    parsed = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))
    assert [
        group["side"] for group in parsed.operator_results["dataset_semantic_parsing"]["arm_joint"]
    ] == ["left", "right"]


def stage_with_client(
    client: FakeClient,
    *,
    stats_max_rows: int = 2048,
    extra: str = "",
    user_prompt_template: str | None = None,
    max_validation_attempts: int = 3,
    on_validation_failure: str = "terminate",
) -> DatasetSemanticParsingStage:
    def factory(**_: object) -> FakeClient:
        return client

    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        system_prompt="classify parquet columns",
        user_prompt_template=user_prompt_template
        or (
            "${dataset.meta}\n---SAMPLE---\n${dataset.sample}\n---STAT---\n"
            "${dataset.stat}\n---VIDEOS---\n${dataset.video_keys}\n${sys.imageList}\n"
            "---EXTRA---\n${dataset.extra}"
        ),
        stats_max_rows=stats_max_rows,
        extra=extra,
        max_validation_attempts=max_validation_attempts,
        on_validation_failure=on_validation_failure,
        _client_factory=factory,
    )
    stage.setup()
    return stage


class FlakyClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
        self.calls.append({"messages": messages, **parameters})
        return self.responses.pop(0)


@pytest.mark.parametrize("empty_object_group", [None, []])
def test_semantic_parser_prefers_valid_dataset_schema_before_llm_and_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    empty_object_group: Any,
) -> None:
    write_dataset(tmp_path)
    schema = semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])
    for field in ("head", "waist", "mobile_base"):
        schema[field] = deepcopy(empty_object_group)
    source_payload = json.dumps(schema).encode("utf-8")
    (tmp_path / "meta/schema.json").write_bytes(source_payload)
    client = FakeClient(json.dumps(semantic_mapping()))
    factory_calls: list[None] = []
    video_calls: list[None] = []

    def factory(**_: object) -> FakeClient:
        factory_calls.append(None)
        return client

    monkeypatch.setattr(
        semantic_parsing,
        "_sample_video_frames",
        lambda *_args, **_kwargs: video_calls.append(None) or (),
    )
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        _client_factory=factory,
    )
    stage.setup()

    def unexpected_publication(_manifest: DatasetManifest, _mapping: object) -> ArtifactRef:
        raise AssertionError("valid source schema must not be republished")

    stage.bind_schema_publisher(unexpected_publication)
    result = stage.process(dataset_task(tmp_path))

    parsed = result.operator_results["dataset_semantic_parsing"]
    assert factory_calls == []
    assert client.calls == []
    assert video_calls == []
    assert {field: parsed[field] for field in ("head", "waist", "mobile_base")} == {
        "head": {},
        "waist": {},
        "mobile_base": {},
    }
    assert (tmp_path / "meta/schema.json").read_bytes() == source_payload
    assert parsed["arm_joint"][0]["action"][0]["data"][0]["col_name"] == "action"


@pytest.mark.parametrize("schema", [None, "{", "[]", "{}", b"\xff"])
def test_semantic_parser_falls_back_to_llm_for_unusable_dataset_schema(
    tmp_path: Path,
    schema: str | bytes | None,
) -> None:
    write_dataset(tmp_path)
    if isinstance(schema, str):
        (tmp_path / "meta/schema.json").write_text(schema, encoding="utf-8")
    elif schema is not None:
        (tmp_path / "meta/schema.json").write_bytes(schema)
    client = FakeClient(json.dumps(semantic_mapping()))

    result = stage_with_client(client).process(dataset_task(tmp_path))

    assert len(client.calls) == 1
    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping()


@pytest.mark.parametrize("field", ["head", "waist", "mobile_base"])
def test_source_schema_does_not_discard_nonempty_object_group_lists(
    tmp_path: Path, field: str
) -> None:
    write_dataset(tmp_path)
    schema = semantic_mapping()
    schema[field] = [{"observation": []}]
    source_payload = json.dumps(schema).encode("utf-8")
    (tmp_path / "meta/schema.json").write_bytes(source_payload)
    client = FakeClient(json.dumps(semantic_mapping()))
    stage_with_client(client).process(dataset_task(tmp_path))
    assert len(client.calls) == 1
    assert (tmp_path / "meta/schema.json").read_bytes() == source_payload


@pytest.mark.parametrize("use_source_schema", [True, False])
def test_semantic_others_accepts_unknown_side(tmp_path: Path, use_source_schema: bool) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["others"] = [{"side": "unknown", "observation": []}]
    if use_source_schema:
        (tmp_path / "meta/schema.json").write_text(json.dumps(mapping), encoding="utf-8")
    client = FakeClient(json.dumps(semantic_mapping() if use_source_schema else mapping))
    stage = stage_with_client(client, on_validation_failure="terminate")

    parsed = stage.process(dataset_task(tmp_path)).operator_results["dataset_semantic_parsing"]

    assert parsed["others"] == [{"side": "unknown", "observation": []}]
    assert len(client.calls) == (0 if use_source_schema else 1)


@pytest.mark.parametrize(
    ("column_type", "uses_source_schema"),
    [(pa.float64(), True), (pa.null(), False), (pa.list_(pa.float64()), False)],
)
def test_semantics_of_an_all_null_parquet_column(
    tmp_path: Path, column_type: Any, uses_source_schema: bool
) -> None:
    write_dataset(tmp_path)
    data_path = tmp_path / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(data_path).append_column("confidence", pa.nulls(3, type=column_type))
    pq.write_table(table, data_path)
    mapping = semantic_mapping()
    mapping["others"] = [
        {
            "observation": [
                {
                    "pair_id": None,
                    "data": [{"col_name": "confidence", "shape": [1], "col_arr_idx": 0}],
                }
            ]
        }
    ]
    (tmp_path / "meta/schema.json").write_text(json.dumps(mapping), encoding="utf-8")
    client = FakeClient(json.dumps(semantic_mapping()))
    stage = stage_with_client(client)

    parsed = stage.process(dataset_task(tmp_path)).operator_results["dataset_semantic_parsing"]

    if uses_source_schema:
        assert not client.calls
        assert parsed["others"][0]["observation"][0]["data"][0]["shape"] == [1]
    else:
        assert parsed["others"] == []
        assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("is_ego", "action", "uses_source"),
    [
        (True, [], True),
        (False, [], False),
        (True, [{"pair_id": None, "data": []}], False),
        (True, None, False),
    ],
)
def test_source_mano_empty_action_compatibility(
    tmp_path: Path, is_ego: bool, action: object, uses_source: bool
) -> None:
    write_dataset(tmp_path)
    schema = semantic_mapping()
    observation = [{"pair_id": None, "data": []}]
    schema["mano"] = [{"side": "left", "observation": observation, "action": action}]
    source = tmp_path / "meta/schema.json"
    payload = json.dumps(schema).encode("utf-8")
    source.write_bytes(payload)
    client = FakeClient(json.dumps(semantic_mapping()))
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        is_ego=is_ego,
        _client_factory=lambda **_: client,
    )
    stage.setup()

    result = stage.process(dataset_task(tmp_path)).operator_results["dataset_semantic_parsing"]

    assert result["mano"] == ([{"side": "left", "observation": observation}] if uses_source else [])
    assert len(client.calls) == (0 if uses_source else 1)
    assert source.read_bytes() == payload


def test_ego_mano_empty_action_is_rejected_in_model_output(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    response = semantic_mapping()
    response["mano"] = [{"side": "left", "observation": [], "action": []}]
    client = FakeClient(json.dumps(response))
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        is_ego=True,
        max_validation_attempts=1,
        on_validation_failure="terminate",
        _client_factory=lambda **_: client,
    )
    stage.setup()

    with pytest.raises(DataInvariantError, match="mano entries may contain observation only"):
        stage.process(dataset_task(tmp_path))


@pytest.mark.parametrize("field", ["head", "waist", "mobile_base"])
def test_empty_object_group_list_is_not_accepted_from_llm(tmp_path: Path, field: str) -> None:
    write_dataset(tmp_path)
    response = semantic_mapping()
    response[field] = []
    with pytest.raises(DataInvariantError, match="must be an object"):
        stage_with_client(FakeClient(json.dumps(response)), max_validation_attempts=1).process(
            dataset_task(tmp_path)
        )


def test_semantic_parser_does_not_use_parent_or_sibling_schema(tmp_path: Path) -> None:
    dataset_a = tmp_path / "dataset-a"
    dataset_b = tmp_path / "dataset-b"
    write_dataset(dataset_a)
    write_dataset(dataset_b)
    schema = json.dumps(
        semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])
    )
    (dataset_a / "meta/schema.json").write_text(schema, encoding="utf-8")
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/schema.json").write_text(schema, encoding="utf-8")
    client = FakeClient(json.dumps(semantic_mapping()))

    result = stage_with_client(client).process(dataset_task(dataset_b))

    assert len(client.calls) == 1
    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping()


def test_semantic_parser_retries_validation_failures_within_attempt_budget(
    tmp_path: Path,
) -> None:
    # The VLM can emit different contract violations across calls. Validation
    # failures consume the stage retry budget, then still fail explicitly.
    write_dataset(tmp_path)
    invalid = semantic_mapping(action=[{"col_idx": 1, "shape": [5], "col_arr_idx": [0, 2]}])
    client = FlakyClient([json.dumps(invalid), json.dumps(semantic_mapping())])

    result = stage_with_client(client).process(dataset_task(tmp_path))  # type: ignore[arg-type]

    assert len(client.calls) == 2
    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping()


def test_semantic_parser_keeps_only_latest_failed_response_on_retry(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    invalid = semantic_mapping(action=[{"col_idx": 1, "shape": [5], "col_arr_idx": [0, 2]}])
    client = FlakyClient([json.dumps(invalid)] * 2 + [json.dumps(semantic_mapping())])

    stage_with_client(client).process(dataset_task(tmp_path))  # type: ignore[arg-type]

    assert [len(call["messages"]) for call in client.calls] == [2, 4, 4]
    assert "完整数组形状" in client.calls[2]["messages"][-1]["content"]


def test_semantic_parser_gives_validation_error_to_llm_on_retry(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    invalid = semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])
    del invalid["arm_joint"][0]["action"][0]["pair_id"]
    valid = semantic_mapping(action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}])

    class CorrectionClient:
        def __init__(self) -> None:
            self.calls = 0
            self.retry_message = ""

        def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
            self.calls += 1
            if self.calls > 1:
                self.retry_message = messages[-1]["content"]
            if any(
                message["role"] == "user" and "pair_id is required" in message["content"]
                for message in messages[2:]
            ):
                return json.dumps(valid)
            return json.dumps(invalid)

    client = CorrectionClient()
    result = stage_with_client(client).process(dataset_task(tmp_path))  # type: ignore[arg-type]

    assert client.calls == 2
    assert "无法配对时填 null" in client.retry_message
    assert (
        result.operator_results["dataset_semantic_parsing"]["arm_joint"][0]["action"][0]["pair_id"]
        == "arm"
    )


def test_semantic_parser_exhausts_validation_attempts_and_records_skip(
    tmp_path: Path,
) -> None:
    write_dataset(tmp_path)
    invalid = semantic_mapping(action=[{"col_idx": 1, "shape": [5], "col_arr_idx": [0, 2]}])
    client = FlakyClient([json.dumps(invalid)] * 2)

    result = stage_with_client(
        client, max_validation_attempts=2, on_validation_failure="skip"
    ).process(  # type: ignore[arg-type]
        dataset_task(tmp_path)
    )

    assert len(client.calls) == 2
    assert "dataset_semantic_parsing" not in result.operator_results
    assert result.operator_results["dataset_semantic_parsing_status"] == {
        "success": False,
        "source": "llm",
        "attempts": 2,
        "error_type": "DataInvariantError",
        "error": (
            "LLM semantic shape does not match sampled column shape: "
            "column='observation.state' col_idx=1 supplied=[5] expected=[2]"
        ),
    }


def test_semantic_parser_does_not_retry_client_infrastructure_errors(tmp_path: Path) -> None:
    write_dataset(tmp_path)

    class BrokenClient:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, messages: list[dict[str, Any]], **parameters: object) -> str:
            self.calls += 1
            raise ConnectionError("dashscope unreachable")

    client = BrokenClient()
    with pytest.raises(ConnectionError, match="dashscope unreachable"):
        stage_with_client(client).process(dataset_task(tmp_path))  # type: ignore[arg-type]

    assert client.calls == 1


def test_semantic_parser_out_of_range_slice_reports_column_context(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(action=[{"col_idx": 1, "shape": [2], "col_arr_idx": [0, 5]}])
    with pytest.raises(
        DataInvariantError,
        match=r"column='observation\.state' col_idx=1 .*expected_shape=\[2\]",
    ):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


def test_semantic_parser_builds_ordered_multivideo_messages_with_full_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_keys = ("observation.images.left", "observation.images.right")
    write_dataset(tmp_path, video_keys=video_keys)
    monkeypatch.setattr(
        semantic_parsing,
        "_sample_video_frames",
        lambda *_args, **_kwargs: (
            semantic_parsing._VideoSample(
                video_key="observation.images.left",
                episode_index=0,
                frame_index=7,
                data_url="data:image/jpeg;base64,bGVmdA==",
            ),
            semantic_parsing._VideoSample(
                video_key="observation.images.right",
                episode_index=0,
                frame_index=None,
                data_url=None,
            ),
        ),
    )
    client = FakeClient(
        json.dumps(
            semantic_mapping(
                action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}],
                video_keys=video_keys,
            )
        )
    )

    result = stage_with_client(client, extra="extra context").process(dataset_task(tmp_path))

    call = client.calls[0]
    assert call["model"] == "qwen3.8-max"
    assert call["temperature"] == 0.1
    assert call["max_completion_tokens"] == 8192
    assert call["enable_thinking"] is False
    messages = call["messages"]
    assert messages[0] == {"role": "system", "content": "classify parquet columns"}
    content = messages[1]["content"]
    assert [item["type"] for item in content] == ["text", "image_url"]
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,bGVmdA=="},
    }
    assert "observation.images.left" in content[0]["text"]
    assert "observation.images.right" in content[0]["text"]
    assert "frame_index=7" in content[0]["text"]
    assert "无截图" in content[0]["text"]
    assert "extra context" in content[0]["text"]
    assert "${" not in content[0]["text"]
    meta_text, remainder = content[0]["text"].split("\n---SAMPLE---\n")
    sample_text, stat_text = remainder.split("\n---STAT---\n")
    meta = json.loads(meta_text)
    sample = json.loads(sample_text)
    stats = json.JSONDecoder().raw_decode(stat_text)[0]
    assert meta["total_episodes"] == 1
    assert [column["col_name"] for column in sample["columns"]] == [
        "action",
        "observation.state",
        "observation.matrix",
        "frame_index",
    ]
    assert sample["columns"][1] == {
        "col_idx": 1,
        "col_name": "observation.state",
        "dtype": "list<element: double>",
        "value": [1.0, 2.0],
    }
    assert [stat["col_name"] for stat in stats] == [
        "action",
        "observation.state",
        "observation.matrix",
    ]
    assert stats[1]["array_length"] == 2
    assert stats[1]["rows_used"] == 3
    assert stats[1]["dimensions"][0] == {
        "index": 0,
        "min": 1.0,
        "max": 3.0,
        "mean": 2.0,
        "std": pytest.approx(0.816497),
    }
    mapping = result.operator_results["dataset_semantic_parsing"]
    assert mapping["arm_joint"][0]["action"][0]["data"][0] == {
        "col_idx": 0,
        "col_arr_idx": [0, 1],
        "shape": [1],
        "col_name": "action",
    }


def test_sample_video_frames_keeps_all_real_video_keys_in_info_order(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    video_keys = ("observation.images.left", "observation.images.right")
    write_dataset(tmp_path, video_keys=video_keys)
    for offset, key in enumerate(video_keys):
        path = tmp_path / f"videos/chunk-000/{key}/episode_000000.mp4"
        path.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (8, 8))
        if not writer.isOpened():
            pytest.skip("OpenCV mp4 writer is unavailable")
        for _ in range(3):
            writer.write(np.full((8, 8, 3), offset * 64, dtype=np.uint8))
        writer.release()

    samples = semantic_parsing._sample_video_frames(
        dataset_task(tmp_path), episode_index=0, video_keys=video_keys
    )

    assert [sample.video_key for sample in samples] == list(video_keys)
    assert [sample.frame_index for sample in samples] == [1, 1]
    assert all(
        sample.data_url and sample.data_url.startswith("data:image/jpeg;base64,")
        for sample in samples
    )


def test_semantic_parser_sends_text_content_when_dataset_has_no_videos(tmp_path: Path) -> None:
    write_dataset(tmp_path, video_keys=())
    client = FakeClient(json.dumps(semantic_mapping(action=[], video_keys=())))

    stage_with_client(client).process(dataset_task(tmp_path))

    content = client.calls[0]["messages"][1]["content"]
    assert content == [{"type": "text", "text": content[0]["text"]}]
    assert "无视频" in content[0]["text"]


@pytest.mark.parametrize(
    "missing",
    [
        "${dataset.meta}",
        "${dataset.sample}",
        "${dataset.stat}",
        "${dataset.video_keys}",
        "${dataset.extra}",
        "${sys.imageList}",
    ],
)
def test_semantic_parser_rejects_prompt_template_missing_required_placeholder(missing: str) -> None:
    template = " ".join(
        marker
        for marker in (
            "${dataset.meta}",
            "${dataset.sample}",
            "${dataset.stat}",
            "${dataset.video_keys}",
            "${dataset.extra}",
            "${sys.imageList}",
        )
        if marker != missing
    )

    with pytest.raises(ValueError, match="placeholders"):
        DatasetSemanticParsingStage(
            model="qwen3.8-max", base_url=TEST_BASE_URL, user_prompt_template=template
        )


def test_default_prompt_preserves_semantic_parsing_template_and_image_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_keys = ("observation.images.left", "observation.images.right")
    write_dataset(tmp_path, video_keys=video_keys)
    monkeypatch.setattr(
        semantic_parsing,
        "_sample_video_frames",
        lambda *_args, **_kwargs: tuple(
            semantic_parsing._VideoSample(
                video_key=key,
                episode_index=0,
                frame_index=index,
                data_url=f"data:image/jpeg;base64,{key.rsplit('.', 1)[-1]}",
            )
            for index, key in enumerate(video_keys)
        ),
    )
    client = FakeClient(json.dumps(semantic_mapping(action=[], video_keys=video_keys)))
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        extra="operator note",
        _client_factory=lambda **_: client,
    )
    stage.setup()

    stage.process(dataset_task(tmp_path))

    content = client.calls[0]["messages"][1]["content"]
    text = content[0]["text"]
    assert [item["image_url"]["url"] for item in content[1:]] == [
        "data:image/jpeg;base64,left",
        "data:image/jpeg;base64,right",
    ]
    assert "单臂未有其他注明信息则默认为right" in text
    assert "pair_id" in text and "data" in text
    assert '"pair_id": str | null' in text
    assert "pair_id全局唯一" in text
    assert "col_arr_idx为多维数组index slice（左闭右开）" in text
    assert '"camera_extrinsics"' in text
    assert "所有双臂结构，都按照side自左向右组织" in text
    assert "顺序表示优先级排序，越靠前优先级越高" in text
    assert "operator note" in text


def test_semantic_parser_reads_only_the_bounded_parquet_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_dataset(tmp_path)

    class BoundedParquet:
        read_schema = staticmethod(pq.read_schema)
        ParquetFile = pq.ParquetFile

        @staticmethod
        def read_table(*_: object, **__: object) -> object:
            raise AssertionError("semantic parser must not read the full Parquet table")

    monkeypatch.setattr(semantic_parsing, "import_module", lambda _: BoundedParquet)

    result = stage_with_client(
        FakeClient(json.dumps(semantic_mapping(action=[]))),
        stats_max_rows=2,
    ).process(dataset_task(tmp_path))

    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping(action=[])


def test_semantic_prompt_excludes_bulk_metadata_and_preserves_standard_context(
    tmp_path: Path,
) -> None:
    write_dataset(tmp_path)
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["robot_type"] = "dual_arm"
    info["camera_parameters"] = {"all_episodes": "x" * (17 * 1024 * 1024)}
    info_path.write_text(json.dumps(info), encoding="utf-8")
    source_info = info_path.read_bytes()
    client = FakeClient(json.dumps(semantic_mapping(action=[])))

    result = stage_with_client(client).process(dataset_task(tmp_path))

    messages = client.calls[0]["messages"]
    payload = json.dumps(messages, ensure_ascii=False).encode("utf-8")
    text = messages[1]["content"][0]["text"]
    assert len(payload) < 128 * 1024
    assert '"robot_type": "dual_arm"' in text
    assert '"features"' in text and '"col_name"' in text and '"rows_used"' in text
    assert "camera_parameters" not in text
    assert info_path.read_bytes() == source_info
    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping(action=[])


def test_semantic_parser_accepts_fenced_json(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    client = FakeClient(f"```json\n{json.dumps(semantic_mapping(action=[]))}\n```")

    result = stage_with_client(client).process(dataset_task(tmp_path))

    assert result.operator_results["dataset_semantic_parsing"] == semantic_mapping(action=[])


def test_semantic_parser_normalizes_absent_object_groups(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(action=[])
    for field_name in ("head", "waist", "mobile_base"):
        mapping[field_name] = None

    result = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))

    parsed = result.operator_results["dataset_semantic_parsing"]
    assert parsed["head"] == {}
    assert parsed["waist"] == {}
    assert parsed["mobile_base"] == {}


def test_semantic_parser_attaches_inferred_shapes_and_half_open_ranges(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(
        action=[{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 1]}],
        observation=[{"col_idx": 2, "col_arr_idx": [[0, 2], [1, 3]]}],
    )

    result = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))

    parsed = result.operator_results["dataset_semantic_parsing"]
    assert parsed["arm_joint"][0]["action"][0]["data"][0]["col_name"] == "action"
    assert parsed["arm_joint"][0]["action"][0]["data"][0]["shape"] == [1]
    assert parsed["arm_joint"][0]["observation"][0]["data"][0] == {
        "col_idx": 2,
        "col_arr_idx": [[0, 2], [1, 3]],
        "col_name": "observation.matrix",
        "shape": [2, 3],
    }


def test_semantic_parser_repairs_slice_length_shape_to_sampled_column_shape(
    tmp_path: Path,
) -> None:
    # VLMs systematically fill `shape` with the slice length while col_arr_idx
    # already uses full-column coordinates (observed with qwen3.8-max on the
    # ECS lite run). Downstream consumers expand entries row-major against the
    # full sampled column shape, so the validator normalizes this specific
    # misreading instead of rejecting the whole mapping.
    write_dataset(tmp_path)
    mapping = semantic_mapping(
        action=[{"col_idx": 1, "shape": [1], "col_arr_idx": [1, 2]}],
        observation=[{"col_idx": 2, "shape": [1, 3], "col_arr_idx": [[0, 1], [0, 3]]}],
    )

    result = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))

    parsed = result.operator_results["dataset_semantic_parsing"]
    assert parsed["arm_joint"][0]["action"][0]["data"][0] == {
        "col_idx": 1,
        "shape": [2],
        "col_arr_idx": [1, 2],
        "col_name": "observation.state",
    }
    assert parsed["arm_joint"][0]["observation"][0]["data"][0] == {
        "col_idx": 2,
        "shape": [2, 3],
        "col_arr_idx": [[0, 1], [0, 3]],
        "col_name": "observation.matrix",
    }


def test_semantic_parser_shape_mismatch_reports_supplied_and_expected(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(action=[{"col_idx": 1, "shape": [5], "col_arr_idx": [0, 2]}])
    with pytest.raises(
        DataInvariantError,
        match=r"col_idx=1 .*supplied=\[5\].*expected=\[2\]",
    ):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


def test_semantic_parser_normalizes_nested_slice_for_one_dimensional_column(
    tmp_path: Path,
) -> None:
    # VLMs can still emit [[start, stop]] for a 1-D column.
    write_dataset(tmp_path)
    mapping = semantic_mapping(
        action=[{"col_idx": 1, "shape": [1], "col_arr_idx": [[1, 2]]}],
    )

    result = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))

    parsed = result.operator_results["dataset_semantic_parsing"]
    assert parsed["arm_joint"][0]["action"][0]["data"][0] == {
        "col_idx": 1,
        "shape": [2],
        "col_arr_idx": [1, 2],
        "col_name": "observation.state",
    }


def test_semantic_parser_joins_adjacent_slices_for_one_dimensional_column() -> None:
    entry = {"col_idx": 0, "shape": [7], "col_arr_idx": [[0, 3], [3, 7]]}
    semantic_parsing._validate_column_entry(entry, "action", ("action.leftEePose",), ((7,),))
    assert entry["col_arr_idx"] == [0, 7]

    invalid = {"col_idx": 0, "shape": [7], "col_arr_idx": [[0, 3], [4, 7]]}
    with pytest.raises(DataInvariantError, match="outside sampled column shape"):
        semantic_parsing._validate_column_entry(invalid, "action", ("action.leftEePose",), ((7,),))


def test_ee_pose_defaults_single_arm_side(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["ee_pose"] = [
        {"rotation_type": "quaternion", "rotation_order": "xyzw", "rotation_confidence": "high"}
    ]
    parsed = stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))
    assert parsed.operator_results["dataset_semantic_parsing"]["ee_pose"][0]["side"] == "right"


def test_ee_pose_requires_side_for_multiple_arms(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    group = {"rotation_type": "quaternion", "rotation_order": "xyzw", "rotation_confidence": "high"}
    mapping["ee_pose"] = [group, deepcopy(group)]
    with pytest.raises(DataInvariantError, match="side"):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


@pytest.mark.parametrize(
    "rotation_type,order",
    [
        ("euler", "xzy"),
        ("euler", "yxz"),
        ("euler", "yzx"),
        ("euler", "zxy"),
        ("axis_angle", "xyz"),
        ("rotation_6d", "custom"),
    ],
)
def test_ee_pose_accepts_valid_rotation_orders(
    tmp_path: Path, rotation_type: str, order: str
) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["ee_pose"] = [
        {"rotation_type": rotation_type, "rotation_order": order, "rotation_confidence": "high"}
    ]
    stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


@pytest.mark.parametrize(
    "rotation_type,order",
    [
        ("quaternion", "xyz"),
        ("euler", "xyzw"),
        ("axis_angle", "zyx"),
        ("rotation_6d", ""),
        ("euler", []),
    ],
)
def test_ee_pose_rejects_invalid_rotation_orders(
    tmp_path: Path, rotation_type: str, order: Any
) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["ee_pose"] = [
        {"rotation_type": rotation_type, "rotation_order": order, "rotation_confidence": "high"}
    ]
    with pytest.raises(DataInvariantError, match="rotation_order"):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


@pytest.mark.parametrize("field", ["side", "type", "distort"])
def test_video_enum_rejects_non_string(tmp_path: Path, field: str) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mapping["main_video_view"][0][field] = []
    with pytest.raises(DataInvariantError, match=field):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


def test_action_null_shape_is_rejected(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping(action=[{"col_idx": 0, "shape": None, "col_arr_idx": 0}])
    with pytest.raises(DataInvariantError, match="shape"):
        stage_with_client(FakeClient(json.dumps(mapping))).process(dataset_task(tmp_path))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda mapping: mapping["arm_joint"][0].update(
                action=[
                    {
                        "pair_id": "arm",
                        "data": [{"col_idx": 0, "shape": [1], "col_arr_idx": [0, 2]}],
                    }
                ]
            ),
            "col_arr_idx",
        ),
        (lambda mapping: mapping.pop("others"), "must contain exactly"),
        (lambda mapping: mapping.update(unexpected_video_view=[]), "exactly"),
        (lambda mapping: mapping["main_video_view"][0].update(key_name="unknown"), "video"),
        (
            lambda mapping: mapping["other_video_view"].append(
                deepcopy(mapping["main_video_view"][0])
            ),
            "exactly once",
        ),
        (lambda mapping: mapping.update(main_video_view=[]), "exactly once"),
        (lambda mapping: mapping["main_video_view"][0].update(side="diagonal"), "side"),
        (
            lambda mapping: mapping.update(
                ee_pose=[
                    {
                        "side": "right",
                        "rotation_type": "euler",
                        "rotation_order": "xyz",
                        "rotation_confidence": "certain",
                    }
                ]
            ),
            "rotation_confidence",
        ),
        (
            lambda mapping: mapping["main_video_view"][0].update(undistorted_from="unknown"),
            "undistorted",
        ),
        (
            lambda mapping: mapping.update(
                mano=[{"action": [{"col_idx": 0, "shape": [1], "col_arr_idx": 0}]}]
            ),
            "mano",
        ),
        (
            lambda mapping: mapping["arm_joint"][0].update(
                action=[
                    {
                        "pair_id": "arm",
                        "data": [{"col_idx": 0, "shape": [2], "col_arr_idx": [0, 1]}],
                    }
                ]
            ),
            "shape",
        ),
    ],
)
def test_semantic_parser_rejects_invalid_strict_contract(
    tmp_path: Path,
    mutate: Any,
    message: str,
) -> None:
    write_dataset(tmp_path)
    mapping = semantic_mapping()
    mutate(mapping)
    client = FakeClient(json.dumps(mapping))

    with pytest.raises(DataInvariantError, match=message):
        stage_with_client(client, max_validation_attempts=1).process(dataset_task(tmp_path))

    assert len(client.calls) == 1


def test_semantic_parser_uses_ray_actor_lifetime() -> None:
    assert (
        is_actor_stage(DatasetSemanticParsingStage(model="qwen3.8-max", base_url=TEST_BASE_URL))
        is True
    )


def test_llm_constructors_require_explicit_vendor_neutral_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError):
        DatasetSemanticParsingStage(model="model")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        OpenAIChatClient()  # type: ignore[call-arg]

    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    stage = DatasetSemanticParsingStage(
        model="model",
        base_url=TEST_BASE_URL,
        _client_factory=lambda **_: FakeClient("{}"),
    )
    client = OpenAIChatClient(base_url=TEST_BASE_URL)
    assert stage.api_key_env == "OPENAI_API_KEY"
    assert client.api_key == "secret"


def test_openai_client_requires_configured_worker_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEST_LLM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="TEST_LLM_API_KEY"):
        OpenAIChatClient(base_url=TEST_BASE_URL, api_key_env="TEST_LLM_API_KEY")


def test_openai_client_reads_api_key_from_worker_secret_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = tmp_path / "api-key"
    secret.write_text("file-secret\n", encoding="utf-8")
    monkeypatch.delenv("TEST_LLM_API_KEY", raising=False)
    monkeypatch.setenv("TEST_LLM_API_KEY_FILE", str(secret))
    captured: list[Any] = []

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{}"}}]}'

    def opener(request: Any, **_: object) -> Response:
        captured.append(request)
        return Response()

    client = OpenAIChatClient(
        base_url=TEST_BASE_URL,
        api_key_env="TEST_LLM_API_KEY",
        _opener=opener,
    )
    assert (
        client.call(
            [], model="qwen", temperature=0.1, max_completion_tokens=8, enable_thinking=False
        )
        == "{}"
    )
    assert captured[0].get_header("Authorization") == "Bearer file-secret"


def test_openai_client_records_provider_error_without_exposing_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "private-token")
    error = HTTPError(
        f"{TEST_BASE_URL}/chat/completions",
        500,
        "Internal Server Error",
        {},
        BytesIO(
            b'{"code":"ModelServiceFailed","message":"model failed for private-token",'
            b'"request_id":"req-123"}'
        ),
    )

    def opener(*_: object, **__: object) -> None:
        raise error

    client = OpenAIChatClient(
        base_url=TEST_BASE_URL,
        api_key_env="TEST_LLM_API_KEY",
        max_retries=0,
        _opener=opener,
    )
    with pytest.raises(RuntimeError) as caught:
        client.call(
            [],
            model="qwen3.8-max",
            temperature=0.7,
            max_completion_tokens=1024,
            enable_thinking=False,
        )

    message = str(caught.value)
    assert "HTTP 500" in message
    assert "ModelServiceFailed" in message
    assert "request_id=req-123" in message
    assert "model failed for [redacted]" in message
    assert "private-token" not in message
    assert caught.value.__cause__ is error


def test_openai_client_records_request_id_without_logging_unstructured_body() -> None:
    error = HTTPError(
        f"{TEST_BASE_URL}/chat/completions",
        500,
        "Internal Server Error",
        {"X-Request-Id": "header-456"},
        BytesIO(b"private response payload"),
    )

    def opener(*_: object, **__: object) -> None:
        raise error

    client = OpenAIChatClient(
        base_url=TEST_BASE_URL, api_key_env=None, max_retries=0, _opener=opener
    )
    with pytest.raises(RuntimeError) as caught:
        client.call(
            [],
            model="qwen3.8-max",
            temperature=0.7,
            max_completion_tokens=1024,
            enable_thinking=False,
        )

    message = str(caught.value)
    assert "HTTP 500" in message
    assert "request_id=header-456" in message
    assert "private response payload" not in message


def test_openai_client_permanent_client_error_is_not_retried() -> None:
    error = HTTPError(
        f"{TEST_BASE_URL}/chat/completions",
        400,
        "Bad Request",
        {},
        BytesIO(b'{"message":"Exceeded limit on max data-uri per request: 250"}'),
    )
    attempts = 0
    sleeps: list[float] = []

    def opener(*_: object, **__: object) -> None:
        nonlocal attempts
        attempts += 1
        raise error

    client = OpenAIChatClient(
        base_url=TEST_BASE_URL,
        api_key_env=None,
        max_retries=2,
        _opener=opener,
        _sleep=sleeps.append,
    )
    with pytest.raises(LLMPermanentError) as caught:
        client.call(
            [],
            model="qwen3.8-max",
            temperature=0.7,
            max_completion_tokens=1024,
            enable_thinking=False,
        )

    assert attempts == 1
    assert sleeps == []
    assert caught.value.status_code == 400
    assert "HTTP 400" in str(caught.value)
    assert "Exceeded limit on max data-uri per request" in str(caught.value)
    assert caught.value.__cause__ is error


def test_openai_client_retries_json_generation_abort_from_provider() -> None:
    attempts = 0

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{}"}}]}'

    def opener(*_: object, **__: object) -> Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise HTTPError(
                f"{TEST_BASE_URL}/chat/completions",
                400,
                "Bad Request",
                {},
                BytesIO(
                    b'{"code":"invalid_parameter_error","message":'
                    b'"Model output became abnormal while generating a JSON response"}'
                ),
            )
        return Response()

    sleeps: list[float] = []
    client = OpenAIChatClient(
        base_url=TEST_BASE_URL,
        api_key_env=None,
        max_retries=1,
        _opener=opener,
        _sleep=sleeps.append,
    )

    assert (
        client.call(
            [],
            model="qwen3.8-max",
            temperature=0.7,
            max_completion_tokens=1024,
            enable_thinking=False,
        )
        == "{}"
    )
    assert attempts == 2
    assert sleeps == [2.0]


def test_openai_client_rate_limit_still_uses_retry_budget() -> None:
    error = HTTPError(
        f"{TEST_BASE_URL}/chat/completions",
        429,
        "Too Many Requests",
        {},
        BytesIO(b'{"message":"throttled"}'),
    )
    attempts = 0

    def opener(*_: object, **__: object) -> None:
        nonlocal attempts
        attempts += 1
        raise error

    client = OpenAIChatClient(
        base_url=TEST_BASE_URL,
        api_key_env=None,
        max_retries=1,
        _opener=opener,
        _sleep=lambda _: None,
    )
    with pytest.raises(RuntimeError) as caught:
        client.call(
            [],
            model="qwen3.8-max",
            temperature=0.7,
            max_completion_tokens=1024,
            enable_thinking=False,
        )

    assert attempts == 2
    assert not isinstance(caught.value, LLMPermanentError)
    assert "HTTP 429" in str(caught.value)


def test_api_key_rejects_header_controls_without_exposing_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "fake-one\nfake-two")
    with pytest.raises(ValueError) as failure:
        OpenAIChatClient(base_url=TEST_BASE_URL, api_key_env="TEST_LLM_API_KEY")
    assert "fake-one" not in str(failure.value)
    assert "fake-two" not in str(failure.value)


def test_api_base_url_rejects_embedded_credentials_without_exposing_value() -> None:
    with pytest.raises(ValueError) as failure:
        DatasetSemanticParsingStage(
            model="qwen3.8-max", base_url="https://user:fake-token@example.com/v1"
        )
    assert "fake-token" not in str(failure.value)


@pytest.mark.parametrize("stage_type", ["semantic", "tagging", "caption"])
def test_vlm_stages_allow_explicit_no_auth_and_keep_key_default(stage_type: str) -> None:
    from recipe.govern.stages.operators.episode_tagging import EpisodeTaggingOperator
    from recipe.govern.stages.operators.video_caption import VideoCaptionOperator

    factory = {
        "semantic": DatasetSemanticParsingStage,
        "tagging": EpisodeTaggingOperator,
        "caption": VideoCaptionOperator,
    }[stage_type]
    assert factory(model="qwen", base_url=TEST_BASE_URL).api_key_env == "OPENAI_API_KEY"
    assert factory(model="qwen", base_url=TEST_BASE_URL, api_key_env=None).api_key_env is None
    with pytest.raises(ValueError, match="api_key_env"):
        factory(model="qwen", base_url=TEST_BASE_URL, api_key_env="")


def test_actor_reports_missing_worker_api_key_as_failed_dataset_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEST_LLM_API_KEY", raising=False)
    stage = DatasetSemanticParsingStage(
        model="qwen3.8-max",
        base_url=TEST_BASE_URL,
        api_key_env="TEST_LLM_API_KEY",
    )
    actor = create_stage_actor(
        stage,
        failure_policy=FailurePolicy(max_attempts=1),
        run_id="run-1",
    )()

    result = actor({"item": [dataset_task(tmp_path)]})

    failure = result["item"][0]
    assert isinstance(failure, FailedTask)
    assert failure.stage_name == "dataset_semantic_parsing"
    assert failure.task_id == dataset_task(tmp_path).dataset_id
    assert failure.run_id == "run-1"
    assert failure.error_type == "ValueError"
    assert "TEST_LLM_API_KEY" in failure.message


@pytest.mark.parametrize("api_key_env", [None, "TEST_LLM_API_KEY"])
def test_openai_client_retries_and_sends_chat_completion_payload(
    monkeypatch: pytest.MonkeyPatch,
    api_key_env: str | None,
) -> None:
    attempts = 0
    requests: list[Any] = []

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{\\"ok\\":true}"}}]}'

    def opener(request: Any, **_: object) -> Response:
        nonlocal attempts
        attempts += 1
        requests.append(request)
        if attempts == 1:
            raise TimeoutError("slow")
        return Response()

    sleeps: list[float] = []
    monkeypatch.setenv("TEST_LLM_API_KEY", "secret")
    monkeypatch.setenv("OPENAI_API_KEY", "default-secret")
    env_reads: list[str] = []
    get_env = semantic_parsing.os.environ.get

    def record_env_read(key: str, default: str = "") -> str:
        env_reads.append(key)
        return get_env(key, default)

    with monkeypatch.context() as patch:
        patch.setattr(semantic_parsing.os.environ, "get", record_env_read)
        client = OpenAIChatClient(
            base_url="https://llm.example/v1/",
            api_key_env=api_key_env,
            max_retries=1,
            _opener=opener,
            _sleep=sleeps.append,
        )
    assert env_reads == ([] if api_key_env is None else ["TEST_LLM_API_KEY"])
    messages = [{"role": "user", "content": "extract"}]

    result = client.call(
        messages,
        model="qwen3.8-max",
        temperature=0.1,
        max_completion_tokens=8192,
        enable_thinking=False,
    )

    assert result == '{"ok":true}'
    assert attempts == 2
    assert sleeps == [2.0]
    assert requests[-1].full_url == "https://llm.example/v1/chat/completions"
    assert requests[-1].get_header("Authorization") == (
        None if api_key_env is None else "Bearer secret"
    )
    assert requests[-1].get_header("Content-type") == "application/json"
    assert json.loads(requests[-1].data) == {
        "model": "qwen3.8-max",
        "messages": messages,
        "temperature": 0.1,
        "max_completion_tokens": 8192,
        "enable_thinking": False,
        "response_format": {"type": "json_object"},
        "stream": False,
    }


def test_openai_client_logs_retry_warning_without_exposing_api_key(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "private-token")
    attempts = 0

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"{\\"ok\\":true}"}}]}'

    error = HTTPError(
        f"{TEST_BASE_URL}/chat/completions",
        500,
        "Internal Server Error",
        {},
        BytesIO(
            b'{"code":"ModelServiceFailed","message":"model failed for private-token",'
            b'"request_id":"req-123"}'
        ),
    )

    def opener(*_: object, **__: object) -> Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise error
        return Response()

    client = OpenAIChatClient(
        base_url=TEST_BASE_URL,
        api_key_env="TEST_LLM_API_KEY",
        max_retries=1,
        _opener=opener,
        _sleep=lambda _: None,
    )
    with caplog.at_level(logging.WARNING, logger="recipe.govern.stages.datasets.semantic_parsing"):
        content = client.call(
            [],
            model="qwen3.8-max",
            temperature=0.7,
            max_completion_tokens=1024,
            enable_thinking=False,
        )

    assert content == '{"ok":true}'
    assert attempts == 2
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "attempt=1/2" in message
    assert "HTTP 500" in message
    assert "request_id=req-123" in message
    assert "private-token" not in message
