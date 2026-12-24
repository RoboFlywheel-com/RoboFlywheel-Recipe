from __future__ import annotations

import hashlib
import io
import json
import pickle
import struct
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from recipe.common.storage._io import compute_file_identity
from recipe.training import offline_delivery
from recipe.training.offline_delivery import (
    backfill_offline_geometry,
    build_offline_delivery,
    read_offline_sample,
)
from recipe.training.rfw_encoding import INDEX
from recipe.training.trace_storage import TRACE_FIELDS, parquet_writer, trace_table

UID = "ep_offline"


def _ref(path: Path) -> dict[str, str]:
    return {"path": path.name, "sha256": compute_file_identity(path).sha256}


def _plan(root: Path, mode: str, episode: dict, **fields) -> Path:
    plan = root / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "dataset_key": "test",
                "mode": mode,
                "episodes": [{"episode_uid": UID, "episode_index": 7, **episode}],
                **fields,
            }
        )
    )
    return plan


def _write_trace(path: Path, frames: list[tuple[int, float]]) -> None:
    values = {
        name: np.full(shape, -1 if name in ("cls", "instance") else 0, dtype=dtype)
        for name, (dtype, shape) in TRACE_FIELDS.items()
    }
    with parquet_writer(path) as writer:
        for frame, pts in frames:
            writer.write_table(trace_table(UID, frame, frame, pts, values))


def _ego_inputs(root: Path, *, corrupt_pts: bool) -> Path:
    video = root / "video.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height = 64, 32
        stream.pix_fmt = "yuv420p"
        for gray in [60, 80, 160, 200]:
            frame = av.VideoFrame.from_ndarray(np.full((32, 64, 3), gray, np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    with av.open(str(video)) as container:
        decoded = [float(frame.pts * frame.time_base) for frame in container.decode(video=0)]
    data = root / "data.parquet"
    pq.write_table(
        pa.table(
            {
                "frame_index": [0, 1, 2, 3],
                "episode_index": [7] * 4,
                "timestamp": np.arange(4, dtype=np.float32) / 30,
                "task_index": [0, 0, 1, 1],
            }
        ),
        data,
    )
    tasks = root / "tasks.jsonl"
    tasks.write_text('{"task_index":0,"task":"pick"}\n{"task_index":1,"task":"place"}\n')
    trace = root / "trace.parquet"
    _write_trace(trace, [(0, decoded[0]), (2, decoded[2] + 0.001 * corrupt_pts)])
    return _plan(
        root,
        "ego",
        {
            "trace": _ref(trace),
            "data": _ref(data),
            "video": _ref(video),
            "source_frame_count": 4,
            "source_fps": 30,
        },
        tasks=_ref(tasks),
    )


def test_ego_reads_source_frame_task_and_original_trace(tmp_path: Path):
    output = tmp_path / "delivery"
    receipt = build_offline_delivery(_ego_inputs(tmp_path, corrupt_pts=False), output)
    publication_sha256 = compute_file_identity(receipt).sha256
    for i, (prompt, gray) in enumerate([("pick", 60), ("place", 160)]):
        record, trace = read_offline_sample(receipt, 0, i, publication_sha256=publication_sha256)
        assert record["episode_uid"] == trace["episode_uid"] == UID
        assert record["logical_frame_index"] == i
        assert record["frame_index"] == trace["video_frame_index"] == 2 * i
        assert record["timestamp"] == trace["video_timestamp"]
        assert record["prompt"] == prompt
        with Image.open(io.BytesIO(record["image_bytes"]["egocentric"])) as image:
            assert image.size == (256, 256)
            assert image.getpixel((128, 0)) == (0, 0, 0)
            assert abs(image.getpixel((128, 128))[0] - gray) <= 5
    meta = json.loads(receipt.read_bytes())
    assert meta["counts"] == {"episodes": 1, "rows": 2}
    assert meta["pad256_from_uv_output_unit"] == "normalized"
    assert meta["episodes"][0]["source_resolution_wh"] == [64, 32]
    assert meta["episodes"][0]["pad256_from_uv"] == [[1, 0, 0], [0, 0.5, 0.25]]
    assert (output / "traces/episode_000007.parquet").read_bytes() == (
        tmp_path / "trace.parquet"
    ).read_bytes()


def test_ego_rejects_shifted_trace_without_publishing(tmp_path: Path):
    output = tmp_path / "delivery"
    plan = _ego_inputs(tmp_path, corrupt_pts=True)
    with pytest.raises(ValueError, match="decoded PTS differs from trace"):
        build_offline_delivery(plan, output)
    assert not output.exists()


def test_ego_build_copies_trace_index_geometry_verbatim(tmp_path: Path):
    plan = _ego_inputs(tmp_path, corrupt_pts=False)
    config = json.loads(plan.read_bytes())
    trace_index = tmp_path / "trace-index.parquet"
    matrix = [[1.0, 0.0, 0.0], [0.0, 0.5, 0.25000002]]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_uid": UID,
                    "sha256": config["episodes"][0]["trace"]["sha256"],
                    "source_resolution_wh": [64, 32],
                    "pad256_from_uv": matrix,
                }
            ]
        ),
        trace_index,
    )
    config["trace_index"] = _ref(trace_index)
    plan.write_text(json.dumps(config))
    receipt = build_offline_delivery(plan, tmp_path / "delivery")
    meta = json.loads(receipt.read_bytes())
    assert meta["episodes"][0]["pad256_from_uv"] == matrix
    assert meta["source"]["trace_index"]["sha256"] == _ref(trace_index)["sha256"]


def test_backfill_matches_trace_index_by_uid_and_changes_only_metadata(tmp_path: Path):
    original = tmp_path / "PUBLISHED.json"
    episodes = [
        {"episode_uid": "a", "episode_index": 7, "trace": {"sha256": "a" * 64}},
        {"episode_uid": "b", "episode_index": 8, "trace": {"sha256": "b" * 64}},
    ]
    legacy = {
        "schema": "rfw-offline-delivery/v1",
        "status": "complete",
        "source": {},
        "episodes": episodes,
        "indexes": {"trace_join.parquet": {"rel": "trace_join.parquet"}},
    }
    original.write_text(json.dumps(legacy))
    sha256 = _ref(original)["sha256"]
    trace_index = tmp_path / "index.parquet"
    values = [
        {
            "episode_uid": "b",
            "sha256": "b" * 64,
            "source_resolution_wh": [1920, 1080],
            "pad256_from_uv": [[1.0, 0.0, 0.0], [0.0, 0.5625, 0.21875]],
        },
        {
            "episode_uid": "a",
            "sha256": "a" * 64,
            "source_resolution_wh": [1920, 1440],
            "pad256_from_uv": [[1.0, 0.0, 0.0], [0.0, 0.75, 0.125]],
        },
    ]
    pq.write_table(pa.Table.from_pylist(values), trace_index)
    updated = tmp_path / "r2/PUBLISHED.json"
    backfill_offline_geometry(
        original,
        trace_index,
        updated,
        publication_sha256=sha256,
        trace_index_sha256=_ref(trace_index)["sha256"],
    )
    result = json.loads(updated.read_bytes())
    assert result["pad256_from_uv_output_unit"] == "normalized"
    for episode, old, row in zip(result["episodes"], episodes, reversed(values), strict=True):
        assert episode == {
            **old,
            "source_resolution_wh": row["source_resolution_wh"],
            "pad256_from_uv": row["pad256_from_uv"],
        }
    assert result["indexes"] == legacy["indexes"]
    assert _ref(original)["sha256"] == sha256
    assert list(updated.parent.iterdir()) == [updated]

    values[0]["sha256"] = "c" * 64
    pq.write_table(pa.Table.from_pylist(values), trace_index)
    mismatched = tmp_path / "stale/PUBLISHED.json"
    with pytest.raises(ValueError, match="trace digest mismatch"):
        backfill_offline_geometry(
            original,
            trace_index,
            mismatched,
            publication_sha256=sha256,
            trace_index_sha256=_ref(trace_index)["sha256"],
        )
    assert not mismatched.exists()


@pytest.mark.parametrize(
    "artifact,match",
    [
        ("PUBLISHED.json", "publication SHA-256 differs"),
        ("files.json", "artifact checksum differs"),
        ("episodes.npy", "artifact checksum differs"),
        ("samples.npy", "artifact checksum differs"),
        ("trace_join.parquet", "artifact checksum differs"),
        ("traces/episode_000007.parquet", "artifact checksum differs"),
        ("bins/episode_000007.bin", "artifact checksum differs"),
    ],
)
def test_read_rejects_modified_artifacts_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact: str, match: str
):
    output = tmp_path / "delivery"
    receipt = build_offline_delivery(_ego_inputs(tmp_path, corrupt_pts=False), output)
    publication_sha256 = compute_file_identity(receipt).sha256
    path = output / artifact
    blob = bytearray(path.read_bytes())
    blob[-1] ^= 1
    path.write_bytes(blob)
    monkeypatch.setattr(pickle, "loads", lambda _: pytest.fail("unverified BIN was deserialized"))

    with pytest.raises(ValueError, match=match):
        read_offline_sample(receipt, 0, 0, publication_sha256=publication_sha256)


def test_read_rejects_bin_symlink_outside_delivery(tmp_path: Path):
    output = tmp_path / "delivery"
    receipt = build_offline_delivery(_ego_inputs(tmp_path, corrupt_pts=False), output)
    publication_sha256 = compute_file_identity(receipt).sha256
    binary = output / "bins/episode_000007.bin"
    outside = binary.rename(tmp_path / "original.bin")
    binary.symlink_to(outside)
    with pytest.raises(ValueError, match="invalid file path"):
        read_offline_sample(receipt, 0, 0, publication_sha256=publication_sha256)


def test_read_parses_the_snapshot_when_source_changes_after_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    output = tmp_path / "delivery"
    receipt = build_offline_delivery(_ego_inputs(tmp_path, corrupt_pts=False), output)
    publication_sha256 = compute_file_identity(receipt).sha256
    index = output / "episodes.npy"
    index_sha256 = compute_file_identity(index).sha256
    compute_identity = offline_delivery.compute_stream_identity

    def change_source_after_hash(stream):
        identity = compute_identity(stream)
        if identity.sha256 == index_sha256:
            blob = bytearray(index.read_bytes())
            blob[-1] ^= 1
            index.write_bytes(blob)
        return identity

    monkeypatch.setattr(offline_delivery, "compute_stream_identity", change_source_after_hash)
    record, _ = read_offline_sample(receipt, 0, 0, publication_sha256=publication_sha256)
    assert record["episode_index"] == 7
    with pytest.raises(ValueError, match="artifact checksum differs: episodes.npy"):
        read_offline_sample(receipt, 0, 0, publication_sha256=publication_sha256)


def test_build_rejects_source_ref_outside_plan_root(tmp_path: Path):
    work = tmp_path / "inputs"
    work.mkdir()
    plan = _ego_inputs(work, corrupt_pts=False)
    config = json.loads(plan.read_bytes())
    (work / "tasks.jsonl").rename(tmp_path / "tasks.jsonl")
    config["tasks"]["path"] = "../tasks.jsonl"
    plan.write_text(json.dumps(config))
    output = tmp_path / "delivery"
    with pytest.raises(ValueError, match="invalid file path"):
        build_offline_delivery(plan, output)
    assert not output.exists()


@pytest.mark.parametrize("reuse_spans", [True, False])
def test_robot_preserves_bin_and_joins_nonconsecutive_trace_rows(tmp_path: Path, reuse_spans):
    trace = tmp_path / "trace.parquet"
    _write_trace(trace, [(0, 0.0), (1, 0.1), (2, 0.2)])
    binary = tmp_path / "robot.bin"
    records = [
        pickle.dumps(
            {
                "prompt": "move",
                "state_abs": np.zeros(8, dtype=np.float32),
                "action_abs": np.zeros((50, 8), dtype=np.float32),
                "view_order": ["image_1"],
                "image_bytes": {"image_1": b"source"},
                "episode_index": 7,
                "frame_index": frame,
                "timestamp": float(np.float32(frame / 10)),
            },
            protocol=4,
        )
        for frame in (0, 2)
    ]
    binary.write_bytes(b"".join(records))
    episode = {"trace": _ref(trace), "bin": _ref(binary), "source_resolution_wh": [1920, 1080]}
    if reuse_spans:
        rows = tmp_path / "rows.npy"
        np.save(rows, np.array([(0, len(records[0])), (len(records[0]), len(records[1]))], INDEX))
        episode["rows"] = _ref(rows)

    output = tmp_path / "delivery"
    receipt = build_offline_delivery(_plan(tmp_path, "robot", episode), output)
    assert (output / "bins/episode_000007.bin").read_bytes() == binary.read_bytes()
    assert (output / "traces/episode_000007.parquet").read_bytes() == trace.read_bytes()
    assert pq.read_table(output / "trace_join.parquet")["trace_row"].to_pylist() == [0, 2]
    record, label = read_offline_sample(
        receipt, 0, 1, publication_sha256=compute_file_identity(receipt).sha256
    )
    assert record["frame_index"] == label["data_frame_index"] == 2
    assert record["action_abs"].shape == (50, 8)


@pytest.mark.parametrize("source_timestamp", [float(np.float32(2 / 63)), None, 2 / 30])
def test_robot_subsampled_cache_uses_explicit_source_anchors(tmp_path, source_timestamp):
    trace = tmp_path / "source.parquet"
    _write_trace(trace, [(0, 0), (1, 1 / 63), (2, 2 / 63)])
    binary = tmp_path / "stationary.bin"
    record = {
        "prompt": "move",
        "state_abs": np.zeros(16, dtype=np.float32),
        "action_abs": np.zeros((50, 16), dtype=np.float32),
        "view_order": ["image_1"],
        "image_bytes": {"image_1": b"source"},
        "episode_index": 7,
        "frame_index": 0,
        "timestamp": 2 / 30,
        "source_frame_index": 2,
    }
    if source_timestamp is not None:
        record["source_timestamp"] = source_timestamp
    original = pickle.dumps(record, protocol=4)
    binary.write_bytes(original)
    plan = _plan(
        tmp_path,
        "robot",
        {"trace": _ref(trace), "bin": _ref(binary), "source_resolution_wh": [1920, 1080]},
        robot_anchor_policy="existing_bin_source_frames",
    )
    output = tmp_path / "delivery"
    if source_timestamp != float(np.float32(2 / 63)):
        with pytest.raises(ValueError, match="source_timestamp|does not match"):
            build_offline_delivery(plan, output)
        assert not output.exists()
        return
    pub = build_offline_delivery(plan, output)
    assert json.loads(pub.read_bytes())["sampling"] == {"policy": "existing_bin_source_frames"}
    assert (output / "bins/episode_000007.bin").read_bytes() == original
    assert (output / "traces/episode_000007.parquet").read_bytes() == trace.read_bytes()
    cached, anchor = read_offline_sample(
        pub, 0, 0, publication_sha256=compute_file_identity(pub).sha256
    )
    assert cached["frame_index"] == 0
    assert cached["source_frame_index"] == anchor["data_frame_index"] == 2


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("frame_index", None),
        ("timestamp", None),
        ("frame_index", -1),
        ("frame_index", 0.5),
        ("timestamp", float("nan")),
    ],
)
def test_subsampled_bin_requires_valid_native_anchor(tmp_path, field, bad):
    trace, binary = tmp_path / "trace.parquet", tmp_path / "source.bin"
    _write_trace(trace, [(2, 0.5)])
    record = {
        "episode_index": 7,
        "frame_index": 0,
        "timestamp": 0.0,
        "source_frame_index": 2,
        "source_timestamp": 0.5,
        "prompt": "pick",
        "state_abs": [0],
        "action_abs": [1],
        "view_order": ["main"],
        "image_bytes": {"main": b"image"},
    }
    if bad is None:
        del record[field]
    else:
        record[field] = bad
    binary.write_bytes(pickle.dumps(record))
    plan = _plan(
        tmp_path,
        "robot",
        {"trace": _ref(trace), "bin": _ref(binary), "source_resolution_wh": [64, 32]},
        robot_anchor_policy="existing_bin_source_frames",
    )
    with pytest.raises(ValueError, match=field):
        build_offline_delivery(plan, tmp_path / "delivery")
    assert not (tmp_path / "delivery").exists()


@pytest.mark.parametrize("defect", [None, "digest", "trace_frame", "cache_time", "bin", "coverage"])
def test_robot_verified_source_frame_clocks(tmp_path: Path, defect: str | None):
    trace = tmp_path / "trace.parquet"
    camera = [0.0, 0.03125]
    robot = [3.0, 3.032]
    _write_trace(trace, [(0, camera[0]), (2 if defect == "trace_frame" else 1, camera[1])])
    data = tmp_path / "data.parquet"
    pq.write_table(
        pa.table({"episode_index": [42, 42], "frame_index": [0, 1], "timestamp": robot}), data
    )
    binary = tmp_path / "old.bin"
    with binary.open("wb") as stream:
        for i, timestamp in enumerate(robot[:1] if defect == "coverage" else robot):
            pickle.dump(
                {
                    "episode_uid": UID,
                    "episode_index": 7,
                    "frame_index": i,
                    "timestamp": timestamp + (1e-10 if defect == "cache_time" else 0),
                    "view_order": ["front"],
                    "image_bytes": {"front": b"original"},
                    "prompt": "move",
                    "state_abs": [0],
                    "action_abs": [1],
                },
                stream,
            )
    pairs = b"".join(
        struct.pack("<qdd", i, r, v) for i, (r, v) in enumerate(zip(robot, camera, strict=True))
    )
    proof = tmp_path / "frame-clock.json"
    proof.write_text(
        json.dumps(
            {
                "episode_uid": UID,
                "source_episode": 42,
                "frame_count": 2,
                "trace": _ref(trace),
                "source_objects": {"data": _ref(data)},
                "cache_lineage": {
                    "cache_episode": 7,
                    "bin_sha256": "0" * 64 if defect == "bin" else _ref(binary)["sha256"],
                },
                "media_validation": {
                    "decoded_frames": 2,
                    "source_frame_binding": "validated_original_main_frame_ordinal",
                    "pair_encoding": "little_endian_int64_frame_float64_cache_float64_camera",
                    "frame_clock_pairs_sha256": hashlib.sha256(
                        pairs if defect != "digest" else pairs[::-1]
                    ).hexdigest(),
                },
            }
        )
    )
    plan = _plan(
        tmp_path,
        "robot",
        {
            "trace": _ref(trace),
            "bin": _ref(binary),
            "data": _ref(data),
            "frame_clock_receipt": _ref(proof),
            "source_resolution_wh": [640, 400],
        },
        robot_anchor_policy="existing_bin_source_frame_clocks",
    )
    out = tmp_path / "delivery"
    if defect:
        with pytest.raises(ValueError):
            build_offline_delivery(plan, out)
        assert not out.exists()
        return
    published = build_offline_delivery(plan, out)
    assert (out / "bins/episode_000007.bin").read_bytes() == binary.read_bytes()
    assert (out / "traces/episode_000007.parquet").read_bytes() == trace.read_bytes()
    join = pq.read_table(out / "trace_join.parquet")
    assert join["robot_timestamp"].to_pylist() == robot
    assert join["video_timestamp"].to_pylist() == camera
    for i in range(2):
        record, label = read_offline_sample(
            published, 0, i, publication_sha256=_ref(published)["sha256"]
        )
        assert (record["timestamp"], label["video_timestamp"]) == (robot[i], camera[i])
