"""Assemble a local RFW random-read library with separately published trace labels."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import shutil
import struct
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage._io import BoundedReader, compute_file_identity, compute_stream_identity
from recipe.training.rfw_encoding import EPISODES, INDEX
from recipe.training.trace_storage import TRACE_SCHEMA, read_trace_row, trace_schema

PUBLICATION_SCHEMA = "rfw-offline-delivery/v1"
ANCHOR_FIELDS = ["episode_uid", "data_frame_index", "video_frame_index", "video_timestamp"]
EGO_VIEW = "egocentric"
PAD256_OUTPUT_UNIT = "normalized"
ROBOT_BIN_ANCHORS = "existing_bin_frames"
ROBOT_SOURCE_ANCHORS = "existing_bin_source_frames"
ROBOT_FRAME_CLOCKS = "existing_bin_source_frame_clocks"
HASH_CHUNK_BYTES = 1024 * 1024
JOIN_SCHEMA = pa.schema(
    [
        ("episode_uid", pa.string()),
        ("episode_index", pa.int64()),
        ("data_frame_index", pa.int64()),
        ("video_frame_index", pa.int64()),
        ("video_timestamp", pa.float64()),
        ("trace_rel", pa.string()),
        ("trace_row", pa.int64()),
    ]
)
FRAME_CLOCK_JOIN_SCHEMA = JOIN_SCHEMA.append(pa.field("robot_timestamp", pa.float64()))


def _load_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical_bytes(value) + b"\n")


def _contained_file(root: Path, relative: str) -> Path:
    rel = Path(relative)
    path = root / rel
    if rel.is_absolute() or ".." in rel.parts or path.resolve() != path or not path.is_file():
        raise ValueError(f"invalid file path under {root}: {relative!r}")
    return path


def _input(root: Path, ref: Mapping[str, Any]) -> Path:
    path = _contained_file(root, ref["path"])
    if compute_file_identity(path).sha256 != ref["sha256"]:
        raise ValueError(f"source SHA-256 differs for {path}")
    return path


def _source_identity(ref: Mapping[str, Any]) -> dict[str, Any]:
    return {key: ref[key] for key in ("uri", "etag", "sha256") if key in ref}


def _descriptor(root: Path, path: Path) -> dict[str, Any]:
    identity = compute_file_identity(path)
    return {
        "rel": path.relative_to(root).as_posix(),
        "bytes": identity.size_bytes,
        "sha256": identity.sha256,
    }


def _geometry(resolution: Any, matrix: Any = None) -> dict[str, Any]:
    if (
        not isinstance(resolution, list)
        or len(resolution) != 2
        or any(type(value) is not int or value < 1 for value in resolution)
    ):
        raise ValueError("source_resolution_wh must contain positive integer width and height")
    width, height = resolution
    side = max(resolution)
    expected = [
        [width / side, 0.0, ((side - width) // 2) / side],
        [0.0, height / side, ((side - height) // 2) / side],
    ]
    if matrix is not None and (
        not isinstance(matrix, list)
        or len(matrix) != 2
        or any(
            not isinstance(row, list)
            or len(row) != 3
            or any(type(value) not in (float, int) for value in row)
            for row in matrix
        )
        or not np.allclose(matrix, expected, rtol=0, atol=1e-7)
    ):
        raise ValueError(
            "pad256_from_uv must match the source resolution and centered black padding"
        )
    return {
        "source_resolution_wh": resolution,
        "pad256_from_uv": matrix if matrix is not None else expected,
    }


def _trace_index_geometry(
    index: Path, sha256: str, trace_hashes: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    root = index.parent.resolve()
    local = _contained_file(root, index.name)
    ref = {"rel": index.name, "bytes": local.stat().st_size, "sha256": sha256}
    with _verified_artifact(root, ref, index.name) as stream:
        table = pq.read_table(
            stream,
            columns=["episode_uid", "sha256", "source_resolution_wh", "pad256_from_uv"],
            filters=[("episode_uid", "in", list(trace_hashes))],
        )
    result: dict[str, dict[str, Any]] = {}
    for row in table.to_pylist():
        uid = row["episode_uid"]
        if uid in result or row["sha256"] != trace_hashes[uid]:
            raise ValueError(f"{uid}: duplicate Episode or trace digest mismatch in source index")
        if row["pad256_from_uv"] is None:
            raise ValueError(f"{uid}: pad256_from_uv missing from source trace index")
        result[uid] = _geometry(row["source_resolution_wh"], row["pad256_from_uv"])
    if missing := set(trace_hashes).difference(result):
        raise ValueError(f"source trace index missing Episode UIDs: {sorted(missing)}")
    return result


def _tasks(path: Path) -> dict[int, str]:
    tasks: dict[int, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            task = json.loads(line)
            index, prompt = task["task_index"], task["task"]
            if type(index) is not int or index < 0 or index in tasks or not isinstance(prompt, str):
                raise ValueError(f"invalid or duplicate task in {path}: {index!r}")
            tasks[index] = prompt
    return tasks


def _trace_anchors(path: Path, uid: str) -> list[dict[str, Any]]:
    with pq.ParquetFile(path) as parquet:
        if (
            not parquet.schema_arrow.equals(trace_schema(), check_metadata=True)
            or parquet.metadata.num_rows != parquet.num_row_groups
            or not parquet.metadata.num_rows
            or any(
                parquet.metadata.row_group(i).num_rows != 1 for i in range(parquet.num_row_groups)
            )
        ):
            raise ValueError(f"{uid}: expected {TRACE_SCHEMA} with one anchor per row group")
        anchors: list[dict[str, Any]] = parquet.read(columns=ANCHOR_FIELDS).to_pylist()
    times = np.asarray([anchor["video_timestamp"] for anchor in anchors], dtype=np.float64)
    if (
        any(anchor["episode_uid"] != uid for anchor in anchors)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(f"{uid}: invalid trace Episode identity or timestamps")
    return anchors


def _jpeg(frame: Any) -> bytes:
    from PIL import Image

    image = frame.to_image()
    width, height = image.size
    side = max(width, height)
    if width != height:
        padded = Image.new("RGB", (side, side))
        padded.paste(image, ((side - width) // 2, (side - height) // 2))
        image = padded
    if side != 256:
        image = image.resize((256, 256), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def _write_ego_bin(
    root: Path,
    episode: Mapping[str, Any],
    dataset: str,
    tasks: Mapping[int, str],
    anchors: Sequence[Mapping[str, Any]],
    destination: Path,
) -> tuple[np.ndarray, list[int]]:
    import av

    uid, index = episode["episode_uid"], episode["episode_index"]
    count = episode["source_frame_count"]
    if episode["source_fps"] != 30 or type(count) is not int or count < 1:
        raise ValueError(f"{uid}: expected a positive 30 FPS source frame count")
    source_ordinals = list(range(0, count, 2))
    if [row["data_frame_index"] for row in anchors] != source_ordinals or [
        row["video_frame_index"] for row in anchors
    ] != source_ordinals:
        raise ValueError(f"{uid}: trace does not cover the expected even source frames")
    data = pq.read_table(
        _input(root, episode["data"]),
        columns=["episode_index", "frame_index", "timestamp", "task_index"],
    )
    times = data["timestamp"].to_numpy()
    if (
        data.num_rows != count
        or not np.array_equal(data["frame_index"].to_numpy(), np.arange(count))
        or not np.all(data["episode_index"].to_numpy() == index)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(f"{uid}: source table differs from the Episode frame identity")
    task_indices = data["task_index"].to_pylist()[::2]
    missing_tasks = set(task_indices).difference(tasks)
    if missing_tasks:
        raise ValueError(f"{uid}: source references unknown tasks {missing_tasks}")
    prompts = [tasks[task] for task in task_indices]
    rows = np.zeros(len(anchors), dtype=INDEX)
    video = _input(root, episode["video"])
    resolution: list[int] = []
    with av.open(str(video)) as container, destination.open("wb") as binary:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        stream.codec_context.thread_count = 1
        if stream.average_rate is None or stream.average_rate != 30:
            raise ValueError(f"{uid}: video stream is not 30 FPS")
        pts_origin = anchors[0]["video_timestamp"]
        observed = 0
        previous_pts = float("-inf")
        for source_frame, frame in enumerate(container.decode(stream)):
            if source_frame >= count or frame.pts is None or frame.time_base is None:
                raise ValueError(f"{uid}: video frame count or PTS differs at {source_frame}")
            frame_resolution = [frame.width, frame.height]
            if resolution and resolution != frame_resolution:
                raise ValueError(f"{uid}: video resolution changes at frame {source_frame}")
            resolution = frame_resolution
            pts = float(frame.pts * frame.time_base)
            source_time = float(times[source_frame]) - float(times[0])
            if pts <= previous_pts or abs(pts - pts_origin - source_time) >= 0.49 / 30:
                raise ValueError(f"{uid}: video PTS drifts from source frame {source_frame}")
            previous_pts = pts
            observed += 1
            if source_frame % 2:
                continue
            logical = source_frame // 2
            if pts != anchors[logical]["video_timestamp"]:
                raise ValueError(f"{uid}: decoded PTS differs from trace at frame {source_frame}")
            blob = pickle.dumps(
                {
                    "dataset_key": dataset,
                    "episode_index": index,
                    "episode_uid": uid,
                    "frame_index": source_frame,
                    "logical_frame_index": logical,
                    "timestamp": pts,
                    "prompt": prompts[logical],
                    "view_order": [EGO_VIEW],
                    "image_bytes": {EGO_VIEW: _jpeg(frame)},
                },
                protocol=4,
            )
            rows[logical] = binary.tell(), len(blob)
            binary.write(blob)
        if observed != count:
            raise ValueError(f"{uid}: decoded {observed} source frames, expected {count}")
    return rows, resolution


def _frame_fields(record: Mapping[str, Any], frame_key: str, time_key: str) -> tuple[int, float]:
    frame, timestamp = record.get(frame_key), record.get(time_key)
    if (
        isinstance(frame, (bool, np.bool_))
        or not isinstance(frame, (int, np.integer))
        or frame < 0
        or isinstance(timestamp, (bool, np.bool_))
        or not isinstance(timestamp, (float, int, np.floating, np.integer))
        or not np.isfinite(timestamp)
    ):
        raise ValueError(f"BIN record lacks valid {frame_key} or {time_key}")
    return int(frame), float(timestamp)


def _bin_anchor(record: Mapping[str, Any], policy: str) -> tuple[int, float]:
    native = _frame_fields(record, "frame_index", "timestamp")
    if policy == ROBOT_SOURCE_ANCHORS:
        return _frame_fields(record, "source_frame_index", "source_timestamp")
    return native


def _robot_frame_clock_anchors(
    root: Path, episode: Mapping[str, Any], anchors: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    uid = episode["episode_uid"]
    if not {"data", "frame_clock_receipt"} <= episode.keys():
        raise ValueError(
            f"{uid}: dual-clock pairing requires source data and a frame clock receipt"
        )
    proof = _load_json(_input(root, episode["frame_clock_receipt"]))
    media = proof["media_validation"]
    count = len(anchors)
    if (
        proof["episode_uid"] != uid
        or proof["cache_lineage"]["cache_episode"] != episode["episode_index"]
        or proof["cache_lineage"]["bin_sha256"] != episode["bin"]["sha256"]
        or proof["trace"]["sha256"] != episode["trace"]["sha256"]
        or proof["source_objects"]["data"]["sha256"] != episode["data"]["sha256"]
        or proof["frame_count"] != count
        or media["decoded_frames"] != count
        or media["source_frame_binding"] != "validated_original_main_frame_ordinal"
        or media["pair_encoding"] != "little_endian_int64_frame_float64_cache_float64_camera"
    ):
        raise ValueError(
            f"{uid}: frame clock receipt does not bind the supplied source, BIN and trace"
        )
    data = pq.read_table(
        _input(root, episode["data"]), columns=["episode_index", "frame_index", "timestamp"]
    )
    ticks = data["timestamp"].to_numpy()
    if (
        len(ticks) != count
        or not np.issubdtype(ticks.dtype, np.floating)
        or not np.all(data["episode_index"].to_numpy() == proof["source_episode"])
        or not np.array_equal(data["frame_index"].to_numpy(), np.arange(count))
        or not np.isfinite(ticks).all()
        or not np.all(np.diff(ticks) > 0)
    ):
        raise ValueError(f"{uid}: source frame ordinals or robot timestamps differ")
    result = []
    checksum = hashlib.sha256()
    for frame, (tick, anchor) in enumerate(zip(ticks, anchors, strict=True)):
        if (
            anchor["episode_uid"] != uid
            or anchor["data_frame_index"] != frame
            or anchor["video_frame_index"] != frame
        ):
            raise ValueError(f"{uid}: trace does not cover the original source frames in order")
        robot_time = float(tick)
        checksum.update(struct.pack("<qdd", frame, robot_time, anchor["video_timestamp"]))
        result.append({**anchor, "robot_timestamp": robot_time})
    if checksum.hexdigest() != media["frame_clock_pairs_sha256"]:
        raise ValueError(f"{uid}: paired timestamps differ from the validated source frames")
    return result


def _bin_time_matches(timestamp: float, anchor: Mapping[str, Any], policy: str) -> bool:
    if policy == ROBOT_FRAME_CLOCKS:
        return "robot_timestamp" in anchor and timestamp == anchor["robot_timestamp"]
    return bool(np.float32(timestamp) == np.float32(anchor["video_timestamp"]))


def _copy_robot_bin(
    root: Path,
    episode: Mapping[str, Any],
    anchors: Sequence[Mapping[str, Any]],
    destination: Path,
    *,
    anchor_policy: str = ROBOT_BIN_ANCHORS,
) -> tuple[np.ndarray, list[int], list[str]]:
    """Validate existing native BIN spans and keep the input bytes intact."""
    uid, index = episode["episode_uid"], episode["episode_index"]
    source = _input(root, episode["bin"])
    by_frame = {anchor["data_frame_index"]: i for i, anchor in enumerate(anchors)}
    if len(by_frame) != len(anchors):
        raise ValueError(f"{uid}: trace has repeated data frames")
    trace_rows: list[int] = []
    spans: list[tuple[int, int]] = []
    views: list[str] = []
    bin_size = source.stat().st_size
    shutil.copyfile(source, destination)
    if compute_file_identity(destination).sha256 != episode["bin"]["sha256"]:
        raise ValueError(f"{uid}: input BIN changed during copy")
    if not bin_size:
        raise ValueError(f"{uid}: empty BIN")
    with destination.open("rb") as stream:
        while (offset := stream.tell()) < bin_size:
            # RFW records are pickle. This input must come from the trusted training cache.
            try:
                record = pickle.load(stream)
            except (EOFError, pickle.UnpicklingError) as error:
                raise ValueError(f"{uid}: invalid BIN record at byte {offset}") from error
            size = stream.tell() - offset
            if size >= 2**32:
                raise ValueError(f"{uid}: BIN record exceeds the native size limit")
            spans.append((offset, size))
            frame_index, timestamp = _bin_anchor(record, anchor_policy)
            trace_row = by_frame.get(frame_index)
            if trace_row is None:
                raise ValueError(f"{uid}: no trace for BIN frame {frame_index}")
            anchor = anchors[trace_row]
            if (
                record["episode_index"] != index
                or record.get("episode_uid", uid) != uid
                or not _bin_time_matches(timestamp, anchor, anchor_policy)
                or (trace_rows and trace_row <= trace_rows[-1])
            ):
                raise ValueError(f"{uid}: BIN record does not match its trace anchor")
            trace_rows.append(trace_row)
            record_views = record["view_order"]
            if (
                not isinstance(record["prompt"], str)
                or "state_abs" not in record
                or "action_abs" not in record
                or not record_views
                or len(set(record_views)) != len(record_views)
                or set(record["image_bytes"]) != set(record_views)
            ):
                raise ValueError(f"{uid}: invalid BIN view order")
            if views and list(record_views) != views:
                raise ValueError(f"{uid}: BIN view order changes within Episode")
            views = list(record_views)
    if anchor_policy == ROBOT_FRAME_CLOCKS and len(spans) != len(anchors):
        raise ValueError(f"{uid}: BIN does not cover every verified source frame")
    rows = np.array(spans, dtype=INDEX)
    if "rows" in episode:
        supplied = np.load(_input(root, episode["rows"]), allow_pickle=False)
        if supplied.dtype != INDEX or not np.array_equal(supplied, rows):
            raise ValueError(f"{uid}: supplied offset/size index does not match the BIN")
    return rows, trace_rows, views


def build_offline_delivery(plan_path: Path, output: Path) -> Path:
    """Build from SHA-pinned local inputs and expose only a complete output directory."""
    plan = _load_json(plan_path)
    root, output = plan_path.parent.resolve(), output.resolve()
    dataset, mode = plan["dataset_key"], plan["mode"]
    partial = plan.get("partial", True)
    if not isinstance(dataset, str) or not dataset or mode not in ("ego", "robot"):
        raise ValueError("expected a dataset_key and ego or robot mode")
    if type(partial) is not bool:
        raise ValueError("partial must be a boolean")
    robot_anchor_policy = plan.get("robot_anchor_policy", ROBOT_BIN_ANCHORS)
    if robot_anchor_policy not in (ROBOT_BIN_ANCHORS, ROBOT_SOURCE_ANCHORS, ROBOT_FRAME_CLOCKS) or (
        mode != "robot" and "robot_anchor_policy" in plan
    ):
        raise ValueError("invalid robot_anchor_policy")
    episodes = plan["episodes"]
    indices = [ep["episode_index"] for ep in episodes]
    uids = [ep["episode_uid"] for ep in episodes]
    if (
        not episodes
        or any(type(index) is not int or index < 0 for index in indices)
        or any(not isinstance(uid, str) or not uid for uid in uids)
        or len(set(indices)) != len(indices)
        or len(set(uids)) != len(uids)
    ):
        raise ValueError("expected nonempty Episodes with unique IDs and source indices")
    if output.exists():
        raise FileExistsError(output)
    source: dict[str, Any] = {}
    geometries: dict[str, dict[str, Any]] = {}
    if "trace_index" in plan:
        index_ref = plan["trace_index"]
        geometries = _trace_index_geometry(
            _contained_file(root, index_ref["path"]),
            index_ref["sha256"],
            {ep["episode_uid"]: ep["trace"]["sha256"] for ep in episodes},
        )
        source["trace_index"] = _source_identity(index_ref)
    else:
        for episode in episodes:
            uid = episode["episode_uid"]
            if "source_resolution_wh" in episode:
                geometries[uid] = _geometry(
                    episode["source_resolution_wh"], episode.get("pad256_from_uv")
                )
            elif mode == "robot":
                raise ValueError(
                    f"{uid}: Robot requires source trace index or source_resolution_wh"
                )
    tasks = _tasks(_input(root, plan["tasks"])) if mode == "ego" else {}
    if mode == "ego":
        source["tasks"] = _source_identity(plan["tasks"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rfw-offline-", dir=output.parent) as temp:
        stage = Path(temp) / "delivery"
        (stage / "bins").mkdir(parents=True)
        (stage / "traces").mkdir()
        files = []
        sample_indexes = []
        episode_index = np.empty(len(episodes), dtype=EPISODES)
        provenance = []
        views: list[str] = []
        sample_start = 0
        join = stage / "trace_join.parquet"
        join_schema = (
            FRAME_CLOCK_JOIN_SCHEMA if robot_anchor_policy == ROBOT_FRAME_CLOCKS else JOIN_SCHEMA
        )
        with pq.ParquetWriter(join, join_schema, compression="zstd") as writer:
            for ordinal, episode in enumerate(episodes):
                source_index, uid = episode["episode_index"], episode["episode_uid"]
                stem = f"episode_{source_index:06d}"
                trace_rel = f"traces/{stem}.parquet"
                trace = stage / trace_rel
                shutil.copyfile(_input(root, episode["trace"]), trace)
                trace_ref = _descriptor(stage, trace)
                if trace_ref["sha256"] != episode["trace"]["sha256"]:
                    raise ValueError(f"{uid}: input trace changed during copy")
                anchors = _trace_anchors(trace, uid)
                if robot_anchor_policy == ROBOT_FRAME_CLOCKS:
                    anchors = _robot_frame_clock_anchors(root, episode, anchors)
                bin_rel = f"bins/{stem}.bin"
                binary = stage / bin_rel
                if mode == "ego":
                    rows, resolution = _write_ego_bin(
                        root, episode, dataset, tasks, anchors, binary
                    )
                    if uid not in geometries:
                        geometries[uid] = _geometry(resolution)
                    elif geometries[uid]["source_resolution_wh"] != resolution:
                        raise ValueError(f"{uid}: decoded resolution differs from source geometry")
                    trace_rows = list(range(len(anchors)))
                    episode_views = [EGO_VIEW]
                else:
                    rows, trace_rows, episode_views = _copy_robot_bin(
                        root, episode, anchors, binary, anchor_policy=robot_anchor_policy
                    )
                if views and views != episode_views:
                    raise ValueError(f"{uid}: view order differs between Episodes")
                views = episode_views
                writer.write_table(
                    pa.Table.from_pylist(
                        [
                            {
                                **anchors[row],
                                "episode_index": source_index,
                                "trace_rel": trace_rel,
                                "trace_row": row,
                            }
                            for row in trace_rows
                        ],
                        schema=join_schema,
                    ),
                    row_group_size=len(rows),
                )
                episode_index[ordinal] = ordinal, sample_start, len(rows), source_index
                sample_start += len(rows)
                files.append(bin_rel)
                sample_indexes.append(rows)
                provenance.append(
                    {
                        "episode_uid": uid,
                        "episode_index": source_index,
                        **geometries[uid],
                        "trace": trace_ref,
                        "bin": _descriptor(stage, binary),
                        "source": {
                            key: _source_identity(episode[key])
                            for key in (
                                "trace",
                                "data",
                                "video",
                                "bin",
                                "rows",
                                "frame_clock_receipt",
                            )
                            if key in episode
                        },
                    }
                )
        np.save(stage / "episodes.npy", episode_index, allow_pickle=False)
        np.save(stage / "samples.npy", np.concatenate(sample_indexes), allow_pickle=False)
        _write_json(stage / "files.json", files)
        _write_json(
            stage / "manifest.json",
            {
                "rfw_index_schema": 1,
                "dataset_key": dataset,
                "data_root": str(output),
                "fingerprint": digest(provenance),
                "episode_count": len(episode_index),
                "sample_count": sample_start,
                "view_order": views,
            },
        )
        _write_json(
            stage / "PUBLISHED.json",
            {
                "schema": PUBLICATION_SCHEMA,
                "status": "complete",
                "partial": partial,
                "dataset": dataset,
                "mode": mode,
                "trace_schema": TRACE_SCHEMA,
                "source": source,
                "pad256_from_uv_output_unit": PAD256_OUTPUT_UNIT,
                "sampling": (
                    {"source_fps": 30, "target_fps": 15, "source_frame_stride": 2}
                    if mode == "ego"
                    else {"policy": robot_anchor_policy}
                ),
                "counts": {"episodes": len(episode_index), "rows": sample_start},
                "view_order": views,
                "indexes": {
                    name: _descriptor(stage, stage / name)
                    for name in (
                        "manifest.json",
                        "files.json",
                        "episodes.npy",
                        "samples.npy",
                        join.name,
                    )
                },
                "episodes": provenance,
            },
        )
        stage.rename(output)
    return output / "PUBLISHED.json"


@contextmanager
def _verified_artifact(root: Path, ref: Mapping[str, Any], expected: str) -> Iterator[BinaryIO]:
    if ref["rel"] != expected:
        raise ValueError(f"unexpected artifact path for {expected}")
    with (
        _contained_file(root, expected).open("rb") as stream,
        tempfile.TemporaryFile() as snapshot,
    ):
        # Parse a private snapshot so changing the original after verification has no effect.
        shutil.copyfileobj(BoundedReader(stream, ref["bytes"] + 1), snapshot, HASH_CHUNK_BYTES)
        snapshot.seek(0)
        identity = compute_stream_identity(snapshot)
        if (identity.size_bytes, identity.sha256) != (ref["bytes"], ref["sha256"]):
            raise ValueError(f"artifact checksum differs: {expected}")
        snapshot.seek(0)
        yield snapshot


def _index_row(stream: BinaryIO, index: int, dtype: np.dtype, count: int) -> Any:
    # The writer creates a one-dimensional NumPy v1 array with a fixed record dtype.
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("unexpected NumPy index format")
    shape, _, actual = np.lib.format.read_array_header_1_0(stream)
    if actual != dtype or shape != (count,):
        raise ValueError("invalid native index shape or dtype")
    if not 0 <= index < count:
        raise IndexError(index)
    stream.seek(index * dtype.itemsize, io.SEEK_CUR)
    return np.frombuffer(stream.read(dtype.itemsize), dtype=dtype, count=1)[0]


def _verified_bin_span(
    root: Path, ref: Mapping[str, Any], expected: str, offset: int, size: int
) -> bytes:
    end = offset + size
    if ref["rel"] != expected or offset < 0 or size <= 0 or end > ref["bytes"]:
        raise ValueError(f"invalid BIN path or record range: {expected}")
    hasher = hashlib.sha256()
    payload = bytearray()
    consumed = 0
    # Extract the record from the same bytes that were hashed, including under concurrent writes.
    with _contained_file(root, expected).open("rb") as stream:
        for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
            stop = consumed + len(chunk)
            if stop > ref["bytes"]:
                raise ValueError(f"artifact checksum differs: {expected}")
            hasher.update(chunk)
            if consumed < end and stop > offset:
                payload.extend(chunk[max(0, offset - consumed) : end - consumed])
            consumed = stop
    if consumed != ref["bytes"] or hasher.hexdigest() != ref["sha256"] or len(payload) != size:
        raise ValueError(f"artifact checksum differs: {expected}")
    return bytes(payload)


def _read_publication(publication: Path, publication_sha256: str) -> dict[str, Any]:
    root = publication.parent.resolve()
    raw = _contained_file(root, publication.name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != publication_sha256:
        raise ValueError("publication SHA-256 differs from the trusted value")
    meta = json.loads(raw)
    if meta.get("schema") != PUBLICATION_SCHEMA or meta.get("status") != "complete":
        raise ValueError("expected a complete RFW offline publication")
    return dict(meta)


def backfill_offline_geometry(
    publication: Path,
    trace_index: Path,
    output: Path,
    *,
    publication_sha256: str,
    trace_index_sha256: str,
) -> Path:
    """Write a new publication file and preserve every payload and index reference."""
    meta = _read_publication(publication, publication_sha256)
    episodes = meta["episodes"]
    trace_hashes = {ep["episode_uid"]: ep["trace"]["sha256"] for ep in episodes}
    if not trace_hashes or len(trace_hashes) != len(episodes):
        raise ValueError("publication must contain unique Episode UIDs")
    geometries = _trace_index_geometry(trace_index, trace_index_sha256, trace_hashes)
    for episode in episodes:
        episode.update(geometries[episode["episode_uid"]])
    meta["pad256_from_uv_output_unit"] = PAD256_OUTPUT_UNIT
    meta["source"]["trace_index"] = {"sha256": trace_index_sha256}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(canonical_bytes(meta) + b"\n")
    return output


def read_offline_sample(
    publication: Path, episode_row: int, sample: int, *, publication_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read one sample using a publication SHA-256 obtained from its trusted producer."""
    root = publication.parent.resolve()
    meta = _read_publication(publication, publication_sha256)
    indexes = meta["indexes"]
    counts = meta["counts"]
    with _verified_artifact(root, indexes["episodes.npy"], "episodes.npy") as stream:
        episode = _index_row(stream, episode_row, EPISODES, counts["episodes"])
    if not 0 <= sample < int(episode["length"]):
        raise IndexError(sample)
    info = meta["episodes"][episode_row]
    source_index = int(episode["episode_index"])
    if info["episode_index"] != source_index:
        raise ValueError("publication and episode index differ")
    with _verified_artifact(root, indexes["samples.npy"], "samples.npy") as stream:
        row = _index_row(stream, int(episode["start"]) + sample, INDEX, counts["rows"])
    stem = f"episode_{source_index:06d}"
    bin_rel, trace_rel = f"bins/{stem}.bin", f"traces/{stem}.parquet"
    with _verified_artifact(root, indexes["files.json"], "files.json") as stream:
        if json.load(stream)[int(episode["file_id"])] != bin_rel:
            raise ValueError("publication and BIN index differ")
    with (
        _verified_artifact(root, indexes["trace_join.parquet"], "trace_join.parquet") as stream,
        pq.ParquetFile(stream) as pairs,
    ):
        anchor = pairs.read_row_group(episode_row).slice(sample, 1).to_pylist()[0]
    if anchor["trace_rel"] != trace_rel or anchor["episode_uid"] != info["episode_uid"]:
        raise ValueError("publication and trace index differ")
    with (
        _verified_artifact(root, info["trace"], trace_rel) as stream,
        pq.ParquetFile(stream) as traces,
    ):
        if not 0 <= anchor["trace_row"] < traces.num_row_groups:
            raise ValueError("trace row is outside the original Parquet")
        trace = read_trace_row(traces, anchor["trace_row"])
    if any(trace[field] != anchor[field] for field in ANCHOR_FIELDS):
        raise ValueError("published trace differs from its anchor")
    blob = _verified_bin_span(root, info["bin"], bin_rel, int(row["offset"]), int(row["size"]))
    record = pickle.loads(blob)
    policy = meta.get("sampling", {}).get("policy", ROBOT_BIN_ANCHORS)
    frame_index, timestamp = _bin_anchor(record, policy)
    if (
        record["episode_index"] != anchor["episode_index"]
        or record["episode_index"] != source_index
        or frame_index != anchor["data_frame_index"]
        or record.get("episode_uid", anchor["episode_uid"]) != anchor["episode_uid"]
        or not _bin_time_matches(timestamp, anchor, policy)
    ):
        raise ValueError("published BIN/trace pair differs from its anchor")
    return record, trace


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path, help="build data and indexes from an offline plan")
    source.add_argument("--publication", type=Path, help="backfill geometry in an existing release")
    parser.add_argument("--publication-sha256")
    parser.add_argument("--trace-index", type=Path)
    parser.add_argument("--trace-index-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    backfill_args = (args.publication_sha256, args.trace_index, args.trace_index_sha256)
    if args.plan:
        if any(value is not None for value in backfill_args):
            parser.error("trace-index and publication checksums are for --publication only")
        receipt = build_offline_delivery(args.plan, args.output)
    else:
        if not all(backfill_args):
            parser.error(
                "--publication requires --publication-sha256, --trace-index and its SHA-256"
            )
        receipt = backfill_offline_geometry(
            args.publication,
            args.trace_index,
            args.output,
            publication_sha256=args.publication_sha256,
            trace_index_sha256=args.trace_index_sha256,
        )
    print(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
