"""Versioned Dataset frame bitmaps and exact-key point queries."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import zlib
from collections.abc import Iterable, Mapping
from typing import Any, cast

from recipe.common.storage import ArtifactStore, StorageRole
from recipe.govern.governance.paths import join_dataset_uri

MAGIC = b"RFWF\x01"
METRICS = (
    "video.black",
    "video.frozen",
    "action.sudden_change",
    "action.extreme_value",
    "action.static",
)
_UID = re.compile(r"ep_[0-9a-f]{32}\Z")
_VIDEO_METRICS = {"video.black": "black_frames", "video.frozen": "frozen_frames"}
_ACTION_METRICS = {
    "action.sudden_change": "sudden_change_frames",
    "action.extreme_value": "extreme_value_frames",
    "action.static": "static_frames",
}


def is_frame_detection_operator(component_name: str) -> bool:
    """Return whether the v1 bitmap format covers this registered component."""
    return component_name in {"video_quality", "action_trajectory_quality"}


def index_key(run_id: str) -> str:
    from recipe.govern.governance.schema import validate_governance_run_id

    validate_governance_run_id(run_id)
    return f"meta/roboflywheel/frame-detections/{run_id}/_index.json"


def block_key(run_id: str, part_index: int) -> str:
    if part_index < 0:
        raise ValueError("part_index must be non-negative")
    return index_key(run_id).removesuffix("_index.json") + f"part-{part_index:05d}.bin.zlib"


def record_from_facts(
    episode_uid: str, source_order: int, facts: Mapping[str, object]
) -> dict[str, object]:
    """Normalize the exact outcomes emitted by the two quality operators."""

    by_operator: dict[str, object] = {}
    for stage_name, value in facts.items():
        operator_name = stage_name.rsplit(".", 1)[-1]
        if not is_frame_detection_operator(operator_name):
            raise ValueError("unknown quality-frame operator")
        if operator_name in by_operator:
            raise ValueError("duplicate quality-frame operator")
        by_operator[operator_name] = value
    video = by_operator.get("video_quality", {})
    action = by_operator.get("action_trajectory_quality", {})
    if not isinstance(video, Mapping) or not isinstance(action, Mapping):
        raise ValueError("invalid operator frame detections")
    streams = video.get("streams", [])
    if not isinstance(streams, list):
        raise ValueError("video frame detections must contain a stream list")
    stream_records: dict[str, dict[str, object]] = {}
    for item in streams:
        if not isinstance(item, Mapping) or not isinstance(item.get("stream"), str):
            raise ValueError("invalid video stream finding")
        name = item["stream"]
        if name in stream_records:
            raise ValueError("duplicate video stream finding")
        stream_records[name] = _series_from_facts(item, _VIDEO_METRICS.values())
    return {
        "episode_uid": episode_uid,
        "source_order": source_order,
        "action": _series_from_facts(action, _ACTION_METRICS.values()),
        "streams": stream_records,
    }


def _series_from_facts(
    facts: Mapping[str, object], bitmap_fields: Iterable[str]
) -> dict[str, object]:
    if not facts:
        return {"status": 0}
    success = facts.get("success")
    if not isinstance(success, bool):
        raise ValueError("frame detection success must be a boolean")
    if not success:
        return {"status": 2}
    count = facts.get("frame_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("frame_count must be non-negative")
    fields = tuple(bitmap_fields)
    missing = [field for field in fields if field not in facts]
    if missing:
        raise ValueError(f"frame detection bitmap is missing: {', '.join(missing)}")
    return {"status": 1, "frame_count": count, **{field: facts[field] for field in fields}}


def _uint(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("expected non-negative integer")
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.offset + count > len(self.data):
            raise ValueError("truncated frame detection block")
        result = self.data[self.offset : self.offset + count]
        self.offset += count
        return result

    def uint(self) -> int:
        start = self.offset
        value = 0
        for shift in range(0, 70, 7):
            byte = self.take(1)[0]
            value |= (byte & 127) << shift
            if byte < 128:
                if self.data[start : self.offset] != _uint(value):
                    raise ValueError("noncanonical frame detection integer")
                return value
        raise ValueError("frame detection integer is too large")


def _bitmap(value: object, count: int) -> bytes:
    if not isinstance(value, str):
        raise ValueError("bitmap must be Base64")
    try:
        bits = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("invalid frame detection bitmap") from error
    if len(bits) != (count + 7) // 8 or (count % 8 and bits and bits[-1] >> (count % 8)):
        raise ValueError("frame detection bitmap length or padding differs")
    return bits


def _write_series(out: bytearray, series: Mapping[str, object], fields: tuple[str, ...]) -> None:
    status = series.get("status")
    if status not in (0, 1, 2) or isinstance(status, bool):
        raise ValueError("invalid frame detection status")
    out.append(status)
    if status == 1:
        count = series.get("frame_count")
        if not isinstance(count, int) or isinstance(count, bool):
            raise ValueError("invalid frame detection count")
        out.extend(_uint(count))
        for field in fields:
            out.extend(_bitmap(series.get(field), count))


def _read_series(cursor: _Cursor, fields: tuple[str, ...]) -> dict[str, object]:
    status = cursor.take(1)[0]
    if status not in (0, 1, 2):
        raise ValueError("invalid frame detection status")
    if status != 1:
        return {"status": status}
    count = cursor.uint()
    size = (count + 7) // 8
    result: dict[str, object] = {"status": status, "frame_count": count}
    for field in fields:
        value = cursor.take(size)
        result[field] = base64.b64encode(value).decode("ascii")
        _bitmap(result[field], count)
    return result


def encode_block(records: Iterable[Mapping[str, object]]) -> bytes:
    values = sorted(records, key=lambda item: str(item["episode_uid"]))
    names = sorted({name for record in values for name in _streams(record)})
    if any(not name for name in names):
        raise ValueError("empty video stream name")
    name_indexes = {name: index for index, name in enumerate(names)}
    out = bytearray(MAGIC)
    out.extend(_uint(len(names)))
    for name in names:
        data = name.encode("utf-8")
        out.extend(_uint(len(data)))
        out.extend(data)
    out.extend(_uint(len(values)))
    previous = ""
    for record in values:
        uid = record["episode_uid"]
        if not isinstance(uid, str) or not _UID.fullmatch(uid) or uid <= previous:
            raise ValueError("frame detection Episode UID is invalid or repeated")
        previous = uid
        out.extend(bytes.fromhex(uid[3:]))
        out.extend(_uint(cast(int, record["source_order"])))
        action = record["action"]
        if not isinstance(action, Mapping):
            raise ValueError("invalid action finding")
        _write_series(out, action, tuple(_ACTION_METRICS.values()))
        streams = _streams(record)
        out.extend(_uint(len(streams)))
        for name in sorted(streams):
            out.extend(_uint(name_indexes[name]))
            _write_series(out, streams[name], tuple(_VIDEO_METRICS.values()))
    return bytes(out)


def _streams(record: Mapping[str, object]) -> Mapping[str, Mapping[str, object]]:
    streams = record.get("streams")
    if not isinstance(streams, Mapping) or any(
        not isinstance(name, str) or not isinstance(value, Mapping)
        for name, value in streams.items()
    ):
        raise ValueError("invalid video stream records")
    return cast(Mapping[str, Mapping[str, object]], streams)


def decode_block(data: bytes) -> tuple[dict[str, object], ...]:
    cursor = _Cursor(data)
    if cursor.take(len(MAGIC)) != MAGIC:
        raise ValueError("unknown frame detection block version")
    names = []
    for _ in range(cursor.uint()):
        names.append(cursor.take(cursor.uint()).decode("utf-8"))
    if names != sorted(set(names)):
        raise ValueError("invalid frame detection stream dictionary")
    values: list[dict[str, object]] = []
    previous = ""
    for _ in range(cursor.uint()):
        uid = "ep_" + cursor.take(16).hex()
        if uid <= previous:
            raise ValueError("frame detection records are not UID-sorted")
        previous = uid
        order = cursor.uint()
        action = _read_series(cursor, tuple(_ACTION_METRICS.values()))
        stream_records = {}
        previous_index = -1
        for _ in range(cursor.uint()):
            index = cursor.uint()
            if index >= len(names) or index <= previous_index:
                raise ValueError("invalid frame detection stream index")
            previous_index = index
            stream_records[names[index]] = _read_series(cursor, tuple(_VIDEO_METRICS.values()))
        values.append(
            {"episode_uid": uid, "source_order": order, "action": action, "streams": stream_records}
        )
    if cursor.offset != len(data):
        raise ValueError("trailing frame detection block bytes")
    return tuple(values)


def load_frame_index(store: ArtifactStore, root_uri: str, run_id: str) -> dict[str, Any]:
    location = store.parse_location(
        join_dataset_uri(root_uri, index_key(run_id)), role=StorageRole.GOVERNANCE
    )
    with store.open_reader(location) as stream:
        index = json.load(stream)
    validate_index(index)
    if index["run_id"] != run_id:
        raise ValueError("frame detection index run_id differs")
    return cast(dict[str, Any], index)


def validate_index(index: Mapping[str, object]) -> None:
    if index.get("schema_version") != "1" or index.get("bit_order") != "lsb0":
        raise ValueError("unknown frame detection index version")
    if index.get("metrics") != list(METRICS) or not isinstance(index.get("blocks"), list):
        raise ValueError("invalid frame detection index metrics or blocks")
    run_id = index.get("run_id")
    if not isinstance(run_id, str):
        raise ValueError("frame detection run_id is missing")
    from recipe.govern.governance.schema import validate_governance_run_id

    validate_governance_run_id(run_id)
    dataset_id = index.get("dataset_id")
    if not isinstance(dataset_id, str) or not re.fullmatch(r"dataset_[0-9a-f]{32}", dataset_id):
        raise ValueError("invalid frame detection Dataset ID")
    for name in ("source_dataset_fingerprint", "governance_plan_fingerprint"):
        value = index.get(name)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"invalid frame detection {name}")
    count_expected = index.get("expected_episode_count")
    if (
        not isinstance(count_expected, int)
        or isinstance(count_expected, bool)
        or count_expected < 0
    ):
        raise ValueError("invalid frame detection expected Episode count")
    if "source_order_ranges" in index:
        ranges = index["source_order_ranges"]
        if not isinstance(ranges, list):
            raise ValueError("invalid frame detection source_order ranges")
        previous_end = -1
        range_count = 0
        for interval in ranges:
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or any(not isinstance(v, int) or isinstance(v, bool) for v in interval)
                or interval[0] < 0
                or interval[0] >= interval[1]
                or interval[0] <= previous_end
            ):
                raise ValueError("invalid frame detection source_order ranges")
            previous_end = interval[1]
            range_count += interval[1] - interval[0]
        if range_count != count_expected:
            raise ValueError("frame detection source_order range coverage differs")
    binding = index.get("governance")
    if not isinstance(binding, Mapping):
        raise ValueError("frame detection Governance binding is missing")
    governance_key = binding.get("key")
    valid_keys = {
        f"meta/roboflywheel/governance/{run_id}.parquet",
        f"meta/roboflywheel/governance/{run_id}.jsonl",
        f"meta/roboflywheel/governance/{run_id}/_manifest.json",
    }
    if (
        not isinstance(governance_key, str)
        or governance_key not in valid_keys
        or binding.get("storage_format") not in {"parquet", "jsonl"}
        or binding.get("output_form") not in {"single", "sharded"}
        or not isinstance(binding.get("size_bytes"), int)
        or isinstance(binding["size_bytes"], bool)
        or binding["size_bytes"] <= 0
        or not isinstance(binding.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])
    ):
        raise ValueError("invalid frame detection Governance binding")
    if (binding["output_form"] == "sharded") != governance_key.endswith("/_manifest.json"):
        raise ValueError("frame detection Governance output form differs from key")
    if binding["output_form"] == "single" and not governance_key.endswith(
        "." + binding["storage_format"]
    ):
        raise ValueError("frame detection Governance storage format differs from key")
    previous = ""
    count = 0
    for part_index, item in enumerate(cast(list[object], index["blocks"])):
        if not isinstance(item, Mapping):
            raise ValueError("invalid frame detection block descriptor")
        first, last = item.get("first_episode_uid"), item.get("last_episode_uid")
        if (
            not isinstance(first, str)
            or not isinstance(last, str)
            or not (_UID.fullmatch(first) and _UID.fullmatch(last))
            or not previous < first <= last
        ):
            raise ValueError("frame detection block UID ranges overlap")
        if (
            not isinstance(item.get("episode_count"), int)
            or isinstance(item["episode_count"], bool)
            or item["episode_count"] < 1
        ):
            raise ValueError("invalid frame detection block count")
        for name in ("size_bytes", "raw_size_bytes"):
            if (
                not isinstance(item.get(name), int)
                or isinstance(item[name], bool)
                or item[name] <= 0
            ):
                raise ValueError("invalid frame detection block size")
        if (
            item.get("key") != block_key(run_id, part_index)
            or not isinstance(item.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
        ):
            raise ValueError("invalid frame detection block identity")
        previous = last
        count += item["episode_count"]
    if count != index.get("expected_episode_count"):
        raise ValueError("frame detection index Episode coverage differs")


def verify_governance_binding(
    index: Mapping[str, object], store: ArtifactStore, root_uri: str
) -> None:
    """Verify the exact Sidecar root before joining governance and frame data."""

    validate_index(index)
    binding = cast(Mapping[str, Any], index["governance"])
    location = store.parse_location(
        join_dataset_uri(root_uri, binding["key"]), role=StorageRole.GOVERNANCE
    )
    digest = hashlib.sha256()
    size = 0
    with store.open_reader(location) as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    if size != binding["size_bytes"] or digest.hexdigest() != binding["sha256"]:
        raise ValueError("frame detection Governance root identity differs")


def read_frame_block(
    descriptor: Mapping[str, Any], store: ArtifactStore, root_uri: str
) -> tuple[dict[str, Any], ...]:
    location = store.parse_location(
        join_dataset_uri(root_uri, descriptor["key"]), role=StorageRole.GOVERNANCE
    )
    with store.open_reader(location) as source:
        compressed = source.read()
    if (
        len(compressed) != descriptor["size_bytes"]
        or hashlib.sha256(compressed).hexdigest() != descriptor["sha256"]
    ):
        raise ValueError("frame detection block identity differs")
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(compressed, descriptor["raw_size_bytes"] + 1)
    except zlib.error as error:
        raise ValueError("invalid frame detection compressed block") from error
    if (
        len(raw) != descriptor["raw_size_bytes"]
        or decompressor.unconsumed_tail
        or not decompressor.eof
        or decompressor.unused_data
    ):
        raise ValueError("invalid frame detection compressed block")
    records = decode_block(raw)
    if (
        len(records) != descriptor["episode_count"]
        or records[0]["episode_uid"] != descriptor["first_episode_uid"]
        or records[-1]["episode_uid"] != descriptor["last_episode_uid"]
    ):
        raise ValueError("frame detection block coverage differs")
    return records


def read_frame_hit(
    index: Mapping[str, object],
    episode_uid: str,
    stream: str | None,
    frame_index: int,
    metric: str,
    store: ArtifactStore,
    root_uri: str,
) -> bool | None:
    validate_index(index)
    if not _UID.fullmatch(episode_uid) or metric not in METRICS:
        raise ValueError("invalid Episode UID or metric")
    if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    if metric in _VIDEO_METRICS and (not isinstance(stream, str) or not stream):
        raise ValueError("video metric requires a stream")
    if metric in _ACTION_METRICS and stream is not None:
        raise ValueError("action metric must not have a video stream")
    for descriptor in cast(list[dict[str, Any]], index["blocks"]):
        if descriptor["first_episode_uid"] <= episode_uid <= descriptor["last_episode_uid"]:
            records = read_frame_block(descriptor, store, root_uri)
            for record in records:
                if record["episode_uid"] != episode_uid:
                    continue
                series: dict[str, Any] = (
                    cast(dict[str, dict[str, Any]], record["streams"]).get(stream, {"status": 0})
                    if stream is not None
                    else cast(dict[str, Any], record["action"])
                )
                if series["status"] != 1:
                    return None
                if frame_index >= series["frame_count"]:
                    raise ValueError("frame_index exceeds evaluated frame count")
                field = (_VIDEO_METRICS | _ACTION_METRICS)[metric]
                bits = base64.b64decode(series[field], validate=True)
                return bool(bits[frame_index // 8] & (1 << (frame_index % 8)))
            return None
    return None
