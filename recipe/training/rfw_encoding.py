"""The 2026-11-18 RFW pad256 record, including its native statistics population."""

from __future__ import annotations

import base64
import io
import json
import pickle
from collections.abc import Generator, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from recipe.common.core.contracts import digest
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.mix.consume import source_file
from recipe.training.sample_config import TrainingSampleSpec

HORIZON = 50
VIEWS = ("image_1", "image_2")
ROLES = ("observation.state", "action")
SHIFTS = {ROLES[0]: np.zeros(8), ROLES[1]: np.array([0, 0, 0, 1, 0, 0, 0, 0.5])}
CAPACITY = 1_000_000
INDEX = np.dtype([("offset", "<u8"), ("size", "<u4")])
EPISODES = np.dtype(
    [("file_id", "<u4"), ("start", "<u8"), ("length", "<u4"), ("episode_index", "<i8")]
)


def validate_pose_field(dataset: Mapping[str, Any], field: str) -> None:
    components = dataset["fields"][field]["components"]
    if len(components) != 8:
        raise ValueError(f"RFW {field} must have eight aligned components")
    axes = ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")
    unitless = {"1", "unitless", "dimensionless"}
    meters = {"m", "meter", "meters", "metre", "metres"}
    feature_names = dataset["info"]["features"][field].get("names")
    if isinstance(feature_names, Mapping) and len(feature_names) == 1:
        feature_names = next(iter(feature_names.values()))
    for i, (axis, component) in enumerate(zip(axes, components, strict=True)):
        allowed_names = {axis, "grip"} if i == 7 else {axis}
        if component["name"] not in allowed_names | {f"{field}[{i}]"}:
            raise ValueError(f"RFW {field}[{i}] component name contradicts {axis}")
        if feature_names and (
            not isinstance(feature_names, list)
            or len(feature_names) != 8
            or feature_names[i] not in allowed_names
        ):
            raise ValueError(f"RFW {field} feature names contradict declared pose contract")
        units = meters if i < 3 else unitless
        if i == 7:
            units = unitless | {"ratio", "normalized"}
        if component["unit"].lower() not in units | {"unspecified"}:
            raise ValueError(f"RFW {field}[{i}] unit {component['unit']!r} contradicts {axis}")


def source_episodes(
    dataset: Mapping[str, Any], artifacts: TrainingArtifacts
) -> tuple[dict[int, tuple[int, list[str]]], int]:
    ref = next(
        entry for entry in dataset["metadata"] if entry["uri"].endswith("/meta/episodes.jsonl")
    )
    episodes: dict[int, tuple[int, list[str]]] = {}
    total = 0
    with source_file(ref, artifacts) as path, path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            index, length = row["episode_index"], row["length"]
            tasks = row.get("tasks", [])
            if (
                type(index) is not int
                or index < 0
                or index in episodes
                or type(length) is not int
                or length < 1
                or not isinstance(tasks, list)
                or not all(isinstance(t, str) for t in tasks)
            ):
                raise ValueError("invalid or duplicate RFW source episode metadata")
            episodes[index] = (length, tasks)
            total += length
    return episodes, total


def pad_jpegs(path: Path, timestamps: Any) -> Generator[bytes, None, None]:
    import av
    from PIL import Image

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        stream.codec_context.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i >= len(timestamps):
                raise ValueError("extra RFW video frame")
            image = Image.fromarray(frame.to_ndarray(format="rgb24"))
            width, height = image.size
            side = max(width, height)
            if width != height:
                canvas = Image.new("RGB", (side, side))
                canvas.paste(image, ((side - width) // 2, (side - height) // 2))
                image = canvas
            if side != 256:
                image = image.resize((256, 256), Image.Resampling.BICUBIC)
            out = io.BytesIO()
            image.save(out, "JPEG", quality=90)
            yield out.getvalue()


def relative_values(state: Any, chunks: Any) -> tuple[Any, Any]:
    state = state.copy()
    actions = chunks.copy()
    q = state[:, 3:7]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    a = actions[..., 3:7]
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    w, xyz = q[:, None, :1], -q[:, None, 1:]
    aw, av = a[..., :1], a[..., 1:]
    rotation = np.concatenate(
        (w * aw - np.sum(xyz * av, axis=-1, keepdims=True), w * av + aw * xyz + np.cross(xyz, av)),
        axis=-1,
    )
    rotation /= np.linalg.norm(rotation, axis=-1, keepdims=True)
    a[:] = np.where(rotation[..., :1] < 0, -rotation, rotation)
    actions[..., :3] -= state[:, None, :3]
    return state, actions.reshape(-1, 8)


def encode_rfw_episode(
    job: Mapping[str, Any], spec: TrainingSampleSpec, artifacts: TrainingArtifacts, prefix: str
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    from recipe.training.sample_library import implementation_identity

    implementation_digest = digest(implementation_identity(spec.format))
    row, files, context = job["row"], job["files"], job["rfw"]
    binding = spec.bindings[row["source_id"]]
    count, episode = row["frame_count"], int(row["episode_key"])
    names = [binding["state"], binding["action"], "timestamp", "episode_index", "frame_index"]
    if binding["text_source"] == "parquet":
        names.append(binding["text_field"])
    with source_file(files["data"], artifacts) as path:
        table = pq.read_table(path, columns=list(dict.fromkeys(names)))
    if (
        count < 1
        or table.num_rows != count
        or not np.array_equal(table["frame_index"].to_numpy(), np.arange(count))
        or not np.all(table["episode_index"].to_numpy() == episode)
    ):
        raise ValueError("RFW parquet differs from frozen episode/frame identity")
    timestamps = table["timestamp"].to_numpy()
    if not np.isfinite(timestamps).all() or (np.diff(timestamps) <= 0).any():
        raise ValueError("invalid RFW source timestamps")
    values = []
    for field in (binding["state"], binding["action"]):
        array = np.array(table[field].to_pylist(), dtype=np.float32)
        if (
            array.shape != (count, 8)
            or not np.isfinite(array).all()
            or np.any((array[:, 7] < 0) | (array[:, 7] > 1))
            or np.any(np.abs(np.linalg.norm(array[:, 3:7], axis=1) - 1) > 1e-4)
        ):
            raise ValueError(f"invalid aligned TCP values in {field}")
        values.append(array)
    state, action = values
    chunks = action[np.minimum(np.arange(count)[:, None] + np.arange(HORIZON), count - 1)]
    prompt = context["prompt"]
    if binding["text_source"] == "parquet":
        texts = set(table[binding["text_field"]].to_pylist())
        if len(texts) != 1:
            raise ValueError("RFW prompt changes within episode")
        value = texts.pop()
        value = "" if value is None else value
        if not isinstance(value, str) or (prompt and value != prompt):
            raise ValueError("RFW parquet prompt differs from episode metadata")
        prompt = value

    path = artifacts.scratch / "episode.bin"
    sizes = np.empty(count, dtype="<u4")
    with ExitStack() as stack, path.open("wb") as output:
        frames = []
        for camera in binding["views"]:
            video = stack.enter_context(source_file(files["media"][camera], artifacts))
            jpegs = pad_jpegs(video, timestamps)
            stack.callback(jpegs.close)
            frames.append(jpegs)
        for i, main, wrist in zip(range(count), *frames, strict=True):
            record = {
                "arm_key": binding["arm_key"],
                "dataset_key": binding["dataset_key"],
                "prompt": prompt,
                "state_abs": state[i],
                "action_abs": chunks[i],
                "view_order": list(VIEWS),
                "image_bytes": {"image_1": main, "image_2": wrist},
                "episode_index": episode,
                "frame_index": i,
                "timestamp": float(timestamps[i]),
            }
            blob = pickle.dumps(record, protocol=4)
            if len(blob) >= 2**32:
                raise ValueError("RFW record exceeds uint32 size")
            output.write(blob)
            sizes[i] = len(blob)
    stem = f"{prefix}/data_{job['ordinal']:08d}"
    data_ref = artifacts.commit_file(stem + ".bin", path)
    partials = {}
    for k, (role, arr) in enumerate(zip(ROLES, relative_values(state, chunks), strict=True)):
        rate = min(1.0, CAPACITY / (context["source_frames"] * (1 if k == 0 else HORIZON)))
        shifted = arr.astype(np.float64) - SHIFTS[role]
        sample = (
            arr if rate == 1 else arr[np.random.default_rng([0, episode]).random(len(arr)) < rate]
        )
        if not len(sample):
            partials[f"{k}_exact_if_empty"] = arr
        for key, val in {
            "count": len(arr),
            "sum": shifted.sum(axis=0),
            "sumsq": np.square(shifted).sum(axis=0),
            "min": arr.min(axis=0),
            "max": arr.max(axis=0),
            "sample": sample,
        }.items():
            partials[f"{k}_{key}"] = val
    stats_path = artifacts.scratch / "stats.npz"
    np.savez(stats_path, **partials)
    return {
        "episode_uid": row["episode_uid"],
        "dataset_id": row["dataset_id"],
        "episode_index": episode,
        "files": [data_ref, artifacts.commit_file(stem + ".npz", stats_path)],
        "sizes": base64.b64encode(sizes.tobytes()).decode(),
        "implementation_digest": implementation_digest,
    }
