"""Evo cache record encoding, independent of the scheduler and output routing."""

from __future__ import annotations

import base64
import io
import json
import pickle
import struct
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

from recipe.common.core.contracts import digest
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.mix.consume import source_file
from recipe.training.frame_alignment import select_frames
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_statistics import episode_statistics

INDEX_FIELDS = [("file_id", "<u4"), ("offset", "<u8"), ("size", "<u4")]
EPISODE_FIELDS = [("start", "<u8"), ("stop", "<u8")]


def _jpeg_spool(
    reference: Mapping[str, Any],
    timestamps: Any,
    directory: Path,
    spec: TrainingSampleSpec,
    artifacts: TrainingArtifacts,
    *,
    timestamp_dtype: str = "float64",
) -> None:
    import av
    from PIL import Image

    directory.mkdir()
    with (
        (directory / "frames.bin").open("wb") as spool,
        source_file(reference, artifacts) as video,
        av.open(str(video)) as container,
    ):

        def frames() -> Iterator[tuple[int, float, Any]]:
            for index, frame in enumerate(container.decode(video=0)):
                yield index, float("nan") if frame.time is None else frame.time, frame

        jpeg = b""
        current_frame = None
        for _, _, frame in select_frames(frames(), timestamps, timestamp_dtype=timestamp_dtype):
            if frame is not current_frame:
                output = io.BytesIO()
                rgb_frame = frame.reformat(format="rgb24")
                plane = rgb_frame.planes[0]
                # Preserve the RGB conversion and stride without packing every row
                # or copying the full image again before the unchanged resize.
                image = Image.frombytes(
                    "RGB",
                    (rgb_frame.width, rgb_frame.height),
                    plane,
                    "raw",
                    "RGB",
                    plane.line_size,
                    1,
                )
                image.resize((spec.image_size, spec.image_size), Image.Resampling.BICUBIC).save(
                    output, format="JPEG", quality=spec.jpeg_quality
                )
                jpeg, current_frame = output.getvalue(), frame
            if len(jpeg) >= 2**32:
                raise ValueError("temporary JPEG exceeds uint32 record size")
            spool.write(struct.pack("<I", len(jpeg)))
            spool.write(jpeg)


def _read_jpeg(stream: BinaryIO) -> bytes:
    header = stream.read(4)
    if len(header) != 4:
        raise ValueError("temporary JPEG spool has a truncated length")
    size = struct.unpack("<I", header)[0]
    payload = stream.read(size)
    if not size or len(payload) != size:
        raise ValueError("temporary JPEG spool has an empty or truncated payload")
    return payload


def encode_episode(
    job: Mapping[str, Any],
    spec: TrainingSampleSpec,
    artifacts: TrainingArtifacts,
    *,
    prefix: str,
    shard_bytes: int,
) -> dict[str, Any]:
    """Commit compressed record shards and return only bounded Episode index metadata."""
    import numpy as np
    import pyarrow.parquet as pq

    from recipe.training.sample_library import implementation_identity

    implementation_digest = digest(implementation_identity())

    row, dataset, files = job["row"], job["dataset"], job["files"]
    binding = spec.bindings[row["source_id"]]
    count = row["frame_count"]
    if type(count) is not int or count <= 0:
        raise ValueError("Samples requires nonempty Episodes")
    with source_file(files["data"], artifacts) as path:
        available = pq.read_schema(path).names
        names = [binding["state"], binding["action"], "timestamp"]
        if "task_index" in available:
            names.append("task_index")
        table = pq.read_table(path, columns=list(dict.fromkeys(names)))
    if table.num_rows != count:
        raise ValueError("sample payload frame count differs from Manifest")
    arrays = {}
    for role in ("state", "action"):
        values = np.asarray(table[binding[role]].to_pylist(), dtype=np.float64)
        width = len(dataset["fields"][binding[role]]["components"])
        if values.shape != (count, width) or width > 24 or not np.isfinite(values).all():
            raise ValueError(f"invalid {role} shape or values in {row['episode_uid']}")
        arrays[role] = values
    source_times = table["timestamp"].to_numpy()
    timestamp_dtype = "float32" if source_times.dtype == np.float32 else "float64"
    timestamps = np.asarray(source_times, dtype=np.float64)
    if (
        timestamps.shape != (count,)
        or not np.isfinite(timestamps).all()
        or (np.diff(timestamps) < 0).any()
    ):
        raise ValueError("invalid sample timestamps")
    tasks_reference = next(
        (s for s in dataset["metadata"] if s["uri"].endswith("/meta/tasks.jsonl")), None
    )
    if tasks_reference is None:
        raise ValueError("exact tasks.jsonl is absent from Dataset metadata closure")
    tasks = {}
    with source_file(tasks_reference, artifacts) as path:
        for line in path.open(encoding="utf-8"):
            task = json.loads(line)
            tasks[task["task_index"]] = task["task"]
    task_indexes = (
        table["task_index"].to_pylist() if "task_index" in table.column_names else [None] * count
    )
    references: list[dict[str, Any]] = []
    delta = binding["action_delta"]
    if delta is not None and delta["reference"] == "same_frame_state":
        ai, si = delta["action_indices"], delta["state_indices"]
        arrays["action"][:, ai] -= arrays["state"][:, si]
        if not np.isfinite(arrays["action"]).all():
            raise ValueError("sample delta produced nonfinite values")
    aliases = binding["view_aliases"]
    statistics = episode_statistics(
        row,
        arrays,
        action_delta=delta,
        action_horizon=spec.action_horizon,
        selection=job.get("statistics_selection"),
    )
    index_bytes = bytearray()
    missing_prompts = 0
    with tempfile.TemporaryDirectory(dir=artifacts.scratch) as temporary, ExitStack() as readers:
        directory = Path(temporary)
        for ordinal, view in enumerate(binding["views"]):
            if view not in files["media"]:
                raise ValueError(f"required view missing: {view}")
            _jpeg_spool(
                files["media"][view],
                timestamps,
                directory / str(ordinal),
                spec,
                artifacts,
                timestamp_dtype=timestamp_dtype,
            )
        jpeg_readers = [
            readers.enter_context((directory / str(v) / "frames.bin").open("rb"))
            for v in range(len(binding["views"]))
        ]
        images = {}
        shard = directory / "records.bin"
        stream = shard.open("wb")
        try:
            for t in range(count + 1):
                anchor = min(t, count - 1)
                prompt = tasks.get(task_indexes[anchor], "")
                if not isinstance(prompt, str):
                    raise ValueError("task prompt must be text")
                missing_prompts += int(not prompt)
                action_indices = np.minimum(np.arange(t, t + spec.action_horizon), count - 1)
                actions = arrays["action"][action_indices].copy()
                if delta is not None and delta["reference"] == "window_start_state":
                    actions[:, delta["action_indices"]] -= arrays["state"][
                        anchor, delta["state_indices"]
                    ]
                if not np.isfinite(actions).all():
                    raise ValueError("sample delta produced nonfinite values")
                # Read in sample order; the extra terminal sample repeats the last images.
                if t < count:
                    images = {
                        aliases[view]: _read_jpeg(reader)
                        for view, reader in zip(binding["views"], jpeg_readers, strict=True)
                    }
                record = {
                    "dataset_key": binding["dataset_key"],
                    "prompt": prompt,
                    "state": arrays["state"][anchor].tolist(),
                    "action": actions.tolist(),
                    "view_order": [aliases[v] for v in binding["views"]],
                    "image_bytes": images,
                }
                payload = pickle.dumps(record, protocol=5)
                if len(payload) >= 2**32:
                    raise ValueError("sample record exceeds Evo uint32 index size")
                if stream.tell() and stream.tell() + len(payload) > shard_bytes:
                    stream.close()
                    references.append(
                        artifacts.commit_file(
                            f"{prefix}/data_{job['ordinal']:08d}_{len(references):03d}.bin", shard
                        )
                    )
                    stream = shard.open("wb")
                index_bytes.extend(
                    struct.pack("<IQI", len(references), stream.tell(), len(payload))
                )
                stream.write(payload)
            if any(reader.read(1) for reader in jpeg_readers):
                raise ValueError("temporary JPEG spool has unexpected trailing records")
            stream.close()
            references.append(
                artifacts.commit_file(
                    f"{prefix}/data_{job['ordinal']:08d}_{len(references):03d}.bin", shard
                )
            )
        finally:
            stream.close()
    return {
        "implementation_digest": implementation_digest,
        "statistics": statistics,
        "episode_uid": row["episode_uid"],
        "dataset_id": row["dataset_id"],
        "frame_count": count,
        "sample_count": count + 1,
        "index_b64": base64.b64encode(index_bytes).decode("ascii"),
        "files": references,
        "missing_prompts": missing_prompts,
        "state_dim": arrays["state"].shape[1],
        "action_dim": arrays["action"].shape[1],
    }
