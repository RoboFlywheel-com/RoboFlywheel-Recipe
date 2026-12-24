"""Publish a native RFW index over the committed Episode bins of one frozen Mix source."""

from __future__ import annotations

import base64
import itertools
import json
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionIdentity
from recipe.common.core.contracts import digest
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.training.rfw_encoding import CAPACITY, EPISODES, HORIZON, INDEX, ROLES, SHIFTS, VIEWS
from recipe.training.sample_config import RFW_FORMAT, TrainingSampleSpec
from recipe.training.sample_library import read_jobs
from recipe.training.sample_runtime import recovered_episodes


def bin_name(episode: int) -> str:
    return f"bins/chunk-{episode // 1000:03d}/episode_{episode:06d}.bin"


def _exact_quantiles(
    artifacts: TrainingArtifacts, refs: list[Mapping[str, Any]], role: int, rows: int
) -> Any:
    # The sample is empty across the selection. Partition a disk-backed array in place.
    with tempfile.TemporaryFile(dir=artifacts.scratch) as scratch:
        values = np.memmap(scratch, mode="w+", dtype=np.float64, shape=(rows, 8), order="F")
        cursor = 0
        for ref in refs:
            with artifacts.local_file(ref) as path, np.load(path, allow_pickle=False) as part:
                block = part[f"{role}_exact_if_empty"]
                size = int(part[f"{role}_count"])
                if block.shape != (size, 8) or cursor + size > rows:
                    raise ValueError("invalid RFW exact quantile population")
                values[cursor : cursor + size] = block
                cursor += size
        if cursor != rows:
            raise ValueError("incomplete RFW exact quantile population")
        return np.quantile(values, [0.01, 0.99], axis=0, overwrite_input=True)


def finalize_rfw(
    jobs: Path,
    checkpoint: LmdbCompletionStore,
    identity: CompletionIdentity,
    artifacts: TrainingArtifacts,
    spec: TrainingSampleSpec,
    source: Mapping[str, Any],
    prefix: str,
    count: int,
    frames: int,
) -> dict[str, Any]:
    with closing(recovered_episodes(read_jobs(jobs), checkpoint, identity, artifacts)) as completed:
        return write_rfw_library(completed, artifacts, spec, source, prefix, count, frames)


def write_rfw_library(
    completed: Iterator[tuple[Mapping[str, Any], dict[str, Any] | None]],
    artifacts: TrainingArtifacts,
    spec: TrainingSampleSpec,
    source: Mapping[str, Any],
    prefix: str,
    count: int,
    frames: int,
) -> dict[str, Any]:
    import pyarrow as pa

    root = artifacts.scratch
    binding = spec.bindings[source["source_id"]]
    samples = np.lib.format.open_memmap(
        root / "samples.npy", mode="w+", dtype=INDEX, shape=(frames,)
    )
    episodes = np.lib.format.open_memmap(
        root / "episodes.npy", mode="w+", dtype=EPISODES, shape=(count,)
    )
    sums, squares = np.zeros((2, 8)), np.zeros((2, 8))
    lows, highs = np.full((2, 8), np.inf), np.full((2, 8), -np.inf)
    counts = [0, 0]
    quantiles: list[list[Any]] = [[], []]
    empty_sample_refs: list[list[Mapping[str, Any]]] = [[], []]
    cursor = 0
    first = next(completed)
    dataset = first[0]["dataset"]
    context = first[0]["rfw"]

    def catalog_rows() -> Any:
        nonlocal cursor
        previous = -1
        with (root / "files.json").open("w") as names:
            names.write("[")
            for i, (job, res) in enumerate(itertools.chain((first,), completed)):
                if res is None:
                    raise ValueError("RFW episode completion is missing")
                ep = int(job["row"]["episode_key"])
                n = job["row"]["frame_count"]
                sizes = np.frombuffer(base64.b64decode(res["sizes"], validate=True), dtype="<u4")
                data, stats = res["files"]
                if (
                    ep <= previous
                    or res["episode_index"] != ep
                    or res["episode_uid"] != job["row"]["episode_uid"]
                    or len(sizes) != n
                    or not sizes.all()
                    or int(sizes.sum(dtype=np.uint64)) != data["size_bytes"]
                ):
                    raise ValueError("RFW episode coverage or bin size differs")
                offsets = samples[cursor : cursor + n]
                offsets["size"] = sizes
                offsets["offset"][0] = 0
                np.cumsum(sizes[:-1], dtype=np.uint64, out=offsets["offset"][1:])
                episodes[i] = (i, cursor, n, ep)
                cursor += n
                previous = ep
                with artifacts.local_file(stats) as path, np.load(path, allow_pickle=False) as part:
                    for k in range(2):
                        if int(part[f"{k}_count"]) != n * (1 if k == 0 else HORIZON):
                            raise ValueError("RFW statistics population differs")
                        counts[k] += int(part[f"{k}_count"])
                        sums[k] += part[f"{k}_sum"]
                        squares[k] += part[f"{k}_sumsq"]
                        lows[k] = np.minimum(lows[k], part[f"{k}_min"])
                        highs[k] = np.maximum(highs[k], part[f"{k}_max"])
                        draws = part[f"{k}_sample"]
                        if len(draws):
                            quantiles[k].append(draws)
                            empty_sample_refs[k].clear()
                        elif not quantiles[k]:
                            empty_sample_refs[k].append(stats)
                name = bin_name(ep)
                names.write(("," if i else "") + json.dumps(name))
                yield {
                    "name": name,
                    "episode_uid": res["episode_uid"],
                    "ref_json": json.dumps(data),
                }
            names.write("]")

    catalog = artifacts.write_rows(
        prefix + "/file-catalog",
        catalog_rows(),
        pa.schema([("name", pa.string()), ("episode_uid", pa.string()), ("ref_json", pa.string())]),
    )
    samples.flush()
    episodes.flush()
    if cursor != frames or counts != [frames, frames * HORIZON]:
        raise ValueError("RFW frozen Mix coverage differs")
    norm = {}
    for k, role in enumerate(ROLES):
        mean = sums[k] / counts[k]
        if quantiles[k]:
            draws = np.concatenate(quantiles[k])
            q = np.quantile(draws.astype(np.float64), [0.01, 0.99], axis=0)
        else:
            q = _exact_quantiles(artifacts, empty_sample_refs[k], k, counts[k])
        norm[role] = {
            "count": counts[k],
            "mean": (mean + SHIFTS[role]).tolist(),
            "std": np.sqrt(np.maximum(squares[k] / counts[k] - mean**2, 0)).tolist(),
            "min": lows[k].tolist(),
            "max": highs[k].tolist(),
            "q01": q[0].tolist(),
            "q99": q[1].tolist(),
        }
    source_frames = context["source_frames"]
    partial = count != context["source_episodes"]
    contract = {
        "source": dataset["dataset_uri"],
        "aligned": dataset["dataset_uri"],
        "target_version": binding["target_version"],
        "action_horizon": 50,
        "tail_policy": "repeat_last_target",
        "rotation_representation": "quaternion_wxyz",
        "action_reference": "chunk_start_state",
        "action_offset": 0,
        "view_order": list(VIEWS),
        "view_map": dict(zip(VIEWS, binding["views"], strict=True)),
        "text_source": binding["text_source"],
        "text_field": binding.get("text_field"),
        "cache_image_transforms": {},
    }
    library_id = prefix.rsplit("/", 1)[-1]
    manifest = {
        "rfw_index_schema": 1,
        "kind": "lerobot_rfw_cache",
        "data_root": ".",
        "sample_count": frames,
        "episode_count": count,
        "record": {
            "action_key": "action_abs",
            "action_representation": "absolute",
            "action_horizon": 50,
            "view_order": list(VIEWS),
        },
        "contract": contract,
        "image": {
            "geometry": "pad_square_resize_256",
            "size": [256, 256],
            "online_unmirror": False,
            "policy": "center_black_pad_then_bicubic_resize",
        },
        "mask_action_rotation": False,
        "norm_stats": norm,
        "stats_provenance": {
            "method": "seeded_threshold_bernoulli",
            "seed": 0,
            "capacity": CAPACITY,
            "rows": dict(zip(ROLES, (source_frames, source_frames * HORIZON), strict=True)),
            "rate": {
                r: min(1.0, CAPACITY / (source_frames * (1 if k == 0 else HORIZON)))
                for k, r in enumerate(ROLES)
            },
            "shift": {r: v.tolist() for r, v in SHIFTS.items()},
        },
        "source": {
            "source_root": dataset["dataset_uri"],
            "build_id": library_id,
            "arm": binding["arm_key"],
            "dataset_key": binding["dataset_key"],
            "jpeg_quality": 90,
            "numpy_version": np.__version__,
        },
        "fingerprint": library_id,
        "partial": partial,
    }
    exact_roles = [role for k, role in enumerate(ROLES) if empty_sample_refs[k]]
    if exact_roles:
        manifest["stats_provenance"]["exact_quantile_fallback_roles"] = exact_roles
    if partial:
        manifest["source"]["episode_subset"] = episodes["episode_index"].tolist()
    return {
        "kind": "rfw-library",
        "identity": library_id,
        "sample_contract": RFW_FORMAT,
        "binding": spec.encoding_dict()["bindings"][source["source_id"]],
        "selection_digest": source["selection_digest"],
        "source_id": source["source_id"],
        "sample_count": frames,
        "frame_count": frames,
        "episode_count": count,
        "catalog": catalog,
        "manifest": artifacts.commit_json(prefix + "/manifest.json", manifest),
        "stats": artifacts.commit_json(prefix + "/stats.json", norm),
        **{
            key: artifacts.commit_file(prefix + "/" + name, root / name)
            for key, name in (
                ("index", "samples.npy"),
                ("episodes", "episodes.npy"),
                ("files", "files.json"),
            )
        },
    }


def validate_rfw_library(receipt: Mapping[str, Any], artifacts: TrainingArtifacts) -> None:
    value = dict(receipt)
    if value.pop("receipt_digest", None) != digest(value) or value.get("kind") != "rfw-library":
        raise ValueError("invalid RFW library receipt")
    manifest = artifacts.read_json(value["manifest"])
    if (
        value["sample_contract"] != RFW_FORMAT
        or manifest["fingerprint"] != value["identity"]
        or manifest["norm_stats"] != artifacts.read_json(value["stats"])
        or manifest["source"]["dataset_key"] != value["binding"]["dataset_key"]
        or manifest["sample_count"] != value["frame_count"]
        or value["sample_count"] != value["frame_count"]
        or manifest["episode_count"] != value["episode_count"]
    ):
        raise ValueError("RFW library metadata differs")
    for k, role in enumerate(ROLES):
        if manifest["norm_stats"][role]["count"] != value["frame_count"] * (
            1 if k == 0 else HORIZON
        ):
            raise ValueError("RFW statistics counts differ")
    with (
        artifacts.local_file(value["index"]) as ip,
        artifacts.local_file(value["episodes"]) as ep,
        artifacts.local_file(value["files"]) as fp,
    ):
        idx = np.load(ip, mmap_mode="r", allow_pickle=False)
        episodes = np.load(ep, mmap_mode="r", allow_pickle=False)
        names = json.loads(fp.read_bytes())
        if (
            idx.dtype != INDEX
            or episodes.dtype != EPISODES
            or len(idx) != value["frame_count"]
            or len(episodes) != value["episode_count"]
        ):
            raise ValueError("invalid RFW index dtype/count")
        cursor = 0
        previous = -1
        for i, (row, name, item) in enumerate(
            zip(episodes, names, artifacts.iter_rows(value["catalog"]), strict=True)
        ):
            start, n, index = int(row["start"]), int(row["length"]), int(row["episode_index"])
            if (
                i != row["file_id"]
                or start != cursor
                or n < 1
                or index <= previous
                or name != bin_name(index)
                or item["name"] != name
            ):
                raise ValueError("invalid RFW episode coverage/name")
            records = idx[start : start + n]
            ref = json.loads(item["ref_json"])
            if (
                len(records) != n
                or not records["size"].all()
                or int(records["offset"][0]) != 0
                or not np.array_equal(
                    records["offset"][1:], np.cumsum(records["size"][:-1], dtype=np.uint64)
                )
                or int(records["size"].sum(dtype=np.uint64)) != ref["size_bytes"]
            ):
                raise ValueError("RFW offsets do not cover episode bin")
            artifacts.verify(ref)
            previous, cursor = index, start + n
        if cursor != len(idx):
            raise ValueError("incomplete RFW native index")
