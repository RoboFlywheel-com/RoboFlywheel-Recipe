"""CPU-only, per-source displacement statistics derived from immutable trace shards."""

from __future__ import annotations

import hashlib
import heapq
import tempfile
from collections.abc import Generator, Iterator, Mapping
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from recipe.common.core.contracts import digest
from recipe.common.sorting import TrainingResources
from recipe.common.storage.artifacts import TrainingArtifacts, exclusive_claim

VERSION = "trace-normstats/v1"
SAMPLE_CAP = 200_000
METRICS = ("mean", "std", "min", "max", "q01", "q99")
ALGORITHM = {
    "version": VERSION,
    "target": "float32(uvz-anchor_uvz)",
    "mask": "valid&anchor_valid&isfinite(uvz).all(-1)",
    "order": "frozen_episode,anchor,point,horizon",
    "episode_sample_cap": SAMPLE_CAP,
    "sampling": "numpy.default_rng(0).choice(M,cap,replace=False)",
    "accumulation": "float64-chan-episode-order",
    "std_ddof": 0,
    "quantile": "exact-linear-on-capped-episode-samples",
    "scale": "maximum(abs(q99-q01)/2,1e-3)",
}


def normstats_implementation() -> dict[str, Any]:
    return {
        **ALGORITHM,
        "numpy": np.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def validate_vectors(value: Mapping[str, Any]) -> None:
    if set(value) != set(METRICS):
        raise ValueError("trace normstats metrics are incomplete")
    arrays = {key: np.asarray(value[key], dtype=np.float64) for key in METRICS}
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("trace normstats must contain finite three-axis vectors")
    if (
        (arrays["std"] < 0).any()
        or (arrays["min"] > arrays["q01"]).any()
        or (arrays["q01"] > arrays["q99"]).any()
        or (arrays["q99"] > arrays["max"]).any()
    ):
        raise ValueError("trace normstats range is invalid")


def _sorted_values(stream: BinaryIO, block_size: int) -> Iterator[float]:
    while (block := np.fromfile(stream, dtype=np.float64, count=block_size)).size:
        yield from block
        del block


def _axis_quantiles(path: Path, count: int, resources: TrainingResources) -> np.ndarray:
    """Exact linear quantiles for one float64 axis, using bounded binary runs."""
    slots = max(1, resources.sort_budget_bytes // 8)
    if path.stat().st_size != count * 8:
        raise ValueError("trace normstats sorted population differs")
    if count <= slots:
        return np.quantile(np.fromfile(path, dtype=np.float64), [0.01, 0.99], overwrite_input=True)

    runs: list[Path] = []
    with path.open("rb") as stream:
        while (values := np.fromfile(stream, dtype=np.float64, count=slots)).size:
            values.sort()
            run = path.with_suffix(f".run-{len(runs)}")
            values.tofile(run)
            runs.append(run)
            del values
    fan_in = max(2, min(resources.merge_fan_in, slots - 1))
    generation = 0
    while len(runs) > 1:
        following = []
        for i in range(0, len(runs), fan_in):
            parts = runs[i : i + fan_in]
            if len(parts) == 1:
                following.append(parts[0])
                continue
            target = path.with_suffix(f".merge-{generation}-{i}")
            block = max(1, min(65536, slots // (len(parts) + 1)))
            size = sum(part.stat().st_size for part in parts) // 8
            with ExitStack() as opened, target.open("wb") as output:
                streams = [opened.enter_context(part.open("rb")) for part in parts]
                merged = heapq.merge(*(_sorted_values(fp, block) for fp in streams))
                for start in range(0, size, block):
                    np.fromiter(merged, dtype=np.float64, count=min(block, size - start)).tofile(
                        output
                    )
            following.append(target)
            for part in parts:
                part.unlink()
        runs = following
        generation += 1

    result = []
    with runs[0].open("rb") as final:
        for fraction in (0.01, 0.99):
            pos = fraction * (count - 1)
            lo, hi = int(np.floor(pos)), int(np.ceil(pos))
            final.seek(lo * 8)
            pair = np.fromfile(final, dtype=np.float64, count=hi - lo + 1)
            result.append(np.quantile(pair, pos - lo))
    runs[0].unlink()
    return np.asarray(result)


def compute_trace_statistics(
    rows: Iterator[Mapping[str, Any]], *, scratch: Path, resources: TrainingResources
) -> dict[str, Any]:
    """Compute capped-episode statistics with bounded buffers and exact disk-sorted quantiles.

    Rows must be in frozen Episode/anchor order, without terminal samples. Empty Episodes
    contribute no points; an entirely unsupervised source fails before publication.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="normstats-", dir=scratch) as directory:
        root = Path(directory)
        episode_path = root / "episode.bin"
        axes = [root / f"axis-{axis}.bin" for axis in range(3)]
        count = raw_count = episodes = empty_episodes = frames = 0
        mean, m2 = np.zeros(3), np.zeros(3)
        minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
        uid: str | None = None
        anchor = episode_count = 0
        with episode_path.open("w+b") as episode, ExitStack() as opened:
            selected = [opened.enter_context(path.open("wb")) for path in axes]

            def finish_episode() -> None:
                nonlocal count, raw_count, episodes, empty_episodes, mean, m2, minimum, maximum
                episodes += 1
                raw_count += episode_count
                if not episode_count:
                    empty_episodes += 1
                    return
                episode.flush()
                mapped = np.memmap(
                    episode_path, dtype="float32", mode="r", shape=(episode_count, 3)
                )
                try:
                    if episode_count > SAMPLE_CAP:
                        indices = np.random.default_rng(0).choice(
                            episode_count, SAMPLE_CAP, replace=False
                        )
                        values = mapped[indices].astype(np.float64)
                    else:
                        values = np.array(mapped, dtype=np.float64)
                finally:
                    mapped._mmap.close()
                n = len(values)
                block_mean = values.mean(axis=0)
                delta = block_mean - mean
                m2 += ((values - block_mean) ** 2).sum(axis=0) + delta**2 * count * n / (count + n)
                mean += delta * n / (count + n)
                count += n
                minimum = np.minimum(minimum, values.min(axis=0))
                maximum = np.maximum(maximum, values.max(axis=0))
                for axis, output in enumerate(selected):
                    np.ascontiguousarray(values[:, axis]).tofile(output)

            for row in rows:
                current = row["episode_uid"]
                if not isinstance(current, str) or not current:
                    raise ValueError("trace normstats requires an Episode identity")
                if current != uid:
                    if uid is not None:
                        finish_episode()
                    episode.seek(0)
                    episode.truncate()
                    uid, anchor, episode_count = current, 0, 0
                if row["data_frame_index"] != anchor:
                    raise ValueError("trace normstats anchors must be consecutive real frames")
                uvz, anc = row["uvz"], row["anchor_uvz"]
                valid, av = row["valid"], row["anchor_valid"]
                if (
                    uvz.shape != (256, 50, 3)
                    or anc.shape != (256, 3)
                    or valid.shape != (256, 50)
                    or av.shape != (256,)
                    or uvz.dtype != np.float32
                    or anc.dtype != np.float32
                    or not np.isfinite(anc).all()
                    or not np.isin(valid, (0, 1)).all()
                    or not np.isin(av, (0, 1)).all()
                ):
                    raise ValueError("invalid trace normstats input shape/dtype/mask/anchor")
                mask = valid.astype(bool) & av[:, None].astype(bool) & np.isfinite(uvz).all(-1)
                values = (uvz - anc[:, None, :])[mask]
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite valid trace displacement")
                values.tofile(episode)
                episode_count += len(values)
                frames += 1
                anchor += 1
            if uid is not None:
                finish_episode()
        if not count:
            raise ValueError("trace normstats has no valid displacements")

        quantiles = np.stack(
            [_axis_quantiles(path, count, resources) for path in axes], axis=1
        ).tolist()
        metrics = {
            "mean": mean.tolist(),
            "std": np.sqrt(m2 / count).tolist(),
            "min": minimum.tolist(),
            "max": maximum.tolist(),
            "q01": quantiles[0],
            "q99": quantiles[1],
        }
        validate_vectors(metrics)
        return {
            "trace": metrics,
            "counts": {
                "episodes": episodes,
                "frames": frames,
                "empty_episodes": empty_episodes,
                "valid_displacements": raw_count,
                "sampled": count,
            },
        }


def validate_trace_statistics(
    value: Mapping[str, Any], trace: Mapping[str, Any], implementation: Mapping[str, Any]
) -> None:
    unsigned = dict(value)
    if (
        unsigned.pop("receipt_digest", None) != digest(unsigned)
        or value.get("schema_version") != "1"
        or set(value) != {"trace", "_trace_meta", "schema_version", "receipt_digest"}
    ):
        raise ValueError("invalid trace normstats object signature")
    if any(implementation.get(key) != expected for key, expected in ALGORITHM.items()):
        raise ValueError("unsupported trace normstats fields/algorithm")
    meta = value.get("_trace_meta", {})
    expected = {
        "trace_receipt_digest": trace["receipt_digest"],
        "implementation": dict(implementation),
    }
    if (
        meta.get("version") != VERSION
        or meta.get("inputs") != expected
        or meta.get("identity") != digest(expected)
        or meta.get("source_id") != trace["source_id"]
        or meta.get("selection_digest") != trace["selection_digest"]
    ):
        raise ValueError("trace normstats provenance differs")
    counts = meta.get("counts", {})
    if (
        any(
            type(counts.get(k)) is not int
            for k in ("episodes", "frames", "empty_episodes", "valid_displacements", "sampled")
        )
        or counts["episodes"] != trace["episode_count"]
        or counts["frames"] != trace["frame_count"]
        or not 0 <= counts["empty_episodes"] < counts["episodes"]
        or not 0 < counts["sampled"] <= counts["valid_displacements"]
        or counts["sampled"] > SAMPLE_CAP * (counts["episodes"] - counts["empty_episodes"])
        or counts["valid_displacements"] > counts["frames"] * 256 * 50
    ):
        raise ValueError("trace normstats coverage/counts differ")
    validate_vectors(value["trace"])


def build_trace_statistics(
    trace: Mapping[str, Any], artifacts: TrainingArtifacts
) -> dict[str, Any]:
    """Publish a single immutable statistics object; recovery never requires GPU inference."""
    from recipe.training.trace_storage import read_trace_row, validate_trace_receipt

    validate_trace_receipt(trace, artifacts)
    implementation = normstats_implementation()
    inputs = {"trace_receipt_digest": trace["receipt_digest"], "implementation": implementation}
    identity = digest(inputs)
    prefix = f"roboflywheel/training_samples/trace_normstats/{identity}"
    with exclusive_claim(
        artifacts.store, prefix + "/claim.json", identity, append_journal=True
    ) as owned:
        existing = artifacts.load_key(prefix + "/stats.json")
        if existing is not None:
            validate_trace_statistics(existing, trace, implementation)
            return artifacts.commit_json(prefix + "/stats.json", existing)

        def rows() -> Generator[dict[str, Any], None, None]:
            import pyarrow.parquet as pq

            for shard in trace["shards"]:
                with (
                    artifacts.local_file(shard["artifact"]) as path,
                    pq.ParquetFile(path) as parquet,
                ):
                    for group in range(parquet.num_row_groups):
                        yield read_trace_row(parquet, group)

        with closing(rows()) as values:
            result = compute_trace_statistics(
                values, scratch=artifacts.scratch, resources=artifacts.resources
            )
        value = {
            "schema_version": "1",
            "trace": result["trace"],
            "_trace_meta": {
                "version": VERSION,
                "identity": identity,
                "inputs": inputs,
                "source_id": trace["source_id"],
                "selection_digest": trace["selection_digest"],
                "counts": result["counts"],
            },
        }
        value["receipt_digest"] = digest(value)
        validate_trace_statistics(value, trace, implementation)
        owned()
        return artifacts.commit_json(prefix + "/stats.json", value)


def combine_normstats(base: Mapping[str, Any], trace: Mapping[str, Any]) -> dict[str, Any]:
    """Return an external stats_path document without changing the raw-library contract."""
    if "trace" in base or "_trace_meta" in base:
        raise ValueError("base sample statistics already contain trace")
    return {**base, "trace": trace["trace"], "_trace_meta": trace["_trace_meta"]}
