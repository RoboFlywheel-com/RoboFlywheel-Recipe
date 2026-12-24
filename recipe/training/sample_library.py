"""Exact Manifest joins and streaming finalization of portable Evo libraries."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import platform
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common import statistics
from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionIdentity
from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import ArtifactRef, VerificationLevel
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.mix.selection import episode_key
from recipe.training.sample_config import RFW_FORMAT, TrainingSampleSpec
from recipe.training.sample_encoding import EPISODE_FIELDS, INDEX_FIELDS
from recipe.training.sample_manifest import (
    EVO_LIBRARY_SCHEMA,
    library_created_at,
    source_fingerprint,
    validate_sample_manifest,
)
from recipe.training.sample_runtime import recovered_episodes
from recipe.training.sample_semantics import sample_field_semantics
from recipe.training.sample_statistics import (
    SAMPLE_CONTRACT,
    SampleStatistics,
    validate_sample_contract,
    validate_sample_statistics,
    validate_statistics_coverage,
)

if TYPE_CHECKING:
    from recipe.training.sample_selection import SelectionPlan


def implementation_identity(sample_format: str = "evo1_pickle_v1") -> dict[str, Any]:
    import av
    from PIL import features

    result: dict[str, Any] = {
        "schema": sample_format,
        "claim_protocol": "append_journal_v1_or_legacy",
        "sample_contract": SAMPLE_CONTRACT,
        "tail": "legacy_t_plus_one",
        "pickle_protocol": 5,
        "python": platform.python_version(),
        "media_platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "ffmpeg": {k: list(v) for k, v in av.library_versions.items()},
            "libjpeg_turbo": features.version("libjpeg_turbo"),
        },
        "dependencies": {
            n: importlib.metadata.version(n) for n in ("numpy", "Pillow", "av", "pyarrow")
        },
        "implementation": {
            n: hashlib.sha256(
                (
                    Path(statistics.__file__)
                    if n == "statistics.py"
                    else Path(__file__).with_name(n)
                ).read_bytes()
            ).hexdigest()
            for n in (
                "frame_alignment.py",
                "sample_encoding.py",
                "sample_library.py",
                "sample_manifest.py",
                "sample_config.py",
                "sample_semantics.py",
                "sample_statistics.py",
                "sample_selection.py",
                "sample_runtime.py",
                "statistics.py",
            )
        },
    }

    if sample_format == RFW_FORMAT:
        if result["dependencies"]["numpy"].split(".")[0] != "1":
            raise ValueError("RFW encoding requires NumPy 1.x; install the training-rfw extra")
        result.update(tail="repeat_last_target", pickle_protocol=4, sample_contract=RFW_FORMAT)
        for filename in ("rfw_encoding.py", "rfw_library.py"):
            result["implementation"][filename] = hashlib.sha256(
                Path(__file__).with_name(filename).read_bytes()
            ).hexdigest()
    return result


def iter_jobs(
    mix: Mapping[str, Any],
    source: Mapping[str, Any],
    spec: TrainingSampleSpec,
    artifacts: TrainingArtifacts,
) -> Iterator[dict[str, Any]]:
    rows = (
        r
        for r in artifacts.iter_rows(mix["manifest"])
        if r["source_ordinal"] == source["source_ordinal"]
    )
    yield from _joined_jobs(rows, source, spec, artifacts)


def _joined_jobs(
    rows: Iterable[dict[str, Any]],
    source: Mapping[str, Any],
    spec: TrainingSampleSpec,
    artifacts: TrainingArtifacts,
) -> Generator[dict[str, Any], None, None]:
    descriptor = artifacts.read_json(source["data_descriptor"])
    binding = spec.bindings[source["source_id"]]
    indexed = iter(artifacts.iter_rows(descriptor["index"]))
    current = next(indexed, None)
    previous = None
    selection_hash = hashlib.sha256()
    ordinal = 0
    rfw_metadata = None
    rfw_dataset = None
    try:
        for row in rows:
            key = episode_key(row)
            if previous is not None and key <= previous:
                raise ValueError("sample Manifest is not canonically ordered")
            previous = key
            if (
                row["source_id"] != source["source_id"]
                or row["read_descriptor_id"] != source["data_descriptor"]["sha256"]
            ):
                raise ValueError("sample Manifest read descriptor/source mismatch")
            while current is not None and episode_key(current) < key:
                current = next(indexed, None)
            if (
                current is None
                or episode_key(current) != key
                or current["frame_count"] != row["frame_count"]
            ):
                raise ValueError("sample Manifest Episode absent from exact index")
            dataset = descriptor["datasets"][row["dataset_ordinal"]]
            if dataset["dataset_id"] != row["dataset_id"]:
                raise ValueError("sample Dataset identity differs")
            for role in ("state", "action"):
                semantics = dataset["fields"].get(binding[role], {})
                if not semantics or not 1 <= len(semantics["components"]) <= 24:
                    raise ValueError(f"invalid sample {role} field semantics/dimension")
                sample_field_semantics(dataset, binding, role, action_horizon=spec.action_horizon)
            files = json.loads(current["files_json"])
            if not set(binding["views"]) <= set(files["media"]):
                raise ValueError("sample required view absent from exact index")
            selection_hash.update(canonical_bytes(key))
            job = {"ordinal": ordinal, "row": row, "dataset": dataset, "files": files}
            if spec.format == RFW_FORMAT:
                from recipe.training.rfw_encoding import source_episodes, validate_pose_field

                if rfw_metadata is None:
                    rfw_dataset = dataset["dataset_id"]
                    rfw_metadata = source_episodes(dataset, artifacts)
                if dataset["dataset_id"] != rfw_dataset:
                    raise ValueError("one RFW source must bind one native Dataset identity")
                native, source_frames = rfw_metadata
                length, tasks = native[int(row["episode_key"])]
                if length != row["frame_count"] or (
                    binding["text_source"] == "episodes"
                    and (len(tasks) != 1 or not tasks[0].strip())
                ):
                    raise ValueError("RFW source episode length or prompt differs")
                for role in ("state", "action"):
                    validate_pose_field(dataset, binding[role])
                job["rfw"] = {
                    "prompt": tasks[0] if tasks else "",
                    "source_frames": source_frames,
                    "source_episodes": len(native),
                }
            yield job
            ordinal += 1
    finally:
        close = getattr(indexed, "close", None)
        if close is not None:
            close()
    if (
        ordinal != source["episode_count"]
        or selection_hash.hexdigest() != source["selection_digest"]
    ):
        raise ValueError("sample selection count/digest mismatch")


def read_jobs(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def freeze_jobs(
    path: Path,
    mix: Mapping[str, Any],
    source: Mapping[str, Any],
    spec: TrainingSampleSpec,
    artifacts: TrainingArtifacts,
) -> tuple[str, int, int]:
    return _write_jobs(path, iter_jobs(mix, source, spec, artifacts))


@dataclass(frozen=True)
class FrozenJobs:
    path: Path
    fingerprint: str
    episodes: int
    frames: int


def iter_mix_source_jobs(
    mix: Mapping[str, Any], spec: TrainingSampleSpec, artifacts: TrainingArtifacts
) -> Generator[tuple[Mapping[str, Any], Iterator[dict[str, Any]]], None, None]:
    """Consume each source's jobs before advancing the shared manifest cursor."""
    with closing(artifacts.iter_rows(mix["manifest"])) as manifest:
        groups = groupby(manifest, itemgetter("source_ordinal"))
        current = next(groups, None)
        for ordinal, source in enumerate(mix["sources"]):
            if source["source_ordinal"] != ordinal:
                raise ValueError("Mix source ordinals are not contiguous")
            matched = current is not None and current[0] == ordinal
            rows = current[1] if current is not None and matched else ()
            with closing(_joined_jobs(rows, source, spec, artifacts)) as jobs:
                yield source, jobs
            if matched:
                current = next(groups, None)
        if current is not None:
            raise ValueError("unexpected or unordered source in Mix manifest")


def freeze_mix_jobs(
    directory: Path, mix: Mapping[str, Any], spec: TrainingSampleSpec, artifacts: TrainingArtifacts
) -> dict[str, FrozenJobs]:
    directory.mkdir()
    plans = {}
    with closing(iter_mix_source_jobs(mix, spec, artifacts)) as sources:
        for source, jobs in sources:
            path = directory / f"{source['source_ordinal']}.jsonl"
            plans[source["source_id"]] = FrozenJobs(path, *_write_jobs(path, jobs))
    return plans


def _write_jobs(path: Path, jobs: Iterable[dict[str, Any]]) -> tuple[str, int, int]:
    fingerprint = hashlib.sha256()
    count = frames = 0
    with path.open("wb") as stream:
        for job in jobs:
            stream.write(canonical_bytes(job) + b"\n")
            # Descriptor ids include the Govern receipt; only exact data and semantics affect bytes.
            fingerprint.update(
                canonical_bytes(
                    {
                        "ordinal": job["ordinal"],
                        "episode_uid": job["row"]["episode_uid"],
                        "dataset_id": job["row"]["dataset_id"],
                        "frame_count": job["row"]["frame_count"],
                        **({"rfw": job["rfw"]} if "rfw" in job else {}),
                        "files": job["files"],
                        "fields": job["dataset"]["fields"],
                        "metadata": job["dataset"]["metadata"],
                    }
                )
            )
            count += 1
            frames += job["row"]["frame_count"]
    return fingerprint.hexdigest(), count, frames


def finalize_library(
    jobs: Path,
    checkpoint: LmdbCompletionStore,
    identity: CompletionIdentity,
    artifacts: TrainingArtifacts,
    spec: TrainingSampleSpec,
    source_id: str,
    prefix: str,
    episode_count: int,
    frame_count: int,
    implementation: Mapping[str, Any],
    *,
    selection: SelectionPlan | None = None,
    verified_catalogs: set[str] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa

    index_path = artifacts.scratch / "index.npy"
    episodes_path = artifacts.scratch / "episodes.npy"
    index = np.lib.format.open_memmap(
        index_path, mode="w+", dtype=INDEX_FIELDS, shape=(frame_count + episode_count,)
    )
    episodes = np.lib.format.open_memmap(
        episodes_path, mode="w+", dtype=EPISODE_FIELDS, shape=(episode_count,)
    )
    files_path = artifacts.scratch / "files.json"
    next_sample = next_file = missing = 0
    dimensions = None
    field_semantics: dict[str, Any] = {}
    statistics = SampleStatistics(
        action_delta=spec.bindings[source_id]["action_delta"], action_horizon=spec.action_horizon
    )
    selection_hash = hashlib.sha256()
    schema = pa.schema([("file_id", pa.int64()), ("name", pa.string()), ("ref_json", pa.string())])

    def files_rows() -> Iterator[dict[str, Any]]:
        nonlocal next_sample, next_file, dimensions, missing
        with (
            files_path.open("w") as filenames,
            closing(
                recovered_episodes(read_jobs(jobs), checkpoint, identity, artifacts, prefetch=True)
            ) as recovered,
        ):
            filenames.write("[")
            for job, result in recovered:
                if result is None:
                    raise ValueError("sample Episode completion is missing")
                statistics.add(
                    result["statistics"],
                    job["row"],
                    selection=None if selection is None else selection.for_episode(job["row"]),
                )
                selection_hash.update(canonical_bytes(episode_key(job["row"])))
                dims = (result["state_dim"], result["action_dim"])
                if dimensions is not None and dimensions != dims:
                    raise ValueError("source dimensions differ between Episodes")
                dimensions = dims
                for role in ("state", "action"):
                    semantics = sample_field_semantics(
                        job["dataset"],
                        spec.bindings[source_id],
                        role,
                        action_horizon=spec.action_horizon,
                    )
                    current = field_semantics.setdefault(
                        role, {**semantics, "transform_digests": []}
                    )
                    if (
                        current["components"] != semantics["components"]
                        or current["encoding"] != semantics["encoding"]
                    ):
                        raise ValueError("sample field semantics differ between Episodes")
                    current["transform_digests"] = sorted(
                        set(current["transform_digests"]) | set(semantics["transform_digests"])
                    )
                records = np.frombuffer(
                    base64.b64decode(result["index_b64"], validate=True), dtype=INDEX_FIELDS
                ).copy()
                if len(records) != job["row"]["frame_count"] + 1:
                    raise ValueError("Episode index coverage mismatch")
                if next_file + len(result["files"]) >= 2**32:
                    raise ValueError("Evo library file count exceeds uint32")
                records["file_id"] += next_file
                index[next_sample : next_sample + len(records)] = records
                episodes[job["ordinal"]] = (next_sample, next_sample + len(records))
                next_sample += len(records)
                missing += result["missing_prompts"]
                for ref in result["files"]:
                    filename = ref["location"]["uri"].rsplit("/", 1)[-1]
                    filenames.write(("," if next_file else "") + json.dumps(filename))
                    yield {
                        "file_id": next_file,
                        "name": filename,
                        "ref_json": canonical_bytes(ref).decode(),
                    }
                    next_file += 1
            filenames.write("]")

    catalog = artifacts.write_rows(prefix + "/file-catalog", files_rows(), schema)
    index.flush()
    episodes.flush()
    if next_sample != frame_count + episode_count:
        raise ValueError("library sample count differs from Manifest frame coverage")
    lineage_schema = pa.schema(
        [
            ("ordinal", pa.int64()),
            ("source_id", pa.string()),
            ("dataset_id", pa.string()),
            ("episode_uid", pa.string()),
            ("episode_key", pa.string()),
            ("frame_count", pa.int64()),
        ]
    )
    lineage = artifacts.write_rows(
        prefix + "/lineage",
        (
            {
                "ordinal": job["ordinal"],
                **{k: job["row"][k] for k in lineage_schema.names if k != "ordinal"},
            }
            for job in read_jobs(jobs)
        ),
        lineage_schema,
    )
    if verified_catalogs is not None:
        # All Episode shards were CONTENT checked by recovered_episode while writing catalog.
        verified_catalogs.add(digest(catalog))
    manifest = {
        "fields": field_semantics,
        "library_schema": EVO_LIBRARY_SCHEMA,
        "curator_library_schema": SAMPLE_CONTRACT,
        "created_at": library_created_at(artifacts, prefix),
        "dataset": spec.bindings[source_id]["dataset_key"],
        "source_id": source_id,
        "media_policy": "inline_jpeg",
        "image_size": spec.image_size,
        "jpeg_quality": spec.jpeg_quality,
        "action_horizon": spec.action_horizon,
        "process_source": "curator_native",
        "use_delta_action": spec.bindings[source_id]["action_delta"] is not None,
        "action_space": spec.bindings[source_id]["action_space"],
        "action_delta": spec.bindings[source_id]["action_delta"],
        "state_dim": dimensions[0] if dimensions else 0,
        "action_dim": dimensions[1] if dimensions else 0,
        "view_order": [
            spec.bindings[source_id]["view_aliases"][v] for v in spec.bindings[source_id]["views"]
        ],
        "sample_count": next_sample,
        "frame_count": frame_count,
        "statistics_counts": statistics.counts,
        "selection_digest": selection_hash.hexdigest(),
        "episode_count": episode_count,
        "failed_episodes": 0,
        "nonfinite_windows": 0,
        "missing_prompts": missing,
        "fingerprint": source_fingerprint(read_jobs(jobs)),
        "library_digest": prefix.rsplit("/", 1)[-1],
        "implementation": dict(implementation),
    }
    return {
        "kind": "sample-library",
        "sample_contract": SAMPLE_CONTRACT,
        "identity": manifest["library_digest"],
        "sample_count": next_sample,
        "episode_count": episode_count,
        "frame_count": frame_count,
        "selection_digest": manifest["selection_digest"],
        "stats": artifacts.commit_json(prefix + "/stats.json", statistics.finish(manifest)),
        "manifest": artifacts.commit_json(prefix + "/manifest.json", manifest),
        "index": artifacts.commit_file(prefix + "/index.npy", index_path),
        "episodes": artifacts.commit_file(prefix + "/episodes.npy", episodes_path),
        "files": artifacts.commit_file(prefix + "/files.json", files_path),
        "file_catalog": catalog,
        "lineage": lineage,
    }


def _verified_file_rows(
    receipt: Mapping[str, Any],
    artifacts: TrainingArtifacts,
    level: VerificationLevel = VerificationLevel.CONTENT,
    verified_catalogs: set[str] | None = None,
) -> Iterator[tuple[dict[str, Any], ArtifactRef]]:
    """Bound full-content reads by the existing deployment transfer budget."""

    def verify(raw: Mapping[str, Any]) -> ArtifactRef:
        if level is VerificationLevel.CONTENT:
            return artifacts.verify(raw)
        ref = ArtifactRef.from_dict(raw)
        _, store = artifacts.stores.select_for_uri(ref.location.uri)
        checked = store.verify(ref, level=level)
        if not checked.valid:
            raise ValueError(f"artifact identity invalid: {ref.location.uri}: {checked.message}")
        return ref

    if level not in (VerificationLevel.CONTENT, VerificationLevel.IDENTITY):
        raise ValueError("sample files require identity or full-content verification")
    rows = artifacts.iter_rows(receipt["file_catalog"])
    if verified_catalogs is not None and digest(receipt["file_catalog"]) in verified_catalogs:
        for row in rows:
            yield row, ArtifactRef.from_dict(json.loads(row["ref_json"]))
        return
    budget = artifacts.stores.transfer_budget
    if budget is None:
        for row in rows:
            yield row, verify(json.loads(row["ref_json"]))
        return

    def verify_row(row: Mapping[str, Any]) -> ArtifactRef:
        return verify(json.loads(row["ref_json"]))

    yield from budget.map_ordered(verify_row, rows, prefetch=True)


def _index_file_extents(index: Any) -> Iterator[tuple[int, int, int]]:
    """Validate bounded record batches across shards; yield each contiguous extent."""
    import numpy as np

    file_id: int | None = None
    offset = cursor = 0
    for start in range(0, len(index), 4096):
        chunk = index[start : start + 4096]
        starts = np.concatenate(
            ([0], np.flatnonzero(chunk["file_id"][1:] != chunk["file_id"][:-1]) + 1)
        )
        stops = np.concatenate((starts[1:], [len(chunk)]))
        sizes = chunk["size"].astype(np.uint64)
        # A 4096-record uint32 sum fits uint64; a carried file offset may not.
        cumulative = np.cumsum(sizes, dtype=np.uint64)
        origins = cumulative[starts] - sizes[starts]
        expected = cumulative - sizes - np.repeat(origins, stops - starts)
        first_id = int(chunk["file_id"][0])
        carry = offset if first_id == file_id else 0
        overflow = carry > int(np.iinfo(np.uint64).max) - int(expected[stops[0] - 1])
        if not overflow:
            expected[: stops[0]] += np.uint64(carry)
        invalid = np.flatnonzero((sizes == 0) | (chunk["offset"] != expected))
        first_invalid = int(invalid[0]) if len(invalid) else len(chunk)
        for group, (begin, stop) in enumerate(zip(starts, stops, strict=True)):
            current = int(chunk["file_id"][begin])
            if file_id is not None and current != file_id:
                yield file_id, cursor, offset
            # Defer a later shard's error until its preceding extents are consumed.
            if (group == 0 and overflow) or first_invalid < stop:
                raise ValueError("sample index offset/size mismatch")
            offset = int(cumulative[stop - 1]) - int(origins[group])
            if group == 0:
                offset += carry
            file_id, cursor = current, start + int(stop)
    if file_id is not None:
        yield file_id, cursor, offset


def validate_library(
    receipt: Mapping[str, Any],
    artifacts: TrainingArtifacts,
    *,
    file_verification: VerificationLevel = VerificationLevel.CONTENT,
    verified_catalogs: set[str] | None = None,
) -> None:
    if receipt.get("sample_contract") == RFW_FORMAT:
        from recipe.training.rfw_library import validate_rfw_library

        validate_rfw_library(receipt, artifacts)
        return

    import numpy as np

    value = dict(receipt)
    if value.pop("receipt_digest", None) != digest(value) or value.get("kind") != "sample-library":
        raise ValueError("sample library receipt identity mismatch")
    manifest = artifacts.read_json(receipt["manifest"])
    validate_sample_manifest(manifest)
    version = validate_sample_contract(receipt.get("sample_contract"))
    if version != manifest["curator_library_schema"]:
        raise ValueError("sample library contract differs from manifest")
    if (
        any(manifest[k] != receipt[k] for k in ("frame_count", "selection_digest"))
        or manifest["library_digest"] != receipt["identity"]
    ):
        raise ValueError("sample library statistics coverage identity differs")
    validate_sample_statistics(artifacts.read_json(receipt["stats"]), manifest)
    artifacts.verify(receipt["files"])
    with (
        artifacts.local_file(receipt["index"]) as index_path,
        artifacts.local_file(receipt["episodes"]) as episodes_path,
    ):
        index = np.load(index_path, mmap_mode="r", allow_pickle=False)
        episodes = np.load(episodes_path, mmap_mode="r", allow_pickle=False)
        try:
            if (
                index.dtype != np.dtype(INDEX_FIELDS)
                or episodes.dtype != np.dtype(EPISODE_FIELDS)
                or len(index) != receipt["sample_count"]
                or len(episodes) != receipt["episode_count"]
                or manifest["sample_count"] != len(index)
                or manifest["episode_count"] != len(episodes)
            ):
                raise ValueError("sample library index dtype/count mismatch")
            validate_statistics_coverage(
                manifest, (int(ep["stop"] - ep["start"]) - 1 for ep in episodes)
            )
            cursor = 0
            extents = iter(_index_file_extents(index))
            extent = next(extents, None)
            for file_count, (row, ref) in enumerate(
                _verified_file_rows(receipt, artifacts, file_verification, verified_catalogs)
            ):
                if row["file_id"] != file_count:
                    raise ValueError("sample file catalog is not contiguous")
                if ref.location.uri.rsplit("/", 1)[-1] != row["name"]:
                    raise ValueError("sample file name differs from reference")
                offset = 0
                matched = extent is not None and extent[0] == file_count
                if matched:
                    assert extent is not None
                    _, cursor, offset = extent
                if ref.identity is None or offset != ref.identity.size_bytes:
                    raise ValueError("sample index shard coverage mismatch")
                if matched:
                    extent = next(extents, None)
            if cursor != len(index):
                raise ValueError("sample index references absent files")
            count = frames = cursor = 0
            for row in artifacts.iter_rows(receipt["lineage"]):
                if row["ordinal"] != count or count >= len(episodes):
                    raise ValueError("sample lineage is not contiguous")
                stop = cursor + row["frame_count"] + 1
                if tuple(episodes[count]) != (cursor, stop):
                    raise ValueError("sample Episode interval differs from lineage")
                frames += row["frame_count"]
                cursor = stop
                count += 1
            if (
                count != receipt["episode_count"]
                or frames != receipt["frame_count"]
                or cursor != len(index)
            ):
                raise ValueError("sample library coverage mismatch")
        finally:
            index._mmap.close()
            episodes._mmap.close()
