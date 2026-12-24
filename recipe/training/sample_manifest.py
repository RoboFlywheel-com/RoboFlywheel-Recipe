"""Evo v1 file format metadata, independent of Curator's delivery contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from recipe.common.storage import StorageRole
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.errors import StorageNotFoundError
from recipe.training.sample_statistics import validate_sample_contract, window_delta

EVO_LIBRARY_SCHEMA = 1
FINGERPRINT_FIELDS = ("parquet_files", "subsets", "meta_total_episodes", "meta_total_frames")


def source_fingerprint(jobs: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count participating LeRobot episode files and frozen source info.json totals."""
    datasets: dict[str, tuple[int, int]] = {}
    files = 0
    for job in jobs:
        info = job["dataset"]["info"]
        counts = (info["total_episodes"], info["total_frames"])
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("invalid source info.json counts")
        dataset_id = job["row"]["dataset_id"]
        if datasets.setdefault(dataset_id, counts) != counts:
            raise ValueError("source info.json changed within the sample selection")
        files += 1
    return {
        "parquet_files": files,
        "subsets": len(datasets),
        "meta_total_episodes": sum(n[0] for n in datasets.values()),
        "meta_total_frames": sum(n[1] for n in datasets.values()),
    }


def validate_created_at(value: object) -> None:
    if not isinstance(value, str):
        raise ValueError("sample created_at must be an ISO 8601 timestamp with timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("invalid sample created_at timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("sample created_at requires a timezone")


def library_created_at(artifacts: TrainingArtifacts, prefix: str) -> str:
    """Recover the first committed manifest timestamp during finalization retries."""
    import json

    location = artifacts.store.resolve(prefix + "/manifest.json", role=StorageRole.ARTIFACT)
    try:
        stat = artifacts.store.stat(location)
    except StorageNotFoundError:
        return datetime.now(timezone.utc).isoformat()
    with artifacts.store.open_reader(location, expected_version=stat.version) as stream:
        value = json.load(stream)["created_at"]
    validate_created_at(value)
    return str(value)


def validate_sample_manifest(manifest: Mapping[str, Any]) -> None:
    if (
        type(manifest.get("library_schema")) is not int
        or manifest["library_schema"] != EVO_LIBRARY_SCHEMA
    ):
        raise ValueError("unsupported sample library schema")
    version = validate_sample_contract(manifest.get("curator_library_schema"))
    delta = manifest.get("action_delta")
    if delta is not None and (
        not isinstance(delta, dict)
        or delta.get("reference") not in ("same_frame_state", "window_start_state")
        or (version == 2 and window_delta(delta))
    ):
        raise ValueError("unsupported sample action delta reference")
    if version == 3:
        horizon = manifest.get("action_horizon")
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("sample action_horizon must be positive")
        encoding = manifest["fields"]["action"]["encoding"]
        if encoding.get("delta") != delta or (
            window_delta(delta) and encoding.get("action_horizon") != horizon
        ):
            raise ValueError("sample action encoding differs from manifest")
    validate_created_at(manifest.get("created_at"))
    if not isinstance(manifest.get("library_digest"), str) or not manifest["library_digest"]:
        raise ValueError("sample library digest is missing")
    fingerprint = manifest.get("fingerprint")
    if not isinstance(fingerprint, dict) or set(fingerprint) != set(FINGERPRINT_FIELDS):
        raise ValueError("sample source fingerprint must contain four counts")
    if any(type(fingerprint[k]) is not int or fingerprint[k] < 0 for k in FINGERPRINT_FIELDS):
        raise ValueError("sample source fingerprint counts must be nonnegative integers")
    if (
        fingerprint["parquet_files"] != manifest["episode_count"]
        or fingerprint["meta_total_episodes"] < manifest["episode_count"]
        or fingerprint["meta_total_frames"] < manifest["frame_count"]
        or not 0 < fingerprint["subsets"] <= manifest["episode_count"]
    ):
        raise ValueError("sample source fingerprint differs from library coverage")
