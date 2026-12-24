"""Explicit retention of existing committed governance inputs for a consumer."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.common.core.errors import DataInvariantError
from recipe.common.observability.common.storage import write_json_object_atomic

_FILE = "retained-results.json"
_SCHEMA = "governance-result-access/v1"
_FIELDS = {
    "schema_version",
    "consumer_id",
    "run_id",
    "checkpoint_root",
    "plan_root",
    "sql_root",
    "defer_rows",
    "map_size",
    "shared_datasets",
    "released",
}


def validate_consumer(value: str | None) -> str | None:
    if value is not None and (
        not isinstance(value, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) is None
    ):
        raise ValueError("result_consumer must be a nonempty safe identifier")
    return value


def _validate_descriptor(value: Any, directory: Path) -> dict[str, Any]:
    path = directory / _FILE
    if (
        not isinstance(value, dict)
        or set(value) != _FIELDS
        or value.get("schema_version") != _SCHEMA
        or any(
            type(value.get(name)) is not bool
            for name in ("released", "defer_rows", "shared_datasets")
        )
        or type(value.get("map_size")) is not int
        or value["map_size"] <= 0
    ):
        raise DataInvariantError(f"invalid retained result descriptor: {path}")
    try:
        validate_consumer(value["consumer_id"])
        if value["consumer_id"] is None:
            raise ValueError("missing consumer")
        for name in ("checkpoint_root", "sql_root", "plan_root"):
            raw = value[name]
            if name == "plan_root" and raw is None:
                continue
            if not isinstance(raw, str) or not Path(raw).is_absolute() or "://" in raw:
                raise ValueError(f"invalid {name}")
        canonical = checkpoint_run_directory(value["checkpoint_root"], run_id=value["run_id"])
        if canonical.resolve() != directory.resolve():
            raise ValueError("descriptor is outside its checkpoint Run")
    except (TypeError, ValueError) as error:
        raise DataInvariantError(f"invalid retained result descriptor: {path}") from error
    return value


def load_retained_results(directory: Path) -> dict[str, Any] | None:
    path = directory / _FILE
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    return _validate_descriptor(value, directory)


def result_inputs_retained(directory: Path) -> bool:
    value = load_retained_results(directory)
    return value is not None and not value["released"]


def register_retained_results(
    directory: Path,
    *,
    consumer_id: str,
    run_id: str,
    checkpoint_root: Path,
    plan_root: Path | None,
    sql_root: Path,
    defer_rows: bool,
    map_size: int,
    shared_datasets: bool = False,
) -> None:
    """Pin existing inputs, without copying rows or recording Task completion."""
    validate_consumer(consumer_id)
    value: dict[str, Any] = {
        "schema_version": _SCHEMA,
        "consumer_id": consumer_id,
        "run_id": run_id,
        "checkpoint_root": str(checkpoint_root.resolve()),
        "plan_root": None if plan_root is None else str(plan_root.resolve()),
        "sql_root": str(sql_root.resolve()),
        "defer_rows": defer_rows,
        "map_size": map_size,
        "shared_datasets": shared_datasets,
        "released": False,
    }
    _validate_descriptor(value, directory)
    previous = load_retained_results(directory)
    if previous is not None:
        if {**previous, "released": False} != value:
            raise DataInvariantError("retained governance input identity or consumer differs")
        return
    directory.mkdir(parents=True, exist_ok=True)
    write_json_object_atomic(directory / _FILE, value)


def release_retained_results(directory: Path, *, consumer_id: str) -> Mapping[str, Any]:
    """Release a completed Run's pin; callers must first finish their own readers."""
    from recipe.govern.checkpoint.run import load_run_checkpoint

    value = load_retained_results(directory)
    if value is None:
        raise FileNotFoundError(directory / _FILE)
    if value["consumer_id"] != consumer_id:
        raise DataInvariantError("result consumer differs")
    record = load_run_checkpoint(Path(value["checkpoint_root"]), run_id=value["run_id"])
    if record is None or record.status != "finalized":
        raise DataInvariantError("cannot release governance inputs before Run finalization")
    if not value["released"]:
        write_json_object_atomic(directory / _FILE, {**value, "released": True})
    return value
