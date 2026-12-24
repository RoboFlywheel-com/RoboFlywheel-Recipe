"""Shared local-path validation for checkpoint storage."""

from __future__ import annotations

import os
import re
from pathlib import Path

_URI_PATH_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:/")
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_CHECKPOINT_DATABASE_FILENAME = "checkpoint.mdb"


def normalize_local_checkpoint_path(checkpoint_path: str | Path) -> Path:
    """Return a local checkpoint path and reject URI-shaped values."""

    raw_path = os.fspath(checkpoint_path)
    if "://" in raw_path or _URI_PATH_PATTERN.match(raw_path):
        raise ValueError("checkpoint_path must be a local filesystem path, not a URI")
    return Path(raw_path)


def checkpoint_run_key(run_id: str) -> str:
    """Return the validated logical run ID used as its directory name."""

    if (
        not isinstance(run_id, str)
        or _RUN_ID_PATTERN.fullmatch(run_id) is None
        or run_id.startswith(".")
    ):
        raise ValueError(
            "run_id must be 1-128 path-safe characters [A-Za-z0-9._-] and not start with '.'"
        )
    return run_id


def checkpoint_run_directory(checkpoint_path: str | Path, *, run_id: str) -> Path:
    """Return the canonical active-checkpoint directory for one logical run."""

    root = normalize_local_checkpoint_path(checkpoint_path).absolute()
    run_key = checkpoint_run_key(run_id)
    directory = root / run_key
    legacy_directory = root / ".curator_metadata" / "runs" / run_key
    reject_legacy_run_layout(
        directory=directory,
        legacy_directory=legacy_directory,
        layout_name="checkpoint",
        run_id=run_key,
    )
    return directory


def reject_legacy_run_layout(
    *,
    directory: Path,
    legacy_directory: Path,
    layout_name: str,
    run_id: str,
    error: type[Exception] = ValueError,
) -> None:
    if not legacy_directory.exists():
        return
    if directory.exists():
        raise error(
            f"{layout_name} layout conflict for run_id {run_id!r}: canonical directory "
            f"{directory} and legacy directory {legacy_directory} both exist"
        )
    raise error(
        f"legacy {layout_name} layout detected for run_id {run_id!r} at "
        f"{legacy_directory}; expected {directory}; migrate the run offline or rerun it"
    )


def checkpoint_database_path(checkpoint_path: str | Path, *, run_id: str) -> Path:
    """Return the canonical LMDB file for one logical run."""

    return checkpoint_run_directory(checkpoint_path, run_id=run_id) / _CHECKPOINT_DATABASE_FILENAME


def checkpoint_result_spool_directory(checkpoint_path: str | Path, *, run_id: str) -> Path:
    """Return the active result spool directory for one logical run."""

    return checkpoint_run_directory(checkpoint_path, run_id=run_id) / "result-spool"
