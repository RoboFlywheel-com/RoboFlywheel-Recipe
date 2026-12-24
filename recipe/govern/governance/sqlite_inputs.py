"""Small instance bindings for durable, Driver-local publication inputs."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from recipe.common.core.errors import DataInvariantError

INPUT_PROTOCOL = "sqlite-publication-inputs/v2"


def input_file_identity(
    path: Path, *, initialize: bool = False, expected_version: int | None = None
) -> str | None:
    """Read one small instance token; only a completed write may initialize it."""
    if not path.is_file():
        raise FileNotFoundError(f"required local publication input is missing: {path}")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True)) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if expected_version is not None and version != expected_version:
            raise DataInvariantError(
                f"incompatible local publication input version: {path}: "
                f"expected={expected_version} actual={version}"
            )
        exists = (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='publication_input_identity'"
            ).fetchone()
            is not None
        )
        if not exists:
            if not initialize:
                return None
            db.execute("PRAGMA synchronous=FULL")
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS publication_input_identity "
                    "(id INTEGER PRIMARY KEY CHECK(id=1), token TEXT NOT NULL)"
                )
                db.execute(
                    "INSERT OR IGNORE INTO publication_input_identity VALUES(1,?)",
                    (uuid.uuid4().hex,),
                )
        row = db.execute("SELECT token FROM publication_input_identity WHERE id=1").fetchone()
        if row is None or not isinstance(row[0], str) or len(row[0]) != 32:
            raise DataInvariantError(f"invalid local publication input identity: {path}")
        return f"{version}:{row[0]}"


def input_files_proof(
    paths: Mapping[str, Path], *, initialize: bool = False
) -> dict[str, object] | None:
    """Bind the existing Task commit to SQL instances, without reading wide rows."""
    files = {}
    legacy = False
    for name, path in sorted(paths.items()):
        identity = input_file_identity(path, initialize=initialize)
        if identity is None:
            legacy = True
        else:
            files[name] = identity
    return None if legacy else {"schema_version": INPUT_PROTOCOL, "files": files}
