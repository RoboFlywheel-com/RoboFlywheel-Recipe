from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from recipe.govern.governance.sqlite_inputs import input_file_identity, input_files_proof


def test_sql_bindings_are_small_stable_and_detect_file_replacement(tmp_path: Path) -> None:
    path = tmp_path / "inputs.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE inputs (value TEXT)")
        db.execute("PRAGMA user_version=1")
    assert input_file_identity(path) is None
    proof = input_files_proof({"governance/index": path}, initialize=True)
    assert proof is not None
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO inputs VALUES (?)", ("x" * 1000000,))
    assert input_files_proof({"governance/index": path}) == proof
    assert input_files_proof({"governance/index": path}, initialize=True) == proof
    path.unlink()
    with pytest.raises(FileNotFoundError, match="required local publication"):
        input_files_proof({"governance/index": path}, initialize=True)
    assert not path.exists()
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version=1")
    assert input_files_proof({"governance/index": path}) is None
    assert input_files_proof({"governance/index": path}, initialize=True) != proof


def test_legacy_binding_still_requires_all_files(tmp_path: Path) -> None:
    legacy = tmp_path / "old.sqlite3"
    with sqlite3.connect(legacy) as db:
        db.execute("CREATE TABLE inputs (value TEXT)")
    with pytest.raises(FileNotFoundError, match="missing.sqlite3"):
        input_files_proof({"a": legacy, "b": tmp_path / "missing.sqlite3"})


def test_sql_bindings_do_not_scan_contents(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "inputs.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE inputs (value TEXT)")
        db.execute("INSERT INTO inputs VALUES ('untouched')")
    input_file_identity(path, initialize=True)
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert input_file_identity(path)
    assert not any(
        "quick_check" in sql.lower() or "from inputs" in sql.lower() for sql in statements
    )


def test_sqlite_access_error_is_visible_and_preserves_inputs(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "inputs.sqlite3"
    path.write_bytes(b"preserve")

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite3, "connect", locked)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        input_file_identity(path)
    assert path.read_bytes() == b"preserve"


def test_required_sql_version_is_checked_before_any_schema_initialization(tmp_path: Path) -> None:
    from recipe.common.core.errors import DataInvariantError

    path = tmp_path / "inputs.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version=999")
    original = path.read_bytes()
    with pytest.raises(DataInvariantError, match="expected=2 actual=999"):
        input_file_identity(path, expected_version=2)
    assert path.read_bytes() == original
