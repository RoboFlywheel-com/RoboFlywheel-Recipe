from __future__ import annotations

import json

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.govern.result_retention import (
    load_retained_results,
    register_retained_results,
    release_retained_results,
    result_inputs_retained,
    validate_consumer,
)


@pytest.mark.parametrize("value", ["", "../escape", "a/b", "a\n", True, 1])
def test_invalid_consumer_is_rejected(value):
    with pytest.raises(ValueError):
        validate_consumer(value)


def test_default_has_no_retention_files(tmp_path):
    assert load_retained_results(tmp_path) is None
    assert not result_inputs_retained(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_registration_is_stable_and_contains_no_task_results(tmp_path):
    directory = tmp_path / "checkpoint" / "run"
    values = dict(
        consumer_id="example",
        run_id="run",
        checkpoint_root=tmp_path / "checkpoint",
        plan_root=tmp_path / "plan",
        sql_root=tmp_path / "sql",
        defer_rows=False,
        map_size=16 * 1024**2,
    )
    register_retained_results(directory, **values)
    before = (directory / "retained-results.json").read_bytes()
    register_retained_results(directory, **values)
    assert (directory / "retained-results.json").read_bytes() == before
    assert result_inputs_retained(directory)
    assert set(json.loads(before)) == {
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
    with pytest.raises(DataInvariantError, match="identity or consumer"):
        register_retained_results(directory, **{**values, "consumer_id": "other"})
    with pytest.raises(DataInvariantError, match="before Run finalization"):
        release_retained_results(directory, consumer_id="example")


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "../other"),
        ("sql_root", "relative"),
        ("defer_rows", 1),
        ("map_size", True),
        ("shared_datasets", "false"),
        ("unknown", True),
    ],
)
def test_malformed_retained_descriptor_cannot_authorize_cleanup(tmp_path, field, value):
    directory = tmp_path / "checkpoint" / "run"
    register_retained_results(
        directory,
        consumer_id="example",
        run_id="run",
        checkpoint_root=directory.parent,
        plan_root=tmp_path / "plan",
        sql_root=tmp_path / "sql",
        defer_rows=False,
        map_size=16 * 1024**2,
    )
    path = directory / "retained-results.json"
    raw = json.loads(path.read_bytes())
    raw[field] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(DataInvariantError, match="invalid retained result descriptor"):
        load_retained_results(directory)
