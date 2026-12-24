"""Stable, reversible identities for private Govern runs."""

from __future__ import annotations

import re

from recipe.common.checkpoint._paths import checkpoint_run_key
from recipe.common.core.errors import ConfigurationError

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def validate_execution_name(value: str, *, field: str) -> str:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ConfigurationError(f"{field} must match [A-Za-z0-9][A-Za-z0-9_-]{{0,127}}")
    return value


def private_run_id(execution_id: str, govern_name: str) -> str:
    """Encode an Execution/module pair into one reversible Runtime run key."""

    execution_id = validate_execution_name(execution_id, field="execution_id")
    govern_name = validate_execution_name(govern_name, field="govern name")
    encoded = f"{execution_id}.{govern_name}"
    try:
        return checkpoint_run_key(encoded)
    except ValueError as error:
        raise ConfigurationError(
            "private Govern run_id exceeds the 128-character Runtime limit; "
            "shorten execution_id or govern name"
        ) from error


def parse_private_run_id(run_id: str) -> tuple[str, str]:
    """Recover the exact Execution/module pair from one private run key."""

    if not isinstance(run_id, str):
        raise ConfigurationError("private Govern run_id must be a string")
    if run_id.count(".") != 1:
        raise ConfigurationError("private Govern run_id must be execution_id.govern_name")
    execution_id, govern_name = run_id.split(".")
    if private_run_id(execution_id, govern_name) != run_id:
        raise ConfigurationError("private Govern run_id is not canonical")
    return execution_id, govern_name
