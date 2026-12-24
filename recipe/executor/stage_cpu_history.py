"""Durable execution-group diagnostics used to preserve OOM limits across CPU regrouping."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from recipe.common.core.fusion import ExecutionGroup

_SCHEMA = "stage-resource-groups/v1"


def record_group_history(
    path: Path, *, run_id: str, groups: tuple[ExecutionGroup, ...]
) -> dict[str, tuple[str, ...]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            document = (
                json.loads(path.read_text())
                if path.exists()
                else {"schema_version": _SCHEMA, "groups": []}
            )
            if not isinstance(document, dict) or document.get("schema_version") != _SCHEMA:
                raise ValueError(f"invalid execution group history: {path}")
            history = document.get("groups")
            if not isinstance(history, list):
                raise ValueError(f"invalid execution group history groups: {path}")
            for row in history:
                _validate_row(row)
            ancestors: dict[str, tuple[str, ...]] = {}
            for group in groups:
                parent = group.ancestor_name or group.name
                members = [stage.name for stage in group.stages]
                inherited = {parent}
                inherited.update(
                    row["name"]
                    for row in history
                    if row["run_id"] == run_id
                    and row["ancestor"] == parent
                    and set(row["members"]) & set(members)
                )
                ancestors[group.name] = tuple(sorted(inherited - {group.name}))
                current = {
                    "run_id": run_id,
                    "name": group.name,
                    "ancestor": parent,
                    "members": members,
                }
                if current not in history:
                    history.append(current)
            temporary = path.with_name(f".{path.name}.write-{os.getpid()}")
            try:
                with temporary.open("w") as writer:
                    json.dump(
                        document, writer, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                    )
                    writer.write("\n")
                    writer.flush()
                    os.fsync(writer.fileno())
                os.replace(temporary, path)
                descriptor = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                temporary.unlink(missing_ok=True)
            return ancestors
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _validate_row(row: object) -> None:
    if not isinstance(row, dict) or set(row) != {"run_id", "name", "ancestor", "members"}:
        raise ValueError("invalid execution group history entry")
    if any(not isinstance(row[key], str) or not row[key] for key in ("run_id", "name", "ancestor")):
        raise ValueError("execution group history identifiers must be non-empty strings")
    members = row["members"]
    if (
        not isinstance(members, list)
        or not members
        or any(not isinstance(s, str) or not s for s in members)
    ):
        raise ValueError("execution group history members must be non-empty Stage names")
