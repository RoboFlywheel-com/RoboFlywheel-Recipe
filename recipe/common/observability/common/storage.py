"""Atomic bounded persistence for diagnostic run state."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

from recipe.common.observability.status.models import RunErrorRecord, RunStatusSnapshot
from recipe.common.utils.filesystem import fsync_directory as _fsync_directory


def write_status_snapshot(path: Path, snapshot: RunStatusSnapshot) -> None:
    write_json_object_atomic(path, snapshot.to_dict())


def write_json_object_atomic(path: Path, value: Mapping[str, object]) -> None:
    _write_atomic_bytes(
        path,
        (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
    )


def load_status_snapshot(path: Path) -> RunStatusSnapshot:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read run status {path}: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"run status must contain one JSON object: {path}")
    return RunStatusSnapshot.from_dict(cast(Mapping[str, object], raw))


def write_error_records(
    path: Path,
    records: Iterable[RunErrorRecord],
    *,
    max_bytes: int,
) -> bool:
    """Write a complete JSONL snapshot and return whether byte truncation occurred."""

    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    lines: list[bytes] = []
    size = 0
    truncated = False
    for record in records:
        line = (json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        if size + len(line) > max_bytes:
            truncated = True
            break
        lines.append(line)
        size += len(line)
    _write_atomic_bytes(path, b"".join(lines))
    return truncated


def load_error_records(path: Path) -> tuple[RunErrorRecord, ...]:
    if not path.exists():
        return ()
    records: list[RunErrorRecord] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError(f"line {line_number} is not a JSON object")
                records.append(RunErrorRecord.from_dict(cast(Mapping[str, object], raw)))
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"cannot read run errors {path}: {error}") from error
    return tuple(records)


def _write_atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
