"""Bounded local reads for structured operational logs."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.logging.index import load_log_manifest
from recipe.common.observability.logging.manifest import LogAvailability


@dataclass(frozen=True, slots=True)
class LogSelection:
    records: tuple[Mapping[str, object], ...]
    scanned_bytes: int
    truncated: bool


def resolve_local_driver_log_files(
    paths: RunControlPaths,
    manifest_file: Path,
    *,
    expected_run_id: str,
    allow_missing: bool = False,
) -> tuple[Path, ...]:
    if manifest_file.is_file():
        manifest = load_log_manifest(manifest_file)
        if manifest.run_id != expected_run_id:
            raise ValueError(
                "log manifest run_id mismatch: "
                f"expected {expected_run_id!r}, found {manifest.run_id!r}"
            )
        files: list[Path] = []
        for pointer in manifest.sources:
            if pointer.source != "driver" or pointer.availability is not LogAvailability.AVAILABLE:
                continue
            candidate = (paths.directory / pointer.path_or_backend).resolve()
            if not _is_relative_to(candidate, paths.directory.resolve()):
                raise ValueError("log manifest contains a path outside the run control directory")
            if candidate.is_file():
                files.append(candidate)
        if files:
            return tuple(files)
    rotations: list[tuple[int, Path]] = []
    for path in paths.logs_directory.glob(f"{paths.driver_log_file.name}.*"):
        suffix = path.name.removeprefix(f"{paths.driver_log_file.name}.")
        if suffix.isdigit() and path.is_file():
            rotations.append((int(suffix), path))
    files = [path for _, path in sorted(rotations, reverse=True)]
    if paths.driver_log_file.is_file():
        files.append(paths.driver_log_file)
    if not files:
        if allow_missing:
            return ()
        raise ValueError(f"no Driver logs are available under {paths.logs_directory}")
    return tuple(files)


def select_log_records(
    files: Sequence[Path],
    *,
    run_id: str,
    stage: str | None = None,
    task_id: str | None = None,
    failure_signature: str | None = None,
    tail: int,
    max_scan_bytes: int,
) -> LogSelection:
    matches: list[Mapping[str, object]] = []
    scanned = 0
    truncated = False
    for path in reversed(files):
        remaining = max_scan_bytes - scanned
        if remaining <= 0:
            truncated = True
            break
        payload, bytes_read, file_truncated = _read_bounded_suffix(path, remaining)
        scanned += bytes_read
        truncated = truncated or file_truncated
        file_matches: list[Mapping[str, object]] = []
        for raw in iter_json_lines(payload):
            if matches_log_record(
                raw,
                run_id=run_id,
                stage=stage,
                task_id=task_id,
                failure_signature=failure_signature,
            ):
                file_matches.append(raw)
        matches[0:0] = file_matches
    return LogSelection(records=tuple(matches[-tail:]), scanned_bytes=scanned, truncated=truncated)


def iter_json_lines(payload: bytes) -> Iterable[Mapping[str, object]]:
    for line in payload.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(value, Mapping):
            yield cast(Mapping[str, object], value)


def matches_log_record(
    record: Mapping[str, object],
    *,
    run_id: str,
    stage: str | None = None,
    task_id: str | None = None,
    failure_signature: str | None = None,
) -> bool:
    return (
        record.get("run_id") == run_id
        and (stage is None or record.get("stage_name") == stage)
        and (task_id is None or record.get("task_id") == task_id)
        and (failure_signature is None or record.get("failure_signature") == failure_signature)
    )


def _read_bounded_suffix(path: Path, max_bytes: int) -> tuple[bytes, int, bool]:
    size = path.stat().st_size
    if size <= max_bytes:
        payload = path.read_bytes()
        return payload, len(payload), False
    start = size - max_bytes
    with path.open("rb") as stream:
        stream.seek(start - 1)
        preceding = stream.read(1)
        payload = stream.read(max_bytes)
    if preceding != b"\n":
        payload = payload.partition(b"\n")[2]
    return payload, max_bytes, True


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
