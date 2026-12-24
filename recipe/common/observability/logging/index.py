"""Build and persist bounded indexes for operational log sources."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.logging.manifest import LogAvailability, LogManifest, LogPointer
from recipe.common.observability.logging.setup import OperationalLoggingHealth
from recipe.common.utils.filesystem import sha256_file

_DEFAULT_MAX_EXTERNAL_FILES = 64
RAY_LOG_PATTERNS = (
    "worker-*.out",
    "worker-*.err",
    "python-core-worker-*.log",
    "raylet.out",
    "raylet.err",
    "dashboard_agent.log",
    "dashboard_agent.err",
)
_WORKER_FILE_PATTERN = re.compile(
    r"(?:worker-|python-core-worker-)(?P<worker>[A-Za-z0-9]+)(?:[-_][A-Za-z0-9]+)*[-_](?P<pid>[0-9]+)(?:\.[^.]+)?\Z"
)
_PID_SUFFIX_PATTERN = re.compile(r"[-_](?P<pid>[0-9]+)(?:\.[^.]+)?\Z")


@dataclass(frozen=True, slots=True)
class ExternalLogSource:
    """One explicitly supplied, bounded external log directory."""

    source: str
    directory: Path
    format: str = "text/plain"
    patterns: tuple[str, ...] = ("*",)
    max_files: int = _DEFAULT_MAX_EXTERNAL_FILES
    node_id: str | None = None
    truncated_filenames: tuple[str, ...] = ()
    selection_truncated: bool = False

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("source must not be empty")
        if not self.format.strip():
            raise ValueError("format must not be empty")
        if not self.patterns or any(not pattern for pattern in self.patterns):
            raise ValueError("patterns must contain non-empty glob patterns")
        if (
            not isinstance(self.max_files, int)
            or isinstance(self.max_files, bool)
            or self.max_files <= 0
        ):
            raise ValueError("max_files must be a positive integer")
        if self.node_id is not None and (
            not isinstance(self.node_id, str) or not self.node_id.strip()
        ):
            raise ValueError("node_id must be a non-empty string when provided")
        if any(
            not isinstance(filename, str) or not filename or Path(filename).name != filename
            for filename in self.truncated_filenames
        ):
            raise ValueError("truncated_filenames must contain only plain file names")
        if len(set(self.truncated_filenames)) != len(self.truncated_filenames):
            raise ValueError("truncated_filenames must not contain duplicates")
        if not isinstance(self.selection_truncated, bool):
            raise TypeError("selection_truncated must be a boolean")


def ray_log_sources(ray_temp_dir: str | Path | None) -> tuple[ExternalLogSource, ...]:
    """Describe local Ray cluster and session logs without scanning global temp paths."""

    if ray_temp_dir is None:
        return ()
    root = Path(ray_temp_dir).expanduser().resolve(strict=False)
    sources = [
        ExternalLogSource(
            source="ray.cluster",
            directory=root,
            patterns=("cluster.log",),
            max_files=1,
        )
    ]
    session_logs = _resolve_ray_session_logs(root)
    if session_logs is not None:
        sources.append(
            ExternalLogSource(
                source="ray",
                directory=session_logs,
                patterns=RAY_LOG_PATTERNS,
            )
        )
    else:
        sources.append(
            ExternalLogSource(
                source="ray",
                directory=root / "session_latest" / "logs",
                patterns=RAY_LOG_PATTERNS,
            )
        )
    return tuple(sources)


def build_driver_log_manifest(
    *,
    run_id: str,
    driver_log_file: Path,
    health: OperationalLoggingHealth,
    external_sources: Sequence[ExternalLogSource] = (),
    clock: Callable[[], datetime] | None = None,
) -> LogManifest:
    """Index Driver rotations and explicitly supplied external sources with hard bounds."""

    now = clock() if clock is not None else datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise ValueError("clock must return a timezone-aware datetime")
    files = _driver_log_files(driver_log_file)
    sources: list[LogPointer]
    if not files:
        reason = (
            f"driver logging degraded after {health.dropped_records} dropped records"
            if health.degraded
            else "driver log was not created"
        )
        sources = [
            LogPointer(
                source="driver",
                format="operational-jsonl/v1",
                path_or_backend=_relative_log_path(driver_log_file, driver_log_file),
                availability=LogAvailability.UNAVAILABLE,
                unavailable_reason=reason,
            )
        ]
    else:
        sources = [_index_driver_file(path, driver_log_file) for path in files]
    for external in external_sources:
        sources.extend(_index_external_source(external, driver_log_file=driver_log_file))
    return LogManifest(
        run_id=run_id,
        generated_at=_format_timestamp(now),
        sources=tuple(sources),
        logging_degraded=health.degraded,
        dropped_records=health.dropped_records,
    )


def write_log_manifest(path: Path, manifest: LogManifest) -> None:
    write_json_object_atomic(path, manifest.to_dict())


def load_log_manifest(path: Path) -> LogManifest:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read log manifest {path}: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"log manifest must contain one JSON object: {path}")
    return LogManifest.from_dict(cast(Mapping[str, object], raw))


def _driver_log_files(driver_log_file: Path) -> tuple[Path, ...]:
    rotations: list[tuple[int, Path]] = []
    for path in driver_log_file.parent.glob(f"{driver_log_file.name}.*"):
        suffix = path.name.removeprefix(f"{driver_log_file.name}.")
        if suffix.isdigit() and path.is_file() and not path.is_symlink():
            rotations.append((int(suffix), path))
    candidates = [path for _, path in sorted(rotations, reverse=True)]
    candidates.append(driver_log_file)
    return tuple(path for path in candidates if path.is_file() and not path.is_symlink())


def _index_driver_file(path: Path, driver_log_file: Path) -> LogPointer:
    payload = path.read_bytes()
    first: Mapping[str, object] | None = None
    last: Mapping[str, object] | None = None
    for raw_line in payload.splitlines():
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(value, Mapping):
            continue
        typed = cast(Mapping[str, object], value)
        first = typed if first is None else first
        last = typed
    sequence_start = _optional_non_negative_int(first, "sequence")
    sequence_end = _optional_non_negative_int(last, "sequence")
    timestamp_start = _optional_string(first, "observed_at")
    timestamp_end = _optional_string(last, "observed_at")
    rotation_index = _rotation_index(path, driver_log_file)
    return LogPointer(
        source="driver",
        format="operational-jsonl/v1",
        path_or_backend=_relative_log_path(path, driver_log_file),
        availability=LogAvailability.AVAILABLE,
        sequence_start=sequence_start,
        sequence_end=sequence_end,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        byte_start=0,
        byte_end=len(payload),
        checksum=f"sha256:{hashlib.sha256(payload).hexdigest()}",
        query=(("run_id", "json.run_id"),),
        rotation_index=rotation_index,
    )


def _index_external_source(
    source: ExternalLogSource,
    *,
    driver_log_file: Path,
) -> tuple[LogPointer, ...]:
    directory = source.directory.expanduser().resolve(strict=False)
    if not directory.is_dir():
        return (_unavailable_external_pointer(source, directory, "log directory is unavailable"),)

    candidates: dict[str, Path] = {}
    for pattern in source.patterns:
        for path in directory.glob(pattern):
            if path.parent != directory or path.is_symlink() or not path.is_file():
                continue
            candidates[path.name] = path
    ordered = [candidates[name] for name in sorted(candidates)]
    selected = ordered[: source.max_files]
    pointers = [
        _index_external_file(path, source=source, driver_log_file=driver_log_file)
        for path in selected
    ]
    if len(ordered) > len(selected) or source.selection_truncated:
        reason = (
            f"selected {len(selected)} of {len(ordered)} files during indexing"
            if len(ordered) > len(selected)
            else "deployment collection reached its file or byte bound"
        )
        pointers.append(
            LogPointer(
                source=f"{source.source}.index",
                format="log-index/v1",
                path_or_backend=_relative_external_path(directory, driver_log_file),
                availability=LogAvailability.UNAVAILABLE,
                node_id=source.node_id,
                unavailable_reason=("external log index truncated: " + reason),
                truncated=True,
            )
        )
    if not pointers:
        return (_unavailable_external_pointer(source, directory, "no matching log files"),)
    return tuple(pointers)


def _index_external_file(
    path: Path,
    *,
    source: ExternalLogSource,
    driver_log_file: Path,
) -> LogPointer:
    size = path.stat().st_size
    worker_id, process_id = (
        _ray_file_identity(path.name) if source.source == "ray" else (None, None)
    )
    return LogPointer(
        source=_external_file_source(source.source, path.name),
        format=source.format,
        path_or_backend=_relative_external_path(path, driver_log_file),
        availability=LogAvailability.AVAILABLE,
        node_id=source.node_id,
        worker_id=worker_id,
        process_id=process_id,
        byte_start=0,
        byte_end=size,
        checksum="sha256:" + sha256_file(path),
        query=(("path", path.name),),
        truncated=path.name in source.truncated_filenames,
    )


def _unavailable_external_pointer(
    source: ExternalLogSource,
    directory: Path,
    reason: str,
) -> LogPointer:
    return LogPointer(
        source=source.source,
        format=source.format,
        path_or_backend=str(directory),
        availability=LogAvailability.UNAVAILABLE,
        node_id=source.node_id,
        unavailable_reason=reason,
    )


def _resolve_ray_session_logs(root: Path) -> Path | None:
    latest = root / "session_latest"
    resolved: Path | None
    try:
        resolved = latest.resolve(strict=True)
    except OSError:
        sessions = sorted(
            (
                path
                for path in root.glob("session_*")
                if path.is_dir() and not path.is_symlink() and path.name != "session_latest"
            ),
            key=lambda path: path.name,
            reverse=True,
        )
        resolved = sessions[0] if sessions else None
    if resolved is None:
        return None
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    logs = resolved / "logs"
    return logs if logs.is_dir() else None


def _external_file_source(source: str, filename: str) -> str:
    if source != "ray":
        return source
    if filename.startswith(("worker-", "python-core-worker-")):
        return "ray.worker"
    if filename.startswith("raylet."):
        return "ray.raylet"
    if filename.startswith("dashboard_agent"):
        return "ray.dashboard_agent"
    return "ray"


def _ray_file_identity(filename: str) -> tuple[str | None, int | None]:
    match = _WORKER_FILE_PATTERN.fullmatch(filename)
    if match is not None:
        return match.group("worker"), int(match.group("pid"))
    pid_match = _PID_SUFFIX_PATTERN.search(filename)
    return None, None if pid_match is None else int(pid_match.group("pid"))


def _rotation_index(path: Path, driver_log_file: Path) -> int:
    if path == driver_log_file:
        return 0
    return int(path.name.removeprefix(f"{driver_log_file.name}."))


def _relative_log_path(path: Path, driver_log_file: Path) -> str:
    return _relative_external_path(path, driver_log_file)


def _relative_external_path(path: Path, driver_log_file: Path) -> str:
    run_directory = driver_log_file.parent.parent.resolve(strict=False)
    resolved = path.resolve(strict=False)
    try:
        return resolved.relative_to(run_directory).as_posix()
    except ValueError:
        return str(resolved)


def _optional_non_negative_int(raw: Mapping[str, object] | None, field_name: str) -> int | None:
    if raw is None:
        return None
    value = raw.get(field_name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return None
    return value


def _optional_string(raw: Mapping[str, object] | None, field_name: str) -> str | None:
    if raw is None:
        return None
    value = raw.get(field_name)
    return value if isinstance(value, str) and value else None


def _format_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
