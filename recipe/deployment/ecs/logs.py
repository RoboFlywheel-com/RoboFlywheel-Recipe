"""Best-effort bounded Ray log collection for external ECS clusters."""

from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias, cast

from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.logging.index import (
    RAY_LOG_PATTERNS,
    ExternalLogSource,
    build_driver_log_manifest,
    load_log_manifest,
    write_log_manifest,
)
from recipe.common.observability.logging.manifest import LogManifest
from recipe.common.observability.logging.setup import OperationalLoggingHealth
from recipe.deployment.ecs._redaction import sanitize_output
from recipe.deployment.ecs.cluster_launcher import ClusterIdentity
from recipe.deployment.ecs.config import EcsDeploymentConfig

EcsLogCommandRunner: TypeAlias = Callable[
    [tuple[str, ...], float], subprocess.CompletedProcess[str]
]

_DEFAULT_TIMEOUT_SECONDS = 45.0
_DEFAULT_MAX_FILES_PER_NODE = 64
_DEFAULT_MAX_BYTES_PER_FILE = 8 * 1024 * 1024
_DEFAULT_MAX_BYTES_PER_NODE = 64 * 1024 * 1024
_REMOTE_RAY_LOG_DIRECTORY = "/tmp/ray/session_latest/logs"
_COLLECTION_METADATA_FILE = "collection.json"

_REMOTE_COLLECTION_SCRIPT = r"""
import json
import os
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
node_name = sys.argv[3]
node_ip = sys.argv[4]
patterns = tuple(json.loads(sys.argv[5]))
max_files = int(sys.argv[6])
max_file_bytes = int(sys.argv[7])
max_total_bytes = int(sys.argv[8])
metadata_name = sys.argv[9]

source = source.resolve(strict=True)
if not source.is_dir():
    raise NotADirectoryError(source)
target.mkdir(parents=True, exist_ok=True)
for pattern in patterns:
    for stale in target.glob(pattern):
        if stale.parent == target and not stale.is_symlink() and stale.is_file():
            stale.unlink()
(target / metadata_name).unlink(missing_ok=True)

candidates = {}
for pattern in patterns:
    for path in source.glob(pattern):
        if path.parent == source and not path.is_symlink() and path.is_file():
            candidates[path.name] = path

files = []
total_bytes = 0
for name in sorted(candidates)[:max_files]:
    path = candidates[name]
    original_bytes = path.stat().st_size
    remaining = max_total_bytes - total_bytes
    if remaining <= 0:
        break
    copied_bytes = min(original_bytes, max_file_bytes, remaining)
    byte_start = original_bytes - copied_bytes
    destination = target / name
    temporary = target / ("." + name + ".tmp")
    with path.open("rb") as source_stream, temporary.open("wb") as target_stream:
        source_stream.seek(byte_start)
        remaining_file = copied_bytes
        while remaining_file:
            chunk = source_stream.read(min(1024 * 1024, remaining_file))
            if not chunk:
                break
            target_stream.write(chunk)
            remaining_file -= len(chunk)
        target_stream.flush()
        os.fsync(target_stream.fileno())
    os.replace(temporary, destination)
    actual_bytes = destination.stat().st_size
    total_bytes += actual_bytes
    files.append(
        {
            "name": name,
            "original_bytes": original_bytes,
            "copied_bytes": actual_bytes,
            "source_byte_start": byte_start,
            "truncated": byte_start > 0,
        }
    )

payload = {
    "schema_version": "ecs-ray-log-collection/v1",
    "node_name": node_name,
    "node_ip": node_ip,
    "source_directory": str(source),
    "file_count": len(files),
    "byte_count": total_bytes,
    "candidate_count": len(candidates),
    "selection_truncated": len(files) < len(candidates),
    "files": files,
}
metadata = target / metadata_name
metadata_tmp = target / ("." + metadata_name + ".tmp")
with metadata_tmp.open("w", encoding="utf-8") as stream:
    json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
os.replace(metadata_tmp, metadata)
print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
""".strip()


@dataclass(frozen=True, slots=True)
class EcsRayLogNodeResult:
    """Bounded collection result for one ECS Ray node."""

    node_name: str
    node_ip: str
    directory: Path
    succeeded: bool
    file_count: int = 0
    byte_count: int = 0
    truncated_files: tuple[str, ...] = ()
    selection_truncated: bool = False
    error_type: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "node_name": self.node_name,
            "node_ip": self.node_ip,
            "directory": str(self.directory),
            "succeeded": self.succeeded,
            "file_count": self.file_count,
            "byte_count": self.byte_count,
            "truncated_files": list(self.truncated_files),
            "selection_truncated": self.selection_truncated,
            "error_type": self.error_type,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class EcsRayLogCollectionResult:
    """Best-effort external Ray log snapshot and manifest refresh result."""

    directory: Path
    nodes: tuple[EcsRayLogNodeResult, ...]
    manifest_updated: bool
    manifest_error_type: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.manifest_updated and all(node.succeeded for node in self.nodes)

    @property
    def file_count(self) -> int:
        return sum(node.file_count for node in self.nodes)

    @property
    def byte_count(self) -> int:
        return sum(node.byte_count for node in self.nodes)

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "succeeded": self.succeeded,
            "file_count": self.file_count,
            "byte_count": self.byte_count,
            "manifest_updated": self.manifest_updated,
            "manifest_error_type": self.manifest_error_type,
            "nodes": [node.to_dict() for node in self.nodes],
        }


def collect_ecs_ray_logs(
    config: EcsDeploymentConfig,
    identity: ClusterIdentity,
    paths: RunControlPaths,
    *,
    run_id: str,
    runner: EcsLogCommandRunner | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
) -> EcsRayLogCollectionResult:
    """Snapshot bounded native Ray logs to the shared Run directory before cluster teardown."""

    if not isinstance(config, EcsDeploymentConfig):
        raise TypeError("config must be an EcsDeploymentConfig")
    if not isinstance(identity, ClusterIdentity):
        raise TypeError("identity must be a ClusterIdentity")
    if not isinstance(paths, RunControlPaths):
        raise TypeError("paths must be a RunControlPaths")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    selected_runner = _default_runner if runner is None else runner
    root = paths.directory / "logs" / "ray" / "nodes"
    targets = (
        ("head", config.nodes.head_ip),
        *((f"worker-{index}", ip) for index, ip in enumerate(config.nodes.worker_ips, start=1)),
    )
    with ThreadPoolExecutor(
        max_workers=len(targets),
        thread_name_prefix="ecs-ray-log-collection",
    ) as executor:
        futures = tuple(
            executor.submit(
                _collect_node,
                config,
                identity,
                node_name=node_name,
                node_ip=node_ip,
                directory=root / f"{node_name}-{node_ip}",
                runner=selected_runner,
                timeout_seconds=timeout_seconds,
            )
            for node_name, node_ip in targets
        )
        node_results = tuple(future.result() for future in futures)
    manifest_updated = False
    manifest_error_type: str | None = None
    try:
        _refresh_manifest(paths, run_id=run_id, nodes=node_results)
        manifest_updated = True
    except Exception as error:
        manifest_error_type = type(error).__name__
    return EcsRayLogCollectionResult(
        directory=root,
        nodes=node_results,
        manifest_updated=manifest_updated,
        manifest_error_type=manifest_error_type,
    )


def _collect_node(
    config: EcsDeploymentConfig,
    identity: ClusterIdentity,
    *,
    node_name: str,
    node_ip: str,
    directory: Path,
    runner: EcsLogCommandRunner,
    timeout_seconds: float,
) -> EcsRayLogNodeResult:
    command = _ssh_collection_command(
        config,
        identity,
        node_name=node_name,
        node_ip=node_ip,
        directory=directory,
    )
    try:
        completed = runner(command, timeout_seconds)
    except Exception as error:
        return EcsRayLogNodeResult(
            node_name=node_name,
            node_ip=node_ip,
            directory=directory,
            succeeded=False,
            error_type=type(error).__name__,
            detail="could not execute ECS Ray log collection command",
        )
    if completed.returncode != 0:
        return EcsRayLogNodeResult(
            node_name=node_name,
            node_ip=node_ip,
            directory=directory,
            succeeded=False,
            error_type="command_failed",
            detail=_bounded_detail(completed.stderr or completed.stdout),
        )
    try:
        payload = cast(dict[str, object], json.loads(completed.stdout.strip().splitlines()[-1]))
        files = cast(list[dict[str, object]], payload["files"])
        return EcsRayLogNodeResult(
            node_name=node_name,
            node_ip=node_ip,
            directory=directory,
            succeeded=True,
            file_count=_non_negative_int(payload["file_count"], "file_count"),
            byte_count=_non_negative_int(payload["byte_count"], "byte_count"),
            truncated_files=tuple(
                str(item["name"]) for item in files if bool(item.get("truncated", False))
            ),
            selection_truncated=bool(payload.get("selection_truncated", False)),
        )
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return EcsRayLogNodeResult(
            node_name=node_name,
            node_ip=node_ip,
            directory=directory,
            succeeded=False,
            error_type=type(error).__name__,
            detail="ECS Ray log collection returned invalid metadata",
        )


def _ssh_collection_command(
    config: EcsDeploymentConfig,
    identity: ClusterIdentity,
    *,
    node_name: str,
    node_ip: str,
    directory: Path,
) -> tuple[str, ...]:
    remote = shlex.join(
        (
            "docker",
            "exec",
            identity.container_name,
            "python",
            "-c",
            _REMOTE_COLLECTION_SCRIPT,
            _REMOTE_RAY_LOG_DIRECTORY,
            str(directory),
            node_name,
            node_ip,
            json.dumps(RAY_LOG_PATTERNS, separators=(",", ":")),
            str(_DEFAULT_MAX_FILES_PER_NODE),
            str(_DEFAULT_MAX_BYTES_PER_FILE),
            str(_DEFAULT_MAX_BYTES_PER_NODE),
            _COLLECTION_METADATA_FILE,
        )
    )
    return (
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "StrictHostKeyChecking=yes",
        "-i",
        config.ssh.private_key_path,
        f"{config.ssh.user}@{node_ip}",
        remote,
    )


def _refresh_manifest(
    paths: RunControlPaths,
    *,
    run_id: str,
    nodes: tuple[EcsRayLogNodeResult, ...],
) -> None:
    previous: LogManifest | None = None
    if paths.log_manifest_file.is_file():
        previous = load_log_manifest(paths.log_manifest_file)
    health = OperationalLoggingHealth(
        degraded=False if previous is None else previous.logging_degraded,
        dropped_records=0 if previous is None else previous.dropped_records,
        first_error_type=None,
    )
    external_sources = tuple(
        ExternalLogSource(
            source="ray",
            directory=(node.directory if node.succeeded else node.directory / "_unavailable"),
            patterns=RAY_LOG_PATTERNS,
            max_files=_DEFAULT_MAX_FILES_PER_NODE,
            node_id=node.node_ip,
            truncated_filenames=node.truncated_files,
            selection_truncated=node.selection_truncated,
        )
        for node in nodes
    )
    manifest = build_driver_log_manifest(
        run_id=run_id,
        driver_log_file=paths.driver_log_file,
        health=health,
        external_sources=external_sources,
        clock=lambda: datetime.now(timezone.utc),
    )
    if previous is not None and previous.run_id == run_id:
        retained = tuple(
            pointer
            for pointer in previous.sources
            if pointer.source != "driver" and not pointer.source.startswith("ray")
        )
        manifest = LogManifest(
            run_id=manifest.run_id,
            generated_at=manifest.generated_at,
            sources=manifest.sources + retained,
            logging_degraded=manifest.logging_degraded,
            dropped_records=manifest.dropped_records,
        )
    write_log_manifest(paths.log_manifest_file, manifest)


def _default_runner(
    command: tuple[str, ...], timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_seconds,
    )


def _bounded_detail(value: str, *, limit: int = 512) -> str:
    collapsed = " ".join(sanitize_output(value, max_length=limit).split())
    if not collapsed:
        return "remote ECS Ray log collection command failed"
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 17] + "...<truncated>..."


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value
